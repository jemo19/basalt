// Mistral 5 Nano Preview. The dense blocks and their state stay on the card that executes them.
// Each expert has a single home. A miss reads only the rows requested by the router.
#include "nano.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/core/head_draws.hpp"
#include "basalt/log.hpp"
#include "basalt/program/options.hpp"
#include "case_bpe.hpp"
#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <array>

namespace basalt::models::mistral5 {
namespace {
using model::Result;
using model::Status;
using Sessions = std::vector<std::unique_ptr<model::ModelSession>>;
constexpr char pattern[] = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
static_assert(sizeof(pattern) == 73);
constexpr size_t state_size = 24*128*64 + 3*(3072+9216+4608);

void check(cudaError_t code) {
    if (code != cudaSuccess) throw std::runtime_error(std::string("Nano CUDA: ") + cudaGetErrorString(code));
}
void require(bool ok, const std::string& why) {
    if (!ok) throw std::runtime_error("Mistral 5 Nano: " + why);
}
model::ModelDesc description() {
    model::ModelDesc d;
    d.arch="mistral5";
    d.n_layers=44;
    d.n_embd=width;
    d.n_vocab=vocab;
    d.n_expert=512;
    d.n_expert_used=10;
    d.n_ff_exp=4096;
    d.n_expert_shared=1;
    d.context_length=1048576;
    return d;
}
std::string validate_file(const GgufFile& g) {
    auto eq=[&](const char *key,uint64_t n){auto a=g.get(key);return a && a->u==n;};
    auto pat=g.get("mistral5.layer_pattern");
    if (!g.is_virtual() || !pat || pat->s!=pattern || !eq("mistral5.block_count",44) ||
        !eq("mistral5.embedding_length",3072) || !eq("mistral5.context_length",1048576) ||
        !eq("mistral5.expert_count",512) || !eq("mistral5.expert_used_count",10) ||
        !eq("mistral5.vocab_size",vocab)) return "expected a Mistral 5 Nano Preview pack";
    return {};
}

struct Card {
    int id=0;
    cudaStream_t stream{};
    std::vector<void*> allocations;
    std::vector<void*> host;
    Work w;
    ~Card() {
        if (cudaSetDevice(id)!=cudaSuccess) return;
        if (stream) {cudaStreamSynchronize(stream); cudaStreamDestroy(stream);}
        unsigned long long stats[4]{};
        if (w.plan && cudaMemcpy(stats,w.plan->stats,sizeof(stats),cudaMemcpyDeviceToHost)==cudaSuccess)
            log::info("basalt mistral5","card %d host fetches / routes: single %llu/%llu, batched %llu/%llu",
                      id,stats[1],stats[0],stats[3],stats[2]);
        if(w.transfer) {cudaStreamSynchronize(w.transfer); cudaStreamDestroy(w.transfer);}
        if(w.ready) cudaEventDestroy(w.ready);
        if(w.done) cudaEventDestroy(w.done);
        for(auto p:allocations) cudaFree(p);
        for(auto p:host) cudaFreeHost(p);
    }
    void *alloc(size_t bytes) {
        void *p=nullptr;
        check(cudaMalloc(&p,bytes));
        allocations.push_back(p);
        return p;
    }
    template<class T> T *make(size_t n) {return static_cast<T*>(alloc(sizeof(T)*n));}
    void init(int device, size_t ctx) {
        id=device;
        check(cudaSetDevice(id));
        check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
        check(cudaStreamCreateWithFlags(&w.transfer,cudaStreamNonBlocking));
        check(cudaEventCreateWithFlags(&w.ready,cudaEventDisableTiming));
        check(cudaEventCreateWithFlags(&w.done,cudaEventDisableTiming));
        auto f=[&](size_t dim){return make<float>(chunk*dim);};
        w.ctx=ctx;
        w.res=f(3*width);
        w.x=f(width); w.y=f(width); w.q=f(4096); w.k=f(9216); w.v=f(4608);
        w.qc=f(3072); w.kc=f(9216); w.vc=f(4608); w.o=f(4096); w.g=f(1536);
        w.b=f(72); w.d=f(24); w.m=f(width); w.r=f(width); w.f=f(12288);
        w.shared=f(width); w.hidden=f(4096*top); w.weights=f(top); w.latent=f(768);
        w.logits=make<float>(vocab); w.scores=make<float>(ctx*score_rows);
        w.ids=make<int>(chunk*top); w.sel=make<int>(chunk*2048); w.plan=make<Plan>(1);
        check(cudaMemsetAsync(w.plan,0,sizeof(Plan),stream));
        w.stage=make<unsigned char>(std::min(chunk*top,experts)*blob);
    }
};

struct NanoSession final: model::ModelSession {
    Card card[2];
    int cards=0;
    std::vector<Block> blocks;
    const void *embedding{}, *head{};
    Residual final;
    int64_t cursor=0;
    core::HeadDraws draws;
    core::HeadRows rows;
    kernels::SamplerParams sampler{};
    int32_t *pick{}, *history{};
    int history_cap=0;

    void init(const model::LoadRequest& req, core::LoadPlan& plan) {
        require(req.paths.size()==1 && req.sessions==1 && req.spec<=1 && !req.vision, "one text session without drafting");
        require(req.max_context>0 && req.max_context<=1048576,"context out of range");
        cards=int(req.gpus.cards.size());
        require(cards==1 || cards==2,"one GPU or two in split mode");
        for (int i=0;i<cards;++i) card[i].init(req.gpus.cards[i].device,req.max_context);
        core::ModelFile file;
        std::string err;
        if (!file.open(req.paths.front(),err) || !file.load_meta(err) || !file.register_gguf_view(err)) throw std::runtime_error(err);
        GgufFile g(req.paths.front());
        err=validate_file(g);
        require(err.empty(),err);
        auto dense=file.range("gguf"), ex=file.range("experts");
        require(ex.bytes==28*512*blob && dense.bytes>0,"invalid section size");
        int fd=plan.file(dense.path);
        int dev=0;
        auto take=[&](std::string key, int cols, int n, bool bf) {
            auto t=g.find(key);
            std::vector<uint64_t> shape{uint64_t(cols)};
            if(n) shape.push_back(uint64_t(n));
            uint64_t bytes=uint64_t(cols)*(n?n:1)*(bf?2:4);
            require(t && t->shape==shape && t->type==(bf?30u:0u) && t->offset>=dense.offset &&
                    bytes<=dense.bytes && t->offset-dense.offset<=dense.bytes-bytes,"bad tensor "+key);
            core::LoadItem item;
            item.file=fd; item.off=t->offset; item.bytes=bytes;
            item.device=card[dev].id; item.dev=card[dev].alloc(bytes);
            plan.add(item);
            return item.dev;
        };
        check(cudaSetDevice(card[0].id));
        embedding=take("tok_embeddings.weight",width,vocab,true);
        std::array<int,2> routed{};
        for (int i=0;i<72;++i) {
            if (pattern[i]=='E') continue;
            dev=cards==2 && i>=32;
            auto& c=card[dev];
            check(cudaSetDevice(c.id));
            std::string a="layers."+std::to_string(i)+".";
            auto mat=[&](std::string key,int rows,int cols=width){return take(a+key+".weight",cols,rows,true);};
            auto vec=[&](std::string key,int n,int rows=0){return static_cast<float*>(take(a+key,n,rows,false));};
            auto wr=[&](std::string key){
                auto pre=key+"_connection.";
                return Residual{vec(pre+"reader.read_logit",3),vec(pre+"writer.write_logit",3),
                     vec(pre+"writer.discount.retention_logit",3),vec(key+"_norm.weight",width)};
            };
            Block l;
            l.device=dev; l.kind=pattern[i];
            if (l.kind!='-') {
                l.attn=wr("attention");
                if (l.kind=='M') {
                    l.q=mat("attention.wq",3072); l.k=mat("attention.wk",9216); l.v=mat("attention.wv",4608);
                    l.o=mat("attention.wo",width,1536); l.beta=mat("attention.w_beta",72);
                    l.decay=mat("attention.w_decay",24); l.gate=mat("attention.wo_gate",1536);
                    l.a=vec("attention.decay.A_log",24); l.dt=vec("attention.decay.dt_bias",24);
                    l.onorm=vec("attention.o_norm.weight",1536);
                    l.qc=vec("attention.q_conv1d.weight",4,3072); l.kc=vec("attention.k_conv1d.weight",4,9216);
                    l.vc=vec("attention.v_conv1d.weight",4,4608);
                    l.state=c.make<float>(state_size);
                    l.qh=l.state+24*128*64; l.kh=l.qh+3*3072; l.vh=l.kh+3*9216;
                } else {
                    l.q=mat("attention.wq",4096); l.k=mat("attention.wk",256);
                    l.v=mat("attention.wv",256); l.o=mat("attention.wo",width,4096);
                    std::string p="attention.indexer.";
                    l.iq=mat(p+"wq_b",512); l.ik=mat(p+"wk",128); l.iw=mat(p+"weights_proj",4);
                    l.iqn=vec(p+"q_input_norm.weight",width); l.iqb=vec(p+"q_input_norm.bias",width);
                    l.ikn=vec(p+"k_norm.weight",128); l.ikb=vec(p+"k_norm.bias",128);
                    l.keys=c.alloc(req.max_context*512); l.values=c.alloc(req.max_context*512);
                    l.index=c.make<float>(req.max_context*128);
                }
            }
            if (l.kind=='-') {
                l.ffn=wr("ffn"); l.w1=mat("ffn.ffn.w1",12288); l.w2=mat("ffn.ffn.w2",width,12288);
            } else if (pattern[i+1]=='E') {
                l.ffn=wr("ffn"); l.w1=mat("shared_experts.w1",4096); l.w2=mat("shared_experts.w2",width,4096);
                l.router=mat("gate",512); l.down=mat("routed_expert_down_proj",768);
                l.up=mat("routed_expert_up_proj",width,768);
                l.rnorm=vec("routed_expert_norm.weight",768); l.bias=vec("router_biases",512);
                l.shortcut=vec("shortcut_moe_reader.read_logit",3); l.scnorm=vec("shortcut_moe_pre_norm.weight",width);
                ++routed[dev];
            }
            blocks.push_back(l);
        }
        final.read=static_cast<float*>(take("wide_residual_readout.read_logit",3,0,false));
        final.norm=static_cast<float*>(take("norm.weight",width,0,false));
        head=take("output.weight",width,vocab,true);
        check(cudaSetDevice(card[0].id));
        draws.init(vocab,[this](size_t n){return card[0].alloc(n);});
        pick=card[0].make<int32_t>(1);
        size_t ram=0;
        std::array<int,2> slots{};
        for(int j=0;j<cards;++j) {
            check(cudaSetDevice(card[j].id));
            size_t free=0,total=0;
            check(cudaMemGetInfo(&free,&total));
            size_t keep=size_t(std::max(1024,j?req.peer_reserve_mib:req.vram_reserve_mib))<<20;
            size_t n=free>keep ? (free-keep)/(blob*routed[j]) : 0;
            if(req.expert_cache>0) n=std::min(n,size_t(req.expert_cache/28));
            slots[j]=int(std::min<size_t>(n,512));
            ram+=size_t(512)*routed[j]*blob;
            log::info("basalt mistral5","card %d: %d of 512 experts per routed layer in VRAM, %d routed layers",j,slots[j],routed[j]);
        }
        require(!req.resident_budget || ram<=req.resident_budget,"expert RAM budget too small");
        log::info("basalt mistral5","pinned system RAM: %zu MiB",ram>>20);
        std::array<int,2> offsets{};
        uint64_t pos=ex.offset;
        for(auto& l:blocks) if(l.router) {
            Card& c=card[l.device];
            check(cudaSetDevice(c.id));
            l.slots=slots[l.device];
            // Staging is idle in single-row mode. Give each layer a disjoint slice.
            l.bonus=std::min(experts-l.slots,experts/routed[l.device]);
            require(l.bonus+l.slots>=top,"insufficient private expert slots");
            l.offset=offsets[l.device];
            offsets[l.device]+=l.bonus;
            core::LoadItem item;
            item.file=plan.file(ex.path); item.off=pos; item.device=c.id;
            if(l.slots) l.gpu=c.make<unsigned char>(blob*l.slots);
            l.cache=c.make<Directory>(1);
            item.bytes=512*blob;
            {
                void *h=nullptr;
                check(cudaHostAlloc(&h,item.bytes,cudaHostAllocMapped|cudaHostAllocPortable));
                c.host.push_back(h);
                item.host=static_cast<unsigned char*>(h);
                void *mapped=nullptr; check(cudaHostGetDevicePointer(&mapped,h,0));
                l.ram=static_cast<unsigned char*>(mapped);
                plan.add(item);
            }
            pos+=512*blob;
        }
        check(cudaSetDevice(card[0].id));
    }

    void run(const int32_t *ids,int t,int64_t pos,bool logits,bool queue=false) {
        require(t>=1 && t<=chunk && pos>=0 && uint64_t(pos)+t<=card[0].w.ctx && (pos==0 || pos==cursor),
                "non-contiguous or out-of-range context");
        for(int i=0;i<t;++i) require(ids[i]>=0 && ids[i]<vocab,"invalid token id");
        Card& first=card[0];
        auto s=first.stream;
        check(cudaSetDevice(first.id));
        check(cudaMemcpyAsync(first.w.ids,ids,t*sizeof(int32_t),cudaMemcpyHostToDevice,s));
        embed(first.w,embedding,t,s);
        int current=0;
        for(const auto& l:blocks) {
            auto& c=card[l.device];
            if(l.device!=current) {
                check(cudaStreamSynchronize(s));
                check(cudaSetDevice(c.id));
                check(cudaMemcpyPeerAsync(c.w.res,c.id,first.w.res,first.id,size_t(t)*3*width*sizeof(float),c.stream));
                // The source residual may be reused as soon as this handoff finishes.
                // Let the first GPU read the next chunk while the second finishes this one.
                if (queue) check(cudaStreamSynchronize(c.stream));
                s=c.stream; current=l.device;
            }
            if(pos==0 && l.state) check(cudaMemsetAsync(l.state,0,state_size*sizeof(float),s));
            forward(l,c.w,int(pos),t,s);
            check(cudaGetLastError());
        }
        auto& last=card[current];
        if(queue) {
            cursor=pos+t;
            check(cudaSetDevice(first.id));
            return;
        }
        if(logits) output(last.w,final,head,s);
        check(cudaStreamSynchronize(s));
        check(cudaSetDevice(first.id));
        if(current && logits) {
            check(cudaMemcpyPeerAsync(first.w.logits,first.id,last.w.logits,last.id,vocab*sizeof(float),first.stream));
            check(cudaStreamSynchronize(first.stream));
        }
        cursor=pos+t;
    }
    Result prefill_chunk(const model::PrefillRequest& r) override {
        try {
            for(int n=0;n<r.n_tokens;) {
                if(r.stop && r.stop()) return {Status::Refused,"prompt cancelled"};
                int t=std::min(chunk,r.n_tokens-n);
                if (cards==2 && r.n_tokens-n>t) {
                    run(r.tokens+n,t,r.pos+n,false,true);
                    n+=t;
                    t=std::min(chunk,r.n_tokens-n);
                }
                run(r.tokens+n,t,r.pos+n,false);
                n+=t;
                if(r.progress) r.progress(n);
            }
            return {};
        } catch(const std::exception& e) {return {Status::Error,e.what()};}
    }
    Result set_logit_bias(const float* bias) override {
        std::string err;
        if(!draws.set_bias(bias,card[0].stream,err)) return {Status::Error,err};
        return {};
    }
    Result resample_row(int row,const uint32_t *mask,const float *bias,int32_t& id) override {
        std::string err;
        if(row!=0 || !rows.logits || !draws.redraw(rows,row,sampler,mask,bias,true,pick,&id,err))
            return {Status::Error,err.empty()?"invalid head row":err};
        return {};
    }
    Result copy_logits(int row,float *dst) override {
        if(row || !rows.logits || cudaMemcpy(dst,rows.logits,vocab*sizeof(float),cudaMemcpyDeviceToHost)!=cudaSuccess)
            return {Status::Error,"cannot read head row"};
        return {};
    }
    Result decode_window(const model::DecodeRequest& r) override {
        try {
            require(r.n_tokens==1,"draft windows unsupported");
            run(r.tokens,1,r.pos,true);
            auto& c=card[0];
            if(r.history_len>history_cap) {
                history_cap=int(std::max<int64_t>(r.history_len,c.w.ctx));
                history=c.make<int32_t>(history_cap);
            }
            if(r.history_len>0) check(cudaMemcpyAsync(history,r.history,r.history_len*sizeof(int32_t),cudaMemcpyHostToDevice,c.stream));
            sampler=r.sampling ? *r.sampling : kernels::SamplerParams{};
            if(!r.sampling) sampler.greedy=true;
            rows={c.w.logits,c.stream,history,r.history_len,nullptr};
            if(r.logits) {
                auto rc=copy_logits(0,r.logits);
                if(!rc.ok()) return rc;
            }
            if(r.next_token || r.row_tokens) {
                int32_t token=0;
                auto rc=resample_row(0,nullptr,nullptr,token);
                if(!rc.ok()) return rc;
                if(r.next_token) *r.next_token=token;
                if(r.row_tokens) r.row_tokens[0]=token;
            }
            return {};
        } catch(const std::exception& e) {return {Status::Error,e.what()};}
    }
};
class Loaded final: public model::LoadedModel {
    model::ModelDesc d=description();
    int64_t window=0;
public:
    const model::ModelDesc& desc() const override {return d;}
    int64_t context() const override {return window;}
    Result plan(const model::LoadRequest& req,core::LoadPlan& plan,Sessions& sessions) override {
        try {
            window=req.max_context;
            auto s=std::make_unique<NanoSession>();
            s->init(req,plan);
            sessions.push_back(std::move(s));
            return {};
        } catch(const std::exception& e) {return {Status::Error,e.what()};}
    }
    Result attach(const model::LoadRequest&,Sessions&) override {return {};}
};
class Adapter final: public model::ModelAdapter {
public:
    const char* arch() const override {return "mistral5";}
    std::string validate(const GgufFile& g) const override {return validate_file(g);}
    model::ModelDesc describe(const GgufFile&) const override {return description();}
    std::unique_ptr<model::LoadedModel> make_model() const override {return std::make_unique<Loaded>();}
    model::TokenizerSpec tokenizer_spec() const override {return {"tokenizer.ggml.tokens","mistral5"};}
    model::TokenNames token_names() const override {return {{"</s>"},"[INST]","","","",""};}
    PreTokenizer pretokenizer() const override {return {"mistral5",program::tokenizer::case_bpe::split<true>,true};}
    program::grammar::ToolForm tool_form() const override {return {};}
    int max_slots() const override {return 1;}
    program::GpuModes gpu_modes() const override {return {0,2,0};}
    model::KvFormats kv_formats() const override {return {{"bf16"}};}
    int planned_spec(const program::CommonOptions&) const override {return 0;}
    std::optional<int> finish_flags(program::CommonOptions& o) const override {
        if(auto code=model::check_kv(kv_formats(),o.kv,"basalt mistral5")) return code;
        o.kv="bf16";
        o.spec=0;
        return std::nullopt;
    }
};
}  // namespace
std::unique_ptr<model::ModelAdapter> make_adapter() {return std::make_unique<Adapter>();}
}  // namespace basalt::models::mistral5

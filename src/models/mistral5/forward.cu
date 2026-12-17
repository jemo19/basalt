#include "nano.hpp"
#include <cuda_bf16.h>
#include "mixers.cuh"
#include "placement.cuh"
#include <stdexcept>

namespace basalt::models::mistral5 {
namespace {
using BF = __nv_bfloat16;
constexpr float eps = 1e-5f;

__device__ float reduce(float x) {
    for (int j = 16; j; j >>= 1) x += __shfl_down_sync(0xffffffff, x, j);
    return x;
}
__global__ void lookup(float *res, const BF *w, const int *ids) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    const int t = blockIdx.y;
    float x = __bfloat162float(w[uint64_t(ids[t]) * width + i]);
    for (int j = 0; j < 3; ++j) res[(3*t+j)*width+i] = x;
}
template<int Batch>
__global__ void product(float *out, const BF *w, const float *x, int rows, int cols, int count) {
    int r = blockIdx.x * 8 + threadIdx.x / 32;
    if (r >= rows) return;
    int t = blockIdx.y * Batch;
    float acc[Batch]{};
    for (int i = threadIdx.x % 32; i < cols/4; i += 32) {
        auto a = reinterpret_cast<const __nv_bfloat162*>(w + uint64_t(r)*cols)[2*i];
        auto b = reinterpret_cast<const __nv_bfloat162*>(w + uint64_t(r)*cols)[2*i+1];
        float2 f = __bfloat1622float2(a), g = __bfloat1622float2(b);
        #pragma unroll
        for (int j=0; j<Batch; ++j) {
            if (t+j>=count) break;
            float4 v = reinterpret_cast<const float4*>(x + (t+j)*cols)[i];
            acc[j] += f.x*v.x + f.y*v.y + g.x*v.z + g.y*v.w;
        }
    }
    #pragma unroll
    for (int j=0; j<Batch; ++j) {
        if (t+j>=count) break;
        float v = reduce(acc[j]);
        if (threadIdx.x%32 == 0) out[(t+j)*rows+r] = v;
    }
}
void mm(float *y, const void *w, const float *x, int rows, int cols, int t, cudaStream_t s) {
    const auto *a=static_cast<const BF*>(w);
    if (t<4) product<1><<<dim3((rows+7)/8,t),256,0,s>>>(y,a,x,rows,cols,t);
    else product<8><<<dim3((rows+7)/8,(t+7)/8),256,0,s>>>(y,a,x,rows,cols,t);
}
void read(float *x, float *res, const Residual& a, int t, cudaStream_t s) {
    wr_read_rms_kernel<<<t,768,0,s>>>(x,res,a.read,a.norm,t,width,3,eps);
}
void write(float *res, float *x, float *add, const Residual& a, int t, cudaStream_t s) {
    wr_write_kernel<<<dim3(12,t),256,0,s>>>(res,x,add,a.write,a.retain,t,width,3,0.1f);
}

// Decode E2M1 directly. A constant-memory lookup serializes lanes with distinct codes.
__device__ __forceinline__ float e2m1(unsigned x) {
    const unsigned m=x&7;
    const unsigned magnitude=m<2 ? m*(126u<<23) : (252u+m)<<22;
    return __uint_as_float(magnitude | ((x&8)<<28));
}
template<int N>
__device__ float dot(const unsigned char *row, const float *x) {
    float r = 0;
    for (int i=threadIdx.x%32; i<N/32; i+=32) {
        const unsigned char *q = row+i;
        float v = 0;
        #pragma unroll
        for (int j=0; j<16; ++j) {
            unsigned a=q[(j+1)*(blob/17)];
            v += x[j*(N/32+1)+i]*e2m1(a)+x[(j+16)*(N/32+1)+i]*e2m1(a>>4);
        }
        r += v*__uint_as_float(unsigned(q[0])<<23);
    }
    return reduce(r);
}
template<bool Up>
__global__ void projection(float *out, const float *x, const unsigned char *gpu,
        const unsigned char *stage, const int *ids, const Plan *plan, int slots) {
    constexpr int n=Up?768:4096, m=Up?4096:768;
    int k=blockIdx.y, r=blockIdx.x*8+threadIdx.x/32, e=plan->location[ids[k]];
    auto w = e<slots ? gpu+uint64_t(e)*blob : stage+uint64_t(e-slots)*blob;
    auto row=w+(Up ? 0 : blob/34)+r*(n/32);
    __shared__ float input[n+32];
    auto src=x+n*(Up?k/top:k);
    for(int i=threadIdx.x;i<n;i+=256) input[(i%32)*(n/32+1)+i/32]=src[i];
    __syncthreads();
    float v=dot<n>(row,input);
    if (!(threadIdx.x%32)) out[k*m+r]=Up?clamp_sqreluf(v,16):v;
}
__global__ void transpose_latent(float *dst, const float *src) {
    int i=blockIdx.x*256+threadIdx.x;
    dst[blockIdx.y*768+(i%32)*24+i/32]=src[blockIdx.y*768+i];
}

// A warp consumes one expert row for up to group_rows routes using that expert.
// Both input matrices put equal positions in adjacent MXFP4 blocks side by side.
template<bool Up>
__global__ void grouped(float *out, const float *x, const unsigned char *gpu,
                        const unsigned char *stage, const Plan *plan, int slots) {
    constexpr int n=Up?768:4096, m=Up?4096:768;
    const int g=blockIdx.y;
    if (g>=plan->groups) return;
    int e=plan->group_expert[g], first=plan->first[g], end=plan->end[e];
    int slot=plan->location[e];
    auto w=slot<slots ? gpu+uint64_t(slot)*blob : stage+uint64_t(slot-slots)*blob;
    int r=blockIdx.x*8+threadIdx.x/32;
    auto row=w+(Up ? 0 : blob/34)+r*(n/32);
    int routes[group_rows];
    float sum[group_rows]{};
    #pragma unroll
    for(int j=0;j<group_rows;++j) routes[j]=first+j<end ? plan->sorted[first+j] : -1;
    for (int i=threadIdx.x%32; i<n/32; i+=32) {
        float acc[group_rows]{};
        #pragma unroll 4
        for (int c=0; c<16; ++c) {
            unsigned a=row[i+(c+1)*(blob/17)];
            float lo=e2m1(a), hi=e2m1(a>>4);
            #pragma unroll
            for (int j=0;j<group_rows;++j) {
                if(routes[j]<0) break;
                auto input=x+n*(Up?routes[j]/top:routes[j])+i;
                acc[j]+=input[c*(n/32)]*lo+input[(c+16)*(n/32)]*hi;
            }
        }
        float scale=__uint_as_float(unsigned(row[i])<<23);
        #pragma unroll
        for(int j=0;j<group_rows;++j) sum[j]+=acc[j]*scale;
    }
    #pragma unroll
    for(int j=0;j<group_rows;++j) {
        if(routes[j]<0) break;
        float v=reduce(sum[j]);
        if (!(threadIdx.x%32)) {
            if (Up) out[routes[j]*m+(r%32)*(m/32)+r/32]=clamp_sqreluf(v,16);
            else out[routes[j]*m+r]=v;
        }
    }
}
__global__ void combine(float *out, const float *down, const float *weights) {
    int i=blockIdx.x*256+threadIdx.x, t=blockIdx.y;
    float v=0;
    for(int j=0;j<top;++j) v+=weights[t*top+j]*down[(t*top+j)*768+i];
    out[t*768+i]=v;
}
void gdp(const Block& l, Work& b, int t, cudaStream_t s) {
    mm(b.q,l.q,b.x,3072,width,t,s);
    mm(b.k,l.k,b.x,9216,width,t,s);
    mm(b.v,l.v,b.x,4608,width,t,s);
    mm(b.d,l.decay,b.x,24,width,t,s);
    mm(b.b,l.beta,b.x,72,width,t,s);
    mm(b.g,l.gate,b.x,1536,width,t,s);
    conv1d_silu_kernel<<<12,256,0,s>>>(b.qc,l.qh,nullptr,b.q,l.qc,t,3072,4);
    conv1d_silu_kernel<<<36,256,0,s>>>(b.kc,l.kh,nullptr,b.k,l.kc,t,9216,4);
    conv1d_silu_kernel<<<18,256,0,s>>>(b.vc,l.vh,nullptr,b.v,l.vc,t,4608,4);
    gdp_scan_kernel<<<24,64,0,s>>>(b.o,l.state,nullptr,b.qc,b.kc,b.vc,b.d,b.b,l.a,l.dt,t,24,24,128,64,3,0.f);
    gdp_gated_rms_kernel<<<dim3(24,t),256,0,s>>>(b.m,b.o,b.g,l.onorm,t,24,64,eps);
    mm(b.y,l.o,b.m,width,1536,t,s);
}

void attention(const Block& l, Work& b, int pos, int t, cudaStream_t s) {
    mm(b.q,l.q,b.x,4096,width,t,s);
    mm(b.k,l.k,b.x,256,width,t,s);
    mm(b.v,l.v,b.x,256,width,t,s);
    BF *k=static_cast<BF*>(l.keys), *v=static_cast<BF*>(l.values);
    kv_store_kernel<<<dim3(1,t),256,0,s>>>(k,v,b.k,b.v,t,256,pos,nullptr);
    mm(b.kc,l.ik,b.x,128,width,t,s);
    layernorm_kernel<<<t,256,0,s>>>(l.index,b.kc,l.ikn,l.ikb,t,128,pos,nullptr,1e-6f);
    if (pos+t>2048) {
        layernorm_kernel<<<t,256,0,s>>>(b.m,b.x,l.iqn,l.iqb,t,width,0,nullptr,1e-6f);
        mm(b.qc,l.iq,b.m,512,width,t,s);
        mm(b.b,l.iw,b.x,4,width,t,s);
        // Bound the scratch matrix by a small tile independently of the prompt batch.
        for (int row=0; row<t; row+=score_rows) {
            int n=t-row < score_rows ? t-row : score_rows;
            dsa_scores_kernel<<<dim3(128,n),256,0,s>>>(b.scores,b.qc+row*512,b.b+row*4,
                l.index,n,pos+row,nullptr,4,128,2048,b.ctx);
            dsa_topk_kernel<<<n,256,0,s>>>(b.sel+row*2048,b.scores,n,pos+row,nullptr,2048,b.ctx);
        }
    }
    attn_nope_mqa_kernel<<<dim3(16,t),256,0,s>>>(b.o,b.q,k,v,b.sel,t,pos,nullptr,16,1,256,2048);
    mm(b.y,l.o,b.o,width,4096,t,s);
}
}  // namespace

void embed(Work& b, const void *w, int t, cudaStream_t s) {
    lookup<<<dim3(12,t),256,0,s>>>(b.res,static_cast<const BF*>(w),b.ids);
}
void output(Work& b,const Residual& final,const void *w,cudaStream_t s) {
    read(b.x,b.res,final,1,s);
    mm(b.logits,w,b.x,vocab,width,1,s);
}
static void checked(cudaError_t status) {
    if (status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
void forward(const Block& l, Work& b, int pos, int t, cudaStream_t s) {
    unsigned char *stage=b.stage+(t==1 ? l.offset*blob : 0);
    if (l.router) {
        wr_read_rms_kernel<<<t,768,0,s>>>(b.r,b.res,l.shortcut,l.scnorm,t,width,3,eps);
        mm(b.f,l.router,b.r,512,width,t,s);
        moe_router_kernel<<<t,256,0,s>>>(b.ids,b.weights,b.f,l.bias,t,512,10,false,3.16f);
        place<<<1,experts,0,s>>>(l.cache,b.plan,b.ids,t*top,l.slots,t==1 ? l.bonus : 0,pos==0);
        // The shortcut router reads the input residual. Transfer its distinct misses
        // while the main stream computes the mixer and the shared expert.
        checked(cudaEventRecord(b.ready,s));
        checked(cudaStreamWaitEvent(b.transfer,b.ready));
        gather<<<dim3(128,t*top<experts ? t*top : experts),256,0,b.transfer>>>(stage,l.gpu,l.ram,b.plan,l.slots);
        checked(cudaEventRecord(b.done,b.transfer));
        mm(b.latent,l.down,b.r,768,width,t,s);
    }
    if (l.kind!='-') {
        read(b.x,b.res,l.attn,t,s);
        if (l.kind=='M') gdp(l,b,t,s);
        else attention(l,b,pos,t,s);
        write(b.res,b.y,nullptr,l.attn,t,s);
    }
    if (!l.w1) return;
    read(b.x,b.res,l.ffn,t,s);
    const int h=l.router?4096:12288;
    mm(b.f,l.w1,b.x,h,width,t,s);
    sqrelu_kernel<<<t*h/256,256,0,s>>>(b.f,t*h,16);
    mm(b.shared,l.w2,b.f,width,h,t,s);
    if (!l.router) {
        write(b.res,b.shared,nullptr,l.ffn,t,s);
        return;
    }
    checked(cudaStreamWaitEvent(s,b.done));
    if(t>=64) {
        int groups=t*top/group_rows+experts;
        transpose_latent<<<dim3(3,t),256,0,s>>>(b.f,b.latent);
        grouped<true><<<dim3(512,groups),256,0,s>>>(b.hidden,b.f,l.gpu,stage,b.plan,l.slots);
        grouped<false><<<dim3(96,groups),256,0,s>>>(b.k,b.hidden,l.gpu,stage,b.plan,l.slots);
    } else {
        projection<true><<<dim3(512,t*top),256,0,s>>>(b.hidden,b.latent,l.gpu,stage,b.ids,b.plan,l.slots);
        projection<false><<<dim3(96,t*top),256,0,s>>>(b.k,b.hidden,l.gpu,stage,b.ids,b.plan,l.slots);
    }
    combine<<<dim3(3,t),256,0,s>>>(b.m,b.k,b.weights);
    rmsnorm_kernel<<<t,256,0,s>>>(b.x,b.m,l.rnorm,t,768,0,eps);
    mm(b.y,l.up,b.x,width,768,t,s);
    write(b.res,b.y,b.shared,l.ffn,t,s);
}
}  // namespace basalt::models::mistral5

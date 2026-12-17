// Standalone device test. See docs/models/mistral5.md for the nvcc invocation.
#include "nano.hpp"
#include "placement.cuh"
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>

using namespace basalt::models::mistral5;

static void check(cudaError_t rc) {
    if (rc!=cudaSuccess) {
        std::fprintf(stderr,"%s\n",cudaGetErrorString(rc));
        std::exit(2);
    }
}
static void require(bool valid) {
    if (!valid) std::exit(1);
}
int main() {
    Directory *d;
    Plan *p;
    int *ids;
    check(cudaMallocManaged(&d,sizeof(*d)));
    check(cudaMallocManaged(&p,sizeof(*p)));
    check(cudaMallocManaged(&ids,chunk*top*sizeof(int)));
    check(cudaMemset(p,0,sizeof(*p)));
    for (int base: {0, 20, 31, 46, 80, 127, 511, 512}) {
        const int extra=std::min(experts-base,32);
        std::array<int,experts> slots{};
        slots.fill(-1);
        for (int step=0;step<160;++step) {
            // Warm common experts, then demand ten rare experts in single-row mode.
            // Alternate single rows and multi-row prompts that reuse their spill space.
            int t=step==0 ? chunk : step%17==0 ? 79 : step%11==0 ? 15 : 1;
            auto n=t*top;
            int cap=t==1 ? base+extra : base;
            if (t!=1) std::fill(slots.begin()+base,slots.end(),-1);
            for(int i=0;i<n;++i) ids[i]=step==0 ? i%198 : (490+step*37+i*23)%experts;
            place<<<1,experts>>>(d,p,ids,n,base,t==1 ? extra : 0,step==0);
            check(cudaDeviceSynchronize());
            auto live=slots;
            for(int i=0;i<p->size;++i) {
                int id=p->miss[i], dst=p->location[id];
                require(dst>=0 && dst<(t==1 ? cap : experts));
                live[dst]=id;
            }
            for(int i=0;i<n;++i) {
                int id=ids[i], dst=p->location[id];
                require(dst>=0 && dst<(t==1 ? cap : experts) && live[dst]==id);
            }
            slots.fill(-1);
            for(int i=0;i<experts;++i) {
                int dst=d->slot[i];
                if(dst<0) continue;
                require(dst<cap && slots[dst]<0 && live[dst]==i);
                slots[dst]=i;
            }
            if (t>=64) {
                std::array<bool,chunk*top> seen{};
                require(p->groups<=max_groups);
                for(int j=0;j<p->groups;++j) {
                    int e=p->group_expert[j];
                    int last=std::min(p->end[e],p->first[j]+group_rows);
                    for(int k=p->first[j];k<last;++k) {
                        int idx=p->sorted[k];
                        require(idx>=0 && idx<n && !seen[idx] && ids[idx]==e);
                        seen[idx]=true;
                    }
                }
                require(std::count(seen.begin(),seen.end(),true)==n);
            }
        }
    }
    check(cudaFree(ids));
    check(cudaFree(p));
    check(cudaFree(d));
    std::puts("1280 placement transitions passed");
}

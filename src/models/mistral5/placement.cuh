#pragma once
namespace basalt::models::mistral5 {
// Keep one authoritative copy in mapped, pinned host RAM. Decide on the device so
// the router does not need a CPU rendezvous at each of the 28 MoE layers.
// Each CTA handles one layer and one chunk. Active hits cannot be evicted.
// For other candidates, a decaying count admits re-used experts before one-offs.
__global__ void place(Directory *cache, Plan *plan, const int *ids, int n, int base, int bonus, bool reset) {
    __shared__ unsigned key[experts];
    __shared__ int counts[experts], keep[experts], used[experts], free_id[experts];
    __shared__ int nfree, assigned, pending, spill, rows, groups;
    int e=threadIdx.x;
    counts[e]=keep[e]=used[e]=0;
    if (!e) nfree=assigned=pending=spill=rows=groups=0;
    __syncthreads();
    for (int i=e; i<n; i+=experts) atomicAdd(counts+ids[i],1);
    __syncthreads();
    if (n>=64*top) {
        // Keep original route IDs. Scatter results back to those IDs so the final
        // weighted sum is performed in exactly the router's order.
        int begin=atomicAdd(&rows,counts[e]);
        int batches=(counts[e]+group_rows-1)/group_rows;
        int group=atomicAdd(&groups,batches);
        used[e]=begin;
        plan->end[e]=begin+counts[e];
        for(int j=0;j<batches;++j) {
            plan->group_expert[group+j]=e;
            plan->first[group+j]=begin+j*group_rows;
        }
        __syncthreads();
        if (!e) plan->groups=groups;
        for(int i=e;i<n;i+=experts) plan->sorted[atomicAdd(used+ids[i],1)]=i;
        __syncthreads();
        used[e]=0;
        __syncthreads();
    }
    int slots=base+bonus;
    int old=reset ? -1 : cache->slot[e];
    // Every multi-row pass reclaims the shared spill buffer. No cached pointer
    // into that buffer is valid once a multi-row pass starts.
    if (old>=slots) old=-1;
    unsigned heat=reset ? 0 : cache->heat[e];
    heat=heat-(heat+15)/16 + 64*min(counts[e],256);
    cache->heat[e]=heat;
    bool active=counts[e]!=0;
    // Single-row mode gives this layer a private slice of the staging buffer.
    // All ten routes must fit that slice plus base slots. A low-frequency miss
    // must displace an inactive cache entry, never spill into a sibling slice.
    key[e]=(active || old>=0) ?
        (unsigned(active && (n==top || old>=0))<<31) | (heat<<10) | (unsigned(old>=0)<<9) | e : 0;
    __syncthreads();
    for (int size=2; size<=experts; size*=2) {
        for (int step=size/2; step; step/=2) {
            int other=e^step;
            if (e<other) {
                unsigned a=key[e], b=key[other];
                if ((a<b) != bool(e&size)) {key[e]=b; key[other]=a;}
            }
            __syncthreads();
        }
    }
    if (e<slots && key[e]) keep[key[e]&511]=1;
    __syncthreads();
    if (old>=0 && keep[e]) used[old]=1;
    __syncthreads();
    if (e<slots && !used[e]) free_id[atomicAdd(&nfree,1)]=e;
    __syncthreads();
    int dst=old;
    if (active && old<0) {
        dst=keep[e] ? free_id[atomicAdd(&assigned,1)] : slots+atomicAdd(&spill,1);
        plan->miss[atomicAdd(&pending,1)]=e;
    }
    cache->slot[e]=keep[e] ? dst : -1;
    plan->location[e]=dst;
    __syncthreads();
    if (!e) {
        plan->size=pending;
        int i=n==top ? 0 : 2;
        plan->stats[i]+=n;
        plan->stats[i+1]+=pending;
    }
}
__global__ void gather(unsigned char *stage, unsigned char *gpu, const unsigned char *ram,
                       const Plan *plan, int slots) {
    int k=blockIdx.y;
    if (k>=plan->size) return;
    int e=plan->miss[k], dst=plan->location[e];
    auto from=reinterpret_cast<const uint4*>(ram+uint64_t(e)*blob);
    auto to=dst<slots ? gpu+uint64_t(dst)*blob : stage+uint64_t(dst-slots)*blob;
    // De-interleave 256 consecutive MXFP4 blocks per tile at first upload.
    // Each projection warp can then read one byte of each block in one transaction.
    constexpr unsigned blocks=blob/17;
    __shared__ uint4 tile[272];
    int lane=threadIdx.x;
    for (unsigned i=blockIdx.x; i<blocks/256; i+=gridDim.x) {
        tile[lane]=from[i*272+lane];
        if(lane<16) tile[256+lane]=from[i*272+256+lane];
        __syncthreads();
        const unsigned char *q=reinterpret_cast<const unsigned char*>(tile)+17*lane;
        #pragma unroll
        for(unsigned j=0;j<17;++j) to[j*blocks+256*i+lane]=q[j];
        __syncthreads();
    }
}
}  // namespace basalt::models::mistral5

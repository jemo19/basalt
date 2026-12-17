#pragma once
#include <cuda_runtime.h>
#include <cstdint>

namespace basalt::models::mistral5 {
constexpr int width = 3072, vocab = 262144, chunk = 1024, score_rows = 8, experts = 512, top = 10;
constexpr uint64_t blob = 3342336;
struct Residual {
    const float *read{}, *write{}, *retain{}, *norm{};
};
struct Directory {
    int slot[experts];
    unsigned heat[experts];
};
constexpr int group_rows=8, max_groups=chunk*top/group_rows+experts;
struct Plan {
    int sorted[chunk*top], end[experts], groups, group_expert[max_groups], first[max_groups];
    int location[experts], miss[experts], size;
    unsigned long long stats[4];
};
struct Block {
    char kind{};
    int device{};
    Residual attn, ffn;
    const void *q{}, *k{}, *v{}, *o{}, *beta{}, *decay{}, *gate{};
    const float *a{}, *dt{}, *onorm{}, *qc{}, *kc{}, *vc{};
    float *state{}, *qh{}, *kh{}, *vh{};
    const void *iq{}, *ik{}, *iw{};
    const float *iqn{}, *iqb{}, *ikn{}, *ikb{};
    void *keys{}, *values{};
    float *index{};
    const void *w1{}, *w2{}, *router{}, *down{}, *up{};
    const float *shortcut{}, *scnorm{}, *bias{}, *rnorm{};
    const unsigned char *ram{};
    unsigned char *gpu{};
    Directory *cache{};
    int slots{}, bonus{}, offset{};
};
struct Work {
    cudaStream_t transfer{};
    cudaEvent_t ready{}, done{};
    float *res{}, *x{}, *y{}, *q{}, *k{}, *v{}, *qc{}, *kc{}, *vc{}, *o{}, *g{}, *b{}, *d{}, *m{};
    float *r{}, *f{}, *shared{}, *hidden{}, *weights{}, *latent{}, *logits{}, *scores{};
    int *ids{}, *sel{};
    Plan *plan{};
    unsigned char *stage{};
    uint64_t ctx{};
};
void embed(Work&, const void*, int, cudaStream_t);
void forward(const Block&, Work&, int, int, cudaStream_t);
void output(Work&, const Residual&, const void*, cudaStream_t);
}  // namespace basalt::models::mistral5

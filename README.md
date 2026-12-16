# Basalt · Q5 expert routing and stock controls

15 December 2026 · Two RTX 5070 Ti 16 GiB cards · 250 W each · One session · 524,288 context · INT8 KV · Peer mode · DFlash2 spec 7

**The guarded change passed the paired quality checks.** On the final upstream revision with both cards covering every expert, it increased Unbound Q5 throughput by 9.89% in chat, 4.44% for structured output and 10.24% in prose. OpenUncensored Q5 gained 9.06%, 3.59% and 10.66%. Both independent comparisons in each four-run block moved in the same direction for every Q5 decode fixture. The official NVFP4 pack already used a supported path. Its five final rates changed by −0.48% to +0.53%. The change targets generation. These measurements do not support a consistent prefill gain.

The full published Unbound comparison on the updated sources produced identical top-256 output files. Each scored 92.3464% top-1 agreement with the stock BF16 assistant reference. One additional duplicate on the baseline peer accounted for the only slot difference in that full run. The four final timing processes for that pack had identical primary, peer and duplicate counts. Earlier complete comparisons on official NVFP4 and on OpenUncensored Q5 with either 17 experts off GPU or all experts on GPU were also identical after the guard. The test measures fidelity to a reference distribution. It does not measure refusal behavior, general task accuracy or the effects of abliteration in isolation.

**Possible prefill cost.** Across both orders of the prefill-only retest, Unbound dropped 0.48% at 16,676 tokens and 0.34% at 132,466 tokens. The latter averaged 26.4 ms longer per request. The initial full benchmark also had lower 132K prefill on Unbound (−0.98%). In the first additional block, the roughly 36 ms engine-time increase was in the split stages. All runs used 16,640-token chunks with layers 20–39 on the peer. Small differences in device clocks were observed after the requests. The measurements do not isolate a cause. On OpenUncensored, the three-read block changed by +0.57% at 16,676 and less than 0.01% at 132,466. See the order check for the paired intervals.


## What caused the miss

The original comparison used A, unmodified upstream Basalt, and B, an experimental build with two additional Q5_K down combinations. On the OpenUncensored Q5_K_S pack, 39 layers used Q5_K for all expert projections. The last used Q8_0. With 2,048 requested primary slots, 10,223 of 10,240 experts were present on the two cards. Both engines had the same placement.

[The host planner](https://github.com/jesdga95/basalt/blob/e8dad8639d24630ca001bd697b0d2a633f91bb59/src/models/qwen4exp/decode/expert_dispatch.cpp#L158-L187) can copy a missing expert over PCIe and run it on the GPU. [The device planner](https://github.com/jesdga95/basalt/blob/e8dad8639d24630ca001bd697b0d2a633f91bb59/src/models/qwen4exp/kernels/dec_moe_plan.cuh#L159-L166) sends GPU misses to the CPU. The AVX2 Q5_K dot uses Q8_K activations. The GPU uses Q8_1. Changing the device that evaluates an expert can change the rounded output.

On 321 of the original 417 conversations every logged row matched. The other 96 began with matching rows and then diverged. The original KLD difference exceeded Basalt's paired standard error. Its wider 95% interval included zero. This test does not establish a difference a user would notice, or a cause related to refusal behavior.

### Controlled diagnosis

A diagnostic slice selected 16 conversations from the full reference, including favorable, adverse and unchanged cases. Every row and top choice below covers the full projected stream including intervening turns. This selected slice is for identifying a cause. Only the complete 417 conversations are used to judge quality.

Tracing the grouped path reproduced A exactly and recorded 320 expert transfers to the GPU across three layers (280 in layer 26, 39 in layer 23 and one in layer 1). Suppressing those transfers for the host-planned decode windows reproduced B byte for byte. The weights and placement stayed fixed. No diagnostic changes are in the candidate.

| Comparison | Different rows / 10,653 | Top choice changes |
| --- | ---: | ---: |
| A vs B, 2,048 | 6,851 | 21 |
| A vs B with reproducible mode, 2,048 | 7,649 | 95 |
| A vs B, 2,112 | 0 | 0 |
| A vs C, 2,048 | 0 | 0 |
| A vs C, Unbound fully resident | 0 | 0 |
| D vs E, OpenUncensored at 2,048 | 0 | 0 |
| D vs E, OpenUncensored at 2,112 | 0 | 0 |
| D vs E, official NVFP4 | 0 | 0 |
| D vs E, Unbound Q5 at 3,072 | 0 | 0 |

At 2,112 requested slots, Basalt reported 3,218 primary and 7,103 peer slots. The peer held 81 duplicates. All 10,240 unique experts were in VRAM. The extra primary memory was about 200 MiB. The requested count is a budget measured in maximum-sized blobs. Check actual coverage on each machine.

## Changes and scope

| Build | Git commit | Behavior |
|---|---|---|
| A | `e8dad8639d24630ca001bd697b0d2a633f91bb59` | Unmodified upstream |
| B | `059b988497d9c6f89fdd37185bedbe1cd5e77e32` | First Q5_K dispatch change |
| C | `b63776ddc4a6909d25927176a5186b31fb4462be` | Limits the new planner to full two-card coverage and checks for evictions |
| D | [`edbfb9420b0dd645a6450ba6ae40431ca461ec99`](https://github.com/jesdga95/basalt/commit/edbfb9420b0dd645a6450ba6ae40431ca461ec99) | Updated upstream including the cache map fix |
| E | `fb5f91644158aaa1d7396fa781ee7e8a1135c53e` | Exactly C’s patch applied to D |

C and E check each expert's presence on either card before a window. The change keeps the host planner on partially resident starts and uses the alternate graph during a loan that removes the last GPU copy. It preserves the existing planner for single-card and other unsupported placements. Earlier single-GPU speedups from B cannot be claimed for C. No production service binary or Pi preset was changed.

## Full accuracy results

The [upstream reference](https://huggingface.co/datasets/jesdga/basalt-quality-v2/blob/e14d1967ab5158458babf2b79c894667b6df20f5/qwen4-35b-a3b/ref_qwen4_35b_assistant.safetensors) is stock Qwen4 BF16. A lower KLD and higher top-1 agreement are better. The [default quality rule](https://github.com/jesdga95/basalt/blob/e8dad8639d24630ca001bd697b0d2a633f91bb59/CONTRIBUTING.md#what-every-change-must-include) compares each change to its paired standard error. PPL is also reported. Intervals use 2,000 paired resamples of whole conversations with seed zero. Top-1 changes are percentage points. The reference has 417 conversations and 205,459 assistant targets. The engine returned 256 candidates per projected row. Missing non-target probabilities use the minimum reported log probability. Targets outside that list are excluded from PPL.

### OpenUncensored Q5 at 2,048 · original A vs B

| Metric | Base ± SE | Test ± SE | Δ ± paired SE | 95% interval | Check |
| --- | ---: | ---: | ---: | ---: | --- |
| Mean KLD ↓ | 0.11309698 ± 0.00587601 | 0.11311936 ± 0.00587457 | 0.00002238 ± 0.00001495 | [-0.00000413, 0.00005409] | Outside |
| Top-1 % ↑ | 91.80128 ± 0.31346 | 91.79642 ± 0.31317 | -0.00487 ± 0.00643 | [-0.01734, 0.00777] | Pass |
| PPL ratio ↓ | 1.10124836 ± 0.00576916 | 1.10128147 ± 0.00576730 | 0.00003311 ± 0.00002222 | [-0.00000992, 0.00007621] | Reported |

The engines chose different leading tokens at 168 of 205,459 assistant positions. The full top-256 output files differed.

### Official NVFP4 at 2,048 · A vs B

| Metric | Base ± SE | Test ± SE | Δ ± paired SE | 95% interval | Check |
| --- | ---: | ---: | ---: | ---: | --- |
| Mean KLD ↓ | 0.07158561 ± 0.00382458 | 0.07158561 ± 0.00382458 | 0.00000000 ± 0.00000000 | [0.00000000, 0.00000000] | Pass |
| Top-1 % ↑ | 93.66054 ± 0.25576 | 93.66054 ± 0.25576 | 0.00000 ± 0.00000 | [0.00000, 0.00000] | Pass |
| PPL ratio ↓ | 1.04710200 ± 0.00271714 | 1.04710200 ± 0.00271714 | 0.00000000 ± 0.00000000 | [0.00000000, 0.00000000] | Reported |

The engines chose different leading tokens at 0 of 205,459 assistant positions. Both complete top-256 output files had the same SHA-256.

### OpenUncensored Q5 at 2,112 · A vs C

| Metric | Base ± SE | Test ± SE | Δ ± paired SE | 95% interval | Check |
| --- | ---: | ---: | ---: | ---: | --- |
| Mean KLD ↓ | 0.11287542 ± 0.00585912 | 0.11287542 ± 0.00585912 | 0.00000000 ± 0.00000000 | [0.00000000, 0.00000000] | Pass |
| Top-1 % ↑ | 91.82319 ± 0.31190 | 91.82319 ± 0.31190 | 0.00000 ± 0.00000 | [0.00000, 0.00000] | Pass |
| PPL ratio ↓ | 1.10117744 ± 0.00574969 | 1.10117744 ± 0.00574969 | 0.00000000 ± 0.00000000 | [0.00000000, 0.00000000] | Reported |

The engines chose different leading tokens at 0 of 205,459 assistant positions. Both complete top-256 output files had the same SHA-256.

### OpenUncensored Q5 at 2,048 · A vs C

| Metric | Base ± SE | Test ± SE | Δ ± paired SE | 95% interval | Check |
| --- | ---: | ---: | ---: | ---: | --- |
| Mean KLD ↓ | 0.11309698 ± 0.00587601 | 0.11309698 ± 0.00587601 | 0.00000000 ± 0.00000000 | [0.00000000, 0.00000000] | Pass |
| Top-1 % ↑ | 91.80128 ± 0.31346 | 91.80128 ± 0.31346 | 0.00000 ± 0.00000 | [0.00000, 0.00000] | Pass |
| PPL ratio ↓ | 1.10124836 ± 0.00576916 | 1.10124836 ± 0.00576916 | 0.00000000 ± 0.00000000 | [0.00000000, 0.00000000] | Reported |

The engines chose different leading tokens at 0 of 205,459 assistant positions. Both complete top-256 output files had the same SHA-256.

### Official NVFP4 at 2,048 · A vs C

| Metric | Base ± SE | Test ± SE | Δ ± paired SE | 95% interval | Check |
| --- | ---: | ---: | ---: | ---: | --- |
| Mean KLD ↓ | 0.07158561 ± 0.00382458 | 0.07158561 ± 0.00382458 | 0.00000000 ± 0.00000000 | [0.00000000, 0.00000000] | Pass |
| Top-1 % ↑ | 93.66054 ± 0.25576 | 93.66054 ± 0.25576 | 0.00000 ± 0.00000 | [0.00000, 0.00000] | Pass |
| PPL ratio ↓ | 1.04710200 ± 0.00271714 | 1.04710200 ± 0.00271714 | 0.00000000 ± 0.00000000 | [0.00000000, 0.00000000] | Reported |

The engines chose different leading tokens at 0 of 205,459 assistant positions. Both complete top-256 output files had the same SHA-256.

### Published Unbound Q5 at 3,072 · D vs E

| Metric | Base ± SE | Test ± SE | Δ ± paired SE | 95% interval | Check |
| --- | ---: | ---: | ---: | ---: | --- |
| Mean KLD ↓ | 0.12000389 ± 0.00466718 | 0.12000389 ± 0.00466718 | 0.00000000 ± 0.00000000 | [0.00000000, 0.00000000] | Pass |
| Top-1 % ↑ | 92.34640 ± 0.27939 | 92.34640 ± 0.27939 | 0.00000 ± 0.00000 | [0.00000, 0.00000] | Pass |
| PPL ratio ↓ | 1.06035587 ± 0.00395119 | 1.06035587 ± 0.00395119 | 0.00000000 ± 0.00000000 | [0.00000000, 0.00000000] | Reported |

The engines chose different leading tokens at 0 of 205,459 assistant positions. Both complete top-256 output files had the same SHA-256.

The original settings reruns of C use the earlier A control from the same pack, placement and executable hashes. The raw outputs for A are carried forward. The fully resident Q5 comparison used fresh A and C runs.

## Elastic KV and the following request

Each fresh engine starts with full expert coverage. It generates up to 48 tokens after 512 input tokens, then 510,000, then the original 512 again. Follow-ups repeat the short request three times in the same process. The prompt cache is disabled. Matching letters denote identical generated token sequences across all rows of the same column group. The longer request has its own letters. The evidence contains the full SHA-256 for each sequence.

| Test | Build | Reserve MiB | Primary → after loan | Peer / copies | First | Long | Returns |
|---|---|---:|---:|---:|---|---|---|
| Initial | A | 384 | 3,218 → 2,549 | 7,103 / 81 | a (25) | b (48) | a (25) |
| Initial | C | 384 | 3,218 → 2,562 | 7,103 / 81 | a (25) | b (48) | c (24) |
| Reproducible | A | 384 | 3,218 → 2,543 | 7,103 / 81 | a (25) | d (48) | e (24), e (24), e (24) |
| Reproducible | C | 384 | 3,218 → 2,558 | 7,103 / 81 | a (25) | d (48) | c (24), c (24), c (24) |
| Reserve crossover | A | 356 | 3,218 → 2,563 | 7,103 / 81 | a (25) | b (48) | c (24), c (24), c (24) |
| Reserve crossover | C | 412 | 3,218 → 2,548 | 7,103 / 81 | a (25) | b (48) | a (25), a (25), a (25) |
| Repeat | A | 384 | 3,218 → 2,549 | 7,103 / 81 | a (25) | b (48) | a (25), a (25), a (25) |
| Repeat | C | 384 | 3,218 → 2,562 | 7,103 / 81 | a (25) | b (48) | c (24), c (24), c (24) |
| Match A | A | 384 | 3,218 → 2,549 | 7,103 / 81 | a (25) | b (48) | a (25), a (25), a (25) |
| Match A | C | 410 | 3,218 → 2,549 | 7,103 / 81 | a (25) | b (48) | a (25), a (25), a (25) |
| Match A reproducible | A | 384 | 3,218 → 2,543 | 7,103 / 81 | a (25) | d (48) | e (24), e (24), e (24) |
| Match A reproducible | C | 416 | 3,218 → 2,543 | 7,103 / 81 | a (25) | d (48) | e (24), e (24), e (24) |
| Match C | A | 358 | 3,218 → 2,562 | 7,103 / 81 | a (25) | b (48) | c (24), c (24), c (24) |
| Match C | C | 384 | 3,218 → 2,562 | 7,103 / 81 | a (25) | b (48) | c (24), c (24), c (24) |
| New upstream | D | 384 | 3,218 → 2,549 | 7,103 / 81 | a (25) | b (48) | c (24), c (24), c (24) |
| New upstream | E | 384 | 3,218 → 2,562 | 7,103 / 81 | a (25) | b (48) | c (24), c (24), c (24) |
| New upstream crossover | D | 384 | 3,218 → 2,549 | 7,103 / 81 | a (25) | b (48) | c (24), c (24), c (24) |
| New upstream crossover | E | 410 | 3,218 → 2,549 | 7,103 / 81 | a (25) | b (48) | c (24), c (24), c (24) |

The same command can leave different expert tiers. In the initial and repeated tests the KV expansion took 669 primary slots from A and 656 from C. Both returned identical outputs on the first short and the 510,000-token prompt. The next answer differed. Swapping the direction of the reserve difference also swapped the answers. On the unmodified engine alone, moving the reserve from 384 to 358 MiB reproduced the answer from C at 384 MiB.

The three matched comparisons each retained the same number of slots on both builds. The 2,549-slot and 2,562-slot tests reproduced both original outcomes independently. Reproducible mode budgets memory in 32 MiB increments. Its initial plans were 4,928 and 4,960 MiB free. Adding 32 MiB to the candidate reserve matched the 2,543-slot condition. All five requests in each matched pair produced identical token sequences. The reserve offsets are diagnostic controls specific to these runs.

The guard selected host planning after eviction. Restoring the primary slot count does not guarantee full coverage. The peer has also replaced some experts. These runs test the switch to host planning. They do not demonstrate that the device path became eligible again within the same process.

While these tests were running, upstream [restored the cache’s own residency map when a slot is refilled](https://github.com/jesdga95/basalt/commit/edbfb9420b0dd645a6450ba6ae40431ca461ec99). On the updated builds D and E, the initial short response, long response and all three short returns matched between builds both at 384 MiB and at matched evictions. Each build still chose a different short answer after the long prompt than it did at a fresh start. Upstream changed more than one file between A and D, so this comparison cannot assign the entire effect to that commit. Neither the patch nor this experiment guarantees identical output across different cache histories.

## Performance

Each timing block used fresh starts in ABBA order and a fixed power cap. Prompt inputs have no cache reuse. Two measurements per arm do not establish small changes. Compare passes per second alongside tokens per second because speculative acceptance and response length can vary. The [official NVFP4 pack](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt/tree/e986e975935d96b01f491dd9f9bf4ca9dce112d5) uses an existing path. It checks for side effects. It cannot exercise the Q5 dispatch pairs.

### OpenUncensored Q5 at 2,112 · A vs C

| Fixture | Unit | Base 1 | Test 1 | Test 2 | Base 2 | Base mean | Test mean | Change |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Chat | tok/s | 264.12 | 288.84 | 289.21 | 264.86 | 264.49 | 289.02 | +9.28% |
| Chat | ms/window | 10.55 | 9.65 | 9.63 | 10.52 | 10.53 | 9.64 | -8.49% |
| Chat | passes/s | 94.79 | 103.67 | 103.80 | 95.06 | 94.93 | 103.73 | +9.27% |
| Structured | tok/s | 608.87 | 630.15 | 630.21 | 608.28 | 608.58 | 630.18 | +3.55% |
| Structured | ms/window | 12.15 | 11.74 | 11.74 | 12.17 | 12.16 | 11.74 | -3.43% |
| Structured | passes/s | 82.28 | 85.15 | 85.16 | 82.20 | 82.24 | 85.16 | +3.55% |
| Prose | tok/s | 199.25 | 220.18 | 219.89 | 199.08 | 199.17 | 220.04 | +10.48% |
| Prose | ms/window | 9.87 | 8.93 | 8.95 | 9.88 | 9.88 | 8.94 | -9.49% |
| Prose | passes/s | 101.28 | 111.93 | 111.78 | 101.20 | 101.24 | 111.85 | +10.48% |
| prefill 16676 | tok/s | 11,260.00 | 11,169.50 | 11,191.90 | 11,162.00 | 11,211.00 | 11,180.70 | -0.27% |
| prefill 132466 | tok/s | 17,112.30 | 17,004.60 | 17,004.60 | 16,961.10 | 17,036.70 | 17,004.60 | -0.19% |

### Official NVFP4 · A vs C

| Fixture | Unit | Base 1 | Test 1 | Test 2 | Base 2 | Base mean | Test mean | Change |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Chat | tok/s | 409.38 | 434.72 | 430.37 | 431.75 | 420.57 | 432.54 | +2.85% |
| Chat | ms/window | 7.17 | 6.75 | 6.82 | 6.80 | 6.98 | 6.79 | -2.83% |
| Chat | passes/s | 139.46 | 148.09 | 146.61 | 147.08 | 143.27 | 147.35 | +2.85% |
| Structured | tok/s | 897.63 | 897.85 | 898.19 | 898.90 | 898.27 | 898.02 | -0.03% |
| Structured | ms/window | 8.29 | 8.28 | 8.28 | 8.27 | 8.28 | 8.28 | +0.03% |
| Structured | passes/s | 120.68 | 120.71 | 120.75 | 120.85 | 120.76 | 120.73 | -0.03% |
| Prose | tok/s | 320.71 | 313.30 | 319.00 | 320.44 | 320.58 | 316.15 | -1.38% |
| Prose | ms/window | 6.65 | 6.80 | 6.68 | 6.65 | 6.65 | 6.74 | +1.41% |
| Prose | passes/s | 150.47 | 146.99 | 149.67 | 150.34 | 150.40 | 148.33 | -1.38% |
| prefill 16676 | tok/s | 10,332.10 | 10,045.80 | 10,306.60 | 10,199.40 | 10,265.75 | 10,176.20 | -0.87% |
| prefill 132466 | tok/s | 27,150.20 | 27,161.40 | 27,234.00 | 27,150.20 | 27,150.20 | 27,197.70 | +0.17% |

### Official NVFP4 · A vs C repeat

| Fixture | Unit | Base 1 | Test 1 | Test 2 | Base 2 | Base mean | Test mean | Change |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Chat | tok/s | 430.21 | 418.94 | 429.88 | 429.35 | 429.78 | 424.41 | -1.25% |
| Chat | ms/window | 6.82 | 7.01 | 6.83 | 6.84 | 6.83 | 6.92 | +1.28% |
| Chat | passes/s | 146.56 | 142.72 | 146.44 | 146.26 | 146.41 | 144.58 | -1.25% |
| Structured | tok/s | 891.65 | 897.12 | 897.84 | 900.05 | 895.85 | 897.48 | +0.18% |
| Structured | ms/window | 8.34 | 8.29 | 8.28 | 8.26 | 8.30 | 8.29 | -0.18% |
| Structured | passes/s | 119.87 | 120.61 | 120.70 | 121.00 | 120.44 | 120.66 | +0.18% |
| Prose | tok/s | 317.50 | 315.91 | 317.75 | 315.04 | 316.27 | 316.83 | +0.18% |
| Prose | ms/window | 6.71 | 6.75 | 6.71 | 6.77 | 6.74 | 6.73 | -0.18% |
| Prose | passes/s | 148.96 | 148.22 | 149.08 | 147.80 | 148.38 | 148.65 | +0.18% |
| prefill 16676 | tok/s | 10,003.60 | 10,383.60 | 10,416.00 | 10,364.20 | 10,183.90 | 10,399.80 | +2.12% |
| prefill 132466 | tok/s | 27,056.00 | 27,067.00 | 27,083.60 | 27,194.80 | 27,125.40 | 27,075.30 | -0.18% |

### Official NVFP4 · A vs B

| Fixture | Unit | Base 1 | Test 1 | Test 2 | Base 2 | Base mean | Test mean | Change |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Chat | tok/s | 428.76 | 425.68 | 418.02 | 427.93 | 428.34 | 421.85 | -1.52% |
| Chat | ms/window | 6.85 | 6.90 | 7.02 | 6.86 | 6.85 | 6.96 | +1.55% |
| Chat | passes/s | 146.06 | 145.01 | 142.40 | 145.78 | 145.92 | 143.71 | -1.52% |
| Structured | tok/s | 898.68 | 900.17 | 894.08 | 898.08 | 898.38 | 897.13 | -0.14% |
| Structured | ms/window | 8.28 | 8.26 | 8.32 | 8.28 | 8.28 | 8.29 | +0.14% |
| Structured | passes/s | 120.82 | 121.02 | 120.20 | 120.74 | 120.78 | 120.61 | -0.14% |
| Prose | tok/s | 320.64 | 319.36 | 318.67 | 317.91 | 319.27 | 319.02 | -0.08% |
| Prose | ms/window | 6.65 | 6.67 | 6.69 | 6.70 | 6.68 | 6.68 | +0.08% |
| Prose | passes/s | 150.43 | 149.83 | 149.51 | 149.15 | 149.79 | 149.67 | -0.08% |
| prefill 16676 | tok/s | 10,383.60 | 10,306.60 | 10,243.20 | 10,325.70 | 10,354.65 | 10,274.90 | -0.77% |
| prefill 132466 | tok/s | 27,346.40 | 27,189.20 | 27,172.50 | 27,189.20 | 27,267.80 | 27,180.85 | -0.32% |

### Unbound Q5 · A vs C

| Fixture | Unit | Base 1 | Test 1 | Test 2 | Base 2 | Base mean | Test mean | Change |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Chat | tok/s | 268.94 | 295.41 | 294.82 | 267.99 | 268.46 | 295.11 | +9.93% |
| Chat | ms/window | 10.31 | 9.39 | 9.41 | 10.35 | 10.33 | 9.40 | -9.03% |
| Chat | passes/s | 96.99 | 106.53 | 106.32 | 96.64 | 96.81 | 106.42 | +9.93% |
| Structured | tok/s | 592.47 | 618.55 | 618.65 | 591.97 | 592.22 | 618.60 | +4.45% |
| Structured | ms/window | 12.25 | 11.74 | 11.73 | 12.26 | 12.26 | 11.73 | -4.26% |
| Structured | passes/s | 81.62 | 85.21 | 85.22 | 81.55 | 81.58 | 85.22 | +4.45% |
| Prose | tok/s | 206.09 | 226.63 | 226.31 | 205.83 | 205.96 | 226.47 | +9.96% |
| Prose | ms/window | 10.02 | 9.11 | 9.13 | 10.03 | 10.03 | 9.12 | -9.06% |
| Prose | passes/s | 99.78 | 109.73 | 109.57 | 99.66 | 99.72 | 109.65 | +9.96% |
| prefill 16676 | tok/s | 8,547.41 | 8,795.36 | 8,735.46 | 8,809.30 | 8,678.35 | 8,765.41 | +1.00% |
| prefill 132466 | tok/s | 16,287.50 | 16,186.00 | 16,273.50 | 16,124.90 | 16,206.20 | 16,229.75 | +0.15% |

### OpenUncensored Q5 · D vs E

| Fixture | Unit | Base 1 | Test 1 | Test 2 | Base 2 | Base mean | Test mean | Change |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Chat | tok/s | 264.13 | 288.28 | 288.24 | 264.49 | 264.31 | 288.26 | +9.06% |
| Chat | ms/window | 10.55 | 9.67 | 9.67 | 10.53 | 10.54 | 9.67 | -8.31% |
| Chat | passes/s | 94.80 | 103.47 | 103.45 | 94.93 | 94.86 | 103.46 | +9.06% |
| Structured | tok/s | 608.30 | 629.83 | 630.04 | 607.88 | 608.09 | 629.93 | +3.59% |
| Structured | ms/window | 12.17 | 11.75 | 11.75 | 12.17 | 12.17 | 11.75 | -3.47% |
| Structured | passes/s | 82.20 | 85.11 | 85.14 | 82.14 | 82.17 | 85.12 | +3.59% |
| Prose | tok/s | 199.23 | 220.50 | 220.56 | 199.34 | 199.28 | 220.53 | +10.66% |
| Prose | ms/window | 9.87 | 8.92 | 8.92 | 9.87 | 9.87 | 8.92 | -9.63% |
| Prose | passes/s | 101.28 | 112.09 | 112.12 | 101.33 | 101.30 | 112.10 | +10.66% |
| prefill 16676 | tok/s | 11,305.80 | 11,176.90 | 11,147.10 | 11,199.50 | 11,252.65 | 11,162.00 | -0.81% |
| prefill 132466 | tok/s | 17,004.60 | 17,033.00 | 17,028.70 | 16,998.10 | 17,001.35 | 17,030.85 | +0.17% |

### Official NVFP4 · D vs E

| Fixture | Unit | Base 1 | Test 1 | Test 2 | Base 2 | Base mean | Test mean | Change |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Chat | tok/s | 428.84 | 428.89 | 426.92 | 431.14 | 429.99 | 427.90 | -0.48% |
| Chat | ms/window | 6.85 | 6.84 | 6.88 | 6.81 | 6.83 | 6.86 | +0.49% |
| Chat | passes/s | 146.09 | 146.10 | 145.44 | 146.87 | 146.48 | 145.77 | -0.49% |
| Structured | tok/s | 899.06 | 895.63 | 898.45 | 898.62 | 898.84 | 897.04 | -0.20% |
| Structured | ms/window | 8.27 | 8.31 | 8.28 | 8.28 | 8.28 | 8.29 | +0.20% |
| Structured | passes/s | 120.87 | 120.41 | 120.79 | 120.81 | 120.84 | 120.60 | -0.20% |
| Prose | tok/s | 317.61 | 320.75 | 317.47 | 320.41 | 319.01 | 319.11 | +0.03% |
| Prose | ms/window | 6.71 | 6.65 | 6.71 | 6.65 | 6.68 | 6.68 | -0.03% |
| Prose | passes/s | 149.01 | 150.49 | 148.95 | 150.33 | 149.67 | 149.72 | +0.03% |
| prefill 16676 | tok/s | 10,218.10 | 10,403.00 | 10,281.10 | 10,357.80 | 10,287.95 | 10,342.05 | +0.53% |
| prefill 132466 | tok/s | 27,178.10 | 27,094.70 | 27,122.40 | 27,100.20 | 27,139.15 | 27,108.55 | -0.11% |

### Published Unbound Q5 · D vs E

| Fixture | Unit | Base 1 | Test 1 | Test 2 | Base 2 | Base mean | Test mean | Change |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Chat | tok/s | 268.51 | 295.18 | 294.67 | 268.27 | 268.39 | 294.93 | +9.89% |
| Chat | ms/window | 10.33 | 9.39 | 9.41 | 10.34 | 10.33 | 9.40 | -9.00% |
| Chat | passes/s | 96.83 | 106.45 | 106.26 | 96.74 | 96.79 | 106.35 | +9.89% |
| Structured | tok/s | 591.92 | 618.45 | 618.33 | 592.30 | 592.11 | 618.39 | +4.44% |
| Structured | ms/window | 12.26 | 11.74 | 11.74 | 12.26 | 12.26 | 11.74 | -4.25% |
| Structured | passes/s | 81.54 | 85.20 | 85.18 | 81.60 | 81.57 | 85.19 | +4.44% |
| Prose | tok/s | 205.82 | 226.68 | 227.09 | 205.80 | 205.81 | 226.89 | +10.24% |
| Prose | ms/window | 10.03 | 9.11 | 9.10 | 10.04 | 10.04 | 9.10 | -9.29% |
| Prose | passes/s | 99.65 | 109.75 | 109.95 | 99.64 | 99.65 | 109.85 | +10.24% |
| prefill 16676 | tok/s | 8,516.85 | 8,443.54 | 8,980.08 | 8,516.85 | 8,516.85 | 8,711.81 | +2.29% |
| prefill 132466 | tok/s | 16,319.60 | 16,087.70 | 16,046.80 | 16,132.70 | 16,226.15 | 16,067.25 | -0.98% |

## Repeated prefill checks on D and E

These are additional prefill-only runs on the final two builds. Each of four fresh processes per block read both input lengths three times with a new prefix for each request, with zero prompt reuse. The first row of each pair uses just the first read of that size per process. The other uses that process’s mean over all three. The first two blocks use baseline, candidate, candidate, baseline. The last block reverses that order. Keep the four processes as the unit of comparison. The repeats within a single process are correlated.

| Pack | Input | Reads | Run 1 | Run 2 | Run 3 | Run 4 | Base mean | Test mean | Δ |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| Unbound | 16,676 | First | 8,613.64 | 8,662.86 | 8,477.89 | 8,730.89 | 8,672.26 | 8,570.38 | -1.17% |
| Unbound | 16,676 | All 3 | 8,251.00 | 8,247.97 | 8,205.76 | 8,253.97 | 8,252.49 | 8,226.87 | -0.31% |
| Unbound | 132,466 | First | 16,239.50 | 16,257.50 | 16,191.90 | 16,459.50 | 16,349.50 | 16,224.70 | -0.76% |
| Unbound | 132,466 | All 3 | 16,206.53 | 16,154.83 | 16,099.70 | 16,190.27 | 16,198.40 | 16,127.27 | -0.44% |
| OpenUncensored | 16,676 | First | 11,267.60 | 11,244.80 | 11,237.20 | 11,351.90 | 11,309.75 | 11,241.00 | -0.61% |
| OpenUncensored | 16,676 | All 3 | 9,865.98 | 9,823.32 | 10,007.26 | 9,852.40 | 9,859.19 | 9,915.29 | +0.57% |
| OpenUncensored | 132,466 | First | 17,046.20 | 17,037.40 | 16,980.60 | 17,017.70 | 17,031.95 | 17,009.00 | -0.13% |
| OpenUncensored | 132,466 | All 3 | 16,974.30 | 16,983.63 | 16,974.80 | 16,984.30 | 16,979.30 | 16,979.22 | -0.00% |
| Unbound BAAB | 16,676 | First | 8,495.16 | 8,856.08 | 8,426.48 | 8,582.60 | 8,641.28 | 8,538.88 | -1.19% |
| Unbound BAAB | 16,676 | All 3 | 8,184.31 | 8,324.02 | 8,174.35 | 8,207.02 | 8,249.18 | 8,195.67 | -0.65% |
| Unbound BAAB | 132,466 | First | 16,237.60 | 16,188.00 | 16,158.30 | 16,449.30 | 16,173.15 | 16,343.45 | +1.05% |
| Unbound BAAB | 132,466 | All 3 | 16,054.30 | 16,184.67 | 16,050.47 | 16,101.23 | 16,117.57 | 16,077.77 | -0.25% |

### Unbound order check

The separate prefill-only check used both ABBA and BAAB with three measurements per prompt length per start. The first 132K measurement changed direction between orders. The averages over all three were lower for the candidate in both orders. Four adjacent process pairs give limited precision. The intervals below are exploratory two-sided 95% paired Student t intervals across process means (three degrees of freedom). They include zero. They do not establish equivalence. Wall time includes the remainder of the native request and can move differently from the reported engine rate.

| Input | Measure | Base | Test | Test − base | Paired interval |
|---:|---|---:|---:|---:|---:|
| 16,676 | Engine tok/s | 8,250.84 | 8,211.27 | -39.57 | [-158.14, +79.00] |
| 16,676 | Wall ms | 2,552.32 | 2,546.57 | -5.74 | [-36.17, +24.68] |
| 132,466 | Engine tok/s | 16,157.98 | 16,102.52 | -55.47 | [-179.21, +68.27] |
| 132,466 | Wall ms | 8,606.50 | 8,632.93 | +26.43 | [-41.66, +94.52] |

## Verified placement

The counts below come from the engine logs in run order. Extra copies on the peer protect against a temporary KV loan. They do not increase the number of distinct experts. A different count of extra copies is disclosed even when the first choice of device is the same.

| Suite | Primary slots | Peer slots | Peer copies | Unique on GPU |
| --- | ---: | ---: | ---: | ---: |
| audit | 3121 | 7102 | 0 | 10223 |
| covered | 3218 | 7102 | 80 | 10240 |
| fit | 3218 | 7103 | 81 | 10240 |
| frozen | 3121 | 7102 | 0 | 10223 |
| headfull | 3218 | 7103 | 81 | 10240 |
| headmixed | 4116 | 6354 | 230 | 10240 |
| headopenbench | 3218 | 7102 | 80 | 10240 |
| headpartial | 3121 | 7102 | 0 | 10223 |
| headpublic | 4116 | 6353 | 229 | 10240 |
| headstock | 2048 | 8812 | 620 | 10240 |
| headstockbench | 2048 | 8811 | 619 | 10240 |
| mixed | 4116 | 6353, 6354 | 229, 230 | 10240 |
| mixedbench | 4116 | 6353 | 229 | 10240 |
| original | 3121 | 7102 | 0 | 10223 |
| partial | 3121 | 7102 | 0 | 10223 |
| prefillopen | 3218 | 7102 | 80 | 10240 |
| prefillq5 | 4116 | 6353 | 229 | 10240 |
| qualcontrol | 2048 | 8811, 8812 | 619, 620 | 10240 |
| qualcurrent | 4116 | 6354, 6353 | 230, 229 | 10240 |
| qualguard | 3218 | 7103 | 81 | 10240 |
| qualpartial | 3121 | 7102 | 0 | 10223 |
| qualstock | 2048 | 8811, 8812 | 619, 620 | 10240 |
| reverseq5 | 4116 | 6353 | 229 | 10240 |
| stockabba | 2048 | 8811 | 619 | 10240 |
| stockguard | 2048 | 8811 | 619 | 10240 |
| stockrepeat | 2048 | 8811 | 619 | 10240 |

## Reproducing the final comparison

| Input | SHA-256 |
|---|---|
| [Unbound Q5_K_M-Paired with Q8 PLE and DFlash2](https://huggingface.co/jdmsadfS/Qwen4-35B-A3B-Unbound-v1.4-Q5-K-M-Basalt) | `1139e27b553873a4cb3bf36332e580e3324c8d5df9b705db4794e855d34e3d43` |
| Official Qwen4-35B-A3B NVFP4 | `09bc931b1a7b8e2544fcc2b9d8c567f72e778fd4b4cbad0d7c21f7a74e3d07c0` |
| OpenUncensored Q5_K_S, layer 39 in Q8 | `8991231a6868b6d8039b214d4e9be95bcf1b5f38b8d5a411291edd300912ed82` |

For the final builds, the filenames in `newhost.sha256` correspond to D and E. `evidence/headpublic` contains the Unbound timing runs, `evidence/headopenbench` the OpenUncensored timing runs and `evidence/headstockbench` the stock timing runs. `evidence/qualcurrent` contains the full Unbound quality run. `evidence/gpuup` includes the separate GPU cache and kernel tests. `headpartial`, `headfull`, `headmixed` and `headstock` use the diagnostic subset. The tests of the new upstream baseline ran after the earlier three builds. Every comparison uses one common baseline within its group.

## Build and reproduction

The two dispatch cases use Q8_0 or Q5_K gate/up with Q5_K down. The original engine and first candidate reproduced the prior eight executable hashes. The guarded build used the same container, toolkit, compile options and working directory. All three CPU tests passed in each build. The coverage helper additionally passed 5,000 randomized loan and recovery trials under ASan and UBSan. The CUDA parity checks passed on one and two GPUs, including isolated groups, changed row positions and the existing NVFP4 check. The synthetic CPU reference uses double precision. The upstream segmented cache test passed on both D and E. The CUDA test commands for E are in `evidence/gpuup/*/command.json`. These checks are separate from the complete model comparison.

| Expert pair, T=3 | Grouped | Fused | Max absolute vs CPU | Worst row-relative vs CPU |
|---|---:|---:|---:|---:|
| Q8_0 / Q5_K | 58.1 µs, 813 GB/s | 60.8 µs, 776 GB/s | 7.55 | 2.117% |
| Q5_K / Q5_K | 42.8 µs, 657 GB/s | 46.6 µs, 603 GB/s | 393.9 | 0.5758% |

The standalone fused kernel was slower on C. These microbenchmarks are from the original guarded build. In E, Q8_0 / Q5_K took 58.1 µs at 812 GB/s grouped and 60.7 µs at 777 GB/s fused. Q5_K / Q5_K took 42.8 µs at 657 GB/s grouped and 46.6 µs at 603 GB/s fused. The parity logs are in `evidence/gpuup`. The complete path also changes scheduling, peer execution and output-head placement. The measured wall times describe that combination. Compare the GPU output with grouped GPU math in the parity logs. All comparisons there were bitwise equal. The absolute CPU differences use synthetic input scales. The GPU comparison to CPU accumulation has a 3% row-relative threshold.

Build the unmodified source at the A revision, then apply `guarded.patch` to A to build C. Use NVIDIA CUDA 13.0.2 development on Ubuntu 24.04, GCC 13 and SM120. The source archives do not contain Git metadata. The native logs report an unknown engine revision. The manifests and Git IDs identify the binaries. The two diagnostic engines are not part of C.

    cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS=qwen4exp -DBUILD_TESTING=ON -DCMAKE_CUDA_ARCHITECTURES=120 -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-13
    cmake --build build --target basalt-bench dec_moe_parity multi_gpu_test qwen4exp_peer_deal_test peer_take_test expert_cache_segmented_test -j7
    ctest --test-dir build --output-on-failure -R '^(multi_gpu_test|qwen4exp_peer_deal_test|peer_take_test)$'

Each `command.json` lists arguments in order. The control bench executable launched both engines. Copy the upstream data directory beside each bin directory. The ABBA test folders are named 1-control, 2-pairs, 3-pairs and 4-control. Only the prefill follow-up labelled reverseq5 reverses this order. The argument vector identifies the actual engine. The path `guard2/bin/basalt` is C and `pairs/bin/basalt` is B. The final comparison uses `upstream/bin/basalt` for D and `newresident/bin/basalt` for E with the corresponding D benchmark. Apply the same `guarded.patch` to D to reproduce E. Device visibility was peer then primary, with peer mode ordered 1,0. For the benchmark fixtures, seed 1234, 384 MiB primary reserve, no adaptive swaps, direct PLE reads and a single serving slot. The timing CSV includes the ABBA generation and prefill metrics. The additional prefill-only runs are in `prefill.csv`. Recompute them with `python3 reads_summary.py` and `python3 uncertainty.py`. The reference SHA-256 is `6ad492ae43420865c5fa0fb73b1fab16a71a2c285f7ed9028a2293cf3dee3957`.

For an independent replay of paired quality results, run `python3 bootstrap.py PREFIX` with NumPy installed. Choose a prefix from the conversation CSV filenames. To rebuild the timing data, run `python3 tabulate.py evidence`. The raw projected rows, model weights and BF16 reference are excluded from this portable archive. The per-conversation CSVs allow estimation without those files. A complete end-to-end rerun of the OpenUncensored case needs the same locally converted pack. The published stock NVFP4 pack is a separate comparison.

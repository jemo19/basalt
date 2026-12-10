# Qwen4-35B-A3B NVFP4 long-prefill placement on two RTX 5070 Ti cards

Two peer configurations of the same Basalt v0.7.2 worker served the same 261,526- and 519,647-token inputs. Both had a 524,288-token context and one slot. Moving a larger share of expert storage to the peer coincided with the worker admitting the peer prompt stage on both inputs. Several settings changed together, including the physical primary, so these measurements establish the effect of the complete profile on this machine.

## Hardware and software

- Linux, Intel Core Ultra 7 265, 64 GB installed RAM. Two 16 GiB RTX 5070 Ti cards capped at 250 W **each**, both links negotiated PCIe 5.0 ×8. NVIDIA's read and write P2P capability checks reported chipset unsupported in both directions. Card A and card B were distinct boards with different stock maximum power limits. Both remained at 250 W during these tests.
- NVIDIA driver 595.99.02, CUDA toolkit 13.0.88. Both arms used the [v0.7.2 revision](https://github.com/jesdga95/basalt/commit/c696074aa19b348df8efcdf2ce5da31f3a61293e) and the same release-build worker, SHA-256 `d3858c84155ff59c1127ed6d6ce5a848e2f14c2af0789fba3a2a592d147aee49`.
- [Pinned stock pack](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt/tree/4fb875b2d5464e9e0db9071a43d78f9786720b03), `Qwen4-35B-A3B-NVFP4.basalt`, 34,384,266,513 bytes, SHA-256 `09bc931b1a7b8e2544fcc2b9d8c567f72e778fd4b4cbad0d7c21f7a74e3d07c0`.

## Cold prompt measurements

A is the release peer policy with the context set to 524,288. B reverses the GPU order, requests 2,048 primary expert slots and a 384 MiB VRAM reserve, selects RAM for the n-gram table, and requests DFlash2 with a seven-token draft. Both use INT8 KV, the same pack, and one active request. The complete server entries are in [A.json](configs/A.json) and [B.json](configs/B.json). Card numbers refer to the visible order. The physical primary was PCI bus 03:00.0 in A and 02:00.0 in B.

| Actual input tokens | Median A prefill, tok/s | Median B prefill, tok/s | Median paired gain (range) | First content, A → B |
|---:|---:|---:|---:|---:|
| 261,526 | 13,605.7 | 22,924.4 | +68.62% (+68.22% to +68.97%) | 19.26 → 11.44 s |
| 519,647 | 13,388.7 | 24,066.8 | +79.70% (+79.48% to +80.63%) | 39.27 → 21.75 s |

One fresh worker was started per arm and repeat. A short warm-up loaded the model. Each worker then saw the larger ledger, a context-overflow check (HTTP 400), and the smaller ledger, in that order. All twelve measured requests reported zero reused tokens. Prefill is the server's prompt rate. First content is measured at the streaming client from the request to its first nonempty content delta. Pair percentages compare A1 with B1, A2 with B2 and A3 with B3. Their range describes three repeat measurements on this host.

Every response contained all 15 planted station/code pairs in the requested order. The grader extracts `NAME = CODE` pairs and permits surrounding prose. The exact prompts, answer texts and expected keys are included. This checks two fixed retrieval inputs. It does not establish general quality parity.

| Order | Run | 519,647 input, tok/s | 261,526 input, tok/s |
|---:|---|---:|---:|
| 1 | A1 | 13,422.2 | 13,627.7 |
| 2 | B1 | 24,119.4 | 22,924.4 |
| 3 | B2 | 24,030.7 | 22,941.3 |
| 4 | A2 | 13,388.7 | 13,605.7 |
| 5 | A3 | 13,324.1 | 13,556.0 |
| 6 | B3 | 24,066.8 | 22,904.9 |

In A the worker placed about 10.7 GiB of experts on the primary and 6.1 GiB on the peer. For both reads it logged that the prompt did not fit the peer's slots and selected the primary for the prompt-layer stage. In B the split was about 3.4 / 13.5 GiB. The peer read layers 20–39 in 14 chunks at 261K and 29 chunks at 519K in the first pair. The per-request routing lines are included for every repeat. Routed token counts in those lines are five below the client-reported full input counts.

The 16.9 GiB figure accounts for expert weights across both cards. On B1, the elastic KV log reports an additional 5,948 MiB when it backed 519,780 cells. The peer temporarily lent 4,096 expert slots for the larger read. Those slots reuse the expert allocation. Peak total VRAM and a 1M context were outside this comparison.

## Separate native decode check

The release peer policy here used the community preset's 66,661-token allocation. B used 524,288. These fixture results measure the complete configurations at their respective capacities. The same engine, weights, fixture sequence and seed (1234) were used. Six fresh native runs followed A1, B1, B2, A2, A3, B3.

| Decode workload | Median A, tok/s | Median B, tok/s | Median paired change (range) |
|---|---:|---:|---:|
| Conversation | 346.8 | 361.0 | +4.03% (+3.63% to +4.23%) |
| Structured | 666.4 | 767.4 | +15.15% (+15.09% to +15.46%) |
| Prose | 289.4 | 282.0 | −2.62% (−2.96% to −2.06%) |
| Pooled output tokens / total decode time | 536.0 | 579.5 | +8.10% (+8.00% to +8.18%) |

Prose slowed in every pair. Output lengths can differ between arms. The native JSON files retain token counts, decode durations, acceptance, tokens per window, verify timing and the separate 16K/28K/64K prefill fixtures. This experiment provides evidence for a long-input placement choice on one machine. It leaves the contribution of each setting and performance on other cards, workloads and revisions open.

## Verify or reproduce

1. To verify the archive offline, run `sha256sum -c SHA256SUMS` and `python3 verify.py` in this directory. The verifier extracts fresh answer keys from the compressed request bodies, regrades all twelve saved answers, checks the routing markers, and recomputes paired gains and medians.
2. For HTTP replay, build or install the pinned Basalt release and verify the pack hash. In a copy of each config, set `model` to the absolute path to that pack. Use a fixed visible order for the same two physical GPUs, record their bus IDs and negotiated link widths, and match the measured power limits.
3. Start `bin/basalt serve --config /path/to/A.json`, then run `python3 replay.py` from the evidence directory and save stdout and the worker's stderr. The client uses the local server on port 8080, warms it once, streams the two exact requests and performs the intervening context-overflow probe. End that worker, then repeat with a fresh server for each arm in the recorded order. Verify actual input counts, zero reused tokens, grading and prompt-stage routing when interpreting the timings.
4. For native replay, each `native/*-command.json` contains the recorded argument vector with portable paths. Run it from the release tree with the pack at the indicated path, or substitute absolute paths. Each vector invokes `bin/basalt-bench` directly. Logs are separate for each run.
5. `http/*.json` contains the recorded HTTP metrics and synthetic answers. `http/*.log` contains the verbatim placement and long-read routing lines and selected KV growth lines. `native/*.json` (apart from the command files) contains the benchmark's JSON output with local file paths normalized. `requests/*.json.gz` contains the exact synthetic streaming request bodies.

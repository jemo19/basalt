# Mistral 5 Nano MXFP4 Preview

Experimental text adapter for the [official checkpoint](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/tree/9cd610c3f4de49ebdaed5ca745acee74757713d6).
The artifact requires this fork. Use the CUDA build, a single slot, BF16 KV and two GPUs in split mode.
The upstream stable release lacks this architecture. The validated target is Linux on two Blackwell GPUs.
There is no quality-equivalence claim against a hosted model.

## Build and convert

Use the [source build prerequisites](../../README.md) and a CUDA toolkit with support for the target GPU.
For a build containing just this adapter, run the following at the root of this checkout.

```sh
uv sync --frozen
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBASALT_PYTHON_ENV=OFF -DBUILD_TESTING=OFF -DBASALT_MODELS=mistral5
cmake --build build --target basalt
.venv/bin/python tools/convert/convert.py --checkpoint "$CHECKPOINT" --out "$PACK" --mistral5-extras "$EXTRAS"
```

CHECKPOINT is the directory containing the original consolidated Safetensors shards, params.json, tekken.json and LICENSE.md.
PACK is the new .basalt filename. Omit --mistral5-extras to build only the text pack. EXTRAS is a separate output directory
for vision.safetensors and mtp.safetensors. These optional tensors retain the original names, shapes, dtypes and bytes.
The adapter does not load either sidecar. Redistribution must retain the Mistral license and attribution.

## Placement

The input embedding and early blocks are on the first device. The remaining blocks and output head are on the second.
The split falls before logical position 32 in the hybrid pattern. Exactly 12 and 16 routed layers remain on each side.
The two stages exchange the wide residual and return the output logits for sampling. Prompt chunks can overlap across devices.
A single generated token still follows the dependencies through both stages.

The host stores the full 44.625 GiB expert bank in pinned memory. Leave additional available RAM for startup, the driver
and OS. Device cache capacity is determined after allocating the dense matrices, recurrent state, BF16 attention cache,
FP32 sparse index and scratch. The layer router selects ten of 512 experts. A decaying frequency determines residency.
A device stream copies distinct misses while the owning device runs independent work.
The pack preserves the MXFP4 codes and E8M0 scale bytes. First use reorders bytes for coalesced access.
During prompt processing, groups of rows share the expert matrix and scatter back to the original route order.
During decoding each layer borrows a private part of the idle staging buffer. A multi-row call invalidates borrowed entries.

## Checks and limitations

```sh
nvcc -std=c++17 -O2 -arch=sm_120 src/models/mistral5/placement_test.cu -o build/mistral5-placement-test
build/mistral5-placement-test
uv run --frozen --group test python -m pytest -q tools/convert/test_checkpoint_mistral5.py serve/tests/test_mistral5.py
```

The placement check exercises cold starts, multi-row spills, rare single-row misses, cache bounds and grouped routing.
The text dialect uses Tekken v15, with low, high and max effort. Explicit off uses an empty reasoning prefix.
Only automatic tool choice is supported. No forced-tool grammar, vision, speculative decoding, multiple sessions
or saved-state support is claimed. The maximum window describes allocated capacity. Validate retrieval and memory
under the intended input distribution before relying on a long context.

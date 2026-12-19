# Qwen4 Tensor worker for Basalt 0.10.0

An experimental, unofficial Linux x86-64 build for two NVIDIA Blackwell GPUs (SM 120). It splits Qwen4-35B-A3B across both cards, uses 768-row slices for prompt processing and supports DFlash2 and streamed INT8 KV. It runs alongside the standard Basalt binary.

[Download the worker](https://github.com/jemo19/basalt/releases/download/tensor-v0.10.0-sm120.1/basalt-tensor-0.10.0-linux-x64-sm120.tar.gz) · [Release notes and checksum](https://github.com/jemo19/basalt/releases/tag/tensor-v0.10.0-sm120.1)

## Requirements

- Use the [Basalt 0.10.0 Linux x64 distribution](https://github.com/jesdga95/basalt/releases/tag/v0.10.0) with its Python environment, CUDA 13 cuBLAS and a compatible NVIDIA driver. The worker was rebuilt on Ubuntu 26.04 with GCC 15 and CUDA 13.1. The prebuilt binary requires glibc 2.43 and GLIBCXX_3.4.32. For older systems, use the source instructions below.
- The original build ran on two RTX 5070 Ti 16 GB cards with 64 GB RAM and local NVMe. Free memory matters. The profile allocates a 1,048,576-token window with 131,072 KV positions resident on GPU. It uses one request slot, High reasoning, direct reads for the Q8_0 embedding table and seven draft tokens.
- Download [Unbound v1.4 NVFP4 with its bundled DFlash2 drafter](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-Basalt/tree/379b092470d8424b25ec62049c96654acb3dac1f) separately. Use `Qwen4-35B-A3B-Unbound-NVFP4-PLE-Q8_0.basalt` (SHA-256 `c0021c45376a18fb489c5338aa91b1812fb34bcee4944a1811723d6fe47f5b75`). Other models and GPU configurations are unverified.

## Install

From a fresh, unpacked Basalt 0.10.0 directory, save the worker archive here and check its SHA-256 against the release page. Keep the original `bin/basalt` in place.

```bash
uv sync --frozen
tar -xzf basalt-tensor-0.10.0-linux-x64-sm120.tar.gz
install -m 755 basalt-tensor-0.10.0/bin/basalt-tensor bin/basalt-tensor
cp -n basalt-tensor-0.10.0/tensor.json tensor.json
./bin/basalt-tensor --version
.venv/bin/python -m serve.config_check tensor.json --engine-bin ./bin/basalt-tensor
```

Point `model` in `tensor.json` at the downloaded pack or place it in `models/` beside the config. Check GPU order with `nvidia-smi`. The example uses GPUs `1,0`, with both visible. Then run

```bash
./bin/basalt-tensor serve --config tensor.json
```

The server listens on `127.0.0.1:8080`. Use the model ID `qwen4-unbound-tensor`. To switch back, stop this process and launch the original binary with your previous config.

## Rebuild the worker

The source download is a patch against [Basalt 0.10.0 at a4cfc94f](https://github.com/jesdga95/basalt/tree/a4cfc94f798402d9895a55a68fdd3fafcc6ec429). From the directory containing `tensor.patch`, use a compatible CUDA 13 toolkit, compiler, CMake and Ninja as described in the [upstream build guide](https://github.com/jesdga95/basalt/blob/a4cfc94f798402d9895a55a68fdd3fafcc6ec429/docs/building.md).

```bash
git clone --branch v0.10.0 --depth 1 https://github.com/jesdga95/basalt.git basalt-src
cd basalt-src
git apply --check ../tensor.patch
git apply ../tensor.patch
python3 tools/flags/gen.py --check
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DBASALT_MODELS=qwen4exp -DCMAKE_CUDA_ARCHITECTURES=120 \
  -DBASALT_CUDA_RUNPATH=OFF -DBASALT_PYTHON_ENV=OFF
cmake --build build --target basalt -j 6
```

Install the resulting `basalt-src/bin/basalt` as `bin/basalt-tensor` in the distribution above. This builds only the Qwen4 worker. Keep the existing model files, data directory and Python server.

## Credits

Based on [Basalt](https://github.com/jesdga95/basalt), the [two-card Tensor work in #2402](https://github.com/jesdga95/basalt/pull/2402) at `9cfdec28` and the [streamed KV changes in #3355](https://github.com/jesdga95/basalt/pull/3355) at `a5657736`. This build integrates those changes for 0.10.0 with local slice tuning. See [LICENSE](LICENSE) and [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).

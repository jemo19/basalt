"""Mistral 5 Nano Preview text pack. Keep dense projections BF16 and MXFP4 experts bit exact."""
from __future__ import annotations

import base64
import json
import math
from pathlib import Path
import struct
import tempfile

import numpy as np

import model_sections as S
from checkpoint_experts import mxfp4_rows
from tiktoken_tokenizer import merges, spell

ARCH = "mistral5"
PATTERN = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
BLOB = 2 * 768 * 4096 // 32 * 17


def require(ok, why):
    if not ok:
        raise S.ConvertError(f"Mistral 5 Nano: {why}")


def transport(packed, scale):
    """Adjacent low-first pairs -> ggml's pairs separated by 16, with the source exponent."""
    a = np.frombuffer(packed, dtype=np.uint8).reshape(-1, 16)
    s = np.frombuffer(scale, dtype=np.uint8)
    require(len(a) == len(s) and not np.any(s == 255), "invalid E8M0 scales")
    return mxfp4_rows(a, s.reshape(-1, 1)).tobytes()


def tekken(d):
    t = json.loads((d / "tekken.json").read_bytes())
    cfg = t["config"]
    require(cfg["version"] == "v15" and cfg["default_num_special_tokens"] == 1000, "unknown tokenizer")
    names = {v["rank"]: v["token_str"] for v in t["special_tokens"]}
    ranks = {base64.b64decode(v["token_bytes"], validate=True): v["rank"] for v in t["vocab"]}
    require(sorted(names) == list(range(1000)) and sorted(ranks.values()) == list(range(261144)), "vocabulary")
    require([names[i] for i in (1, 2, 3, 4, 34, 35)] ==
            ["<s>", "</s>", "[INST]", "[/INST]", "[THINK]", "[/THINK]"], "special ids")
    toks = [names[i] for i in range(1000)] + [spell(b) for b in sorted(ranks, key=ranks.get)]
    return {"tokenizer.ggml." + k: v for k, v in dict(
        model="gpt2", pre=ARCH, tokens=toks, token_type=[3]*1000 + [1]*len(ranks), merges=merges(ranks),
        bos_token_id=1, eos_token_id=2, add_bos_token=False, padding_token_id=11, unknown_token_id=0).items()}


def headers(d):
    table = {}
    for f in sorted(d.glob("consolidated-*.safetensors")):
        with f.open("rb") as fp:
            n, = struct.unpack("<Q", fp.read(8))
            require(n < 64 << 20, "oversized header")
            h = json.loads(fp.read(n))
        size = f.stat().st_size
        h.pop("__metadata__", None)
        for name, tensor in h.items():
            a, b = tensor["data_offsets"]
            shape, dtype = tensor["shape"], tensor["dtype"]
            require(name not in table and 0 <= a < b <= size-8-n and all(type(x) is int and x > 0 for x in shape),
                    f"invalid tensor {name}")
            require(b-a == math.prod(shape) * {"BF16": 2, "F32": 4, "U8": 1}[dtype], name)
            table[name] = (f, 8+n+a, b-a, shape, dtype)
    return table


def data(info):
    f, pos, count, _, _ = info
    with f.open("rb") as fp:
        fp.seek(pos)
        b = fp.read(count)
    require(len(b) == count, f"short read in {f.name}")
    return b


def experts(table, layers):
    for layer in layers:
        for expert in range(512):
            for w, rows, cols in (("w1", 4096, 768), ("w2", 768, 4096)):
                key = f"layers.{layer}.experts.{expert}.{w}.weight"
                a, s = table[key], table[key + "_scale"]
                require(a[3:] == ([rows, cols//2], "U8") and s[3:] == ([rows, cols//32], "U8"), key)
                yield transport(data(a), data(s))
        print(f"  layer {layer} complete", flush=True)


GROUPS = {
    "vision": ({"vision_encoder", "vision_language_adapter", "patch_merger", "pre_mm_projector_norm"}, 276),
    "mtp": ({"mtp_linear", "mtp_norm", "mtp_norm_e", "mtp_norm_h", "mtp_layers"}, 2081),
}


def extract(table, out):
    out.mkdir(parents=True, exist_ok=True)
    for label, (roots, count) in GROUPS.items():
        group = {k: v for k, v in table.items() if k.partition(".")[0] in roots}
        require(len(group) == count, f"unexpected {label} tensor count")
        meta = {}
        n = 0
        for name, (_, _, length, shape, dtype) in sorted(group.items()):
            meta[name] = dict(dtype=dtype, shape=shape, data_offsets=[n, n + length])
            n += length
        h = json.dumps(meta, separators=(",", ":")).encode()
        h += b" " * (-len(h) % 8)
        dest = out / (label + ".safetensors")
        with dest.open("xb") as f:
            f.write(struct.pack("<Q", len(h)))
            f.write(h)
            for name in meta:
                f.write(data(group[name]))
        print(label, count, dest.stat().st_size)


def build(a, fingerprint):
    import tokenizer
    d, out = Path(a.checkpoint), Path(a.out)
    cfg = json.loads((d/"params.json").read_bytes())
    require(cfg["hybrid_layer_pattern"] == PATTERN and cfg["dim"] == 3072 and
            cfg["max_position_embeddings"] == 1048576 and cfg["moe"]["experts_fake_quant"] == "mxfp4" and
            cfg["moe"]["num_experts"] == 512 and cfg["moe"]["num_experts_per_tok"] == 10, "unsupported geometry")
    lic = (d/"LICENSE.md").read_bytes()
    require(b"Mistral 5 Ecosystem Open-Weight License" in lic, "missing license")
    require(a.force or not out.exists(), "destination exists")
    table = headers(d)
    if a.mistral5_extras:
        extract(table, Path(a.mistral5_extras))
    layers = [i-1 for i, ch in enumerate(PATTERN) if ch == "E"]
    name = a.name or "Mistral 5 Nano 95B-A7B Preview MXFP4"
    kv = {"general.architecture": ARCH, "general.name": name, "mistral5.block_count": 44,
          "mistral5.context_length": 1048576, "mistral5.embedding_length": 3072,
          "mistral5.expert_count": 512, "mistral5.expert_used_count": 10, "mistral5.vocab_size": 262144,
          "mistral5.expert_feed_forward_length": 4096, "mistral5.layer_pattern": PATTERN,
          "general.license": "mistral-5-ecosystem-open-weight-license", **tekken(d)}
    tens, parts = {}, []
    for k, v in sorted(table.items()):
        if not (k.startswith("layers.") or k in ("tok_embeddings.weight", "output.weight", "norm.weight",
                                                "wide_residual_readout.read_logit")):
            continue
        if ".experts." in k or ".qscale_weight" in k:
            continue
        shape, dt = v[3:]
        require(dt in ("BF16", "F32"), k)
        if dt == "BF16" and (len(shape) < 2 or shape[-1] == 4):
            parts.append((np.frombuffer(data(v), dtype="<u2").astype("<u4") << 16).tobytes())
            dt = "F32"
        else:
            parts.append(v[:3])
        tens[k] = dict(type=dt, type_id=30 if dt == "BF16" else 0, shape=shape[::-1],
                       bytes=int(np.prod(shape)) * (2 if dt == "BF16" else 4))
    partial, w = S.stage_pack(out)
    try:
        w.add_bytes("license", lic)
        with tempfile.TemporaryDirectory() as tmp:
            tokenizer.extract_metadata(kv, Path(tmp))
            for f in sorted((Path(tmp)/"tokenizer").iterdir()):
                if f.is_file():
                    w.add_file("tokenizer/" + f.name, str(f))
        offsets = w.add_parts("gguf", parts)
        for i, rec in enumerate(tens.values()):
            rec["offset"] = offsets[i]
        w.add_bytes("meta", json.dumps(dict(format="basalt", version=2, name=name, arch=ARCH, gguf_kv=kv,
                    tensors=tens, license={"name": "Mistral 5 Ecosystem Open-Weight License"},
                    sources=[dict(path=f.name, size=f.stat().st_size, fingerprint_sha256_first_last_64mib_and_size=fingerprint(f))
                             for f in sorted({v[0] for v in table.values()})]),
                    ensure_ascii=False, separators=(",", ":")).encode())
        layout = "# experts v6: layer gu_type d_type offset blob_bytes (up and down, no gate)\n"
        layout += "".join(f"{l} 39 39 {i*512*BLOB} {BLOB}\n" for i, l in enumerate(layers))
        w.add_bytes("experts.layout", layout.encode())
        n = w.add_chunks("experts", experts(table, layers))
        require(n == 28 * 512 * BLOB, "bad expert section")
        w.close()
        S.publish_pack(partial, out, a.force)
    finally:
        w.f.close()
        partial.unlink(missing_ok=True)

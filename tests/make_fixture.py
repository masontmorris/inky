# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=2.3", "tqdm", "pyyaml", "requests"]
# ///
"""Write a small random-weight inkling2_loop GGUF for native CPU integration tests.

    uv run --script tests/make_fixture.py [--header header.bin] [--out tiny.gguf]

The tokenizer, the special tokens, the layer schedule (24 layers, loop core [6, 18) x 3 passes)
and the tensor name set come from the real checkpoint's GGUF header. Only the widths shrink.
"""

from __future__ import annotations

import argparse
import struct
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import ClassVar

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "native" / "build" / "llama.cpp" / "gguf-py"))

import gguf
from gguf import GGMLQuantizationType as QT
from gguf import GGUFValueType as VT

ARCH = "inkling2_loop"
P = ARCH + "."


@dataclass(frozen=True)
class Dims:
    n_embd: int
    n_head: int
    n_head_kv: int
    head_dim: int
    n_expert: int
    n_expert_used: int
    n_ff_exp: int
    n_rel: int
    n_conv: int
    n_swa: int
    extent: int
    n_vocab_padded: int
    gate_rank: int
    n_layer: int
    core: tuple[int, int]
    swa: tuple[bool, ...]


REAL = Dims(
    n_embd=2304,
    n_head=24,
    n_head_kv=8,
    head_dim=128,
    n_expert=128,
    n_expert_used=8,
    n_ff_exp=1152,
    n_rel=16,
    n_conv=4,
    n_swa=1024,
    extent=1024,
    n_vocab_padded=201024,
    gate_rank=64,
    n_layer=24,
    core=(6, 18),
    swa=tuple(i % 6 != 5 for i in range(24)),
)

# head_dim 128 keeps the Q8_0 KV cache and flash attention legal; 6 heads over 2 KV heads keeps the real 3:1 grouping
TINY = replace(
    REAL,
    n_embd=128,
    n_head=6,
    n_head_kv=2,
    head_dim=128,
    n_expert=8,
    n_expert_used=2,
    n_ff_exp=64,
    n_swa=64,
    extent=256,
    n_vocab_padded=200064,
    gate_rank=16,
)

LOOP_CTRLS = ("q", "k", "v", "ffn")


def layout(d: Dims) -> dict[str, tuple[tuple[int, ...], str]]:
    """GGUF tensor name -> (ggml dims, init kind). Mirrors the create_tensor calls of inkling2.cpp and inkling2-loop.cpp."""
    e, hq, hk = d.n_embd, d.head_dim * d.n_head, d.head_dim * d.n_head_kv
    t: dict[str, tuple[tuple[int, ...], str]] = {
        "token_embd.weight": ((e, d.n_vocab_padded), "embd"),
        "token_embd_norm.weight": ((e,), "norm"),
        "output.weight": ((e, d.n_vocab_padded), "head"),
        "output_norm.weight": ((e,), "norm"),
        "output_res_query.weight": ((e,), "query"),
    }
    for i in range(d.n_layer):
        b = f"blk.{i}."
        swa = d.swa[i]
        t |= {
            b + "attn_q.weight": ((e, hq), "dense"),
            b + "attn_k.weight": ((e, hk), "dense"),
            b + "attn_v.weight": ((e, hk), "dense"),
            b + "attn_output.weight": ((hq, e), "branch"),
            b + "attn_gate.weight": ((e, hq), "dense"),
            b + "attn_q_clip.weight": ((d.head_dim, d.n_head), "clip"),
            b + "attn_sink_proj.weight": ((e, d.n_head), "dense"),
            b + "attn_rel.weight": ((e, d.n_rel * d.n_head), "dense"),
            b + "attn_rel_bias.weight": (
                (d.n_rel, d.n_swa if swa else d.extent),
                "relbias",
            ),
            b + "attn_rel_clip.weight": ((d.n_rel, d.n_head), "clip"),
            b + "attn_k_conv.weight": ((d.n_conv, hk), "conv"),
            b + "attn_v_conv.weight": ((d.n_conv, hk), "conv"),
            b + "attn_post_conv.weight": ((d.n_conv, e), "conv"),
            b + "ffn_post_conv.weight": ((d.n_conv, e), "conv"),
            b + "ffn_res_query.weight": ((e,), "query"),
            b + "ffn_norm.weight": ((e,), "norm"),
            b + "ffn_gate_inp.weight": ((e, d.n_expert), "router"),
            b + "exp_probs_b.bias": ((d.n_expert,), "probs_bias"),
            b + "ffn_gate_up_exps.weight": ((e, 2 * d.n_ff_exp, d.n_expert), "expert"),
            b + "ffn_down_exps.weight": ((d.n_ff_exp, e, d.n_expert), "expert_down"),
        }
        if swa:
            t[b + "attn_norm.weight"] = ((e,), "norm")
        else:
            for n in ("q", "k", "v"):
                t[b + f"attn_{n}_inp_norm.weight"] = ((e,), "norm")
            t[b + "attn_k_conv_proj.weight"] = ((e, d.n_conv * d.n_head_kv), "dense")
            t[b + "attn_v_conv_proj.weight"] = ((e, d.n_conv * d.n_head_kv), "dense")
        if i > 0:
            t[b + "attn_res_query.weight"] = ((e,) if swa else (e, 3), "query")
        if d.core[0] <= i < d.core[1]:
            t[b + "loop_msg_query.weight"] = ((e, len(LOOP_CTRLS)), "query")
            for c in LOOP_CTRLS:
                t[b + f"loop_{c}_ctrl_down.weight"] = ((2 * e, d.gate_rank), "router")
                t[b + f"loop_{c}_ctrl_gain.weight"] = ((d.gate_rank, e), "router")
                t[b + f"loop_{c}_ctrl_forget.weight"] = ((d.gate_rank, e), "router")
    return t


# the dense matrices and the F32-only tensors (convolutions, clips, queries, norms, router) follow the real file;
# the vocabulary and the experts are Q8_0 so the test covers a quantized CPU path
STORAGE = {
    "embd": QT.Q8_0,
    "head": QT.Q8_0,
    "expert": QT.Q8_0,
    "expert_down": QT.Q8_0,
    "dense": QT.F16,
    "branch": QT.F16,
}


def init(
    rng: np.random.Generator, kind: str, dims: tuple[int, ...], d: Dims
) -> np.ndarray:
    shape = dims[::-1]
    normal = lambda std: rng.normal(0.0, std, shape)
    fan_in = dims[0]
    match kind:
        case "query":
            x = normal(1.0 / np.sqrt(d.n_embd))
        case "embd":
            x = normal(1.0)
        case "head":
            x = normal(
                3.0 / np.sqrt(fan_in)
            )  # spread the logits so the argmax survives quantization noise
        case "dense" | "router" | "expert":
            x = normal(1.0 / np.sqrt(fan_in))
        case "branch" | "expert_down":
            x = normal(
                0.03 / np.sqrt(fan_in)
            )  # residual-branch output, small so 84 layer visits stay bounded
        case "norm" | "clip":
            x = 1.0 + normal(0.1)
        case "conv":
            x = normal(1.0 / np.sqrt(d.n_conv))
        case "relbias":
            x = normal(0.5)
        case "probs_bias":
            x = normal(0.01)
        case _:
            raise ValueError(kind)
    return x.astype(np.float32)


class Header:
    """The key-value section and tensor infos of a truncated GGUF."""

    SCALARS: ClassVar = {
        0: "B",
        1: "b",
        2: "H",
        3: "h",
        4: "I",
        5: "i",
        6: "f",
        7: "?",
        10: "Q",
        11: "q",
        12: "d",
    }

    def __init__(self, data: bytes):
        self.d, self.pos = data, 0
        if data[:4] != b"GGUF":
            raise ValueError("not a GGUF file")
        self.pos = 4
        version, n_tensors, n_kv = self.read("I"), self.read("Q"), self.read("Q")
        if version != 3:
            raise ValueError(f"GGUF version {version}")
        self.kv: dict[str, tuple[VT, VT | None, object]] = {}
        for _ in range(n_kv):
            key = self.string()
            vtype = VT(self.read("I"))
            sub, value = self.value(vtype)
            self.kv[key] = (vtype, sub, value)
        self.tensors: dict[str, tuple[tuple[int, ...], int]] = {}
        for _ in range(n_tensors):
            name = self.string()
            dims = tuple(self.read("Q") for _ in range(self.read("I")))
            ggml_type = self.read("I")
            self.read("Q")
            self.tensors[name] = (dims, ggml_type)

    def read(self, fmt: str):
        (v,) = struct.unpack_from("<" + fmt, self.d, self.pos)
        self.pos += struct.calcsize(fmt)
        return v

    def string(self) -> str:
        n = self.read("Q")
        s = self.d[self.pos : self.pos + n].decode("utf-8")
        self.pos += n
        return s

    def value(self, vtype: VT) -> tuple[VT | None, object]:
        if vtype == VT.STRING:
            return None, self.string()
        if vtype == VT.ARRAY:
            sub = VT(self.read("I"))
            return sub, [self.value(sub)[1] for _ in range(self.read("Q"))]
        return None, self.read(self.SCALARS[int(vtype)])


def check_layout(header: Header) -> None:
    """The real layout must reproduce the real header, else the shape rules above are wrong."""
    got = {n: dims for n, (dims, _) in layout(REAL).items()}
    want = {n: dims for n, (dims, _) in header.tensors.items()}
    if got != want:
        missing, extra = (
            sorted(want.keys() - got.keys()),
            sorted(got.keys() - want.keys()),
        )
        wrong = sorted(n for n in got.keys() & want.keys() if got[n] != want[n])
        raise SystemExit(
            f"layout does not reproduce the header: missing {missing[:5]}, extra {extra[:5]}, wrong {wrong[:5]}"
        )
    for key, expect in {
        P + "block_count": REAL.n_layer,
        P + "embedding_length": REAL.n_embd,
        P + "expert_count": REAL.n_expert,
        P + "vocab_size": REAL.n_vocab_padded,
        P + "attention.sliding_window": REAL.n_swa,
        P + "attention.relative_extent": REAL.extent,
        P + "loop.start": REAL.core[0],
        P + "loop.end": REAL.core[1],
        P + "loop.gate_rank": REAL.gate_rank,
    }.items():
        if header.kv[key][2] != expect:
            raise SystemExit(
                f"{key}: header has {header.kv[key][2]}, REAL says {expect}"
            )
    if (
        tuple(bool(x) for x in header.kv[P + "attention.sliding_window_pattern"][2])
        != REAL.swa
    ):
        raise SystemExit("sliding window pattern differs from REAL.swa")


def overrides(d: Dims) -> dict[str, object]:
    heads = lambda n: [n] * d.n_layer
    return {
        "general.name": "Inkling 2 Tiny Random Fixture",
        "general.size_label": "tiny",
        "general.file_type": int(gguf.LlamaFileType.MOSTLY_Q8_0),
        P + "context_length": 4096,
        P + "embedding_length": d.n_embd,
        P + "feed_forward_length": d.n_ff_exp,
        P + "attention.head_count": heads(d.n_head),
        P + "attention.head_count_kv": heads(d.n_head_kv),
        P + "attention.key_length": d.head_dim,
        P + "attention.value_length": d.head_dim,
        P + "attention.key_length_swa": d.head_dim,
        P + "attention.value_length_swa": d.head_dim,
        P + "expert_count": d.n_expert,
        P + "expert_used_count": d.n_expert_used,
        P + "expert_feed_forward_length": d.n_ff_exp,
        P + "vocab_size": d.n_vocab_padded,
        P + "attention.sliding_window": d.n_swa,
        P + "attention.relative_extent": d.extent,
        P + "loop.gate_rank": d.gate_rank,
    }


def build(header: Header, d: Dims, out: Path, seed: int) -> None:
    n_tokens = len(header.kv["tokenizer.ggml.tokens"][2])
    if (
        header.kv[P + "vocab_size_unpadded"][2] != n_tokens
        or not n_tokens <= d.n_vocab_padded
    ):
        raise SystemExit("tokenizer size and vocabulary sizes disagree")
    assert d.head_dim == 128 and d.n_layer == 24
    new = overrides(d)
    writer = gguf.GGUFWriter(out, ARCH)
    for key, (vtype, sub, value) in header.kv.items():
        if key == "general.architecture":
            continue
        if key in new:
            value = new.pop(key)
        writer.add_key_value(key, value, vtype, sub)
    assert not new, f"override keys the header does not have: {sorted(new)}"

    rng = np.random.default_rng(seed)
    shapes = layout(d)
    for name in header.tensors:
        dims, kind = shapes[name]
        data = init(rng, kind, dims, d)
        qt = STORAGE.get(kind, QT.F32)
        if qt == QT.F32:
            writer.add_tensor(name, data)
        elif qt == QT.F16:
            writer.add_tensor(name, data.astype(np.float16))
        else:
            writer.add_tensor(name, gguf.quants.quantize(data, qt), raw_dtype=qt)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def verify(path: Path, header: Header, d: Dims) -> None:
    r = gguf.GGUFReader(path)
    assert r.get_field("general.architecture").contents() == ARCH
    got = {t.name: tuple(int(x) for x in t.shape) for t in r.tensors}
    want = {n: dims for n, (dims, _) in layout(d).items()}
    assert got == want and list(got) == list(header.tensors), (
        "tensor set differs from the real checkpoint's"
    )
    for t in r.tensors:
        x = (
            gguf.quants.dequantize(t.data, t.tensor_type)
            if t.tensor_type not in (QT.F32, QT.F16)
            else t.data
        )
        assert np.isfinite(x).all(), f"{t.name} is not finite"
    assert r.get_field(P + "attention.key_length").contents() == 128
    assert r.get_field(P + "block_count").contents() == 24
    toks, merges = (
        r.get_field("tokenizer.ggml.tokens").contents(),
        r.get_field("tokenizer.ggml.merges").contents(),
    )
    assert (
        toks == header.kv["tokenizer.ggml.tokens"][2]
        and merges == header.kv["tokenizer.ggml.merges"][2]
    )


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--header", type=Path, default=ROOT / "header.bin")
    ap.add_argument("--out", type=Path, default=ROOT / "tiny.gguf")
    ap.add_argument("--seed", type=int, default=20261212)
    args = ap.parse_args()

    with args.header.open("rb") as source:
        header = Header(source.read(16 * 1024 * 1024))
    check_layout(header)
    build(header, TINY, args.out, args.seed)
    verify(args.out, header, TINY)
    print(
        f"{args.out}: {args.out.stat().st_size / 2**20:.1f} MiB, {len(header.tensors)} tensors, "
        f"n_embd {TINY.n_embd}, head_dim {TINY.head_dim}, {TINY.n_layer} layers, loop {TINY.core} x {header.kv[P + 'loop.count'][2]}"
    )


if __name__ == "__main__":
    main()

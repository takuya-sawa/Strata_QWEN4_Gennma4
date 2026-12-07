"""tools/mtp_qwen4_rt.py - the Qwen4 (qwen4exp) MTP draft layer's runtime files, from the MTP sidecar GGUF.

    python tools/mtp_qwen4_rt.py --gguf <Strata>/mtp-Qwen4-35B-A3B-Q8_0.gguf --out <Strata>/mtp-rt

The sidecar (ggml-org/Qwen4-35B-A3B-GGUF's mtp-Qwen4-35B-A3B-Q8_0.gguf) carries one MTP block (`blk.40.*`,
Q8_0 weights).  This converts it to the engine's drafter files, the same three mtp_rt.py writes for
Flash-Next, retargeted to the q4_lite geometry the kernels are compiled for (H 2048, FF 512, 256 experts,
hc 4 x low-rank 256):

  experts.bin   the 256 routed experts in the engine's blob layout (`include/strata/kernels/cpu/expert.hpp`):
                gate/up rows interleaved (2r = gate r, 2r+1 = up r), then the down rows; the Q2_0 codes in one
                plane and the fp16 scales in another.  The sidecar's Q8_0 experts are requantized to Q2_0 with
                `mtp_pack.q2_0` (the per-block MSE scale search mtp_pack.py/mtp_rt.py use).
  dense.bin     every other tensor: the large projections kept Q8_0 (the engine's MMVQ runs them; the sidecar's
                Q8_0 blocks are copied byte for byte - the orientation matches, see below), the hyper-connection
                and router weights converted to BF16, the RMSNorm weights as F32 (plain gammas, no +1).
  dense.txt     one line per tensor: name kind rows cols offset bytes   (kind = q8_0 | bf16 | f32)

Orientations (all verified against the engine's readers):
  * The sidecar's Q8_0 projections store one contiguous Q8_0 row per OUTPUT of the plain matmul (k on ne0, the
    fast axis; rows on ne1), which is exactly the engine's dense.txt Q8_0 layout (rows = n_out, cols = k,
    k % 32 == 0).  They copy straight through.
  * `nextn.eh_proj.weight` is the fused [e_norm; h_norm] input projection (qwen3next.cpp's concat order):
    ne0 = 2N = 4096 is the INPUT, so each of its 2048 output rows splits at column 2048: the first half is
    `fc_embedding`, the second `fc_hidden`, each requantized to its own Q8_0 (N x N).
  * `hc_{attn,ffn}_up` / `nextn.hc_head_up` copy straight through too: the sidecar stores (hc_lr, hc_dim) with
    ne0 = hc_lr fastest, which dequantizes to the flat [hc_dim, hc_lr] (lr contiguous) order the engine's gr
    kernels read (gr.hpp's manifest layout; split engine's hc.cuh indexes the same [D][LR]).
  * `hc_{attn,ffn}_down_inject.weight` is the merged [down; inject] tensor (llama.cpp qwen4exp.cpp
    create_merged; tools/qwen4_unfuse.py splits it the same way): the SLOW axis (260 = lr + hc) splits at
    256, first `input_mix_weight_down.weight` (hc_dim x lr), last `block_inject_weight.weight`
    (hc_dim x hc).  Both halves are converted to BF16 (the engine's gr reads bf16 there).
  * The router (`ffn_gate_inp`) and the shared-expert gate (`ffn_gate_inp_shexp`) are F32 in the sidecar but
    the engine reads them with the bf16() accessor, so they convert f32 -> bf16 (round-to-nearest-even, as
    bf16_bits.hpp).

The sidecar's `output.weight` / `token_embd.weight` (its own head rows and embedding) are NOT written: the
engine binds the draft head from the packed model's native head and the drafter reads the embedding from the
trunk.  `blk.40.indexer.*` are dropped too: the draft layer has dense attention (no indexer state).
"""
from __future__ import annotations
import sys
if sys.platform == "win32":
    sys.modules["_wmi"] = None

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _paths import gguf_lib  # noqa: E402
gguf = gguf_lib()
import strata_quants  # noqa: E402  (tools dir is on sys.path)
from mtp_pack import q2_0, q8_0  # noqa: E402

# q4_lite.hpp: hidden 2048, ff 512, 256 experts top-8, hc 4 x low-rank 256 (the geometry the kernels are compiled for)
H, FF, NE = 2048, 512, 256
LR, HC = 256, 4
BLOB = 3 * (H * FF * 18 // 64)

EXP_GATE = "blk.40.ffn_gate_exps.weight"
EXP_UP = "blk.40.ffn_up_exps.weight"
EXP_DOWN = "blk.40.ffn_down_exps.weight"

# The sidecar's Q8_0 projections that copy straight through (rows = ne1 = n_out, cols = ne0 = k, k % 32 == 0)
Q8_COPY = {
    "blk.40.attn_q.weight": "self_attn.q_proj.weight",
    "blk.40.attn_k.weight": "self_attn.k_proj.weight",
    "blk.40.attn_v.weight": "self_attn.v_proj.weight",
    "blk.40.attn_output.weight": "self_attn.o_proj.weight",
    "blk.40.ffn_gate_shexp.weight": "mlp.shared_expert.gate_proj.weight",
    "blk.40.ffn_up_shexp.weight": "mlp.shared_expert.up_proj.weight",
    "blk.40.ffn_down_shexp.weight": "mlp.shared_expert.down_proj.weight",
}
# Q8_0 -> BF16 (dequantize, then f32 -> bf16 round-to-nearest-even)
BF16 = {
    "blk.40.hc_attn_up.weight": "attn_hyper_connection.input_mix_weight_up.weight",
    "blk.40.hc_ffn_up.weight": "mlp_hyper_connection.input_mix_weight_up.weight",
    "blk.40.nextn.hc_head_up.weight": "hyper_connection_mixer.input_mix_weight_up.weight",
    "blk.40.nextn.hc_head_down.weight": "hyper_connection_mixer.input_mix_weight_down.weight",
}
SPLIT_BF16 = {   # [down rows; inject rows] along the slow axis, split at LR
    "blk.40.hc_attn_down_inject.weight": ("attn_hyper_connection.input_mix_weight_down.weight",
                                          "attn_hyper_connection.block_inject_weight.weight"),
    "blk.40.hc_ffn_down_inject.weight": ("mlp_hyper_connection.input_mix_weight_down.weight",
                                         "mlp_hyper_connection.block_inject_weight.weight"),
}
# F32 -> F32 (plain RMSNorm gammas, raw: Qwen4's norms are not Gemma-style)
F32 = {
    "blk.40.attn_q_norm.weight": "self_attn.q_norm.weight",
    "blk.40.attn_k_norm.weight": "self_attn.k_norm.weight",
    "blk.40.hc_attn_norm.weight": "attn_hyper_connection.hc_norm.weight",
    "blk.40.hc_ffn_norm.weight": "mlp_hyper_connection.hc_norm.weight",
    "blk.40.nextn.hc_head_norm.weight": "hyper_connection_mixer.hc_norm.weight",
    "blk.40.nextn.enorm.weight": "pre_fc_norm_embedding.weight",
    "blk.40.nextn.hnorm.weight": "pre_fc_norm_hidden.weight",
}
# F32 -> BF16 (the engine reads both with the bf16() accessor)
F32_TO_BF16 = {
    "blk.40.ffn_gate_inp.weight": "mlp.gate.weight",
    "blk.40.ffn_gate_inp_shexp.weight": "mlp.shared_expert_gate.weight",
}
DROP = {"output.weight", "token_embd.weight",
        "blk.40.indexer.k_norm.weight", "blk.40.indexer.k_proj.weight",
        "blk.40.indexer.q_norm.weight", "blk.40.indexer.q_proj.weight"}


def f32_of(t) -> np.ndarray:
    """The tensor's values as a contiguous float32 array in ggml element order (ne0 fastest)."""
    x = np.asarray(strata_quants.dequantize(t.data, t.tensor_type))
    return np.ascontiguousarray(x, dtype=np.float32)


def bf16_bytes(x: np.ndarray) -> bytes:
    """f32 -> bf16, round-to-nearest-even, as bf16_bits.hpp: add ((i >> 16) & 1) + 0x7FFF, take the top 16 bits."""
    i = x.view(np.uint32).astype(np.uint64)
    i = (i + ((i >> 16) & 1) + 0x7FFF).astype(np.uint32)
    return (i >> 16).astype("<u2").tobytes()


def blob_of(gate: np.ndarray, up: np.ndarray, down: np.ndarray) -> bytes:
    """gate/up: (FF, H) f32; down: (H, FF) f32.  The interleaving and plane order are `mtp_rt.py`'s blob_of."""
    gub = np.stack([q2_0(gate).reshape(FF, H // 64, 18), q2_0(up).reshape(FF, H // 64, 18)], axis=1)
    inter = gub.reshape(2 * FF, -1, 18)                               # 2r = gate r, 2r+1 = up r
    dnb = q2_0(down).reshape(H, FF // 64, 18)
    parts = [inter[:, :, 2:].tobytes(), dnb[:, :, 2:].tobytes(), inter[:, :, :2].tobytes(), dnb[:, :, :2].tobytes()]
    out = b"".join(parts)
    assert len(out) == BLOB, (len(out), BLOB)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    r = gguf.GGUFReader(a.gguf)
    tens = {t.name: t for t in r.tensors}
    for n in (EXP_GATE, EXP_UP, EXP_DOWN, *Q8_COPY, *BF16, *SPLIT_BF16, *F32, *F32_TO_BF16,
              "blk.40.nextn.eh_proj.weight"):
        if n not in tens:
            sys.exit(f"{a.gguf} has no {n}: is this the Qwen4 MTP sidecar?")

    # ---- experts.bin: the sidecar's Q8_0 experts requantized to the engine's Q2_0 blob layout
    gate = f32_of(tens[EXP_GATE]).reshape(NE, FF, H)
    up = f32_of(tens[EXP_UP]).reshape(NE, FF, H)
    down = f32_of(tens[EXP_DOWN]).reshape(NE, H, FF)
    with open(out / "experts.bin", "wb") as f:
        for e in range(NE):
            f.write(blob_of(gate[e], up[e], down[e]))

    # ---- dense.bin / dense.txt
    lines = []
    off = 0
    put = bytearray()

    def emit(name: str, kind: str, raw: bytes, rows: int, cols: int):
        nonlocal off, put
        pad = (-off) % 256
        put += b"\0" * pad
        off += pad
        put += raw
        off += len(raw)
        lines.append(f"{name} {kind} {rows} {cols} {off - len(raw)} {len(raw)}")

    for src, dst in Q8_COPY.items():
        t = tens[src]
        k, n_out = int(t.shape[0]), int(t.shape[1])          # ne0 = k (Q8_0 block axis), ne1 = n_out
        assert k % 32 == 0 and n_out * k * 34 // 32 == t.data.nbytes, src
        emit(dst, "q8_0", np.ascontiguousarray(t.data).tobytes(), n_out, k)

    # eh_proj: fused [e_norm; h_norm] input projection, ne0 = 2N is the input; split at column N
    eh = f32_of(tens["blk.40.nextn.eh_proj.weight"]).reshape(H, 2 * H)
    emit("fc_embedding.weight", "q8_0", q8_0(eh[:, :H]).tobytes(), H, H)
    emit("fc_hidden.weight", "q8_0", q8_0(eh[:, H:]).tobytes(), H, H)

    for src, dst in BF16.items():
        x = f32_of(tens[src])
        emit(dst, "bf16", bf16_bytes(x), int(tens[src].shape[1]), int(tens[src].shape[0]))

    for src, (dst_d, dst_i) in SPLIT_BF16.items():
        x = f32_of(tens[src]).reshape(int(tens[src].shape[1]), int(tens[src].shape[0]))   # (lr + hc, hc_dim)
        assert x.shape == (LR + HC, HC * H), (src, x.shape)
        emit(dst_d, "bf16", bf16_bytes(np.ascontiguousarray(x[:LR])), H * HC, LR)
        emit(dst_i, "bf16", bf16_bytes(np.ascontiguousarray(x[LR:])), H * HC, HC)

    for src, dst in F32.items():
        x = f32_of(tens[src]).astype(np.float32)
        emit(dst, "f32", x.tobytes(), 1, x.size)

    for src, dst in F32_TO_BF16.items():
        x = f32_of(tens[src]).astype(np.float32)
        emit(dst, "bf16", bf16_bytes(x), 1, x.size)

    (out / "dense.bin").write_bytes(bytes(put))
    (out / "dense.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"experts.bin {NE * BLOB} B, dense.bin {len(put)} B, {len(lines)} tensors -> {out}")
    for l in lines:
        print("  " + l)
    return 0


if __name__ == "__main__":
    sys.exit(main())
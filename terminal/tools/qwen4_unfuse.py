#!/usr/bin/env python3
"""Qwen4-35B-A3B (Unsloth's qwen4exp GGUF) -> the tensor layout this engine reads (Unsloth's Qwen3.8-Flash-Next set).

Qwen4-35B-A3B is the qwen4exp architecture at the q4_lite shape (include/strata/core/geometries/q4_lite.hpp), but its
GGUF is written by a newer llama.cpp converter that merges matmuls reading the same input.  The engine knows the
separate tensors only, so this tool writes one model GGUF where:

  blk.N.attn_qkv_gate        [n_embd, qkv + v]   Q8_0  ->  attn_qkv [n_embd, qkv] + attn_gate [n_embd, v]     (row slices)
  blk.N.hc_{attn,ffn}_down_inject [hc_dim, lr + hc]  ->  hc_*_down [hc_dim, lr] (row slice) + hc_*_inject [hc_dim, hc] F32
  blk.N.ssm_beta_alpha       [n_embd, 2 v_heads] ->  ssm_beta + ssm_alpha [n_embd, v_heads] F32
  blk.1.ple_key / ple_value  BF16                ->  Q8_0 (the native PLE kernel's type, as Unsloth's Flash-Next files)
  blk.1.ple_conv1d           F16                 ->  F32
  blk.40.* (the in-file MTP block)               ->  dropped: block_count 41 -> 40, nextn_predict_layers removed

Every merged tensor is [first rows; second rows] (llama.cpp src/models/qwen4exp.cpp create_merged and its views), and a
quantized row is self-contained, so the slices are exact.  The n-gram table (per_layer_token_embd, the second shard) is
not rewritten: pass that shard to the engine with --ple-gguf.  The model's PLE hash constants stay in the metadata.

The source can be a local file, or a URL with an optional partial local copy of its first bytes (--partial): the bytes
the copy does not hold are read with HTTP range requests, so the source never needs to be on the disk whole.

    python qwen4_unfuse.py --src SHARD1.gguf --out model.gguf
    python qwen4_unfuse.py --url https://.../...-00001-of-00002.gguf --partial SHARD1.part --out model.gguf
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import time
import urllib.request

import numpy as np

T_F32, T_F16, T_Q8_0, T_BF16 = 0, 1, 8, 30
QK8_0, Q8_0_BYTES = 32, 34
BLOCK = {0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24), 8: (32, 34), 10: (256, 84), 11: (256, 110),
         12: (256, 144), 13: (256, 176), 14: (256, 210), 15: (256, 292), 16: (256, 66), 17: (256, 74), 18: (256, 98),
         19: (256, 50), 20: (32, 18), 21: (256, 110), 22: (256, 82), 23: (256, 136), 29: (256, 56), 30: (1, 2)}
GV_U8, GV_I8, GV_U16, GV_I16, GV_U32, GV_I32, GV_F32, GV_BOOL, GV_STR, GV_ARR, GV_U64, GV_I64, GV_F64 = range(13)
SCALAR = {GV_U8: "B", GV_I8: "b", GV_U16: "H", GV_I16: "h", GV_U32: "I", GV_I32: "i", GV_F32: "f", GV_BOOL: "?",
          GV_U64: "Q", GV_I64: "q", GV_F64: "d"}
CHUNK = 8 << 20


def nbytes(ty: int, dims: list[int]) -> int:
    per, size = BLOCK[ty]
    n = 1
    for d in dims:
        n *= d
    if dims[0] % per:
        raise ValueError(f"type {ty}: row of {dims[0]} is not a whole number of blocks")
    return n // per * size


def align(x: int, a: int) -> int:
    return (x + a - 1) // a * a


# ------------------------------------------------------------------ source
class Source:
    """Random access to the source GGUF: a local file, or a URL whose first bytes may be in a partial local copy.
    Remote bytes come in CHUNK-sized pieces on a CHUNK grid, the next PREFETCH pieces fetched in parallel."""

    PREFETCH = 10

    def __init__(self, path: str | None, url: str | None):
        import concurrent.futures
        self.url = url
        self.f = open(path, "rb") if path and os.path.exists(path) else None
        self.local = os.path.getsize(path) if self.f else 0
        self.size = self.local if not url else self._remote_size()
        self.pool = concurrent.futures.ThreadPoolExecutor(max_workers=self.PREFETCH) if url else None
        self.chunks: dict = {}          # chunk index -> Future of its bytes
        self.fetched = 0

    def _remote_size(self) -> int:
        req = urllib.request.Request(self.url, headers={"Range": "bytes=0-0"})
        for attempt in range(30):
            try:
                with urllib.request.urlopen(req, timeout=60) as r:
                    return int(r.headers["Content-Range"].split("/")[1])
            except Exception as e:   # noqa: BLE001 - a flaky link is retried, anything else repeats and stops
                print(f"  size request failed ({e}); retrying", flush=True)
                time.sleep(min(60, 5 * (attempt + 1)))
        raise SystemExit("cannot reach " + self.url)

    def _fetch(self, idx: int) -> bytes:
        off = idx * CHUNK
        end = min(off + CHUNK, self.size) - 1
        for attempt in range(200):
            try:
                req = urllib.request.Request(self.url, headers={"Range": f"bytes={off}-{end}"})
                # a trickling connection never trips the socket timeout: the whole chunk has a deadline too
                deadline = time.time() + 90
                parts = []
                with urllib.request.urlopen(req, timeout=60) as r:
                    while True:
                        b = r.read(1 << 20)
                        if not b:
                            break
                        parts.append(b)
                        if time.time() > deadline:
                            raise IOError("chunk too slow (over 90 s)")
                data = b"".join(parts)
                if len(data) != end - off + 1:
                    raise IOError(f"short read {len(data)} of {end - off + 1}")
                self.fetched += len(data)
                return data
            except Exception as e:   # noqa: BLE001
                print(f"  range {off}-{end} failed ({e}); retry {attempt + 1}", flush=True)
                time.sleep(min(60, 5 * (attempt + 1)))
        raise SystemExit(f"giving up on bytes {off}-{end}")

    def _chunk(self, idx: int) -> bytes:
        last = (self.size - 1) // CHUNK
        for i in range(idx, min(idx + self.PREFETCH, last) + 1):
            if i not in self.chunks:
                self.chunks[i] = self.pool.submit(self._fetch, i)
        for i in [i for i in self.chunks if i < idx]:
            self.chunks.pop(i).cancel()
        return self.chunks[idx].result()

    def read(self, off: int, n: int) -> bytes:
        out = bytearray()
        while n > 0:
            if off < self.local:
                k = min(n, self.local - off)
                self.f.seek(off)
                out += self.f.read(k)
            else:
                if self.url is None:
                    raise EOFError(f"read past the end of the source at {off}")
                idx = off // CHUNK
                data = self._chunk(idx)
                s = off - idx * CHUNK
                k = min(n, len(data) - s)
                out += data[s:s + k]
            off += k
            n -= k
        return bytes(out)


# ------------------------------------------------------------------ GGUF header
class Header:
    def __init__(self, src: Source):
        self.src, self.pos = src, 0
        if self._raw(4) != b"GGUF":
            raise SystemExit("not a GGUF file")
        self.version = self._u("I")
        nt, nkv = self._u("Q"), self._u("Q")
        self.kv: list[tuple[str, int, object]] = []
        for _ in range(nkv):
            k = self._str()
            t = self._u("I")
            self.kv.append((k, t, self._val(t)))
        self.tensors = []
        for _ in range(nt):
            name = self._str()
            nd = self._u("I")
            dims = [self._u("Q") for _ in range(nd)]
            ty = self._u("I")
            off = self._u("Q")
            self.tensors.append({"name": name, "dims": dims, "type": ty, "off": off})
        self.alignment = int(self.get("general.alignment", 32))
        self.data = align(self.pos, self.alignment)

    def _raw(self, n: int) -> bytes:
        b = self.src.read(self.pos, n)
        self.pos += n
        return b

    def _u(self, fmt: str):
        return struct.unpack("<" + fmt, self._raw(struct.calcsize("<" + fmt)))[0]

    def _str(self) -> str:
        return self._raw(self._u("Q")).decode("utf-8")

    def _val(self, t: int):
        if t == GV_STR:
            return self._str()
        if t == GV_ARR:
            et, n = self._u("I"), self._u("Q")
            if et == GV_STR:
                return (et, [self._str() for _ in range(n)])
            fmt = SCALAR[et]
            raw = self._raw(struct.calcsize("<" + fmt) * n)
            return (et, list(struct.unpack(f"<{n}{fmt}", raw)))
        return self._u(SCALAR[t])

    def get(self, key: str, default=None):
        for k, _, v in self.kv:
            if k == key:
                return v
        return default


def pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def pack_val(t: int, v) -> bytes:
    if t == GV_STR:
        return pack_str(v)
    if t == GV_ARR:
        et, items = v
        out = struct.pack("<IQ", et, len(items))
        if et == GV_STR:
            return out + b"".join(pack_str(s) for s in items)
        return out + struct.pack(f"<{len(items)}{SCALAR[et]}", *items)
    return struct.pack("<" + SCALAR[t], v)


# ------------------------------------------------------------------ conversions
def q8_0_rows(raw: bytes, ne0: int, r0: int, r1: int) -> bytes:
    rb = ne0 // QK8_0 * Q8_0_BYTES
    return raw[r0 * rb:r1 * rb]


def q8_0_to_f32(raw: bytes) -> bytes:
    a = np.frombuffer(raw, dtype=np.uint8).reshape(-1, Q8_0_BYTES)
    d = a[:, :2].copy().view(np.float16).astype(np.float32)
    q = a[:, 2:].copy().view(np.int8).astype(np.float32)
    return (q * d).astype(np.float32).tobytes()


def bf16_to_f32(raw: bytes) -> np.ndarray:
    return (np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)


def f32_to_q8_0(x: np.ndarray) -> bytes:
    """ggml's quantize_row_q8_0_ref: d = amax / 127, q = roundf(x / d) (half away from zero), d stored as fp16."""
    x = x.astype(np.float32).reshape(-1, QK8_0)
    amax = np.abs(x).max(axis=1)
    d = (amax / np.float32(127)).astype(np.float32)
    inv = np.where(d > 0, np.float32(1) / np.where(d > 0, d, 1), 0).astype(np.float32)
    v = x * inv[:, None]
    q = (np.sign(v) * np.floor(np.abs(v) + np.float32(0.5))).clip(-128, 127).astype(np.int8)
    out = np.empty((x.shape[0], Q8_0_BYTES), dtype=np.uint8)
    out[:, :2] = d.astype(np.float16).view(np.uint8).reshape(-1, 2)
    out[:, 2:] = q.view(np.uint8)
    return out.tobytes()


# ------------------------------------------------------------------ the plan
def plan(h: Header, drop_layer: int):
    """[(source tensor, [(name, dims, type, make(raw) -> bytes or None for a straight copy)])] in source offset order."""
    out = []
    for t in sorted(h.tensors, key=lambda t: t["off"]):
        name, dims, ty = t["name"], t["dims"], t["type"]
        if name.startswith(f"blk.{drop_layer}."):
            continue
        base = name.rsplit(".weight", 1)[0]
        if name.endswith(".attn_qkv_gate.weight"):
            if ty != T_Q8_0:
                raise SystemExit(f"{name} is type {ty}, this tool slices Q8_0 rows only")
            n_embd, rows = dims
            v = rows - V_DIM
            pre = base.rsplit(".", 1)[0]
            out.append((t, [(pre + ".attn_qkv.weight", [n_embd, v], T_Q8_0, lambda r, n=n_embd, v=v: q8_0_rows(r, n, 0, v)),
                            (pre + ".attn_gate.weight", [n_embd, rows - v], T_Q8_0,
                             lambda r, n=n_embd, v=v, rows=rows: q8_0_rows(r, n, v, rows))]))
        elif name.endswith("_down_inject.weight"):
            if ty != T_Q8_0:
                raise SystemExit(f"{name} is type {ty}, this tool slices Q8_0 rows only")
            hc_dim, rows = dims
            lr = rows - HC
            stem = name[:-len("_down_inject.weight")]
            out.append((t, [(stem + "_down.weight", [hc_dim, lr], T_Q8_0, lambda r, n=hc_dim, lr=lr: q8_0_rows(r, n, 0, lr)),
                            (stem + "_inject.weight", [hc_dim, HC], T_F32,
                             lambda r, n=hc_dim, lr=lr, rows=rows: q8_0_to_f32(q8_0_rows(r, n, lr, rows)))]))
        elif name.endswith(".ssm_beta_alpha.weight"):
            if ty != T_Q8_0:
                raise SystemExit(f"{name} is type {ty}, this tool slices Q8_0 rows only")
            n_embd, rows = dims
            half = rows // 2
            pre = name[:-len(".ssm_beta_alpha.weight")]
            out.append((t, [(pre + ".ssm_beta.weight", [n_embd, half], T_F32,
                             lambda r, n=n_embd, h=half: q8_0_to_f32(q8_0_rows(r, n, 0, h))),
                            (pre + ".ssm_alpha.weight", [n_embd, half], T_F32,
                             lambda r, n=n_embd, h=half, rows=rows: q8_0_to_f32(q8_0_rows(r, n, h, rows)))]))
        elif ty == T_BF16 and (name.endswith(".ple_key.weight") or name.endswith(".ple_value.weight")):
            out.append((t, [(name, dims, T_Q8_0, lambda r: f32_to_q8_0(bf16_to_f32(r)))]))
        elif ty == T_F16 and name.endswith(".ple_conv1d.weight"):
            out.append((t, [(name, dims, T_F32,
                             lambda r: np.frombuffer(r, dtype=np.float16).astype(np.float32).tobytes())]))
        else:
            out.append((t, [(name, dims, ty, None)]))
    return out


def new_kv(h: Header, n_layers: int):
    drop = {"split.no", "split.count", "split.tensors.count", "qwen4exp.nextn_predict_layers"}
    kv = []
    for k, t, v in h.kv:
        if k in drop:
            continue
        if k == "qwen4exp.block_count":
            v = n_layers
        elif t == GV_ARR and k in ("qwen4exp.attention.recurrent_layers", "qwen4exp.attention.compress_ratios"):
            v = (v[0], v[1][:n_layers])
        kv.append((k, t, v))
    kv.append(("strata.converted_by", GV_STR, "qwen4_unfuse.py: merged tensors split, in-file MTP block dropped"))
    return kv


def header_bytes(h: Header, kv, layout) -> tuple[bytes, int]:
    body = bytearray(b"GGUF" + struct.pack("<IQQ", h.version, len(layout), len(kv)))
    for k, t, v in kv:
        body += pack_str(k) + struct.pack("<I", t) + pack_val(t, v)
    for name, dims, ty, off, _ in layout:
        body += pack_str(name) + struct.pack("<I", len(dims)) + struct.pack(f"<{len(dims)}Q", *dims) + struct.pack("<IQ", ty, off)
    data = align(len(body), h.alignment)
    return bytes(body) + b"\0" * (data - len(body)), data


def main() -> int:
    global V_DIM, HC
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", help="the source shard 1 on the disk")
    ap.add_argument("--url", help="the source shard 1's URL (bytes not in --partial are read over HTTP)")
    ap.add_argument("--partial", help="a partial local copy of the URL's first bytes")
    ap.add_argument("--out", required=True)
    ap.add_argument("--dry-run", action="store_true", help="print the output layout and stop")
    a = ap.parse_args()
    if not a.src and not a.url:
        ap.error("--src or --url")
    src = Source(a.src or a.partial, a.url)
    h = Header(src)
    if h.get("general.architecture") != "qwen4exp":
        raise SystemExit("not a qwen4exp GGUF")
    total_layers = int(h.get("qwen4exp.block_count"))
    n_mtp = int(h.get("qwen4exp.nextn_predict_layers", 0))
    n_layers = total_layers - n_mtp
    V_DIM = int(h.get("qwen4exp.ssm.inner_size"))
    HC = int(h.get("qwen4exp.hyper_connection.count"))
    print(f"source: {len(h.tensors)} tensors, {total_layers} blocks ({n_mtp} MTP), data at {h.data}, size {src.size}")

    steps = plan(h, n_layers if n_mtp else -1)
    layout, off = [], 0
    for _, outs in steps:
        for name, dims, ty, make in outs:
            n = nbytes(ty, dims)
            layout.append((name, dims, ty, off, n))
            off = align(off + n, h.alignment)
    kv = new_kv(h, n_layers)
    head, data_start = header_bytes(h, kv, layout)
    total = data_start + layout[-1][3] + layout[-1][4]
    print(f"output: {len(layout)} tensors, {total / 1e9:.2f} GB -> {a.out}")
    if a.dry_run:
        for name, dims, ty, rel, n in layout:
            if not name.startswith("blk.") or name.startswith(("blk.0.", "blk.1.", "blk.3.")):
                print(f"  {name} {dims} type {ty} at {rel} ({n} B)")
        return 0

    # resume: the same header and a progress mark say how far an earlier run got
    prog_path = a.out + ".progress.json"
    start_step, pos = 0, data_start
    if os.path.exists(a.out) and os.path.exists(prog_path):
        with open(a.out, "rb") as f:
            same = f.read(len(head)) == head
        p = json.load(open(prog_path))
        if same and p.get("total") == total:
            start_step, pos = p["step"], p["pos"]
            print(f"resuming at step {start_step}/{len(steps)}, byte {pos}")
    mode = "r+b" if start_step else "wb"
    fo = open(a.out, mode)
    if not start_step:
        fo.write(head)
    fo.truncate(pos)
    fo.seek(pos)

    li = sum(len(outs) for _, outs in steps[:start_step])
    t0, last = time.time(), 0.0
    for si in range(start_step, len(steps)):
        t, outs = steps[si]
        n_src = nbytes(t["type"], t["dims"])
        s_off = h.data + t["off"]
        for name, dims, ty, make in outs:
            _, _, _, rel, n = layout[li]
            assert fo.tell() == data_start + rel, (name, fo.tell(), data_start + rel)
            if make is None:
                done = 0
                while done < n:
                    k = min(CHUNK, n - done)
                    fo.write(src.read(s_off + done, k))
                    done += k
            else:
                b = make(src.read(s_off, n_src))
                if len(b) != n:
                    raise SystemExit(f"{name}: made {len(b)} bytes, expected {n}")
                fo.write(b)
            li += 1
            pad = (align(fo.tell() - data_start, h.alignment) + data_start) - fo.tell()
            if pad and li < len(layout):
                fo.write(b"\0" * pad)
        fo.flush()
        json.dump({"step": si + 1, "pos": fo.tell(), "total": total}, open(prog_path, "w"))
        now = time.time()
        if now - last > 15 or si + 1 == len(steps):
            last = now
            mb = src.fetched / 1e6
            print(f"  {si + 1}/{len(steps)} {fo.tell() / 1e9:.2f}/{total / 1e9:.2f} GB, "
                  f"{mb:.0f} MB over HTTP ({mb / max(now - t0, 1e-3):.1f} MB/s)", flush=True)
    fo.close()
    if os.path.getsize(a.out) != total:
        raise SystemExit(f"wrote {os.path.getsize(a.out)} bytes, expected {total}")
    os.remove(prog_path)
    print("done")
    return 0


if __name__ == "__main__":
    sys.exit(main())

# 2026-12-07 — community GTX 1070 8 GB, Qwen4-35B-A3B UD-Q4_K_M, 131K context

A community speed check of this fork's Qwen4 path on Pascal. One GTX 1070, `q4lite-sm61` engine,
mapped experts and a small expert cache; prompt-length sweep plus a three-client check. Quick
client-side measurements of a running server, not the standard benchmark.

## Machine
- NVIDIA GTX 1070 8 GB (sm_61), driver 580.178.04, CUDA toolkit 12.4.99
- Intel Core i7-6700 (4 cores / 8 threads), 16 GB RAM, SATA-class SSD
- Ubuntu 24.04.4 LTS, idle at measurement time (GPU util 0%, 31 °C)

## Engine / config
- Fork source `79235a5` (this repo), engine **0.1.62**, `q4lite-sm61` preset, CUDA 12.x build.
- Unsloth `UD-Q4_K_M` converted with `qwen4_unfuse.py`; neutral 40×256 expert profile.
- `--mmap-experts --ple-io direct --expert-cache auto --prefill auto --spec 4 --spec-min-p 0.5
  --mtp <sidecar> --max-context 131072 --kv int8 --kv-grow --vision` (vision on CPU, not used here).
- Expert cache: 480 slots, 0.88 GiB of VRAM (18.4% hit at startup fill); 784 MiB VRAM free with
  everything loaded; PCIe 2.9 GB/s; drive ~0.45 GB/s. `STRATA_MTP_Q8_SM60=1`, `STRATA_Q8_SM60=1`.
- Server up about 3 hours and shared with other users' requests, so KV cache state varies per row
  (see the `cached` column below).

## Method
Fixed Python client over `/v1/chat/completions`, streaming; thinking disabled
(`chat_template_kwargs.enable_thinking=false`), `temperature=0`, one run per case. Prompt and
decode rates are the engine's own `timings` (`prompt_per_second`, `predicted_per_second`); TTFT and
totals are client-side. Prompts are random non-word strings (fixed seed), so each prompt length is
fresh text; token counts are what the server reported, not the word count requested.

## Results (single client)

| case | prompt tokens (cached) | fresh prompt tok/s | decode tok/s | TTFT s | total s | MTP drafts accepted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| short question | 36 (0) | 3.9 | 1.0 | 9.5 | 11.1 | 0/3 |
| ~1.5K random words | 1,488 (0) | 48.8 | 3.9 | 31.7 | 40.1 | 17/23 |
| ~6K random words | 5,814 (0) | 214.1 | 3.3 | 28.0 | 45.4 | 22/28 |
| ~12K random words | 11,581 (0) | 231.4 | 4.6 | 50.8 | 57.4 | 12/16 |
| ~23K random words | 23,219 (0) | 280.0 | 6.2 | 83.5 | 87.7 | 12/17 |
| ~46K random words | 46,355 (16,384) | 248.5 | 4.6 | 123.3 | 129.4 | 11/17 |

The last case reused 16,384 cached tokens; its `prompt_per_second` counts only the fresh 29,971.
The short-question row is noise: 2 output tokens cannot amortise the first-read cost.

## Three clients at once
Three identical 128-token requests sent together: per-client 5.7 / 6.1 / 8.1 tok/s, wall 84.6 s,
aggregate about 4.5 tok/s — close to the single-client decode rate, so the server runs the three
effectively serially at this size.

## Notes and limits
- Decode is stable at **about 3.3–6.2 tok/s** across prompt lengths (small samples: 27–57 output
  tokens each), consistent with the earlier individual runs in
  [docs/QWEN4_RTX50.md](../../QWEN4_RTX50.md) (4.1–4.6 tok/s).
- Prompt reading climbs 49 → 280 tok/s with length: short prompts pay the expert streaming and
  first-read cost per token, long prompts amortise it. With experts mapped from the GGUF on a
  16 GB machine, disk and page-cache state matter; one run per cell is below this machine's noise
  floor.
- MTP drafting was on via the sidecar; acceptance was moderate (11–22 of 16–28 drafts on the
  longer cases). No MTP-off arm was measured in this run.
- Not tested: 131K full-context prefill, correctness over long context, image input on this card,
  an `--spec`/MTP-off comparison, engine-timed repeat medians.

## Raw per-request data
`results.json` in this folder (every case above, with token counts, draft stats and answer heads).
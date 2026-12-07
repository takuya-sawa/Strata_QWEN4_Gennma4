# Qwen4-35B-A3B (Q4) on an RTX 50 card, with pictures

This page shows how this fork runs [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Unsloth `UD-Q4_K_M`) with Strata on an NVIDIA RTX 50 series card (compute capability 12.0, `sm_120`), and how pictures work.

It was run on an RTX 5060 Ti 16 GB, 47.9 GB RAM, 6 physical cores, Windows 11, CUDA 13.1, Strata source 0.2.16 (engine 0.1.62).

## What is different from the released Strata

| Need | Why | Where |
| --- | --- | --- |
| An `sm_120` engine for the `q4_lite` shape | The shape engine that ships with a build can lack code for your card (`no kernel image is available ... (sm_120)`). | CMake preset `q4lite-sm120` in [`engine/CMakePresets.json`](../engine/CMakePresets.json) |
| Split tensors | Unsloth's Qwen4 GGUF merges tensors the engine reads one by one. | [`terminal/tools/qwen4_unfuse.py`](../terminal/tools/qwen4_unfuse.py) (already in Strata) |
| A server that reads the Qwen4 chat template | The template has a `{% generation %}` block. Plain Jinja refuses it. | `_GenerationTag` in [`terminal/serve/frontend.py`](../terminal/serve/frontend.py) |
| Strata 0.2.16 `strata.py` | Control 0.2.13 does not know the `qwen4` text-splitting rule. | run `terminal/strata.py` from this checkout |
| The 0.2.16 picture reader, built for `sm_120` | The reader in engine 0.1.59 loads the text model's vocabulary and stops at `qwen4`. The 0.2.16 reader does not read the text model. | [`terminal/tools/vision`](../terminal/tools/vision) |

## 1. Get the files

```text
unsloth/Qwen4-35B-A3B-GGUF
  UD-Q4_K_M/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf   (2 shards, 35.2 GB together)
  mmproj-F16.gguf                                                      (899,283,200 bytes, for pictures)
```

Check the SHA-256 of every file against the values on Hugging Face. Keep them under `models/`; that folder is not in git.

## 2. Convert and pack

You need about 23 GB of free disk for the converted GGUF. The original shards stay as they are.

```powershell
python terminal\tools\qwen4_unfuse.py --src <shard 1> --out models\qwen4-q4km-unfused.gguf
python terminal\tools\iq_pack.py --gguf models\qwen4-q4km-unfused.gguf --out models\qwen4-q4km-pack --compat-bf16
```

`--compat-bf16` rounds some small projections to BF16: 384 tensors, 81 exact, 303 rounded, largest error 0.00781. The experts and the n-gram table in shard 2 are not changed.

The shipped expert profile is for another shape (48 x 512). Make a neutral 40 x 256 one in the pack folder:

```python
import sys; sys.path[:0] = ["terminal", "terminal/tools"]
from pathlib import Path
from gguf_reader import GGUFFile
from strata_control.setup_config import neutral_profile_if_other_shape
print(neutral_profile_if_other_shape(Path("<Control>/data/expert-profile.bin"), "models/qwen4-q4km-unfused.gguf",
                                     Path("models/qwen4-q4km-pack"), GGUFFile))
```

## 3. Build the engine and the picture reader

Open an **x64 Native Tools** prompt for Visual Studio (a toolset with a working `cl.exe`). CUDA 12.8 or newer, CMake and Ninja must be on `PATH`.

```powershell
cd engine
cmake --preset q4lite-sm120
cmake --build --preset q4lite-sm120          # -> build-q4lite-sm120\strata.exe
cd ..
cmake -G Ninja -S terminal\tools\vision -B build-vision-sm120 -DCMAKE_BUILD_TYPE=Release -DSTRATA_VISION_CUDA=ON -DSTRATA_PORTABLE=ON "-DCMAKE_CUDA_ARCHITECTURES=120-real;120-virtual"
cmake --build build-vision-sm120 --target strata-vision
```

Copy `cublas64_13.dll` and `cublasLt64_13.dll` from the CUDA `bin\x64` folder next to `build-vision-sm120\bin\strata-vision.exe`.

`strata.exe --geometry` must print `q4_lite`, and `cuobjdump --list-elf strata.exe` must list `sm_120`.

## 4. Run config and server

Save as `models/qwen4-q4km-run.json` (this path is ignored by git; change the paths to yours):

```json
{
 "exe": "C:\\Strata\\build-q4lite-sm120\\strata.exe",
 "args": [
  "--pack", "C:\\Strata\\models\\qwen4-q4km-pack",
  "--native", "C:\\Strata\\models\\qwen4-q4km-unfused.gguf",
  "--ple-gguf", "<shard 2 of the original download>",
  "--expert-profile", "C:\\Strata\\models\\qwen4-q4km-pack\\expert-profile-40x256.bin",
  "--expert-cache", "auto", "--prefill", "auto", "--spec", "4", "--spec-min-p", "0.5",
  "--max-context", "32768", "--kv", "int8"
 ],
 "cwd": "C:\\Strata",
 "tokenizer": "C:\\Strata\\models\\qwen4-q4km-pack\\tokenizer",
 "model_name": "qwen4-35b-a3b-ud-q4_k_m",
 "log": "C:\\Strata\\models\\qwen4-q4km-engine.log",
 "lib_dirs": [], "port": 18600, "backend": "cuda",
 "mtp": false, "drafting": "off",
 "vision": {
  "exe": "C:\\Strata\\build-vision-sm120\\bin\\strata-vision.exe",
  "mmproj": "<models>\\mmproj-F16.gguf",
  "model": "<shard 1 of the original download>",
  "gpu": false, "max_tokens": 300, "threads": 6
 }
}
```

Start it from this checkout (not the installed Control):

```powershell
cd terminal
python strata.py serve --profile ..\models\qwen4-q4km-run.json --host 127.0.0.1 --port 18600
```

The first start takes one to three minutes while the experts load; the PC can be slow for that time. `GET /health` shows `"images": true` when the picture reader is up. The server listens on `127.0.0.1` only. The API is the OpenAI one (`/v1/chat/completions`, `image_url` parts with `data:` URLs).

`"gpu": true` in `vision` runs the picture reader on the card instead of the CPU. It is faster and takes about 0.9 GiB of VRAM from the expert cache.

### Optional Qwen4 MTP

The converted main GGUF does not contain MTP. To use the Qwen4 MTP layer, download `mtp-Qwen4-35B-A3B-Q8_0.gguf` from [ggml-org/Qwen4-35B-A3B-GGUF](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF), verify its SHA-256 against the publisher, and convert the sidecar separately:

```powershell
python terminal\tools\mtp_qwen4_rt.py --gguf models\mtp-Qwen4-35B-A3B-Q8_0.gguf --out models\qwen4-mtp-rt
```

In the run config, set `"mtp": true` and `"drafting": "mtp"` and add `"--mtp", "C:\\Strata\\models\\qwen4-mtp-rt", "--mtp-hnorm", "stream"` to `args`. The original Unsloth GGUF files and the existing model pack stay in place. The example uses the full model vocabulary for drafting, without a separate `draft_vocab.bin`.

On the RTX 5060 Ti, one 128-token English request decoded at 63.1 tok/s without MTP and 68.0 tok/s with MTP. The MTP run accepted 61 of 88 drafts, including 4 suffix drafts. These are short individual runs, not a general speed guarantee. A Japanese text request and one synthetic red-and-green picture also worked with MTP. The engine warned that VRAM was low; long-context and extended use were not tested.

## GTX 10 series (Pascal, `sm_61`): GTX 1070 text test

Strata's older-card support ([OLDER_GPUS.md](OLDER_GPUS.md)) covers Pascal with a CUDA 12.x engine built with `STRATA_EXPERIMENTAL_SM60=ON`; CUDA 13 cannot compile for it. The `q4lite-sm61` shape was tested for text on one GTX 1070 under Linux. Other GTX cards and picture input have not been tested.

```sh
# Linux; on Windows use an x64 Native Tools prompt and a CUDA 12.x toolkit
cd engine
cmake --preset q4lite-sm61 -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.9/bin/nvcc -DCUDAToolkit_ROOT=/usr/local/cuda-12.9
cmake --build --preset q4lite-sm61            # -> build-q4lite-sm61/strata
```

- `strata --geometry` must print `q4_lite`. The engine needs the CUDA 12 runtime and cuBLAS beside it (`cudart64_12`, `cublas64_12`, `cublasLt64_12` on Windows).
- Build the picture reader without CUDA for these cards: `-DSTRATA_VISION_CUDA=OFF` in the `terminal/tools/vision` command of step 3. It reads pictures on the CPU and needs no CUDA DLLs.
- `qsa_pattn.cu` no longer stops the build for a shape other than Flash-Next's. That kernel (`STRATA_PATTN_SM60=1`, off by default) is for 12 query heads per KV head; Qwen4-35B-A3B has 8, so the call is declined at run time and the usual attention runs.
- The experts occupy about 19 GiB. With `--mmap-experts`, the engine reads them from the GGUF using the OS file cache instead of keeping a full pinned copy in RAM. On a small GPU and 16 GB RAM, expect substantial disk reads and slow responses.
- Several cards can share the model with `--gpus`; this was not tried. More reports with the card, driver, toolkit, answer and speed are welcome.

### GTX 1070 results

> **Measured on:** GTX 1070 8 GiB, Intel Core i7-6700 (4 cores), 15.6 GiB RAM, SATA SSD, Ubuntu 24.04.4 LTS, NVIDIA driver 580.178.04 and CUDA toolkit 12.4.99. Source commit `dc1ed4b`, engine 0.1.62, Unsloth `UD-Q4_K_M`. These are individual runs, not a benchmark.

The Linux engine was built with the `q4lite-sm61` preset's options and Unix Makefiles. The converted model and neutral 40 x 256 profile were used with `--mmap-experts --ple-io direct --expert-cache auto --prefill auto --spec 4 --max-context 131072 --kv int8`; the MTP block was not used. At startup, 1,274 experts occupied 2.33 GiB of VRAM. Image input was off.

| Test | Result |
| --- | --- |
| Short Japanese question, "1+1", thinking disabled | Correct answer `2`; 33 prompt tokens at 4.7 tok/s and 2 output tokens at 4.6 tok/s. |
| Fresh 424-token prompt, 32 output tokens | Prompt 17.1 tok/s; output 4.1 tok/s. |
| Conversation with 111,711 prompt tokens, including 110,521 reused | 1,190 new prompt tokens at 40.9 tok/s; 3,157 output tokens at 4.1 tok/s. |

Prompt rates count only newly processed tokens, not the reused prefix. The long-conversation numbers come from the engine log, not a controlled benchmark; correctness over the full context was not checked. A 131,072-token limit was configured, but a full 131,072-token prompt, parallel requests and image input were not tested. Speed varies with cache hits, disk activity and prompt length.

A later client-side sweep on the same kind of machine (engine 0.1.62, MTP sidecar on, prompt lengths 1.5K–46K, three clients at once) is in [bench-results/2026-12-07-community-gtx-1070-qwen4](bench-results/2026-12-07-community-gtx-1070-qwen4/README.md): decode about 3.3–6.2 tok/s, fresh prompt 49 → 280 tok/s as the prompt grows.

## Measured

> **Measured on:** RTX 5060 Ti 16 GB, 6 cores, short runs by hand, not a benchmark.

| Test | Result |
| --- | --- |
| Engine, 3-token prompt, 8 new tokens, `--spec 4` | 27.8 tok/s decode |
| Chat, one short Japanese question (145 new tokens, with reasoning) | 2.7 s |
| Picture reader, 640x400 (260 tokens) | CPU, 6 threads: 3.7 s. GPU: 49 ms, 907 MiB VRAM |
| Chat with one 640x400 picture | 7.2 s |
| Same conversation, follow-up question | 3.0 s; the 306 prompt tokens of the picture came from the cache |

Pictures checked by hand: shapes and colours, Japanese text and amounts, a bar chart's colours, a 1024x1024 picture, two pictures in one request, a follow-up that used a number read from the picture. All were right. Only synthetic pictures were tried.

## Limits

- The MTP draft block is dropped in the converted file (`mtp: false`); suffix-based speculative drafts can still be used, and the optional MTP setup above needs a separate sidecar.
- The rounded projections (`--compat-bf16`) were not compared with an unrounded run.
- Only `UD-Q4_K_M` was run. Long-conversation correctness, parallel requests and image input on GTX 1070 were not tested.
- The converted file and the pack are about 24 GB; the original shards are another 35 GB.

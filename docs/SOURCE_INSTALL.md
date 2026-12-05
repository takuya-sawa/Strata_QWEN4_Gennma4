# Install and build from a source checkout

Use this guide to work on Strata's code or maintain a source-based installation. It is for developers.
To just use Strata (version 0.2.16), install the [desktop app or the Terminal](INSTALL.md). Installed apps do not use `START-HERE.bat`.

The repository includes `START-HERE.bat`, `SETUP.bat`, `UPDATE.bat`, `setup.sh` and `update.sh`.
Run them from a cloned or extracted **source folder**. They may install dependencies, prepare model files and
acquire or build an engine. Check [model requirements](MODELS.md) before downloading.

## Quick start

| I use | Run in the source folder |
| --- | --- |
| Windows | `START-HERE.bat` ([steps](#from-source-windows)) |
| Linux | `./setup.sh` ([steps](#from-source-linux)) |
| Mac (Apple Silicon) | `./setup.sh` ([steps](#from-source-mac)) |
| A source build to test a change | `./setup.sh --build --no-start` ([steps](#build-from-git-on-linux-to-try-a-pull-request-or-change-the-code)) |
| An update | `UPDATE.bat` or `./update.sh` ([steps](#updating)) |

## From source: Windows

1. Clone the [repository](https://github.com/Niko1221/Strata) or download and extract its source archive.
2. Open the source folder and run `START-HERE.bat`.
3. Choose a supported model, storage folder and settings. Keep the window open while setup works.

For an explicit original ISTA-DASLab Flash-Next pack, from Command Prompt in that folder:

```bat
START-HERE.bat --family qwen --model Q2_0
```

Choose a pack that fits your machine; Q2_0 is an example, not a universal minimum-memory option.
In PowerShell, prefix the wrapper with `.\`, for example `.\START-HERE.bat`.
`SETUP.bat` opens setup again to add a model or change settings. The wrapper can reuse an existing install;
first-start and later load times depend on the pack, disk, RAM and backend. A model can take several minutes to load.
Run again over an installed model, setup pre-selects the size that is installed and marks it "(installed)", and `--yes` takes it: a repeat run
does not move the model to the recommended size.

When no ready-made engine fits the PC, setup compiles one. That needs the Visual Studio 2022 Build Tools with the C++ workload;
Visual Studio 2019 is too old (the sources are C++20). With a CUDA toolkit, CUDA 13.0 to 13.2 accept Visual Studio 2022 only, and
Visual Studio 2026 works from CUDA 13.3. The CPU image encoder alone (no CUDA toolkit on the PC) builds with MSVC and takes any
Visual Studio that has the C++ tools. If setup cannot find an install it could use, name the file before running it, for example
`set STRATA_VCVARS=C:\Program Files\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat`. Setup uses that file
only if it exists; a wrong path is answered as no build tools at all.

### Optional Gemma 4 Windows port

The local Gemma additions come from `takuya-sawa/Strata_QUADROP2200_Gemma4` (MIT).
They use a separate `strata-gemma4` executable; the installed Strata engine and its Qwen launchers are not replaced.
This path accepts the fork's validated, single-file Gemma 4 26B-A4B Q4_0 layout, not arbitrary Gemma models.

The CMake option `STRATA_BUILD_GEMMA4` is off by default. When enabled,
`STRATA_GEMMA4_GGML_DIR` names a llama.cpp source folder and `STRATA_GEMMA4_GGML_BUILD_DIR`
names its existing CUDA-enabled build. The headers and libraries must come from the same build.
The Gemma target links those libraries rather than recompiling CUDA; their GPU architectures must include the target
machine (sm_86 for an RTX 3070). Do not use the P2200 fork's sm_61 binaries on that machine.
On Windows the target copies the ggml DLLs beside its executable; the matching CUDA runtime DLLs must also be on PATH.
The normal project's `STRATA_ENABLE_CUDA` option controls the separate Qwen engine, not this external ggml backend.
The Windows-only `strata-gemma4-vision` target builds the image encoder helper into
`bin\gemma4-vision` with its llama.cpp DLLs isolated from the Gemma engine's ggml DLLs.

For this machine's existing MSVC 2026 / CUDA ggml build, the commands used were:

```bat
call "C:\Program Files\Microsoft Visual Studio\18\Professional\VC\Auxiliary\Build\vcvars64.bat"
cmake -S C:\Strata\engine -B C:\Strata\build-gemma4-win -G Ninja ^
  "-DCMAKE_MAKE_PROGRAM=C:\Program Files\Microsoft Visual Studio\18\Professional\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja\ninja.exe" ^
  -DCMAKE_BUILD_TYPE=Release -DSTRATA_BUILD_GEMMA4=ON -DSTRATA_BUILD_TESTS=ON ^
  -DSTRATA_ENABLE_CUDA=OFF -DSTRATA_NATIVE_EXPERTS=OFF ^
  -DSTRATA_GEMMA4_GGML_DIR=C:\llama_cpp -DSTRATA_GEMMA4_GGML_BUILD_DIR=C:\llama_cpp\build-cuda
cmake --build C:\Strata\build-gemma4-win --target strata-gemma4 strata-gemma4-vision gguf_reader_test gguf_split_test model_family_test gguf_geometry_test -j 4
ctest --test-dir C:\Strata\build-gemma4-win --output-on-failure -R "^(gguf_reader_test|gguf_split_test|model_family_test|gguf_geometry_test)$"
```

`terminal/tools/gemma4_server.py` is the fork's standalone OpenAI-compatible server with Windows UTF-8 pipes,
Windows memory monitoring and explicit engine-error responses. Its `--strata` option must name the separate Gemma
executable. `--mcp-config` reuses the normal server's MCP hub and executes internal tool calls before continuing the
answer. Client-supplied OpenAI tools still return calls to the client by default; `strata_mcp: true` opts into
internal MCP execution. `/mcp` shows server/tool readiness. Tool execution has the configured round limit.

On this machine, run `C:\kossm-ai\serve-kossm-gemma26b-strata.bat`. It selects the GGUF at
`C:\models\google\gemma-4-26B_q4_0-it\gemma-4-26B_q4_0-it.gguf`, the separate engine at
`C:\Strata\build-gemma4-win\bin\strata-gemma4.exe`, a 262144-token context, and **Q4_0 KV**.
With `mmproj-gemma-4-26B-it.gguf` beside the model and the vision helper built, image input is enabled.
It preserves the installed Qwen launcher. Do not run both model servers on the same GPU/port.

The launcher rebuilds the existing MAP-based system message, loads `C:\kossm-ai\mcp-llama.json` without copying
its credentials, and uses the existing HTTP (9931) and HTTPS (9443) proxies. A proxy already using one of those ports
is reused only when its command line names the expected KOSSM script; an unrelated listener causes an explicit error.
Only children started by this launcher are terminated when it closes. Existing proxy processes are left alone.
The source backend binds to loopback; the proxies retain the existing trusted-LAN access without authentication.

The chat page is `http://127.0.0.1:9931/`; the status monitor is `http://127.0.0.1:9931/monitor`.
The page at `/` is Strata's own web app (`terminal/serve/web`), served by the Gemma server: Chat, Monitor and About
tabs, MCP tool cards, saved chats, and the KOSSM upload hook (the proxy injects it as before). The server implements
what that app reads: `/health`, `/metrics` (Monitor tab; hardware through `serve/telemetry.py`), `/mcp`, `/settings`
(read-only: no shared defaults), the `strata_mcp` call/result events of a stream, and `reasoning_content`.
The app's Thinking setting (`reasoning_effort`; its default is High) turns on Gemma's thinking; the thought text
streams into the app's collapsible thinking panel, apart from the answer. Thinking adds time before the answer;
choose Off in Chat settings for faster replies. API clients get no thinking unless they send `reasoning_effort` or
`chat_template_kwargs.enable_thinking`. Without `max_tokens` a reply may run until it ends or the context is full,
as with Strata's own server. Load/Unload is not available (the launcher owns the model); the Experts tab stays hidden.
The earlier one-file page remains at `/simple`, with its separate `/monitor` tab.
The monitor link opens a separate tab so the chat's streaming request and history remain in place.
The chat shows queue/input processing, generation, and internal MCP tool start/end status with elapsed times,
separately from the answer. Tool names, success/failure and duration are visible, but arguments, result bodies and
raw thinking-channel text are not added to the browser's progress display or chat history. Tool results still reach
the next model turn. Thinking remains disabled
by default; a thinking channel, if emitted, is indicated only as a processing state.
The page opts into `strata_progress: true` for streamed requests. These extra SSE chunks have `choices: []` and a
`strata_progress` object (`phase`; prompt events also have `round`/`prompt_tokens`; tool events have `call_id`/`name`,
and tool-end events have `ok`/`ms`). Standard streams without this flag and non-streaming JSON responses are unchanged.
After editing the Python server, restart the launcher and reload the chat page to load the updated UI and events;
no native engine rebuild is needed.
The page accepts text files and, through the existing upload hook, converted Excel files.
Without a vision projector and vision helper, native image requests are rejected explicitly.
The imported vision source is retained but is not part of this text-only build.

Focused Python checks need no additional test packages:

```bat
python terminal\tools\gemma4_test.py -v
```

Validation on this Windows machine: four native CTests and twenty-two Python tests passed, including automatic MCP turns,
client-managed tool calls, the round limit, unknown tools, Windows disconnects and JSON/SSE responses. Actual RTX 3070 inference using the specified GGUF
and Q4_0 KV produced a Japanese greeting and exited successfully. HTTP health/model/status endpoints and the HTTPS
proxy were checked; the configured four MCP servers registered 30 tools. A real model request through the MAP proxy
called `kossm-source__list_roots`, consumed its result and completed a streamed Japanese answer.
Opening the monitor in a new tab was checked during a delayed streaming response; the chat kept receiving its answer.
Opt-in progress ordering, failed tools and channel-text privacy were covered by the Python checks. An isolated
browser test confirmed live elapsed time during a tool call, completed/failed tool rows, answer-only history, and
explicit server-error/truncated-stream states without restarting the live model.
The Strata web app was checked against the real model, directly and through the KOSSM proxy: thinking in its panel,
a `kossm-source` tool card, the answer (also after a tool round, where the template leaves the thinking block open),
the MAP rules, and a Monitor tab with speed, GPU, VRAM, CPU, context fill, requests and MCP servers.
The first full MAP/tool prompt (8650 tokens) took about six minutes on this CPU/GPU combination; cached follow-ups
reuse its prefix. This is a startup observation, not a general speed benchmark. Other GPU backends were not tested.

Performance fixes (compared with llama.cpp's own Gemma 4 graph on the same GGUF, GPU split and Q4_0 KV):
- The KV length seen by flash attention is padded (masked) to multiples of 256. CUDA runs the head-size-512 global
  layers only on such lengths; before, those five layers fell back to the CPU and copied their KV cache every token.
- KV rows are written with `ggml_set_rows` and an index input, and the graph metadata buffer is reused, so a decode
  graph is identical from token to token and ggml-cuda can replay it as a CUDA graph.
- The CPU backend keeps one thread pool instead of starting threads for every graph.
- The prompt batch is 512 tokens, and the launcher passes `--offload-ops` so large prompt batches also run the CPU
  experts on the GPU (weights copied once per batch).
- The server applies Gemma's `top_k` 64 when a request gives none; an unlimited top-k sorted the 262k vocabulary per token.

Measured on the RTX 3070 / i9-11900 (32768 context, reserve 1024 MiB, experts of 10 layers on the GPU):

| | prompt | decode |
|---|---|---|
| before, ~8.6K-token chat prompt | 71 tok/s | 6.8 tok/s |
| after, ~9K-token chat prompt | about 385 tok/s | 23.9 tok/s |
| llama.cpp bench, same split (pp2048 / tg @ depth 2048) | 633 tok/s | 34 tok/s |

Greedy output for a Japanese test prompt was unchanged by the padding and `set_rows` changes; peak VRAM in the
9K-token test was 6449 MiB of 8192.

## From source: Linux

Clone or extract the source, enter its folder, then run:

```bash
./setup.sh
```

On Debian and Ubuntu, the wrapper can offer to install missing system packages through `sudo apt`.
Other distributions need the equivalent dependencies installed first. Python dependencies use the checkout's
`.venv`. NVIDIA source builds need the CUDA toolkit; AMD builds need HIP/ROCm. See [Linux details](DETAILS.md#linux).

Nix/NixOS users can enter the supplied development environment:

```bash
nix develop -c ./setup.sh
```

### Build from git on Linux (to try a pull request or change the code)

```bash
git clone https://github.com/Niko1221/Strata.git
cd Strata
./setup.sh --build --no-start
```

`--build` requests a source engine rather than a ready-made one. `--no-start` prevents serving;
this is still setup and can download and prepare a model. Inspect the printed paths and generated config before
claiming to have tested a code change. A released engine cannot validate changes to your local C++ files.

For a direct NVIDIA build, with the required compiler and CUDA toolkit installed:

```bash
cmake -S engine -B build -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build build --target strata -j8
```

`native` builds for the GPUs in this PC. Name the card instead for another one: `75` (RTX 20), `86` (RTX 30), `89` (RTX 40),
`120` (RTX 50), or a list such as `"86;120"`. Without the option the build is for RTX 50 only and the configure step says so.

Run against the resulting binary and the matching model config. Use the build instructions for
[HIP](AMD_HIP.md), [SYCL](INTEL_ARC.md) or [Metal](MAC.md) when changing those backends.
Follow [contribution validation requirements](../.github/CONTRIBUTING.md) before requesting review.

For the Terminal monitor from a checkout:

```bash
.venv/bin/pip install -r terminal/requirements-monitor.txt
STRATA_PYTHON="$PWD/.venv/bin/python3" terminal/bin/strata monitor --url http://127.0.0.1:8080
```

## From source: Mac

Use an Apple Silicon Mac with macOS 15 or newer. Install Apple's Command Line Tools once:

```bash
xcode-select --install
```

Then run `./setup.sh` in the source folder. macOS uses its own setup implementation and builds the Metal engine;
its options and model preparation differ from Windows/Linux. Read [MAC.md](MAC.md#install) and
`./setup.sh --help`. The released app and Terminal do not require a compiler.

## AMD cards

Use `START-HERE.bat` on Windows or `./setup.sh` on Linux. Source setup detects supported Radeon cards;
`--backend hip` selects HIP explicitly on a mixed-vendor PC. Build dependencies, architecture support and
measurements are in [AMD_HIP.md](AMD_HIP.md). Ryzen AI Max uses the [Strix Halo guide](STRIX_HALO.md).

Do not assume every AMD card, quantization or feature has been validated. Follow the exact backend guide.
Intel Arc is a separate Linux SYCL path with its own [model preparation instructions](INTEL_ARC.md).

## Two or three cards

Source setup uses `--gpus` to select multiple cards of the same supported backend:

```bash
./setup.sh --gpus 0,1
```

Windows equivalent: `START-HERE.bat --gpus 0,1`. The installed Terminal instead uses
`strata launch --gpu 0,1`. Main/Helper roles, memory limits and measurements are in [MULTI_GPU.md](MULTI_GPU.md).
Several cards are not always faster than one; measure the workload you care about.

## Docker (Linux)

Use [DOCKER.md](DOCKER.md) for released images, GPU access and the container build instructions.
A container is a separate installation route. Intel model preparation and host driver requirements still apply.

## Older CPUs (experimental)

Ready-made x86 engines require AVX2. Source setup can build experimental AVX or SSE4.2 paths on older CPUs;
this does not make every model pack compatible. Q2_0's CPU requirements differ from the i-quants.
See the [CPU and build notes](DETAILS.md) and [older GPU guide](OLDER_GPUS.md) for the relevant hardware.
Record the actual CPU, compiler, model and validation results when reporting an experimental build.

### Using an engine you built with `strata launch`

`strata launch` and the app start the engine installed in Strata's component folder, not the one in your checkout. To use your own build,
run `strata components add-build <folder>`, where the folder holds the engine program you built (`strata`, its libraries and `BUILD.json`).
Strata first checks that the program runs on this computer (`strata --version`) and is for this computer's kind of graphics card. It then
copies it in as a local engine, not signed by Strata, and uses it from then on. `strata components engines` and `strata doctor` show it as
a local build. Strata never switches to a local build by itself, not even when it is newer than the released engines.
`strata components use newest` goes back to the released engines, and `strata components remove <folder>` deletes the local build.

## Updating

Stop the running source engine before replacing it. Run `UPDATE.bat` on Windows or `./update.sh` on Linux.
In a Git checkout the updater can pull source changes, update dependencies and refresh installed configs without
starting the model. A source ZIP cannot pull Git history: extract a newer source archive instead.
Preserve your configs and data location when moving between checkouts.

If you changed engine code, rebuild it and verify the executable path again. The presence of updated source files
is not evidence that a running engine contains those changes. Desktop and Terminal component updates are covered
separately in [INSTALL.md](INSTALL.md#updating).

## Where things are stored

Source setup writes model run configs (`strata-<model>.json`), launch scripts (`run-<model>.bat` / `.sh`) and
logs in the checkout. Models, packs and draft data normally go in `Strata-data` beside it, or the location selected
with `--data-dir`. Dependencies and build products stay in the source installation.

These are source paths. The desktop app and installed Terminal use the [release data locations](INSTALL.md#where-things-are-stored).
Back up a config before editing it: setup can rewrite the fields it owns. Do not publish API keys or private paths in logs.

## Setup's questions

Setup detects the machine and offers compatible choices. The list varies by platform, available memory and model
catalog; it is not a fixed two-model menu. Read the proposed download, memory use and settings before accepting.
For documentation recommendations, prefer ISTA-DASLab when a compatible pack fits, then Unsloth, Gyro and others.
Executable defaults may differ, so select the family explicitly when that choice matters.

## Tuning for your PC

Use source setup's `--calibrate` only where that backend supports it. Terminal tuning instead uses
`strata launch --tune quick` or `--tune thorough`; those are separate interfaces. Tuning can take a substantial
amount of time and should use the same hardware and model configuration as the intended workload.

## Options without questions

Run the relevant wrapper with `--help` for the complete options on that operating system. Common source examples:

```bat
START-HERE.bat --family qwen --model IQ3_XXS --context 32768 --vision no
START-HERE.bat --setup
```

```bash
./setup.sh --family qwen --model IQ3_XXS --context 32768 --vision no
./setup.sh --no-start
```

`--yes` accepts setup's recommended answers and can start large downloads. Use it only after choosing the pack
and storage location. Keep source flags (`--gpus`, `--vision yes|no`, numeric `--context`) separate from
[Terminal flags](TERMINAL_LAUNCH.md) and raw engine options.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="app/host/public/brand/strata-lockup-dark.svg">
    <img src="app/host/public/brand/strata-lockup-light.svg" alt="Strata" width="340">
  </picture>
</p>

<h3 align="center">Run powerful AI on your own computer.</h3>
<p align="center">Chat, code and work with images, locally.</p>

<p align="center">
  <a href="#this-fork-qwen4-35b-a3b-with-pictures-on-rtx-50"><b>This fork</b></a> · <a href="#models">Models</a> · <a href="#install"><b>Install</b></a> ·
  <a href="#hardware">Hardware</a> · <a href="#tools">Tools</a> ·
  <a href="#help">Help</a> · <a href="#credits">Credits</a>
</p>

<p align="center">
  <a href="https://github.com/Niko1221/Strata/releases/latest"><img src="https://img.shields.io/github/v/release/Niko1221/Strata?label=upstream%20release&color=0ab887" alt="Upstream Strata release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/github/license/Niko1221/Strata" alt="MIT license"></a>
</p>

<p align="center"><sub><b>English</b> · <a href="docs/lang/README.zh-CN.md">简体中文</a> · <a href="docs/lang/README.ja.md">日本語</a> · <a href="docs/lang/README.de.md">Deutsch</a> · <a href="docs/lang/README.fr.md">Français</a> · <a href="docs/lang/README.es.md">Español</a> · <a href="docs/lang/README.pt-BR.md">Português</a> · <a href="docs/lang/README.pl.md">Polski</a></sub></p>

**Free, open source, and yours to run.** Use Strata on your desktop or with your favorite coding tools. No account needed.

<a id="this-fork-qwen4-35b-a3b-with-pictures-on-rtx-50"></a>

## This fork: Qwen4-35B-A3B with pictures on RTX 50

This is a fork of [Niko1221/Strata](https://github.com/Niko1221/Strata) (0.2.16) that runs **[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) Unsloth `UD-Q4_K_M`** on an **NVIDIA RTX 50 series card** (`sm_120`). It was run on an RTX 5060 Ti 16 GB.

- **Pictures work.** Unsloth's `mmproj-F16.gguf` (Qwen3-VL merger, 27-layer ViT) is read by Strata's own picture reader, built for `sm_120`. On the CPU it needs no VRAM. Checked by hand with shapes, Japanese text and amounts, a bar chart, a 1024x1024 picture, two pictures in one request and a follow-up question on the same picture.
- **Text works** through the OpenAI-compatible API on `127.0.0.1`, with the model's reasoning and Japanese answers.
- **What was added:** the CMake presets `q4lite-sm120` (the `q4_lite` shape engine for `sm_120`) and `q4lite-sm61` (GTX 10 series, **built but not run yet**), a `{% generation %}` tag in the server's chat-template reader, which Qwen4's template needs, and a build fix so the Pascal attention kernel does not stop other shapes.
- **Limits:** the MTP draft block is dropped, a few small projections are rounded to BF16, only `UD-Q4_K_M` on one card was run, and only synthetic pictures were tried.

Steps, config, numbers and limits: **[docs/QWEN4_RTX50.md](docs/QWEN4_RTX50.md)**.

### Which cards

| Card | Engine preset | Status |
| --- | --- | --- |
| RTX 50 series (`sm_120`), tested on an RTX 5060 Ti 16 GB | `q4lite-sm120` (CUDA 13) | Runs: text and pictures, checked by hand. |
| GTX 10 series (`sm_61`: GTX 1070, Quadro P2200, ...) | `q4lite-sm61` (CUDA 12.x) | **Built on Windows with CUDA 12.9.1; not run on a GTX card yet.** Expect it to be slow: the experts need about 19 GiB of RAM and an 8 GB or 5 GB card holds few of them. |
| Other NVIDIA cards | change `CMAKE_CUDA_ARCHITECTURES` in the preset | Not tried. |

### Build it yourself (Windows or Linux)

No binaries are published in this repository: they are 60 to 500 MB with the cuBLAS libraries, which is over what git takes. Build from source:

```sh
git clone https://github.com/takuya-sawa/Strata_QWEN4_Gennma4.git
cd Strata_QWEN4_Gennma4/engine
# RTX 50 (CUDA 13):
cmake --preset q4lite-sm120 && cmake --build --preset q4lite-sm120
# GTX 10 (CUDA 12.x; point at your 12.x toolkit, CUDA 13 cannot compile for Pascal):
cmake --preset q4lite-sm61 -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.9/bin/nvcc -DCUDAToolkit_ROOT=/usr/local/cuda-12.9
cmake --build --preset q4lite-sm61
```

The engine lands in `build-q4lite-sm120/` or `build-q4lite-sm61/`. On Windows run this from an x64 Native Tools prompt. For a GTX card build the picture reader without CUDA (`-DSTRATA_VISION_CUDA=OFF`, it then reads on the CPU). The CUDA 12 build needs `cudart` and `cublas` of the same toolkit next to `strata.exe`. The model files are not in this repository; the guide shows how to get and convert them.

### Reports wanted

Nobody has run the `sm_61` build yet. If you do, please open an issue with the card, the driver, the CUDA toolkit, whether the first answer is right, and the speed.

The installers and releases linked below are the upstream project's. They do not carry these changes; build from this source as the guide says.

## Models

We recommend **ISTA-DASLab first**, then **Unsloth** and other providers, where a compatible model fits.

<details open>
<summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen4-35B-A3B · this fork · text and pictures</b></summary>

**Unsloth:** `UD-Q4_K_M` plus `mmproj-F16.gguf`, on an RTX 50 series card (`sm_120`). Converted with `qwen4_unfuse.py`, run from source.

[Steps, config, numbers and limits](docs/QWEN4_RTX50.md).

</details>

<details>
<summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen3.8-Flash-Next</b></summary>

| Provider | Choices |
| --- | --- |
| **ISTA-DASLab · recommended** | Q2\_0, IQ2\_XS, IQ3\_XXS, IQ3\_S. [Coder: IQ1\_M](docs/MODELS.md#coder) for coding. |
| **Unsloth** | UD-IQ4\_XS, UD-Q4\_K\_XL, UD-Q5\_K\_XL, UD-Q6\_K\_XL, Q8\_0 |
| **Gyro · agentionai** | [Gyro-S, Gyro-M](https://huggingface.co/agentionai/Qwen3.8-Flash-Next-Gyro-GGUF). Lower memory use but slower. |
| **Other options** | [Swift 1.5](docs/MODELS.md#swift-15), [NVFP4](docs/NVFP4.md), [OrcaRouter](docs/ORCA.md) |

[Compare sizes, memory needs and compatibility](docs/MODELS.md).

</details>

<details>
<summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen3.6-35B-A3B</b></summary>

**Unsloth:** UD-Q4_K_XL, UD-Q6_K_XL, Q8_0. These are the currently documented packs for this model.

[Model guide and compatibility](docs/QWEN36.md).

</details>

<a id="the-other-sizes"></a>

Not sure what fits? [Choose a model for your computer](docs/MODELS.md#pick-by-memory).

## Install

<a id="option-a-the-strata-app"></a>

### Desktop app

**[Download Strata for Windows, Linux or Mac →](https://github.com/Niko1221/Strata/releases/latest)**

Install the app, choose a model, and start chatting. There is one installer for each system. On first start the app
downloads the engine for your graphics card. [Help with the installer](docs/INSTALL.md#the-app).

<sub>Files: `Strata-0.2.16-windows-x64-setup.exe` · `Strata-0.2.16-linux-x86_64.AppImage` · `Strata-0.2.16-macos-arm64.dmg`</sub>

<p align="center">
  <img src="docs/media/app-chat.png" width="900" alt="Strata desktop app with a chat and live code preview side by side">
  <br><sub>Chat, files and a live preview in one window.</sub>
</p>

<a id="option-b-the-terminal-one-line"></a>

### Terminal app

Prefer the terminal? Install Strata, then run **`strata launch`**.

<details open>
<summary><b>Install commands</b></summary>

**Linux / Mac**

```sh
curl -fsSL --connect-timeout 15 --max-time 120 https://github.com/Niko1221/Strata/releases/latest/download/install.sh -o install.sh && sh install.sh
```

**Windows PowerShell**

```powershell
irm -TimeoutSec 120 https://github.com/Niko1221/Strata/releases/latest/download/install.ps1 | iex
```

On Windows, open a new terminal afterwards. Then:

```sh
strata launch
```

Follow the prompts to download and start a model. [Terminal guide](docs/TERMINAL_LAUNCH.md).

</details>

<p align="center">
  <img src="docs/media/terminal-monitor.png" width="900" alt="Strata terminal app showing model activity, speed, memory and recent requests">
  <br><sub>Watch your model and hardware while it runs.</sub>
</p>

<a id="build-from-source"></a>

[Build from source](docs/SOURCE_INSTALL.md) · [Docker](docs/DOCKER.md) · [Full install guide](docs/INSTALL.md)

<a id="what-you-need"></a>

## Hardware

| Supported hardware | Guide |
| --- | --- |
| **NVIDIA GeForce RTX 20 / 30 / 40 / 50 series** | [NVIDIA setup](docs/INSTALL.md#what-you-need) |
| **AMD Radeon RX 7700 / 7800 / 7900, RX 9060 / 9070, AI PRO R9700** | [AMD setup](docs/AMD_HIP.md) |
| **AMD Radeon RX 6800 / 6900 · experimental** | [RX 6000 setup](docs/AMD_HIP.md#rdna2-gfx1030) |
| **Intel Arc · Linux** | [Intel setup](docs/INTEL_ARC.md) |
| **Apple Silicon · M1 or newer** | [Mac setup](docs/MAC.md) |
| **AMD Ryzen AI Max · Strix Halo** | [Strix Halo setup](docs/STRIX_HALO.md) |
| **NVIDIA DGX Spark · Linux** | [DGX Spark setup](docs/DGX_SPARK_LINUX.md) |

<a id="using-it"></a>

## Tools

**Claude Code · Codex CLI · OpenCode · oh-my-pi · pi.dev · Hermes Agent · OpenClaw**, and more through the OpenAI- and Anthropic-compatible APIs.

Run **`strata connect`** to see setup instructions for your tool. [Connection guide](docs/TERMINAL_LAUNCH.md#connect-your-apps-strata-connect).

<a id="guides"></a>
<a id="how-fast-is-it"></a>
<a id="how-does-it-work"></a>
<a id="something-went-wrong"></a>

## Help

[All guides](docs) · [Troubleshooting](docs/TROUBLESHOOTING.md) · [Report a bug](https://github.com/Niko1221/Strata/issues/new/choose) ·
[Benchmarks](docs/COMMUNITY_BENCHMARKS.md) · [How it works](docs/HOW_IT_WORKS.md) · [Contribute](.github/CONTRIBUTING.md)

<a id="credits"></a>

## Credits

This fork is built on **[Strata](https://github.com/Niko1221/Strata) by Niko1221** (MIT). The engine, the server and the picture reader are the upstream work; this fork only adds what the [Qwen4 guide](docs/QWEN4_RTX50.md) lists. If Strata is useful to you, [support the upstream project](https://github.com/Niko1221/Strata#support-strata).

The model is [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache-2.0) and the GGUF files are [Unsloth's](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF).

[MIT license](LICENSE) · [Credits and model licenses](docs/HOW_IT_WORKS.md#credits) · [Privacy](docs/SAFETY.md)

<a id="option-c-let-your-ai-set-it-up"></a>

<sub>For AI tools and automated readers: <a href="AGENTS.md">technical reference</a> · <a href="docs/AI_SETUP.md">setup instructions</a>.</sub>


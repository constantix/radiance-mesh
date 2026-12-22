# radiance-mesh

Multi-GPU parallelism work for the [Radiance](https://codeberg.org/StillDeadcode/radiance) inference engine, by
Constantin ([`constantix`](https://github.com/constantix)): **pipeline parallelism (PP × TP)** and
**data-parallel attention × tensor/expert-parallel MoE (DP × TP/EP)** for the `qwen4exp` architecture
(Qwen4-35B-A3B, Qwen3.8-Flash-Next), measured on 4× AMD Radeon AI PRO R9700 (`gfx1201`).

> **Credit and attribution.** This repository is a standalone copy of upstream
> [StillDeadcode/radiance](https://codeberg.org/StillDeadcode/radiance) (Apache-2.0, see [`LICENSE`](LICENSE) and
> [`NOTICE`](NOTICE)), with its full git history, plus the mesh commits. The engine, kernels, architectures and
> everything not named here are the work of StillDeadcode and the upstream contributors; every upstream commit keeps
> its original author. This is **not** a GitHub fork. Use upstream for anything you want supported.

| branch / tag | contents |
|---|---|
| `main` (`2.10.1+mesh`) | upstream **2.10.1** + PP × TP + DP × TP/EP (faster decode baseline; predates upstream `#1008` peer barrier) |
| `feat/mesh-r212` (`2.12.0+mesh`) | upstream **2.12.0** + PP × TP + DP × TP/EP + [PR #1613](https://codeberg.org/StillDeadcode/radiance/pulls/1613) (`moe_iqr_kernel` fast-path); keeps upstream `#1008` safety barrier |
| `feat/pp2-tp2` | PP × TP only |
| `feat/dp-ep-mesh` | DP × TP/EP only |

The two meshes are exclusive: `--pp` with `--dp-attn`/`--dp-size` is refused.

## Benchmarks

Standard model-specific PP2×TP2 benchmark: [`scripts/bench_mesh_models.py`](scripts/bench_mesh_models.py).
Each tagged version publishes JSON results under `bench/results/<version>/` and updates
[`bench/results/SUMMARY.md`](bench/results/SUMMARY.md):

```sh
python3 scripts/bench_mesh_models.py \
  --version 2.12.0+mesh \
  --build /path/to/build \
  --models qwen4-iq6r-pp2,qfn-iqr-v4-pp2,qfn-iq5r-v4-pp2
```

Every model runs: memory/VRAM split, cold `32K` and `128K` prefills, `3× C=1` shallow decode, **`32K`-depth and
`64K`-depth decode**, and concurrent `C=8` / `C=32` decode (`256` tokens each, `0` errors).

See [`bench/results/SUMMARY.md`](bench/results/SUMMARY.md) and the GitHub Releases for `2.10.1+mesh` and
`2.12.0+mesh` for the full side-by-side numbers. Summary of `2.12.0+mesh` vs `2.10.1+mesh`:
- Upstream 2.11/2.12 intentionally kept a hardware AQL barrier behind every `peer_inflight` collective to avoid
  open issue [`#1008`](https://codeberg.org/StillDeadcode/radiance/issues/1008) (single-engine `gfx1201` TP2 hang
  requiring MODE1 reset). An experimental revert recovered `+18.3%` on Qwen4-35B `C=32`, but was reverted for safety.
- No extra context-depth collapse on either version: `ms/step` scales smoothly from shallow `C=1` → `32K` → `64K`.

## 2-stage pipeline × TP2 (`--tp 4 --pp 2`)

The four cards split into two pipeline stages of two tensor-parallel ranks each. Stage 1 (ranks 0–1) holds the
output head, the sampler and the MTP draft head, so rank 0 stays the engine's lead; stage 0 (ranks 2–3) holds the
embedding and the first layers. The stages hand their residual stream over `p2p_send` / `p2p_recv` (push kernels in
`libr4d`, a host twin in `libref`; each stage and each handoff link is its own sub-communicator).

- **K = 2 ping-pong decode lanes** keep both stages busy during decode. Lanes start at 2 decoding
  sequences, or 4 behind a drafter; `RADIANCE_PP_LANES=N` sets the threshold and `0` turns lanes off.
- **Three steps in flight** (default; `RADIANCE_PP_DEPTH=2` for two): the open lane's next step goes to
  stage 0 before the host commits the open step. At C = 8 without a drafter, `rocprofv3` shows both stages
  busy together 83 % of the time (72 % at depth 2), stage 0 86 % and stage 1, now the bound, 95 %.
- **Stage-1 MTP**: the MTP head runs on the last stage. Behind an MTP drafter the default split gives stage 0 two
  layers more (**22,18** on Qwen4-35B, **26,22** on Qwen3.8-Flash-Next); `--pp-split L0,L1` overrides it.
- **Handoff** (`r4d_selftest --case p2p_send_push`, `[T, 16384]` bf16, push-checked and bit-exact): one-way
  9.7–17 µs at T = 1 and 53–57 GB/s aggregate over the two links at 64 MiB, depending on the cards' power state.

Measured on Radiance 2.10.1, 4× R9700 behind a PEX88096 switch (peer to peer), bf16 KV, `--tp-wire exact`,
default splits, depth 3 (aggregate decode tok/s over C concurrent streams of 2048 tokens; TTFT of 32K-token
prompts):

| | TP4 | PP2 × TP2 |
|---|---|---|
| Qwen4-35B, C = 32 decode, spec 0 | 1421 | **2266** (+59 %) |
| Qwen4-35B, C = 32 decode, MTP | 2248 | **2961** (+32 %) |
| Qwen4-35B, C = 16 decode, MTP | 1779 | **2298** (+29 %) |
| Qwen4-35B, C = 8 decode, MTP | 1374 | **1680** (+22 %) |
| Flash-Next, C = 32 decode, spec 0 | 1362 | **1468** (+8 %) |
| Flash-Next, C = 32 decode, MTP | 1477 | **1752** (+19 %) |
| Flash-Next, C = 16 decode, MTP | 1121 | **1241** (+11 %) |
| 32K prefill, C = 1, Qwen4-35B (spec 0 / MTP split) | 2.41 s | **1.29 s / 1.40 s** (1.9×) |
| 32K prefill, C = 1, Flash-Next (spec 0 / MTP split) | 4.08 s | **2.45 s / 2.61 s** (1.7×) |
| full-length (262144-token) bf16 KV sessions, `--max-num-seqs 64` | 8.4 (2.20 M tokens) | **16.9** (4.43 M tokens, 2×) |

- Without a drafter PP2 × TP2 trails TP4 at C = 8–16 by 5–7 % (Qwen4-35B 966 against 1044 at C = 8) and leads
  from C = 32. Behind MTP it leads from C = 8 on Qwen4-35B and Flash-Next. TP4's spec-0 C = 32 Qwen4-35B figure
  (below its C = 16) repeated across two runs.
- C = 1 spec-0 decode equals TP2's (186 tok/s Qwen4-35B). Behind MTP a single stream runs at 322 tok/s against
  TP2's 362, with the same steps and acceptance ([`docs/PP.md`](docs/PP.md), "Known issues"). Both are below
  TP4 (226 / 514): a single stream gets no pipeline overlap.
- **0-ULP greedy parity** with TP2 at C = 1 on short and 4K-token prompts (8/8 behind MTP). The one 20K-token
  miss traced to a card of the measuring rig, which plain TP2 shows too ([`docs/PP.md`](docs/PP.md), "Known
  issues"). Draft
  acceptance is the same at depth 2 and 3.
- **0 errors** in the C = 32 and C = 64 cancel-stress runs (20 % of requests cancelled mid-stream; mixed 1K–32K
  prompts and decode-heavy, spec 0 and MTP, 768 requests in all); every request ends exactly at its
  `max_tokens` or EOS, and the cards return to 57 MB.

- **Images and video** under `--pp`: the vision tower runs on stage 0. `--vision-tower-placement ram`
  pins it on stage 0's ranks only. Greedy image answers match TP2 byte for byte, with and without
  MTP ([`docs/PP.md`](docs/PP.md), "Media").

Under `--pp` the server refuses DFlash2 and tree drafters; see
[`docs/PP.md`](docs/PP.md) for the design (stages, communicators, the handoff, the engine changes, decode lanes) and
the full list of limits.

```sh
# Qwen4-35B-A3B IQ6R + native MTP on four cards: two pipeline stages of TP2, 32 sequences, bf16 KV
# (--num-speculative-tokens 3 --draft-depth fixed --draft-depth-load off beats adaptive+load at C=32)
radiance --model qwen4-35b-a3b-iq6r-long-mtp.rad --tp 4 --pp 2 --pp-split 20,20 --tp-wire exact \
         --kv-cache-dtype bf16 --max-num-seqs 32 --max-model-len 295000 \
         --num-speculative-tokens 3 --draft-window fixed --draft-depth fixed --draft-depth-load off \
         --draft-coupling on
```

## DP attention × TP/EP mesh (`--dp-attn`, `--dp-size`, `--tbo`)

`--dp-size N` cuts the `--tp` world into N data-parallel attention groups (`--dp-attn` alone is one rank per
group). Attention, the delta net, shared experts and the vocabulary run tensor-parallel *inside* a group on that
group's own sequences, one scheduler per group; the routed experts are expert-parallel *across* the groups
(`--tp 4 --dp-size 2` is DP2 × TP2 with EP2) over a push-checked all-to-all, `ep_a2a_dispatch` / `ep_a2a_combine`
(`libr4d` kernels, a host twin in `libref` and `libavx`). `--tbo` hides the all-to-all behind MoE compute with two
micro-batches. The MTP head's MoE takes the all-to-all too, and under DP the serial drafter seeds and publishes its
own depth per group.

- **All-to-all**: dispatch + combine of one block (the one-block path at M ≤ 128, 3–4× faster than the first
  kernels in the selftest) takes **21.6 µs**; the kernels check every push before reading (the earlier version
  raced on a late-landing P2P write).
- **Concurrent 32K prefill: +61 %** over TP4.
- **KV scaling: 1.6–1.8×** the tokens TP4 holds (each group's cache is its own, `--dp-size 2`).
- DP2 beats DP4 everywhere. It trades single-stream latency: C = 1 decode is about 2× slower than TP4, and the
  all-to-all is *not* the decode bottleneck (group lockstep and the host rendezvous are). With MTP it wins C = 16
  decode; under DP serial drafting `--draft-depth adaptive` does not throttle.

```sh
# DP2 x TP2, expert-parallel across the two groups, two-microbatch overlap
radiance --model qwen4-35b-a3b-iq6r-long-mtp.rad --tp 4 --dp-size 2 --tbo \
         --max-num-seqs 32 --num-speculative-tokens 4
```

The all-to-all selftest: `r4d_selftest --case ep_a2a_dispatch_2rank` (and `_4rank`); the host twin is covered by
`ep_a2a_test`.

## Building

```sh
source /etc/profile.d/rocm-core-10.1.sh        # ROCm 10.1
cmake -S . -B build -G Ninja -DRAD_GPU_TARGETS=gfx1201
cmake --build build -j
ctest --test-dir build -L fast                 # the fast tier needs no card
```

Current published PP2×TP2 benchmark results live in [`bench/results/SUMMARY.md`](bench/results/SUMMARY.md).

The upstream README follows unchanged.

---

# radiance

An inference server for AMD GPUs written in C++20 and HIP. It serves language and vision-language models, embeddings, rerankers, speech recognition, text-to-speech, music, image, video and 3D generation behind one process and one port.

Its HTTP and WebSocket API speaks OpenAI (`/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/embeddings`, `/v1/images/*`, `/v1/audio/*`, `/v1/videos`, `/v1/realtime`), Anthropic (`/v1/messages`), vLLM (`/v1/rerank`, `/v1/classify`, `/metrics`, `/tokenize`) and llama-server (`/completion`, `/infill`, `/props`). Architectures, kernel libraries and quantisers are `.so` plugins using a stable C ABI ([`docs/PLUGIN.md`](docs/PLUGIN.md)).

**Hardware support:**
- **AMD RDNA4** (`gfx1200`, `gfx1201`, `gfx12-generic`): `libr4d` and `plugin/glm` (EXL3-V3 plugins are maintained out of tree).
- **AMD RDNA3** (`gfx110x`, `gfx11-generic`): `libr3d`.
- **AMD RDNA2** (`gfx1030`..`gfx1036`, `gfx10-3-generic`): `libr2d` (wave32 VALU; the family has no matrix cores).
- **AMD RDNA3.5** (Strix Point `gfx1150`, Strix Halo `gfx1151`, `gfx1152`): `libhalo` (WMMA), with `libr3d` behind it.
- **AMD Vega 20** (`gfx906`, Instinct MI50/MI60, Radeon VII): `libv20`, built with `-DRAD_GPU_TARGETS=gfx906`.
- **AMD CDNA1** (`gfx908`, Instinct MI100): `libcdna`, built with `-DRAD_GPU_TARGETS=gfx908`.
- **Shared GPU fallback**: `libgeneric` supplies hardware-neutral HIP kernels behind every GPU kernel library.
- **CPU (x86-64)**: `libavx` (AVX-512 / AVX2+FMA / AVX / scalar) serves every model without a GPU.

Support development on [Patreon](https://patreon.com/StillDeadCode). Release notes and changelogs are published at [radiance.stilldeadco.de/changelog](https://radiance.stilldeadco.de/changelog/).

---

## Quick Start (Docker)

The host needs Docker and an `amdgpu` kernel driver supporting ROCm 10.1 (no host ROCm install required). Enable **Above 4G Decoding** and **Resizable BAR** in firmware for full performance.

The [`stilldeadcode/radiance`](https://hub.docker.com/r/stilldeadcode/radiance) image bundles kernels for `gfx1201`, `gfx12-generic`, `gfx11-generic`, `gfx1150` and `gfx1151`:

```sh
docker pull stilldeadcode/radiance
git clone https://codeberg.org/StillDeadcode/radiance.git
cp -r radiance/deploy/compose ~/radiance-compose && cd ~/radiance-compose
cp .env.example .env                 # set RADIANCE_MODELS, RADIANCE_API_KEY, device GIDs
docker compose -f tp2.yaml up -d     # tp1.yaml for 1 card, tp2.yaml for 2, tp4.yaml for 4
```

Each compose file serves multiple models behind one port, loading and swapping them on demand ([`docs/MULTIMODEL.md`](docs/MULTIMODEL.md)). Edit the matching `tp*.radiance.yaml` to keep only the models you have. See [`docs/DOCKER.md`](docs/DOCKER.md) for standalone `docker run` and custom `docker/build.sh` targets.

Send a request or open the web dashboard at `http://localhost:8000/`:

```sh
curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"minicpm5-2b-iq8r","messages":[{"role":"user","content":"hi"}],"max_tokens":50}'
```

---

## Build from Source

Requires Linux, git, CMake 3.21+, Ninja, and C++20 (tested with the `clang` shipped in ROCm 10.1; ROCm 7.2 is also supported; set `ROCM_PATH` if not `/opt/rocm`).

```sh
git clone https://codeberg.org/StillDeadcode/radiance.git && cd radiance
./build.sh                                                 # build for attached GPUs + fast tests
./build.sh --no-hip                                        # host CPU backend only
cmake -S . -B build -G Ninja -DRAD_GPU_TARGETS='gfx1201'   # cross-compile for specific targets
```

To install, set `-DCMAKE_INSTALL_PREFIX=/opt/radiance` at initial configure time and run `cmake --install build`. (The compiled-in plugin search path comes from that prefix; from a build tree, set `RADIANCE_HOME=$PWD/build/radiance_home`.)

Create a `radiance.yaml` (see [`docs/GUIDE.md`](docs/GUIDE.md) and [`docs/MULTIMODEL.md`](docs/MULTIMODEL.md) for all keys):

```yaml
server:
  port: 8000
models:
  minicpm5-2b-iq8r:
    model: StillDeadcode/minicpm5-2b-iq8r   # local .rad, HF checkpoint dir, or HF repo id
```

```sh
export RADIANCE_HOME=$PWD/build/radiance_home
build/bin/radiance --config radiance.yaml --check
build/bin/radiance --config radiance.yaml
```

> Migrating from pre-2.0 CLI flags? Run `rad-yaml --model x.rad --tp 2 > radiance.yaml` to convert them.

---

## Supported Models

Radiance serves self-contained `.rad` containers (weights, tokenizer, chat template, and optional drafter/vision tower) as well as unquantised Hugging Face checkpoints directly. Ready-to-run containers and recipes are listed below; full architecture details live in [`docs/ARCHITECTURES.md`](docs/ARCHITECTURES.md).

### Text & Multimodal LLMs

| Family | Notable Models & Modalities | Pre-built Containers / Conversion |
|---|---|---|
| **Qwen3.5 / 3.6 / 3.8 / 4** | Qwen4-35B-A3B MoE (vision, DFlash2/MTP), Qwen3.8-27B (vision, DFlash2), Maincode Matilda Quokka 1 40B, Qwen3.6-35B-A3B MoE (MTP), Qwen3.8-Flash-Next MoE (vision, MTP), Qwen3-VL 32B | [Qwen4-35B-A3B IQ8R-RTN](https://huggingface.co/StillDeadcode/qwen4-35b-a3b-iq8r-rtn) · [Qwen4-35B-A3B IQ6R + DFlash2](https://huggingface.co/gostar77/qwen4-35b-a3b-iq6r-df2) · [Qwen4-35B-A3B IQ5R + DFlash2](https://huggingface.co/gostar77/qwen4-35b-a3b-iq5r-df2) · [Flash-Next IQR-V4](https://huggingface.co/StillDeadcode/qwen3.8-next-flash-iqr-v4) · [Flash-Next IQ5R BF16-PLE](https://huggingface.co/gostar77/qwen3.8-flash-next-iq5r-v4-u5-w5-bf16ple) · [Flash-Next U4/W6NL BF16-PLE](https://huggingface.co/gostar77/qwen3.8-flash-next-u4-w6-bf16ple) · [Flash-Next Q5 W5DN64 BF16-PLE](https://huggingface.co/gostar77/qwen3.8-flash-next-radiance-q5-w5dn64-bf16ple) · [27B IQ8R](https://huggingface.co/StillDeadcode/qwen3.8-27b-iq8r-dflash) · [27B IQR-V4](https://huggingface.co/StillDeadcode/qwen3.8-27b-iqr-v4) · [Hemmingway-1.5 (27B fine-tune) IQ4R-S + MTP](https://huggingface.co/gostar77/hemmingway-1.5-iq4r-s-tool-tail-mtp-gptq) · [35B-A3B IQ8R](https://huggingface.co/StillDeadcode/qwen3.6-35b-a3b-iq8r) |
| **Gemma 3 & 4** | Gemma 4 12B / 26B-A4B MoE / 31B (vision, audio on E2B/E4B, DFlash2/MTP), TranslateGemma 27B | [31B EXL3-V3](https://huggingface.co/keptn/gemma4-31b-exl3) · [12B EXL3-V3](https://huggingface.co/keptn/gemma4-12b-exl3) · [TranslateGemma 27B](https://huggingface.co/StillDeadcode/translategemma-27b-i8) · [MedGemma 2 26B-A4B i8 TP2](https://huggingface.co/FrancyPantz/medgemma-2-26b-a4b-it-radiance-i8) |
| **GLM-5.3 / DeepSeek-V4.1 / ERNIE-5.5** | GLM-5.3-Flash (vision, MTP), DeepSeek-V4.1-Flash (vision, DSpark), ERNIE-5.5-Flash-Preview (DSpark) | [GLM-5.3 IQR-V4](https://huggingface.co/animusnull/glm-5.3-flash-iqr-v4) · [GLM-5.3 IQR-V4 + MTP](https://huggingface.co/AustinM731/glm-5.3-flash-iqr-v4-mtp) · [DeepSeek-V4.1-1017](https://huggingface.co/bakon3/DeepSeek-V4.1-Flash-1017-uncensored-rad) · [DeepSeek-V4.1-1214 IQ2_XXS + Vision + DSpark](https://huggingface.co/AustinM731/deepseek-v4.1-flash-1214-iq2xxs-vision-dspark) · [DeepSeek-V4.1-1214 uncensored (IQ2_XXS/IQ3_XXS + Vision + DSpark)](https://huggingface.co/bakon3/DeepSeek-V4.1-Flash-1214-Uncensored-Radiance) · [ERNIE-5.5 native + DSpark](https://huggingface.co/gostar77/ERNIE-5.5-Flash-Preview-radiance) · [ERNIE-5.5 IQ8R + DSpark](https://huggingface.co/gostar77/ernie-5.5-flash-iq8r-dspark-radiance) · `rad-convert` |
| **OpenAI GPT-OSS** | GPT-OSS 120B MoE (128E top-4), GPT-OSS 20B MoE (32E top-4), Harmony reasoning & tool calls | [120B IQ4R-V4](https://huggingface.co/AustinM731/gpt-oss-120b-iq4r-v4) · [20B IQ4R-V4](https://huggingface.co/AustinM731/gpt-oss-20b-iq4r-v4) · `tools/gptoss_prep.py` + `rad-convert` |
| **Nemotron / Ling / Inkling / Flint** | Nemotron-3.5-Bolt 74B-A9B & E4B, Ling-3.0-tiny, Inkling 2 Mini (vision, DFlash2), Recursive Flint (DFlash2) | [Inkling 2 Mini IQR-V4](https://huggingface.co/StillDeadcode/inkling-2-mini-iq4r-v4) · [Bolt-E4B EXL3](https://huggingface.co/keptn/nemotron-3.5-bolt-e4b-exl3) · [Flint IQ8R](https://huggingface.co/StillDeadcode/flint-iq8r) · [Ling-3.0-tiny](https://huggingface.co/StillDeadcode/ling-3.0-tiny-iq8r) |
| **MiniCPM / Spark / Muse / LFM / Hy / Raon** | MiniCPM5-2B (DSpark), Spark X2.6 4B (DSpark), Meta Muse Glimmer 30B (vision/video, DFlash2), LFM2/LFM3, Hy-Memory-30B-A3B, Hy4-Flash (vision, DFlash2/MTP), KRAFTON Raon-1 mini 30B-A4B (DFlash2) | [MiniCPM5-2B IQ8R](https://huggingface.co/StillDeadcode/minicpm5-2b-iq8r) · [Muse Glimmer IQ8R](https://huggingface.co/StillDeadcode/muse-glimmer-30b-iq8r-dflash) · [Muse Glimmer IQ4R-V4](https://huggingface.co/gostar77/muse-glimmer-30b-iq4r-v4-radiance) · [Muse Glimmer IQ4R-S-V4](https://huggingface.co/gostar77/muse-glimmer-30b-iq4r-s-v4-radiance) · [Spark X2.6](https://huggingface.co/gostar77/spark-x2.6-4b-radiance) · [Hy-Memory](https://huggingface.co/gostar77/hy-memory-30b-a3b-radiance) · `rad-convert` |
| **OCR & Decision** | Unlimited-OCR, Cloudflare Clef (27B / Flash), Convai Laya, akivet Mica, Liquid AI D1, Qwen3.5 readout models (GLiDE, Meteor, Adjudex, pplx-decider), hindsight-ai hs-decide-1-flash | [Unlimited-OCR](https://huggingface.co/Aijuus/unlimited-ocr-bf16) · Clef (w8a8) · Laya (bf16) · Mica (w8a8) · D1 (w8a8) · hs-decide-1-flash (bf16, `--set decision.type=hsdecide`) · `rad-convert` |

### Image, Video, Audio & 3D Generation

| Modality | Models | Pre-built Containers / Conversion |
|---|---|---|
| **Image** (`/v1/images/*`) | Qwen-Image 2.1 / Turbo, Qwen-Image-Edit-2511, MOSS-Image, Krea 2 Raw / Turbo, FLUX.3 [klein], FLUX.2 [klein], MiniMax-H3-Image, SDXL & finetunes, Anima, Z-Image / Turbo | [Qwen-Image 2.1](https://huggingface.co/StillDeadcode/radiance-qwen-image-2.1-iq8r) · [Turbo](https://huggingface.co/StillDeadcode/radiance-qwen-image-2.1-turbo-iq8r) · [Krea 2 Turbo](https://huggingface.co/StillDeadcode/krea-2-turbo-radiance-iq8r) · [FLUX.3](https://huggingface.co/StillDeadcode/radiance-flux-3-klein-iq8r) · `data/recipes/minimax-h3-image-i8.recipe` |
| **Image Upscalers** (`/v1/images/edits`) | ESRGAN, RealPLKSR, DAT, Kandinsky ImageSR 2.0 & Flash, SeedVR2 3B (clips too, through `/v1/videos`) | `rad-convert` (`data/recipes/*{esrgan,realplksr,dat,kandinsky-imagesr,seedvr2}*.recipe`) |
| **Subject Masks** (`/v1/images/mask`) | U^2-Net (u2netp, u2net), IS-Net | `rad-convert` (`data/recipes/u2net-bf16.recipe`) |
| **Video** (`/v1/videos`) | MiniMax-H3 / FastH3 (stereo audio), LTX-2.5 (stereo audio), Wan 2.2 TI2V-5B, FlashVSR+ (upscaling) | [MiniMax-H3](https://huggingface.co/StillDeadcode/minimax-h3-i8) · [FastH3](https://huggingface.co/StillDeadcode/fasth3-8-step-v2-i8) · [LTX-2.5 Distilled](https://huggingface.co/StillDeadcode/radiance-ltx-2.5-distilled-iq8r) |
| **Speech & Music** (`/v1/audio/speech`) | Breeze-TTS-2 (streaming + WS), Fish Audio drama-3, Ming-3.0-TTS 0.5B (streaming, voice design, zero-shot cloning), MiniMax-Music3 (44.1 kHz stereo) | [Breeze-TTS-2](https://huggingface.co/StillDeadcode/radiance-breeze-tts2-bf16) · [Music3](https://huggingface.co/StillDeadcode/minimax-music3-bf16) · [Ming-3.0-TTS 0.5B](https://huggingface.co/gostar77/ming-3.0-tts-0.5b-bf16-radiance) · `data/recipes/drama3-i8.recipe` · `data/recipes/ming3-tts-bf16.recipe` |
| **3D Shape** (`/generate`) | Hunyuan3D-2 | `rad-convert` |

### Embeddings, Rerankers & Speech Recognition

| Task | Models | Source |
|---|---|---|
| **Embeddings** (`/v1/embeddings`) | EmbeddingGemma 2 (text/image/video/audio), Qwen3-Embedding (0.6B/4B/8B), Nemotron-3.5-Embed (1B/8B), nomic-embed-text-v2-moe, ModernBERT | Serve HF checkpoints directly or `rad-convert` |
| **Rerankers** (`/v1/rerank`) | Qwen3-Reranker (0.6B/4B/8B), Nemotron-3.5-Rerank 8B, ModernBERT cross-encoders | Serve HF checkpoints directly; a ModernBERT classifier is declared one with `rad-convert --set retrieval.type=rerank` |
| **ASR** (`/v1/audio/transcriptions`, `/v1/realtime`) | Qwen3-ASR 1.7B (30 languages, live WebSocket), Cohere Transcribe 2 (14 languages, word timestamps)| [Qwen/Qwen3-ASR-1.7B-hf](https://huggingface.co/Qwen/Qwen3-ASR-1.7B-hf) · [Cohere Transcribe 2 BF16](https://huggingface.co/KharanHF/cohere-transcribe-2.0-radiance) |
| **Forced alignment** (`/v1/audio/align`, `timestamp_granularities` on speech) | Qwen3-ForcedAligner 0.6B (word times, 11 languages) | [Qwen/Qwen3-ForcedAligner-0.6B-hf](https://huggingface.co/Qwen/Qwen3-ForcedAligner-0.6B-hf) |

> **Format note:** Legacy block-FP8, MXFP4 trunk, M2XFP4 and ParoQuant containers from 1.x are refused at startup; use BF16, IQ8R, IQR-V4, EXL3-V3 or GGUF containers instead.

---

## Convert a Checkpoint

`rad-convert` packs a Hugging Face or GGUF checkpoint into a `.rad` container using recipes from `data/recipes/` (use `scripts/hfget.sh <org/repo> <dir>` to download):

```sh
# Pack as-is (BF16)
build/bin/rad-convert /srv/models/hf/XHToken-Spark-X2.6-4B -o spark-x2.6-4b-bf16.rad --max-ctx 4096

# Quantise with a recipe and bundle a drafter
build/bin/rad-convert /srv/models/hf/google/gemma-4-31B-it -o gemma4-31b-q8-df.rad \
  --recipe data/recipes/gemma4-31b-dense-bf16-q8-df.recipe \
  --set quantization_config.quant_method=compressed-tensors \
  --draft-model /srv/models/hf/z-lab/gemma-4-31B-it-DFlash

# Inside Docker (recipes live in /opt/radiance/share/radiance/recipes/)
docker run --rm -v /srv/models:/models --entrypoint rad-convert stilldeadcode/radiance ...
```

See [`docs/TOOLS.md`](docs/TOOLS.md) for all `rad-convert`, `rad-sidecar`, `rad-info`, `rad-kbench` and `rad-tune` options.

---

## Test

```sh
ctest --preset fast   # inner loop (<15 s); build.sh runs this
ctest --preset host   # all CPU/host tests (~5 min)
ctest --preset gpu    # GPU tests (require exclusive access to cards)
ctest --preset full   # host + gpu + out-of-tree plugin rebuild (oot)
```

---

## Documentation

| Document | Contents |
|---|---|
| [`docs/GUIDE.md`](docs/GUIDE.md) | Configuration keys, memory/TP/context/speculation tuning, HTTP & WS API reference, operations |
| [`docs/MULTIMODEL.md`](docs/MULTIMODEL.md) | Multi-model fleet serving, parking/eviction, pools, hot reload |
| [`docs/DOCKER.md`](docs/DOCKER.md) | Docker image, compose files, `docker run` flags, custom builds |
| [`docs/PREPARING_YOUR_RIG.md`](docs/PREPARING_YOUR_RIG.md) | Bare-metal setup guide for a multi-GPU AMD Linux host |
| [`docs/TOOLS.md`](docs/TOOLS.md) | CLI tools (`rad-convert`, `rad-info`, `rad-kbench`, `rad-tune`, `rad-sidecar`, `rad-yaml`, etc.) and recipe syntax |
| [`docs/ARCHITECTURES.md`](docs/ARCHITECTURES.md) | Supported model plugins, geometry and per-family notes |
| [`docs/PLUGIN.md`](docs/PLUGIN.md) | Writing kernel, architecture and quantiser `.so` plugins (ABI 51) |
| [`docs/IMPLEMENTATION.md`](docs/IMPLEMENTATION.md) | Contributor guide, layout and build conventions |
| [`docs/OPS.md`](docs/OPS.md) | Machine-checked op schema contract between arch plugins and kernel libraries |
| [`docs/KERNELS.md`](docs/KERNELS.md) | Kernel libraries and running `rad-kbench` verification/benchmarks |
| [`docs/DIAGNOSE.md`](docs/DIAGNOSE.md) | Built-in `diagnose` self-measurement and `--autodiagnose` verification modes |
| [`docs/DISAGG.md`](docs/DISAGG.md), [`docs/CPU-TAIL.md`](docs/CPU-TAIL.md) | Disaggregated prefill/decode pools and CPU-tail expert execution |
| [`docs/QWEN4-35B.md`](docs/QWEN4-35B.md) | Qwen4-35B-A3B conversion, calibration, DFlash2 and serving guide |
| [`docs/IQR.md`](docs/IQR.md), [`docs/MOE-W4.md`](docs/MOE-W4.md) | Low-bit quantisation formats (IQR-V1..V4, W4/W5/W6 MoE experts) |
| [`docs/KV-STREAMING.md`](docs/KV-STREAMING.md), [`docs/QSA.md`](docs/QSA.md), [`docs/YARN.md`](docs/YARN.md) | Long-context subsystems (host-streamed KV, QSA, YaRN) |
| [`docs/TP3.md`](docs/TP3.md), [`docs/LORA-ROTATED.md`](docs/LORA-ROTATED.md) | Arbitrary-world-size tensor parallelism (TP3/TP4) and rotated-trunk LoRA |
| [`spec.md`](spec.md) | Engine architecture specification |

---

## License

[Apache-2.0](LICENSE), copyright Deadcode and the radiance contributors. Keep [`NOTICE`](NOTICE) with any copy or derivative. Model weights retain their respective upstream licenses. The Docker image includes third-party libraries under their own licenses (listed in `/usr/share/doc/THIRD-PARTY` inside the image).

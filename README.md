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
| `main` (`feat/mesh-r214`) | upstream **2.14.0** + PP × TP + DP × TP/EP + QFN IQ4R performance recovery (12 kernel/host commits + `hybrid_active()` batch fix) |
| `2.14.0+mesh` (tag) | upstream **2.14.0** + PP × TP + DP × TP/EP baseline (`32fdffc7d`) |
| `2.12.1+mesh-v5` (tag) | upstream **2.12.1** + mesh baseline (`V5`) |
| `2.10.1+mesh` (tag) | upstream **2.10.1** + PP × TP + DP × TP/EP (predates upstream `#1008` peer barrier) |
| `feat/pp2-tp2` | PP × TP only |
| `feat/dp-ep-mesh` | DP × TP/EP only |

The two meshes are exclusive: `--pp` with `--dp-attn`/`--dp-size` is refused.

## Benchmarks

Standard model-specific benchmark: [`scripts/bench_mesh_models.py`](scripts/bench_mesh_models.py) (PP2×TP2 profiles plus `qfn-iqr-v4-tp4` and `qfn-iqr-v4-tp2`).
Each published run writes JSON results under `bench/results/<version>/` and updates
[`bench/results/SUMMARY.md`](bench/results/SUMMARY.md):

```sh
python3 scripts/bench_mesh_models.py \
  --version 2.14.0+mesh-v2 \
  --build /path/to/build \
  --models qfn-iqr-v4-tp4,qfn-iqr-v4-tp2,qfn-iqr-v4-pp2
```

Every model runs: memory/VRAM split, cold `32K` and `128K` prefills, `C=1` prose/code decode, **`32K`-depth and
`64K`-depth decode**, and concurrent decode (`C=8`/`C=32` on PP2, `C=4`/`C=8`/`C=16` on TP2/TP4, `256` tokens each,
`0` errors).

*(Note: `2.14.0+mesh-v2` ran at default `0 mV` card voltage offset after host reboot, whereas the earlier `2.14.0+mesh`
run had `-50 mV`; `bench_mesh_models.py` runs `C=1` immediately after cold `128K` prefill without warmup, so see the
warmed table below for steady-state `C=1` and concurrency comparisons.)*

### QFN IQ4R (`qwen3.8-next-flash-iqr-v4`) vs `v2.2.0` (warmed, `--warmup 2`, exact BF16 KV, `tp-wire: exact`)

**TP4 `adaptive+on` (`gen=2048, conc=1024`)**
| Build | Prefill `w_tps` | PROSE `ms/st (tps)` | CODE `ms/st (tps)` | C2 `w_tps (ms/st)` | C4 `w_tps (ms/st)` | C8 `w_tps (ms/st)` | C16 `w_tps (ms/st)` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `v2.2.0` | 6493.7 | 12.996 (292.36) | 13.001 (424.60) | 407.1 (13.53) | 595.2 (18.55) | 831.3 (25.97) | **1085.2** (40.21) |
| **`2.14.0+mesh-v2`** | **7457.5 (+14.8%)** | **11.785 (297.07)** | **12.451** (423.94) | **419.7** (13.72) | **632.1** (19.90) | **840.2** (26.08) | 1064.0 (**38.63**) |

**TP2 `adaptive+on` (`gen=2048, conc=1024`)**
| Build | Prefill `w_tps` | PROSE `ms/st (tps)` | CODE `ms/st (tps)` | C2 `w_tps (ms/st)` | C4 `w_tps (ms/st)` | C8 `w_tps (ms/st)` | C16 `w_tps (ms/st)` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `v2.2.0` | 5414.0 | 16.641 (212.18) | 17.804 (**320.43**) | **340.9** (17.41) | 477.3 (23.26) | 616.7 (31.95) | 801.3 (50.22) |
| **`2.14.0+mesh-v2`** | **5477.9 (+1.2%)** | **16.603 (224.68)** | **17.757** (318.61) | 299.6 (**16.74**) | **496.9 (22.73)** | **621.5** (35.98) | **836.8** (52.98) |

Key fixes on top of `2.14.0+mesh` (`32fdffc7d`): dirty-VRAM karg tracking + batched multi-rank HDP flush/doorbell,
`gdn_recurrent_update` wave-uniform bounds exit (`priv 148 -> 88 B`), race-free per-reader bloom+Dekker epoch in
`avx_ngram`, `HAS_SKIP` specialization + `C_zero` spill removal in `moe_gemm_q`, `M <= 64` chaining in
`gemm_i8a8`/`moe_down_dec`, `moe_iqr` compact path/fast grid div/`dec_map` off, `O_LDSB` on KVP prefill split, AR
micro-opts, and `hybrid_active()` (`running_.size() <= 2`) eliminating `D6->V` issue-ahead stalls (`28/159 -> 1/155`
`>1500 µs`, mean `1442.8 -> 735.5 µs` at C8) while preserving `draft-hybrid`'s `C=1` code boost.

*(C16 TP4 `w_tps` `1064.0 vs 1085.2` and C2 TP2 `w_tps` `299.6 vs 340.9` track lower `tok/st` from adaptive
draft-window FP divergence; raw `ms/st` beat `v2.2.0` on both (`38.63 vs 40.21 ms` and `16.74 vs 17.41 ms`).
`2.14.0+mesh-v2` PP2 `C32` improved from `1948.1 (20.03 ms/st)` to `1973.3 (13.90 ms/st)` in `bench_mesh_models.py`.)*

See [`bench/results/SUMMARY.md`](bench/results/SUMMARY.md) for the full side-by-side table across all versions.
Upstream 2.11–2.14 intentionally keeps a hardware AQL barrier behind every `peer_inflight` collective for open issue
[`#1008`](https://codeberg.org/StillDeadcode/radiance/issues/1008) (`gfx1201` TP2 hang), and `r4d_ar_seq.h` retains
`s_wait_storecnt 0x0` for safety.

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

Under `--pp` the server serves DFlash2 on `museglimmer` (`--pp 2`) and refuses tree drafters and
other DFlash2/block drafters; see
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

## Testing

```sh
ctest --preset fast   # inner loop (<15 s); build.sh runs this
ctest --preset host   # all CPU/host tests
ctest --preset gpu    # GPU tests (require exclusive access to cards)
```

## Engine & Documentation

The underlying inference engine is upstream [StillDeadcode/radiance](https://codeberg.org/StillDeadcode/radiance)
(Apache-2.0, C++20/HIP), serving OpenAI, Anthropic, vLLM, and llama-server APIs with `.so` architecture, kernel, and
quantiser plugins.

| Document | Contents |
|---|---|
| [`docs/PP.md`](docs/PP.md) | Pipeline parallelism (`--pp 2`) design, splits, handoff, decode lanes, and limits |
| [`bench/results/SUMMARY.md`](bench/results/SUMMARY.md) | Published PP2×TP2 benchmark results by version |
| [`docs/GUIDE.md`](docs/GUIDE.md) | Configuration keys, memory/TP/context/speculation tuning, HTTP & WS API reference |
| [`docs/MULTIMODEL.md`](docs/MULTIMODEL.md) | Multi-model fleet serving, parking/eviction, pools, hot reload |
| [`docs/TOOLS.md`](docs/TOOLS.md) | CLI tools (`rad-convert`, `rad-info`, `rad-kbench`, `rad-tune`, `rad-yaml`, etc.) |
| [`docs/ARCHITECTURES.md`](docs/ARCHITECTURES.md) | Supported model plugins, geometry and per-family notes |
| [`docs/PLUGIN.md`](docs/PLUGIN.md) | Writing kernel, architecture and quantiser `.so` plugins |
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

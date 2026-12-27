# Pipeline parallelism: `--pp 2` on `--tp 4`

`--tp 4 --pp 2` runs a model as two tensor-parallel stages of two cards each. Each stage holds
only its own layers and their KV cache, so a card holds half the weights and half the cache of
the TP2 deployment.

```yaml
models:
  qwen4:
    model: /models/qwen4-35b-a3b-iq6r-long-mtp.rad
    tp: 4
    pp: 2
    pp-split: 22,18     # optional; the default is even, or two layers more on stage 0 behind MTP
```

## Stages and ranks

`--tp` must be a multiple of `--pp`. Each stage is `tp / pp` ranks wide
(`rad_build_tp_inner`). The **last** stage holds ranks `[0, tp/pp)`, so rank 0, the engine's
lead, owns the output head, the sampler and the drafter as it does without a pipeline
(`rad_build_pp_stage_of`). With four cards:

| stage | ranks | layers (40-layer Qwen4-35B) | also |
|---|---|---|---|
| 0 | 2, 3 | 0..19 (0..21 behind MTP) | token embedding, n-gram embedding (PLE), vision tower |
| 1 | 0, 1 | 20..39 (22..39 behind MTP) | output head, sampler, MTP head (and its own token embedding) |

The default split is even without a drafter. With the MTP head drafting it gives stage 0 two
layers more (22,18 of 40, 26,22 of 48): the last stage also runs every draft round, and under
decode lanes it was the busy stage (see "Decode lanes"). `--pp-split L0,L1` sets the layer counts
instead; they must add up to the model's layer count, and the n-gram embedding's layer must be
in stage 0.

## Communicators

`comm_of()` (core/rad_core.h) gives every op its group:

- Collectives (`all_reduce`, `all_gather`, the fused AR ops) run on the stage's TP group:
  rank = TP rank, world = `tp/pp`, sub-communicator = stage.
- `p2p_send` / `p2p_recv` run on a two-wide link between equal TP ranks of adjacent stages
  (sender rank 0, receiver rank 1).

The plugin registry keys instances by `(sub + 1) * 1000000 + tp_group`, so two stages never
share a rendezvous.

## The handoff (`p2p_send` / `p2p_recv`)

Stage 0 ends its step with `p2p_send(b_h)`, the residual stream `[T, hc * n_embd]`. Stage 1
starts with `p2p_recv(b_h)`.

- **libr4d** (`libr4d/r4d_p2p.hip`): the receiver owns two fine-grained landing slots, so a send
  can run one handoff ahead (enough for three decode steps in flight, see "Three steps in
  flight"). The sender:
  1. waits for the receiver's ack of handoff `seq - 2`;
  2. pushes the rows with a running archk hash;
  3. stores a salted check word;
  4. release-stores the flag.

  The receiver waits for the flag, checks the word while copying out, and acks. The launch uses
  1 block per 32 KiB, at most 16 blocks. It is graph-safe and needs no host sync.
- **libref**: a two-slot mailbox per link.
- **libavx**: no rows. As with the collectives, libavx serves world size 1 only. A handoff has no
  world-1 form, so `avx_check` exempts it from the coverage check by name.

Kernels take the row count from the operand view, never from the ranged `M`. `M` arrives as its
bucket's bound, and reading it moved the whole slot on every decode step.

`r4d_selftest --case p2p_send_push` checks every handoff bit for bit: heights T = 1..2048 of
`[T, 16384]` bf16, 3 runs of 8 back-to-back handoffs. It also times one-way latency and bandwidth.
`R4D_P2P_LINKS=0:2,1:3` picks the links.

## The engine

- Only the last stage samples, drafts and couples (`Engine::samples`, `sampling_ranks()`).
- The first stage runs no advance but the trunk's (sched/advance.h `ADV_TRUNK`, before a step
  issued ahead), which only reads the StepSlots. It reads a mirror of its last-stage peer's
  slots (`Rank::pp_slots[2]`, `Engine::pp_mirror_slots`): every step ends with a copy of the
  peer's slots into the mirror the step before did not write, on the peer's stream behind the
  step's last advance. Cross-card events order the copy behind that mirror's last read and the
  read behind the copy.
- One block table serves every rank. KV block counts are capped at the least rank's, and every
  stage declares the same KV groups in the same order. That includes the n-gram embedding's
  windows (`PleLayer::declare_groups`), which only stage 0 reads.
- A step that was not issued ahead keeps the TP step gate unless another engine contends for the
  cards. The drain that hands the gate back would otherwise serialize the stages.

Prompt chunks overlap across stages: stage 0 runs chunk k+1 while stage 1 runs chunk k.

## Decode lanes

A decode step depends on the token the step before sampled, so a step that continues the open
step's rows cannot enter stage 0 before stage 1 has finished the open step. With enough decoding
sequences the step issued ahead therefore carries a different set: two disjoint **lanes**
alternate, and stage 0 runs one while stage 1 (with the sampler and the drafter) runs the other.

Lanes start at two decoding sequences, or at four behind a drafter: two one-sequence lanes run
the drafter's passes twice as often for the same tokens, which costs more than the overlap gains
(Qwen4-35B MTP at two streams: 452 tok/s in lanes, 538 without). Below the threshold every
sequence goes in every step.

- **Which rows** (`Scheduler::lane_pick_locked`). The step issued ahead carries the decoding
  sequences the open step does not. Their last step has committed, so their StepSlots, their
  published proposal (`set_draft`) and `n_computed` are final, and they are device rows as in
  any step issued ahead. A lane takes at most half the decoding sequences (rounded up). With
  nothing outside the open step (one sequence, or right after a step built after the commit) the
  step continues the open step's first half, which starts the alternation. No lane ids are
  stored: the open step's complement is the next lane. Finishes, arrivals and an odd count
  rebalance at the next step, and a sequence a lane leaves out goes in the step after.
- **When not.** An arrival (admission), a prompt mid-chunk, a held prefill, a grammar that
  cannot rewind, a suffix-hot sequence or a full pool need a step built after the commit
  (`step()`), as without lanes; that step carries every sequence, and the alternation starts
  again after it. A sequence is a lane candidate once a step that produced a token for it has
  committed (`SchedReq::lane_ready`).
- **Stage 0's slots.** A continuation's trunk reads the mirror of the open step's end, which
  waits for stage 1 as it must. A lane's reads the mirror of the step before (`Scheduler::
  next_lane`, `Engine::pp_trunk_mirror_`), which holds every sequence the open step does not
  carry, so stage 0 waits for nothing of the open step.
- **Issue order** (`Engine::pp_lane_early`). With a drafter, the host can wait inside the open
  step's draft rounds (`--draft-depth adaptive` reads their statistics). A lane is therefore
  built right after the open step's acceptance and released to stage 0 alone (`issue_stage_`),
  before any round. `issue_ahead` releases it to stage 1 behind the drafter, building it again
  when the drafter's builds have replaced the slab: every build uploads to every rank in the same
  order, so each stage's slab holds the lane's build when its pass reads it.
- **Draft sizes.** A lane row verifies the proposal its last step published, cut to the window
  as `step()` cuts it. The card drafted at least that many, and the commit emits accepted tokens
  from the host's copy. `--draft-depth-load`'s online calibration keeps each lane's pending chain
  until that lane's verify settles it.
- **Safety.** A sequence is in at most one of the two steps in flight. A cancel or finish frees
  its blocks once the step carrying it has committed (`in_step` covers both steps), as for any
  step issued ahead. Preemption runs only in `step()`, with nothing in flight.

`RADIANCE_PP_LANES=N` starts lanes at N decoding sequences instead, and `0` turns them off. The
server logs which (`pp: decode lanes from N decoding sequence(s), D steps in flight` or
`pp: decode lanes off`).

### Three steps in flight

With two steps in flight, the first stage finishes the other lane (N + 1) at about the time the
last stage finishes the open step N, and then idles until the host has collected and committed N
and built and issued N + 2. That host turnaround cost the first stage about 18% of its time at
eight streams. By default the engine therefore keeps a third step in flight: N + 2, the open
lane's next step, is built and issued before N commits (`Scheduler::step_next2`,
`Engine::issue_ahead_pp3`). `RADIANCE_PP_DEPTH=2` turns this off, on the same binary.

- **Rows.** N + 2 continues N's rows, as a step issued ahead of a non-pipelined deployment does:
  device rows at the furthest context N can reach, verifying the drafts N's drafter issued
  (`expect_draft`, `draft_next`). Leftovers (committed decoding sequences in no step in flight)
  join it, leftovers first, and it takes at most half the decoding sequences (rounded up). A row
  of N that N + 1 already continues is not N + 2's, nor is one N surely brings to `max_tokens`.
  Uneven lanes after a finish therefore even out within two steps, and a row left out waits at
  most one extra step.
- **When not.** As for a lane: an arrival, a prompt mid-chunk, a held prefill, a grammar that
  cannot rewind or a suffix-hot sequence, and below the lanes' threshold. The steps in flight then
  drain and `step()` builds the next one after the last commit.
- **Issue order.** Every step issued ahead goes to the first stage when it is built and to the last
  stage one step later, behind the open step's sampler, acceptance and draft rounds; issued
  earlier, the last stage would run it before them. At N's end (behind its drafter and the mirror
  copy of its slots) the engine:
  1. builds N + 2 and releases it to the first stage, whose trunk reads the mirror of N's end, so
     it waits on the card for the last stage's N instead of the host's commit;
  2. releases N + 1 to the last stage, building it again because step 1 replaced the slab (every
     build uploads to every rank in order). That leaves the slab holding N + 1 for its sampler and
     acceptance in the next step.
  While another engine contends for the cards, or a flex or quiet window waits, only step 2 runs,
  so the steps in flight drain.
- **Mirrors and landing slots stay at two.** N + 2's trunk reads the mirror of N's end. The copy
  into a mirror waits for the trunk that last read it (`pp_read`), and that trunk runs on the first
  stage before the step whose end overwrites the mirror can reach the last stage. Likewise every
  step issued two ahead waits for the open step's end, which comes after the last stage has
  received the open step's handoff. So at most two handoffs are ever unreceived, which
  `p2p_send`'s two parity slots and its wait for the ack of handoff `seq - 2` already cover.
- **Safety.** A sequence is in at most one of the two steps issued ahead (`entry_next`,
  `entry_next2`). `Scheduler::carried` covers both: commit keeps the blocks, state slots and KV
  tail of a sequence one of them carries, `take_completed` keeps its sampler state, and `set_draft`
  checks the published count against the one the carrying step verifies. A sequence that ends at
  N's commit (end of generation, `max_tokens`, cancel) has a row in N + 2 that runs on the card and
  emits nothing at N + 2's commit (its request is no longer running), and its blocks go back after
  that commit.

What it buys, on 2.10.1 (Qwen4-35B IQ6R, C = 8, 384–1024 tokens a stream, `rocprofv3` kernel
trace; "both" is the time both stages run at once):

| C = 8 | depth 2 | depth 3 |
|---|---|---|
| spec 0: stage 0 / stage 1 / both busy | 81% / 89% / 72% | 86% / 95% / 83% |
| spec 0: time a handoff | 4338 µs | 4051 µs |
| MTP: stage 0 / stage 1 / both busy | 81–84% / 91–93% / 74–79% | 74–77% / 83–87% / 61–67% |

Without a drafter the third step closes the host's gap: the first stage now waits only for the
last, which is busy 95% of the time and so the bound. Decode gains up to 3% at 16–32 streams and
is level below. Behind MTP the host already has the draft rounds to queue every step, and depth 3
adds a second release and a second build of the open step to that. Under the profiler's
per-dispatch cost the stages then wait on the host more, not less. Untraced, MTP decode is level
with depth 2 (±2%, see the table below).

Decode, aggregate tok/s, 2048 tokens a stream, default splits (20,20 / 24,24 at spec 0, 22,18 /
26,22 behind MTP); TP4 for scale:

| | TP4 | PP2 d2 | PP2 d3 |
|---|---|---|---|
| Qwen4-35B spec 0, C = 1 / 8 / 16 / 32 | 226 / 1044 / 1597 / 1421 | 186 / 976 / 1496 / 2201 | 186 / 966 / 1490 / 2266 |
| Qwen4-35B MTP, C = 1 / 8 / 16 / 32 | 514 / 1374 / 1779 / 2248 | 321 / 1666 / 2239 / 2925 | 321 / 1680 / 2298 / 2961 |
| QFN spec 0, C = 1 / 8 / 16 / 32 | 170 / 726 / 1079 / 1362 | 141 / 675 / 1001 / 1424 | 142 / 686 / 1028 / 1468 |
| QFN MTP, C = 1 / 8 / 16 / 32 | 271 / 857 / 1121 / 1477 | 194 / 952 / 1264 / 1714 | 196 / 936 / 1241 / 1752 |

MTP decode at two to four streams swings ±25% from run to run on either depth, with the text
the batch happens to produce: the step and acceptance counts of a run match between depths.

Measured before 2.10.0 on 4× R9700 (2048 tokens a stream, aggregate tok/s, lanes off → on, TP4 for scale):

| C=32 | lanes off | lanes | TP4 |
|---|---|---|---|
| Qwen4-35B, spec 0 | 1534 | 2277 | 1994 |
| Qwen4-35B, MTP adaptive | 2082 | 2699 | 2302 |
| QFN, spec 0 | 999 | 1357 | 1331 |
| QFN, MTP adaptive | 1246 | 1594 | 1465 |

With lanes, both stages run at once 69–71% of the time at eight streams (rocprofv3), against 0%
without. Behind a drafter the last stage is the busier one (it also runs the draft rounds), so
MTP decode gains a few percent at 16+ streams from a split shifted toward stage 0, which is
therefore the default behind the MTP head (22,18 on Qwen4-35B, 26,22 on QFN). That costs about
7% of 32K prefill; a prefill-heavy deployment can pass `--pp-split 20,20` (`24,24`) to keep the
even split.

## Media (images and video)

The vision tower lives on stage 0 alone, the stage that owns the token lookup. Stage 1's ranks
declare no tower.

- **Encoder passes.** `Engine::enc_rank()` is the first stage's first rank (rank 2 with four
  cards), since rank 0 belongs to the last stage. `run_encodes` runs a pass only when no step is in
  flight on the host side: no step issued ahead and no half-issued `pp_pend_` / `pp_early_`. It
  releases the pass to stage 0 alone (`issue_stage_ = 0`), reads its rows back from `enc_rank()`
  and fences only stage 0's streams. Stage 1 may still be finishing its half of the step before;
  the pass neither reads nor writes anything of it. The server's media setup (processor, patch
  budget) reads the encoders from that rank's program too.
- **Rows and positions.** `BatchBuilder` takes the encoders from the first rank whose program
  declares one. Every rank stages a step's encoder rows and its 3-D M-RoPE positions
  (`RadBatch::rope_pos`): stage 1's full-attention layers rotate at them, and stage 1's MTP head
  scatters the rows over its own token lookup, as it does without a pipeline. Each stage sums its
  vocabulary-sharded lookup over its own ranks, so each stage's first rank (0 and 2) gets the rows
  and the others get zeros. Only the tower's ranks are sent, and charged for, an encoder pass's
  pixels.
- **`--vision-tower-placement ram`** pins each rank's own tower: two copies with four cards, on
  stage 0's ranks. Stage 1 pins none and places none (`rank_cfg_`). Before this, the pin was
  `--tp` times the largest rank's tower.

Measured with Qwen4-35B IQ6R (bf16 KV, `--tp-wire exact`, 16 × 65536):

| | `vram` | `ram` |
|---|---|---|
| tower | 852 MiB a rank, on 2 of 4 ranks | the same, pinned on ranks 2 and 3 only |
| host pool, ranks 0–1 / 2–3 | — | 485 MiB / 1.31 GiB (embedding / + tower) |
| pinned by the process | 47.97 GiB | 49.63 GiB (+2 towers) |
| KV at 32 × 262144 | 22.79 GiB a card, 4.40 M tokens | 23.41 GiB a card, 4.53 M tokens |

- **Greedy parity with TP2.** Four images (a 2400×1216 chart of 2.9K prompt tokens, a logo, a
  photo, a 2×2 test pattern) were described in 160 tokens, plus three text prompts. The output
  matched TP2 byte for byte under `vram` and `ram` at spec 0, and behind MTP against TP2 behind MTP.
  Behind MTP, PP2 also drafted and accepted exactly what TP2 did (879 / 540).
- **Images under load.** Four image prompts arrived 1.5 s apart while six streams decoded 512
  tokens each. That gave 0 errors and 0 hangs, under `vram`, `ram` and MTP, and on Flash-Next IQ5R
  under `ram`. The image answers then diverge late from the solo ones at a near-tie, as plain TP2's
  do in the same run (batch composition).
- `--mm-max-patches 0 --vision-tower-placement ram` warns, places nothing and refuses images with
  501.

## Not supported under `--pp`

Tree drafters, DFlash2 / block drafters on architectures other than `museglimmer` (and any
non-DFlash2 drafter on `museglimmer`), and `--pp` other than 2 (`qwen4exp` and `museglimmer`
support `--pp 2`). `--pp` and DP attention (`--dp-attn`, `--dp-size`) are
exclusive meshes: the config refuses the pair.

## Long prefill

The setup is Qwen4-35B, a 109K-token prompt, one stream, and a launcher that spans prefill steps
(`--prefill-span 8 --prefill-span-pass step --prefill-span-first on`) behind the MTP drafter.
Under it TP2 prefills at 14.5K tok/s. PP2 × TP2 runs at 24.7K with the defaults: the MTP split
22,18 and `--max-num-batched-tokens 8192`.

**Where the defaults lose time** (rocprofv3, one request):
- **Stage balance.** Stage 0 is busy 89% of the time and stage 1 74%. Stage 0 runs two layers
  more for the drafter's sake, so it launches about 20% more kernels.
- **The bubble.** While the last step crosses stage 1, stage 0 idles; that is about 6% here.

**What does not help:**
- The all-reduces are about a fifth of a stage's time. They are the coded, staged one-shot,
  already link-bound.
- A tapered tail (smaller last steps) changes nothing. With two stages taking a step in the same
  time, a prompt takes the sum of its steps plus its *largest* step, in whatever order the
  steps come.

**What helps: smaller and balanced steps**

| `--pp-split` | 2048 | 4096 | 6144 | 8192 | 16384 |
|---|---|---|---|---|---|
| 22,18 (MTP default) | | 25.4K | | 24.7K | 23.6K |
| 20,20 | 26.4K | **27.1K** | 26.9K | 26.3K | |

Other splits at 8192: 21,19 gives 25.7K, 19,21 25.9K, and 18,22 24.9K.

`--pp-split 20,20 --max-num-batched-tokens 4096` reaches 27.1K tok/s, 1.88× TP2. Under these
two flags:
- C = 1 decode behind the MTP drafter stays at 318–320 tok/s (fixed draft window).
- C = 8 is within run-to-run noise.
- The KV pool is the same size.

For many streams, keep the drafter's default split: 22,18 measured 7% faster C = 32 decode
(above).

Even with perfect balance and no bubble, a stage's busy time bounds this prompt at about 30K
tok/s. Going past that needs less work a token, which TP2 would gain from as well.

## Options under `--pp`

Each of these was served under `--pp 2 --tp 2` and gave the same six greedy texts as the plain PP
launch (or, for the drafter options, as TP2 with the same drafter), with valid JSON mode, a 5K-token
prompt and C = 4 decode. Qwen4-35B unless marked; QFN is Flash-Next.

| Area | Options |
|---|---|
| Placement | `--placement` tiered / all-VRAM / with a host pool, layer offload, `--embedding-placement vram`, `--weights-disk-tier` (with `--host-pool-mib`) |
| Tables | `--ngram-placement ram`, `ram-fit`, `disk`, `auto` (also on QFN); `--vision-tower-placement vram`, `ram`, `auto` (also on QFN; with media, see "Media") |
| Prefix and prefill | `--prefix-cache-mib`, `--prefix-resume nearest`, `--prefill-room-gate`, `--prefill-span` / `-pass` / `-first` |
| Checkpoints | `--checkpoint-policy`, `--checkpoint-tip` |
| Drafters | MTP with suffix, traversal and hybrid drafts; `--num-speculative-tokens auto`; block verify with a fixed `--draft-window` (QFN MTP too) |
| Split | `--pp-split 21,19` |

With `--mm-max-patches 0`, `--vision-tower-placement ram` has no tower to place: it warns and
places as `vram`. Each of these is refused at startup with a message that names the cause:

- `--ngram-placement vram` when the table does not fit;
- `--weights-disk-tier` without the pinned staging it needs;
- an impossible `--pp-split`;
- a `--control-vector` that does not exist.

`--draft-window adaptive` is not reproducible from run to run on plain TP2 either, so it cannot
be compared bit for bit. qwen4exp has no LoRA path, at any `--pp`.

## Known issues

- **A long-prompt parity miss on the measuring rig was a card, not `--pp`.** A greedy request with a
  prompt of about 20K tokens came back different from one session to the next (the first token's
  logprob −0.317 against −0.280, then a near-tied later token). That one card does the same with no
  collective at all, serving alone (four sessions, four values), where another card repeats one
  value exactly. Plain TP2 varies on every pair that holds it and is exact on every pair that does
  not. Its link and error counters are clean. That card is one of the
  four a PP2 × TP2 run needs, so `--pp` cannot be checked on that prompt there. On it, a 4K-token
  prompt, short prompts and decode reproduce exactly and match TP2 bit for bit.
- **Single-stream MTP decode trails TP2 under dynamic clocks.** At C = 1 behind MTP, a step costs
  about 1 ms more than on TP2 (8.95 against 7.96 ms on Qwen4-35B: 322 against 362 tok/s) with the
  same steps, drafts and acceptance, whatever the split. Spec 0 is level (186 tok/s on both).
  `rocprofv3` traces and a TP2 check on the stage-0 card pair alone (which matches TP2 at 361.8
  tok/s) trace the gap to GPU power management: at C = 1 with MTP, stage 1 stays 100% busy (its
  `p2p_recv` spins while waiting for stage 0, so every stage-1 kernel runs at TP2 speed), whereas
  stage 0 sits idle for ~4.7 ms each step behind stage 1 + 4 draft rounds and downclocks / enters
  GFXOFF under default DPM (`auto`), slowing stage-0 kernels by 30–75%. From C = 4 up, decode lanes
  keep both stages busy without multi-millisecond idle gaps and the penalty disappears.

## mistrallarge5 (NemoChonk Nano 95B / Flash 422B)

`--tp 4 --pp 2` serves `mistrallarge5` as two TP2 stages too. For this architecture `--pp-split
L0,L1` counts **blocks** (transformer layers), not sublayers: `20,20` on Nano's 40 blocks,
`26,26` on Flash's 52 blocks (the default is an even block split). Both stages must carry at
least one GDP block and the same number of sparse-attention blocks. Stage 0 owns the token
embedding and sends the `[T, 3*E]` wide residual; stage 1 owns the residual readout, output
head, sampler and MTP drafter. `expert-split experts|width` partitions each stage's layers
across its two TP ranks. The MTP head's separate BF16 core KV group (when the trunk cache is
FP8) is mirrored on stage 0 as an unused group so both stages declare the same KV groups in the
same order.

## museglimmer (Muse Glimmer 30B / 1.5)

`--tp 4 --pp 2` (`tp=4, pp=2` in model config, `tp_inner=2`) runs `museglimmer` as two TP2 stages.
Ranks `0,1` are stage 1 (last); ranks `2,3` are stage 0 (first). `--pp-split L0,L1` splits the
52 layers (`26,26` by default, validated `L0 + L1 == n_layer` and `1 <= L0 < n_layer`); `pp > 2`
is refused with `RAD_E_UNSUPPORTED`.

- **Stage 0** owns `token_embd` (row-sharded over its TP2 group), `embed_lookup`, exact
  `world_size=2` embed all-reduce, weightless embedding norm, `scatter_rows` and the vision tower
  (group base `n_layer + 64`, disjoint from the DFlash2 layer groups at `n_layer`). Only stage 0's
  local TP rank 0 (engine rank 2, `enc_rank()`) runs tower encoder passes; other ranks no-op. It runs layers `[0, L0)` with absolute
  layer ids and sends the residual `b_x` to stage 1.
- **Stage 1** receives residual `b_x` into its trunk at the start, runs layers `[L0, n_layer)` with
  absolute layer ids, and owns `output_norm`, `output.weight`, logits and softcap, the sampler and
  the DFlash2 drafter (also holding `token_embd` for draft-token embedding). Non-last stages no-op
  on `draft_pass != 0`; `Engine::block_pass` also releases only the last stage
  (`issue_stage_ = pp - 1`) and `issue_block_drafter` calls `pp_lane_early()` before draft passes so
  PP decode lanes overlap the block drafter. Tree drafters stay unsupported.
- **DFlash2 taps and KV groups under `--pp`.** Target taps `[t0, ...]` local to stage 0 (`t < L0`)
  are captured into `draft_src` on stage 0, packed by BF16 `cast` into a contiguous `tap_tx`
  buffer of width `max(k, 2) * E` (distinct from residual `E` so `r4d_p2p` rendezvous keys never
  collide, including `k = 1`) and sent after the residual; stage 1 receives into `tap_rx` after its
  layers and casts the columns back into their original `draft_src` positions (`t * E`), where
  local stage-1 taps already wrote their columns. `kv_sliding`, `kv_full` and (when the drafter is
  served) mirrored `kv_draft` (+ `kv_draft_full` for mixed drafters) are declared in that fixed
  order on every rank with block size pinned to `RAD_KV_BLOCK` (16); stage 1 reuses the predeclared
  `kv_draft` via `Dflash2MetaOpts::kv_draft_predecl`. Shorter trunk groups on a stage are padded
  with unused dummy layer ids so bound-layer counts, `n_blocks` and `n_states` match across all
  four ranks for any split.
- **Media input under `--pp`.** `museglimmer` serves images under `--pp 2` on stage 0 without
  `--mm-max-patches 0` (`qwen4exp` and `mistrallarge5` currently serve text only under `--pp`).

## Not supported under `--pp`

Media input on `qwen4exp` and `mistrallarge5` (pass `--mm-max-patches 0`; `museglimmer` serves
vision on stage 0), tree drafters, DFlash2 / block drafters on other architectures and non-DFlash2
drafters on `museglimmer`, and `--pp` other than 2.

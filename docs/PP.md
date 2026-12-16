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
| 0 | 2, 3 | 0..19 (0..21 behind MTP) | token embedding, n-gram embedding (PLE) |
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
  can run one handoff ahead. The sender:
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
server logs which (`pp: decode lanes from N decoding sequence(s)` or `pp: decode lanes off`).

Measured on 4× R9700 (2048 tokens a stream, aggregate tok/s, lanes off → on, TP4 for scale):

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

## Not supported under `--pp`

Media input (pass `--mm-max-patches 0`), DFlash2 / block drafters, tree drafters, and `--pp`
other than 2 (qwen4exp only). `--pp` and DP attention (`--dp-attn`, `--dp-size`) are
exclusive meshes: the config refuses the pair.

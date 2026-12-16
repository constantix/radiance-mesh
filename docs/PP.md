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
    pp-split: 20,20     # optional; the default is an even split
```

## Stages and ranks

`--tp` must be a multiple of `--pp`. Each stage is `tp / pp` ranks wide
(`rad_build_tp_inner`). The **last** stage holds ranks `[0, tp/pp)`, so rank 0, the engine's
lead, owns the output head, the sampler and the drafter as it does without a pipeline
(`rad_build_pp_stage_of`). With four cards:

| stage | ranks | layers (40-layer Qwen4-35B) | also |
|---|---|---|---|
| 0 | 2, 3 | 0..19 | token embedding, n-gram embedding (PLE) |
| 1 | 0, 1 | 20..39 | output head, sampler, MTP head (and its own token embedding) |

`--pp-split L0,L1` sets the layer counts; they must add up to the model's layer count, and the
n-gram embedding's layer must be in stage 0.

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
- A first-stage rank advances its step state (sched/advance.h) from the ids its last-stage peer
  sampled or proposed. They are copied on the peer's stream behind its sampler and ordered by
  cross-card events (`Engine::pp_source_ids`). The copy is made only in the modes that read ids,
  and only on steps that sampled something, so prompt chunks never wait on the last stage.
- One block table serves every rank. KV block counts are capped at the least rank's, and every
  stage declares the same KV groups in the same order. That includes the n-gram embedding's
  windows (`PleLayer::declare_groups`), which only stage 0 reads.
- A step that was not issued ahead keeps the TP step gate unless another engine contends for the
  cards. The drain that hands the gate back would otherwise serialize the stages.

Prompt chunks therefore overlap across stages: stage 0 runs chunk k+1 while stage 1 runs chunk k.
Decode steps run the stages in series. A decode step depends on the previous step's token, and
ping-pong lanes, which would overlap two disjoint halves of the batch, are not implemented.

## Not supported under `--pp`

Media input (pass `--mm-max-patches 0`), DFlash2 / block drafters, tree drafters, and `--pp`
other than 2 (qwen4exp only).

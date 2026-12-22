<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# KDA 2FP4 checkpoint replay

This opt-in path reduces persistent Kimi KDA recurrent-state storage on
Blackwell SM100/SM103. It supports one-token decode and DSpark verification
with up to seven draft tokens. Activations are BF16 and K=V=128. The
existing recurrent decode remains the default.

Enable it in a serving YAML:

```yaml
kv_cache_config:
  use_kv_cache_manager_v2: true
  mamba_state_config:
    kda_2fp4_replay: true
```

`kda_2fp4_replay` defaults to `false`; omitting it keeps the ordinary
recurrent-state path. Set it explicitly to `true` to enable packed checkpoints.

The checkpoint contains a primary NVFP4 tensor, an NVFP4 residual, their
E4M3 block-16 scales, and a shared FP32 outer scale per head. Rounding is
round-to-nearest-even. The complete payload is owned by V2, including
snapshots, suspension, and head-wise disaggregated transfer. A 128x128
head uses 18,448 bytes, including alignment, versus 32,768 bytes for BF16
and 65,536 bytes for FP32, Kimi's default state dtype. There is no persistent
dense state mirror. `mamba_ssm_cache_dtype` selects
the ordinary recurrent path's dtype; it does not change this packed format.

Each scheduled prefill call reads and writes the V2-owned 2FP4 checkpoint
directly. The optimized BT16 prefill kernel reconstructs primary plus
residual into its FP32 recurrent state before the first chunk and packs
the final state once after the last; sequences without an initial state
start from zero without reading their checkpoint. This also applies to
chunked-prefill continuations and prefix-cache hits. Temporary internal
KDA chunk states stay dense and are not separately quantized. The FLA
fallback reconstructs temporary FP32 rows instead and packs them after the
call, with the same quantization points. Every prefill call repacks the
checkpoint, so a prompt split into N chunks is requantized N times, and a
suspended request's history fold requantizes it once more; each repack adds
its own rounding error.

Decode leaves the checkpoint unchanged between commits. It dynamically
quantizes the decayed K/Q checkpoint operands to NVFP4 and uses native
block-scaled MMA. Only the primary checkpoint participates in replay.
Accepted K/U are cached in BF16 and cumulative per-key G in FP32. The
history window is 16; rollover reconstructs both checkpoint terms and
commits the cached updates. The histories live in a table beside the KV cache
pools, one row per request that holds a recurrent state; the table and the
per-batch buffers are reserved from the device KV budget before the pools are
sized. Suspending a request commits its pending entries into the checkpoint, as
a window that ends at the last pending entry, and frees its row, so the request
resumes with an empty history. Its later outputs therefore depend on when the
scheduler suspended it. A finished request's partial history is discarded: V2
makes only prefill-phase recurrent state reusable. Below 1,536 (row, head) items per
layer, one CuTe DSL launch per layer fuses Conv4, Q/K normalization, replay,
and output RMSNorm/gating without changing their calculations. The same
launch commits a full window: the CTA that appends the sixteenth entry of a
head repacks that head's checkpoint, and the last CTA of each batch row
advances its history length. Larger grids run a persistent decode kernel.
For up to 1,024 rows, a second persistent kernel then repacks the
checkpoints of the rows whose window filled; above that, the decode kernel
commits inline. Their work counters and per-row commit flags live in a small
workspace (`replay_workspace()`) that the cache manager allocates once; every
launch returns it to zero. The launch variants compute the same values but
not with identical instructions: the mid-grid variant forms the SiLU
reciprocal differently, and the persistent commit decays the K panel in one
exponential rather than two. They agree bit for bit on the unit tests'
outputs and histories and to a relative 1e-5 on the repacked checkpoints. Batch size, slot-pool capacity, and
cache/projection row strides are runtime parameters. With PDL, checkpoint
and history loads overlap the preceding kernel.

## DSpark decoding

The same enablement works with DSpark:

```yaml
kv_cache_config:
  use_kv_cache_manager_v2: true
  mamba_state_config:
    kda_2fp4_replay: true
speculative_config:
  decoding_type: DSpark
  max_draft_len: 6
  block_size: 6
  speculative_model: /path/to/dspark-checkpoint
```

Verification uses the primary NVFP4 checkpoint and native NVFP4 projections,
as ordinary decode does. It writes candidate K/U/G and compact raw Conv
inputs without changing either live checkpoint or accepted history length.
One post-sampling CuTe DSL launch commits the accepted Conv prefix across all
local KDA layers, advances their history lengths, and repacks the checkpoint
of any history that reaches 16 tokens. Rejected candidates
are ignored and overwritten by subsequent rounds.

The single history allocation has capacity `16 + max_draft_len + 1`; there
is no double buffer or per-token dense recurrent-state allocation. When an
accepted prefix reaches or exceeds 16 tokens, the complete accepted prefix
is committed and repacked once, reading both primary and residual. For
example, 15 pending tokens plus eight accepted tokens commit 23 updates.
This commit schedule need not produce bitwise-identical results to ordinary
one-token quantized decoding; validate model accuracy for the intended
DSpark workload. The separate drafter retains its own cache format and does
not inherit the target's packed KDA-state settings.

## Disaggregated serving

Context and generation workers both set `kda_2fp4_replay: true`; both use the
packed checkpoint format, and they may use different head-sharded TP sizes as
supported by V2 transfer. A context worker (`TRTLLM_DISAGG_ROLE=context`)
allocates no K/U/G history and skips generation warmup and capture. It
rejects real generation requests; attention-DP padding rows are still
allowed. On a generation worker, the history table holds one row per resident
request, independently of the number of V2 prefix-cache snapshot slots. With
pipeline parallelism and block reuse enabled, finished requests retain their
rows until all stages agree to release them. The generation worker therefore
reserves room for two batches per pipeline stage instead of one. Preemption
headroom and dummy slots are counted once. New and transferred requests
begin with empty histories.

Speculative backends other than DSpark, DSpark confidence scheduling, a KDA
gate lower bound other than -5 with DSpark, beam search, non-BF16 activations,
non-128 head dimensions, stochastic state rounding, legacy cache managers,
KV-pool rebalancing, and the modeling_v2 targets of Kimi K3, Kimi K3.1 and
GLM-5.3-Flash (`modeling_v2: auto` falls back to the built-in model, or to a
default target that keeps the stock KDA layer) are not supported by this
initial path. The native checkpoint projection is quantized and is
not numerically equivalent to the default recurrent BF16/FP32 path; validate
model accuracy for the intended workload before deployment.

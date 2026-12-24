<!-- Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# GVR_V2_Fused for CSA2 prefill

This optional SM100 implementation fuses MXFP4 indexer scoring with clean-room native GVR V2
self-sampling, threshold-ladder streaming filtering, and exact crossing-bin refinement for
Top-512. Queries share a dense, causal key prefix. The default CSA2 selector stays enabled
until a worker explicitly opts in.

## Build and verify

Use a TensorRT-LLM development environment with CUDA 13, CuTe DSL and SM100 support.
Run the following from the TensorRT-LLM repository root. The verification scripts need
an SM100 GPU.

```bash
work=$(mktemp -d)
python3 experimental/gvr_v2_fused/build.py --output "$work/build"
export PYTHONPATH="$work/build${PYTHONPATH:+:$PYTHONPATH}"
python3 experimental/gvr_v2_fused/verify.py
python3 experimental/gvr_v2_fused/verify_reuse.py
python3 experimental/gvr_v2_fused/verify_safety.py
```

When building from a separate copy of this directory, pass
`--source-root /path/to/TensorRT-LLM` so the builder can copy the repository `LICENSE`.
Use a fresh output directory after changing source revisions.

The output is a self-contained Python package named `tllm_gvr_v2_fused`. It uses only
in-tree CuTe DSL kernels and requires no separate FlashInfer checkout, no patched
ThrowawayTopK sources, and no extra C++ extension. The builder checks Python syntax;
CuTe DSL compiles the kernels on first use.

The tests compare selected scores against exactly representable dense scores and check
bounds, uniqueness and padding. They also cover tied scores, changing request addresses,
graph reuse, stream isolation, cache eviction, extreme E8M0/subnormal ranges and forced
recovery. To test eager execution, run the scripts again with
`TLLM_GVR_V2_FUSED_GRAPH=0`.

## Enable and roll back

Put the **parent directory** of the built package on every worker's `PYTHONPATH`. Use the
same build and settings on all ranks. The TensorRT-LLM installation must contain the CSA2
dispatch hook. Before starting the workers, set

```bash
export TLLM_CSA2_PREFILL_TOPK=GVR_V2_Fused
```

The first eligible call raises an error if the package is unavailable. To disable only private
CUDA graphs, set `TLLM_GVR_V2_FUSED_GRAPH=0` before import and restart the workers. To restore
the default selector, unset the opt-in variable and recreate the model on all workers.

```bash
unset TLLM_CSA2_PREFILL_TOPK
unset TLLM_GVR_V2_FUSED_GRAPH TLLM_GVR_V2_FUSED_PLANS
```

## Dispatch and page coverage

The CSA2 hook accepts one eager prefill request at a time on SM100. It requires a full
indexer layer, 32 index heads, head dimension 128, Top-512 and the non-deterministic
self-sampling GVR selector. Each tensor-parallel rank uses its own query rows and the
shared dense key prefix. The hook keeps CSA2 finalization and tensor-parallel gather.

The original path handles decode, model graph capture, compilation, candidate publication,
sharded selection, multiple request pieces and unsupported shapes. It also handles short
groups with at most 47,616 keys when the local row count times the key count rounded up to a
multiple of eight fits in 2²⁹ elements.

Missing pages require masking before selection. For several eligible groups in one layer,
the hook checks the owner's page table once and limits fusion to prefixes ending before the
first unbacked position. For a single eligible group, it checks the gathered validity mask.
This check synchronizes with the host. No page-coverage proof carries over to a later call.

### Optional page table prefetch

For single-request TP8 prefill, set `TLLM_GVR_V2_FUSED_PREFETCH=1` before starting every worker.
The default leaves prefetch disabled. This option also requires the fused selector.
The deferred eager prepare batches the final page tables into one host transfer.
The first eligible layer waits for the transfer. Each layer checks its own page row and backing capacity.
Use prefetch only when the engine owns the page tables and keeps them immutable during each forward.
Inference tensors have no version counter. External writes within the same forward can invalidate the snapshot.
Replay, external page sources and unsupported configurations keep the existing checks.
Unset the prefetch option to restore per-layer checks. Unset `TLLM_CSA2_PREFILL_TOPK` to restore the native path.

## Standalone API

The standalone functions run the fused operator directly. The caller supplies a dense
prefix with no page holes and guarantees nondecreasing exclusive ends in `[0, N]`.
All tensors must reside on the current SM100 GPU. The supported range is
`1 <= M <= 65536` local queries and `8192 <= N <= 524288` keys.

| Argument | Type | Shape | Meaning |
| --- | --- | --- | --- |
| `q` | int8 | `[M, 32, 64]` | Packed E2M1 query bytes |
| `q_scale` | int32 | `[M, 32]` | Four packed UE8M0 scale bytes per query head |
| `weights` | float32 | `[M, 32]` | Head weights |
| `k` | int8 | `[N, 64]` | Shared packed E2M1 keys |
| `k_scale` | int32 | `[N]` | Four packed UE8M0 scale bytes per key |
| `ends` | int32 | `[M]` | Visible prefix length of each query |

```python
from tllm_gvr_v2_fused import clear_cache, graph_stats, make, prefill_topk

ids = prefill_topk(q, q_scale, weights, k, k_scale, ends)
saved_ids = ids.clone()  # Keep the indices across subsequent calls.
print(graph_stats())
```

The result is a **borrowed** int32 tensor `[M, 512]` of logical key indices with `-1` padding.
Consume or copy it on the calling stream before the next call. The caller must order any
producer work on other streams before dispatch and keep inputs alive until the copies finish.

## Native GVR V2 five-stage pipeline

All five stages run inside a single CUDA Graph with Programmatic Dependent Launch (PDL):

1. **`GvrV2ZeroCopyCheck` (`stage_check.py`)**: Scans `k_scale` for the global maximum UE8M0
   exponent byte, resets `miss_q`, and pre-transposes key scales into `tcgen05` UTCCP layout.
2. **`GvrV2SelfSampleAndLadder` (`self_sample_ladder.py`)**: Performs native GVR V2 P1
   shared-K strided MXFP4 self-sampling (16 tiles × 128 keys = 2,048 samples per query) and
   P2 256-bin `Hs` histogram + triple-target threshold ladder `[T, Tk, HIC, TSH]`. Computes
   per-head Higham depth-18 FP16 upper-bound weights and threshold floor so no true Top-512
   key can be missed. Rows with non-finite values, subnormal weights, or overflow risk are
   flagged `row_bad` for exact fallback.
3. **`GvrV2FusedStream7Q` (`stream_filter.py`)**: 7-query shared-K MXFP4 streaming filter
   using `tcgen05` UMMA and pre-transposed UTCCP key scales. Evaluates certified FP16
   upper-bound scores and emits compact 32-bit `(raw12 << 20 | key_id)` candidates into
   per-row private banks using L2 evict-first stores.
4. **`GvrV2VerifyAndRefine` (`verify_refine.py`)**: Overlaps with Stage-3 tail via PDL.
   Verifies guards, bank capacity, and minimum candidate count (`>= 512`), prunes candidates
   via a 4,096-bin `raw12` histogram, rescores surviving keys to exact 0.0-ULP FP32 via
   `tcgen05` UMMA, and completes native GVR V2 P4/P5/P6 256-bin `Hv` histogram + crossing-bin
   `Bx` tie-aware Top-512 harvest directly in shared memory.
5. **`GvrV2ExactStreamFallback` (`exact_fallback.py`)**: Zero-host-sync single-pass exact
   FP32 streaming Top-512 recovery for any row queued in `miss_q` (underflow, overflow,
   extreme UE8M0 scales, subnormal/non-finite weights). Exits immediately (~1.3 µs) when
   `miss_q[0] == 0`.

## Graph and handle lifetime

For `prefill_topk()`, the first call for a padded shape warms the kernels, the second
records a private graph and replays it, and later calls replay it directly. Input copies
run on the caller's stream before each launch, outside the private graph. Recording uses
a separate non-blocking stream. The cache retains static buffers and compiled plans without
retaining request tensors.

For `make(q, q_scale, weights, k, k_scale, ends)`, 16-byte-aligned contiguous inputs are
bound zero-copy directly into the kernels (unaligned inputs stage automatically). For a
caller-owned CUDA graph, use a non-default stream, call `plan()` once before capture, and
capture `plan()` on that stream. Keep the handle alive through the final replay and update
its input buffers in place. A handle binds its tensors, host thread, CUDA device and stream.

`graph_stats()` reads host counters for the current thread, device and stream. `capture`
counts recordings with their initial replay, `replay` counts subsequent replays and
`replays` includes both. `plan.last_mode` reports `warm`, `capture`, `replay`, `eager` or
`external`. External graphs increment the host counter at recording time only.

## Memory limits

The process caches up to four thread, device and stream combinations. Each cache owns a
single growable arena (no separate wide arena or 64-bit bank/score buffers). Query rows
for `prefill_topk()` are padded to a multiple of eight and keys to a multiple of 256.
Arena capacity rounds rows up to a power of two with a minimum of 512.

| Candidate slots per row | 512 rows | 2,048 rows | 8,192 rows | 65,536 rows |
| --- | ---: | ---: | ---: | ---: |
| 16,384 (32-bit packed) | 0.08 GiB | 0.19 GiB | 0.57 GiB | 4.35 GiB |

Allow additional space for model state, inputs, allocator rounding, compilation and CUDA
graphs. External handles may retain previous allocations after eviction or growth.

Each cache holds up to 640 plans by default. Set `TLLM_GVR_V2_FUSED_PLANS` to an integer
from 1 to 1024 before import to limit plan retention. Larger row capacities retire the
cached plans for that cache. After outstanding work finishes, release caller-owned graphs
and handles, then call `clear_cache()` outside capture on each originating thread and
stream to release its cache.

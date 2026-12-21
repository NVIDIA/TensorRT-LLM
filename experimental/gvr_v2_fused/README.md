<!-- Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# GVR_V2_Fused for CSA2 prefill

This optional SM100 implementation fuses MXFP4 indexer scoring with candidate filtering for
Top-512. Queries share a dense, causal key prefix. The default CSA2 selector stays enabled
until a worker explicitly opts in.

## Build and verify

Use a TensorRT-LLM development environment with CUDA 13, CuTe DSL and Blackwell kernels.
Run the following from the TensorRT-LLM repository root. The builder needs the matching
source checkout. The verification scripts need an SM100 GPU.

```bash
work=$(mktemp -d)
python3 experimental/gvr_v2_fused/build.py --output "$work/build"
export PYTHONPATH="$work/build${PYTHONPATH:+:$PYTHONPATH}"
python3 experimental/gvr_v2_fused/verify.py
python3 experimental/gvr_v2_fused/verify_reuse.py
python3 experimental/gvr_v2_fused/verify_safety.py
```

When building from a separate copy of this directory, pass
`--source-root /path/to/TensorRT-LLM`. The builder reads the checkout's `LICENSE` and
`tensorrt_llm/_torch/attention/kernels/blackwell/throwaway_topk`. It adapts the reduction
order and allocator in a private copy and checks that all expected sites match. A mismatch
fails the build. Use a fresh output directory after changing source revisions.

The output is a Python package named `tllm_gvr_v2_fused`. It uses the installed TensorRT-LLM
GVR selector and needs no separate FlashInfer checkout or extra C++ extension. The builder
checks Python syntax. CuTe DSL compiles the kernels on first use.

The tests compare selected scores against exactly representable dense scores and check
bounds, uniqueness and padding. They also cover tied scores, changing request addresses,
graph reuse, stream isolation, cache eviction and forced recovery. To test eager execution,
run the scripts again with `TLLM_GVR_V2_FUSED_GRAPH=0`.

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

## Selection and ties

The sampler estimates a threshold per query. The sampler, filter and recovery kernels sum
even and odd FP32 head contributions separately before combining them. The short path uses
the in-tree MXFP4 filter with this reduction. For long prefixes, each query tile shares
key loads across four queries and skips tiles beyond the causal bound.

The long filter doubles positive dot products and halves the weights for the first 24 heads.
Device checks run on every invocation. The checks also run when a graph replays with new data.
A scale byte above 159 can trigger recovery. A finite nonzero weight smaller than 2⁻¹²⁵ in magnitude also triggers recovery.
A key scale can affect every row. A query scale or weight affects only its row.
Recovery applies the strict ReLU with the original weights.
Supply valid MXFP4 data with finite scales, weights, dot products and accumulated scores.

The filter writes scores and positions into bounded banks. The compaction kernel forms
a smaller FP32 matrix for the GVR selector. If a bank overflows or a row has too few
candidates, dense recovery reprocesses the affected rows in groups of four. Its temporary
storage reuses the candidate arena.

The final mapping kernel converts compact indices to logical key IDs. If one selected
entry has the cutoff score, it prefers the largest logical ID with that score in the compact
candidate set. Multiple selected ties keep the selector's choice. Equal scores may still
produce different valid indices. Compare score multisets against identical masked logits
and validate generated tokens separately.

## Graph and handle lifetime

The first call for a padded shape warms the kernels. The second records a private graph
and replays it. Later calls replay it directly. Input copies happen on the caller's stream
before each launch, outside the private graph. Recording uses a separate non-blocking stream.
The cache retains static buffers and compiled plans without retaining request tensors.

For a caller-owned CUDA graph, use a non-default stream. Create
`plan = make(q, q_scale, weights, k, k_scale, ends)` and call `plan()` once before capture.
Capture `plan()` on that stream. It records the input copies and kernels directly. Keep the
handle alive through the final replay and update its input buffers in place. A handle binds
its tensors, host thread, CUDA device and stream. Replay on the same stream and serialize
calls that share storage.

`graph_stats()` reads host counters for the current thread, device and stream. `capture`
counts recordings with their initial replay, `replay` counts subsequent replays and
`replays` includes both. `plan.last_mode` reports `warm`, `capture`, `replay`, `eager` or
`external`. External graphs increment the host counter at recording time only.

## Memory limits

The process caches up to four thread, device and stream combinations. Each one owns GVR
scratch and up to two growable arenas. Query rows are padded to a multiple of eight and keys
to a multiple of 256. Arena capacity rounds rows up to a power of two with a minimum of 512.
The following sizes cover the main static tensors in **one** arena.

| Prefix | Candidate slots per row | 8,192 rows | 65,536 rows |
| --- | ---: | ---: | ---: |
| Up to 393,216 keys | 9,216 | 1.22 GiB | 9.51 GiB |
| Above 393,216 keys | 16,384 | 2.66 GiB | 21.01 GiB |

Allow additional space for model state, inputs, GVR scratch, per-plan queues, allocator
rounding, compilation and CUDA graphs. Both arenas can remain live. External handles may
retain previous allocations after eviction or growth.

Each cache holds up to 640 padded plans by default. Set `TLLM_GVR_V2_FUSED_PLANS` to
an integer from 1 to 1024 before import to limit plan retention. Reducing this limit
can increase repeated warm-up and recording. It does not reduce the size of one arena.
Larger row capacities retire the cached plans for the affected prefix range.
After outstanding work finishes, release caller-owned graphs and handles, then call
`clear_cache()` outside capture on each originating thread and stream to release its cache.

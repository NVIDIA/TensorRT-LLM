<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Token-sharded collective integration

Token-sharded tensor parallelism keeps a shard of the residual stream's token rows between projections.
Column-parallel and row-parallel describe the projection's weight partition, independently of this token partition.
See [the module overview](token_sharded_tp.py) for the complete layout and numerical contract.

A column projection gathers input token rows before computing its local output-feature shard.
A row projection computes partial outputs from its input-feature shard, then reduces and scatters output token rows.
Attention still sees all tokens with partitioned heads.
This layout does not partition the attention sequence as Ulysses does.

## Backend selection

The existing serving configuration selects the two collectives independently:

```yaml
parallel_config:
  tp_size: 4
  tp_layout: token_sharded
  tp_gather_mode: auto
  tp_reduce_scatter_mode: auto
```

Both modes accept `nccl`, `auto`, and `copy_engine`. Both default to `nccl`.
Their definitions in `tensorrt_llm/visual_gen/args.py` are the configuration source of truth.
Row alignment is selected internally. It is not a public serving field.

Copy-engine execution requires a supported backend and eligible FP8 block-scale projections.
Validate eligibility after all transformer variants load, including inactive quantization variants.
Explicit mode rejects an unavailable backend or a model without an eligible projection.
Automatic mode uses NCCL when the backend or projection is ineligible.
Pool allocation failures do not trigger NCCL fallback.
An allocation failure during warmup prevents startup.
With skipped warmup, or a larger uncaptured shape, allocation failure fails the current request.
An allocation failure during CUDA graph capture requires worker restart.
Automatic reduce-scatter also keeps small shards on NCCL; see `MIN_CE_REDUCE_SCATTER_ROWS` for the current crossover.
Explicit mode permits smaller shards when their GEMM supports this path.

## Memory use

Gather holds one payload slot with FP8 rows and packed scales from every TP source.
Its per-rank payload size is `tp_size * region_nbytes`, including each region's alignment.
The gather state sizes regions for the largest eligible input width.

Reduce-scatter holds one receive slot with at most `CHUNK_ROWS` rows per source.
For output width `N`, its BF16 receive payload is `tp_size * chunk_rows * N * 2` bytes, plus alignment.
Temporary staging holds `(tp_size - 1) * chunk_rows * N * 2` bytes.
Signal storage and model activations add to these payload sizes.
Retained graph allocations also remain in the worker's memory budget.

## Integrating projections

The gather path transfers quantized input and scales, then runs consumer GEMMs as source shards arrive.
Sibling projections share this transfer only through an explicit `TokenShardedTP.share_input` scope.
Enabling copy engines does not automatically rewrite sibling model projections.
The current Wan integration issues independent projection calls.
Use the shared-input benchmark to evaluate a sibling scope before integrating that scope into a model.
Consumers in that scope must use compatible input quantization and the same input tensor.
Eager gather projections apply bias while removing padding.
Compiled projections keep bias visible to downstream pointwise fusion to preserve intermediate rounding.

The row path computes and transfers destination chunks, then accumulates landed BF16 partials in FP32.
It uses a fixed source-rank order and applies bias to source zero's BF16 partial before accumulation.
Bias views can be noncontiguous.
The final result need not match NCCL bitwise because reduction order and activation quantization can differ.
Do not infer complete-model parity from exact gather comparisons alone.

## Capture and recovery

Prepare eligible workspaces and warm kernels before CUDA graph capture.
Reserve storage for the largest intended captured shape.
Gather and reduce-scatter use separate pools, and captured addresses must remain stable.
Stream changes wait for the previous compute stream before eager scratch reuse and graph replay input copies.
After capture, shapes beyond reserved capacity use NCCL instead of growing those pools.
An ordinary NCCL capture error must retain its original exception when no CE work is outstanding.

Drain outstanding transfers before request completion, shape changes, and teardown.
Direct callers can recover interrupted eager work through an explicit collective drain.
Serving retires the worker group when a request fails after CE communication begins.
Interrupted gathers retain local operands until recovery fences complete.
Successful drain or close releases those operands.
If recovery cannot prove transfer completion, treat the worker as failed and preserve the allocation.
Do not release memory or continue dispatch after an unsafe CE failure.

## Validation

The CPU tests cover planning, dispatch, fallback, recovery, and API adaptation with mocks.
The distributed tests cover real transfers, compiled execution, CUDA graph replay, strided bias, and delayed arrivals.
Fullgraph compiler failures are test failures.
Compiled dispatch checks must observe execution rather than only Python wrappers around custom operators.

Quality tests retain their existing LPIPS thresholds and reference artifacts.
Passing component tests does not establish the cause of an earlier whole-model mismatch.
Record hardware, native-build provenance, timings, and output comparisons for each performance study.
See [the benchmark guide](../../../../tests/microbenchmarks/token_sharded_collectives.md) for repeatable collective measurements and their limits.

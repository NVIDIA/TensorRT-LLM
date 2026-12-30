<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Native GVR V2 Fused Prefill Top-512 (SM100 and SM103)

This five-stage CuTe DSL kernel fuses MXFP4 MQA scoring and exact, tie-aware Top-512 selection for CSA2 ratio-2 FULL layers.
It avoids writing a dense FP32 logits matrix.

## Direct calls

Call `prefill_topk()` or `make()` on SM100 or SM103 without loading a model.
Both accept 1 to 65,536 query rows and 8,192 to 524,288 shared keys.
Supply packed MXFP4 tensors and one exclusive prefix bound per query as described in `prefill_topk()`.
Direct calls use a growable workspace per host thread and CUDA stream.
Consume the returned indices before the next call on the same stream.
For external CUDA graph capture, bind contiguous, 16-byte-aligned inputs with `make()` and warm up the handle before capture.
The model switch and prompt length threshold apply only to model dispatch.

## Pipeline Stages

1. **Stage 0 (`GvrV2ZeroCopyCheck`, `stage_check.py`)**: Scans `k_scale` for the global maximum UE8M0 exponent, clears the recovery queue, and pre-transposes key scales into `tcgen05` UTCCP layout.
2. **Stage 1 (`GvrV2SelfSampleAndLadder`, `self_sample_ladder.py`)**: Runs shared-K strided MXFP4 self-sampling (16 tiles x 128 keys = 2,048 samples per query) and a 256-bin histogram to build the FP16 upper-bound threshold ladder. Flags rows with non-finite values, subnormal weights, or overflow risk for exact fallback.
3. **Stage 2 (`GvrV2FusedStream7Q`, `stream_filter.py`)**: Streams 7 queries over shared MXFP4 keys via `tcgen05` UMMA and emits compact 32-bit `(raw12 << 20 | key_id)` candidates into the candidate buffer.
4. **Stage 3 (`GvrV2VerifyAndRefine`, `verify_refine.py`)**: Prunes candidates with a 4,096-bin histogram, rescores surviving keys in exact 4-chain FP32 via `tcgen05` UMMA, and runs the 256-bin histogram plus crossing-bin tie-aware Top-512 harvest in shared memory.
5. **Stage 4 (`GvrV2ExactStreamFallback`, `exact_fallback.py`)**: Runs a zero-host-sync single-pass exact FP32 streaming Top-512 recovery for any row queued in `miss_q`.

## Model dispatch (SM103 only)

The DeepSeek-V4.1 Flash NVFP4 SM103 CEP2 ModelCore uses this kernel for single-request prefill.
Each CP rank gathers its mapped key prefix into a contiguous buffer.
The kernel stages that prefix, then fuses the scores and selection.
The output uses logical key indices. Equal scores at the cutoff can give different valid index sets.

Set `TLLM_CSA2_PREFILL_TOPK=GVR_V2_Fused` on both ranks before model load to opt in.
Unset the variable and reload the model to restore the standard path.
The switch stays off by default to limit exposure to new shape and cache costs.

The original prompt must contain at least 262,144 tokens (256 Ki tokens).
The scheduler supplies this length before splitting the prompt across chunks and ranks.
Missing lengths keep the standard selector. Eligible requests still use the standard selector for small local groups.

Both ranks evaluate the following conditions independently.

- The layer uses self-sampling, compression ratio 2, 32 index heads, head dimension 128, and Top-512.
- The group has one contiguous prefix with all its pages mapped.
- It has 1 to 65,536 query rows and 8,192 to 524,288 keys.
- Its width exceeds 47,616 keys or its dense logits would exceed 2²⁹ elements after padding the width to eight keys.

The width is the visible compressed key count for the group.
It can differ between ranks and between chunks in a single request.
The model keeps its ordinary path for multiple requests, missing pages, candidate exchange, recovery, deterministic mode, graph capture, and generation.
A failed score bound sends the affected rows to the exact FP32 recovery stage.

## Memory and streams

Before the engine sizes the KV cache, CEP2 reserves one workspace per rank for all eligible layers.
A 16,384-token chunk needs 8,320 rows after split alignment and padding, about 593 MiB of tensors.
The engine can then budget for dense logits while the workspace remains live.
Dummy warmup requests and KV cache sizing runs use the standard selector.
The first eligible serving request binds the workspace to its worker and CUDA stream.
To warm the fused kernels, submit a representative long prompt through the serving API.
Other workers, other streams and groups above capacity keep the standard selector.
The model skips this allocation when fusion is disabled or the configured sequence limit is below 262,144 tokens.

Private CUDA graphs are enabled by default. Set `TLLM_GVR_V2_FUSED_GRAPH=0` to disable them.
`TLLM_GVR_V2_FUSED_PLANS` limits the number of cached plans per stream. Its default is 640. Valid values range from 1 to 1024.

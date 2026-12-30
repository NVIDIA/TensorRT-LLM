<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Token-sharded collective benchmarks

Use these scripts on peer-accessible SM100-family GPUs with a matching TensorRT-LLM build.
Both scripts compare complete projection paths through CUDA graph replay.
They report the slowest rank and the median of repeated samples.

## Shared input gathers

```bash
torchrun --standalone --nproc-per-node=4 tests/microbenchmarks/bench_token_sharded_shared_gather.py
```

This script compares three independent gathers with one gather shared by three projections.
The comparison includes local input quantization, peer transfers, and all consumer GEMMs.
The correctness check requires the same number of outputs and exact output equality on every rank.

Sharing requires an explicit `TokenShardedTP.share_input` call.
Selecting the copy-engine backend does not automatically combine model projections.

## Row projections and reduce-scatter

```bash
torchrun --standalone --nproc-per-node=4 tests/microbenchmarks/bench_token_sharded_ce_reduce_scatter.py --bias
```

Both paths consume the same prequantized operands.
Timings include GEMMs, transfers, reduction, and bias application.
They exclude input quantization and host allocation.
The benchmark forces copy-engine execution even below the automatic dispatch cutoff to expose its crossover.
The CSV dispatch column describes the automatic heuristic, not the forced measured path.

The default transport chunk contains at most 8,192 rows per destination.
Larger requests repeat transport rounds and reuse staging after each completion fence.
The input and final output still grow with the total token count.

Use the largest requested shape to reserve storage before capture.
An unusually large `--chunk-rows` value must not allocate rows absent from the requested workload.

## Interpretation

The serving fields `tp_gather_mode` and `tp_reduce_scatter_mode` select independent backends.
Their defaults remain NCCL.
Automatic reduce-scatter selects NCCL below 8,192 local rows.
Explicit copy-engine mode requires backend availability and permits smaller shards.
Shapes beyond a captured allocation use NCCL without moving captured addresses.

Gather comparisons use exact equality when the quantized inputs and consumer kernels match.
Reduce-scatter uses a fixed source order and FP32 accumulation of BF16 partials.
Its output can differ from NCCL because reduction order and activation quantization can differ.
Compare complete-model outputs with the existing quality thresholds before making deployment claims.

These scripts are manual performance tools.
They do not add recurring pre-merge benchmark jobs.
The existing CPU and multi-GPU tests guard correctness, dispatch, capture, and recovery separately.

## Fused wait comparison

Add `--native-waits` to replace fused waits with individual native waits.
The header reports whether fused waits are enabled.
Use matching dimensions, bias, iteration counts, and hardware for both runs.

```bash
torchrun --standalone --nproc-per-node=4 tests/microbenchmarks/bench_token_sharded_ce_reduce_scatter.py --rows 32768 --bias --native-waits
torchrun --standalone --nproc-per-node=4 tests/microbenchmarks/bench_token_sharded_ce_reduce_scatter.py --rows 32768 --bias
```

A December 30, 2026 development-build run used four B200 GPUs, TP4, `K_local=1280`, and `N=5120`.
Each destination held 8,192 rows. Each measurement used five repeats of 50 CUDA graph replays.

| Wait implementation | NCCL projection median | CE projection median | NCCL / CE |
|---|---:|---:|---:|
| Individual native waits | 1004.199 us | 504.012 us | 1.992 |
| Fused waits | 1004.220 us | 491.978 us | 2.041 |

The CE medians differ by 2.4 percent in this paired experiment.
The receive slot uses 320 MiB per rank. Staging uses 240 MiB per rank.
These timings describe the prequantized row projection and reduction at this shape.
They exclude model loading, activation quantization, attention, decoding, and serving overhead.

The environment used PyTorch `2.15.0a0+fd23299d96.nv26.11`, CUDA 13.5, and TensorRT-LLM 1.4.0rc9 Python source.
Native libraries came from `1.4.0rc8.dev202612210007`.
The native registration module matched those libraries; changed collective implementations came from the working source.
This compatibility setup needs confirmation with a matching native build before release performance claims.

## Whole-model development measurement

A separate paired run used four B200 GPUs and the `Wan2.2-T2V-A14B-Diffusers` checkpoint.
Both arms used dynamic `FP8_BLOCK_SCALES`, token-sharded TP4, VANILLA attention, and disabled `torch.compile`.
Each request generated 61 frames at 512 by 512 pixels with four denoising steps and guidance scale 5.0.
The maximum text sequence length was 512.
The prompt was "A sailboat crosses a quiet bay at dawn."
Three measured requests used seeds 41, 42, and 43 after one warmup request per execution mode.

Timings include request preparation, denoising, VAE decoding, and request completion agreement.
They exclude model loading, kernel warmup, initial graph capture, and video export.
Each sample uses the maximum synchronized rank duration. The table reports the median of three samples.
The CE arm explicitly selects both copy-engine modes and asserts that both transports execute.
The graph arm also asserts captured transport replay.

| Execution | NCCL request median | CE request median | Latency reduction |
|---|---:|---:|---:|
| Eager | 2.266630 s | 2.095662 s | 7.5% |
| CUDA graph | 2.275932 s | 2.070616 s | 9.0% |

The same-seed final outputs were encoded with the same H.264 encoder and compared with the repository LPIPS evaluator.
CE versus NCCL scored 0.100312 in both execution modes, below the existing within-build reorder threshold of 0.30.
This comparison does not replace the existing golden-reference quality gate.
One prompt, three timing samples, and this reduced-step workload do not establish general serving performance.
The native-library compatibility limitation above also applies to this measurement.

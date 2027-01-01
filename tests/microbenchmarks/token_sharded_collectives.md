<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Token-sharded collective benchmarks

Use these scripts on peer-accessible SM100-family GPUs with a matching TensorRT LLM build.
The projection microbenchmarks compare complete projection paths through CUDA graph replay.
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

## Whole-model measurements

Use a wheel built from the measured checkout, with matching Python and native libraries.
Archive the source revision, clean source status, build log, wheel, and environment beside the raw results.
The benchmark records versions and native-library hashes. It rejects mismatched distribution and Python versions or native registration files.
These checks catch version and registration mismatches. The build artifacts establish binary provenance.

For example, build and install the checkout in a development container configured for the target GPU:

```bash
git lfs install --local
git lfs pull --include 'cpp/tensorrt_llm/kernels/**,cpp/tensorrt_llm/deep_ep/**'
python scripts/build_wheel.py --out-of-tree --build_root /tmp/trtllm-build --cuda_architectures 103-real -D TRTLLM_MODELING_V2_TARGETS=none
python -m pip install --force-reinstall --no-deps /tmp/trtllm-build/dist/tensorrt_llm-*.whl
unset PYTHONPATH
```

The architecture above targets B300. Select the architecture for the measured hardware when building for another GPU.
The ModelCore filter omits unrelated Modeling V2 libraries. It keeps VisualGen and DeepGEMM enabled.
Do not combine source Python with native libraries from a different release for reported performance comparisons.

Run each backend in a separate process group. Keep all other settings and sample seeds identical:

```bash
torchrun --standalone --nproc-per-node=4 tests/microbenchmarks/bench_token_sharded_model.py \
  --model "$LLM_MODELS_ROOT/Wan2.2-T2V-A14B-Diffusers" --build-source "$PWD" \
  --backend nccl --steps 40 --frames 61 --samples 10 --warmup-requests 2 \
  --shapes 512x512 720x1280 --execution both --output nccl.json

torchrun --standalone --nproc-per-node=4 tests/microbenchmarks/bench_token_sharded_model.py \
  --model "$LLM_MODELS_ROOT/Wan2.2-T2V-A14B-Diffusers" --build-source "$PWD" \
  --backend copy_engine --steps 40 --frames 61 --samples 10 --warmup-requests 2 \
  --shapes 512x512 720x1280 --execution both --output copy_engine.json
```

These commands compare dynamic FP8 block-scale Wan TP4 with VANILLA attention and disabled `torch.compile` and autotuning.
Both CE modes must execute in the CE arm. The graph arm must replay captured transport work.
Warmup checks graph replay for both backends. Replay probes do not run during measured samples.
Startup warms every requested shape before capture so larger shapes do not silently select captured-capacity fallback.
The eager arm disables graph execution as well as new capture.

Each JSON file contains every measured sample and each rank's phase timings.
Denoise time comes from pipeline CUDA events and excludes text encoding and VAE decoding.
Divide the slowest rank's denoise duration by the actual denoising-step count to report milliseconds per step.
Synchronized request wall time includes preparation, text encoding, denoising, decoding, and completion agreement.
It excludes loading, warmup requests, and media export.

Report the production step count, full sample list, median, range, and variability for each shape and execution mode.
Keep request-level percentages separate from denoise-time percentages.
Record the actual local shard rows and reduce-scatter round count for CE measurements.
The 720p workload must exercise multiple transport rounds; a one-chunk projection result does not establish its model-level performance.

Keep dated results and hardware-specific tables in the PR description or an attached report.
Leave this document as the measurement method and reproduction commands.
Performance measurements do not replace the existing model-quality gates.

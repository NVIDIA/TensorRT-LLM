<!-- Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# GVR_V2_Fused for CSA2 prefill

This experimental implementation combines MXFP4 indexer scoring and Top-512 selection on SM100.
It avoids writing the complete query-by-key score matrix to global memory.
The default TensorRT-LLM path stays active unless you enable the experiment.

**Known limitation.** On some inputs, selected scores near the Top-512 boundary differ from the values selected by DeepGEMM and GVR V2.
Equal-score ties can also change the selected indices.
Use this implementation for evaluation only.

## Build

Use the CUDA 13 TensorRT-LLM development environment with Git, NVCC and CuTe DSL 4.8.
Start at the TensorRT-LLM repository root.
The build uses source files from a specific [FlashInfer revision](https://github.com/flashinfer-ai/flashinfer/commit/204990ef9d824df47e6772bbfacf822d604f56d5).
Keep your installed FlashInfer package.

```bash
work=$(mktemp -d)
revision=204990ef9d824df47e6772bbfacf822d604f56d5
git init -q "$work/flashinfer"
git -C "$work/flashinfer" fetch --depth=1 https://github.com/flashinfer-ai/flashinfer.git "$revision"
git -C "$work/flashinfer" checkout --detach FETCH_HEAD
python3 experimental/gvr_v2_fused/build.py \
    --flashinfer-root "$work/flashinfer" --output "$work/build"
export PYTHONPATH="$work/build${PYTHONPATH:+:$PYTHONPATH}"
python3 experimental/gvr_v2_fused/verify.py
```

The build checks the hash of the input files, applies the CuTe DSL changes and compiles the CUDA helpers.
It writes a separate Python package under the output directory.
Use a new directory for each build.
The verification script uses one GPU, synthetic data and exactly representable scores.

## Enable

Make the build directory available on every worker.
Add that directory to each worker's `PYTHONPATH`.
Set this environment variable before you create the model.

```bash
export TLLM_CSA2_PREFILL_TOPK=GVR_V2_Fused
```

Unset the variable to disable this path.
The implementation requires a single eager prefill request, a dense shared prefix and the self-sampling GVR selector.
It supports 32 index heads, 128 dimensions, Top-512, 1 through 65,536 local queries, and 8,192 through 524,288 keys.
A group with missing pages uses the original masked selection path.
The dense-page check synchronizes the host and GPU for each eligible group.
Decode, graph capture, candidate publication and unsupported groups retain their existing behavior.
A missing optional package raises an import error when the first eligible group runs.

## Selection

The general schedule samples keys to estimate a threshold for each row.
It computes QK scores in tiles, applies the causal bounds, and writes candidates into bounded banks.
A selection kernel refines the candidates and queues groups of four queries that need dense recovery.
Only a limited number of recovery slots can hold dense rows at the same time.

For 16,384 keys and either 2,048 or 4,096 queries, a separate schedule permutes the sample tiles.
It refines candidates in shared memory before the CTA exits.
Both schedules return logical indices and use the existing CSA2 finalization and tensor-parallel gather.

## Evaluate

Run the same prompt and chunk size with the variable unset and set.
Exclude compilation and warm-up requests from timing.
Compare the selected score multiset against the same masked reference logits.
Check the index bounds, uniqueness, count and padding independently.
Measure time to first token in a separate run without per-group timing events.

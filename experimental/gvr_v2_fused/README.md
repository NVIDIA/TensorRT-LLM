<!-- Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# GVR_V2_Fused for CSA2 prefill

This experimental SM100 path fuses MXFP4 indexer scoring with candidate filtering for Top-512.
It shares a dense key prefix across queries and avoids storing the full score matrix.
The existing selector remains the default.

## Build and check

Use a TensorRT-LLM development environment with CUDA 13, CuTe DSL and the Blackwell kernels enabled.
Run these commands from the repository root on a machine with one SM100 GPU.

```bash
work=$(mktemp -d)
python3 experimental/gvr_v2_fused/build.py --output "$work/build"
export PYTHONPATH="$work/build${PYTHONPATH:+:$PYTHONPATH}"
python3 experimental/gvr_v2_fused/verify.py
```

The builder copies the in-tree `throwaway_topk` kernels into a private package.
It checks the expected reduction and workspace allocation sites before changing the copy.
Use a new output directory after changing checkout revisions.
The package needs no separate FlashInfer checkout or custom C++ extension.
CuTe DSL compiles the kernels on first use.

The GPU check uses exactly representable scores.
It checks bounds, uniqueness, padding and the selected scores, including partially visible prefixes.

## Enable

Make the package directory available on each worker's `PYTHONPATH`.
Set the following variable before creating the model.

```bash
export TLLM_CSA2_PREFILL_TOPK=GVR_V2_Fused
```

Unset the variable to disable this path.
The implementation requires a single eager prefill request, a dense shared prefix and the self-sampling GVR selector.
It supports 32 index heads, 128 dimensions, Top-512, 1 through 65,536 local queries and 8,192 through 524,288 keys.
The dense-page check synchronizes the host and GPU for each eligible group.
The original path handles missing pages, decode, graph capture, candidate publication, sharded selection and unsupported groups.
A missing optional package raises an error on the first eligible group.

## Selection

The sampler estimates one threshold per query.
The sampler, filter and recovery kernels accumulate even and odd head contributions separately before adding both sums.
The short path uses the in-tree MXFP4 filter with this reduction.
For long prefixes, each query tile shares key loads across four queries and skips tiles beyond the causal bound.
The filter writes scores and key positions into bounded banks.

A compaction kernel prepares a smaller score matrix for the TensorRT-LLM GVR V2 selector.
A second kernel maps selected positions to logical key indices.
Groups that need dense recovery enter a queue in blocks of four queries.
CSA2 retains its existing finalization and tensor-parallel gather.

## Evaluation limits

- The standalone `prefill_topk` result borrows stream-local storage. Consume or copy it before the next call on that stream.
- The cache retains workspaces by device, stream, row capacity and prefix range. Wide prefixes above 393,216 keys need extra candidate storage.
  At 65,536 rows, the wide score, position and candidate tables alone use 16 GiB.
- Equal scores can yield different valid indices. Check the score multiset against the same masked logits, then check generated tokens separately.
- Compare identical prompts and chunk sizes after warm-up. Measure time to first token in a separate run without per-group timing events.
  Short prefixes can take longer than the default path.

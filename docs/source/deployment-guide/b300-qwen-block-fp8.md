<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Deployment Guide for Qwen3.5-27B and Qwen3.8-27B Block-FP8 Prefill on TensorRT LLM - Blackwell Hardware (B300)

Use this guide for dense 27B checkpoints with 5120 hidden channels, 17408
intermediate channels and block-scaled FP8 weights. The dense Qwen3.5 model
implementation also handles compatible Qwen3.8 checkpoints. The target workload
uses one B300, tensor parallelism 1, BF16 activations and DeepGEMM.

## Select the execution path

The reference video workload used Qwen3.8-27B on a 148-SM B300. The table
describes runtime eligibility. The 152-SM Gate/Up kernel still needs validation
on GB300 hardware.

| Operation | Runtime requirements for the fused path | Default and control |
| --- | --- | --- |
| Output gate and activation quantization | SM 10.x, at least 1024 rows, contiguous gate matching the attention heads, total width divisible by 512. TensorRT LLM skips this fusion when GQA decode FMHA applies the gate inside attention. | Automatic. Set `TRTLLM_QWEN3_EAGER_FUSION_DISABLED=1` to disable. |
| Gemma residual RMSNorm and activation quantization | SM 10.x, at least one prefill request, at least 1024 total rows, dense MLP input width divisible by 512 and at most 16384 | Automatic. Same eager fusion switch. |
| Gated DeltaNet (GDN) gated RMSNorm and activation quantization | SM 10.x, at least 768 rows, groups of four 128-channel heads, gate strides `(any, 128, 1)` | Automatic. Same eager fusion switch. Each token needs a contiguous gate block. |
| Gate/Up GEMM, SwiGLU and activation quantization | SM103 with 148 SMs (B300) or 152 SMs (GB300), at least 1024 rows, weights `[34816, 5120]`, matching native kernel | Automatic. Same eager fusion switch. |
| GDN fused convolution with 32-token tiles | SM103, at least 1024 BF16 tokens, 128-channel heads and convolution width 4 | Off. Set `TRTLLM_GDN_FUSED_CONV=1` for fused convolution. Other eligible inputs use 16-token tiles. |

The four block-FP8 fusions require eager execution and compatible projections.
Use TP1, CP1 and PP1 with attention data parallelism off.
TensorRT LLM uses the standard paths for small inputs, CUDA graph capture,
compilation, LoRA and alternative GEMM backends. The activation layout uses E4M3 with
one scale per 128 channels. The recipe preserves attention and LM head precision.

## Build and dependencies

Use a fixed source commit and a compatible development environment. Follow
[Build from Source](../installation/build-from-source.md), fetch its Git LFS
objects and build an optimized wheel including architecture 103:

```bash
python3 scripts/build_wheel.py --build_root "$BUILD_ROOT" \
    --out-of-tree --use_ccache --use-3rdparty-cache \
    --cuda_architectures 103 --job_count 20
```

Set `BUILD_ROOT` to your build directory. Keep `BUILD_DEEP_GEMM=ON` and use the
normal Release build, without `--fast_build`. Install the resulting wheel from
the output directory reported by the build into the matching environment.
Retain the source SHA, wheel SHA256, dependency versions and container digest
with each result. Reusing native libraries from an older image with new Python
sources is not a validated installation.

Check that the installed wheel includes the native specialization.

```python
import tensorrt_llm
import torch

print(torch.ops.trtllm.fp8_block_gate_up_available())
```

A `True` result describes the build only. The runtime also checks the GPU,
projection, weight layout and input. A build without the specialization can
still load the model and use the standard MLP without allocating layout copies.

## Configure the model

Set process options before importing TensorRT LLM so executor workers inherit them.

```bash
export TLLM_LOG_LEVEL=INFO
export TRTLLM_GDN_FUSED_CONV=1
```

TensorRT LLM selects the Gate/Up kernel automatically for eligible inputs.
The Gate/Up kernel reads the standard FP8 weights and scales directly, with
all gate rows followed by all up rows. See the
[Gate/Up operator contract](source:cpp/tensorrt_llm/kernels/fp8BlockGateUp/README.md)
for dispatch requirements.

The QKVZ projection defaults to BF16. Retaining checkpoint FP8 weights for
QKVZ requires a separate [quantization override](../features/quantization.md#qwen35-block-fp8-qkvz).
Check application accuracy before enabling that override.

## Verify execution

At the INFO log level, check the first-use messages for each fusion.
`Gate/Up SwiGLU epilogue selected` confirms dispatch.
Look for `Block-FP8 Gate/Up` and `standard MLP` in the same message to identify
an unsupported configuration, weight shape, device or build.
For residual RMSNorm, the attention output gate and GDN gated norm, INFO
messages identify unsupported parallel layouts and channel dimensions.
Set `TLLM_LOG_LEVEL=DEBUG` before startup to see when small batches or CUDA
graph capture prevent fusion. Each process logs each reason once per fusion.

The GSM8K regression runs four TP1 configurations on one B300 or GB300 without speculative decoding.
The dense Qwen3.6-27B-FP8 checkpoint uses the Qwen3.5 architecture with 128 × 128 FP8 blocks.
Set `LLM_MODELS_ROOT` to the directory that contains `Qwen3.6-27B-FP8` and `datasets/openai/gsm8k`.
Run the test from the repository root.

```bash
python -m pytest -s tests/integration/defs/accuracy/test_qwen3_5_block_fp8.py::test_qwen35_block_fp8_gsm8k
```

For video captioning, hold input files, prompts, sampled frames, generation
budget, warmup and stop conditions fixed. Time video reading through completion
of the final generated request. Record successful requests, output tokens,
throughput and actual dispatches. Compare scores on identical fixed captions
against the same BF16 reference.

To disable all four automatic fusions, set `TRTLLM_QWEN3_EAGER_FUSION_DISABLED=1`.
Workers check this setting on each eligible call. The switch leaves QKVZ
quantization and GDN convolution unchanged. To restore the default BF16 QKVZ
projection, remove the quantization override. To disable fused GDN convolution,
unset `TRTLLM_GDN_FUSED_CONV`. Restart the LLM so workers inherit the changes.

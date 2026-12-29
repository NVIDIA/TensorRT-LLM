<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Dense Qwen3.5 and Qwen3.8 block-FP8 prefill on NVIDIA B300

Use this guide for dense 27B checkpoints with 5120 hidden channels, 17408
intermediate channels and block-scaled FP8 weights. The dense Qwen3.5 model
implementation also handles compatible Qwen3.8 checkpoints. The target workload
uses one B300, tensor parallelism 1, BF16 activations and DeepGEMM.

## Select the execution path

The reference video workload ran on a 148-SM B300. The table describes runtime
eligibility. A guard that accepts another GPU does not establish performance
or numerical parity on that GPU.

| Operation | Runtime requirements for the fused path | Default and control |
| --- | --- | --- |
| Output gate and activation quantization | SM 10.x, at least 1024 rows, 24 heads of 256 channels | Automatic. Set `TRTLLM_QWEN3_EAGER_FUSION_DISABLED=1` to disable. |
| Gemma residual RMSNorm and activation quantization | SM 10.x, at least 1024 rows, dense Gate/Up input width 5120 | Automatic. Same eager fusion switch. |
| Gated DeltaNet (GDN) gated RMSNorm and activation quantization | SM 10.x, at least 768 rows, 48 heads of 128 channels, gate row stride 16384 (QKVZ) or 16480 (merged BF16 QKVZ, b and a) | Automatic. Same eager fusion switch. Other row strides use the standard path. |
| Gate/Up GEMM, SwiGLU and activation quantization | SM103 with 148 SMs (B300) or 152 SMs (GB300), at least 1024 rows, weights `[34816, 5120]`, native specialization built | Off. Enable `use_fp8_block_gate_up` independently of the eager fusion switch. |
| GDN fused convolution with 32-token tiles | SM103, at least 1024 BF16 tokens, 128-channel heads and convolution width 4 | Off. Set `TRTLLM_GDN_FUSED_CONV=1` for fused convolution. Other eligible inputs use 16-token tiles. |

The block-FP8 fusions require eager execution and compatible projections.
They keep small-M dispatch, CUDA graph capture, compilation, LoRA and alternative
GEMM backends on their standard paths. The activation layout uses E4M3 with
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

For a composite vision-language model, merge this text option into the existing
`model_kwargs`. Use the top-level key for a text-only checkpoint. The option
accepts only a Boolean. Conflicting top-level and nested settings are invalid.

```python
from tensorrt_llm import LLM

model_kwargs = {"text_config": {"use_fp8_block_gate_up": True}}
llm = LLM(model=model_path, tensor_parallel_size=1, model_kwargs=model_kwargs)
```

Budget an extra 171 MiB per eligible projection, about 10.7 GiB for 64 layers.
The cache interleaves the existing FP8 weights and scales without requantization.
Keep the original weights available for decode, reloads and fallback. See the
[Gate/Up operator contract](source:cpp/tensorrt_llm/kernels/fp8BlockGateUp/README.md)
for the storage and lifecycle requirements.

The QKVZ projection defaults to BF16. Retaining checkpoint FP8 weights for
QKVZ requires a separate [quantization override](../features/quantization.md#qwen35-block-fp8-qkvz).
Check application accuracy before enabling that override.

## Verify execution

At the INFO log level, check the first-use messages for each fusion.
`Gate/Up layout cache enabled` confirms allocation. Only the message
`Gate/Up SwiGLU epilogue selected` confirms dispatch. A message containing
`Gate/Up uses the standard MLP` explains why the model skipped the cache.
A short request can keep the standard path even when the cache exists.

For video captioning, hold input files, prompts, sampled frames, generation
budget, warmup and stop conditions fixed. Time video reading through completion
of the final generated request. Record successful requests, output tokens,
throughput and actual dispatches. Compare scores on identical fixed captions
against the same BF16 reference.

To return to the default path, remove the QKVZ override, disable
`use_fp8_block_gate_up` and unset `TRTLLM_GDN_FUSED_CONV`. Set the eager
fusion switch to `1` to also disable the three automatic fusions. Restart the
LLM after changing these settings.

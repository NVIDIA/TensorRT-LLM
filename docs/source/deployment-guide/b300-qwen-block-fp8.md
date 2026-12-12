<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Dense Qwen block-FP8 video inference on B300

This configuration combines BF16 vision context attention with dense block-FP8
text projections. It targets TP1 on B300 (SM103, 148 SMs). The Gate/Up
specialization requires a projection of shape `[34816, 5120]` and produces
17408 SwiGLU channels. Other models and distributed configurations retain their
existing paths; enabling this recipe does not establish support for them.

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

Use this checkout's requirements, including `flash-attn-4==4.0.0b43`,
`quack-kernels==0.6.5` and compatible CuTe DSL 4.8. FA4 uses BSD-3-Clause;
QuACK uses Apache-2.0. DeepGEMM's managed source retains its MIT license. Normal
builds consume the checked-in sources: no startup hook, manually applied patch,
private cubin or third-party namespace alias is needed.

## Configuration

Set the supported backend selections before constructing `LLM`, so executor
workers inherit them:

```bash
export TLLM_FMHA_LIBS=+flash_attn4_context
export TRTLLM_GDN_FUSED_CONV=1
```

The first selection enables the optional BF16 vision context library. It accepts
SM103, 16-head MHA, head dimension 72, full attention, no KV cache and eager
execution. Unsupported requests use the native FMHA fallback. The second
selection enables the existing fused GDN convolution; eligible large B300
prefills use T32 and other cases retain T16.

Add the Gate/Up option using the existing `model_kwargs` API:

```python
from tensorrt_llm import LLM

model_kwargs = {"text_config": {"use_fp8_block_gate_up": True}}
llm = LLM(
    model=model_path,
    tensor_parallel_size=1,
    model_kwargs=model_kwargs,
    # Retain your workload's batch, cache, MTP and sampling configuration.
)
```

This example is for composite vision-language checkpoints; a text-only
checkpoint takes `use_fp8_block_gate_up` directly in `model_kwargs`. Merge with
existing overrides instead of replacing them. The option defaults to `False`.
It retains an interleaved layout copy of the existing FP8 weights and scales,
about 171 MiB per eligible projection or roughly 11 GiB for the target model.
This is a layout copy, without weight requantization. See the
[operator contract](../../../cpp/tensorrt_llm/kernels/fp8BlockGateUp/README.md)
for exact shapes, storage and lifecycle requirements.

QKVZ FP8 is a separate, accuracy-sensitive choice. The default keeps this
projection BF16. To retain already-quantized QKVZ weights, explicitly preserve
the checkpoint's full original `quantization_config` as described in
[QKVZ configuration](../torch/features/quantization.md#qwen35-block-fp8-qkvz-at-tp1),
then merge it into the same `model_kwargs`. Do not remove intentional exclusions
for other projections, LMHead or the vision tower. A separate
`hf_quant_config.json` takes precedence over the configuration in `config.json`.
No change in this recipe enables FP8 LMHead.

Eligible eager large-M operations also use attention gate/block-quant,
GDN gated-norm/block-quant and residual-norm/block-quant fusions automatically.
Small-M, LoRA, unsupported backends/layouts and capture/compile paths retain
existing computation. These fusions preserve the original activation
quantization contract; they are not MXFP8 or an FP8-attention switch.

To normalize decoded video pixels on the GPU, pass
`MultimodalConfig(vision_gpu_normalize=True)` to the LLM constructor as
`multimodal_config`. Eligible video inputs keep uint8 pixel storage through
preprocessing. Frame-selection options such as `do_sample_frames=False` and
`fps=4.0` can use this path. The processor uses CPU normalization when a
request supplies pixel rescaling or normalization overrides.

The encoder can schedule ready media items independently within a batch. This
example enables the EAGER encoder policy and gives the vision encoder its own
token budget. `encoder_max_num_tokens` counts vision attention tokens before
spatial merge. Set the language model's `max_num_tokens` separately.

```python
from tensorrt_llm.llmapi import MultimodalConfig

video_kwargs = {
    "multimodal_config": MultimodalConfig(
        vision_gpu_normalize=True,
        encoder_scheduling_policy="EAGER",
        encoder_cache_max_bytes=0,
    ),
    "encoder_max_num_tokens": 98304,
}
```

Pass `video_kwargs` to `LLM` along with the model and cache settings. Benchmark
the encoder budget on your input distribution and record generated token counts
alongside video throughput.

## Verify and measure

First-use logs identify BF16 FA4 context, each block-quant fusion and actual
Gate/Up epilogue dispatch. Cache-allocation messages alone do not establish
that an epilogue ran. Absence of a dispatch message can mean the workload used a
supported fallback. MTP kept-row and fused GDN selections have their own logs.

For video captioning comparisons, keep the same input files, prompts, sampled
frames, warmups, generation budget and stop conditions. Include video read,
decode and preprocessing through completion of the final generated request in
end-to-end timing. Report request completion/failure counts, finish reasons,
input/output tokens and actual backend selections. Use a dedicated cpuset with
sufficient memory, and record `cpu.max` and before/after `cpu.stat` to detect
quota throttling. Thread counts and preprocessing concurrency are workload
settings, not universal optimal values.

This Draft's operator regressions do not establish whole-model accuracy or a
throughput improvement on every workload. QKVZ and backend changes require
application validation. Do not interpret preserved BF16 rounding as bitwise
identity between different GEMM or reduction implementations.

## Roll back

Set `use_fp8_block_gate_up=False` to disable the extra Gate/Up cache and epilogue.
Omit the explicit QKVZ quantization override to retain the default BF16
projection. Remove `+flash_attn4_context` from `TLLM_FMHA_LIBS` to use the normal
vision backend selection, or unset `TRTLLM_GDN_FUSED_CONV` to use its default.
Restart `LLM` after changing configuration. To revert the entire integration,
install the previously validated wheel/environment as a unit; disabling these
options does not undo the other source-level fusions or lifecycle fixes.

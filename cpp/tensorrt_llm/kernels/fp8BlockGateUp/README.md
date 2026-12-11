<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# B300 block-FP8 Gate/Up epilogue

This eager prefill specialization combines the dense Gate/Up GEMM, BF16 SwiGLU
and the existing 1x128 activation quantization. It consumes E4M3 weights with
packed UE8M0 scales. The GEMM accumulators are rounded to BF16 before SwiGLU;
the SwiGLU product is rounded to BF16 before quantization. It does not add a
weight quantization step or change attention or LMHead precision.

## Opt in

The option lives in the text checkpoint configuration. Use the existing
`LLM(model_kwargs=...)` override. For a composite Qwen3.5 vision-language model:

```python
llm = LLM(
    model=model_path,
    model_kwargs={"text_config": {"use_fp8_block_gate_up": True}},
    # Other workload settings.
)
```

For a text-only checkpoint, put `use_fp8_block_gate_up` directly in
`model_kwargs`. The value must be a Boolean; the default is `False`. Preserve
any other required model overrides when adding this key. This option does not
enable or change QKVZ quantization.

An eligible projection retains a second, interleaved copy of its original FP8
weight and scale tensors: `34816 * 5120 + 34816 * 10 * 4` extra bytes, about
171 MiB per projection. A model with many eligible layers therefore needs
roughly 11 GiB of additional memory. The cache is nonpersistent and is rebuilt
by the supported post-load/cache-state hooks; pre-reload invalidates it. Original
weights remain available for fallback. Mutating parameters outside the supported
weight-loading hooks does not refresh derived buffers.

## Supported path and fallback

- B300 SM103 with 148 SMs; include architecture `103` in the normal source build
  and keep `BUILD_DEEP_GEMM=ON`.
- TP1/CP1/PP1 without attention data parallelism, no active LoRA, plain unclamped
  SwiGLU and the DeepGEMM block-FP8 backend.
- Gate/Up weights `[34816, 5120]`, producing `[M, 17408]`; at least 1024 input
  rows and outside the projection's BF16 small-M range.
- Contiguous BF16 `[M, 5120]` input, or the equivalent FP8 activation and
  column-major packed `int32` scale tuple. A norm producer can pass its tuple
  directly, avoiding another quantization.
- Unsupported layouts/backends, small batches, gradients, compilation and CUDA
  graph capture retain the original MLP path. Alternative BF16 SwiGLU dispatch
  with auxiliary small-M scales also retains its original path.

The native op launches on the current CUDA stream. Scale storage that omits
trailing padding is copied to an owned aligned workspace before TMA reads it;
fully padded norm-produced scales avoid that workspace. No host tensor copy or
new quantization is involved. Startup and first-use logs identify cache creation
and actual epilogue dispatch.

## Managed source

The materialized DeepGEMM kernel is recorded in
`3rdparty/vendor_sources.lock.yaml`; its upstream MIT notice is retained in
`3rdparty/LICENSE.deepgemm`. The specialization and the other DeepGEMM headers
used by the build are based on commit
`b64107f2b9599ca76445b7f62eedf66bae1d095b`. Keep this pin compatible with
`3rdparty/fetch_content.json` when updating the dependency.

Use `scripts/vendor/manage.py` to maintain the scoped vendor source and its
TensorRT-specific adaptation. Normal builds consume the checked-in source;
there is no customer patch command, private cubin loader or startup hook.

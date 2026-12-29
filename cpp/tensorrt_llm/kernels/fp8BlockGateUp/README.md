<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# B300 and GB300 block-FP8 Gate/Up epilogue

This eager prefill specialization combines the dense Gate/Up GEMM, BF16 SwiGLU
and the existing 1x128 activation quantization. It consumes E4M3 weights with
packed UE8M0 scales. The kernel rounds the GEMM accumulators to BF16 before
SwiGLU and the product to BF16 before quantization. It preserves the existing
weight, attention and LM head precision.

## Opt in

The option lives in the text checkpoint configuration. Use the existing
`LLM(model_kwargs=...)` override. This example configures a composite Qwen3.5
vision-language model.

```python
llm = LLM(
    model=model_path,
    model_kwargs={"text_config": {"use_fp8_block_gate_up": True}},
    # Other workload settings.
)
```

For a text-only checkpoint, put `use_fp8_block_gate_up` directly in
`model_kwargs`. The value must be a Boolean and defaults to `False`. Preserve
any other required model overrides when adding this key. This option does not
enable or change QKVZ quantization.

Each eligible projection retains a second, interleaved copy of its FP8 weights
and scales. It uses `34816 * 5120 + 34816 * 10 * 4` extra bytes per projection,
or about 171 MiB. With 64 eligible projections, the copies use about 10.7 GiB.
The pre-reload hook invalidates the cache. The post-load and cache-state hooks rebuild it. Original
weights remain available for fallback. Mutating parameters outside the supported
weight-loading hooks does not refresh derived buffers.

## Supported path and fallback

- SM103 with 148 SMs (B300) or 152 SMs (GB300). Include architecture `103`
  in the source build and keep `BUILD_DEEP_GEMM=ON`.
- TP1/CP1/PP1 without attention data parallelism, no active LoRA, plain unclamped
  SwiGLU and the DeepGEMM block-FP8 backend.
- Gate/Up weights `[34816, 5120]` produce `[M, 17408]`. The input needs at least
  1024 rows and must exceed the projection's BF16 small-M range.
- Contiguous BF16 `[M, 5120]` input, or the equivalent FP8 activation and
  column-major packed `int32` scale tuple. A norm producer can pass its tuple
  directly, avoiding another quantization.
- Unsupported layouts/backends, small batches, gradients, compilation and CUDA
  graph capture retain the original MLP path. Alternative BF16 SwiGLU dispatch
  with auxiliary small-M scales also retains its original path.

`torch.ops.trtllm.fp8_block_gate_up_available()` reports whether the build
includes the kernel. Pass the device's SM count to check a specific specialization.
Neither query inspects the GPU. The model checks the weight device before
interleaving weights and uses the original MLP if the library cannot confirm
support. The native operator selects the specialization on the input device.
Its persistent grid and scheduler stride use the same SM count, with two CTAs
per cluster.

The native operator checks the device and rejects graph capture before it
allocates temporary storage. On the current CUDA stream, it copies scales with
missing trailing padding to an aligned workspace for TMA. Fully padded scales
avoid that copy. Startup and first-use logs identify cache creation and epilogue
dispatch.

## Managed source

The [vendor lock](3rdparty/vendor_sources.lock.yaml) records the DeepGEMM
kernel from `nv_dev`. The [MIT license](3rdparty/LICENSE.deepgemm) applies to
the upstream source. Keep the commit identical to the DeepGEMM revision in the
[build manifest](../../../../3rdparty/fetch_content.json).

Use `scripts/vendor/manage.py` to maintain the scoped vendor source and its
TensorRT-LLM adaptation. Normal builds use the checked-in source.

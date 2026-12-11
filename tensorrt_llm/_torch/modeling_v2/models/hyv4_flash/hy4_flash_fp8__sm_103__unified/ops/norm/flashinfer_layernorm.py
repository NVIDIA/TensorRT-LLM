# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Layer normalization over the last dim via ``flashinfer.norm.layernorm``.

Target-local OpWrapper for ``hy4_flash_fp8__sm_103__unified``'s 27-layer ViT
(``hidden_size=1152``, ``eps=1e-5``, ``bfloat16`` activations with ``weight`` and ``bias``,
up to 32,768 patch rows per call). Wraps FlashInfer's CuTe DSL ``LayerNormKernel``
(tier 3: ``flashinfer.norm.layernorm`` directly, as no ``torch.ops.trtllm`` op wraps it).
"""

from __future__ import annotations

import torch

from tensorrt_llm._torch.flashinfer_utils import IS_FLASHINFER_AVAILABLE
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

if IS_FLASHINFER_AVAILABLE:
    from flashinfer.norm import layernorm as _fi_layernorm

_FP8_DTYPES = (torch.float8_e4m3fn, torch.float8_e5m2)


class FlashinferLayernorm(OpWrapper):
    """``(x - mean(x, -1)) / sqrt(var(x, -1) + eps) * weight + bias``, one kernel call, new tensor out.

    Reductions (mean, population variance, reciprocal square root via ``rsqrt`` with
    ``fastmath=True``) and affine scaling/shift run in FP32 inside FlashInfer's CuTe DSL
    ``LayerNormKernel``, rounding once to ``x.dtype`` on store. ``x`` is 2-D ``[M, H]`` and is
    not mutated; ``weight`` and ``bias`` are contiguous 1-D ``[H]`` tensors of matching dtype
    (``bfloat16`` or ``float32``).

    Fusion boundary: LayerNorm with affine ``weight`` and ``bias`` only. No residual add, no
    post-norm quantization (``layernorm_quant`` is a separate op), and no in-place/``out``
    argument (``flashinfer.norm.layernorm`` allocates ``torch.empty_like(x)``).
    """

    ARCHS = frozenset({Arch.SM_103})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="ViT width 1152 eps=1e-5 bf16 params: M=1 single-row lower boundary",
            spec=dict(shape=(1, 1152), dtype=torch.bfloat16, param_dtype=torch.bfloat16, eps=1e-5),
        ),
        Cell(
            why="ViT width 1152 eps=1e-5 bf16 params: M=16 small non-aligned patch count",
            spec=dict(shape=(16, 1152), dtype=torch.bfloat16, param_dtype=torch.bfloat16, eps=1e-5),
        ),
        Cell(
            why="ViT width 1152 eps=1e-5 bf16 params: M=256 min video frame (256x256)",
            spec=dict(
                shape=(256, 1152), dtype=torch.bfloat16, param_dtype=torch.bfloat16, eps=1e-5
            ),
        ),
        Cell(
            why="ViT width 1152 eps=1e-5 bf16 params: M=1024 min image size (512x512)",
            spec=dict(
                shape=(1024, 1152), dtype=torch.bfloat16, param_dtype=torch.bfloat16, eps=1e-5
            ),
        ),
        Cell(
            why="ViT width 1152 eps=1e-5 bf16 params: M=2304 max video frame (768x768)",
            spec=dict(
                shape=(2304, 1152), dtype=torch.bfloat16, param_dtype=torch.bfloat16, eps=1e-5
            ),
        ),
        Cell(
            why="ViT width 1152 eps=1e-5 bf16 params: M=4096 typical high-res image (1024x1024)",
            spec=dict(
                shape=(4096, 1152), dtype=torch.bfloat16, param_dtype=torch.bfloat16, eps=1e-5
            ),
        ),
        Cell(
            why="ViT width 1152 eps=1e-5 bf16 params: M=16384 max single image (2048x2048)",
            spec=dict(
                shape=(16384, 1152), dtype=torch.bfloat16, param_dtype=torch.bfloat16, eps=1e-5
            ),
        ),
        Cell(
            why="ViT width 1152 eps=1e-5 bf16 params: M=32768 envelope max multi-image batch",
            spec=dict(
                shape=(32768, 1152), dtype=torch.bfloat16, param_dtype=torch.bfloat16, eps=1e-5
            ),
        ),
        Cell(
            why="ViT width 1152 eps=1e-5 fp32 params: M=4096 high-res image",
            spec=dict(
                shape=(4096, 1152), dtype=torch.bfloat16, param_dtype=torch.float32, eps=1e-5
            ),
        ),
        Cell(
            why="ViT width 1152 eps=1e-5 fp32 params: M=32768 envelope max batch",
            spec=dict(
                shape=(32768, 1152), dtype=torch.bfloat16, param_dtype=torch.float32, eps=1e-5
            ),
        ),
        Cell(
            why="ViT width 1152 eps=1e-5 bf16 params: M=256 row-strided view (stride 1280)",
            spec=dict(
                shape=(256, 1152),
                dtype=torch.bfloat16,
                param_dtype=torch.bfloat16,
                eps=1e-5,
                row_stride=1280,
            ),
        ),
    )

    note = """
    Source (tier 3): wraps ``flashinfer.norm.layernorm`` directly (no ``torch.ops.trtllm`` op
    wraps it). Available only when ``flashinfer`` is importable (``IS_FLASHINFER_AVAILABLE``).

    Certified JIT path (SM_103 / NVIDIA GB300, cc 10.3): ``flashinfer.norm._use_cuda_norm`` is
    ``False`` on SM_103, so ``flashinfer.norm.layernorm`` dispatches to FlashInfer's CuTe DSL
    ``layernorm_cute`` -> ``LayerNormKernel`` (``flashinfer/norm/kernels/layernorm.py``),
    JIT-compiled via TVM-FFI per ``(input_dtype, gamma_dtype, H, enable_pdl)`` (with
    ``enable_pdl=False`` as called by ``flashinfer.norm.layernorm``). For ``(bfloat16, 1152)``,
    ``LayerNormKernel`` configures ``vec_size=8`` (128-bit vectorized loads/stores),
    ``threads=256`` (8 warps), ``num_vec_blocks=1``, ``cols_per_tile=2048`` (predicated at
    ``H=1152``), and launches one CTA per row (``grid=[M, 1, 1]``). Verified via
    ``torch.profiler`` to issue a single CuTe DSL ``LayerNormKernel`` CUDA kernel launch per
    call (~11 us at 4096 x 1152 on GB300). The CUDA-JIT fallback
    (``FLASHINFER_USE_CUDA_NORM=1``) is not certified.

    Parameter dtypes: checkpoint ViT LayerNorm weights and biases
    (``vit.layers.*.input_layernorm.{weight,bias}`` and
    ``vit.layers.*.post_attention_layernorm.{weight,bias}``) are stored in ``bfloat16``. While
    ``flashinfer.norm.layernorm``'s docstring documents ``float32`` parameters, ``layernorm_cute``
    compiles for ``gamma_dtype`` and supports both ``bfloat16`` and ``float32`` ``weight``/``bias``
    (both must share one dtype). Both parameter dtypes are certified across ``H=1152`` up to
    32,768 rows.

    Numerics (SM_103): every certified cell passes ``torch.testing.assert_close`` at PyTorch's
    default ``bfloat16`` band (``rtol=1.6e-2``, ``atol=1e-5``) against the FP32-accumulated
    ``reference``. Across all 11 cells (rows 1..32768, BF16 and FP32 params, contiguous and
    1280-strided), measured metrics are: relative L2 <= 1.29e-5, cosine similarity >= 0.99999988,
    p99.9 absolute error <= 0.0, worst-element absolute error <= 3.125e-2 (1 BF16 ULP at large
    magnitudes; ~3e-5 of elements differ from reference due to ``fastmath=True`` ``rsqrt`` and
    reduction order). Row-strided views with ``row_stride % 8 == 0`` and 16-byte aligned base
    pointers return contiguous ``[M, 1152]`` output bitwise identical to the contiguous call.
    Row independence (leading rows 1, 16, 256, 1024 vs 4096-row batch) holds bitwise; all-zero
    and constant rows return ``bias`` bitwise identically without NaN; CUDA-graph capture and
    multi-step replay on fresh inputs match eager execution bitwise.

    Silent hazards guarded by ``is_valid``: ``float8_e4m3fn`` and ``float8_e5m2`` are present in
    FlashInfer's CuTe DSL dtype table, so passing FP8 ``x`` or FP8 ``weight``/``bias`` succeeds
    silently and returns a plausible FP8/BF16 tensor instead of raising. ``is_valid`` refuses
    FP8 inputs and FP8 parameters.

    Loud preconditions (verified in tests, not duplicated in ``is_valid``): 1-D or 3-D ``x``,
    non-contiguous last dim (``x.stride(-1) != 1``), row stride not divisible by 8, pointer not
    16-byte aligned, mismatched ``weight``/``bias`` dtypes, wrong ``weight``/``bias`` length,
    non-1-D or non-contiguous ``weight``/``bias``, and CPU tensors all raise ``ValueError``
    before launch inside TVM-FFI; empty 0-row inputs raise ``CUDA_LAUNCH_INVALID_CONFIG``
    (``cudaErrorInvalidValue``) at launch.

    Hard limits (SM_103, computed from ``LayerNormKernel`` source, not probed):
      rows x width   ``M`` and both row strides (``sym_row_stride_x``, ``sym_row_stride_y``) are
                     64-bit (``Int64`` / ``cute.sym_int64``), so ``row * stride`` does not
                     overflow int32 past 2^31 elements (1,864,136 rows at H=1152). The runtime
                     envelope max (32,768 x 1,152 = 37,748,736 elements, 72 MiB) is 1.76% of
                     2^31.
      gridDim.x      1 CTA per row (``grid=[M, 1, 1]``), bounded by CUDA's 2^31 - 1 grid X limit
                     (32,768 blocks at envelope max).
      fp32 index     no index passes through FP32.
      KV pool        none read.

    Uncertified: architectures other than ``sm_103``; ``FLASHINFER_USE_CUDA_NORM=1`` CUDA-JIT
    path; ``float16`` and ``float32`` ``x`` dtypes; widths other than 1152; ``eps`` values other
    than ``1e-5``; row counts above 32,768; empty 0-row inputs (rejected loudly at launch).
    """

    def __call__(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor,
        eps: float = 1e-5,
    ) -> torch.Tensor:
        return _fi_layernorm(x, weight, bias, eps)

    def reference(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor,
        eps: float = 1e-5,
    ) -> torch.Tensor:
        """FP32-accumulated LayerNorm ``(x - mean) / sqrt(var + eps) * weight + bias``,
        rounded once to ``x.dtype``.
        """
        xf = x.float()
        mean = xf.mean(dim=-1, keepdim=True)
        var = (xf - mean).pow(2).mean(dim=-1, keepdim=True)
        y = (xf - mean) * torch.rsqrt(var + eps) * weight.float() + bias.float()
        return y.to(x.dtype)

    def is_valid(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor,
        eps: float = 1e-5,
    ) -> None:
        # Only silent wrong-answer hazards; shape, rank, stride, alignment, device, and
        # weight/bias dtype mismatches raise ValueError loudly inside TVM-FFI.
        assert x.dtype not in _FP8_DTYPES, (
            f"{x.dtype} is accepted by the CuTe DSL dtype table and returns a "
            "plausible fp8 layernorm; dequantize before normalizing"
        )
        assert weight.dtype not in _FP8_DTYPES and bias.dtype not in _FP8_DTYPES, (
            f"fp8 weight/bias ({weight.dtype}, {bias.dtype}) is accepted by the "
            "CuTe DSL dtype table; pass bfloat16 or float32 parameters"
        )


flashinfer_layernorm = FlashinferLayernorm()

__all__ = ["FlashinferLayernorm", "flashinfer_layernorm"]

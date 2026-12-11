# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""An NVFP4 block's gate_up GEMM, SwiGLU and down's NVFP4 quantize as one CuTe DSL kernel.

V1 (and this target without the fused kernel) runs, per NVFP4 block
(``_Block._nvfp4_attention_mlp``)::

    # BF16 [M, 2I]
    h1 = nvfp4_gemm(data, gate_up.weight, scales, gate_up.weight_scale, gate_up.alpha)
    # E2M1 [M, I/2] and 128x4-swizzled E4M3 scales
    fp4, sf = swiglu_nvfp4_quantize(h1, down.input_scale)

``gate_up_swiglu_nvfp4`` returns the same two tensors, bitwise when that GEMM runs the same
tactic, from one launch of TRT-LLM's SM107 CuTe DSL NVFP4 GEMM
(``Sm107BlockScaledPersistentDenseGemmKernel``, tactic ``_TACTIC``: the one the AutoTuner picks
for gate_up at the FLUX.3 2048 x 2048 text-to-image M buckets 16384 / 16464) whose epilogue
computes SwiGLU and the NVFP4 quantize from the accumulator (``_gate_up_swiglu_nvfp4_kernel.py``),
so the BF16 h1 (written once and read once, 2 x M x 2I bytes) never reaches memory.

The epilogue needs a tile's gate and up features in the same CTA, so it reads gate_up's weight
with its rows paired (``pair_gate_up_rows``, built once at load): 128-row block ``2j`` is gate
block ``j`` and block ``2j + 1`` is up block ``j``, for the E2M1 rows and, identically, for the
128-row chunks of the 128x4-swizzled block scales. A permutation of whole output rows changes no
accumulator: every output element is the same dot product over K, in the same MMA order.

Inputs the kernel does not take (a non-SM107 device, shapes that do not tile, M below the two
128-row M tiles its 2 x 1 cluster needs, other dtypes or layouts), and a compile failure (logged
once), run the stock pair on the stock weights instead.
The kernel is compiled once per device at its first call (pipeline warmup); its arguments are
problem sizes and pointers, so every M runs the same binary.

Tests: ``tests/unittest/_torch/visual_gen/modeling_v2/models/flux3/flux3_klein_nvfp4__sm_107__tp1/
test_flux3_klein_sm107_gate_up_swiglu_nvfp4.py`` (the fused kernel and the stock pair against
one NVFP4 reference, and the fused kernel bitwise against the pair at ``_TACTIC``).
"""

from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor

from tensorrt_llm.logger import logger

from . import OP_NAMESPACE

#: NVFP4 elements per E4M3 block scale.
_SF_VEC = 16
#: The gate_up tactic TRT-LLM's AutoTuner picks on SM107 at the FLUX.3 2048 x 2048 text-to-image
#: M buckets (16384 / 16464). At the 32768 / 32848 buckets (2048 x 2048 single-reference edits)
#: it picks ``mixed_clusters`` (swap_ab) instead, so there this fixed tactic is not guaranteed to
#: be bitwise the tuned stock pair (not measured). In Klein Base's guided 2048 x 2048
#: text-to-image calls (32768 image rows, 32928 joint rows), this kernel in V1's Klein Base
#: pipeline gave images bitwise those of the tuned stock pair (four prompts, 50 steps); Klein
#: Base's other row counts (8192, 8352 and 16544 at 1024 x 1024, and the 32768-row reference
#: stream and 65696 joint rows of 2048 x 2048 edits) were not measured. The tactic:
#: ('base', mma_tiler (256, 256, 256), inst (256, 256, 128), cluster (2, 1), no swap, no
#: prefetch, CLC dynamic scheduler, raster m, split_k 1; swizzle 1).
_MMA_TILER = (256, 256, 256)
_MMA_INST_SHAPE = (256, 256, 128)
_CLUSTER_SHAPE_MN = (2, 1)
#: Rows of one CTA's M tile (a 2-CTA MMA splits the 256-row MMA tile across the CTA pair).
_CTA_TILE_M = _MMA_TILER[0] // (2 if _MMA_INST_SHAPE[0] == 256 else 1)
_TACTIC = "cutedsl base 256x256x256 / inst 256x256x128 / cluster 2x1 / clc_dynamic / raster m"
#: One CTA tile's columns (128 gate + 128 up features) and the K tile.
_TILE_N = 256
_TILE_K = 256
#: Rows of one block-scale swizzle atom, and of one gate / up pairing block.
_PAIR_ROWS = 128
#: The NVFP4 GEMM backends the stock pair autotunes among (transformer.py's).
_NVFP4_GEMM_BACKENDS = "cutlass,cublaslt,cutedsl,cuda_core"

_STATE = {
    # device index -> compiled TVM-FFI kernel
    "compiled": {},
    # repr of the error that disabled the fused kernel, or None
    "disabled": None,
    # whether the one-time INFO line of the first fused call was logged
    "logged": False,
}


def _pad128(rows):
    return (rows + 127) // 128 * 128


def _pad4(cols):
    return (cols + 3) // 4 * 4


# -- load time -------------------------------------------------------------------------------


def block_supported(weight: Tensor, weight_scale: Tensor) -> bool:
    """Whether a block's gate_up (E2M1 ``weight`` [2I, K/2], swizzled ``weight_scale``) runs
    fused: an SM107 GPU, CuTe DSL with the Rubin kernels, 2I a multiple of 256 and K of 256."""
    if not weight.is_cuda or weight.dim() != 2 or weight.element_size() != 1:
        return False
    if torch.cuda.get_device_capability(weight.device) != (10, 7):
        return False
    from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_RUBIN_AVAILABLE

    if not IS_CUTLASS_DSL_RUBIN_AVAILABLE:
        return False
    n, k = weight.shape[0], weight.shape[1] * 2
    return (
        n % _TILE_N == 0
        and k % _TILE_K == 0
        and weight_scale.element_size() == 1
        and weight_scale.numel() == n * _pad4(k // _SF_VEC)
    )


def pair_gate_up_rows(weight: Tensor, weight_scale: Tensor) -> tuple[Tensor, Tensor]:
    """gate_up's weight [2I, K/2] (rows ``[gate ; up]``) and its 128x4-swizzled block scales,
    with 128-row block ``2j`` = gate block ``j`` and ``2j + 1`` = up block ``j``: new contiguous
    tensors (a lossless permutation of whole rows; the stock tensors are left as they are).

    The swizzled scales of a [2I, K/16] matrix are 2I / 128 contiguous chunks, one per 128 rows
    ([m // 128][k // 4][m % 32][(m % 128) // 32][k % 4]), so the scale chunks permute exactly as
    the weight's row blocks.
    """
    n, row_bytes = weight.shape
    blocks = n // _PAIR_ROWS
    if n % (2 * _PAIR_ROWS) or weight_scale.numel() % blocks:
        raise ValueError(f"gate_up weight [{n}, {row_bytes}] does not pair in 128-row blocks")
    half = blocks // 2
    gate = torch.arange(half, device=weight.device)
    order = torch.stack([gate, gate + half], dim=1).reshape(-1)
    paired = weight.reshape(blocks, _PAIR_ROWS, row_bytes).index_select(0, order)
    paired = paired.reshape(n, row_bytes)
    paired_scale = weight_scale.reshape(blocks, -1).index_select(0, order).reshape(-1)
    return paired.contiguous(), paired_scale.contiguous()


# -- the fused kernel ------------------------------------------------------------------------


def _unsupported(
    data: Tensor,
    scales: Tensor,
    paired_weight: Tensor,
    paired_weight_scale: Tensor,
    alpha: Tensor,
    down_input_scale: Tensor,
) -> Optional[str]:
    """Why the fused kernel cannot take these inputs, or None."""
    tensors = (data, scales, paired_weight, paired_weight_scale, alpha, down_input_scale)
    if data.dim() != 2 or paired_weight.dim() != 2:
        return "data and the weight must be 2D"
    if any(not t.is_cuda or t.device != data.device for t in tensors):
        return "every tensor must be on data's CUDA device"
    if data.device.index != torch.cuda.current_device():
        return "data is not on the current device"
    if any(t.element_size() != 1 for t in (data, scales, paired_weight, paired_weight_scale)):
        return "codes and block scales must be one-byte tensors"
    for name, t in (("alpha", alpha), ("down input_scale", down_input_scale)):
        if t.dtype != torch.float32 or t.numel() != 1:
            return f"{name} must be one fp32 value"
    if not all(t.is_contiguous() for t in tensors):
        return "every tensor must be contiguous"
    rows, n, k = data.shape[0], paired_weight.shape[0], paired_weight.shape[1] * 2
    if data.shape[1] * 2 != k:
        return f"K mismatch: data {data.shape[1] * 2}, weight {k}"
    if n % _TILE_N or k % _TILE_K:
        return f"2I = {n} and K = {k} must be multiples of {_TILE_N} and {_TILE_K}"
    # The CuTe DSL runner's can_implement for this tactic: with a 2-CTA MMA (128-row CTA tiles) in a
    # 2 x 1 cluster, fewer than cluster_m real CTA M tiles leave phantom cluster peers that can
    # issue out-of-bounds TMA accesses. (M == 0 launches nothing; run_fused returns empty.)
    if 0 < rows and (rows + _CTA_TILE_M - 1) // _CTA_TILE_M < _CLUSTER_SHAPE_MN[0]:
        return (
            f"M = {rows}: the {_CLUSTER_SHAPE_MN[0]}x{_CLUSTER_SHAPE_MN[1]} cluster needs at least "
            f"{_CLUSTER_SHAPE_MN[0]} {_CTA_TILE_M}-row M tiles"
        )
    sf_k = _pad4(k // _SF_VEC)
    if scales.numel() != _pad128(rows) * sf_k or paired_weight_scale.numel() != n * sf_k:
        return "block-scale sizes do not match the 128x4 swizzled layout"
    if data.data_ptr() % 32 or paired_weight.data_ptr() % 32:
        return "codes must be 32-byte aligned"
    if scales.data_ptr() % 16 or paired_weight_scale.data_ptr() % 16:
        return "block scales must be 16-byte aligned"
    return None


def _max_active_clusters(cluster_size: int) -> int:
    """The CuTe DSL runners' value (``get_max_activate_clusters``); with the CLC dynamic
    scheduler the grid does not depend on it."""
    try:
        from tensorrt_llm._torch.custom_ops.cute_dsl_custom_ops import get_max_activate_clusters
    except ImportError:
        import cutlass

        return cutlass.utils.HardwareInfo().get_max_active_clusters(cluster_size)
    return get_max_activate_clusters(cluster_size)


def _compiled_kernel(
    data, scales, paired_weight, paired_weight_scale, alpha, down_input_scale, codes, sf
):
    """The fused kernel for data's device, compiled at the first call (CuTe DSL, TVM-FFI)."""
    device = data.device.index
    compiled = _STATE["compiled"].get(device)
    if compiled is not None:
        return compiled
    import cutlass
    import cutlass.cute as cute

    from tensorrt_llm._torch.kernels.blackwell.utils import make_ptr

    from ._gate_up_swiglu_nvfp4_kernel import Sm107GateUpSwigluNvfp4Kernel

    kernel = Sm107GateUpSwigluNvfp4Kernel(
        _SF_VEC,
        _MMA_INST_SHAPE,
        _MMA_TILER,
        _CLUSTER_SHAPE_MN,
        0,  # no TMA prefetch (the tactic's use_prefetch=False)
        swizzle_size=1,
        raster_order="m",
        scheduler_type=cutlass.utils.ClcDynamicPersistentTileScheduler,
        split_k=1,
    )
    gmem = cute.AddressSpace.gmem
    rows, n, k = data.shape[0], paired_weight.shape[0], paired_weight.shape[1] * 2
    options = "--opt-level 2 --enable-tvm-ffi"
    compiled = cute.compile(
        kernel.gate_up_swiglu_nvfp4_wrapper,
        rows,
        n,
        k,
        make_ptr(cutlass.Float4E2M1FN, data.data_ptr(), gmem, assumed_align=32),
        make_ptr(cutlass.Float4E2M1FN, paired_weight.data_ptr(), gmem, assumed_align=32),
        make_ptr(cutlass.Float8E4M3FN, scales.data_ptr(), gmem, assumed_align=16),
        make_ptr(cutlass.Float8E4M3FN, paired_weight_scale.data_ptr(), gmem, assumed_align=16),
        # C: the parent's __call__ builds its TMA descriptor; the kernel never stores through it.
        make_ptr(cutlass.BFloat16, codes.data_ptr(), gmem, assumed_align=16),
        make_ptr(cutlass.Uint8, codes.data_ptr(), gmem, assumed_align=16),
        make_ptr(cutlass.Uint8, sf.data_ptr(), gmem, assumed_align=16),
        cute.runtime.from_dlpack(alpha),
        cute.runtime.from_dlpack(down_input_scale),
        _max_active_clusters(_CLUSTER_SHAPE_MN[0] * _CLUSTER_SHAPE_MN[1]),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options=options,
    )
    _STATE["compiled"][device] = compiled
    return compiled


def run_fused(
    data: Tensor,
    scales: Tensor,
    paired_weight: Tensor,
    paired_weight_scale: Tensor,
    alpha: Tensor,
    down_input_scale: Tensor,
) -> tuple[Tensor, Tensor]:
    """The fused kernel alone: (codes [M, I/2] uint8, swizzled scales [ceil128(M) * I/16]
    uint8) on the current stream. Raises, instead of falling back, on inputs it does not take."""
    reason = _unsupported(data, scales, paired_weight, paired_weight_scale, alpha, down_input_scale)
    if reason is not None:
        raise ValueError(f"gate_up + SwiGLU + NVFP4 kernel: {reason}")
    rows, n, k = data.shape[0], paired_weight.shape[0], paired_weight.shape[1] * 2
    inter = n // 2
    codes = torch.empty((rows, inter // 2), dtype=torch.uint8, device=data.device)
    # _unsupported admits 2I % 256 == 0 only, so I / 16 is a multiple of 4 and _pad4 is exact;
    # the fake below allocates the same size.
    sf = torch.empty(
        (_pad128(rows) * _pad4(inter // _SF_VEC),), dtype=torch.uint8, device=data.device
    )
    if rows == 0:
        return codes, sf
    compiled = _compiled_kernel(
        data, scales, paired_weight, paired_weight_scale, alpha, down_input_scale, codes, sf
    )
    compiled(
        rows,
        n,
        k,
        data.data_ptr(),
        paired_weight.data_ptr(),
        scales.data_ptr(),
        paired_weight_scale.data_ptr(),
        codes.data_ptr(),
        codes.data_ptr(),
        sf.data_ptr(),
        alpha,
        down_input_scale,
    )
    return codes, sf


def _stock_pair(data, scales, weight, weight_scale, alpha, down_input_scale):
    """The stock pair (transformer.py's ``_nvfp4_gemm`` + ``swiglu_nvfp4_quantize``)."""
    h1 = torch.ops.trtllm.nvfp4_gemm(
        data,
        weight,
        scales,
        weight_scale,
        alpha,
        torch.bfloat16,
        allowed_backends=_NVFP4_GEMM_BACKENDS,
    )
    fp4, sf = torch.ops.trtllm.swiglu_nvfp4_quantize(h1, down_input_scale)
    # A fresh uint8 tensor: a custom op does not return a view.
    return fp4.view(torch.uint8).clone(), sf


@torch.library.custom_op(
    f"{OP_NAMESPACE}::gate_up_swiglu_nvfp4",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def gate_up_swiglu_nvfp4(
    data: Tensor,
    scales: Tensor,
    paired_weight: Tensor,
    paired_weight_scale: Tensor,
    weight: Tensor,
    weight_scale: Tensor,
    alpha: Tensor,
    down_input_scale: Tensor,
) -> tuple[Tensor, Tensor]:
    """``swiglu_nvfp4_quantize(nvfp4_gemm(data, weight, scales, weight_scale, alpha),
    down_input_scale)`` as (E2M1 codes [M, I/2] uint8, 128x4-swizzled E4M3 scales
    [ceil128(M) * ceil4(I/16)] uint8). ``data`` [M, K/2] and ``scales``: the activation quantized
    with gate_up's input_scale; ``paired_weight`` / ``paired_weight_scale``:
    ``pair_gate_up_rows(weight, weight_scale)``; ``alpha``: gate_up's dequantization factor;
    ``down_input_scale``: down's activation quantize multiplier (fp32 [1] each). The scale bytes
    of the padding rows (M <= r < ceil128(M)) are unspecified: they are not part of the output
    contract, and no consumer reads them."""
    if _STATE["disabled"] is None and (
        _unsupported(data, scales, paired_weight, paired_weight_scale, alpha, down_input_scale)
        is None
    ):
        try:
            codes, sf = run_fused(
                data, scales, paired_weight, paired_weight_scale, alpha, down_input_scale
            )
        except Exception as error:  # noqa: BLE001
            # A CuTe DSL compile or launch failure has no common exception type; any failure
            # disables the fused kernel for the process and the pair below runs instead.
            _STATE["disabled"] = repr(error)
            logger.warning(
                "FLUX.3 sm_107 target: the fused gate_up + SwiGLU + NVFP4 quantize kernel failed "
                f"({error!r}); the gate_up GEMM + swiglu_nvfp4_quantize pair runs instead."
            )
        else:
            if not _STATE["logged"]:
                _STATE["logged"] = True
                logger.info(
                    "FLUX.3 sm_107 target: gate_up NVFP4 GEMM + SwiGLU + down's NVFP4 quantize "
                    f"run as one CuTe DSL kernel ({_TACTIC}); first call M={data.shape[0]}, "
                    f"2I={paired_weight.shape[0]}, K={paired_weight.shape[1] * 2}."
                )
            return codes, sf
    return _stock_pair(data, scales, weight, weight_scale, alpha, down_input_scale)


@gate_up_swiglu_nvfp4.register_fake
def _gate_up_swiglu_nvfp4_fake(
    data, scales, paired_weight, paired_weight_scale, weight, weight_scale, alpha, down_input_scale
):
    rows = data.shape[0]
    inter = weight.shape[0] // 2
    return (
        data.new_empty((rows, inter // 2), dtype=torch.uint8),
        data.new_empty((_pad128(rows) * _pad4(inter // _SF_VEC),), dtype=torch.uint8),
    )

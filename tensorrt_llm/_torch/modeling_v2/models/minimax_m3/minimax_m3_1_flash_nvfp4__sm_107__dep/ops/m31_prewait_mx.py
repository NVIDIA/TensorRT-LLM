# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""An MXFP8 x MXFP8 -> bf16 GEMM of up to 32 rows at FlashInfer's low-M configuration on TRT-LLM's SM100 persistent
block-scaled dense kernel (the DEP target's fork, ``kernels/dense_blockscaled_gemm_persistent_pdl.py``), with the
weight of the first ring stages loaded before the kernel waits on the previous kernel. Shared by the MiniMax-M3.1
targets; each keeps its own shape table and switch.

Up to 32 rows FlashInfer's CuTe DSL MXFP8 GEMM (its untuned default) runs this kernel family at: swap-AB (the weight on
the MMA's M axis), MMA tile 128 x ``tile_n(m)``, cluster 1 x 1, no prefetch, split-K 1, launched as a programmatic
dependent, every warp waiting before its first load. ``run`` launches the same configuration with ``pdl_prestage``:
the TMA warp loads the weight and its scales of the first ``DEFAULT_STAGES`` ring stages, waits, then loads the
activation. Same MMA
instruction (K 32 for 8-bit operands), same K order into one FP32 accumulator, same epilogue (alpha one): the output
is FlashInfer's bit for bit. With ``pdl_early_release`` the TMA warp also releases the kernel's programmatic
dependents right after that wait instead of at the kernel's exit (the outputs are the same; the caller guarantees its
dependent reads nothing this GEMM or a kernel beside it writes before the dependent's own wait).

Each (tile, prestage, PDL) compiles on its first eager call (a warmup, before capture). An [N, K] whose first call
fails is declined for the process, with a warning, and ``run`` returns None for it from then on; operands outside the
configuration (``decline_reason``) return None without declining the shape. The GEMM is the verified op
:class:`M31PrewaitMxGemm`; ``run`` is the targets' adapter. The SwiGLU + MXFP8 epilogue form (``run_swiglu``) is
verified at layer level against the stock dense layer (``test_modeling_v2_m31_dep_dense_swiglu_epi_gpu.py``).
"""

from __future__ import annotations

from typing import Optional

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm.logger import logger

#: FlashInfer's low-M CuTe DSL configuration covers up to this many rows.
MAX_ROWS = 32
#: Every ring stage (the kernel loads min(pdl_prestage, its stage count)).
ALL_STAGES = 64
#: ``run``'s default pdl_prestage. Depth MB (producers PDL-chained, us a call x 60 layers, qkv + o_proj at 8 / 16 rows):
#: 2 / 4 / 6 / every stage -49 / -76 / -114 / -118 us behind early-release producers, but every stage loses where the
#: wait returns late (o_proj behind a late-release producer +18 us, GEMM after GEMM +25 us, a multi-wave producer -29
#: vs -67 us at 6), so 6 keeps the head start without the deep ring's cost.
DEFAULT_STAGES = 6
_SF_VEC = 32
_K_BLOCK = 128

_COMPILED: dict = {}
_DECLINED: set = set()
_LOGGED: set = set()


def tile_n(m: int) -> int:
    """The MMA tile N FlashInfer's CuTe DSL MXFP8 GEMM picks for ``m`` rows (``m`` <= MAX_ROWS)."""
    return 8 if m <= 8 else 16 if m <= 16 else 32


def declined(n: int, k: int) -> bool:
    """Whether an [N, K] failed its first call in this process."""
    return (n, k) in _DECLINED


def _pad(x: int, to: int) -> int:
    return (x + to - 1) // to * to


def decline_reason(
    act_e4m3: torch.Tensor,
    act_sf: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
) -> Optional[str]:
    """Why ``run`` does not take these operands, or None."""
    if act_e4m3.dim() != 2 or weight.dim() != 2:
        return "operands are not 2-D"
    m, k = int(act_e4m3.shape[0]), int(act_e4m3.shape[1])
    n = int(weight.shape[0])
    if not 1 <= m <= MAX_ROWS:
        return f"{m} rows outside 1..{MAX_ROWS}"
    if act_e4m3.dtype != torch.float8_e4m3fn or weight.dtype != torch.float8_e4m3fn:
        return "operands are not FP8 E4M3"
    if int(weight.shape[1]) != k or k % _K_BLOCK or n % 128:
        return f"[{n}, {k}] is not a multiple of the 128 x {_K_BLOCK} tile"
    if not (
        act_e4m3.is_contiguous()
        and weight.is_contiguous()
        and act_sf.is_contiguous()
        and weight_scale.is_contiguous()
    ):
        return "an operand is not contiguous"
    if act_sf.element_size() != 1 or weight_scale.element_size() != 1:
        return "scales are not one byte each"
    sf_k = k // _SF_VEC
    if act_sf.numel() < _pad(m, 128) * sf_k or weight_scale.numel() < n * sf_k:
        return "scales smaller than the 128 x 4 swizzled layout"
    return None


def _compile(tn: int, prestage: int, use_pdl: bool, early_release: bool, operands):
    import cutlass
    import cutlass.cute as cute

    from tensorrt_llm._torch.kernels.blackwell.utils import make_ptr

    from ..kernels.dense_blockscaled_gemm_persistent_pdl import (
        Sm100BlockScaledPersistentDenseGemmKernel,
    )

    act, act_sf, weight, weight_scale, out, alpha = operands
    m, k, n = int(act.shape[0]), int(act.shape[1]), int(weight.shape[0])

    def ptr(t, dtype):
        return make_ptr(dtype, t.data_ptr(), cute.AddressSpace.gmem, assumed_align=16)

    gemm = Sm100BlockScaledPersistentDenseGemmKernel(
        _SF_VEC,
        (128, tn),
        (1, 1),
        use_prefetch=False,
        pdl_prestage=prestage,
        use_pdl=use_pdl,
        pdl_early_release=early_release,
    )
    max_active_clusters = cutlass.utils.HardwareInfo().get_max_active_clusters(1)
    return cute.compile(
        gemm.wrapper,
        n,
        m,
        k,
        _pad(n, 128) // 128,
        _pad(m, 128) // 128,
        k // _K_BLOCK,
        1,
        ptr(weight, cutlass.Float8E4M3FN),
        ptr(act, cutlass.Float8E4M3FN),
        ptr(weight_scale, cutlass.Float8E8M0FNU),
        ptr(act_sf, cutlass.Float8E8M0FNU),
        ptr(out, cutlass.BFloat16),
        cute.runtime.from_dlpack(alpha),
        max_active_clusters,
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        True,
        options="--opt-level 2 --enable-tvm-ffi",
    )


def _key(m: int, pdl_prestage: int, use_pdl: bool, pdl_early_release: bool) -> tuple:
    early = bool(pdl_early_release) and int(pdl_prestage) > 0 and bool(use_pdl)
    return (tile_n(m), int(pdl_prestage), bool(use_pdl), early)


class M31PrewaitMxGemm(OpWrapper):
    """``act @ weight^T`` in BF16 for MXFP8 operands (E4M3, 128x4-swizzled UE8M0 scales) of up to ``MAX_ROWS`` rows at
    FlashInfer's low-M CuTe DSL configuration, with ``pdl_prestage`` weight ring stages loaded before the PDL wait
    (``use_pdl``) and, with ``pdl_early_release``, the dependents released right after that wait. Bit for bit
    FlashInfer's CuTe DSL MXFP8 GEMM. Raises on operands it does not take; compiles each (tile, prestage, PDL, early)
    on its first eager call (before capture)."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103, Arch.SM_107})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="DEP qkv [9856, 6144] at 8 rows, 6 prestaged stages", spec=dict(m=8, n=9856, k=6144)
        ),
        Cell(
            why="DEP o_proj [6144, 8192] at 32 rows (the top of the band), every stage prestaged",
            spec=dict(m=32, n=6144, k=8192, pdl_prestage=ALL_STAGES),
        ),
        Cell(
            why="16 rows, prestage with early release of the dependents",
            spec=dict(m=16, n=6144, k=8192, pdl_early_release=True),
        ),
        Cell(
            why="no prestage (FlashInfer's own launch form)",
            spec=dict(m=24, n=9856, k=6144, pdl_prestage=0),
        ),
    )
    note = """
    Bit for bit FlashInfer's CuTe DSL MXFP8 GEMM (same MMA, same K order, one FP32 accumulator); `reference` is the
    fp64 product of the dequantized operands, and the test also compares with the served GEMM exactly.
    """

    def __call__(
        self,
        act_e4m3,
        act_sf,
        weight,
        weight_scale,
        pdl_prestage=DEFAULT_STAGES,
        use_pdl=True,
        pdl_early_release=False,
    ):
        m, (n, k) = int(act_e4m3.shape[0]), (int(weight.shape[0]), int(weight.shape[1]))
        key = _key(m, pdl_prestage, use_pdl, pdl_early_release)
        from tensorrt_llm._torch.custom_ops.cute_dsl_custom_ops import _get_mxfp8_gemm_alpha

        alpha = _get_mxfp8_gemm_alpha(act_e4m3.device)
        out = torch.empty((m, n), dtype=torch.bfloat16, device=act_e4m3.device)
        compiled = _COMPILED.get(key)
        if compiled is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(f"{key} is not compiled; run it once before capture")
            compiled = _compile(*key, (act_e4m3, act_sf, weight, weight_scale, out, alpha))
            _COMPILED[key] = compiled
        compiled(
            n,
            m,
            k,
            _pad(n, 128) // 128,
            _pad(m, 128) // 128,
            k // _K_BLOCK,
            weight.data_ptr(),
            act_e4m3.data_ptr(),
            weight_scale.data_ptr(),
            act_sf.data_ptr(),
            out.data_ptr(),
            alpha,
        )
        return out

    def reference(
        self,
        act_e4m3,
        act_sf,
        weight,
        weight_scale,
        pdl_prestage=DEFAULT_STAGES,
        use_pdl=True,
        pdl_early_release=False,
    ):
        """The fp64 product of the dequantized operands; the launch arguments are ignored."""
        from ...router_fold import mxfp8_weight_fp64

        m = int(act_e4m3.shape[0])
        return mxfp8_weight_fp64(act_e4m3, act_sf)[:m] @ mxfp8_weight_fp64(weight, weight_scale).t()


m31_prewait_mx_gemm = M31PrewaitMxGemm()


def run(
    act_e4m3: torch.Tensor,
    act_sf: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    tag: str,
    pdl_prestage: int = DEFAULT_STAGES,
    use_pdl: bool = True,
    pdl_early_release: bool = False,
) -> Optional[torch.Tensor]:
    """[m, k] x [n, k]^T in bf16, or None (operands it does not take, or the shape declined).

    ``pdl_prestage``: weight stages loaded before the kernel waits on the previous kernel (needs ``use_pdl``; 0 is
    FlashInfer's launch form). ``use_pdl``: launch as a programmatic dependent of the previous kernel on the stream.
    ``pdl_early_release`` (with ``pdl_prestage`` > 0): release the programmatic dependents right after the kernel's own
    wait instead of at its exit; the caller guarantees its dependent reads nothing written by this GEMM or by a kernel
    beside it before that dependent's own wait.
    ``tag`` prefixes the one taken line per (m, n, k, form) and the decline warning, e.g.
    ``[M3.1 DEP] DEP_LOWM_PREWAIT16``."""
    m, (n, k) = int(act_e4m3.shape[0]), (int(weight.shape[0]), int(weight.shape[1]))
    if (n, k) in _DECLINED:
        return None
    reason = decline_reason(act_e4m3, act_sf, weight, weight_scale)
    if reason is not None:
        if ("skip", m, n, k) not in _LOGGED:
            _LOGGED.add(("skip", m, n, k))
            logger.info(f"{tag} not taken at {m} rows on [{n}, {k}]: {reason}")
        return None
    capturing = torch.cuda.is_current_stream_capturing()
    key = _key(m, pdl_prestage, use_pdl, pdl_early_release)
    try:
        out = m31_prewait_mx_gemm(
            act_e4m3, act_sf, weight, weight_scale, pdl_prestage, use_pdl, pdl_early_release
        )
    except Exception as err:  # noqa: BLE001 - a shape the kernel cannot run keeps the caller's path
        if capturing:
            raise
        _DECLINED.add((n, k))
        logger.warning(f"{tag} declined [{n}, {k}]: {type(err).__name__}: {err}")
        return None
    if (m, n, k, key) not in _LOGGED:
        _LOGGED.add((m, n, k, key))
        logger.info(
            f"{tag} taken: [{m}, {k}] x [{n}, {k}]^T, tile 128 x {key[0]}, "
            + (
                f"{key[1]} weight stages before the PDL wait"
                + (", dependents released after the wait" if key[3] else "")
                if key[1]
                else f"PDL {key[2]}, no prestage"
            )
        )
    return out


_COMPILED_SWIGLU: dict = {}
#: ``run_swiglu``'s warps that read the epilogue's BF16 stage per row count (4: the TMEM-draining epilogue warps; 8:
#: four more). Dense chain MB (three dense layers, SwiGLU-OAI constants, us a layer vs the served pair, 2 seeds):
#: 4 warps -1.61 / -1.44 at 8 rows, -1.32 / -1.27 at 16, -1.07 / -1.58 at 24, -1.10 / -2.26 at 32; 8 warps
#: -1.63 / -1.14, -1.23 / -1.07, -1.20 / -2.22, -1.25 / -2.34.
SWIGLU_FOUR_WARP_ROWS = 16


def swiglu_transform_warps(m: int) -> int:
    """The row-transform warps ``run_swiglu`` uses at ``m`` rows."""
    return 4 if m <= SWIGLU_FOUR_WARP_ROWS else 8


def _compile_swiglu(
    tile, prestage: int, use_pdl: bool, constants, warps: int, operands, row_rstd=None
):
    import cutlass
    import cutlass.cute as cute

    from tensorrt_llm._torch.kernels.blackwell.utils import make_ptr

    from ..kernels.dense_blockscaled_gemm_persistent_pdl import (
        Sm100BlockScaledPersistentDenseGemmKernel,
    )

    act, act_sf, weight, weight_scale, h, q, sf, alpha, partials = operands
    m, k, n = int(act.shape[0]), int(act.shape[1]), int(weight.shape[0])

    def ptr(t, dtype):
        return make_ptr(dtype, t.data_ptr(), cute.AddressSpace.gmem, assumed_align=16)

    extra = {} if row_rstd is None else {"swiglu_row_rstd": row_rstd}
    gemm = Sm100BlockScaledPersistentDenseGemmKernel(
        _SF_VEC,
        tile[0],
        tile[1],
        use_prefetch=False,
        pdl_prestage=prestage,
        use_pdl=use_pdl,
        swiglu_fusion=True,
        indexer_transform_warps=warps,
        swiglu_alpha=constants[0],
        swiglu_beta=constants[1],
        swiglu_limit=constants[2],
        **extra,
    )
    max_active_clusters = cutlass.utils.HardwareInfo().get_max_active_clusters(
        tile[1][0] * tile[1][1]
    )
    tail = () if row_rstd is None else (ptr(partials, cutlass.Float32),)
    return cute.compile(
        gemm.wrapper_swiglu_mxfp8_swap_ab
        if row_rstd is None
        else gemm.wrapper_swiglu_rstd_mxfp8_swap_ab,
        n,
        m,
        k,
        _pad(n, 128) // 128,
        _pad(m, 128) // 128,
        k // _K_BLOCK,
        int(sf.numel()),
        1,
        ptr(weight, cutlass.Float8E4M3FN),
        ptr(act, cutlass.Float8E4M3FN),
        ptr(weight_scale, cutlass.Float8E8M0FNU),
        ptr(act_sf, cutlass.Float8E8M0FNU),
        ptr(h, cutlass.Uint64),
        ptr(q, cutlass.Uint64),
        ptr(sf, cutlass.Uint8),
        *tail,
        cute.runtime.from_dlpack(alpha),
        max_active_clusters,
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--opt-level 2 --enable-tvm-ffi",
    )


def swiglu_decline_reason(
    act_e4m3: torch.Tensor,
    act_sf: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    h: torch.Tensor,
    q: torch.Tensor,
    sf: torch.Tensor,
    max_rows: int = MAX_ROWS,
) -> Optional[str]:
    """Why ``run_swiglu`` does not take these operands (up to ``max_rows`` rows), or None."""
    m = int(act_e4m3.shape[0]) if act_e4m3.dim() == 2 else 0
    if not 1 <= m <= max_rows:
        return f"{m} rows outside 1..{max_rows}"
    # decline_reason's own row bound is the 128-row tile's: check the operands at a row count it takes
    reason = decline_reason(act_e4m3[: min(m, MAX_ROWS)], act_sf, weight, weight_scale)
    if reason is not None:
        return reason
    n = int(weight.shape[0])
    if act_sf.numel() < _pad(m, 128) * (int(act_e4m3.shape[1]) // _SF_VEC):
        return "activation scales smaller than the 128 x 4 swizzled layout"
    if n % 256:
        return f"gate | up width {n} is not a multiple of 256"
    width = n // 2
    if h.dtype != torch.bfloat16 or tuple(h.shape) != (m, width) or not h.is_contiguous():
        return f"h is not a contiguous bf16 [{m}, {width}]"
    if q.dtype != torch.float8_e4m3fn or tuple(q.shape) != (m, width) or not q.is_contiguous():
        return f"q is not a contiguous E4M3 [{m}, {width}]"
    need = _pad(m, 128) * (width // 32)
    if sf.dtype != torch.uint8 or not sf.is_contiguous() or sf.numel() < need:
        return f"sf is not contiguous uint8 of at least {need} bytes"
    if any(t.data_ptr() % 16 for t in (h, q, sf)):
        return "an output is not 16-byte aligned"
    return None


def run_swiglu(
    act_e4m3: torch.Tensor,
    act_sf: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    h: torch.Tensor,
    q: torch.Tensor,
    sf: torch.Tensor,
    alpha: float,
    beta: float,
    limit: Optional[float],
    tag: str,
    pdl_prestage: int = DEFAULT_STAGES,
    use_pdl: bool = True,
    transform_warps: Optional[int] = None,
    tile: Optional[tuple] = None,
    row_rstd: Optional[tuple] = None,
) -> bool:
    """The gated MLP's gate_up GEMM with its SwiGLU in the epilogue: ``weight`` is the gate | up weight [2 I, k] with
    its rows (and its scales' rows) interleaved in blocks of 64 (``interleave_gate_up``); writes h = SwiGLU of the
    plain GEMM's output into ``h`` [m, I] (bf16) and its MXFP8 rows into ``q`` / ``sf`` (the swizzled scales, the
    rows that pad m to a multiple of 128 zeroed), bit for bit ``swiglu_mxfp8`` on ``run``'s output of the
    uninterleaved weight. Returns False (nothing written) for operands it does not take or a declined shape.

    ``row_rstd`` = (partials, eps): the rows are an RMSNorm's without its row scale (an NORM_FOLD producer's,
    ``kernels/lowm_mx_gemm.run_fold``); each token's gate and up values are scaled by rsqrt(sum_j partials[t, j] / k +
    eps) before the SwiGLU (partials FP32 [m, k / 128], k / 128 a multiple of 8). Not bitwise the normalized
    rows' GEMM (one MXFP8 rounding of other values)."""
    m, (n, k) = int(act_e4m3.shape[0]), (int(weight.shape[0]), int(weight.shape[1]))
    if ("swiglu", n, k) in _DECLINED:
        return False
    partials, rstd_key = None, None
    if row_rstd is not None:
        partials, eps = row_rstd
        parts = k // 128
        if (
            partials.dtype != torch.float32
            or tuple(partials.shape) != (m, parts)
            or not partials.is_contiguous()
            or partials.data_ptr() % 16
            or parts % 8
        ):
            return False
        rstd_key = (parts, float(eps))
    tile = ((128, tile_n(m)), (1, 1)) if tile is None else (tuple(tile[0]), tuple(tile[1]))
    reason = swiglu_decline_reason(
        act_e4m3,
        act_sf,
        weight,
        weight_scale,
        h,
        q,
        sf,
        MAX_ROWS if tile[0][0] == 128 else tile[0][1],
    )
    if reason is not None:
        if ("skip-swiglu", m, n, k) not in _LOGGED:
            _LOGGED.add(("skip-swiglu", m, n, k))
            logger.info(f"{tag} not taken at {m} rows on [{n}, {k}]: {reason}")
        return False
    capturing = torch.cuda.is_current_stream_capturing()
    constants = (float(alpha), float(beta), None if limit is None else float(limit))
    warps = swiglu_transform_warps(m) if transform_warps is None else int(transform_warps)
    key = (tile, int(pdl_prestage) if use_pdl else 0, bool(use_pdl), constants, warps, rstd_key)
    try:
        from tensorrt_llm._torch.custom_ops.cute_dsl_custom_ops import _get_mxfp8_gemm_alpha

        gemm_alpha = _get_mxfp8_gemm_alpha(act_e4m3.device)
        compiled = _COMPILED_SWIGLU.get(key)
        if compiled is None:
            if capturing:
                raise RuntimeError(f"{key} is not compiled; run it once before capture")
            compiled = _compile_swiglu(
                key[0],
                key[1],
                key[2],
                constants,
                key[4],
                (act_e4m3, act_sf, weight, weight_scale, h, q, sf, gemm_alpha, partials),
                rstd_key,
            )
            _COMPILED_SWIGLU[key] = compiled
        compiled(
            n,
            m,
            k,
            _pad(n, 128) // 128,
            _pad(m, 128) // 128,
            k // _K_BLOCK,
            int(sf.numel()),
            weight.data_ptr(),
            act_e4m3.data_ptr(),
            weight_scale.data_ptr(),
            act_sf.data_ptr(),
            h.data_ptr(),
            q.data_ptr(),
            sf.data_ptr(),
            *(() if partials is None else (partials.data_ptr(),)),
            gemm_alpha,
        )
    except Exception as err:  # noqa: BLE001 - a shape the kernel cannot run keeps the caller's path
        if capturing:
            raise
        _DECLINED.add(("swiglu", n, k))
        logger.warning(f"{tag} declined [{n}, {k}]: {type(err).__name__}: {err}")
        return False
    if ("swiglu", m, n, k, key) not in _LOGGED:
        _LOGGED.add(("swiglu", m, n, k, key))
        logger.info(
            f"{tag} taken: [{m}, {k}] x [{n}, {k}]^T with the SwiGLU + MXFP8 epilogue, MMA tile {key[0][0]} on a "
            f"{key[0][1]} cluster, "
            f"{key[1]} weight stages before the PDL wait"
        )
    return True


#: Rows of one gate (or up) block of ``interleave_gate_up``: half the kernel's 128-row weight tile.
GATE_UP_BLOCK = 64


def _sf_rows(sf: torch.Tensor, n: int, sf_k: int) -> torch.Tensor:
    """The swizzled 128x4 scales of an [n, 32 sf_k] weight as a row-major [n, sf_k] copy."""
    return (
        sf.reshape(n // 128, sf_k // 4, 32, 4, 4)
        .permute(0, 3, 2, 1, 4)
        .reshape(n, sf_k)
        .contiguous()
    )


def _sf_swizzle(rows: torch.Tensor) -> torch.Tensor:
    """The inverse of ``_sf_rows`` (flat)."""
    n, sf_k = rows.shape
    return (
        rows.reshape(n // 128, 4, 32, sf_k // 4, 4).permute(0, 3, 2, 1, 4).reshape(-1).contiguous()
    )


def gate_up_permutation(n: int, device) -> torch.Tensor:
    """Row index map of ``interleave_gate_up``: interleaved row r holds the gate | up row ``perm[r]``."""
    width = n // 2
    r = torch.arange(n, device=device)
    block, offset = r // (2 * GATE_UP_BLOCK), r % (2 * GATE_UP_BLOCK)
    return torch.where(
        offset < GATE_UP_BLOCK,
        block * GATE_UP_BLOCK + offset,
        width + block * GATE_UP_BLOCK + offset - GATE_UP_BLOCK,
    )


def interleave_gate_up(weight: torch.Tensor, weight_scale: torch.Tensor) -> None:
    """Reorder, in place, a gate | up MXFP8 weight [2 I, k] (gate rows first) and its swizzled scales so that rows
    128 t .. 128 t + 63 are gate rows 64 t .. 64 t + 63 and the next 64 their up partners (``run_swiglu``'s
    layout). A pure row permutation of both: every output column of the GEMM keeps its bits, at a new place
    (``gate_up_permutation``)."""
    n, k = int(weight.shape[0]), int(weight.shape[1])
    if n % 256 or k % _K_BLOCK:
        raise ValueError(f"[{n}, {k}] is not a gate | up weight of 128-row tiles")
    perm = gate_up_permutation(n, weight.device)
    sf_k = k // _SF_VEC
    if weight_scale.numel() != n * sf_k:
        raise ValueError(f"weight scales hold {weight_scale.numel()} bytes, not {n * sf_k}")
    rows = weight.view(torch.uint8)
    rows.copy_(rows[perm])
    flat = weight_scale.view(torch.uint8).reshape(-1)
    flat.copy_(_sf_swizzle(_sf_rows(flat, n, sf_k)[perm]))

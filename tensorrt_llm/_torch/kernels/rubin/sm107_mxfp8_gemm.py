# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM107 (Rubin) persistent K64 MXFP8 dense GEMM for the DeepSeek-V4.1 attention projections at the row bands below:
the K32 GEMMs' E4M3 products, FP32 accumulation and BF16 rounding, with only the MMA K step changed (same bits)."""

import functools
from typing import Optional, Tuple

import torch

from tensorrt_llm._torch.kernels.blackwell.utils import TRTLLM_ENABLE_PDL
from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.logger import logger

_COMPILED: dict = {}
_UNIT_ALPHA: dict = {}

# A tactic: (mma_tiler, mma_inst, cluster, swap_ab, raster, swizzle, use_clc, preload_k[, early_trigger]).
_T_SWAP_64 = ((256, 64, 128), (256, 64, 64), (2, 1), True, "m", 1, False, 1)
_T_SWAP_64_CLC = ((256, 64, 128), (256, 64, 64), (2, 1), True, "m", 1, True, 1)
_T_SWAP_128 = ((256, 128, 128), (256, 128, 64), (2, 1), True, "m", 1, False, 1)
_T_SWAP_192 = ((256, 192, 128), (256, 192, 64), (2, 1), True, "m", 1, False, 1)
_T_SWAP_192_CLC = ((256, 192, 128), (256, 192, 64), (2, 1), True, "m", 1, True, 1)
_T_SWAP_256 = ((256, 256, 128), (256, 256, 64), (2, 1), True, "m", 1, False, 1)
_T_256_M_CLC = ((256, 256, 128), (256, 256, 64), (2, 1), False, "m", 1, True, 1)
_T_256_N_CLC = ((256, 256, 128), (256, 256, 64), (2, 1), False, "n", 1, True, 1)
_T_512_N_CLC_PK2 = ((512, 256, 128), (256, 256, 64), (2, 1), False, "n", 1, True, 2)
_T_M128 = ((256, 128, 128), (256, 128, 64), (2, 1), False, "m", 1, False, 1)
_T_S512X192_C4 = ((512, 192, 128), (256, 192, 64), (4, 1), True, "m", 1, False, 1)
_T_64_M_C4 = ((256, 64, 128), (256, 64, 64), (4, 1), False, "m", 1, False, 1)

_OB_NK = (5120, 8192)
_QKVA_NK = (1792, 5120)
_QB_NK = (32768, 1280)

# Decode steps, (n, k) -> ((lo, hi, tactic), ...): O-B bands fill one wave of clusters; q_a | kv bands by scheduler and
# tile; the 64-head q_b of eager decode steps (graph steps run the FP8 query GEMM) at 257..1023 rows.
_DECODE_TACTICS = {
    _OB_NK: (
        (257, 320, _T_SWAP_64),
        (321, 640, _T_SWAP_128),
        (641, 960, _T_SWAP_192),
        (961, 1023, _T_SWAP_256),
    ),
    _QKVA_NK: (
        (17, 128, _T_SWAP_64_CLC),
        (257, 320, _T_SWAP_64),
        (321, 512, _T_SWAP_64_CLC),
        (513, 1023, _T_SWAP_128),
    ),
    _QB_NK: (
        (257, 384, _T_SWAP_192_CLC),
        (385, 1023, _T_256_M_CLC),
    ),
}
# The context decoder half (eager steps of 1024..8192 rows per rank): tile counts that fill whole waves.
_CTX_DEC_MIN_ROWS = 1024
_CTX_DEC_TACTICS = {
    _OB_NK: (
        (1024, 1280, _T_SWAP_256),
        (1281, 1400, _T_S512X192_C4),
        (1729, 2560, ((256, 256, 128), (256, 256, 64), (2, 1), False, "m", 1, True, 1)),
        (2561, 2880, _T_SWAP_192_CLC),
        (
            2881,
            6144,
            ((256, 256, 128), (256, 256, 64), (2, 1), False, "m", 1, True, 1),
        ),  # then the context band
    ),
    _QKVA_NK: (
        (1024, 1792, _T_M128),
        (1793, 2047, _T_256_N_CLC),
        (2048, 2880, _T_SWAP_192),
        (2881, 3456, _T_256_N_CLC),
        (3841, 4416, ((512, 192, 128), (256, 192, 64), (4, 1), True, "m", 1, False, 1)),
        (4417, 8191, ((256, 192, 128), (256, 192, 64), (2, 1), True, "m", 1, True, 1)),
    ),
}

# Weight preload under PDL for decode steps: stages of the static weight boxes issued before griddepcontrol.wait.
_PRELOAD_MAX_ROWS = 1023
_PRELOAD_K = 4
_PRELOAD_K_SMALL = (
    16  # up to `_PRELOAD_SMALL_MAX_ROWS` rows (clamped by the kernel to its A/B ring)
)
_PRELOAD_SMALL_MAX_ROWS = 256
# Decode steps up to this many rows launch their dependents after their TMA warp's last load.
_EARLY_TRIGGER_MAX_ROWS = 448
_OB_EARLY_TRIGGER_MAX_ROWS = (
    320  # O-B's (256, 128) tile from 321 rows runs slower with the early launch
)


def _context_tactic(m: int, n: int, k: int) -> Optional[Tuple]:
    """The context-chunk row bands."""
    if (n, k) == _OB_NK:
        if m >= 12288:
            return _T_512_N_CLC_PK2  # bit-identical to the (256, 256) tile
        if m >= 6145:
            return _T_256_N_CLC
        if 1401 <= m <= 1728:
            return _T_S512X192_C4
        if 128 <= m <= 256:
            return _T_SWAP_64
        return None
    if (n, k) == _QKVA_NK:
        if m >= 26624:
            return _T_512_N_CLC_PK2
        if m >= 8192:
            return _T_256_N_CLC
        if 257 <= m <= 512:
            return _T_64_M_C4
        if 128 <= m <= 256:
            return _T_SWAP_64
        return None
    # the indexer's query projections: [M, 1280] x [4096, 1280]^T and [M, 1536] x [1280, 1536]^T
    if (n, k) == (4096, 1280) and m >= 4096:
        return _T_256_N_CLC
    if (n, k) == (1280, 1536) and m >= 8192:
        return _T_256_N_CLC
    return None


def _band(table: dict, m: int, n: int, k: int) -> Optional[Tuple]:
    for lo, hi, tactic in table.get((n, k), ()):
        if lo <= m <= hi:
            return tactic
    return None


def _with_decode_forms(tactic: Optional[Tuple], m: int, n: int, k: int) -> Optional[Tuple]:
    """A decode-step tactic with its weight preload and early-trigger forms (both launch timing only)."""
    if tactic is None or m > _PRELOAD_MAX_ROWS or not TRTLLM_ENABLE_PDL:
        return tactic
    pk = _PRELOAD_K_SMALL if m <= _PRELOAD_SMALL_MAX_ROWS else _PRELOAD_K
    trigger_rows = _OB_EARLY_TRIGGER_MAX_ROWS if (n, k) == _OB_NK else _EARLY_TRIGGER_MAX_ROWS
    return tactic[:7] + (max(int(tactic[7]), pk), m <= trigger_rows)


@functools.lru_cache(maxsize=8192)
def select_tactic(m: int, n: int, k: int) -> Optional[Tuple]:
    """The tactic of an `m`-row step over an `[n, k]` weight, or None (another GEMM serves it)."""
    tactic = _band(_DECODE_TACTICS, m, n, k) if m <= _PRELOAD_MAX_ROWS else None
    if tactic is None and m >= _CTX_DEC_MIN_ROWS:
        tactic = _band(_CTX_DEC_TACTICS, m, n, k)
    if tactic is None:
        tactic = _context_tactic(m, n, k)
    return _with_decode_forms(tactic, m, n, k)


def _get_unit_alpha(device: torch.device) -> torch.Tensor:
    idx = device.index if device.index is not None else 0
    alpha = _UNIT_ALPHA.get(idx)
    if alpha is None:
        alpha = _UNIT_ALPHA[idx] = torch.ones(1, dtype=torch.float32, device=device)
    return alpha


def _compile(device: torch.device, tactic: Tuple):
    pdl_on = bool(TRTLLM_ENABLE_PDL)
    idx = device.index if device.index is not None else 0
    key = (idx, tactic, pdl_on)
    fn = _COMPILED.get(key)
    if fn is not None:
        return fn

    import cutlass
    import cutlass.cute as cute
    import cutlass.utils as utils

    from ..blackwell.utils import make_ptr
    from .dense_blockscaled_gemm_persistent import Sm107BlockScaledPersistentDenseGemmKernel

    tiler, inst, cluster, swap_ab, raster, swizzle, use_clc, pk = tactic[:8]
    early_trigger = bool(tactic[8]) if len(tactic) > 8 else False
    alpha = _get_unit_alpha(device)
    hw = utils.HardwareInfo()
    sched = utils.ClcDynamicPersistentTileScheduler if use_clc else None

    a0 = torch.empty((1024, 5120), dtype=torch.float8_e4m3fn, device=device)
    b0 = torch.empty((5120, 5120), dtype=torch.float8_e4m3fn, device=device)
    sa0 = torch.empty(1024 * 160, dtype=torch.uint8, device=device)
    sb0 = torch.empty(5120 * 160, dtype=torch.uint8, device=device)
    c0 = torch.empty((1024, 5120), dtype=torch.bfloat16, device=device)
    if swap_ab:
        c0 = c0.permute(1, 0)

    a_ptr = make_ptr(
        cutlass.Float8E4M3FN,
        b0.data_ptr() if swap_ab else a0.data_ptr(),
        cute.AddressSpace.gmem,
        assumed_align=16,
    )
    b_ptr = make_ptr(
        cutlass.Float8E4M3FN,
        a0.data_ptr() if swap_ab else b0.data_ptr(),
        cute.AddressSpace.gmem,
        assumed_align=16,
    )
    sa_ptr = make_ptr(
        cutlass.Float8E8M0FNU,
        sb0.data_ptr() if swap_ab else sa0.data_ptr(),
        cute.AddressSpace.gmem,
        assumed_align=16,
    )
    sb_ptr = make_ptr(
        cutlass.Float8E8M0FNU,
        sa0.data_ptr() if swap_ab else sb0.data_ptr(),
        cute.AddressSpace.gmem,
        assumed_align=16,
    )
    c_ptr = make_ptr(cutlass.BFloat16, c0.data_ptr(), cute.AddressSpace.gmem, assumed_align=16)

    gemm = Sm107BlockScaledPersistentDenseGemmKernel(
        32,
        inst,
        tiler,
        cluster,
        prefetch_dist=0,
        swizzle_size=swizzle,
        raster_order=raster,
        scheduler_type=sched,
        alpha_is_one=True,
        pdl_preload_operand=("a" if swap_ab else "b") if (pdl_on and pk > 0) else "none",
        pdl_preload_k=pk if pdl_on else 0,
        early_launch_dependents=pdl_on,
        early_trigger=early_trigger,
    )
    active = hw.get_max_active_clusters(cluster[0] * cluster[1])
    fn = cute.compile(
        gemm.wrapper,
        5120 if swap_ab else 1024,
        1024 if swap_ab else 5120,
        5120,
        40 if swap_ab else 8,
        8 if swap_ab else 40,
        40,
        1,
        a_ptr,
        b_ptr,
        sa_ptr,
        sb_ptr,
        c_ptr,
        cute.runtime.from_dlpack(alpha),
        0,
        active,
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        swap_ab,
        options="--opt-level 2 --enable-tvm-ffi",
    )
    _COMPILED[key] = fn
    return fn


def sm107_mxfp8_gemm(
    act: torch.Tensor,
    act_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    out: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    """`act @ weight.T` in BF16 on a band's tactic (E4M3 operands with swizzled UE8M0 scales, unit alpha), into `out`
    when given; None where no band covers the shape or, inside a capture, its tactic is not compiled yet."""
    if act.dim() != 2 or weight.dim() != 2:
        return None
    m, k = act.shape
    n = weight.shape[0]
    # the band lookup first: rows no band covers go back to the caller's GEMM without the checks below
    tactic = select_tactic(m, n, k) if weight.shape[1] == k else None
    if (
        tactic is None
        or get_sm_version() != 107
        or act.dtype != torch.float8_e4m3fn
        or weight.dtype != torch.float8_e4m3fn
        or not (
            act.is_contiguous()
            and weight.is_contiguous()
            and act_scale.is_contiguous()
            and weight_scale.is_contiguous()
        )
    ):
        return None
    if (
        k % 128 != 0
        or n % 128 != 0
        or act.data_ptr() % 16 != 0
        or weight.data_ptr() % 16 != 0
        or act_scale.data_ptr() % 16 != 0
        or weight_scale.data_ptr() % 16 != 0
    ):
        return None
    if out is not None and not (
        out.shape == (m, n)
        and out.dtype == torch.bfloat16
        and out.device == act.device
        and out.is_contiguous()
        and out.data_ptr() % 16 == 0
    ):
        return None
    dev = act.device
    idx = dev.index if dev.index is not None else 0
    if torch.cuda.is_current_stream_capturing() and (
        (idx, tactic, bool(TRTLLM_ENABLE_PDL)) not in _COMPILED or idx not in _UNIT_ALPHA
    ):
        return None
    fn = _compile(dev, tactic)
    alpha = _get_unit_alpha(dev)
    swap_ab = tactic[3]
    output = out if out is not None else torch.empty((m, n), dtype=torch.bfloat16, device=dev)
    km, kn = (n, m) if swap_ab else (m, n)
    ka, kb, ksa, ksb = (
        (weight, act, weight_scale, act_scale)
        if swap_ab
        else (act, weight, act_scale, weight_scale)
    )
    fn(
        km,
        kn,
        k,
        (km + 127) // 128,
        (kn + 127) // 128,
        (k // 32 + 3) // 4,
        ka.data_ptr(),
        kb.data_ptr(),
        ksa.data_ptr(),
        ksb.data_ptr(),
        output.data_ptr(),
        alpha,
        0,
    )
    return output


def _decode_and_decoder_tactics() -> set:
    """Every decode tactic (its preload / early-trigger forms at each band's first and last row and either side of the
    trigger bound) and every context decoder-half tactic."""
    out = set()
    for (n, k), bands in _DECODE_TACTICS.items():
        for lo, hi, tactic in bands:
            rows = {lo, hi} | {
                r for r in (_EARLY_TRIGGER_MAX_ROWS, _EARLY_TRIGGER_MAX_ROWS + 1) if lo <= r <= hi
            }
            out.update(_with_decode_forms(tactic, row, n, k) for row in rows)
    for bands in _CTX_DEC_TACTICS.values():
        out.update(tactic for _, _, tactic in bands)
    return out


@functools.lru_cache(maxsize=None)
def _note_bands() -> None:
    logger.info(
        "SM107 K64 MXFP8 projection GEMM bands: decode O-B "
        f"{[(lo, hi) for lo, hi, _ in _DECODE_TACTICS[_OB_NK]]}, q_a|kv "
        f"{[(lo, hi) for lo, hi, _ in _DECODE_TACTICS[_QKVA_NK]]}; context decoder half O-B "
        f"{[(lo, hi) for lo, hi, _ in _CTX_DEC_TACTICS[_OB_NK]]}, q_a|kv "
        f"{[(lo, hi) for lo, hi, _ in _CTX_DEC_TACTICS[_QKVA_NK]]}"
    )


def sm107_mxfp8_gemm_prewarm(device: torch.device) -> int:
    """Compile every decode-step and context decoder-half tactic once per process and device, outside any capture;
    returns the number compiled (0 off SM107)."""
    if get_sm_version() != 107 or torch.cuda.is_current_stream_capturing():
        return 0
    device = torch.device(device)
    tactics = _decode_and_decoder_tactics()
    for tactic in tactics:
        _compile(device, tactic)
    _get_unit_alpha(device)
    _note_bands()
    return len(tactics)

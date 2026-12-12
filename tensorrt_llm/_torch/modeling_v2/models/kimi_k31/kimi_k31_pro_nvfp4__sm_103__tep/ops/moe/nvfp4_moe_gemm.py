# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Kimi K3.1 Pro SM103 TEP routed experts on the CuTe DSL NVFP4 (A4W4) unpadded grouped GEMMs.

Implements FC1 + dequant + capped SiTU + NVFP4 group-16 requant + FC2 + dequant (+ fused FP32
last-arriver finalize directly into ``[M, hidden]`` BF16) on ``K31TepNvfp4RoutedExperts`` weights
in place, reading only the active ``inter_lean`` intermediate rows/columns without ``192 -> 256``
padding waste on ``TP16xEP1``. Controlled by ``TRTLLM_K31_NVFP4_LOWM_CUTE`` (default ``"1"``),
``TRTLLM_K31_NVFP4_FC1_SPLITK`` (default ``"1"``), and ``TRTLLM_K31_NVFP4_FUSED_FINALIZE``
(default ``"0"``).
"""

from __future__ import annotations

import os
import weakref
from typing import Dict, Optional, Sequence, Set, Tuple, Union

import torch

from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul
from tensorrt_llm._torch.moe.fused_moe.trtllm_gen.decode_front import prerouted_table_views

from ....ops.moe.rubin_moe_sort import rubin_moe_sort

#: Opt-out environment flag controlling the low-M CuTe DSL NVFP4 grouped GEMM in TEP routed experts.
ENV_NVFP4_LOWM_CUTE = "TRTLLM_K31_NVFP4_LOWM_CUTE"
#: Opt-out environment flag controlling fused FP32 last-arriver finalize inside the FC2 epilogue.
ENV_NVFP4_FUSED_FINALIZE = "TRTLLM_K31_NVFP4_FUSED_FINALIZE"
#: Opt-out environment flag controlling 2-way split-K on low-M ``inter_lean=192`` FC1.
ENV_NVFP4_FC1_SPLITK = "TRTLLM_K31_NVFP4_FC1_SPLITK"
#: Opt-out environment flag controlling dense 96 B/row ``dual_tma`` FC2 on ``inter_lean=192``.
ENV_NVFP4_DENSE_W2 = "TRTLLM_K31_NVFP4_DENSE_W2"
#: Opt-in row bound (unset: default) of eager CuTe DSL calls on the zero-padded TP16 layout; see
#: :func:`nvfp4_cute_decode_max_rows`.
ENV_NVFP4_CUTE_DECODE_MAX_ROWS = "TRTLLM_K31_NV_TEP_CUTE_DECODE_MAX_ROWS"
#: Opt-out environment flag controlling in-kernel next-layer L2 weight prefetch inside FC2's
#: weight producer warp (MiB to prefetch; 0 disables).
ENV_NVFP4_L2_PREFETCH_MB = "TRTLLM_K31_NVFP4_L2_PREFETCH_MB"
#: Default MiB of next-layer BF16 attention weights prefetched into L2 by FC2 (halved for 1-byte
#: MXFP8 weights).
_DEFAULT_L2_PREFETCH_MB = 8
#: Geometry limits for dense 96 B/row ``dual_tma`` FC2 weights.
DENSE_W2_INTER_LEAN = 192
DENSE_W2_ROW_BYTES = 96
DENSE_W2_MAX_N_TILE = 16
#: Default eager low-M token ceiling served by the 1-CTA NVFP4 CuTe DSL MoE path.
LOWM_MAX_ROWS = 128
#: CUDA-graph prefill token ceiling for zero-padded narrow-intermediate layouts (inter_lean < inter_padded).
CG_PREFILL_MAX_ROWS = 1024
#: Token capacity of the persistent self-rearming FC2 fused-finalize FP32 workspace.
FINALIZE_WS_MAX_ROWS = 64
#: Target ``inter_lean`` width and max ``n_tile`` for 2-way FC1 split-K wave-tail balancing.
FC1_SPLITK_INTER_LEAN = 192
FC1_SPLITK_MAX_N_TILE = 8
#: Tile capacity of the persistent self-rearming FC1 2-way split-K FP32 workspace.
FC1_SPLITK_WS_MAX_TILES = 1024
#: Rows up to which FC1 releases FC2 right after its grid dependency so FC2 prefetches weights.
EARLY_RELEASE_MAX_ROWS = 128
#: Kimi K3.1 routed-expert geometry constants.
NUM_EXPERTS = 896
TOP_K = 16
HIDDEN = 3584
SF_VEC = 16
MMA_M = 128
KBLK_FC1 = 256
KBLK_FC2 = 64
_FC1_SPLITK_EPI_WARPS = 4
#: Token tile widths (UMMA N) supported by :class:`Nvfp4MoeKernel`.
SUPPORTED_N_TILES = (8, 16, 32, 64)

_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
#: Stored row of a 32-row block <- logical row before TRTLLM-Gen shuffle.
_BLK32_SRC = tuple(4 * (r % 8) + r // 8 for r in range(32))

_COMPILED_SELF_SORT_KEYS: Set[Tuple[int, int, int, int, bool]] = set()
_COMPILED_FINALIZE_KEYS: Set[Tuple[int, int]] = set()
_FINALIZE_WORKSPACES: Dict[Tuple[int, int], Tuple[torch.Tensor, torch.Tensor]] = {}
_FC1_SPLITK_WORKSPACES: Dict[Tuple[int, int, int], Tuple[torch.Tensor, torch.Tensor]] = {}
_DENSE_FC2_BY_ID: Dict[int, Tuple[weakref.ref, torch.Tensor]] = {}

PreroutedTables = Union[torch.Tensor, Sequence[torch.Tensor]]


def nvfp4_cute_moe_enabled() -> bool:
    """Whether ``TRTLLM_K31_NVFP4_LOWM_CUTE`` enables the low-M CuTe DSL NVFP4 MoE GEMMs."""
    val = os.environ.get(ENV_NVFP4_LOWM_CUTE, "1").strip().lower()
    return val in ("1", "true", "yes", "on")


def nvfp4_fused_finalize_enabled() -> bool:
    """Whether ``TRTLLM_K31_NVFP4_FUSED_FINALIZE`` fuses finalize into the FC2 epilogue."""
    val = os.environ.get(ENV_NVFP4_FUSED_FINALIZE, "0").strip().lower()
    return val in ("1", "true", "yes", "on")


def nvfp4_fc1_splitk_enabled() -> bool:
    """Whether ``TRTLLM_K31_NVFP4_FC1_SPLITK`` enables 2-way split-K on low-M inter=192 FC1."""
    val = os.environ.get(ENV_NVFP4_FC1_SPLITK, "0").strip().lower()
    return val in ("1", "true", "yes", "on")


def nvfp4_dense_w2_enabled() -> bool:
    """Whether ``TRTLLM_K31_NVFP4_DENSE_W2`` enables dense 96 B/row ``dual_tma`` FC2."""
    val = os.environ.get(ENV_NVFP4_DENSE_W2, "1").strip().lower()
    return val not in ("0", "", "false", "no", "off")


def nvfp4_l2_prefetch_mb() -> int:
    """MiB of next-layer attention weights to prefetch into L2 from FC2's weight producer warp
    (``TRTLLM_K31_NVFP4_L2_PREFETCH_MB``, 0 disables)."""
    raw = os.environ.get(ENV_NVFP4_L2_PREFETCH_MB, str(_DEFAULT_L2_PREFETCH_MB)).strip()
    if not raw:
        return 0
    try:
        return max(0, int(raw))
    except ValueError:
        return 0


def nvfp4_l2_prefetch_bytes() -> int:
    """Byte cap of next-layer attention weights to prefetch into L2 from FC2 (0 disables)."""
    return nvfp4_l2_prefetch_mb() * 1024 * 1024


def register_dense_fc2_weight(
    padded_fc2_weight: torch.Tensor, dense_fc2_weight: Optional[torch.Tensor]
) -> None:
    """Associate a padded ``[E, hidden, 128]`` FC2 weight with its dense ``[E, hidden, 96]`` copy."""
    key = id(padded_fc2_weight)
    if dense_fc2_weight is None:
        _DENSE_FC2_BY_ID.pop(key, None)
        return

    def _cleanup(_ref, _key: int = key) -> None:
        entry = _DENSE_FC2_BY_ID.get(_key)
        if entry is not None and entry[0] is _ref:
            _DENSE_FC2_BY_ID.pop(_key, None)

    ref = weakref.ref(padded_fc2_weight, _cleanup)
    _DENSE_FC2_BY_ID[key] = (ref, dense_fc2_weight)


def resolve_dense_fc2_weight(padded_fc2_weight: torch.Tensor) -> Optional[torch.Tensor]:
    """Return the registered dense ``[E, hidden, 96]`` copy for ``padded_fc2_weight``, or None."""
    if not nvfp4_dense_w2_enabled():
        return None
    entry = _DENSE_FC2_BY_ID.get(id(padded_fc2_weight))
    if entry is None:
        return None
    ref, dense = entry
    if ref() is not padded_fc2_weight:
        return None
    return dense


def has_registered_dense_fc2_weight(
    device: Optional[torch.device] = None,
    hidden: Optional[int] = None,
    inter_lean: int = DENSE_W2_INTER_LEAN,
) -> bool:
    """Whether any live dense ``[E, hidden, 96]`` FC2 copy is registered for this geometry."""
    if not nvfp4_dense_w2_enabled() or int(inter_lean) != DENSE_W2_INTER_LEAN:
        return False
    dev_idx = _device_index(device) if device is not None else None
    for ref, dense in list(_DENSE_FC2_BY_ID.values()):
        if ref() is None:
            continue
        if dev_idx is not None and _device_index(dense.device) != dev_idx:
            continue
        if hidden is not None and dense.shape[1] != int(hidden):
            continue
        if dense.dim() == 3 and dense.shape[2] == DENSE_W2_ROW_BYTES:
            return True
    return False


def fc1_split_k_for(inter_lean: int, hidden: int, n_tile: int) -> int:
    """Select the FC1 split-K factor (2 for low-M ``inter_lean=192`` when enabled, else 1)."""
    if (
        not nvfp4_fc1_splitk_enabled()
        or int(inter_lean) != FC1_SPLITK_INTER_LEAN
        or int(n_tile) > FC1_SPLITK_MAX_N_TILE
    ):
        return 1
    if int(hidden) < 2 * KBLK_FC1 or int(hidden) % KBLK_FC1 != 0:
        return 1
    kt = int(hidden) // KBLK_FC1
    return 2 if (kt >= 2 and kt % 2 == 0) else 1


def pick_n_tile(rows: int) -> int:
    """Choose the 1-CTA UMMA N token tile for ``rows`` tokens."""
    if rows < 16:
        return 8
    if rows <= 256:
        return 16
    if rows <= 1024:
        return 32
    return 64


def nvfp4_cute_decode_max_rows() -> Optional[int]:
    """``TRTLLM_K31_NV_TEP_CUTE_DECODE_MAX_ROWS`` (``LOWM_MAX_ROWS``..``CG_PREFILL_MAX_ROWS``), or None when unset.

    The decode CUDA-graph warmup runs eagerly (not under capture or a breakable CUDA graph), so at the zero-padded
    layouts' 129+-row decode graphs it took the eager ceiling (:data:`LOWM_MAX_ROWS`): the TRTLLM-Gen runner ran, the
    CuTe DSL kernels of those rows were never compiled, and the capture that follows (whose ceiling is
    :data:`CG_PREFILL_MAX_ROWS`) fell back to the TRTLLM-Gen runner as well. With the bound set, eager calls of those
    layouts up to it take the CuTe DSL experts too, so the warmup compiles what the capture then records.
    """
    raw = os.environ.get(ENV_NVFP4_CUTE_DECODE_MAX_ROWS, "").strip()
    if not raw:
        return None
    rows = int(raw)
    if not LOWM_MAX_ROWS <= rows <= CG_PREFILL_MAX_ROWS:
        raise ValueError(
            f"{ENV_NVFP4_CUTE_DECODE_MAX_ROWS}={raw!r}: expected {LOWM_MAX_ROWS}..{CG_PREFILL_MAX_ROWS} rows"
        )
    return rows


def nvfp4_cute_moe_max_rows(
    inter_lean: int,
    inter_padded: int,
    *,
    cuda_graph: bool = False,
) -> int:
    """Token ceiling served by ``Nvfp4MoeKernel`` for ``(inter_lean, inter_padded)``.

    Eager calls cap at :data:`LOWM_MAX_ROWS` to avoid host launch overhead on large prefills
    (zero-padded layouts: at :func:`nvfp4_cute_decode_max_rows` when it is set).
    Inside CUDA graph warmup or capture, zero-padded narrow-intermediate layouts
    (``inter_lean < inter_padded``) extend to :data:`CG_PREFILL_MAX_ROWS`.
    """
    if inter_lean < inter_padded:
        if cuda_graph:
            return CG_PREFILL_MAX_ROWS
        decode_rows = nvfp4_cute_decode_max_rows()
        if decode_rows is not None:
            return decode_rows
    return LOWM_MAX_ROWS


def _device_index(device: torch.device) -> int:
    if device.index is not None:
        return int(device.index)
    return int(torch.cuda.current_device()) if device.type == "cuda" else -1


def get_finalize_workspace(
    device: torch.device, hidden: int, rows: int = 1
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Return the zero-initialized, self-rearming ``(acc_f32, cnt)`` finalize workspace on
    ``device``, or ``None`` if ``rows`` exceeds capacity or capture prevents first allocation."""
    if rows > FINALIZE_WS_MAX_ROWS or hidden <= 0 or hidden % MMA_M != 0:
        return None
    key = (_device_index(device), int(hidden))
    ws = _FINALIZE_WORKSPACES.get(key)
    if ws is None:
        if device.type == "cuda" and torch.cuda.is_current_stream_capturing():
            return None
        acc_f32 = torch.zeros(
            (FINALIZE_WS_MAX_ROWS, int(hidden)), dtype=torch.float32, device=device
        )
        cnt = torch.zeros(
            (FINALIZE_WS_MAX_ROWS, int(hidden) // MMA_M), dtype=torch.int32, device=device
        )
        ws = (acc_f32, cnt)
        _FINALIZE_WORKSPACES[key] = ws
    return ws


def has_finalize_workspace(device: torch.device, hidden: int, rows: int = 1) -> bool:
    """Whether the persistent finalize workspace for ``(device, hidden)`` exists and fits ``rows``."""
    if rows > FINALIZE_WS_MAX_ROWS or hidden <= 0 or hidden % MMA_M != 0:
        return False
    return (_device_index(device), int(hidden)) in _FINALIZE_WORKSPACES


def get_fc1_splitk_workspace(
    device: torch.device, mt: int, n_tile: int, max_tiles: int = 1
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Return the zero-initialized, self-rearming ``(partial_f32, cnt)`` FC1 split-K workspace on
    ``device``, or ``None`` if capacity is exceeded or capture prevents first allocation."""
    if (
        max_tiles > FC1_SPLITK_WS_MAX_TILES
        or mt <= 0
        or n_tile <= 0
        or n_tile > FC1_SPLITK_MAX_N_TILE
    ):
        return None
    key = (_device_index(device), int(mt), int(n_tile))
    ws = _FC1_SPLITK_WORKSPACES.get(key)
    if ws is None:
        if device.type == "cuda" and torch.cuda.is_current_stream_capturing():
            return None
        partial_f32 = torch.zeros(
            (FC1_SPLITK_WS_MAX_TILES * int(mt), 2, int(n_tile), MMA_M),
            dtype=torch.float32,
            device=device,
        )
        cnt = torch.zeros(
            (FC1_SPLITK_WS_MAX_TILES * int(mt) * _FC1_SPLITK_EPI_WARPS,),
            dtype=torch.int32,
            device=device,
        )
        ws = (partial_f32, cnt)
        _FC1_SPLITK_WORKSPACES[key] = ws
    return ws


def has_fc1_splitk_workspace(
    device: torch.device, mt: int, n_tile: int, max_tiles: int = 1
) -> bool:
    """Whether the persistent FC1 split-K workspace for ``(device, mt, n_tile)`` exists and fits."""
    if (
        max_tiles > FC1_SPLITK_WS_MAX_TILES
        or mt <= 0
        or n_tile <= 0
        or n_tile > FC1_SPLITK_MAX_N_TILE
    ):
        return False
    return (_device_index(device), int(mt), int(n_tile)) in _FC1_SPLITK_WORKSPACES


def max_tiles_for(rows: int, local_num_experts: int, n_tile: int) -> int:
    """Upper bound on active tiles for ``rows`` tokens across ``local_num_experts``."""
    expanded = rows * TOP_K
    filled = min(NUM_EXPERTS, local_num_experts, expanded)
    return filled + (expanded - filled) // n_tile


def nvfp4_cute_moe_serves(
    rows: int,
    inter_lean: int,
    inter_padded: int,
    hidden: int,
    local_num_experts: int,
    *,
    n_tile: Optional[int] = None,
    max_rows: int = LOWM_MAX_ROWS,
    require_cutlass: bool = True,
) -> bool:
    """Whether the SM103 CuTe DSL NVFP4 grouped GEMM serves this problem geometry."""
    if require_cutlass and not IS_CUTLASS_DSL_AVAILABLE:
        return False
    if not (1 <= rows <= max_rows):
        return False
    if hidden <= 0 or hidden % MMA_M != 0:
        return False
    if inter_lean <= 0 or inter_padded < inter_lean:
        return False
    if inter_lean % KBLK_FC2 != 0 or inter_padded % KBLK_FC2 != 0:
        return False
    if not (1 <= local_num_experts <= NUM_EXPERTS):
        return False
    if n_tile is not None and n_tile not in SUPPORTED_N_TILES:
        return False
    return True


def _self_sort_key(
    rows: int, local_num_experts: int, n_tile: int
) -> Tuple[int, int, int, int, bool]:
    from ....kernels.moe.runner_sort import plan

    ctas, words, lcap, _, stage = plan(rows, local_num_experts, n_tile)
    fast = ctas == 1 and stage > 0 and n_tile >= 8
    return (ctas, words, lcap, stage, fast)


def _fc1_stage_limits(
    hidden: int, n_tile: int, rows: Optional[int], dense_streamk: bool
) -> tuple[int, ...]:
    """FC1 pipeline caps. A row-independent prewarm covers both dense TP16 verify tactics."""
    if dense_streamk and hidden == HIDDEN and n_tile == 16:
        if rows is None:
            return (16, 5)
        if rows in (18, 24, 30):
            return (5,)
    return (16,)


def is_nvfp4_cute_moe_compiled(
    inter_lean: int,
    inter_padded: int,
    hidden: int,
    n_tile: int,
    *,
    gate_cap: float = 4.0,
    linear_cap: float = 25.0,
    early_release: bool = True,
    rows: Optional[int] = None,
    local_num_experts: Optional[int] = None,
    finalize: bool = False,
    fuse_finalize: bool = False,
    device: Optional[torch.device] = None,
    finalize_rows: Optional[int] = None,
    dense_w2: Optional[bool] = None,
) -> bool:
    """Whether every CuTe DSL kernel needed for this call is already compiled (CUDA-graph safe)."""
    if not IS_CUTLASS_DSL_AVAILABLE:
        return False
    from ...kernels.moe.nvfp4_moe_gemm import (
        _effective_streamk_fc1,
        _grid_mult_for,
        has_fc1_streamk_workspace,
        is_compiled,
        num_sms,
        nvfp4_fc1_streamk_enabled,
        verify_grid_sms,
    )

    fused_fc2 = bool(finalize) and bool(fuse_finalize)
    dense_eligible = (
        int(inter_lean) == DENSE_W2_INTER_LEAN
        and int(n_tile) <= DENSE_W2_MAX_N_TILE
        and not fused_fc2
    )
    if dense_w2 is None:
        use_dense_w2 = dense_eligible and has_registered_dense_fc2_weight(
            device=device, hidden=hidden, inter_lean=inter_lean
        )
    else:
        if dense_w2 and not dense_eligible:
            return False
        use_dense_w2 = bool(dense_w2)
    fc1_sk = fc1_split_k_for(inter_lean, hidden, n_tile)
    if fc1_sk > 1 and device is not None:
        if not has_fc1_splitk_workspace(device, (2 * inter_lean) // MMA_M, n_tile):
            return False
    sms = 0
    if device is not None and device.type == "cuda":
        sms = torch.cuda.get_device_properties(device).multi_processor_count
    elif torch.cuda.is_available():
        sms = num_sms()
    sk_env = nvfp4_fc1_streamk_enabled()
    fc1_streamk = fc1_sk == 1 and _effective_streamk_fc1(
        True, sk_env, fc1_sk, inter_lean, n_tile, hidden
    )
    if fc1_streamk and device is not None:
        if device.type == "cuda" and sms > 0:
            if not has_fc1_streamk_workspace(device, sms, n_tile):
                return False
        else:
            fc1_streamk = False
    eff_rows = None if finalize else (finalize_rows or rows)
    grids = {
        verify_grid_sms(
            sms,
            hidden,
            inter_lean,
            inter_padded,
            n_tile,
            eff_rows,
            local_num_experts,
        )
    }
    if not finalize and (eff_rows is None or local_num_experts is None):
        grids.add(
            verify_grid_sms(
                sms,
                hidden,
                inter_lean,
                inter_padded,
                n_tile,
                8 if eff_rows is None else eff_rows,
                448 if local_num_experts is None else local_num_experts,
            )
        )
    for fc1_sms, fc2_sms in sorted(grids):
        fc2_const_grid = (
            _grid_mult_for(
                False,
                n_tile,
                inter_lean,
                inter_padded,
                pdl_coresident=sk_env,
                fuse_finalize=fused_fc2,
                dense_w2=use_dense_w2,
            )
            * fc2_sms
        )
        for limit in _fc1_stage_limits(
            hidden, n_tile, finalize_rows or rows, use_dense_w2 and fc1_streamk and not finalize
        ):
            if not is_compiled(
                n_tile,
                inter_lean,
                inter_padded,
                hidden,
                fc1=True,
                gate_cap=gate_cap,
                linear_cap=linear_cap,
                early_weights=False,
                max_stages=limit,
                early_release=early_release,
                split_k=fc1_sk,
                streamk_fc1=fc1_streamk,
                const_grid=fc1_sms,
                pdl_coresident=fc1_streamk,
            ):
                return False
        if not is_compiled(
            n_tile,
            inter_lean,
            inter_padded,
            hidden,
            fc1=False,
            gate_cap=gate_cap,
            linear_cap=linear_cap,
            early_weights=True,
            early_release=False,
            fuse_finalize=fused_fc2,
            const_grid=fc2_const_grid,
            pdl_coresident=sk_env,
            dense_w2=use_dense_w2,
        ):
            return False
        if not fused_fc2 and int(n_tile) == 8 and int(inter_lean) == 384:
            from ....kernels.moe.route_weight_lookahead import has_registered_fc2_history

            if has_registered_fc2_history() and not is_compiled(
                n_tile,
                inter_lean,
                inter_padded,
                hidden,
                fc1=False,
                gate_cap=gate_cap,
                linear_cap=linear_cap,
                early_weights=True,
                early_release=False,
                fuse_finalize=fused_fc2,
                const_grid=fc2_const_grid,
                pdl_coresident=sk_env,
                dense_w2=use_dense_w2,
                publish_history=True,
            ):
                return False
    if rows is not None and local_num_experts is not None:
        if _self_sort_key(rows, local_num_experts, n_tile) not in _COMPILED_SELF_SORT_KEYS:
            return False
    if fused_fc2:
        if device is not None and not has_finalize_workspace(
            device, hidden, finalize_rows or rows or 1
        ):
            return False
    elif finalize and (int(hidden), TOP_K) not in _COMPILED_FINALIZE_KEYS:
        return False
    return True


def prewarm_nvfp4_cute_moe(
    inter_lean: int,
    inter_padded: int,
    hidden: int,
    n_tile: int,
    *,
    gate_cap: float = 4.0,
    linear_cap: float = 25.0,
    early_release: bool = True,
    rows: Optional[int] = None,
    local_num_experts: Optional[int] = None,
    finalize: bool = False,
    fuse_finalize: bool = False,
    device: Optional[torch.device] = None,
    dense_w2: Optional[bool] = None,
) -> bool:
    """Pre-compile and cache FC1 + FC2 (and optional self-sort / finalize) kernels ahead of capture."""
    if not IS_CUTLASS_DSL_AVAILABLE or not torch.cuda.is_available():
        return False
    dev = torch.device("cuda") if device is None else device
    if dev.type != "cuda" or torch.cuda.is_current_stream_capturing():
        return False
    from ...kernels.moe.nvfp4_moe_gemm import (
        _cache_key,
        _compiled,
        _effective_streamk_fc1,
        _grid_mult_for,
        get_fc1_streamk_workspace,
        num_sms,
        nvfp4_fc1_streamk_enabled,
        verify_grid_sms,
    )

    fused_fc2 = bool(finalize) and bool(fuse_finalize)
    dense_eligible = (
        int(inter_lean) == DENSE_W2_INTER_LEAN
        and int(n_tile) <= DENSE_W2_MAX_N_TILE
        and not fused_fc2
    )
    if dense_w2 is None:
        use_dense_w2 = dense_eligible and has_registered_dense_fc2_weight(
            device=dev, hidden=hidden, inter_lean=inter_lean
        )
    else:
        use_dense_w2 = bool(dense_w2) and dense_eligible
    fc1_sk = fc1_split_k_for(inter_lean, hidden, n_tile)
    if fc1_sk > 1:
        if get_fc1_splitk_workspace(dev, (2 * inter_lean) // MMA_M, n_tile) is None:
            fc1_sk = 1
    sms = torch.cuda.get_device_properties(dev).multi_processor_count or num_sms()
    sk_env = nvfp4_fc1_streamk_enabled()
    fc1_streamk = fc1_sk == 1 and _effective_streamk_fc1(
        True, sk_env, fc1_sk, inter_lean, n_tile, hidden
    )
    if fc1_streamk and get_fc1_streamk_workspace(dev, sms, n_tile) is None:
        fc1_streamk = False
    grids = {
        verify_grid_sms(
            sms,
            hidden,
            inter_lean,
            inter_padded,
            n_tile,
            None if finalize else rows,
            local_num_experts,
        )
    }
    if not finalize and (rows is None or local_num_experts is None):
        # A shape-independent prewarm also covers the eight-row TP8/EP2 specialization.
        grids.add(
            verify_grid_sms(
                sms,
                hidden,
                inter_lean,
                inter_padded,
                n_tile,
                8 if rows is None else rows,
                448 if local_num_experts is None else local_num_experts,
            )
        )
    for fc1_sms, fc2_sms in sorted(grids):
        fc2_const_grid = (
            _grid_mult_for(
                False,
                n_tile,
                inter_lean,
                inter_padded,
                pdl_coresident=sk_env,
                fuse_finalize=fused_fc2,
                dense_w2=use_dense_w2,
            )
            * fc2_sms
        )
        # A separately finalized dense FC2 also serves unfinalized calls after this prewarm.
        for limit in _fc1_stage_limits(
            hidden, n_tile, None if finalize else rows, use_dense_w2 and fc1_streamk
        ):
            fc1_key = _cache_key(
                int(n_tile),
                int(inter_lean),
                int(inter_padded),
                int(hidden),
                True,
                float(gate_cap),
                float(linear_cap),
                False,
                limit,
                bool(early_release),
                False,
                fc1_sk,
                fc1_streamk,
                fc1_sms,
                fc1_streamk,
                False,
            )
            _compiled(*fc1_key)
        fc2_key = _cache_key(
            int(n_tile),
            int(inter_lean),
            int(inter_padded),
            int(hidden),
            False,
            float(gate_cap),
            float(linear_cap),
            True,
            16,
            False,
            fused_fc2,
            1,
            False,
            fc2_const_grid,
            sk_env,
            use_dense_w2,
        )
        _compiled(*fc2_key)
        if not fused_fc2 and int(n_tile) == 8 and int(inter_lean) == 384:
            from ....kernels.moe.route_weight_lookahead import has_registered_fc2_history

            if has_registered_fc2_history():
                fc2_hist_key = _cache_key(
                    int(n_tile),
                    int(inter_lean),
                    int(inter_padded),
                    int(hidden),
                    False,
                    float(gate_cap),
                    float(linear_cap),
                    True,
                    16,
                    False,
                    fused_fc2,
                    1,
                    False,
                    fc2_const_grid,
                    sk_env,
                    use_dense_w2,
                    True,
                )
                _compiled(*fc2_hist_key)
    if rows is not None and local_num_experts is not None:
        sort_key = _self_sort_key(int(rows), int(local_num_experts), int(n_tile))
        if sort_key not in _COMPILED_SELF_SORT_KEYS:
            ids_dummy = (
                torch.arange(TOP_K, dtype=torch.int32, device=dev)
                .expand(int(rows), -1)
                .contiguous()
            )
            _sort(ids_dummy, 0, int(local_num_experts), int(n_tile))
    if fused_fc2:
        get_finalize_workspace(dev, hidden)
    elif finalize and (int(hidden), TOP_K) not in _COMPILED_FINALIZE_KEYS:
        from ....kernels.moe.moe_finalize import run_moe_finalize

        y_dummy = torch.zeros((TOP_K, hidden), dtype=torch.bfloat16, device=dev)
        e2p_dummy = torch.arange(TOP_K, dtype=torch.int32, device=dev)
        w_dummy = torch.zeros((1, TOP_K), dtype=torch.bfloat16, device=dev)
        out_dummy = torch.empty((1, hidden), dtype=torch.bfloat16, device=dev)
        run_moe_finalize(y_dummy, e2p_dummy, w_dummy, out_dummy)
        _COMPILED_FINALIZE_KEYS.add((int(hidden), TOP_K))
    return True


def _unpack_prerouted(
    prerouted: PreroutedTables,
    rows: int,
    local_num_experts: int,
    n_tile: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract ``(e2p, p2t, t2e, t2l, nne)`` from either a flat int32 buffer or a 6-tensor tuple."""
    if isinstance(prerouted, torch.Tensor):
        e2p, p2t, t2e, t2l, nne, _padded = prerouted_table_views(
            prerouted, rows, TOP_K, local_num_experts, n_tile
        )
        return e2p, p2t, t2e, t2l, nne
    e2p, p2t, _total, t2e, t2l, nne = prerouted
    return e2p, p2t, t2e, t2l, nne


def _sort(
    topk_ids: torch.Tensor,
    local_expert_offset: int,
    local_num_experts: int,
    n_tile: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    from ....kernels.moe.runner_sort import runner_sort

    ids_c = topk_ids.int().contiguous()
    e2p, p2t, _total, t2e, t2l, nne = runner_sort(
        ids_c, local_expert_offset, local_num_experts, n_tile, early_release=True
    )
    _COMPILED_SELF_SORT_KEYS.add(_self_sort_key(ids_c.shape[0], local_num_experts, n_tile))
    return e2p, p2t, t2e, t2l, nne


class K31Nvfp4MoeCute(OpWrapper):
    """SM103 TEP NVFP4 (A4W4) routed experts on unpadded 1-CTA CuTe DSL grouped GEMMs.

    Reads ``K31TepNvfp4RoutedExperts`` weights in place and visits only the active ``inter_lean``
    intermediate width (zero ``192 -> 256`` padding on ``TP16xEP1``). Accepts either a flat int32
    ``prerouted`` buffer (from ``moe_front_runner_sort`` / ``tep_expert_route_tables``), a 6-tensor
    ``runner_sort`` tuple, or ``None`` (self-sorted via ``runner_sort``).
    """

    ARCHS = frozenset({Arch.SM_103})

    CELLS: tuple[Cell, ...] = (
        *(
            Cell(
                why=f"TP16xEP1 zero-skew unpadded inter=192 (padded=256): {r} rows, 896 experts, tile 8",
                spec=dict(
                    rows=r, local=896, inter_lean=192, inter_padded=256, n_tile=8, finalize=True
                ),
            )
            for r in (6, 8)
        ),
        Cell(
            why="TP16xEP1 unpadded inter=192 unfinalized path: 8 rows, tile 8",
            spec=dict(
                rows=8, local=896, inter_lean=192, inter_padded=256, n_tile=8, finalize=False
            ),
        ),
        *(
            Cell(
                why=f"TP16xEP1 zero-skew unpadded inter=192: {r} rows, 896 experts, tile 16",
                spec=dict(
                    rows=r, local=896, inter_lean=192, inter_padded=256, n_tile=16, finalize=True
                ),
            )
            for r in (24, 32)
        ),
        *(
            Cell(
                why=f"TP8xEP1 zero-skew inter=384 (KBLK_FC2=128): {r} rows, 896 experts, tile {t}",
                spec=dict(
                    rows=r, local=896, inter_lean=384, inter_padded=384, n_tile=t, finalize=True
                ),
            )
            for r, t in ((8, 8), (24, 16))
        ),
        Cell(
            why="TP8xEP2 inter=384 (KBLK_FC2=128): 32 rows, 448 experts, tile 16",
            spec=dict(
                rows=32, local=448, inter_lean=384, inter_padded=384, n_tile=16, finalize=True
            ),
        ),
        *(
            Cell(
                why=f"TP4xEP2 inter=768 (KBLK_FC2=256): {r} rows, 448 experts, tile 16",
                spec=dict(
                    rows=r, local=448, inter_lean=768, inter_padded=768, n_tile=16, finalize=True
                ),
            )
            for r in (24, 32, 48)
        ),
    )

    note = """
    Unpadded SM103 NVFP4 A4W4 grouped GEMM using native tcgen05.mma.kind::mxf4nvf4.block_scale.block16
    with adaptive KBLK in (256, 128, 64) (256 for FC1 K=3584, FC2 inter=768, and masked tail_kp=3
    kt=1 B-stationary FC2 inter=192/256; 128 for FC2 inter=384) and fused FP32 last-arriver finalize
    inside the FC2 epilogue.
    """

    def __call__(
        self,
        hidden_states: torch.Tensor,
        hidden_states_scale: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        fc1_weight: torch.Tensor,
        fc1_weight_scale: torch.Tensor,
        fc2_weight: torch.Tensor,
        fc2_weight_scale: torch.Tensor,
        fc1_alpha: torch.Tensor,
        fc1_output_scale: torch.Tensor,
        fc2_alpha: torch.Tensor,
        local_expert_offset: int,
        local_num_experts: int,
        inter_lean: Optional[int] = None,
        n_tile: Optional[int] = None,
        prerouted: Optional[PreroutedTables] = None,
        finalize: bool = True,
        gate_cap: float = 4.0,
        linear_cap: float = 25.0,
        output: Optional[torch.Tensor] = None,
        early_release_max_rows: Optional[int] = None,
        prefetch_ptr: int = 0,
        prefetch_bytes: int = 0,
    ):
        from ....kernels.moe.moe_finalize import run_moe_finalize
        from ...kernels.moe.nvfp4_moe_gemm import nvfp4_fc1_streamk_enabled, run_nvfp4_moe

        rows = hidden_states.shape[0]
        hidden = hidden_states.shape[1] * 2
        inter_padded = fc1_weight.shape[1] // 2
        lean = inter_padded if inter_lean is None else int(inter_lean)
        tile = pick_n_tile(rows) if n_tile is None else int(n_tile)

        if rows == 0:
            dev = hidden_states.device
            if not finalize:
                empty_y = torch.empty(0, hidden, dtype=torch.bfloat16, device=dev)
                return empty_y, topk_weights, torch.empty(0, dtype=torch.int32, device=dev)
            return (
                output
                if output is not None
                else torch.empty(0, hidden, dtype=torch.bfloat16, device=dev)
            )

        if prerouted is None:
            e2p, p2t, t2e, t2l, nne = _sort(topk_ids, local_expert_offset, local_num_experts, tile)
        else:
            e2p, p2t, t2e, t2l, nne = _unpack_prerouted(prerouted, rows, local_num_experts, tile)

        max_tiles = t2e.shape[0]
        dev = hidden_states.device
        h = torch.empty(max_tiles * tile, lean // 2, dtype=torch.uint8, device=dev)
        h_sf = torch.empty(max_tiles * tile, lean // SF_VEC, dtype=torch.uint8, device=dev)
        x_sf = hidden_states_scale.contiguous().view(torch.uint8).reshape(rows, hidden // SF_VEC)
        er_max = (
            EARLY_RELEASE_MAX_ROWS if early_release_max_rows is None else early_release_max_rows
        )

        out = None
        finalize_ws = None
        use_fused_finalize = False
        fc2_is_explicit_dense = fc2_weight.shape[-1] == DENSE_W2_ROW_BYTES
        if finalize:
            out = (
                output
                if output is not None
                else torch.empty(rows, hidden, dtype=torch.bfloat16, device=dev)
            )
            if (
                not fc2_is_explicit_dense
                and nvfp4_fused_finalize_enabled()
                and out.dtype == torch.bfloat16
                and out.is_contiguous()
                and out.data_ptr() % 16 == 0
            ):
                finalize_ws = get_finalize_workspace(dev, hidden, rows)
                use_fused_finalize = finalize_ws is not None

        fc1_sk = fc1_split_k_for(lean, hidden, tile)
        fc1_acc_f32 = None
        fc1_cnt = None
        if fc1_sk > 1:
            splitk_ws = get_fc1_splitk_workspace(dev, (2 * lean) // MMA_M, tile, max_tiles)
            if splitk_ws is not None:
                fc1_acc_f32, fc1_cnt = splitk_ws
            else:
                fc1_sk = 1

        fc2_weight_for_kernel = fc2_weight
        if (
            not use_fused_finalize
            and not fc2_is_explicit_dense
            and lean == DENSE_W2_INTER_LEAN
            and tile <= DENSE_W2_MAX_N_TILE
        ):
            dense_w2 = resolve_dense_fc2_weight(fc2_weight)
            if dense_w2 is not None:
                fc2_weight_for_kernel = dense_w2
        dense_streamk = (
            not finalize
            and fc2_weight_for_kernel.shape[-1] == DENSE_W2_ROW_BYTES
            and nvfp4_fc1_streamk_enabled()
        )
        run_nvfp4_moe(
            fc1_weight,
            fc1_weight_scale,
            None,
            None,
            fc1_alpha,
            fc1_output_scale,
            hidden_states.contiguous(),
            x_sf,
            h,
            h_sf,
            None,
            t2e,
            t2l,
            p2t,
            nne,
            n_tile=tile,
            inter_lean=lean,
            gate_cap=gate_cap,
            linear_cap=linear_cap,
            max_stages=_fc1_stage_limits(hidden, tile, rows, dense_streamk)[0],
            early_release=rows <= er_max,
            acc_f32=fc1_acc_f32,
            cnt=fc1_cnt,
            verify_rows=None if finalize else rows,
            zero_out=out if use_fused_finalize else None,
            split_k=fc1_sk,
        )
        if use_fused_finalize:
            acc_f32, cnt = finalize_ws
            run_nvfp4_moe(
                None,
                None,
                fc2_weight,
                fc2_weight_scale,
                fc2_alpha,
                None,
                None,
                None,
                h,
                h_sf,
                out,
                t2e,
                t2l,
                p2t,
                nne,
                n_tile=tile,
                inter_lean=lean,
                gate_cap=gate_cap,
                linear_cap=linear_cap,
                early_weights=True,
                fuse_finalize=True,
                topk_ids=topk_ids.to(torch.int32).contiguous(),
                topk_weights=topk_weights.to(torch.bfloat16).contiguous(),
                acc_f32=acc_f32,
                cnt=cnt,
                local_expert_offset=local_expert_offset,
                local_num_experts=local_num_experts,
                prefetch_ptr=prefetch_ptr,
                prefetch_bytes=prefetch_bytes,
            )
            return out

        y = torch.empty(max_tiles * tile, hidden, dtype=torch.bfloat16, device=dev)
        run_nvfp4_moe(
            None,
            None,
            fc2_weight_for_kernel,
            fc2_weight_scale,
            fc2_alpha,
            None,
            None,
            None,
            h,
            h_sf,
            y,
            t2e,
            t2l,
            p2t,
            nne,
            n_tile=tile,
            inter_lean=lean,
            gate_cap=gate_cap,
            linear_cap=linear_cap,
            early_weights=True,
            verify_rows=None if finalize else rows,
            prefetch_ptr=prefetch_ptr,
            prefetch_bytes=prefetch_bytes,
        )
        if not finalize:
            return y, topk_weights, e2p
        run_moe_finalize(y, e2p, topk_weights.to(torch.bfloat16).contiguous(), out)
        _COMPILED_FINALIZE_KEYS.add((int(hidden), TOP_K))
        return out

    def reference(
        self,
        hidden_states: torch.Tensor,
        hidden_states_scale: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        fc1_weight: torch.Tensor,
        fc1_weight_scale: torch.Tensor,
        fc2_weight: torch.Tensor,
        fc2_weight_scale: torch.Tensor,
        fc1_alpha: torch.Tensor,
        fc1_output_scale: torch.Tensor,
        fc2_alpha: torch.Tensor,
        local_expert_offset: int,
        local_num_experts: int,
        inter_lean: Optional[int] = None,
        n_tile: Optional[int] = None,
        prerouted: Optional[PreroutedTables] = None,
        finalize: bool = True,
        gate_cap: float = 4.0,
        linear_cap: float = 25.0,
        output: Optional[torch.Tensor] = None,
        early_release_max_rows: Optional[int] = None,
        prefetch_ptr: int = 0,
        prefetch_bytes: int = 0,
    ):
        """Pure-PyTorch reference matching the unpadded NVFP4 grouped GEMMs (CPU and GPU safe)."""
        del output, early_release_max_rows, prefetch_ptr, prefetch_bytes
        rows = hidden_states.shape[0]
        hidden = hidden_states.shape[1] * 2
        inter_padded = fc1_weight.shape[1] // 2
        lean = inter_padded if inter_lean is None else int(inter_lean)
        tile = pick_n_tile(rows) if n_tile is None else int(n_tile)
        dev = hidden_states.device

        if rows == 0:
            if not finalize:
                return (
                    torch.empty(0, hidden, dtype=torch.bfloat16, device=dev),
                    topk_weights,
                    torch.empty(0, dtype=torch.int32, device=dev),
                )
            return torch.empty(0, hidden, dtype=torch.bfloat16, device=dev)

        x_sf = hidden_states_scale.view(torch.uint8).reshape(rows, hidden // SF_VEC)
        x = _deq_nvfp4(hidden_states, x_sf)
        ids = topk_ids.long() - local_expert_offset
        local = (ids >= 0) & (ids < local_num_experts)
        lin_rows, gate_rows = _fc1_rows(lean, dev)
        hid_of_stored = _fc2_hidden(hidden, dev)
        out = torch.zeros(rows, hidden, dtype=torch.float32, device=dev)
        y_slot = torch.zeros(rows, TOP_K, hidden, dtype=torch.bfloat16, device=dev)
        w1_sf_u8 = fc1_weight_scale.view(torch.uint8)
        w2_sf_u8 = fc2_weight_scale.view(torch.uint8)

        with true_fp32_matmul():
            for e in torch.unique(ids[local]).tolist():
                tok, slot = (ids == e).nonzero(as_tuple=True)
                w1_sf_lin = _deinterleave(w1_sf_u8[e], 2 * inter_padded, hidden // SF_VEC)[
                    : 2 * lean
                ]
                w1 = _deq_nvfp4(fc1_weight[e, : 2 * lean], w1_sf_lin)
                acc = (x[tok] @ w1.t()) * fc1_alpha[e].float()
                hgl = _situ(acc[:, gate_rows], acc[:, lin_rows], gate_cap, linear_cap)
                hq, hs = _nvfp4_quant_ref(hgl, float(fc1_output_scale[e]))
                h_deq = _deq_nvfp4(hq, hs)
                w2_sf_lin = _deinterleave(w2_sf_u8[e], hidden, inter_padded // SF_VEC)[
                    :, : lean // SF_VEC
                ]
                w2 = _deq_nvfp4(fc2_weight[e, :, : lean // 2], w2_sf_lin)
                o2 = (h_deq @ w2.t()) * fc2_alpha[e].float()
                ye = torch.empty_like(o2)
                ye[:, hid_of_stored] = o2
                y_slot[tok, slot] = ye.to(torch.bfloat16)

        if not finalize:
            if prerouted is None:
                t2e, _t2l, e2p, _exp, _pad, _cnt = rubin_moe_sort.reference(
                    topk_ids.int(),
                    None,
                    NUM_EXPERTS,
                    TOP_K,
                    local_expert_offset,
                    local_num_experts,
                    tile,
                )
                e2p = e2p.reshape(-1)
                max_tiles = t2e.shape[0]
            else:
                e2p, _p2t, t2e, _t2l, _nne = _unpack_prerouted(
                    prerouted, rows, local_num_experts, tile
                )
                e2p = e2p.reshape(-1)
                max_tiles = t2e.shape[0]
            y = torch.zeros(max_tiles * tile, hidden, dtype=torch.bfloat16, device=dev)
            sel = e2p >= 0
            y[e2p[sel].long()] = y_slot.reshape(rows * TOP_K, hidden)[sel]
            return y, topk_weights, e2p

        for k in range(TOP_K):
            m = local[:, k]
            out[m] += topk_weights[m, k].float()[:, None] * y_slot[m, k].float()
        return out.to(torch.bfloat16)

    def is_valid(
        self,
        hidden_states: torch.Tensor,
        hidden_states_scale: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        fc1_weight: torch.Tensor,
        fc1_weight_scale: torch.Tensor,
        fc2_weight: torch.Tensor,
        fc2_weight_scale: torch.Tensor,
        fc1_alpha: torch.Tensor,
        fc1_output_scale: torch.Tensor,
        fc2_alpha: torch.Tensor,
        local_expert_offset: int,
        local_num_experts: int,
        inter_lean: Optional[int] = None,
        n_tile: Optional[int] = None,
        prerouted: Optional[PreroutedTables] = None,
        finalize: bool = True,
        gate_cap: float = 4.0,
        linear_cap: float = 25.0,
        output: Optional[torch.Tensor] = None,
        early_release_max_rows: Optional[int] = None,
        prefetch_ptr: int = 0,
        prefetch_bytes: int = 0,
    ) -> None:
        del prerouted, finalize, gate_cap, linear_cap, output, early_release_max_rows
        rows = hidden_states.shape[0]
        hidden = hidden_states.shape[1] * 2
        inter_padded = fc1_weight.shape[1] // 2
        lean = inter_padded if inter_lean is None else int(inter_lean)
        tile = pick_n_tile(rows) if n_tile is None else int(n_tile)

        if tile not in SUPPORTED_N_TILES:
            raise ValueError(f"n_tile {tile} not in {SUPPORTED_N_TILES}")
        if hidden % MMA_M != 0 or hidden <= 0:
            raise ValueError(f"hidden {hidden} must be a positive multiple of {MMA_M}")
        if lean <= 0 or lean > inter_padded or lean % KBLK_FC2 != 0 or inter_padded % KBLK_FC2 != 0:
            raise ValueError(
                f"invalid (inter_lean={lean}, inter_padded={inter_padded}); "
                f"both must be positive multiples of {KBLK_FC2} with inter_lean <= inter_padded"
            )
        if fc1_weight.shape != (local_num_experts, 2 * inter_padded, hidden // 2):
            raise ValueError(f"unexpected fc1_weight shape {tuple(fc1_weight.shape)}")
        valid_w2_cols = {inter_padded // 2}
        if lean == DENSE_W2_INTER_LEAN and tile <= DENSE_W2_MAX_N_TILE:
            valid_w2_cols.add(DENSE_W2_ROW_BYTES)
        if (
            fc2_weight.dim() != 3
            or fc2_weight.shape[:2] != (local_num_experts, hidden)
            or fc2_weight.shape[2] not in valid_w2_cols
        ):
            raise ValueError(f"unexpected fc2_weight shape {tuple(fc2_weight.shape)}")
        if fc1_weight_scale.numel() != local_num_experts * 2 * inter_padded * (hidden // SF_VEC):
            raise ValueError(f"unexpected fc1_weight_scale shape {tuple(fc1_weight_scale.shape)}")
        if fc2_weight_scale.numel() != local_num_experts * hidden * (inter_padded // SF_VEC):
            raise ValueError(f"unexpected fc2_weight_scale shape {tuple(fc2_weight_scale.shape)}")
        if hidden_states.dtype != torch.uint8:
            raise ValueError(f"hidden_states must be uint8, got {hidden_states.dtype}")
        if hidden_states_scale.numel() != rows * (hidden // SF_VEC):
            raise ValueError(
                f"hidden_states_scale numel {hidden_states_scale.numel()} != {rows * (hidden // SF_VEC)}"
            )
        if topk_ids.shape != (rows, TOP_K) or topk_weights.shape != (rows, TOP_K):
            raise ValueError(
                f"topk_ids/topk_weights shapes {tuple(topk_ids.shape)}/{tuple(topk_weights.shape)} "
                f"must be ({rows}, {TOP_K})"
            )
        for name, vec in (
            ("fc1_alpha", fc1_alpha),
            ("fc1_output_scale", fc1_output_scale),
            ("fc2_alpha", fc2_alpha),
        ):
            if vec.shape != (local_num_experts,) or vec.dtype != torch.float32:
                raise ValueError(
                    f"{name} must be float32[{local_num_experts}], got {vec.dtype}{tuple(vec.shape)}"
                )
        if local_expert_offset < 0 or local_expert_offset + local_num_experts > NUM_EXPERTS:
            raise ValueError(
                f"expert range [{local_expert_offset}, {local_expert_offset + local_num_experts}) "
                f"exceeds NUM_EXPERTS={NUM_EXPERTS}"
            )
        if prefetch_bytes < 0:
            raise ValueError(f"prefetch_bytes {prefetch_bytes} must be non-negative")
        if prefetch_bytes > 0 and (prefetch_ptr == 0 or (prefetch_ptr & 15) != 0):
            raise ValueError(
                f"prefetch_ptr {prefetch_ptr:#x} must be non-null and 16-byte aligned "
                f"when prefetch_bytes={prefetch_bytes}"
            )


# ---------------------------------------------------------------------- reference helpers
def _e4m3_to_f32(sf: torch.Tensor) -> torch.Tensor:
    return sf.view(torch.float8_e4m3fn).float()


def _deq_nvfp4(packed: torch.Tensor, sf: torch.Tensor) -> torch.Tensor:
    """Packed E2M1 ``[M, K/2]`` + linear E4M3FN ``[M, K/16]`` -> FP32 ``[M, K]``."""
    lut = torch.tensor(_E2M1, dtype=torch.float32, device=packed.device)
    vals = lut[torch.stack([(packed & 0xF).long(), (packed >> 4).long()], dim=-1).flatten(-2)]
    return (vals.unflatten(-1, (-1, SF_VEC)) * _e4m3_to_f32(sf)[..., None]).flatten(-2)


def _deinterleave(flat: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
    """128x4-interleaved scales (one expert) -> linear ``[rows, cols]``."""
    m = torch.arange(rows, device=flat.device)[:, None]
    k = torch.arange(cols, device=flat.device)[None, :]
    off = (
        (m // 128) * ((cols + 3) // 4 * 512)
        + (k // 4) * 512
        + (m % 32) * 16
        + ((m % 128) // 32) * 4
        + k % 4
    )
    return flat.reshape(-1)[off.reshape(-1)].reshape(rows, cols)


def _fc1_rows(inter_lean: int, dev: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    """Stored rows of ``(linear, gate)`` for logical intermediates ``0..inter_lean-1``."""
    j = torch.arange(inter_lean, device=dev)
    inv = torch.empty(32, dtype=torch.long)
    for stored, src in enumerate(_BLK32_SRC):
        inv[src] = stored
    inv = inv.to(dev)
    lin = 2 * j
    gate = 2 * j + 1
    return (lin // 32) * 32 + inv[lin % 32], (gate // 32) * 32 + inv[gate % 32]


def _fc2_hidden(hidden: int, dev: torch.device) -> torch.Tensor:
    """Logical hidden index of every stored FC2 weight row."""
    r = torch.arange(hidden, device=dev)
    src = torch.tensor(_BLK32_SRC, dtype=torch.long, device=dev)
    return (r // 32) * 32 + src[r % 32]


def _situ(gate: torch.Tensor, lin: torch.Tensor, alpha: float, beta: float) -> torch.Tensor:
    return beta * torch.tanh(lin / beta) * alpha * torch.tanh(gate / alpha) * torch.sigmoid(gate)


def _f32_to_e2m1_nibbles(v: torch.Tensor) -> torch.Tensor:
    """Round-to-nearest-even saturating FP32 -> 4-bit E2M1 codes (uint8 in ``0..15``)."""
    sign = (torch.signbit(v).to(torch.uint8)) << 3
    a = v.abs()
    mag = torch.zeros_like(sign)
    mag = torch.where(a > 0.25, torch.full_like(mag, 1), mag)
    mag = torch.where(a >= 0.75, torch.full_like(mag, 2), mag)
    mag = torch.where(a > 1.25, torch.full_like(mag, 3), mag)
    mag = torch.where(a >= 1.75, torch.full_like(mag, 4), mag)
    mag = torch.where(a > 2.5, torch.full_like(mag, 5), mag)
    mag = torch.where(a >= 3.5, torch.full_like(mag, 6), mag)
    mag = torch.where(a > 5.0, torch.full_like(mag, 7), mag)
    return sign | mag


def _nvfp4_quant_ref(v: torch.Tensor, sf_scale: float) -> Tuple[torch.Tensor, torch.Tensor]:
    """Reference NVFP4 group-16 quantization matching ``computeNvFp4SfAndOutputScale``."""
    n, k = v.shape
    blk = v.float().reshape(n, k // SF_VEC, SF_VEC)
    amax = blk.abs().amax(-1)
    sf_fp32 = sf_scale * (amax * (1.0 / 6.0))
    sf_e4m3 = sf_fp32.clamp(max=448.0).to(torch.float8_e4m3fn)
    sf_val = sf_e4m3.float()
    out_scale = torch.where(
        sf_val != 0.0, 1.0 / (sf_val * (1.0 / sf_scale)), torch.zeros_like(sf_val)
    )
    nibbles = _f32_to_e2m1_nibbles((blk * out_scale[..., None]).reshape(n, k))
    packed = nibbles[:, 0::2] | (nibbles[:, 1::2] << 4)
    return packed.contiguous(), sf_e4m3.view(torch.uint8).contiguous()


k31_nvfp4_moe_cute = K31Nvfp4MoeCute()


def run_nvfp4_cute_moe(*args, **kwargs):
    """Functional entry point for :data:`k31_nvfp4_moe_cute`."""
    return k31_nvfp4_moe_cute(*args, **kwargs)


__all__ = [
    "CG_PREFILL_MAX_ROWS",
    "DENSE_W2_INTER_LEAN",
    "DENSE_W2_MAX_N_TILE",
    "DENSE_W2_ROW_BYTES",
    "EARLY_RELEASE_MAX_ROWS",
    "ENV_NVFP4_CUTE_DECODE_MAX_ROWS",
    "ENV_NVFP4_DENSE_W2",
    "ENV_NVFP4_FC1_SPLITK",
    "ENV_NVFP4_FUSED_FINALIZE",
    "ENV_NVFP4_L2_PREFETCH_MB",
    "ENV_NVFP4_LOWM_CUTE",
    "FC1_SPLITK_INTER_LEAN",
    "FC1_SPLITK_MAX_N_TILE",
    "FC1_SPLITK_WS_MAX_TILES",
    "FINALIZE_WS_MAX_ROWS",
    "HIDDEN",
    "KBLK_FC1",
    "KBLK_FC2",
    "LOWM_MAX_ROWS",
    "MMA_M",
    "NUM_EXPERTS",
    "SF_VEC",
    "SUPPORTED_N_TILES",
    "TOP_K",
    "K31Nvfp4MoeCute",
    "fc1_split_k_for",
    "get_fc1_splitk_workspace",
    "get_finalize_workspace",
    "has_fc1_splitk_workspace",
    "has_finalize_workspace",
    "has_registered_dense_fc2_weight",
    "is_nvfp4_cute_moe_compiled",
    "k31_nvfp4_moe_cute",
    "max_tiles_for",
    "nvfp4_cute_moe_enabled",
    "nvfp4_cute_decode_max_rows",
    "nvfp4_cute_moe_max_rows",
    "nvfp4_cute_moe_serves",
    "nvfp4_dense_w2_enabled",
    "nvfp4_fc1_splitk_enabled",
    "nvfp4_fused_finalize_enabled",
    "nvfp4_l2_prefetch_bytes",
    "nvfp4_l2_prefetch_mb",
    "pick_n_tile",
    "prewarm_nvfp4_cute_moe",
    "register_dense_fc2_weight",
    "resolve_dense_fc2_weight",
    "run_nvfp4_cute_moe",
]

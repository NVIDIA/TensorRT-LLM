# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Decode-sized mHC boundary: the critical half as one CuTe DSL launch.

See ``kernels/blackwell/mhc/mhc_split_boundary.py``. ``mhc_post_collapse_norm`` computes a
lagged boundary's new residual stream and the normalized input of the next sublayer; the
boundary's coefficients (``pre`` / ``post`` / ``comb`` for the *next* boundary) are computed
separately from the new residual and can run off the critical path.

The split boundary runs for at most 64 tokens, or on SM100/SM103 for up to 4096 (from 1024 rows
attention entries with a post update keep DeepGEMM's ``mega_mhc``), where the coefficients are one
CuTe DSL launch (``mHC.lagged_coefficients``): a tcgen05 kernel from 512 tokens, an mma.sync one
below. ``mhc_allreduce_post_collapse_norm`` also all-reduces the previous sublayer's
tensor-parallel partial output in the same launch: over the IPC workspace when the group is inside
one tray, or over the MNNVL fabric-memory workspace when it spans trays.
"""

from __future__ import annotations

import functools
import os
import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Protocol, runtime_checkable

import torch

from tensorrt_llm._utils import get_sm_version, is_blackwell_datacenter, is_sm_100f
from tensorrt_llm.math_utils import pad_up

from ...cute_dsl_utils import graph_safe_from_dlpack
from ...flashinfer_utils import get_env_enable_pdl

if TYPE_CHECKING:
    from ...kernels.blackwell.mxfp8_streamk_gemm import StreamKLayout

# TRTLLM_ENABLE_PDL, read once at import: no per-call environment read on the forward path (P0.2).
_ENABLE_PDL = get_env_enable_pdl()

FoldMode = Literal["shared_add", "bf16", "bf16_two"]


class _UnwarmedStreamKBoundary(RuntimeError):
    pass


@dataclass(frozen=True)
class Csa2ObPartials:
    """FP32 O-B fragments [planes, rows, hidden], valid where the layout marks them."""

    values: torch.Tensor
    layout: StreamKLayout


@dataclass(frozen=True)
class Csa2ObMhc:
    """The split FFN boundary that will consume this attention's O-B output."""

    norm_eps: float
    residual_after_wait: bool
    nvfp4: bool

    def project(self, inputs: list[torch.Tensor]) -> Csa2ObPartials | None:
        from ..mxfp8_swapab import (
            _CSA2_STREAMK_CONFIG,
            CSA2_STREAMK_CLUSTERS,
            _run_cutedsl_mxfp8_gemm,
            csa2_streamk_ready,
        )

        if not get_env_enable_pdl() or not csa2_streamk_ready(inputs, defer=True):
            return None
        from ...kernels.blackwell.mxfp8_streamk_gemm import StreamKLayout

        cfg = _CSA2_STREAMK_CONFIG
        layout = StreamKLayout(
            64, cfg.tile[0], cfg.tile[1], CSA2_STREAMK_CLUSTERS, cfg.stream_k_planes
        )
        try:
            _compiled_streamk_boundary(
                layout, self.norm_eps, self.residual_after_wait, "nvfp4" if self.nvfp4 else None
            )
        except _UnwarmedStreamKBoundary:
            return None
        act, act_scale, weight, weight_scale = inputs
        values = _run_cutedsl_mxfp8_gemm(
            act,
            act_scale.view(torch.uint8),
            weight,
            weight_scale.view(torch.uint8),
            cfg,
            defer_streamk=True,
        )
        return Csa2ObPartials(values, layout)


@functools.lru_cache(maxsize=None)
def _device_supported() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() in (
        (10, 0),
        (10, 3),
        (10, 7),
    )


@functools.lru_cache(maxsize=None)
def _sm103_mhc_supported() -> bool:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3):
        return False
    try:
        return bool(torch.ops.trtllm.mhc_sm103_supported())
    except (AttributeError, RuntimeError):
        return False


_FOLD_MODE_CODE: dict[FoldMode | None, int] = {
    None: 0,
    "bf16": 1,
    "bf16_two": 2,
    "shared_add": 3,
}


# Split boundaries of more rows than this need the one-launch CuTe DSL coefficient half.
LOWM_MAX_TOKENS = 64
# The mma.sync coefficient kernel's largest batch (``mHC`` takes the tcgen05 one from fewer rows).
MMA_SYNC_MAX_TOKENS = 1023
_SPLIT_MAX_TOKENS = 4096


@functools.lru_cache(maxsize=None)
def split_max_tokens(mega_mhc: bool = True) -> int:
    """Rows up to which boundaries split on SM100/SM103: 1023 for boundaries that keep ``mega_mhc``
    from 1024 rows, 4096 for the others. Elsewhere ``LOWM_MAX_TOKENS``."""
    if not is_blackwell_datacenter():
        return LOWM_MAX_TOKENS
    return MMA_SYNC_MAX_TOKENS if mega_mhc else _SPLIT_MAX_TOKENS


@functools.lru_cache(maxsize=None)
def _sm107() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (10, 7)


def force_mhc_deterministic() -> bool:
    """Return True when deterministic single-tactic mHC dispatch is enabled."""
    return (
        os.getenv("FORCE_DETERMINISTIC", "0") == "1"
        or os.getenv("FORCE_MHC_KERNEL_DETERMINISTIC", "0") == "1"
    )


def mhc_split_enabled(
    num_tokens: int,
    hidden_size: int,
    mult: int,
    mega_mhc: bool = True,
    sm107_max_rows: int = 0,
) -> bool:
    """Whether a boundary of ``num_tokens`` rows can take the split (critical + coefficient) path
    (``mega_mhc``: see :func:`split_max_tokens`); above ``LOWM_MAX_TOKENS`` rows its coefficients
    also need ``mHC.coefficient_kernel_ready``. ``sm107_max_rows`` (0: none) raises the bound on SM107."""
    if not _device_supported():
        return False
    if mult != 4 or hidden_size % 256 or hidden_size // 8 > 1024:
        return False
    top = split_max_tokens(mega_mhc)
    if sm107_max_rows and _sm107():
        top = max(top, sm107_max_rows)
    # Deterministic mHC keeps every boundary size on mhc_fused_hc's pinned tactic.
    return 0 < num_tokens <= top and not force_mhc_deterministic()


@functools.lru_cache(maxsize=None)
def _sm_count() -> int:
    return torch.cuda.get_device_properties().multi_processor_count


def _vectors(m: int, hidden: int, *, allow_rms_reorder: bool = False) -> int:
    """8-wide vectors per thread of the critical half: one token per CTA fills an SM's registers,
    so batches above one wave of SMs give each thread several vectors and fit more tokens per SM."""
    sms = _sm_count()
    if m <= sms or hidden % (32 * 8 * 4):
        return 1
    # On 152-SM GB300 the plain MXFP8 kernel fits three 320-thread CTAs per SM.
    # Past four rows per SM both widths need two waves, until v2 needs a third.
    # Limit the change in reduction order to the measured row counts (multiples of 16).
    if (
        allow_rms_reorder
        and hidden == 5120
        and sms == 152
        and 4 * sms < m <= 6 * sms
        and m % 16 == 0
        and _sm103_mhc_supported()
    ):
        return 2
    return 2 if m <= 2 * sms else 4


def _staged4(m: int, hidden: int) -> bool:
    """SM107 batches above three tokens per SM, whose critical half holds 4 vectors per thread (`_vectors`), may
    stage the residual in shared memory (`_staged_ctas`), the same bits."""
    return (
        _sm107()
        and m > 3 * _sm_count()
        and 4 * hidden * 2 <= 46 * 1024
        and hidden % (32 * 8 * 4) == 0
        and hidden // 8 // 4 >= 32
    )


def _staged_ctas(m: int, hidden: int, pair: bool) -> int:
    """CTAs per SM the staged critical half is bounded to for `m` rows of a plain input or an FFN's (routed, shared)
    pair, or 0 to keep the residual in registers: per row band, the faster form and bound."""
    sms = _sm_count()
    if not _staged4(m, hidden) or (not pair and m > 5 * sms):
        return 0
    return 5 if 4 * sms < m <= 5 * sms else 4


@functools.lru_cache(maxsize=None)
def _compiled_post_collapse_norm(
    hidden: int,
    norm_eps: float,
    post_update: bool,
    use_pdl: bool,
    quant: str | None = None,
    collapse: bool = True,
    vectors: int = 1,
    residual_after_wait: bool = False,
    moe_rows: int = 0,
    fold_mode: FoldMode | None = None,
    fold_topk: int = 0,
    fold_scores: bool = False,
    fold_num_experts: int = 0,
    fold_idx_i32: bool = False,
    fold_shared_live_rows: bool = False,
    l2_residual: bool = True,
    streamk_layout: StreamKLayout | None = None,
    staged_ctas: int = 0,
):
    if streamk_layout is not None and torch.cuda.is_current_stream_capturing():
        raise _UnwarmedStreamKBoundary("Warm up the Stream-K mHC boundary before capture")
    import cutlass
    import cutlass.cute as cute

    from ...kernels.blackwell.mhc.mhc_boundary import _mat
    from ...kernels.blackwell.mhc.mhc_split_boundary import MhcPostCollapseNormKernel

    kernel = MhcPostCollapseNormKernel(
        hidden=hidden,
        norm_eps=norm_eps,
        use_pdl=use_pdl,
        post_update=post_update,
        quant=quant,
        l2_residual=l2_residual,
        collapse=collapse,
        vectors=vectors,
        residual_after_wait=residual_after_wait,
        moe_rows=moe_rows,
        fold_mode=fold_mode,
        fold_topk=fold_topk,
        fold_scores=fold_scores,
        fold_num_experts=fold_num_experts,
        fold_idx_i32=fold_idx_i32,
        fold_shared_live_rows=fold_shared_live_rows,
        streamk_layout=streamk_layout,
        staged_ctas=staged_ctas,
    )
    m = streamk_layout.rows if streamk_layout else cute.sym_int()
    bf16, f32 = cutlass.BFloat16, cutlass.Float32
    return cute.compile(
        kernel,
        _mat(f32, streamk_layout.rows * streamk_layout.max_planes, hidden)
        if streamk_layout
        else _mat(bf16, m, hidden),
        _mat(bf16, m, 4 * hidden),
        _mat(f32, m, 4),
        _mat(f32, m, 16),
        _mat(f32, m, 4),
        _mat(bf16, 1, hidden),
        _mat(bf16, m, 4 * hidden),
        _mat(bf16, m, hidden),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int32(0),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )


def _compiled_streamk_boundary(
    layout: StreamKLayout, norm_eps: float, residual_after_wait: bool, quant: str | None
) -> Callable:
    return _compiled_post_collapse_norm(
        5120,
        float(norm_eps),
        True,
        get_env_enable_pdl(),
        quant,
        vectors=_vectors(layout.rows, 5120),
        residual_after_wait=residual_after_wait,
        moe_rows=0,
        fold_mode=None,
        fold_topk=0,
        fold_scores=False,
        fold_num_experts=0,
        fold_idx_i32=False,
        fold_shared_live_rows=False,
        l2_residual=True,
        streamk_layout=layout,
    )


def _quantized_outputs(
    m: int, hidden: int, device: torch.device, mxfp8: bool, nvfp4_scale: torch.Tensor | None
) -> tuple[str | None, tuple[torch.Tensor, torch.Tensor] | None, int]:
    """Kernel quantization mode, its outputs shaped as the native quantizers return them
    (``torch.ops.trtllm.mxfp8_quantize(x, True)`` / ``fp4_quantize(x, scale, 16, False, False)``),
    and the global-scale address."""
    if mxfp8:
        from ..mxfp8_swapab import alloc_tma_padded

        q, _ = alloc_tma_padded(m, hidden, dtype=torch.float8_e4m3fn, device=device)
        # The kernel zeroes padding scale rows [m, pad_up(m, 128)).
        sf = torch.empty((pad_up(m, 128) * hidden // 32,), dtype=torch.uint8, device=device)
        return ("mxfp8", (q, sf), 0)
    if nvfp4_scale is not None:
        assert nvfp4_scale.dtype == torch.float32 and nvfp4_scale.numel() == 1
        return (
            "nvfp4",
            (
                torch.empty((m, hidden // 2), dtype=torch.uint8, device=device),
                torch.empty((m * hidden // 16,), dtype=torch.uint8, device=device),
            ),
            nvfp4_scale.data_ptr(),
        )
    return None, None, 0


class LamportAllReduce:
    """The one-shot Lamport all-reduce workspace of a TP group (``get_allreduce_workspace``).

    ``table`` is the slice ``[2N, 3N + 2)`` of the workspace pointer tensor: the Lamport buffer of
    every rank, then the flag and layout words that the library's one-shot kernels advance.
    """

    mnnvl = False
    sm103_six_rows = False

    def __init__(self, workspace: torch.Tensor, rank: int, nranks: int):
        if workspace.dtype != torch.int64 or workspace.numel() != 3 * nranks + 2:
            raise ValueError("unexpected all-reduce workspace layout")
        self.table = workspace[2 * nranks :].contiguous()
        self.rank = rank
        self.nranks = nranks

    def prepare(self, nbytes: int) -> torch.Tensor:
        """The kernel's workspace table for a launch writing ``nbytes`` per rank buffer."""
        return self.table


_BOUNDARY_WORKSPACES: dict = {}
_BOUNDARY_RETIRED_WORKSPACES: dict = {}
_BOUNDARY_PENDING_COMMS: dict = {}
_BOUNDARY_WORKSPACE_LOCK = threading.Lock()


def _boundary_mnnvl_workspace(mapping, nbytes: int):
    """The split boundaries' own MNNVL Lamport workspace of ``mapping``'s group (made or grown like
    ``MNNVLAllReduce``'s, in registries of its own; collective over the group)."""
    from ...distributed import ops

    cls = ops.MNNVLAllReduce
    with _BOUNDARY_WORKSPACE_LOCK:
        saved = (
            cls.allreduce_mnnvl_workspaces,
            cls.allreduce_mnnvl_retired_workspaces,
            cls.allreduce_mnnvl_pending_comms,
        )
        cls.allreduce_mnnvl_workspaces = _BOUNDARY_WORKSPACES
        cls.allreduce_mnnvl_retired_workspaces = _BOUNDARY_RETIRED_WORKSPACES
        cls.allreduce_mnnvl_pending_comms = _BOUNDARY_PENDING_COMMS
        try:
            return ops.get_or_scale_allreduce_mnnvl_workspace(
                mapping, torch.bfloat16, nbytes or None
            )
        finally:
            (
                cls.allreduce_mnnvl_workspaces,
                cls.allreduce_mnnvl_retired_workspaces,
                cls.allreduce_mnnvl_pending_comms,
            ) = saved


_OBAR_RINGS: dict = {}
_OBAR_PENDING_COMMS: dict = {}
_OBAR_LOCK = threading.Lock()
# The fused O-B boundary ring's unicast fill: -0.0 BF16 pairs (0x80008000), the "not yet written" word of its exchange.
_OBAR_EMPTY = -2147450880


def _obar_capable(nranks: int) -> bool:
    """Whether a fabric group of ``nranks`` ranks gets the SM107 fused O-B boundary: SM107 and 2, 4 or 8 ranks."""
    return get_sm_version() == 107 and nranks in (2, 4, 8)


def _obar_ring(mapping) -> dict:
    """The fused O-B boundary's own 4-slot MNNVL multicast ring of ``mapping``'s group, made once; collective (every
    rank in the same order), never inside a capture."""
    cached = _OBAR_RINGS.get(mapping)
    if cached is not None:
        return cached
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "the fused O-B boundary ring is made at load, not during a CUDA graph capture"
        )
    from ...distributed.ops import (
        _get_mnnvl_workspace_comm,
        _make_mnnvl_mcast_buffer,
        _mnnvl_workspace_all_succeeded,
        use_mnnvl_fabric_handle,
    )
    from ...kernels.blackwell.mhc import obar_sm107

    with _OBAR_LOCK:
        cached = _OBAR_RINGS.get(mapping)
        if cached is not None:
            return cached
        comm = _OBAR_PENDING_COMMS.get(mapping)
        if comm is None:
            comm = _OBAR_PENDING_COMMS[mapping] = _get_mnnvl_workspace_comm(mapping)
        slot_bytes = obar_sm107.slot_bytes(mapping.tp_size)
        mb2 = 2 * 1024 * 1024
        total = ((4 * slot_bytes + mb2 - 1) // mb2) * mb2
        handle = uc = mc = state = None
        error = None
        try:
            handle = _make_mnnvl_mcast_buffer(
                comm, total, mapping, use_mnnvl_fabric_handle(mapping)
            )
            uc = handle.get_uc_buffer(mapping.tp_rank, (total // 4,), torch.int32, 0)
            mc = handle.get_mc_buffer((total // 4,), torch.int32, 0)
            with torch.inference_mode():
                uc.fill_(_OBAR_EMPTY)
                state = torch.zeros((8,), dtype=torch.int32, device=uc.device)
            obar_sm107.prime(mapping.tp_size)
            torch.cuda.synchronize()
        except Exception as err:  # noqa: BLE001
            error = err
        if not _mnnvl_workspace_all_succeeded(comm, error is None):
            raise RuntimeError(
                "fused O-B boundary: MNNVL ring construction failed on at least one rank"
            ) from error
        if error is not None:
            raise error
        _OBAR_PENDING_COMMS.pop(mapping, None)
        ring = dict(handle=handle, comm=comm, uc=uc, mc=mc, slot_bytes=slot_bytes, state=state)
        _OBAR_RINGS[mapping] = ring
        from tensorrt_llm.logger import logger

        logger.info(
            f"mHC fused O-B boundary (SM{get_sm_version()}): MNNVL ring for {mapping.tp_size} ranks, "
            f"4 x {slot_bytes} B"
        )
        return ring


class MnnvlLamportAllReduce:
    """The MNNVL (fabric memory) Lamport workspace of a TP group spanning trays.

    The split boundaries' own workspace (``MNNVLAllReduce``'s layout, never shared with library launches); the
    kernel reads ``table`` at run time, so it stays valid when the workspace grows between captures.
    """

    mnnvl = True
    # Whether the SM103 six-row boundary kernels (rsar, and obar on eight ranks) serve this group, whether its rsar
    # behind a captured CuTe FC2 loads the residual and routes before its wait (on 16 ranks also polling the peers
    # before its clear), and whether its obar reads the peers before its clear: set once at load by
    # `enable_sm103_six_rows`
    sm103_six_rows = False
    sm103_early_routes = False
    sm103_early_poll = False
    sm103_ob_early_reads = False

    def __init__(self, mapping):
        self.mapping = mapping
        self.rank = mapping.tp_rank
        self.nranks = mapping.tp_size
        self.table = None
        self._workspace = None
        self._views = None
        self.prepare(0)
        # The SM107 fused O-B boundary's own ring (``_obar_ring``), made now: collectively, before any capture.
        self.obar_ring = _obar_ring(mapping) if _obar_capable(self.nranks) else None

    def enable_sm103_six_rows(
        self, early_routes: bool = False, ob_early_reads: bool = False
    ) -> None:
        """Let this SM103 group of 8 or 16 ranks take the six-row MoE-finalize boundary (rsar), and a group of 8 also
        the deferred-O-B one (obar): compiled now on every rank, collectively, before any capture. With PDL,
        `early_routes`: also the rsar form behind a captured CuTe FC2 (`_rsar_boundary`), on 16 ranks its early-poll
        schedule; `ob_early_reads` (8 ranks): obar's form that reads the peers before it clears the retired slot."""
        from ...distributed.ops import _mnnvl_workspace_all_succeeded
        from ...kernels.blackwell.mhc import obar_sm107, rsar

        if self.nranks not in (8, 16) or get_sm_version() != 103:
            raise ValueError("the six-row boundaries need SM103 and 8 or 16 ranks")
        if ob_early_reads and self.nranks != 8:
            raise ValueError("the early O-B reads need the eight-rank O-B boundary")
        ring = _obar_ring(self.mapping) if self.nranks == 8 else None
        comm = ring["comm"] if ring is not None else self._workspace["comm"]
        early_routes = early_routes and _ENABLE_PDL
        early_poll = early_routes and self.nranks == 16
        ob_early_reads = ob_early_reads and _ENABLE_PDL
        error = None
        try:
            for bf16 in (True, False):
                rsar.prime(self.nranks, 6, bf16, _ENABLE_PDL)
            if early_routes:
                rsar.prime(self.nranks, 6, True, True, early_routes=True, early_poll=early_poll)
            if ob_early_reads:
                obar_sm107.prime(self.nranks, early_reads=True)
        except RuntimeError as exc:
            error = exc
        if not _mnnvl_workspace_all_succeeded(comm, error is None):
            raise RuntimeError("a rank failed to compile the six-row boundaries") from error
        self.obar_ring = ring
        self.sm103_early_routes = early_routes
        self.sm103_early_poll = early_poll
        self.sm103_ob_early_reads = ob_early_reads
        self.sm103_six_rows = True

    def prepare(self, nbytes: int) -> torch.Tensor:
        """The table for a launch writing ``nbytes`` per rank buffer (grows the workspace)."""
        workspace = _boundary_mnnvl_workspace(self.mapping, nbytes)
        if workspace is not self._workspace:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("the MNNVL workspace changed during CUDA graph capture")
            local = workspace["uc_buffer"]
            mcast = workspace["handle"].get_mc_buffer(tuple(local.shape), local.dtype, 0)
            flags = workspace["buffer_flags"]
            if self.table is None:
                self.table = torch.zeros((3,), dtype=torch.int64, device=flags.device)
            self.table.copy_(
                torch.tensor(
                    [local.data_ptr(), mcast.data_ptr(), flags.data_ptr()], dtype=torch.int64
                )
            )
            self._workspace = workspace
            self._views = (local, mcast, flags)
        return self.table


#: The tensor-parallel group sizes the split boundaries' Lamport all-reduce takes (``mhc_lamport_allreduce``); 16 only
#: across trays (the MNNVL workspace: there is no 16-peer IPC table).
LAMPORT_TP_SIZES = (2, 4, 8, 16)


def mhc_lamport_allreduce(mapping, strategy) -> "LamportAllReduce | MnnvlLamportAllReduce | None":
    """The workspace for split boundaries that all-reduce their sublayer output themselves.

    A tensor-parallel group with peer access gets the IPC Lamport workspace of the one-shot
    all-reduce (AUTO / ONESHOT strategies); a group spanning trays gets the MNNVL workspace
    (AUTO / MNNVL, where MNNVL all-reduce is available). None otherwise.
    """
    from tensorrt_llm._ipc_utils import can_access_peer

    from ...distributed.ops import AllReduceStrategy, MNNVLAllReduce, get_allreduce_workspace

    if not _device_supported():
        return None
    if mapping.enable_attention_dp or mapping.tp_size not in LAMPORT_TP_SIZES:
        return None
    if mapping.tp_size == 16 and not mapping.is_multi_node():
        return None
    if mapping.is_multi_node():
        mnnvl = strategy in (AllReduceStrategy.AUTO, AllReduceStrategy.MNNVL)
        if mnnvl and MNNVLAllReduce.is_mnnvl(mapping, torch.bfloat16):
            return MnnvlLamportAllReduce(mapping)
        return None
    if strategy not in (AllReduceStrategy.AUTO, AllReduceStrategy.ONESHOT):
        return None
    if not can_access_peer(mapping):
        return None
    return LamportAllReduce(get_allreduce_workspace(mapping), mapping.tp_rank, mapping.tp_size)


@runtime_checkable
class _MoeRowsInput(Protocol):
    """Protocol for un-reduced MoE outputs carrying per-token rows and an optional shared tensor."""

    rows: torch.Tensor | None
    shared: torch.Tensor | None

    def finalize(self) -> torch.Tensor: ...


@dataclass
class MoeSharedAdd:
    """Deferred ``shared + routed`` BF16 add folded into :func:`mhc_post_collapse_norm`.

    Attributes:
        shared: ``[M, H]`` bf16 shared-expert output tensor.
        routed: ``[M, H]`` (or flat ``[M * H]``) bf16 routed-expert output tensor on the same
            device as ``shared``.
    """

    shared: torch.Tensor
    routed: torch.Tensor

    @property
    def shape(self) -> torch.Size:
        return self.shared.shape

    def finalize(self) -> torch.Tensor:
        return self.shared + self.routed.reshape_as(self.shared)


@dataclass
class MoeCombinePlane:
    """Borrowed expert rows for the next mHC or Engram boundary.

    Attributes:
        shared: ``[M, H]`` bf16 shared-expert output tensor added to the combined routed output.
        combine_plane: BF16 rows [M, topk, H] or packed E2M1 bytes [M, topk, H/2].
        fp4_scales: BF16 maxima [M, topk, H/16] for packed Engram inputs only.
        topk_idx: ``[M, topk]`` int32 or int64 expert indices; slots outside ``[0, num_experts)``
            are skipped when ``num_experts > 0``.
        num_experts: Total number of experts for validity masking; ``<= 0`` disables masking.
        topk_score: Optional contiguous ``[M, topk]`` fp32 routing weights.
        single_round: If ``True``, add ``shared`` in FP32 and round to BF16 once; if ``False``,
            round the routed FP32 sum to BF16 before adding ``shared``.
        is_live: Optional zero-argument predicate verifying that the underlying borrowed
            workspace has not been overwritten by a newer MoE launch before consumption.
        shared_live_row_word: Optional CUDA ``int32[1]`` live-row word bounding which leading
            rows of ``shared`` were written by a fused shared expert (``moe/live_rows.py``).
        shared_live_rows: Optional total row count paired with ``shared_live_row_word``
            (defaults to ``shared.shape[0]``).
    """

    shared: torch.Tensor
    combine_plane: torch.Tensor
    topk_idx: torch.Tensor | None
    num_experts: int
    topk_score: torch.Tensor | None = None
    single_round: bool = False
    is_live: Callable[[], bool] | None = None
    shared_live_row_word: torch.Tensor | None = None
    shared_live_rows: int | None = None
    fp4_scales: torch.Tensor | None = None

    @property
    def shape(self) -> torch.Size:
        return self.shared.shape

    def _check_live(self) -> None:
        if self.is_live is not None and not self.is_live():
            raise RuntimeError(
                "MoeCombinePlane workspace was overwritten by a subsequent MoE launch "
                "before this combine plane was consumed."
            )

    def engram_fp4_inputs(
        self, rows: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int] | None:
        """Return eligible packed inputs or None for caller fallback. Stale views raise."""
        if (
            self.fp4_scales is None
            or self.topk_idx is None
            or self.num_experts <= 0
            or self.single_round
            or self.topk_score is not None
            or self.shared_live_row_word is not None
            or self.shared.shape != (rows, 5120)
        ):
            return None
        self._check_live()
        packed = self.combine_plane[:rows]
        scales = self.fp4_scales[:rows]
        indices = self.topk_idx[:rows]
        if (
            packed.shape != (rows, 6, 2560)
            or scales.shape != (rows, 6, 320)
            or indices.shape != (rows, 6)
            or indices.dtype != torch.int64
            or any(not t.is_contiguous() or t.data_ptr() % 16 for t in (packed, scales, indices))
        ):
            return None
        return packed, scales, indices, self.num_experts

    def fold_spec(
        self, m: int, hidden: int, device: torch.device | None = None
    ) -> tuple[FoldMode, int, bool, int, bool, bool] | None:
        """Validate layout/alignment invariants for fused kernel execution.

        Args:
            m: Number of tokens to process.
            hidden: Hidden dimension size ``H``.
            device: Expected execution device (defaults to ``self.shared.device``).

        Returns:
            ``(fold_mode, fold_topk, fold_scores, fold_num_experts, fold_idx_i32,
            fold_shared_live_rows)`` when all tensors satisfy the kernel's layout, dtype, device,
            and alignment preconditions, or ``None`` to fall back to :meth:`finalize`.
        """
        self._check_live()
        plane = self.combine_plane
        idx = self.topk_idx
        dev = self.shared.device if device is None else device
        if (
            self.shared.shape != (m, hidden)
            or self.shared.dtype != torch.bfloat16
            or self.shared.device != dev
            or plane.ndim != 3
            or plane.shape[0] < m
            or plane.device != dev
            or plane.dtype != torch.bfloat16
            or plane.shape[2] != hidden
            or plane.stride(-1) != 1
            or (plane.stride(0) * 2) % 16
            or (plane.stride(1) * 2) % 16
            or plane.data_ptr() % 16
        ):
            return None
        topk = int(plane.shape[1])
        if not (0 < topk <= 32):
            return None
        if self.num_experts > 0 and (
            idx is None
            or idx.ndim != 2
            or idx.shape[0] < m
            or idx.shape[1] < topk
            or idx.device != dev
            or idx.dtype not in (torch.int32, torch.int64)
            or idx.stride(-1) != 1
            or idx.data_ptr() % idx.element_size() != 0
        ):
            return None
        scores = self.topk_score
        if scores is not None and (
            scores.ndim != 2
            or scores.shape[0] < m
            or scores.shape[1] != topk
            or scores.device != dev
            or scores.dtype != torch.float32
            or scores.stride(0) != topk
            or scores.stride(1) != 1
            or scores.data_ptr() % 4 != 0
        ):
            return None
        word = self.shared_live_row_word
        if word is not None and (
            word.dtype != torch.int32
            or word.numel() != 1
            or word.device != dev
            or word.data_ptr() % 4 != 0
            or (self.shared_live_rows is not None and int(self.shared_live_rows) < 0)
        ):
            return None
        mode: FoldMode = "bf16" if self.single_round else "bf16_two"
        return (
            mode,
            topk,
            scores is not None,
            int(self.num_experts),
            bool(self.num_experts > 0 and idx is not None and idx.dtype == torch.int32),
            word is not None,
        )

    def finalize(self) -> torch.Tensor:
        """Exact FP32 reference reduction fallback matching the fused kernel's rounding."""
        self._check_live()
        m, hidden = self.shared.shape
        plane = self.combine_plane[:m]
        topk = int(plane.shape[1])
        acc = torch.zeros((m, hidden), dtype=torch.float32, device=self.shared.device)
        if self.num_experts > 0:
            if self.topk_idx is None:
                raise ValueError("topk_idx is required when num_experts > 0")
            idx = self.topk_idx[:m, :topk]
            valid = (idx >= 0) & (idx < self.num_experts)
        else:
            valid = None
        for k in range(topk):
            if self.fp4_scales is None:
                term = plane[:, k, :].float()
            else:
                # Decode E2M1 with device operations if the next layer materializes the state.
                raw = plane[:, k, :]
                codes = torch.stack((raw & 15, raw >> 4), dim=-1).reshape(m, hidden)
                mag = codes & 7
                values = torch.where(
                    mag < 4, mag.float() * 0.5, (2 + (mag & 1)) << (mag >= 6).byte()
                )
                signed = torch.where(codes < 8, values, -values)
                scale = self.fp4_scales[:m, k].float() * (1.0 / 6.0)
                term = (signed.view(m, -1, 16) * scale.unsqueeze(-1)).view(m, hidden)
            if valid is not None:
                term = torch.where(valid[:, k : k + 1], term, torch.zeros_like(term))
            if self.topk_score is not None:
                sc = self.topk_score[:m, k : k + 1].float()
                if valid is not None:
                    sc = torch.where(valid[:, k : k + 1], sc, torch.zeros_like(sc))
                acc = torch.addcmul(acc, term, sc)
            else:
                acc = acc + term
        word = self.shared_live_row_word
        if word is not None:
            if word.dtype != torch.int32 or word.numel() != 1 or word.device != self.shared.device:
                raise ValueError(
                    f"shared_live_row_word must be one int32 on {self.shared.device}, "
                    f"got {word.numel()} {word.dtype} on {word.device}"
                )
            rows = m if self.shared_live_rows is None else int(self.shared_live_rows)
            if rows < 0:
                raise ValueError(f"shared_live_rows must be >= 0, got {rows}")
            # Compute live_rows_at on device without .item() so finalize stays CUDA-graph-safe.
            w = word.reshape(()).to(torch.int64)
            real = w & 0xFFFF
            reqs = (w >> 16) & 0xFFFF
            safe_reqs = reqs.clamp_min(1)
            rows_t = torch.full((), rows, dtype=torch.int64, device=self.shared.device)
            divisible = (rows_t % safe_reqs) == 0
            bound = torch.where(
                reqs == 0,
                torch.zeros_like(rows_t),
                torch.where((real >= reqs) | (~divisible), rows_t, (rows_t // safe_reqs) * real),
            )
            live_mask = (
                torch.arange(m, dtype=torch.int64, device=self.shared.device) < bound
            ).unsqueeze(1)
            if self.single_round:
                return torch.where(live_mask, acc + self.shared.float(), acc).to(self.shared.dtype)
            routed_bf = acc.to(self.shared.dtype)
            return torch.where(
                live_mask,
                (self.shared.float() + routed_bf.float()).to(self.shared.dtype),
                routed_bf,
            )
        if self.single_round:
            return (acc + self.shared.float()).to(self.shared.dtype)
        return (self.shared.float() + acc.to(self.shared.dtype).float()).to(self.shared.dtype)


@dataclass
class MoeUnfinalized:
    """A TP rank's MoE output before the top-k combine (``do_finalize=False``).

    ``fc2`` [P, H] holds the permuted expert rows, ``perm`` [M, top_k] int32 maps each
    (token, k) to its row (-1: not on this rank), ``scales`` [M, top_k] are the routing weights
    and ``shared`` [M, H] is the shared-expert output.

    ``lamport``: ``fc2`` is a Lamport FC2 buffer the boundary polls and resets; ``shared`` is complete at its start.
    """

    shared: torch.Tensor
    fc2: torch.Tensor
    scales: torch.Tensor
    perm: torch.Tensor
    lamport: bool = False

    @property
    def shape(self):
        return self.shared.shape

    def finalize(self) -> torch.Tensor:
        """The rank's partial MoE output (FP32 combine, one BF16 rounding)."""
        perm = self.perm.long()
        valid = (perm >= 0).unsqueeze(-1)
        rows = self.fc2[perm.clamp(min=0)].float() * valid
        routed = (rows * self.scales.float().unsqueeze(-1)).sum(1)
        return (routed + self.shared.float()).to(self.shared.dtype)


# Rows up to which the attention's o_b runs inside the all-reduce boundary: one MMA row tile.
_OB_BOUNDARY_MAX_ROWS = 16


@dataclass
class ObUnprojected:
    """A TP rank's attention output before its row-parallel small-M MXFP8 ``o_b`` projection; the
    all-reduce boundary that follows projects, all-reduces and finishes it in one launch."""

    o_lat: torch.Tensor
    weight: torch.Tensor
    scale_lin: torch.Tensor
    k_warps: int

    @property
    def shape(self):
        return torch.Size((self.o_lat.shape[0], self.weight.shape[0]))


def ob_boundary_enabled(rows: int) -> bool:
    """Whether a decode boundary of ``rows`` rows takes the attention's ``o_b`` into its launch."""
    return 0 < rows <= _OB_BOUNDARY_MAX_ROWS and is_sm_100f()


def ob_projection_deferrable(
    rows: int, weight: torch.Tensor, scale_lin: torch.Tensor | None
) -> bool:
    """Whether :func:`defer_ob_projection` defers a ``rows``-row BF16 projection by ``weight`` with
    its linear [N, K/32] UE8M0 scales ``scale_lin``."""
    if (
        scale_lin is None
        or weight.dtype != torch.float8_e4m3fn
        or scale_lin.dtype != torch.uint8
        or scale_lin.shape != (weight.shape[0], weight.shape[1] // 32)
        or not scale_lin.is_contiguous()
    ):
        return False
    return 0 < rows <= _OB_BOUNDARY_MAX_ROWS and ob_boundary_fits(weight)


def defer_ob_projection(
    o_lat: torch.Tensor, weight: torch.Tensor, scale_lin: torch.Tensor | None
) -> ObUnprojected | None:
    """``mxfp8_lowm_linear(o_lat, weight, scale)`` deferred to the boundary, or None where the fused launch
    cannot reproduce it; ``scale_lin`` is the linear [N, K/32] UE8M0 layout."""
    from ..low_m_gemm import default_k_warps

    rows, k = o_lat.shape
    if (
        o_lat.dtype != torch.bfloat16
        or weight.shape[1] != k
        or not ob_projection_deferrable(rows, weight, scale_lin)
    ):
        return None
    return ObUnprojected(o_lat.contiguous(), weight, scale_lin, default_k_warps(k))


def ob_boundary_fits(weight: torch.Tensor) -> bool:
    """Whether the fused launch tiles an ``o_b`` shard of ``weight``'s shape."""
    from ..low_m_gemm import default_k_warps

    n, k = weight.shape
    k_warps = default_k_warps(k)
    return k_warps in (2, 4) and _ob_tiles(n, k, k_warps)


@functools.lru_cache(maxsize=None)
def _ob_tiles(hidden: int, k: int, k_warps: int) -> bool:
    from ...kernels.blackwell.mhc.mhc_ob_boundary import ob_boundary_tiles

    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    return ob_boundary_tiles(hidden, k, k_warps, props.shared_memory_per_block_optin)


@functools.lru_cache(maxsize=None)
def _compiled_ob_boundary(
    m: int,
    hidden: int,
    k: int,
    k_warps: int,
    norm_eps: float,
    nranks: int,
    use_pdl: bool,
    mnnvl: bool,
    quant: str | None,
    mbar_exchange: bool,
    bf16_dequant: bool,
):
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute

    from ...kernels.blackwell.mhc.mhc_ob_boundary import ObAllReduceBoundaryKernel

    kernel = ObAllReduceBoundaryKernel(
        hidden=hidden,
        k_extent=k,
        num_rows=m,
        k_warps=k_warps,
        norm_eps=norm_eps,
        nranks=nranks,
        use_pdl=use_pdl,
        mnnvl=mnnvl,
        quant=quant,
        mbar_exchange=mbar_exchange,
        bf16_dequant=bf16_dequant,
    )
    dev = torch.device("cuda")
    a = torch.empty((m, k), dtype=torch.bfloat16, device=dev)
    b = torch.empty((hidden, k), dtype=torch.uint8, device=dev)
    s = torch.empty((hidden, k // 32), dtype=torch.uint8, device=dev)
    res = torch.empty((m, 4 * hidden), dtype=torch.bfloat16, device=dev)
    post = torch.empty((m, 4), dtype=torch.float32, device=dev)
    comb = torch.empty((m, 16), dtype=torch.float32, device=dev)
    pre = torch.empty((m, 4), dtype=torch.float32, device=dev)
    w = torch.empty((1, hidden), dtype=torch.bfloat16, device=dev)
    out = torch.empty((m, hidden), dtype=torch.bfloat16, device=dev)
    table = torch.empty((3 if mnnvl else nranks + 2,), dtype=torch.int64, device=dev)
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    return cute.compile(
        kernel,
        graph_safe_from_dlpack(a),
        graph_safe_from_dlpack(b),
        graph_safe_from_dlpack(s),
        graph_safe_from_dlpack(res),
        graph_safe_from_dlpack(post),
        graph_safe_from_dlpack(comb),
        graph_safe_from_dlpack(pre),
        graph_safe_from_dlpack(w),
        graph_safe_from_dlpack(res),
        graph_safe_from_dlpack(out),
        graph_safe_from_dlpack(table),
        cutlass.Int32(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        stream,
    )


@functools.lru_cache(maxsize=None)
def _placeholder_moe_operands(hidden: int, device_index: int):
    dev = torch.device("cuda", device_index)
    return (
        torch.zeros((1, hidden), dtype=torch.bfloat16, device=dev),
        torch.zeros((1, 1), dtype=torch.float32, device=dev),
        torch.full((1, 1), -1, dtype=torch.int32, device=dev),
        torch.zeros((1, hidden), dtype=torch.bfloat16, device=dev),
    )


_EARLY_CLEAR_LOGGED: set = set()


def _rsar_boundary(
    fc2, scales, perm, shared, res_flat, post, comb, pre, weight, res_out, out, table, norm_eps, m, hidden,
    allreduce, quant, l2_prefetch, use_pdl, fc2_lamport=False,
) -> bool:  # fmt: skip
    """The MoE-finalize boundary (rsar): SM107 (1..12 rows, 8 or 16 ranks), or six rows on an SM103 workspace with
    `sm103_six_rows`, within one BF16 ulp of the CuTe DSL boundary; False: not taken."""
    from ...kernels.blackwell.mhc import rsar

    topk = perm.shape[1]
    if not (
        allreduce.mnnvl
        and (
            m == 6 and hidden == rsar.HIDDEN and topk == 6
            if allreduce.sm103_six_rows
            else rsar.rsar_fits(allreduce.nranks, hidden, topk)
        )
        and 0 < m <= rsar.MAX_ROWS
        and quant is None
        and not l2_prefetch
        and scales.dtype in ((torch.bfloat16,) if fc2_lamport else (torch.bfloat16, torch.float32))
    ):
        return False
    scale_bf16 = scales.dtype == torch.bfloat16
    dev = (
        res_flat.device.index if res_flat.device.index is not None else torch.cuda.current_device()
    )
    early_routes = (
        allreduce.sm103_six_rows
        and allreduce.sm103_early_routes
        and scale_bf16
        and use_pdl
        and not fc2_lamport
    )
    if early_routes:
        from ...moe.fused_moe.trtllm_gen import decode_moe

        # A captured CuTe FC2 releases this launch after its own wait: the residual and routes are final.
        early_routes, _ = decode_moe.precedes(fc2)
    early_poll = early_routes and allreduce.sm103_early_poll
    if torch.cuda.is_current_stream_capturing() and not rsar.is_compiled(
        dev, allreduce.nranks, topk, scale_bf16, use_pdl, fc2_lamport, early_routes, early_poll
    ):
        return False
    rsar.rsar_forward(
        fc2, scales, perm, shared, res_flat, post, comb, pre, weight, res_out, out, table, float(norm_eps), m,
        allreduce.rank, allreduce.nranks, topk, scale_bf16, use_pdl, fc2_lamport, early_routes, early_poll,
    )  # fmt: skip
    if allreduce.sm103_six_rows and torch.cuda.is_current_stream_capturing():
        from tensorrt_llm.logger import logger

        logger.info_once(
            f"SM103 mHC captured the six-row TP{allreduce.nranks} MoE boundary with {scales.dtype} scales",
            key=f"sm103_tp{allreduce.nranks}_rsar",
        )
        if early_routes:
            logger.info_once(
                f"SM103 mHC captured the six-row TP{allreduce.nranks} MoE boundary's route loads behind CuTe FC2",
                key=f"sm103_tp{allreduce.nranks}_rsar_early_routes",
            )
        if early_poll:
            logger.info_once(
                "SM103 mHC captured the six-row TP16 MoE boundary's peer reads before its clear",
                key="sm103_tp16_rsar_early_poll",
            )
    return True


def _boundary_schedule_sm() -> bool:
    """Whether the all-reduce boundary takes its SM100-family schedule (SM100, SM103, SM107); same arithmetic."""
    return is_sm_100f()


def _early_clear(x_partial, allreduce, use_pdl: bool, m: int) -> bool:
    """Whether the MNNVL MoE-finalize boundary clears before its wait: only right behind a captured
    CuTe FC2, which starts it after its own wait."""
    if not (
        use_pdl
        and allreduce.mnnvl
        and isinstance(x_partial, MoeUnfinalized)
        and _boundary_schedule_sm()
    ):
        return False
    from ...moe.fused_moe.trtllm_gen import decode_moe

    ok, why = decode_moe.precedes(x_partial.fc2)
    if (m, why) not in _EARLY_CLEAR_LOGGED:
        _EARLY_CLEAR_LOGGED.add((m, why))
        from tensorrt_llm.logger import logger

        logger.debug(
            f"mHC MoE all-reduce boundary, {m} rows: early clear {'on' if ok else 'off'} ({why})"
        )
    return ok


@functools.lru_cache(maxsize=None)
def _compiled_allreduce_boundary(
    m: int,
    hidden: int,
    norm_eps: float,
    nranks: int,
    use_pdl: bool,
    moe: tuple | None = None,
    ctas_per_token: int = 1,
    mnnvl: bool = False,
    quant: str | None = None,
    mbar_exchange: bool = False,
    early_moe_rows: bool = False,
    early_clear: bool = False,
    own_slot: bool = False,
    handover_warp: bool = False,
    l2_prefetch: bool = False,
    store_residual: bool = True,
):
    """``moe`` = (fc2 rows, top_k, scale dtype) for the MoE-finalize input, None otherwise."""
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute

    from ...kernels.blackwell.mhc.mhc_split_boundary import MhcAllReduceBoundaryKernel

    kernel = MhcAllReduceBoundaryKernel(
        hidden=hidden,
        norm_eps=norm_eps,
        nranks=nranks,
        use_pdl=use_pdl,
        moe_topk=moe[1] if moe else 0,
        ctas_per_token=ctas_per_token,
        mnnvl=mnnvl,
        quant=quant,
        mbar_exchange=mbar_exchange,
        early_moe_rows=early_moe_rows,
        early_clear=early_clear,
        own_slot=own_slot,
        handover_warp=handover_warp,
        l2_prefetch=l2_prefetch,
        store_residual=store_residual,
    )
    dev = torch.device("cuda")
    x = torch.empty((m, hidden), dtype=torch.bfloat16, device=dev)
    res = torch.empty((m, 4 * hidden), dtype=torch.bfloat16, device=dev)
    post = torch.empty((m, 4), dtype=torch.float32, device=dev)
    comb = torch.empty((m, 16), dtype=torch.float32, device=dev)
    pre = torch.empty((m, 4), dtype=torch.float32, device=dev)
    w = torch.empty((1, hidden), dtype=torch.bfloat16, device=dev)
    table = torch.empty((3 if mnnvl else nranks + 2,), dtype=torch.int64, device=dev)
    if moe:
        rows, top_k, scale_dtype = moe
        fc2 = torch.empty((rows, hidden), dtype=torch.bfloat16, device=dev)
        scales = torch.empty((m, top_k), dtype=scale_dtype, device=dev)
        perm = torch.empty((m, top_k), dtype=torch.int32, device=dev)
        shared = x
    else:
        fc2, scales, perm, shared = _placeholder_moe_operands(hidden, torch.cuda.current_device())
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    return cute.compile(
        kernel,
        graph_safe_from_dlpack(x),
        graph_safe_from_dlpack(res),
        graph_safe_from_dlpack(post),
        graph_safe_from_dlpack(comb),
        graph_safe_from_dlpack(pre),
        graph_safe_from_dlpack(w),
        graph_safe_from_dlpack(res),
        graph_safe_from_dlpack(x),
        graph_safe_from_dlpack(table),
        cutlass.Int32(0),
        graph_safe_from_dlpack(fc2),
        graph_safe_from_dlpack(scales),
        graph_safe_from_dlpack(perm),
        graph_safe_from_dlpack(shared),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        stream,
    )


def mhc_allreduce_post_collapse_norm(
    x_partial: "torch.Tensor | MoeUnfinalized | ObUnprojected",
    residual_prev: torch.Tensor,
    post_mix_prev: torch.Tensor,
    comb_mix_prev: torch.Tensor,
    pre_mix: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float,
    allreduce: "LamportAllReduce | MnnvlLamportAllReduce",
    mxfp8: bool = False,
    nvfp4_scale: torch.Tensor | None = None,
    l2_prefetch: tuple[torch.Tensor, ...] = (),
    *,
    store_residual: bool = True,
) -> tuple[torch.Tensor, ...]:
    """:func:`mhc_post_collapse_norm` of the TP sum of ``x_partial`` (one-shot all-reduce in-kernel).

    The sum is the library one-shot all-reduce's (FP32 accumulation in rank order, BF16 result),
    so the outputs equal ``mhc_post_collapse_norm(allreduce(x_partial), ...)`` bit for bit. A
    :class:`MoeUnfinalized` partial is finalized in the same launch (``x_partial.finalize()``,
    up to the FP32 summation order). An :class:`ObUnprojected` partial (:func:`defer_ob_projection`) is
    projected in the same launch. ``mxfp8`` / ``nvfp4_scale`` add a quantized copy of the
    normalized output as :func:`mhc_post_collapse_norm` does. Up to two contiguous
    ``l2_prefetch`` tensors (sizes multiples of 16 bytes) are read into L2 by the launch, for a
    later kernel.
    With ``store_residual=False``, the first output has zero rows. The collapse
    still rounds each updated residual stream to BF16 before accumulating.
    """
    import cuda.bindings.driver as cuda
    import cutlass

    m, mult, hidden = residual_prev.shape
    assert mult == 4 and residual_prev.dtype == torch.bfloat16
    res_flat = residual_prev.reshape(m, mult * hidden).contiguous()
    if isinstance(x_partial, ObUnprojected):
        assert not l2_prefetch, "the fused o_b boundary takes no L2 prefetch"
        return _ob_allreduce_post_collapse_norm(
            x_partial,
            res_flat,
            post_mix_prev,
            comb_mix_prev,
            pre_mix,
            norm_weight,
            norm_eps,
            allreduce,
            mxfp8,
            nvfp4_scale,
        )
    moe_key = None
    if isinstance(x_partial, MoeUnfinalized):
        fc2 = x_partial.fc2
        scales = x_partial.scales
        perm = x_partial.perm
        shared = x_partial.shared
        assert fc2.dtype == torch.bfloat16 and fc2.shape[-1] == hidden and fc2.is_contiguous()
        assert perm.dtype == torch.int32 and perm.shape[0] == m and perm.is_contiguous()
        assert scales.shape == perm.shape and scales.is_contiguous()
        assert shared.dtype == torch.bfloat16 and shared.is_contiguous()
        assert not x_partial.lamport or fc2.data_ptr() % 16 == 0, "Lamport rows are polled in place"
        moe_key = (fc2.shape[0], perm.shape[1], scales.dtype)
        x = shared.view(m, hidden)
    else:
        x = x_partial.reshape(m, hidden).to(torch.bfloat16).contiguous()
        fc2, scales, perm, shared = _placeholder_moe_operands(hidden, x.device.index)
    lamport = moe_key is not None and x_partial.lamport
    pre = pre_mix.reshape(m, mult).to(torch.float32).contiguous()
    post = post_mix_prev.reshape(m, mult).to(torch.float32).contiguous()
    comb = comb_mix_prev.reshape(m, mult * mult).to(torch.float32).contiguous()
    weight = norm_weight.to(torch.bfloat16).contiguous().view(1, hidden)
    out = torch.empty((m, hidden), dtype=torch.bfloat16, device=residual_prev.device)
    res_out = torch.empty_like(res_flat) if store_residual else res_flat
    quant, quantized, scale_addr = _quantized_outputs(m, hidden, out.device, mxfp8, nvfp4_scale)
    table = allreduce.prepare(allreduce.nranks * m * hidden * res_flat.element_size())
    # A contiguous offset view can still violate the compiled kernel's 16-byte alignment.
    res_flat, post, comb, pre, weight, fc2, scales, perm, shared = [
        t.clone() if t.data_ptr() % 16 else t
        for t in (res_flat, post, comb, pre, weight, fc2, scales, perm, shared)
    ]
    # Unfinalized MoE uses shared as x too; keep the alias to avoid a second copy.
    x = shared.view(m, hidden) if moe_key is not None else (x.clone() if x.data_ptr() % 16 else x)
    use_pdl = get_env_enable_pdl()
    if moe_key is not None and store_residual and _rsar_boundary(
        fc2, scales, perm, shared, res_flat, post, comb, pre, weight, res_out, out, table, norm_eps, m, hidden,
        allreduce, quant, l2_prefetch, use_pdl, lamport,
    ):  # fmt: skip
        return res_out.view(m, mult, hidden), out
    fn = _compiled_allreduce_boundary(
        m,
        hidden,
        float(norm_eps),
        allreduce.nranks,
        use_pdl,
        moe_key,
        # A cluster of 4 CTAs per token for the smallest batches, when the token's warps
        # (8 channels per thread) split evenly over them.
        4 if m <= 12 and hidden % (4 * 32 * 8) == 0 else 1,
        mnnvl=allreduce.mnnvl,
        quant=quant,
        mbar_exchange=_boundary_schedule_sm(),
        early_moe_rows=_boundary_schedule_sm(),
        early_clear=_early_clear(x_partial, allreduce, use_pdl, m),
        own_slot=is_blackwell_datacenter(),
        handover_warp=_boundary_schedule_sm(),
        l2_prefetch=bool(l2_prefetch),
        store_residual=store_residual,
    )
    regions = [(t.data_ptr(), t.numel() * t.element_size()) for t in l2_prefetch] + [(0, 0)] * 2
    assert len(l2_prefetch) <= 2 and all(
        t.is_contiguous() and n % 16 == 0 for t, (_, n) in zip(l2_prefetch, regions)
    )
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    fn(
        graph_safe_from_dlpack(x),
        graph_safe_from_dlpack(res_flat),
        graph_safe_from_dlpack(post),
        graph_safe_from_dlpack(comb),
        graph_safe_from_dlpack(pre),
        graph_safe_from_dlpack(weight),
        graph_safe_from_dlpack(res_out),
        graph_safe_from_dlpack(out),
        graph_safe_from_dlpack(table),
        cutlass.Int32(allreduce.rank),
        graph_safe_from_dlpack(fc2),
        graph_safe_from_dlpack(scales),
        graph_safe_from_dlpack(perm),
        graph_safe_from_dlpack(shared),
        cutlass.Int64(quantized[0].data_ptr() if quant else 0),
        cutlass.Int64(quantized[1].data_ptr() if quant else 0),
        cutlass.Int64(scale_addr),
        cutlass.Int64(regions[0][0]),
        cutlass.Int64(regions[0][1]),
        cutlass.Int64(regions[1][0]),
        cutlass.Int64(regions[1][1]),
        stream,
    )
    # this kernel read the Lamport rows after its wait: hand them back to the next FC2 behind it
    if lamport:
        fc2.view(torch.int16).fill_(-1)
    residual = res_out.view(m, mult, hidden)
    if not store_residual:
        residual = residual[:0]
    if quant:
        return residual, out, quantized
    return residual, out


_OBAR_LOGGED: set = set()


def _obar_boundary(
    x_partial, m, hidden, k, res_flat, post, comb, pre, weight, res_out, out, quant, quantized, scale_addr,
    norm_eps, allreduce,
) -> bool:  # fmt: skip
    """The deferred-O-B boundary (obar) on ``obar_ring``: SM107 (1..6 rows, 2, 4 or 8 ranks), or six rows with the NVFP4
    copy on an SM103 workspace with `sm103_six_rows`, else False; its O-B splits K over 4 warps on SM107 and 2 on SM103
    (another FP32 order than the low-M GEMM)."""
    from ...kernels.blackwell.mhc import obar_sm107 as obar

    ring = allreduce.obar_ring if allreduce.mnnvl else None
    if not (
        ring is not None
        and (
            m == 6 and hidden == obar.HIDDEN and k == obar.K and quant == "nvfp4"
            if allreduce.sm103_six_rows
            else obar.obar_fits(allreduce.nranks, hidden, k)
        )
        and 1 <= m <= obar.MAX_ROWS
        and res_flat.shape[1] == 4 * hidden
        and quant in (None, "nvfp4")
        and x_partial.weight.dtype == torch.float8_e4m3fn
        and x_partial.scale_lin.dtype == torch.uint8
        and tuple(x_partial.scale_lin.shape) == (hidden, k // 32)
        and x_partial.weight.is_contiguous()
        and x_partial.scale_lin.is_contiguous()
        and x_partial.o_lat.data_ptr() % 32 == 0
        and all(
            t.data_ptr() % 16 == 0
            for t in (x_partial.weight, res_flat, post, comb, pre, weight, res_out, out)
        )
    ):
        return False
    dev = (
        res_flat.device.index if res_flat.device.index is not None else torch.cuda.current_device()
    )
    q_mode = 2 if quant == "nvfp4" else 0
    early_reads = allreduce.sm103_six_rows and allreduce.sm103_ob_early_reads
    if not obar.is_compiled(dev, allreduce.nranks, q_mode, early_reads):
        return False
    obar.obar_forward(
        x_partial.o_lat, x_partial.weight.view(torch.uint8), x_partial.scale_lin, res_flat, post, comb, pre,
        weight, res_out, out, quantized[0].data_ptr() if q_mode else 0, quantized[1].data_ptr() if q_mode else 0,
        int(scale_addr), q_mode, ring["uc"].data_ptr(), ring["mc"].data_ptr(), ring["slot_bytes"], ring["state"],
        float(norm_eps), int(allreduce.rank), int(allreduce.nranks), _ENABLE_PDL, early_reads,
    )  # fmt: skip
    if allreduce.sm103_six_rows and torch.cuda.is_current_stream_capturing():
        from tensorrt_llm.logger import logger

        logger.info_once("SM103 mHC captured the six-row TP8 O-B boundary", key="sm103_tp8_obar")
        if early_reads:
            logger.info_once(
                "SM103 mHC captured the six-row TP8 O-B boundary's peer reads before its clear",
                key="sm103_tp8_obar_early_reads",
            )
    key = (m, allreduce.nranks, quant)
    if key not in _OBAR_LOGGED:
        _OBAR_LOGGED.add(key)
        from tensorrt_llm.logger import logger

        logger.info(
            f"mHC fused O-B boundary (SM{get_sm_version()}): {m} rows, {allreduce.nranks} ranks, "
            f"quant {quant}: engaged"
        )
    return True


def _ob_allreduce_post_collapse_norm(
    x_partial: ObUnprojected,
    res_flat: torch.Tensor,
    post_mix_prev: torch.Tensor,
    comb_mix_prev: torch.Tensor,
    pre_mix: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float,
    allreduce: "LamportAllReduce | MnnvlLamportAllReduce",
    mxfp8: bool,
    nvfp4_scale: torch.Tensor | None,
) -> tuple[torch.Tensor, ...]:
    """``mhc_allreduce_post_collapse_norm`` of ``o_b(o_lat)``, the projection in the same launch."""
    import cuda.bindings.driver as cuda
    import cutlass

    from ..low_m_gemm import lowm_mma_options

    m, k = x_partial.o_lat.shape
    hidden = x_partial.weight.shape[0]
    mult = res_flat.shape[1] // hidden
    pre = pre_mix.reshape(m, mult).to(torch.float32).contiguous()
    post = post_mix_prev.reshape(m, mult).to(torch.float32).contiguous()
    comb = comb_mix_prev.reshape(m, mult * mult).to(torch.float32).contiguous()
    weight = norm_weight.to(torch.bfloat16).contiguous().view(1, hidden)
    out = torch.empty((m, hidden), dtype=torch.bfloat16, device=res_flat.device)
    res_out = torch.empty_like(res_flat)
    quant, quantized, scale_addr = _quantized_outputs(m, hidden, out.device, mxfp8, nvfp4_scale)
    table = allreduce.prepare(allreduce.nranks * m * hidden * res_flat.element_size())
    if mult == 4 and _obar_boundary(
        x_partial, m, hidden, k, res_flat, post, comb, pre, weight, res_out, out, quant, quantized, scale_addr,
        norm_eps, allreduce,
    ):  # fmt: skip
        if quant:
            return res_out.view(m, mult, hidden), out, quantized
        return res_out.view(m, mult, hidden), out
    fn = _compiled_ob_boundary(
        m,
        hidden,
        k,
        x_partial.k_warps,
        float(norm_eps),
        allreduce.nranks,
        _ENABLE_PDL,
        allreduce.mnnvl,
        quant,
        is_sm_100f(),
        lowm_mma_options()[0],
    )
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    fn(
        graph_safe_from_dlpack(x_partial.o_lat),
        graph_safe_from_dlpack(x_partial.weight.view(torch.uint8)),
        graph_safe_from_dlpack(x_partial.scale_lin),
        graph_safe_from_dlpack(res_flat),
        graph_safe_from_dlpack(post),
        graph_safe_from_dlpack(comb),
        graph_safe_from_dlpack(pre),
        graph_safe_from_dlpack(weight),
        graph_safe_from_dlpack(res_out),
        graph_safe_from_dlpack(out),
        graph_safe_from_dlpack(table),
        cutlass.Int32(allreduce.rank),
        cutlass.Int64(quantized[0].data_ptr() if quant else 0),
        cutlass.Int64(quantized[1].data_ptr() if quant else 0),
        cutlass.Int64(scale_addr),
        stream,
    )
    if quant:
        return res_out.view(m, mult, hidden), out, quantized
    return res_out.view(m, mult, hidden), out


def mhc_post_update(
    x: torch.Tensor | MoeSharedAdd,
    residual_prev: torch.Tensor,
    post_mix: torch.Tensor,
    comb_mix: torch.Tensor,
) -> torch.Tensor:
    """``mhc_post_mapping_cuda`` (``post[j] * x + sum_k comb[k][j] * residual[k]``, BF16) as one
    launch of the critical half without its collapse: the same bits, ``[M, 4, H]``. ``x`` may be a
    :class:`MoeSharedAdd`: its BF16 ``shared + routed`` add (``torch.add``'s bits) runs in the same launch."""
    m, mult, hidden = residual_prev.shape
    assert mult == 4 and residual_prev.dtype == torch.bfloat16
    res_flat = residual_prev.reshape(m, mult * hidden).contiguous()
    fold_mode: FoldMode | None = None
    rows_addr = 0
    routed = None  # kept alive through the raw-pointer launch
    if isinstance(x, MoeSharedAdd):
        routed = x.routed.reshape(m, hidden).contiguous()
        if routed.data_ptr() % 16:
            routed = routed.clone()
        rows_addr, fold_mode, x = routed.data_ptr(), "shared_add", x.shared
    x = x.reshape(m, hidden).contiguous()
    if x.data_ptr() % 16:
        x = x.clone()
    post = post_mix.reshape(m, mult).to(torch.float32).contiguous()
    comb = comb_mix.reshape(m, mult * mult).to(torch.float32).contiguous()
    res_out = torch.empty_like(res_flat)
    fn = _compiled_post_collapse_norm(
        hidden,
        0.0,
        True,
        get_env_enable_pdl(),
        None,
        collapse=False,
        vectors=_vectors(m, hidden),
        fold_mode=fold_mode,
    )
    # pre / weight / out are unused without the collapse.
    fn(x, res_flat, post, comb, post, x[:1], res_out, x, 0, 0, 0, rows_addr, 0, 0, 0, 0, 0, 0, 0)
    del routed
    return res_out.view(m, mult, hidden)


def mhc_post_collapse_norm(
    x_prev: torch.Tensor | MoeCombinePlane | MoeSharedAdd | _MoeRowsInput | None,
    residual_prev: torch.Tensor,
    post_mix_prev: torch.Tensor | None,
    comb_mix_prev: torch.Tensor | None,
    pre_mix: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float,
    mxfp8: bool = False,
    nvfp4_scale: torch.Tensor | None = None,
    residual_after_wait: bool = False,
    l2_prefetch: tuple[torch.Tensor, ...] = (),
    skip_bf16: bool = False,
    out_sq_buf: torch.Tensor | None = None,
    streamk_layout: StreamKLayout | None = None,
    allow_rms_reorder: bool = False,
) -> tuple[torch.Tensor, ...]:
    """Critical half of a lagged mHC boundary.

    ``residual_prev`` is ``[M, 4, H]`` bf16 and ``pre_mix`` the previous sublayer's ``[M, 4]``
    pre gates. With ``x_prev`` (``[M, H]`` bf16), ``post_mix_prev`` (``[M, 4]``) and
    ``comb_mix_prev`` (``[M, 4, 4]``) the previous sublayer's post update is applied first;
    with ``x_prev=None`` ``residual_prev`` is the boundary's residual as is.

    Returns ``(residual, layer_input)``: the boundary's residual ``[M, 4, H]`` (``residual_prev``
    itself without a post update) and ``rmsnorm(sum_j pre[j] * residual[:, j], norm_weight)``
    (when ``skip_bf16=True`` with ``mxfp8=True`` on the SM103 Cluster path, BF16 ``layer_input``
    is intentionally left unwritten and only the quantized MXFP8 output is valid).
    With ``mxfp8`` a third element holds ``torch.ops.trtllm.mxfp8_quantize(layer_input, True)``
    (padding rows' scales in the 128x4 swizzled layout are zeroed in-kernel on the CuTe DSL path
    and left unwritten on the SM103 C++ Cluster path);
    with an FP32 ``nvfp4_scale [1]`` it holds ``fp4_quantize(layer_input, nvfp4_scale, 16, False,
    False)``. With a post update the kernel reads ``residual_prev`` before its
    programmatic-dependency wait unless ``residual_after_wait`` (see ``mHC.split_hc_lagged``).
    ``l2_prefetch`` accepts up to two contiguous tensors to pull into L2 before the PDL wait.
    ``x_prev`` may also be a :class:`MoeCombinePlane`, :class:`MoeSharedAdd`, or an un-reduced MoE
    output with ``rows`` ``[M, k, H]`` (contiguous per token) and ``shared`` ``[M, H]`` BF16.
    When ``out_sq_buf`` (1D FP32 CUDA tensor on ``residual_prev``'s device with ``>= M`` elements)
    is supplied, the per-token sum of squares of the updated residual stream is written into
    ``out_sq_buf[:M]`` on both paths; strided ``out_sq_buf`` views route through the CuTe DSL
    fallback so stride semantics stay exact.

    By default, a materialized input uses the same RMS reduction order as its folded form.
    A plain MXFP8 boundary can set ``allow_rms_reorder`` to use a different FP32 reduction tree.
    """
    m, mult, hidden = residual_prev.shape
    assert mult == 4 and residual_prev.dtype == torch.bfloat16
    if skip_bf16 and not mxfp8:
        raise ValueError("mhc_post_collapse_norm: skip_bf16=True requires mxfp8=True")
    if out_sq_buf is not None:
        if (
            not out_sq_buf.is_cuda
            or out_sq_buf.device != residual_prev.device
            or out_sq_buf.dtype != torch.float32
            or out_sq_buf.ndim != 1
            or out_sq_buf.shape[0] < m
        ):
            raise ValueError(
                "out_sq_buf must be a 1D FP32 CUDA tensor on residual_prev's device with >= M elements"
            )
    post_update = x_prev is not None
    res_flat = residual_prev.reshape(m, mult * hidden).contiguous()
    pre = pre_mix.reshape(m, mult).to(torch.float32).contiguous()
    weight = norm_weight.to(torch.bfloat16).contiguous().view(1, hidden)
    out = torch.empty((m, hidden), dtype=torch.bfloat16, device=residual_prev.device)

    moe_rows = 0
    fold_mode: FoldMode | None = None
    fold_topk = 0
    fold_scores = False
    fold_num_experts = 0
    fold_idx_i32 = False
    fold_shared_live_rows = False
    rows_addr = 0
    scores_addr = 0
    idx_addr = 0
    plane_row_bytes = 0
    plane_k_bytes = 0
    idx_row_elems = 0
    shared_live_word_addr = 0
    shared_live_rows = 0
    # Keep temporary aligned tensors alive through the raw-pointer kernel launch.
    routed_buf: torch.Tensor | None = None
    x_src: torch.Tensor | None = None

    if isinstance(x_prev, MoeCombinePlane):
        spec = x_prev.fold_spec(m, hidden, residual_prev.device)
        if spec is None:
            x_src = x_prev.finalize()
        else:
            (
                fold_mode,
                fold_topk,
                fold_scores,
                fold_num_experts,
                fold_idx_i32,
                fold_shared_live_rows,
            ) = spec
            plane = x_prev.combine_plane
            rows_addr = plane.data_ptr()
            plane_row_bytes = int(plane.stride(0)) * 2
            plane_k_bytes = int(plane.stride(1)) * 2
            if fold_scores:
                assert x_prev.topk_score is not None
                scores_addr = x_prev.topk_score.data_ptr()
            if fold_num_experts > 0:
                assert x_prev.topk_idx is not None
                idx_addr = x_prev.topk_idx.data_ptr()
                idx_row_elems = int(x_prev.topk_idx.stride(0))
            if fold_shared_live_rows:
                assert x_prev.shared_live_row_word is not None
                shared_live_word_addr = x_prev.shared_live_row_word.data_ptr()
                shared_live_rows = (
                    m if x_prev.shared_live_rows is None else int(x_prev.shared_live_rows)
                )
            x_src = x_prev.shared
    elif isinstance(x_prev, MoeSharedAdd):
        routed = x_prev.routed
        if (
            routed.dtype != torch.bfloat16
            or routed.device != residual_prev.device
            or routed.numel() != m * hidden
        ):
            raise ValueError(
                f"MoeSharedAdd.routed must be BF16 with {m * hidden} elements on {residual_prev.device}, "
                f"got dtype={routed.dtype}, shape={tuple(routed.shape)}, device={routed.device}"
            )
        routed_buf = routed.reshape(m, hidden).contiguous()
        if routed_buf.data_ptr() % 16:
            routed_buf = routed_buf.clone()
        rows_addr = routed_buf.data_ptr()
        fold_mode = "shared_add"
        x_src = x_prev.shared
    elif isinstance(x_prev, _MoeRowsInput) and x_prev.rows is not None:
        if x_prev.shared is None:
            x_src = x_prev.finalize()
        else:
            rows = x_prev.rows
            assert rows.dtype == torch.bfloat16 and rows.shape[0] == m and rows.shape[2] == hidden
            assert rows.stride(2) == 1 and rows.stride(1) == hidden
            assert rows.stride(0) == rows.shape[1] * hidden
            moe_rows = int(rows.shape[1])
            rows_addr = rows.data_ptr()
            x_src = x_prev.shared
    elif isinstance(x_prev, torch.Tensor):
        x_src = x_prev

    if post_update:
        assert isinstance(x_src, torch.Tensor)
        assert post_mix_prev is not None and comb_mix_prev is not None
        if streamk_layout:
            assert streamk_layout.rows == m and x_src.dtype == torch.float32
            assert x_src.shape == (streamk_layout.max_planes, m, hidden)
            x = x_src.reshape(streamk_layout.max_planes * m, hidden).contiguous()
        else:
            x = x_src.reshape(m, hidden).contiguous()
        if x.data_ptr() % 16:
            x = x.clone()
        post = post_mix_prev.reshape(m, mult).to(torch.float32).contiguous()
        comb = comb_mix_prev.reshape(m, mult * mult).to(torch.float32).contiguous()
        res_out = torch.empty_like(res_flat)
    else:
        # Unused operands of the collapse-only variant (shapes must match the compiled ones).
        x = out
        post = pre
        comb = pre.new_empty((m, mult * mult))
        res_out = res_flat

    quant, quantized, scale_addr = _quantized_outputs(m, hidden, out.device, mxfp8, nvfp4_scale)

    # SM103 post-update uses hardware clusters at H=5120 and M<=48 or TMA for eligible M=32 folds.
    # M=128 TMA folds materialize BF16. CuTe provides the optional FP32 sum of squares.
    mid_tma_fold = (
        m == 128
        and norm_eps >= 2.0**-126
        and quant in (None, "mxfp8")
        and not skip_bf16
        and out_sq_buf is None
        and (fold_mode == "shared_add" or fold_topk == 6)
    )
    # Folds outside these shapes stay on CuTe. Calls without a fold can also use SM103 v256
    # for out_sq_buf or l2_prefetch (within 1 BF16 ULP of CuTe).
    sm103_prefer = (
        (m <= 48 and hidden == 5120 and post_update)
        or (fold_mode is not None and not fold_shared_live_rows)
        or out_sq_buf is not None
        or bool(l2_prefetch)
    )
    use_sm103 = (
        sm103_prefer
        and not streamk_layout
        and _sm103_mhc_supported()
        and m > 0
        and hidden in (4096, 5120, 7168)
        and quant in (None, "mxfp8", "nvfp4")
        and moe_rows == 0
        and res_flat.data_ptr() % 32 == 0
        and res_out.data_ptr() % 32 == 0
        and weight.data_ptr() % 32 == 0
        and out.data_ptr() % 32 == 0
        and x.data_ptr() % 32 == 0
        and pre.data_ptr() % 16 == 0
        and post.data_ptr() % 16 == 0
        and comb.data_ptr() % 16 == 0
        and (out_sq_buf is None or out_sq_buf.is_contiguous())
        and (
            fold_mode is None
            or (
                not fold_shared_live_rows
                and fold_mode in ("bf16", "bf16_two", "shared_add")
                and post_update
                and hidden == 5120
                and (m <= 48 or (mid_tma_fold and _vectors(m, hidden) == 1))
                and rows_addr % 16 == 0
            )
        )
    )
    if use_sm103:
        if l2_prefetch:
            pf0_addr = l2_prefetch[0].data_ptr()
            pf0_bytes = l2_prefetch[0].numel() * l2_prefetch[0].element_size()
            if len(l2_prefetch) > 1:
                pf1_addr = l2_prefetch[1].data_ptr()
                pf1_bytes = l2_prefetch[1].numel() * l2_prefetch[1].element_size()
            else:
                pf1_addr = pf1_bytes = 0
        else:
            pf0_addr = pf0_bytes = pf1_addr = pf1_bytes = 0
        if quant is None:
            qmode = 0
        elif quant == "mxfp8":
            qmode = 2 if skip_bf16 else 1
        else:
            qmode = 3
        torch.ops.trtllm.mhc_post_collapse_norm_sm103(
            x,
            res_flat,
            post,
            comb,
            pre,
            weight,
            res_out,
            out,
            quantized[0].data_ptr() if quant else 0,
            quantized[1].data_ptr() if quant else 0,
            scale_addr,
            out_sq_buf.data_ptr() if out_sq_buf is not None else 0,
            rows_addr,
            scores_addr,
            idx_addr,
            plane_row_bytes,
            plane_k_bytes,
            idx_row_elems,
            pf0_addr,
            pf0_bytes,
            pf1_addr,
            pf1_bytes,
            float(norm_eps),
            _FOLD_MODE_CODE[fold_mode],
            fold_topk,
            fold_num_experts,
            post_update,
            fold_scores,
            fold_idx_i32,
            qmode,
            residual_after_wait,
            0,
            get_env_enable_pdl(),
        )
        del routed_buf
        if quant:
            return res_out.view(m, mult, hidden), out, quantized
        return res_out.view(m, mult, hidden), out

    vectors = _vectors(
        m,
        hidden,
        allow_rms_reorder=(
            allow_rms_reorder
            and quant == "mxfp8"
            and isinstance(x_prev, torch.Tensor)
            and streamk_layout is None
        ),
    )
    staged_ctas = 0
    if (
        vectors == 4
        and post_update
        and moe_rows == 0
        and fold_mode in (None, "shared_add")
        and streamk_layout is None
    ):
        staged_ctas = _staged_ctas(m, hidden, fold_mode == "shared_add")
    fn = _compiled_post_collapse_norm(
        hidden,
        float(norm_eps),
        post_update,
        get_env_enable_pdl(),
        quant,
        vectors=vectors,
        residual_after_wait=residual_after_wait,
        moe_rows=moe_rows,
        fold_mode=fold_mode,
        fold_topk=fold_topk,
        fold_scores=fold_scores,
        fold_num_experts=fold_num_experts,
        fold_idx_i32=fold_idx_i32,
        fold_shared_live_rows=fold_shared_live_rows,
        l2_residual=True,
        streamk_layout=streamk_layout,
        staged_ctas=staged_ctas,
    )
    fn(
        x,
        res_flat,
        post,
        comb,
        pre,
        weight,
        res_out,
        out,
        quantized[0].data_ptr() if quant else 0,
        quantized[1].data_ptr() if quant else 0,
        scale_addr,
        rows_addr,
        scores_addr,
        idx_addr,
        plane_row_bytes,
        plane_k_bytes,
        idx_row_elems,
        shared_live_word_addr,
        shared_live_rows,
    )
    if out_sq_buf is not None:
        out_sq_buf[:m].copy_(res_out.float().square().sum(dim=-1))
    if quant:
        return res_out.view(m, mult, hidden), out, quantized
    return res_out.view(m, mult, hidden), out

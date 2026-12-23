# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Low-latency TP all-reduce + residual + RMSNorm for decode (M <= 8 tokens) over a multicast mapping.

    partial = bf16(x + x2)                           (optional second input, e.g. shared + routed experts)
    updated = bf16(residual + sum_r partial_r)      (ranks summed in FP32, rank order)
    normed  = bf16(updated * rsqrt(mean(updated^2) + eps) * w)

One cluster of CLUSTER CTAs per token; CTA c owns columns [c * H / CLUSTER, ...), one 16-byte chunk (8 BF16)
per thread. Each CTA pushes its slice of this rank's partial through the multicast mapping (one store lands in
every rank's buffer), releases dependents, polls its own buffer until all ranks' slices arrived, sums them, adds
the residual and reduces the RMS statistic across the cluster through DSMEM.

Exchange protocol as in the K3 sandwich: int32 words, 0x80000000 = empty (pushed -0.0 halves become +0.0), each
CTA keeps a call counter whose parity selects the buffer half, readers re-arm the words they read. All ranks of
the TP group must issue the same calls in the same stream order.

The workspace holds two exchange sets. With prepushed 3 two producers pushed this rank's x (set A) and x2 (set B),
e.g. the routed experts' finalize and the shared expert's down projection, and the kernel forms bf16(x + x2) per
rank from the two slots, exactly as the unpushed path does.

Producers that push (the o_proj / shared-expert GEMV ``ar`` tuple, the routed-expert engine's ``arp`` descriptor) are
pointed at a bucket's exchange by its ``mc`` address, ``flags_for(8)`` counters, ``rank``, ``world_size`` and
``max_tokens``; ``get_workspace`` and ``_bucket`` select it.

The kernel is ``family_ops().minimax_m3_mc_allreduce_norm``, reached through the ``ops/comm`` entries
``m3_mc_allreduce_norm`` and ``m3_mc_finalize_allreduce_norm``; this module owns the workspaces, the bucket and
epilogue-option choice and the MXFP8 publication.
"""

import functools
from dataclasses import dataclass
from typing import Any

import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.native import family_ops

from ..ops.comm.m3_mc_allreduce_norm import m3_mc_allreduce_norm as _allreduce_norm_op
from ..ops.comm.m3_mc_finalize_allreduce_norm import (
    m3_mc_finalize_allreduce_norm as _finalize_allreduce_norm_op,
)
from . import m3_report

MAX_TOKENS = 48  # capacity: fixed: the decode kernels' row bound (decode steps)
BUCKETS = (8, 16, 48)  # token capacity of each workspace (grid = bucket * cluster CTAs)
EMPTY_WORD = -2147483648

# Attention / MoE boundary epilogue options (each bit-identical): 1 residual + norm weight loaded at entry (before
# the poll); 2 cluster RMS exchange by st.async + mbarrier complete_tx instead of cluster.sync; 4 call parity rotated
# right after the poll (no trailing __syncthreads); 8 max-smem carveout so the next kernel's CTAs co-reside early.
# The 8-token bucket, by token count 1..8.
AR_OPTS_BY_M = (7, 7, 15, 15, 15, 15, 7, 7)
# The 16- and 48-token buckets.
AR_OPTS_BY_BUCKET = {16: 15, 48: 15}
# The MoE-finalize all-reduce, per bucket.
AR_FIN_OPTS_BY_BUCKET = {8: 7, 16: 15, 48: 15}


# Option 2 is also the safe ordering of the cluster RMS exchange: its stores into peer CTAs' shared memory follow a
# cluster barrier arrive / wait pair. Without it they run before any cluster barrier, when a peer need not have
# started, so every call keeps it.
_OPT_CLUSTER_BARRIER = 2


def _ar_opts(m: int, bucket: int, finalize: bool = False) -> int:
    """Epilogue options for an m-row call on the given bucket; every option is bit-identical. A bucket missing from
    the tables gets 0, and every result keeps _OPT_CLUSTER_BARRIER."""
    if finalize:
        opts = AR_FIN_OPTS_BY_BUCKET.get(bucket, 0)
    elif bucket == 8:
        opts = AR_OPTS_BY_M[m - 1]
    else:
        opts = AR_OPTS_BY_BUCKET.get(bucket, 0)
    return opts | _OPT_CLUSTER_BARRIER


@dataclass(eq=False)
class McAllReduceWorkspace:
    """Two halves of [max_tokens][world][H] BF16 (int32 words) per rank behind one multicast mapping, plus one call
    counter per CTA per cluster size. Create collectively and eagerly on every TP rank."""

    uc: torch.Tensor
    mc: torch.Tensor
    flags: dict
    rank: int
    world_size: int
    hidden: int
    handle: Any
    comm: Any
    max_tokens: int = 8

    @classmethod
    def create(
        cls, mapping, hidden: int, max_tokens: int = 8, *, comm=None
    ) -> "McAllReduceWorkspace":
        from tensorrt_llm._torch.distributed.ops import (
            _borrow_tp_collective_comm,
            _make_mnnvl_mcast_buffer,
            _mnnvl_workspace_all_succeeded,
        )

        if comm is None:
            comm = _borrow_tp_collective_comm(mapping)
            if comm is None:
                raise RuntimeError(
                    "McAllReduceWorkspace.create requires a validated full-world MPI communicator "
                    "or matching TP ProcessGroup"
                )
        words = 4 * max_tokens * mapping.tp_size * (hidden // 2)  # two exchange sets of two halves
        ok = not torch.cuda.is_current_stream_capturing()
        if not _mnnvl_workspace_all_succeeded(comm, ok):
            raise RuntimeError(
                "McAllReduceWorkspace.create must run outside CUDA-graph capture on every rank"
            )
        handle = _make_mnnvl_mcast_buffer(comm, words * 4, mapping, mapping.is_multi_node())
        init_err = None
        uc = None
        mc = None
        try:
            uc = handle.get_uc_buffer(mapping.tp_rank, (words,), torch.int32, 0)
            mc = handle.get_mc_buffer((words,), torch.int32, 0)
            uc.fill_(EMPTY_WORD)
            torch.cuda.synchronize()
        except Exception as exc:
            init_err = exc
        if not _mnnvl_workspace_all_succeeded(comm, init_err is None):
            if init_err is not None:
                raise init_err
            raise RuntimeError("McAllReduceWorkspace.create failed on another rank")
        assert uc is not None and mc is not None
        return cls(
            uc=uc,
            mc=mc,
            flags={},
            rank=mapping.tp_rank,
            world_size=mapping.tp_size,
            hidden=hidden,
            handle=handle,
            comm=comm,
            max_tokens=max_tokens,
        )

    def flags_for(self, cluster: int):
        """This cluster size's per-CTA call counters, or None when they do not exist yet during a capture.
        get_workspace creates the cluster-8 counters with the workspace, so for cluster 8 (the only size built)
        that None never happens and cannot differ between ranks."""
        flags = self.flags.get(cluster)
        if flags is None:
            if torch.cuda.is_current_stream_capturing():
                return None
            flags = torch.zeros(self.max_tokens * cluster, dtype=torch.int32, device=self.uc.device)
            self.flags[cluster] = flags
        return flags


class McBuckets:
    """One workspace per token bucket (8 / 16 / 48): calls of different sizes never share exchange slots."""

    def __init__(self, workspaces):
        self.workspaces = workspaces
        self.hidden = workspaces[0].hidden

    def for_tokens(self, m: int):
        for ws in self.workspaces:
            if m <= ws.max_tokens:
                return ws
        return None


def _bucket(workspace, m):
    return workspace.for_tokens(m) if isinstance(workspace, McBuckets) else workspace


def decline_reason(x, residual, workspace, cluster=8, x2=None) -> str:
    """Why ``m3_mc_allreduce_norm`` returned None for these operands (for the dispatch's miss message)."""
    if workspace is None:
        return "no multicast workspace: it is created collectively on the first eager decode step"
    bucket = _bucket(workspace, x.shape[0])
    if bucket is None:
        return f"no workspace bucket holds {x.shape[0]} tokens (buckets {BUCKETS})"
    if bucket.flags.get(cluster) is None:
        return f"no {cluster}-CTA call counters for the {bucket.max_tokens}-token bucket"
    return (
        f"operands outside the kernel: x {tuple(x.shape)} {x.dtype} contiguous={x.is_contiguous()}, "
        f"residual contiguous={residual.is_contiguous()}, hidden {bucket.hidden}"
        + ("" if x2 is None else f", x2 {tuple(x2.shape)} contiguous={x2.is_contiguous()}")
    )


def m3_mc_allreduce_norm(
    x,
    residual,
    norm_weight,
    eps,
    workspace,
    use_pdl=False,
    cluster=8,
    x2=None,
    quant=False,
    prepushed=0,
    drafter_norm=False,
    carveout=True,
    capture=None,
):
    """Return (normed, updated_residual) or None when unsupported. ``carveout`` False drops opts bit 8 (the max-smem
    carveout) for this call. ``drafter_norm``: the Eagle3 drafter boundary
    (opts bit 16: normalize the unrounded FP32 sum, as the drafter's stock FlashInfer fused_add_rmsnorm does); 8-token
    bucket only, x only, no MXFP8 copy. With ``quant`` the normed row is also published,
    MXFP8-quantized, to m3_prequant.SLOT for the next MXFP8 GEMM. ``capture`` = (out [>= M, H] view, fc_norm weight
    [H], eps): the boundary also writes the Eagle3 capture of the updated residual, bit for bit
    m3_spec_tail.capture_norm (CAPTURE_NORM_IN_BOUNDARY; not with ``drafter_norm``).

    A None makes the caller take another collective, so it must be the same on every TP rank. It is: it depends only
    on the shapes, dtypes and layouts of the operands (the same code builds them on every rank) and on whether the
    workspace's flags exist, which ``get_workspace`` creates collectively, before any capture, for cluster 8."""
    workspace = _bucket(workspace, x.shape[0])
    if workspace is None:
        return None
    if (
        x.dim() != 2
        or x.shape[0] > MAX_TOKENS
        or x.dtype != torch.bfloat16
        or x.shape[1] != workspace.hidden
        or not x.is_contiguous()
        or not residual.is_contiguous()
        or (x2 is not None and (not x2.is_contiguous() or x2.shape != x.shape))
    ):
        return None
    flags = workspace.flags_for(cluster)
    if flags is None:
        return None
    if drafter_norm and (
        workspace.max_tokens != 8 or x2 is not None or quant or prepushed not in (0, 2)
    ):
        return None
    outs = _allreduce_norm_op(
        x,
        x2,
        residual,
        norm_weight,
        float(eps),
        workspace.uc,
        workspace.mc.data_ptr(),
        flags,
        workspace.rank,
        workspace.world_size,
        cluster,
        use_pdl,
        workspace.max_tokens,
        bool(quant and x.shape[1] % 128 == 0),
        int(prepushed),
        (_ar_opts(x.shape[0], workspace.max_tokens) & (~0 if carveout else ~8))
        | (16 if drafter_norm else 0),
        *_capture_args(capture, drafter_norm),
        own_op=own_op(),
    )
    if len(outs) == 4:
        from .m3_prequant import SLOT

        SLOT.publish(outs[0], outs[2], outs[3])
    return outs[0], outs[1]


def m3_mc_finalize_allreduce_norm(
    fc2,
    perm,
    scales,
    shared,
    residual,
    norm_weight,
    eps,
    workspace,
    use_pdl=False,
    cluster=8,
    quant=False,
    capture=None,
):
    """MoE finalize (sum_k scale * fc2[perm] + shared) + all-reduce + residual + RMSNorm in one kernel.
    Returns (normed, updated_residual) or None when unsupported. With ``quant`` the normed row is also published,
    MXFP8-quantized, to m3_prequant.SLOT for the next MXFP8 GEMM. ``capture``: as ``m3_mc_allreduce_norm``."""
    m = residual.shape[0]
    workspace = _bucket(workspace, m)
    if workspace is None:
        return None
    if (
        residual.dim() != 2
        or m > MAX_TOKENS
        or residual.shape[1] != workspace.hidden
        or fc2.dtype != torch.bfloat16
        or not fc2.is_contiguous()
        or fc2.dim() != 2
        or perm.dtype != torch.int32
        or perm.dim() != 2
        or perm.shape[0] != m
        or not perm.is_contiguous()
        or scales.dtype not in (torch.float32, torch.bfloat16)
        or not scales.is_contiguous()
        or (shared is not None and (shared.shape != residual.shape or not shared.is_contiguous()))
    ):
        return None
    flags = workspace.flags_for(cluster)
    if flags is None:
        return None
    outs = _finalize_allreduce_norm_op(
        fc2,
        perm,
        scales,
        shared,
        residual.contiguous(),
        norm_weight,
        float(eps),
        workspace.uc,
        workspace.mc.data_ptr(),
        flags,
        workspace.rank,
        workspace.world_size,
        cluster,
        use_pdl,
        workspace.max_tokens,
        bool(quant and residual.shape[1] % 128 == 0),
        _ar_opts(m, workspace.max_tokens, finalize=True),
        *_capture_args(capture, False),
        own_op=own_op(),
    )
    if len(outs) == 4:
        from .m3_prequant import SLOT

        SLOT.publish(outs[0], outs[2], outs[3])
    return outs[0], outs[1]


@functools.lru_cache(maxsize=None)
def _own_op_loaded() -> bool:
    return getattr(family_ops(), "minimax_m3_sm107_tp8_mc_allreduce_norm", None) is not None


# The boundary all-reduces run this target's op (mv2_minimax_m3::minimax_m3_sm107_tp8_mc_allreduce_norm) rather than the
# image's: the same exchange and arithmetic built for the two-tray TP8 group.
OWN_OP = True
OWN_OP_PATH = "m3_mc_ar_own_op"


def own_op() -> bool:
    """OWN_OP when this target's op is loaded (mv2_minimax_m3::minimax_m3_sm107_tp8_mc_allreduce_norm), with
    its engagement line; else the image's op. The same library is loaded on every rank, so the ranks agree."""
    if not OWN_OP:
        return False
    if not _own_op_loaded():
        m3_report.missed(
            OWN_OP_PATH,
            None,
            "mv2_minimax_m3::minimax_m3_sm107_tp8_mc_allreduce_norm is not loaded (the image's op runs)",
        )
        return False
    m3_report.taken(OWN_OP_PATH, None, "the boundary all-reduces run this target's op")
    return True


@functools.lru_cache(maxsize=None)
def capture_supported() -> bool:
    """Whether the multicast all-reduce op the boundaries call (own_op) has the capture epilogue (cap_out / cap_w /
    cap_eps). The same library is loaded on every rank, so the ranks agree."""
    name = (
        "minimax_m3_sm107_tp8_mc_allreduce_norm"
        if own_op()
        else "minimax_m3_sm107_tp2_mc_allreduce_norm"
    )
    op = getattr(family_ops(), name, None)
    if op is None:
        return False
    return any(a.name == "cap_out" for a in op.default._schema.arguments)


def _capture_args(capture, drafter_norm: bool) -> tuple:
    """(cap_out, cap_w, cap_eps) for the op, from ``capture`` = (out, fc_norm weight, eps) or None."""
    if capture is None:
        return (None, None, 0.0)
    assert not drafter_norm, "the capture epilogue is not built for the drafter boundary"
    out, weight, eps = capture
    return (out, weight, float(eps))


_WORKSPACE: dict = {}
_AGREE_COMMS: dict = {}


def _tp_comm(mapping):
    """A communicator over mapping's TP group, created once (collective over that group only)."""
    key = tuple(mapping.tp_group)
    comm = _AGREE_COMMS.get(key)
    if comm is None:
        from tensorrt_llm._utils import mpi_comm, mpi_disabled

        if mpi_disabled():
            comm = mapping.tp_group_pg
        else:
            session = mpi_comm()
            session_group = session.Get_group()
            group = session_group.Incl(mapping.tp_group)
            session_group.Free()
            comm = session.Create_group(group)
            group.Free()
        _AGREE_COMMS[key] = comm
    return comm


def tp_agree(mapping, ok: bool) -> bool:
    """Whether ``ok`` holds on every rank of mapping's TP group (one blocking host collective).

    For a fast path whose availability is decided from rank-local state (a kernel build that can fail on one rank):
    every rank must take the same path, so that they issue the same collectives with the same exchange protocol and
    the same kernels. Call it once per decision, at build time, at the same point on every rank, outside CUDA-graph
    capture; never per step. With one rank, or attention DP (whose ranks run different batches), it returns ``ok``.
    """
    if mapping.tp_size <= 1 or mapping.enable_attention_dp:
        return ok
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("tp_agree must run outside CUDA-graph capture")
    from tensorrt_llm._torch.distributed.ops import _mnnvl_workspace_all_succeeded

    return _mnnvl_workspace_all_succeeded(_tp_comm(mapping), bool(ok))


def tp_agree_built(mapping, built, what: str):
    """``built`` when it is not None on every TP rank, else None on every rank (see ``tp_agree``)."""
    if tp_agree(mapping, built is not None) or built is None:
        return built
    from tensorrt_llm.logger import logger

    logger.warning(f"{what}: built here but not on another TP rank; every rank falls back")
    return None


def get_workspace(mapping, hidden: int, *, store=None, mc_supported=None):
    """Multicast workspace for ``hidden`` (created collectively on first eager use); None while capturing before
    creation or when the TP group does not support CUDA multicast.

    Deployments pass their own ``store`` dict and load-time ``mc_supported`` decision so workspaces live with the
    deployment and warm hits perform a single dict lookup without reading environment variables.
    """
    if store is not None:
        ws = store.get(hidden)
        if ws is not None:
            return ws
    else:
        ws = _WORKSPACE.get(hidden)
        if ws is not None:
            owner_ref = getattr(ws, "_owner_ref", None)
            if owner_ref is None:
                return ws
            from tensorrt_llm._torch.distributed import ops as dist_ops

            current_owner = dist_ops._borrow_tp_collective_comm(mapping)
            if (
                current_owner is not None
                and ws._tp_group == tuple(mapping.tp_group)
                and owner_ref() is current_owner
            ):
                return ws
    if torch.cuda.is_current_stream_capturing():
        return None
    from tensorrt_llm._torch.distributed import ops as dist_ops

    if mc_supported is None:
        mc_supported = dist_ops.mcast_group_supported(mapping, mapping.is_multi_node())
    if not mc_supported:
        return None
    comm = dist_ops._borrow_tp_collective_comm(mapping)
    if comm is None:
        raise RuntimeError(
            "get_workspace requires a validated full-world MPI communicator "
            "or matching TP ProcessGroup"
        )
    wss = []
    try:
        for b in BUCKETS:
            wss.append(McAllReduceWorkspace.create(mapping, hidden, b, comm=comm))
        flag_err = None
        try:
            for w in wss:
                w.flags_for(8)
        except Exception as exc:
            flag_err = exc
        if not dist_ops._mnnvl_workspace_all_succeeded(comm, flag_err is None):
            if flag_err is not None:
                raise flag_err
            raise RuntimeError("get_workspace flag allocation failed on another rank")
    except Exception:
        for w in wss:
            w.handle = None
            w.comm = None
        wss.clear()
        raise
    ws = McBuckets(wss)
    if store is not None:
        store[hidden] = ws
    else:
        import weakref

        try:
            ws._owner_ref = weakref.ref(comm)
            ws._tp_group = tuple(mapping.tp_group)
            _WORKSPACE[hidden] = ws
        except TypeError:
            pass
    return ws

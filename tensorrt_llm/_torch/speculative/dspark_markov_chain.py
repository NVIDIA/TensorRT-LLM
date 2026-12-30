# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fused DSpark Markov paths for full-vocabulary and vocabulary-sharded draft heads.

``try_unsharded_markov_chain`` uses native per-hop selection for eligible full-vocabulary heads.
``markov_chain_fused`` runs ``DSparkMarkovChainKernel`` (``attention/kernels/blackwell/dspark``):
the ``K`` sequential Markov positions of every row, each a ``W2`` shard GEMV, a local argmax and
a cross-rank candidate exchange, in one persistent launch. The exchange runs on a one-shot
Lamport workspace of its own (``MarkovWorkspace``), so it never shares the triple-buffer phase of
the model's all-reduces; within one node its buffers are IPC-mapped, across the nodes of a
multi-node NVLink domain fabric-mapped.

The exchange is two-level: per position every CTA stores its candidate as one launch-tagged 8-byte
entry in a local slot, CTA 0 reduces those and stores the rank's winner into every rank's buffer,
and every CTA reduces the ranks' winners (NaN first, larger value, smaller id). The tags (the
kernel's launch epoch + 1) make an entry of an earlier launch never pass for a current one.

On the SM100 family a fabric workspace also carries the buffers' multicast address, and CTA 0 stores
each row's rank winner once through it (``multimem.st``); every rank polls its own copy.
"""

from __future__ import annotations

import functools
from typing import Optional

import torch

from tensorrt_llm._utils import is_sm_100f
from tensorrt_llm.logger import logger
from tensorrt_llm.math_utils import ceil_div, pad_up

from ..cute_dsl_utils import graph_safe_from_dlpack

# The exchange's entries hold an 18-bit vocabulary id (the vocabulary size marks "no
# candidate").
_MAX_VOCAB = (1 << 18) - 1
# Match the native dispatch limits in cpp/tensorrt_llm/kernels/dsparkMarkovChain.h.
_SM103_MIN_VOCAB = 4096
_SM103_MAX_VOCAB = 131072
_SM103_MAX_HOPS = 8
_SM103_MARKOV_WIDTH = 256
_SM103_COLUMNS_PER_VECTOR = 8
_SM103_VECTOR_BYTES = _SM103_COLUMNS_PER_VECTOR * 2

MAX_ROWS = 8
MAX_POSITIONS = 8
# One launch writes one 16-byte candidate per (position, row, source rank, CTA) into every rank's
# slot. There is at most one CTA per SM.
_SLOT_VECTOR_BYTES = 16
# The workspaces whose first multicast launch logged (once per process).
_MCAST_LOGGED: set = set()


class MarkovWorkspace:
    """A dedicated one-shot Lamport workspace of a TP group (``[buffers..., flag, layout]``).

    Each of its three slots holds the largest launch: ``MAX_POSITIONS x MAX_ROWS x nranks x SMs``
    candidates. ``slot_bytes`` is read back from the workspace's layout word. The Lamport buffers
    are IPC-mapped device memory (a TP group within one node), or with ``fabric`` fabric-mapped
    memory of a multi-node NVLink domain (``_fabric_lamport_table``); the table and the exchange
    protocol are the same. ``mcast``: the fabric table ends with the buffers' multicast address.
    """

    def __init__(self, mapping, fabric: bool = False) -> None:
        nranks = mapping.tp_size
        sms = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
        need = MAX_POSITIONS * MAX_ROWS * nranks * sms * _SLOT_VECTOR_BYTES
        self.mcast = False
        if fabric:
            self._buffers, self.table, self.slot_bytes = _fabric_lamport_table(mapping, need)
            self.mcast = self.table.numel() == nranks + 3
        else:
            from ..distributed.allreduce_helper import CustomAllReduceHelper

            self._buffers, workspace = CustomAllReduceHelper.allocate_allreduce_fusion_workspace(
                mapping, ceil_div(need, nranks)
            )
            # layout words: [clear size of the next launch, bytes per slot (the triple-buffer
            # stride)]
            self.slot_bytes = int(self._buffers[4][1].item())
            self.table = workspace[2 * nranks :]
            # Entries: zero (tag 0) everywhere. The -0.0 Lamport fill would read as tag 0x2000 in
            # every entry.
            import cuda.bindings.driver as cuda

            lamport = self._buffers[2]
            (err,) = cuda.cuMemsetD8(lamport.local_ptr, 0, 3 * self.slot_bytes)
            if err != cuda.CUresult.CUDA_SUCCESS:
                raise RuntimeError(f"DSpark Markov workspace clear failed: {err}")
            torch.cuda.synchronize()
        if self.slot_bytes < need:
            raise RuntimeError(
                f"DSpark Markov workspace slot holds {self.slot_bytes} bytes, {need} are needed"
            )
        self.rank = mapping.tp_rank
        self.nranks = nranks

    def launch_table(self, kernel: str) -> torch.Tensor:
        """The table a launch of ``kernel`` reads: the whole table with the multicast address, else
        ``[buffers..., flag, layout]``; logs the first multicast launch of each kernel."""
        if not self.mcast:
            return self.table[: self.nranks + 2]
        if kernel not in _MCAST_LOGGED:
            _MCAST_LOGGED.add(kernel)
            logger.info(
                f"DSpark {kernel} (TP{self.nranks} rank {self.rank}): each rank winner is pushed "
                "once through the multicast view of the fabric buffers"
            )
        return self.table


def _fabric_lamport_table(mapping, slot_bytes: int):
    """Triple-buffered Lamport buffers of ``slot_bytes`` per slot for every rank of ``mapping``'s
    TP group in fabric-mapped (MNNVL) memory, as an all-reduce fusion workspace's
    ``[buffers..., flag, layout]`` table.

    Collective over the TP group (fabric handle exchange); every rank must call it at the same
    point. Each rank zeroes its own buffer (launch-tagged entries) before the closing collective,
    so no rank writes into a peer's buffer before the peer has cleared it. Returns
    ``(keepalive, table, slot_bytes)``; raises on every rank if any rank failed. On the SM100
    family the table ends with the buffers' multicast address.
    """
    from ..distributed.ops import (
        _get_mnnvl_workspace_comm,
        _make_mnnvl_mcast_buffer,
        _mnnvl_device_index,
        _mnnvl_workspace_all_succeeded,
    )

    slot = pad_up(slot_bytes, 128)
    words = 3 * slot // 4
    comm = _get_mnnvl_workspace_comm(mapping)
    keepalive, table, error = None, None, None
    try:
        handle = _make_mnnvl_mcast_buffer(comm, 3 * slot, mapping, True)
        buffers = [
            handle.get_uc_buffer(r, (words,), torch.float32, 0) for r in range(mapping.tp_size)
        ]
        device = torch.device("cuda", _mnnvl_device_index(mapping))
        buffers[mapping.tp_rank].zero_()
        flag = torch.zeros(3, dtype=torch.int32, device=device)
        layout = torch.tensor([0, slot], dtype=torch.int64, device=device)
        mcast = _mcast_view(handle, words, mapping)
        table = torch.tensor(
            [b.data_ptr() for b in buffers]
            + [flag.data_ptr(), layout.data_ptr()]
            + ([] if mcast is None else [mcast.data_ptr()]),
            dtype=torch.int64,
            device=device,
        )
        torch.cuda.synchronize()
        keepalive = (comm, handle, buffers, flag, layout, mcast)
    except Exception as e:  # converged below: every rank must agree before any rank goes on
        error = e
    if not _mnnvl_workspace_all_succeeded(comm, error is None):
        raise RuntimeError("DSpark Markov fabric workspace failed on a TP rank") from error
    return keepalive, table, slot


def _mcast_view(handle, words: int, mapping):
    """The multicast view of the fabric buffers on the SM100 family (None elsewhere, or where the
    handle has none)."""
    if not is_sm_100f():
        return None
    try:
        view = handle.get_mc_buffer((words,), torch.float32, 0)
    except Exception as e:  # noqa: BLE001 - unicast pushes stay (the same entries)
        logger.warning(f"DSpark Markov fabric workspace: no multicast view ({e}); unicast pushes")
        return None
    logger.info(
        f"DSpark Markov fabric workspace (TP{mapping.tp_size} rank {mapping.tp_rank}): "
        "multicast view of the ranks' buffers"
    )
    return view


def allocate_markov_workspace(mapping) -> Optional[MarkovWorkspace]:
    """Workspace for ``markov_chain_fused`` on ``mapping``'s TP group, or None if unsupported.

    Collective over the TP group (IPC or fabric handle exchange): every rank must call it at the
    same point.
    """
    from tensorrt_llm._ipc_utils import can_access_peer

    if not _device_supported(mapping.tp_size):
        return None
    if mapping.enable_attention_dp or mapping.tp_size not in (2, 4, 8):
        return None
    if can_access_peer(mapping):
        return MarkovWorkspace(mapping)
    # A TP group across nodes: fabric-mapped buffers where the NVLink domain spans the nodes.
    from ..distributed.ops import MNNVLAllReduce

    if not MNNVLAllReduce.is_mnnvl(mapping, torch.bfloat16, explicitly_requested=True):
        return None
    try:
        workspace = MarkovWorkspace(mapping, fabric=True)
    except RuntimeError as e:  # every rank of the group raised (see _fabric_lamport_table)
        logger.warning(f"DSpark fused Markov chain: no fabric workspace ({e}); unfused chain")
        return None
    logger.info(f"DSpark fused Markov chain: fabric-memory exchange across TP{mapping.tp_size}")
    return workspace


@functools.lru_cache(maxsize=None)
def _device_supported(tp_size: int) -> bool:
    from ..cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE

    if not IS_CUTLASS_DSL_AVAILABLE or not torch.cuda.is_available():
        return False
    capability = torch.cuda.get_device_capability()
    if capability == (10, 7) and tp_size != 8:
        logger.info_once(
            f"DSpark SM107 uses the unfused Markov chain at TP{tp_size}; packed exchange needs TP8",
            key="dspark_markov_sm107_tp_fallback",
        )
    return capability in ((10, 0), (10, 3)) or (capability == (10, 7) and tp_size == 8)


def _use_pdl() -> bool:
    """Whether the chain launches as a programmatic dependent of the draft head (the SM100 family:
    before its wait it reads only the static ``W2`` slice and the workspace's buffer table)."""
    from ..kernels.blackwell.utils import TRTLLM_ENABLE_PDL

    return is_sm_100f() and TRTLLM_ENABLE_PDL


@functools.lru_cache(maxsize=None)
def _one_cta_smem(device_index: int) -> int:
    """Shared memory per CTA keeping PDL-launched CTAs one per SM (0 if a block cannot have it)."""
    props = torch.cuda.get_device_properties(device_index)
    want = props.shared_memory_per_multiprocessor // 2 + 3072
    return want if want <= props.shared_memory_per_block_optin else 0


@functools.lru_cache(maxsize=None)
def _num_ctas(local_vocab: int, device_index: int) -> int:
    sms = torch.cuda.get_device_properties(device_index).multi_processor_count
    rows_per_cta = ceil_div(local_vocab, sms)
    if not 0 < rows_per_cta <= 256:
        return 0
    # Launch only nonempty vocabulary slices. Each CTA loads W2 and exchanges a candidate.
    return ceil_div(local_vocab, rows_per_cta)


@functools.lru_cache(maxsize=None)
def _compiled(
    batch: int,
    block: int,
    dim: int,
    local_vocab: int,
    vocab: int,
    nranks: int,
    num_ctas: int,
    next_tokens: bool,
    use_pdl: bool,
    min_smem: int,
    packed: bool,
    mcast: bool = False,
):
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute

    from ..attention.kernels.blackwell.dspark.markov_chain import DSparkMarkovChainKernel

    kernel = DSparkMarkovChainKernel(
        batch=batch,
        block=block,
        dim=dim,
        local_vocab=local_vocab,
        vocab=vocab,
        nranks=nranks,
        num_ctas=num_ctas,
        next_tokens=next_tokens,
        use_pdl=use_pdl,
        min_smem=min_smem,
        packed=packed,
        mcast=mcast,
    )
    dev = torch.device("cuda")
    base = torch.empty((batch * block, local_vocab), dtype=torch.bfloat16, device=dev)
    w2 = torch.empty((local_vocab, dim), dtype=torch.bfloat16, device=dev)
    w1 = torch.empty((vocab, dim), dtype=torch.bfloat16, device=dev)
    bonus = torch.empty((batch,), dtype=torch.int64, device=dev)
    out = torch.empty((batch, block), dtype=torch.int32, device=dev)
    nxt = torch.empty((batch, block + 1), dtype=torch.int32, device=dev) if next_tokens else None
    ws = torch.empty((nranks + (3 if mcast else 2),), dtype=torch.int64, device=dev)
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    return cute.compile(
        kernel,
        graph_safe_from_dlpack(base),
        graph_safe_from_dlpack(w2),
        graph_safe_from_dlpack(w1),
        graph_safe_from_dlpack(bonus, 8),
        graph_safe_from_dlpack(out, 4),
        None if nxt is None else graph_safe_from_dlpack(nxt, 4),
        graph_safe_from_dlpack(ws),
        cutlass.Int32(0),
        cutlass.Int32(0),
        stream,
    )


def markov_chain_supported(
    base: torch.Tensor, w2: torch.Tensor, w1: torch.Tensor, workspace: Optional[MarkovWorkspace]
) -> bool:
    """Whether ``markov_chain_fused`` serves these operands (shapes, dtypes, layout, workspace)."""
    if workspace is None or base.dim() != 3 or base.dtype != torch.bfloat16:
        return False
    batch, block, local_vocab = base.shape
    if torch.cuda.get_device_capability(base.device) == (10, 7) and (
        batch not in (1, 2)
        or (block, local_vocab, w1.shape[0], workspace.nranks) != (5, 16160, 129280, 8)
    ):
        logger.info_once(
            f"DSpark SM107 uses the unfused Markov chain for TP{workspace.nranks}, "
            f"batch {batch}, block {block}, local vocabulary {local_vocab}, "
            f"and global vocabulary {w1.shape[0]}",
            key="dspark_markov_sm107_shape_fallback",
        )
        return False
    if not 0 < batch <= MAX_ROWS:
        return False
    num_ctas = _num_ctas(local_vocab, base.device.index)
    return (
        w2.shape == (local_vocab, w1.shape[1])
        and w1.shape[1] == 256
        and num_ctas > 0
        and block * batch * workspace.nranks * num_ctas * _SLOT_VECTOR_BYTES <= workspace.slot_bytes
        and w1.shape[0] <= _MAX_VOCAB
    )


def try_unsharded_markov_chain(
    base: torch.Tensor,
    w2: torch.Tensor,
    w1: torch.Tensor,
    bonus: torch.Tensor,
    next_tokens: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None] | None:
    """Propose batch-one tokens over the full vocabulary when native dispatch is available.

    Base logits are BF16 [1, K, vocab], BF16 weights are both [vocab, 256],
    and the anchor is int64 [1]. Proposals are int32 [1, K] and optional next inputs
    are int32 [1, K + 1].
    """
    if base.ndim != 3 or not base.is_cuda:
        return None
    batch, block, vocab = base.shape
    if (
        batch != 1
        or not 1 < block <= _SM103_MAX_HOPS
        or not _SM103_MIN_VOCAB <= vocab <= _SM103_MAX_VOCAB
        or vocab % _SM103_COLUMNS_PER_VECTOR != 0
        or base.dtype != torch.bfloat16
        or base.data_ptr() % _SM103_VECTOR_BYTES != 0
        or w1.shape != (vocab, _SM103_MARKOV_WIDTH)
        or w2.shape != w1.shape
        or w1.dtype != base.dtype
        or w2.dtype != base.dtype
        or bonus.shape != (1,)
        or bonus.dtype != torch.int64
        or any(t.device != base.device or not t.is_contiguous() for t in (base, w1, w2, bonus))
        or torch.is_autocast_enabled("cuda")
        or torch.cuda.get_device_capability(base.device) != (10, 3)
        or not hasattr(torch.ops.trtllm, "dspark_markov_chain_sm103")
    ):
        return None
    return torch.ops.trtllm.dspark_markov_chain_sm103(base, w2, w1, bonus, next_tokens)


def markov_chain_fused(
    base: torch.Tensor,
    w2: torch.Tensor,
    w1: torch.Tensor,
    bonus: torch.Tensor,
    offset: int,
    vocab: int,
    workspace: MarkovWorkspace,
    next_tokens: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Draft tokens ``[B, K]`` int32 of the Markov chain over this rank's vocabulary shard.

    ``base`` ``[B, K, local_vocab]`` BF16 draft-head logits of this rank's shard (global ids
    ``offset ..``), ``w2`` ``[local_vocab, D]`` the matching Markov projection rows, ``w1``
    ``[vocab, D]`` the Markov embedding, ``bonus`` ``[B]`` the tokens preceding position 0. Every
    rank of the workspace's TP group must call it with the same ``B`` and ``K``. ``next_tokens``
    also returns ``[bonus, tokens]`` as ``[B, K + 1]`` int32.
    """
    import cuda.bindings.driver as cuda
    import cutlass

    batch, block, local_vocab = base.shape
    out = torch.empty((batch, block), dtype=torch.int32, device=base.device)
    nxt = (
        torch.empty((batch, block + 1), dtype=torch.int32, device=base.device)
        if next_tokens
        else None
    )
    num_ctas = _num_ctas(local_vocab, base.device.index)
    use_pdl = _use_pdl()
    fn = _compiled(
        batch,
        block,
        w2.shape[1],
        local_vocab,
        vocab,
        workspace.nranks,
        num_ctas,
        next_tokens,
        use_pdl,
        _one_cta_smem(base.device.index) if use_pdl else 0,
        packed=True,
        mcast=workspace.mcast,
    )
    bonus = bonus.to(torch.int64).contiguous()
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    fn(
        graph_safe_from_dlpack(base.view(batch * block, local_vocab)),
        graph_safe_from_dlpack(w2),
        graph_safe_from_dlpack(w1),
        graph_safe_from_dlpack(bonus, 8),
        graph_safe_from_dlpack(out, 4),
        None if nxt is None else graph_safe_from_dlpack(nxt, 4),
        graph_safe_from_dlpack(workspace.launch_table("fused Markov chain")),
        cutlass.Int32(workspace.rank),
        cutlass.Int32(offset),
        stream,
    )
    return (out, nxt) if next_tokens else out


# ---------------------------------------------------------------- the fused draft head + chain
# On SM107 a TP8 vocabulary-sharded BF16 draft head of one request runs the head GEMM and the Markov chain in one
# launch (``bf16_head_markov.py``): only the FP32 accumulation order differs, on the chain's ``MarkovWorkspace``.
_MARKOV_HEAD_RANKS = 8


@functools.lru_cache(maxsize=None)
def markov_head_capable(device_index: int) -> bool:
    """SM107 with the CUDA Python driver / NVRTC bindings (the kernel is an NVRTC build)."""
    if torch.cuda.get_device_capability(device_index) != (10, 7):
        return False
    try:
        from cuda.bindings import driver, nvrtc  # noqa: F401
    except ImportError:
        return False
    return True


def prepare_markov_head(head_weight: torch.Tensor, nranks: int) -> None:
    """Build the die-local mirror of this rank's draft head shard for :func:`markov_head_fused`, ahead of KV-cache
    sizing (a second copy of the shard); a no-op where the fused launch cannot serve."""
    if (
        not head_weight.is_cuda
        or nranks != _MARKOV_HEAD_RANKS
        or not markov_head_capable(head_weight.device.index)
    ):
        return
    from ..attention.kernels.blackwell.dspark.bf16_head_markov import prepare_head

    prepare_head(head_weight)


def markov_head_fused(
    normalized: torch.Tensor,
    head_weight: torch.Tensor,
    w2: torch.Tensor,
    w1: torch.Tensor,
    bonus: torch.Tensor,
    offset: int,
    vocab: int,
    workspace: Optional[MarkovWorkspace],
    next_tokens: bool = False,
):
    """Draft tokens ``[1, K]`` (``next_tokens``: also ``[1, K + 1]``) of the BF16 draft head over this rank's shard and
    the Markov chain in one launch; None where it does not apply, decided by shapes and device alike on every rank."""
    if (
        workspace is None
        or workspace.nranks != _MARKOV_HEAD_RANKS
        or not normalized.is_cuda
        or not markov_head_capable(normalized.device.index)
    ):
        return None
    if normalized.dim() != 3 or normalized.shape[0] != 1 or normalized.dtype != torch.bfloat16:
        return None
    _, block, hidden = normalized.shape
    if not 2 <= block <= MAX_POSITIONS or head_weight.shape[0] != w2.shape[0]:
        return None
    from ..attention.kernels.blackwell.dspark.bf16_head_markov import markov_head

    return markov_head(
        normalized.reshape(block, hidden),
        head_weight,
        w2,
        w1,
        bonus.to(torch.int64).reshape(1).contiguous(),
        workspace.launch_table("fused draft head + Markov chain"),
        rank=workspace.rank,
        nranks=workspace.nranks,
        vocab_offset=offset,
        vocab=vocab,
        mcast=workspace.mcast,
        slot_bytes=workspace.slot_bytes,
        next_tokens=next_tokens,
    )


# ---------------------------------------------------------------- the draft head over both TEP16 attention replicas
# At TEP16 both TP8 replicas hold the same head shards: replica ``p`` streams rows ``[p V/16, (p + 1) V/16)`` of its
# rank's shard and the exchange runs over all 16 ranks, giving the replica's 8-rank tokens bit for bit.
class MarkovReplicas:
    """The 16-rank Markov workspace of the TEP16 layout (ordered by world rank) and the replica whose half of each
    TP8 head shard this rank streams."""

    def __init__(self, workspace: MarkovWorkspace, replica: int, tp_rank: int) -> None:
        self.workspace = workspace
        self.replica = replica
        self.tp_rank = tp_rank


def allocate_markov_replicas(mapping) -> Optional[MarkovReplicas]:
    """The 16-rank Markov workspace over both replicas at the TEP16 layout on SM107, else None (also if the fabric
    workspace failed, on every rank alike). Collective over both replicas: every rank calls it at the same point."""
    from .head16 import replica_layout

    layout = replica_layout(mapping)
    if layout is None or not markov_head_capable(torch.cuda.current_device()):
        return None
    replica, tp_rank, world = layout
    try:
        workspace = MarkovWorkspace(world, fabric=True)
    except RuntimeError as e:  # every rank raised (``_fabric_lamport_table``)
        logger.warning(
            f"DSpark draft head: no 16-rank fabric workspace ({e}); the replica's chain stays"
        )
        return None
    logger.info(
        f"DSpark draft head: 16-rank exchange over both replicas, rank {workspace.rank} of {workspace.nranks} "
        f"(replica {replica}, TP8 rank {tp_rank})"
    )
    return MarkovReplicas(workspace, replica, tp_rank)


def prepare_markov_head_replicas(
    head_weight: torch.Tensor, replicas: Optional[MarkovReplicas]
) -> None:
    """The die-local mirror of this replica's half of the draft head shard, ahead of KV-cache sizing."""
    from .head16 import NUM_REPLICAS, half_rows

    if replicas is None or not head_weight.is_cuda or head_weight.shape[0] % (16 * NUM_REPLICAS):
        return
    first, rows = half_rows(head_weight.shape[0], replicas.replica)
    from ..attention.kernels.blackwell.dspark.bf16_head_markov import prepare_head

    prepare_head(head_weight[first : first + rows])


def markov_head_replicas(
    normalized: torch.Tensor,
    head_weight: torch.Tensor,
    w2: torch.Tensor,
    w1: torch.Tensor,
    bonus: torch.Tensor,
    offset: int,
    vocab: int,
    replicas: Optional[MarkovReplicas],
    next_tokens: bool = False,
):
    """:func:`markov_head_fused` over this replica's half of the rank's shard with the 16-rank exchange; None
    where it does not apply. ``offset`` is the shard's first global id."""
    if replicas is None:
        return None
    if normalized.dim() != 3 or normalized.shape[0] != 1 or normalized.dtype != torch.bfloat16:
        return None
    _, block, hidden = normalized.shape
    n = head_weight.shape[0]
    from .head16 import half_rows, replica_shape_ok

    if not 2 <= block <= MAX_POSITIONS or n != w2.shape[0] or not replica_shape_ok(n, vocab):
        return None
    first, rows = half_rows(n, replicas.replica)
    from ..attention.kernels.blackwell.dspark.bf16_head_markov import markov_head

    workspace = replicas.workspace
    return markov_head(
        normalized.reshape(block, hidden),
        head_weight[first : first + rows],
        w2[first : first + rows],
        w1,
        bonus.to(torch.int64).reshape(1).contiguous(),
        workspace.launch_table("fused draft head + Markov chain over both replicas"),
        rank=workspace.rank,
        nranks=workspace.nranks,
        vocab_offset=offset + first,
        vocab=vocab,
        mcast=workspace.mcast,
        slot_bytes=workspace.slot_bytes,
        next_tokens=next_tokens,
        tep16=True,
    )

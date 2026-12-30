# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Kimi K3.1 Helix MLA generation: the CP exchange of a step's attention partials, their combine, the V
up-projection and the sigmoid output gate as one kernel per rank, and the CP group's workspace for it.

Under Helix (TP 1 x CP ``W``) every rank attends to its own shard of a request's KV with every head, and rank ``w``
owns ``heads / W`` heads for the output projection. :data:`helix_value_exchange` is one rank's launch of
``kernels/attention/helix_value``: it pushes the rank's partials and softmax statistics into the owners' receive
buffers and merges, up-projects and gates what the group pushed for its own heads. The receive buffers are MNNVL
memory every rank of the group maps (:func:`helix_value_workspace`); a ModelCore asks :func:`helix_value_rows` which
steps of its deployment the exchange serves.
"""

from __future__ import annotations

from typing import Optional

import torch

from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul
from tensorrt_llm.logger import logger
from tensorrt_llm.mapping import Mapping

if IS_CUTLASS_DSL_AVAILABLE:
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.attention import helix_value as _hv
else:  # pragma: no cover - SM10x + CuTe DSL only
    _hv = None

#: The latent and value widths of a head the kernel is built for.
KV_LORA_RANK = 512
V_HEAD_DIM = 128
#: MNNVL allocation granularity of the group's receive buffers.
_MNNVL_GRANULARITY = 1 << 21

#: The workspaces of this process by (global ranks of the CP group, CUDA device, head count); ``None`` where the
#: group's setup failed. Every layer stack over one CP group shares the group's workspace.
_WORKSPACES: dict = {}


def _cell(
    rows: int,
    why: str,
    *,
    world: int = 8,
    heads: int = 96,
    padded: int = 128,
    noop: bool = True,
    gate: bool = True,
) -> Cell:
    return Cell(
        why=why,
        spec=dict(world=world, heads=heads, padded=padded, rows=rows, noop=noop, gate=gate),
    )


class HelixValueExchange(OpWrapper):
    """One Helix CP rank's gated value of its own heads, ``[rows, heads / W * 128]`` BF16, from every rank's
    attention partials: exchange, combine, V up-projection and sigmoid output gate in one kernel launch per rank.

    ``workspace`` is the group's :class:`K31HelixValue` (:func:`helix_value_workspace`). ``partial``
    ``[rows, heads * 512]`` BF16 and ``stats`` ``[rows, heads, 2]`` FP32 are this rank's attention outputs and their
    softmax statistics ``(max, sum)``, read in place: a row may be longer than the ``heads`` read (padding heads).
    ``noop_rows`` (bool ``[>= rows]`` or None) marks the rows this rank contributes nothing to, ``gate``
    (``[rows, heads / W * 128]`` BF16, rows of contiguous columns, or None) holds the logits of the output gate,
    ``v_weight`` ``[heads / W, 128, 512]`` BF16 is the V weight of this rank's heads. Every rank of the group makes
    the same sequence of calls on the workspace. The kernel takes the slot of each call from the workspace's device
    state, so a CUDA graph replay rotates the slots as an eager call does. ``out`` (contiguous
    ``[rows, heads / W * 128]`` BF16) receives the result; None allocates it.
    """

    ARCHS = frozenset({Arch.SM_103})

    CELLS: tuple[Cell, ...] = (
        _cell(1, "CP8 decode step of one row, 96 heads padded to 128, packed gate", noop=False),
        _cell(6, "CP8 verify block of 6 rows, with rows some ranks and no rank hold a key for"),
        _cell(16, "CP8, one whole 16-row tile"),
        _cell(17, "CP8, a second row tile"),
        _cell(24, "CP8, 24 rows, the gate left to the output gate op", gate=False),
        _cell(6, "CP4 group of one tray, 32 heads without padding", world=4, heads=32, padded=32),
    )

    note = """
    Replaces, for a Helix generation step, the FIFO all-to-all, ``helix_post_process_native``, the V up-projection
    and the output gate. The source weights ``sum_w exp(max_w - max) / total`` and the weighted sum of the latents
    are FP32, the merged latent is rounded to BF16 once, the up-projection accumulates in FP32 on the tensor cores
    and is rounded to BF16, and the gate is ``k31_sigmoid_gate_mul``'s arithmetic: the gated output is bit for bit
    that op on the ungated output. A (row, head) no rank contributes to comes out as zeros, and a rank whose
    statistics of a row are not a finite maximum and a positive finite sum is left out of that row.

    One launch serves at most one merging CTA per SM (``K31HelixValue.rows_served``); the kernel spins while it
    waits for its peers' rows, so every rank of the group must make the call. With ``dedicated_pushers`` push-only
    CTAs send the rank's rows while the merging CTAs load the V weight and form the gate's sigmoid: the roles change,
    no value does. Programmatic dependent launch follows TRTLLM_ENABLE_PDL. The first call per variant compiles;
    :func:`helix_value_workspace` compiles the variants a target runs, outside CUDA-graph capture.
    """

    def __call__(
        self,
        workspace,
        partial: torch.Tensor,
        stats: torch.Tensor,
        noop_rows: Optional[torch.Tensor],
        gate: Optional[torch.Tensor],
        v_weight: torch.Tensor,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return workspace.run(partial, stats, noop_rows, gate, v_weight, out=out)

    def reference(
        self,
        partials: torch.Tensor,
        stats: torch.Tensor,
        noop_rows: Optional[torch.Tensor],
        gate: Optional[torch.Tensor],
        v_weight: torch.Tensor,
        rank: int,
    ) -> torch.Tensor:
        """``rank``'s result from the group's inputs in rank order: ``partials`` ``[W, rows, heads, 512]``,
        ``stats`` ``[W, rows, heads, 2]`` and ``noop_rows`` ``[W, rows]`` (or None) of the real heads; ``gate`` and
        ``v_weight`` are ``rank``'s. The kernel's rounding points in plain torch."""
        world, rows, heads, _ = partials.shape
        owned = heads // world
        mine = slice(rank * owned, (rank + 1) * owned)
        maxima, sums = stats[:, :, mine, 0].float(), stats[:, :, mine, 1].float()
        usable = maxima.isfinite() & sums.isfinite() & (sums > 0)
        if noop_rows is not None:
            usable = usable & ~noop_rows[:, :rows, None]
        top = maxima.masked_fill(~usable, -torch.inf).amax(dim=0)
        share = torch.where(usable, sums * (maxima - top).exp(), 0.0)
        weights = share / share.sum(dim=0).clamp_min(torch.finfo(torch.float32).tiny)
        latents = torch.where(usable[..., None], partials[:, :, mine].float(), 0.0)
        merged = (latents * weights[..., None]).sum(dim=0).to(torch.bfloat16)
        with true_fp32_matmul():
            value = torch.bmm(merged.transpose(0, 1).float(), v_weight.transpose(1, 2).float())
        value = value.transpose(0, 1).contiguous().to(torch.bfloat16).reshape(rows, -1)
        return value if gate is None else value * gate.sigmoid()

    def is_valid(
        self,
        workspace,
        partial: torch.Tensor,
        stats: torch.Tensor,
        noop_rows: Optional[torch.Tensor],
        gate: Optional[torch.Tensor],
        v_weight: torch.Tensor,
        out: Optional[torch.Tensor] = None,
    ) -> None:
        assert workspace.serves(partial, stats, noop_rows, gate, v_weight)
        assert out is None or (
            out.dtype == torch.bfloat16
            and tuple(out.shape) == (partial.shape[0], workspace.owned * V_HEAD_DIM)
            and out.is_contiguous()
        )


helix_value_exchange = HelixValueExchange()


def helix_value_rows(mapping: Mapping, heads: int, max_rows: int) -> int:
    """Rows up to which a generation step of ``mapping`` takes :data:`helix_value_exchange`, at most ``max_rows``;
    0 where the deployment does not take it.

    It takes it under Helix with every head on every rank (TP 1) over a power-of-two CP group, with the CP
    exchange over MNNVL (the workspace is symmetric memory over the same group) and no attention DP, on a GPU the
    kernel is built for with ``heads`` heads of the kernel's widths. None of this differs between the CP ranks.
    """
    if _hv is None or max_rows <= 0 or not mapping.has_cp_helix() or not torch.cuda.is_available():
        return 0
    world = mapping.cp_size
    if (
        mapping.tp_size != 1
        or mapping.enable_attention_dp
        or mapping.cp_config.get("use_nccl_for_alltoall", True)
        or not _hv.can_run(_device(), world, heads, KV_LORA_RANK, V_HEAD_DIM)
    ):
        return 0
    return min(max_rows, _hv.MAX_ROWS)


def _device() -> torch.device:
    return torch.device("cuda", torch.cuda.current_device())


def _workspace_key(mapping: Mapping, heads: int) -> tuple:
    """The key of a CP group's workspace: the global ranks of the group, this rank's CUDA device and the head
    count. Mappings with the same CP group (the layer stacks of one model, a drafter stack, a copied mapping) map to
    one workspace."""
    return tuple(mapping.cp_group), torch.cuda.current_device(), heads


def _try(step):
    """``(step(), None)``, or ``(None, repr of the exception)`` where this rank's ``step`` raised: a rank-local
    failure becomes a value that the group then converges on."""
    try:
        return step(), None
    except Exception as e:  # converged by the caller, so that no rank is left waiting
        return None, repr(e)


def helix_value_workspace(
    mapping: Mapping, heads: int, rows: int, dedicated_pushers: bool
) -> Optional[_hv.K31HelixValue]:
    """The CP group's workspace (``K31HelixValue``) for steps of up to ``rows`` rows; None where the group's setup
    failed.

    Collective on first use: every rank of the group calls it in the same step, outside CUDA graph capture. Every
    rank returns with its kernels compiled and its receive buffer armed, or every rank returns None and the group
    keeps the generic combine. Each setup step that one rank can fail on alone is converged over the group before
    any rank enters the next group collective: the check that this rank can serve the group, the allocation of the
    receive buffers, and the views, compilation and arming of the workspace.

    ``mapping`` is a Helix mapping (TP 1); the workspace spans its CP group, and every mapping of that group gets
    the same workspace (:func:`_workspace_key`). Every layer stack over the group shares it: the kernel keeps the
    slot rotation on the device, so stacks can take turns in any order and in any CUDA graph. The layout depends on
    ``heads`` and ``rows`` only, and every rank passes the same values. The receive buffers hold the ``rows`` of the
    first call. A later call that asks for more rows gets the same workspace, and the caller declines a step of
    more than ``K31HelixValue.rows_served`` rows, alike on every rank.
    """
    key = _workspace_key(mapping, heads)
    if key in _WORKSPACES:
        return _WORKSPACES[key]
    from tensorrt_llm._torch.distributed.ops import (
        _get_mnnvl_workspace_comm,
        _make_mnnvl_mcast_buffer,
        _mnnvl_workspace_all_succeeded,
    )

    assert mapping.tp_size == 1, "the exchange spans a CP group whose ranks hold every head"
    # The workspace helpers span a mapping's TP group; the repurposed mapping's TP group is the CP group.
    group = mapping.repurpose_helix_cp_to_tp()
    world = group.tp_size
    comm = _get_mnnvl_workspace_comm(group)

    def check():
        device = _device()
        if _hv is None or group.tp_rank != mapping.cp_rank:
            raise RuntimeError("the kernel does not serve this group")
        if not _hv.can_run(device, world, heads, KV_LORA_RANK, V_HEAD_DIM):
            raise RuntimeError("the kernel does not serve this group or these head widths")
        served = min(_hv.MAX_ROWS, _hv.rows_per_launch(device, world, heads))
        if rows > served:
            raise RuntimeError(f"a launch serves at most {served} rows on this GPU, {rows} asked")
        size = _hv.K31HelixValue.bytes_needed(rows, heads, world)
        return -(-size // _MNNVL_GRANULARITY) * _MNNVL_GRANULARITY

    def allocate():
        # Fabric-handle (MNNVL) memory on one node too: that allocator converges each of its phases over the group,
        # so a failure on one rank throws on every rank. The NVLS allocator, which McastGPUBuffer takes without
        # fabric handles, checks its phases on each rank alone: one rank could throw while its peers wait in the
        # next handle exchange. The Helix MNNVL all-to-all that a deployment with this exchange runs uses fabric
        # memory already.
        return _make_mnnvl_mcast_buffer(comm, size, group, True)

    def build():
        buffers = [handle.get_uc_buffer(r, (size,), torch.uint8, 0) for r in range(world)]
        # Compiles the kernels: a rank that compiled one in its first step would hold its peers, whose merges
        # already wait for its pushes, for the length of the compilation.
        built = _hv.K31HelixValue(
            buffers, group.tp_rank, rows, heads, dedicated_pushers=dedicated_pushers
        )
        built.arm()
        torch.cuda.synchronize()
        # The buffers are views of the handle's memory: keep it, and the communicator, with the workspace.
        built.owner = (handle, comm)
        return built

    workspace = None
    # Every rank can serve the group, or no rank goes on to create the buffers.
    size, problem = _try(check)
    if _mnnvl_workspace_all_succeeded(comm, problem is None):
        handle, problem = _try(allocate)
        # Every rank holds the buffers, or no rank builds on them.
        if _mnnvl_workspace_all_succeeded(comm, problem is None):
            workspace, problem = _try(build)
            # Every rank has armed its buffer and compiled its kernels before any peer pushes into it.
            if not _mnnvl_workspace_all_succeeded(comm, problem is None):
                workspace = None
    if workspace is None:
        where = f"this rank ({problem})" if problem is not None else "another rank"
        logger.warning(
            f"Helix fused value exchange off: cp {world}, rank {group.tp_rank}, {heads} heads: the setup failed "
            f"on {where}. The generic combine serves every step."
        )
    else:
        # Once per CP group and rank.
        logger.info(
            f"Helix fused value exchange on: cp {world}, rank {group.tp_rank}, {heads} heads, <= {rows} rows"
            f"{', dedicated pushers' if workspace.dedicated_pushers else ''}."
        )
    _WORKSPACES[key] = workspace
    return workspace


__all__ = [
    "HelixValueExchange",
    "KV_LORA_RANK",
    "V_HEAD_DIM",
    "helix_value_exchange",
    "helix_value_rows",
    "helix_value_workspace",
]

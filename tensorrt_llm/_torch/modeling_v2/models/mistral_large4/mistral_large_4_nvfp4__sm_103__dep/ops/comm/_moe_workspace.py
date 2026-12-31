# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# MV2-EXCEPTION(kernel): extends
# ../../mistral_large_4_nvfp4__sm_107__dep/ops/comm/_moe_workspace.py for SM103 3-slot tiled
# Lamport workspaces and multi-node A2A; sm_103 and sm_107 targets are maintained independently.
"""Workspaces for the attention-DP expert path's one-shot Lamport collectives and MNNVL alltoall.

Not an entry: holds ``MoeCommWorkspace`` (built at load by ``build_moe_comm_workspace`` for
``lamport_moe_dispatch`` / ``lamport_moe_combine``) and ``MoeAlltoAllWorkspace`` (built at load by
``build_moe_alltoall`` directly over ``MnnvlMemory`` and ``torch.ops.trtllm.moe_a2a_*`` for
``a2a_moe_dispatch`` / ``a2a_moe_combine``).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Optional

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 -- registers torch.ops.trtllm.*
from tensorrt_llm._torch.distributed.mnnvl_memory import MnnvlMemory
from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.kernels._lamport import (
    ensure_process_group,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.kernels._lamport_topology import (
    check_lamport_topology,
)
from tensorrt_llm._torch.moe.fused_moe.moe_comm_timeout_guard import register_moe_comm_timeout_proxy
from tensorrt_llm.bindings import internal as _tllm_internal
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.math_utils import pad_up

from ...kernels.comm import _moe_lamport_kernel as _k

_SLOTS = int(_k.SLOTS.value)
#: Bitwise bf16 -0.0, the in-band "not arrived" word, as an int16 fill value.
_SENTINEL = int(_k.SENTINEL.value)
#: Trailing 64B-aligned words (divisible by 32) per peer slot reserved for multi-round in-band acks.
_ACK_WORDS = 32
#: Invalid expert slot id required by TRTLLM-Gen MoE kernels for unrouted rows.
_INVALID_TOKEN_EXPERT_ID = -1
#: Total-row ceiling where one-shot Lamport beats MNNVL AlltoAll when tiled Lamport is off.
_A2A_ONE_SHOT_TOTAL_ROWS = 3072
#: Maximum remote peer buffer pointers passed to the Lamport Triton kernels (supports world <= 16).
_MAX_REMOTE_PEERS = 15


@dataclass(frozen=True)
class MoeCommWorkspace:
    """The slots the attention-DP expert path's one-shot and tiled gather/reduce-scatter move rows
    through (``lamport_moe_dispatch``, ``lamport_moe_combine``, ``lamport_moe_combine_sparse``;
    kernels in ``_moe_lamport_kernel``).

    ``buffer`` is this rank's ``[3, world, region]`` bf16 symmetric buffer where
    ``region = max_rows * hidden + 32`` (trailing 64B-aligned ack words), region ``p`` of a slot
    holding what rank ``p`` sent this rank, every word -0.0 until a row lands on it and again once
    its receiver has read it. ``peers`` holds every rank's buffer address, mapped into this rank,
    in rank order. ``state`` is the ``[2]`` int32 device slot counter and its arrival count: every
    launch of either kernel reads and advances it, so the tensors are shared state although the
    dataclass is frozen. One workspace per rank per process.
    """

    hidden: int
    max_rows: int
    rank: int
    world: int
    #: The most programs one launch takes: the device's SMs, so every program is resident.
    programs: int
    buffer: torch.Tensor
    handle: object
    peers: torch.Tensor
    state: torch.Tensor
    region: int = 0
    peer_buffers: tuple[torch.Tensor, ...] = ()

    @property
    def region_words(self) -> int:
        return self.region if self.region > 0 else self.max_rows * self.hidden

    @property
    def ack_off(self) -> int:
        return self.max_rows * self.hidden

    def remote_peers(self, dtype: torch.dtype = torch.int16) -> tuple[torch.Tensor, ...]:
        """Return 15 remote peer buffer views in rotated order ``(rank + 1..world-1) % world``,
        padded with ``self.buffer`` for unused peer slots so Triton sees 16B-aligned pointer args."""
        self_v = self.buffer.view(dtype)
        if not self.peer_buffers:
            return (self_v,) * _MAX_REMOTE_PEERS
        rems = [
            self.peer_buffers[(self.rank + step) % self.world].view(dtype)
            for step in range(1, self.world)
        ]
        while len(rems) < _MAX_REMOTE_PEERS:
            rems.append(self_v)
        return tuple(rems)


def build_moe_comm_workspace(hidden: int, max_rows: int, rank: int, world: int) -> MoeCommWorkspace:
    """Bring up the group, pin and rendezvous the slots, fill them not-ready.

    Collective: every rank of the group calls it with the same ``hidden`` and ``max_rows``,
    outside any graph capture. Allocates ``3 * world * (max_rows * hidden + 32)`` bf16 of symmetric
    memory per rank and compiles nothing (the kernels are Triton, compiled on their first
    launch). Returns once every rank's slots hold the sentinel, so no rank's first row lands on
    unfilled memory.

    A group this call brought up (``ensure_process_group``) is torn down before it returns, and
    the rendezvous address it set is taken back out of the environment: nothing after the
    rendezvous uses the group (the kernels reach the peers through ``peers`` and synchronize
    in-band). A group that was already up is left as it is.
    """
    import torch.distributed as dist
    import torch.distributed._symmetric_memory as symm_mem

    already_up = dist.is_initialized()
    ensure_process_group(rank, world)
    created = not already_up
    dev = torch.device("cuda", torch.cuda.current_device())
    try:
        probe = symm_mem.empty((1,), dtype=torch.int32, device=dev)
        check_lamport_topology(probe, world)
        del probe
        region = max_rows * hidden + _ACK_WORDS
        buffer = symm_mem.empty((_SLOTS, world, region), dtype=torch.bfloat16, device=dev)
        buffer.view(torch.int16).fill_(_SENTINEL)
        group = dist.group.WORLD
        handle = symm_mem.rendezvous(buffer, group=getattr(group, "group_name", group))
        peer_buffers = tuple(
            handle.get_buffer(peer, buffer.shape, buffer.dtype) for peer in range(world)
        )
        peers = torch.tensor(
            [buf.data_ptr() for buf in peer_buffers],
            dtype=torch.int64,
            device=dev,
        )
        state = torch.zeros(2, dtype=torch.int32, device=dev)
        torch.cuda.synchronize(dev)
        dist.barrier(group=group, device_ids=[dev.index])
    finally:
        if created and dist.is_initialized():
            dist.destroy_process_group()
    return MoeCommWorkspace(
        hidden=hidden,
        max_rows=max_rows,
        rank=rank,
        world=world,
        programs=torch.cuda.get_device_properties(dev).multi_processor_count,
        buffer=buffer,
        handle=handle,
        peers=peers,
        state=state,
        region=region,
        peer_buffers=peer_buffers,
    )


def _plan_a2a_workspace_layout(
    ep_size: int,
    top_k: int,
    max_num_tokens_per_rank: int,
    hidden_size: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Compute per-rank control and payload byte offsets for ``torch.ops.trtllm.moe_a2a_*``.

    Sizes the dispatch receive region for the four NVFP4 payloads sent by
    ``a2a_moe_dispatch``: packed uint8 codes ``[tokens, hidden // 2]``, e4m3 scales
    ``[tokens, hidden // 16]``, int32 expert ids ``[tokens, top_k]``, and routing weights
    ``[tokens, top_k]`` (bf16). The combine region holds full ``dtype`` activations.
    """
    if hidden_size <= 0 or max_num_tokens_per_rank <= 0:
        raise ValueError(
            f"hidden_size ({hidden_size}) and max_num_tokens_per_rank ({max_num_tokens_per_rank}) "
            "must be positive"
        )
    tokens = ep_size * max_num_tokens_per_rank
    codes_bytes = pad_up(tokens * ((hidden_size + 1) // 2), 128)
    scales_bytes = pad_up(tokens * ((hidden_size + 15) // 16), 128)
    ids_bytes = pad_up(tokens * top_k * 4, 128)
    weights_bytes = pad_up(tokens * top_k * max(dtype.itemsize, 2), 128)
    dispatch_bytes = codes_bytes + scales_bytes + ids_bytes + weights_bytes
    combine_element_size = max(dtype.itemsize, 2)
    combine_input_bytes = tokens * hidden_size * combine_element_size
    return torch.ops.trtllm.moe_a2a_get_workspace_layout(
        ep_size,
        max_num_tokens_per_rank,
        top_k,
        dispatch_bytes,
        combine_input_bytes,
        None,
    )


class _MoeA2ATimeoutProxy:
    """Applies MoE communication timeout scopes to ``torch.ops.trtllm.moe_a2a_*``."""

    name = "Ml4MoeAlltoAll"

    def set_timeout_seconds(self, seconds: Optional[int]) -> None:
        torch.ops.trtllm.moe_a2a_set_timeout(0 if seconds is None else seconds)


_A2A_TIMEOUT_PROXY = _MoeA2ATimeoutProxy()


class MoeAlltoAllWorkspace:
    """Lightweight MNNVL one-sided MoE AlltoAll workspace backed directly by ``MnnvlMemory`` and
    ``torch.ops.trtllm.moe_a2a_*`` (fence transport, ``payload_in_workspace=True``).

    Each rank writes every local token only into peer ranks that own at least one of its top-k
    experts, sanitizes unrouted receive slots to ``invalid_token_expert_id`` (-1), exposes the
    in-workspace combine payload view so the MoE runner writes directly into it, and combines
    partials back to originating ranks.
    """

    def __init__(
        self,
        mapping: Mapping,
        num_experts: int,
        top_k: int,
        max_num_tokens_per_rank: int,
        hidden_size: int,
        dtype: torch.dtype = torch.bfloat16,
        *,
        payload_in_workspace: bool = True,
    ) -> None:
        if mapping.has_cp_helix():
            raise ValueError("MoeAlltoAllWorkspace does not support Helix context parallelism")
        if mapping.world_size != mapping.moe_ep_size or mapping.moe_tp_size != 1:
            raise RuntimeError(
                f"MoeAlltoAllWorkspace requires pure expert parallelism over all ranks: {mapping}"
            )
        max_ranks = int(_tllm_internal.thop.MOE_A2A_MAX_RANKS)
        if mapping.moe_ep_size > max_ranks:
            raise RuntimeError(
                f"MoeAlltoAllWorkspace supports at most {max_ranks} EP ranks, "
                f"got {mapping.moe_ep_size}"
            )

        self.ep_rank: int = int(mapping.moe_ep_rank)
        self.ep_size: int = int(mapping.moe_ep_size)
        self.num_experts: int = int(num_experts)
        self.top_k: int = int(top_k)
        self.max_num_tokens_per_rank: int = int(max_num_tokens_per_rank)
        self.hidden_size: int = int(hidden_size)
        self.dtype: torch.dtype = dtype
        self.payload_in_workspace: bool = bool(payload_in_workspace)
        self.invalid_token_expert_id: int = _INVALID_TOKEN_EXPERT_ID

        self.metainfo: torch.Tensor = _plan_a2a_workspace_layout(
            self.ep_size,
            self.top_k,
            self.max_num_tokens_per_rank,
            self.hidden_size,
            self.dtype,
        )
        size_index = int(_tllm_internal.thop.MOE_A2A_WORKSPACE_SIZE_INDEX)
        self.workspace_size_per_rank: int = int(self.metainfo[size_index])

        MnnvlMemory.initialize()
        register_moe_comm_timeout_proxy(_A2A_TIMEOUT_PROXY)
        self.mnnvl_mem: Optional[MnnvlMemory] = MnnvlMemory(mapping, self.workspace_size_per_rank)
        self.workspace: Optional[torch.Tensor] = self.mnnvl_mem.as_torch_strided_tensor(torch.uint8)
        torch.ops.trtllm.moe_a2a_initialize(
            self.workspace, self.metainfo, self.ep_rank, self.ep_size
        )

        self._destroyed: bool = False
        self._dispatch_state: dict[str, object] = {"phase": "idle"}

    def _require_ready(self) -> tuple[MnnvlMemory, torch.Tensor]:
        if self._destroyed or self.mnnvl_mem is None or self.workspace is None:
            raise RuntimeError("MoeAlltoAllWorkspace has been destroyed")
        if not self.mnnvl_mem.mapped:
            raise RuntimeError("MoeAlltoAllWorkspace MNNVL handles are unmapped")
        return self.mnnvl_mem, self.workspace

    def reset_state(self) -> None:
        """Reset dispatch/combine pairing state to idle."""
        self._dispatch_state = {"phase": "idle"}

    def dispatch(
        self,
        hidden_states: torch.Tensor,
        hidden_states_sf: Optional[torch.Tensor],
        token_selected_slots: torch.Tensor,
        token_final_scales: Optional[torch.Tensor],
        all_rank_num_tokens: Sequence[int],
    ) -> tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor, Optional[torch.Tensor]]:
        """Dispatch local payloads to peer ranks holding their selected experts."""
        _, workspace = self._require_ready()
        if self._dispatch_state.get("phase") == "dispatched":
            raise RuntimeError("dispatch called twice without an intervening combine")

        runtime_max = int(max(all_rank_num_tokens))
        payloads: list[torch.Tensor] = [hidden_states]
        if hidden_states_sf is not None:
            payloads.append(hidden_states_sf)
        payloads.append(token_selected_slots)
        if token_final_scales is not None:
            payloads.append(token_final_scales)

        recv_buffers, combine_payload_offset, _ = torch.ops.trtllm.moe_a2a_dispatch(
            token_selected_slots,
            payloads,
            workspace,
            self.metainfo,
            runtime_max,
            self.ep_rank,
            self.ep_size,
            self.top_k,
            self.num_experts,
            None,
            None,
            None,
            False,
            None,
            False,
        )
        hidden_recv = recv_buffers[0]
        if hidden_states_sf is not None:
            sf_recv: Optional[torch.Tensor] = recv_buffers[1]
            slots_recv = recv_buffers[2]
            scales_recv: Optional[torch.Tensor] = (
                recv_buffers[3] if token_final_scales is not None else None
            )
        else:
            sf_recv = None
            slots_recv = recv_buffers[1]
            scales_recv = recv_buffers[2] if token_final_scales is not None else None

        torch.ops.trtllm.moe_a2a_sanitize_expert_ids(
            slots_recv,
            workspace,
            self.metainfo,
            self.ep_rank,
            self.invalid_token_expert_id,
        )

        self._dispatch_state = {
            "phase": "dispatched",
            "combine_payload_offset": int(combine_payload_offset),
            "local_num_tokens": int(token_selected_slots.size(0)),
            "runtime_max_tokens_per_rank": runtime_max,
        }

        hidden_recv = hidden_recv.view(-1, hidden_recv.shape[-1])
        if sf_recv is not None:
            sf_recv = sf_recv.view(-1, sf_recv.shape[-1])
        slots_recv = slots_recv.view(-1, slots_recv.shape[-1])
        if scales_recv is not None:
            scales_recv = scales_recv.view(-1, scales_recv.shape[-1])
        return hidden_recv, sf_recv, slots_recv, scales_recv

    def get_combine_payload_tensor_in_workspace(
        self,
        runtime_max_tokens_per_rank: int,
        hidden_size: int,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Return the ``[ep_size * runtime_max_tokens_per_rank, hidden_size]`` combine input view
        backed directly by this rank's MNNVL workspace."""
        _, workspace = self._require_ready()
        if self._dispatch_state.get("phase") != "dispatched":
            raise RuntimeError(
                "get_combine_payload_tensor_in_workspace called before a successful dispatch"
            )
        return torch.ops.trtllm.moe_a2a_get_combine_payload_tensor(
            workspace,
            self.metainfo,
            self.ep_rank,
            self.ep_size,
            int(runtime_max_tokens_per_rank),
            dtype,
            int(hidden_size),
        )

    def combine(self, final_hidden_states: torch.Tensor) -> torch.Tensor:
        """Combine expert partials back to their originating ranks."""
        _, workspace = self._require_ready()
        if self._dispatch_state.get("phase") != "dispatched":
            raise RuntimeError("combine called before a successful dispatch")

        local_num_tokens = int(self._dispatch_state["local_num_tokens"])
        combine_payload_offset = int(self._dispatch_state["combine_payload_offset"])
        runtime_max = int(self._dispatch_state["runtime_max_tokens_per_rank"])

        if final_hidden_states.dim() == 2:
            final_hidden_states = final_hidden_states.view(
                self.ep_size, runtime_max, final_hidden_states.shape[-1]
            )
        elif final_hidden_states.dim() != 3:
            raise ValueError(
                f"final_hidden_states must be 2D or 3D, got {final_hidden_states.dim()}D"
            )

        output = torch.ops.trtllm.moe_a2a_combine(
            final_hidden_states,
            local_num_tokens,
            workspace,
            self.metainfo,
            runtime_max,
            self.ep_rank,
            self.ep_size,
            self.top_k,
            combine_payload_offset,
            self.payload_in_workspace,
            False,
            False,
            None,
            False,
        )
        self.reset_state()
        return output

    def destroy(self) -> None:
        """Release the MNNVL workspace once all ranks finish using it."""
        if self._destroyed:
            return
        self._destroyed = True
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.workspace = None
        self.mnnvl_mem = None
        self._dispatch_state = {"phase": "destroyed"}


def build_moe_alltoall(
    mapping: Mapping, num_experts: int, top_k: int, max_rows: int, hidden: int
) -> MoeAlltoAllWorkspace:
    """Build the expert path's MNNVL one-sided alltoall over ``mapping``'s expert-parallel ranks
    for steps of up to ``max_rows`` rows per rank (``payload_in_workspace=True``).

    Collective over the expert-parallel ranks, outside any graph capture. The workspace uses MNNVL
    memory exchanged over the MPI session, so no torch.distributed group stays up.
    """
    assert mapping.moe_ep_size == mapping.tp_size and mapping.moe_tp_size == 1, (
        f"the alltoall spans the attention-DP ranks as experts: {mapping}"
    )
    return MoeAlltoAllWorkspace(
        mapping=mapping,
        num_experts=num_experts,
        top_k=top_k,
        max_num_tokens_per_rank=max_rows,
        hidden_size=hidden,
        dtype=torch.bfloat16,
        payload_in_workspace=True,
    )


@dataclass(frozen=True)
class MoeCommHandle:
    """Load-time MoE communication bundle for ``moe_dispatch`` and ``moe_combine``.

    Holds the Lamport workspace (single-round up to ``one_shot_max_rows``, or multi-round tiled
    across all step sizes when ``tiled_lamport=True``) alongside the optional large-step fallback:
    MNNVL one-sided AlltoAll (allocated lazily via ``get_a2a`` only if invoked) or NCCL
    ``allgather_list`` / per-tensor ``allgather`` + ``reducescatter`` (``dp_group``, ``dp_pg``).
    """

    lamport: MoeCommWorkspace
    a2a: Optional[MoeAlltoAllWorkspace]
    dp_group: list[int]
    dp_pg: Optional[object]
    hidden: int
    one_shot_max_rows: int
    tiled_lamport: bool = False
    local_experts: int = 0
    use_pdl: bool = True
    _a2a_spec: Optional[tuple[Mapping, int, int, int]] = None
    _a2a_cache: list[Optional[MoeAlltoAllWorkspace]] = field(default_factory=lambda: [None])


def get_a2a(comm: MoeCommHandle) -> Optional[MoeAlltoAllWorkspace]:
    """Return the MNNVL AlltoAll workspace, lazily allocating it on first use if configured."""
    if comm.a2a is not None:
        return comm.a2a
    if comm._a2a_cache[0] is not None:
        return comm._a2a_cache[0]
    if comm._a2a_spec is None:
        return None
    mapping, num_experts, top_k, max_num_tokens = comm._a2a_spec
    ws = build_moe_alltoall(mapping, num_experts, top_k, max_num_tokens, comm.hidden)
    comm._a2a_cache[0] = ws
    return ws


def build_moe_comm_handle(
    mapping: Mapping,
    hidden: int,
    num_experts: int,
    top_k: int,
    max_num_tokens: int,
    one_shot_max_rows: int,
    a2a_world: int | Sequence[int],
    dp_pg: Optional[object],
    lamport_max_rows: Optional[int] = None,
    *,
    use_pdl: bool | None = None,
) -> MoeCommHandle:
    """Build the rank's load-time MoE communication workspaces and select the large-step backend."""
    pdl = get_env_enable_pdl() if use_pdl is None else bool(use_pdl)
    dp_group = list(mapping.tp_group)
    ring_rows = (
        one_shot_max_rows if lamport_max_rows is None else max(one_shot_max_rows, lamport_max_rows)
    )
    lamport = build_moe_comm_workspace(hidden, ring_rows, mapping.tp_rank, len(dp_group))
    a2a_worlds = (a2a_world,) if isinstance(a2a_world, int) else tuple(a2a_world)
    tiled_lamport = len(dp_group) in a2a_worlds
    a2a_spec = (
        (mapping, num_experts, top_k, max_num_tokens)
        if max_num_tokens > one_shot_max_rows and len(dp_group) in a2a_worlds
        else None
    )
    world = len(dp_group)
    local_experts = num_experts // world if (world > 0 and num_experts % world == 0) else 0
    if (
        local_experts > 0
        and top_k == 4
        and hidden % 256 == 0
        and 8 <= world <= 16
        and isinstance(getattr(lamport, "buffer", None), torch.Tensor)
        and lamport.buffer.is_cuda
    ):
        from .lamport_moe_dispatch import precompile_sparse_dispatch

        precompile_sparse_dispatch(
            lamport.buffer.device.index,
            hidden=hidden,
            world=world,
            local_experts=local_experts,
            use_pdl=pdl,
        )
    return MoeCommHandle(
        lamport=lamport,
        a2a=None,
        dp_group=dp_group,
        dp_pg=dp_pg,
        hidden=hidden,
        one_shot_max_rows=one_shot_max_rows,
        tiled_lamport=tiled_lamport,
        local_experts=local_experts,
        use_pdl=pdl,
        _a2a_spec=a2a_spec,
    )


def _has_a2a(comm: MoeCommHandle) -> bool:
    return comm.a2a is not None or comm._a2a_cache[0] is not None or comm._a2a_spec is not None


def use_one_shot(counts: Sequence[int], comm: MoeCommHandle) -> bool:
    """Return True when ``counts`` routes through Lamport rather than A2A or NCCL."""
    widest = max(counts)
    if comm.tiled_lamport:
        if widest <= comm.one_shot_max_rows or not _has_a2a(comm):
            return True
        world = len(comm.dp_group)
        if world == 4:
            return False
        if world == 8:
            # At W=8, MNNVL A2A wins across widest <= 8192 and fill > 33%, while tiled sparse
            # Lamport wins on extreme ragged large steps (1P7D/2P6D at widest > 8192).
            return widest > 8192 and 3 * sum(counts) <= world * widest
        return widest > 8192 and 20 * sum(counts) <= 3 * world * widest
    if widest > comm.one_shot_max_rows:
        return False
    return not _has_a2a(comm) or sum(counts) <= _A2A_ONE_SHOT_TOTAL_ROWS


def moe_combine_payload(counts: Sequence[int], comm: MoeCommHandle) -> Optional[torch.Tensor]:
    """Return the in-workspace combine payload when this step uses MNNVL AlltoAll, else None."""
    if use_one_shot(counts, comm):
        return None
    a2a = get_a2a(comm)
    if a2a is None:
        return None
    return a2a.get_combine_payload_tensor_in_workspace(max(counts), comm.hidden, torch.bfloat16)

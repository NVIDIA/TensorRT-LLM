# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MNNVL one-sided MoE AlltoAll workspace shared by SM103 and SM107 DEP targets."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Optional

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 -- registers torch.ops.trtllm.*
from tensorrt_llm._torch.distributed.mnnvl_memory import MnnvlMemory
from tensorrt_llm._torch.moe.fused_moe.moe_comm_timeout_guard import register_moe_comm_timeout_proxy
from tensorrt_llm.bindings import internal as _tllm_internal
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.math_utils import pad_up

#: Invalid expert slot id required by TRTLLM-Gen MoE kernels for unrouted rows.
_INVALID_TOKEN_EXPERT_ID = -1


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

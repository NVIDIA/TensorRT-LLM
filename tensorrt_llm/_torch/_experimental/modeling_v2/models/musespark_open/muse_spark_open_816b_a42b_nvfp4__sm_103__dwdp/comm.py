# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The MoE communication of every layer: the built-in one-sided NVLink object, and its re-class.

Under attention data parallelism with moe_tp 1 the built-in ``ConfigurableMoE`` of every
layer -- the 60 NVFP4 layers and the two BF16 layers alike -- builds an
``NVLinkOneSided`` communication object (``experts.comm``) that dispatches each rank's
rows to the experts' owners and combines the finalized rows back. Every dispatch and
combine of this target goes through those objects; that is a precondition of every
composition (``dispatch.NVLINK_ONE_SIDED_ON_EVERY_MOE_LAYER``), checked here.

The rule that keeps the eight ranks' collectives symmetric, which every later change to
this communication follows: the protocol of a round is chosen inside the communication
object, from facts every rank agrees on (the round's ``runtime_max_tokens_per_rank``, the
maximum of all ranks' token counts, and the layer's own construction facts), never by
the target that runs the step. Ranks in different phases of one step -- one rank's
``PrefillTarget`` beside another's ``DecodeTarget`` -- then issue the same collectives in
the same order.

``Dep8NVLinkOneSided`` is that rule as a class. The ``a2a_decode`` fast path re-classes every
layer's communication object (all 62: the two BF16-expert layers' too, whose built-in calls
reach the same object) and gives it round protocols; ``a2a_context_combine`` gives it combine
kernels for the stock protocol's large rounds. Per round:

* **dispatch**: the first protocol of ``_d8_protocols`` whose ``dispatch_refusal`` is None takes
  the round, else the stock fence protocol (the built-in ``dispatch``, unchanged) does. A
  protocol's refusal reads agreed facts only: the round's maximum and the layer's payload
  widths and dtypes. The protocol is recorded in the dispatch state, so the round's combine is
  the same protocol's (a protocol's dispatch and combine share its synchronisation words).
* **combine**: after a protocol's dispatch, that protocol's combine. After a stock dispatch, the
  first kernel of ``_d8_combines`` whose ``combine_refusal`` is None (a stock-protocol combine:
  same flags and workspace words as the stock one), else the built-in ``combine``.
* **reset_state**: a protocol dispatch abandoned without its combine is resynchronised by its
  protocol (``abandon``) before the state returns to idle.

The protocol path's dispatch and combine are the built-in methods' bodies with the kernel call
replaced; everything around it (the state machine, the region checks, the rank-mask snapshot,
the watchdog) is the built-in code's, copied. A later protocol -- another dispatch / combine
pair with its own envelope -- is one more entry of ``_d8_protocols``, ahead of or behind the v2
one; nothing here changes for it.

Host state under CUDA graphs: the choice runs at capture on the bucket's facts (``max`` of a
uniform ``all_rank_num_tokens`` is the bucket), the dispatch state is set and cleared inside the
same forward, and every per-round counter of a protocol is a device word its kernels advance.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import torch

from tensorrt_llm._torch.moe.fused_moe.communication.nvlink_one_sided import NVLinkOneSided
from tensorrt_llm.logger import logger

from .dispatch import TAG


def moe_comms(text_model: Any) -> List[Tuple[int, Any]]:
    """``(layer index, the layer's MoE communication object or None)`` for every decoder layer."""
    found = []
    for index, layer in enumerate(text_model.layers):
        experts = getattr(getattr(layer, "feed_forward", None), "experts", None)
        found.append((index, getattr(experts, "comm", None)))
    return found


def every_moe_layer_on_nvlink_one_sided(text_model: Any) -> bool:
    """Whether every decoder layer's MoE communicates through an ``NVLinkOneSided`` object."""
    comms = moe_comms(text_model)
    return bool(comms) and all(isinstance(comm, NVLinkOneSided) for _, comm in comms)


#: The kernel name the built-in methods' rounds are recorded under.
STOCK = "stock"


class Dep8NVLinkOneSided(NVLinkOneSided):
    """The built-in one-sided NVLink communication, its kernels chosen per round (module docstring).

    Never constructed: ``adopt`` re-classes the object the built-in ``ConfigurableMoE`` built, so
    its workspace, metadata and lifecycle stay the built-in ones. The class adds methods and plain
    attributes only.
    """

    #: Round protocols, in preference order (``kernels.a2a_decode.V2Protocol``, ...): each has
    #: ``name``, ``sanitizes``, ``dispatch_refusal``, ``dispatch``, ``combine``, ``abandon``.
    _d8_protocols: Tuple[Any, ...] = ()
    #: Combine kernels for a stock-dispatched round, in preference order
    #: (``kernels.a2a_context_combine.CtxCombine``): each has ``name``, ``combine_refusal``, ``combine``.
    _d8_combines: Tuple[Any, ...] = ()
    #: The last eager round's ``(dispatch kernel, combine kernel)`` names (a host record for tests
    #: and logs; a CUDA-graph replay runs no host code and does not update it).
    _d8_last_round: Tuple[str, str] = (STOCK, STOCK)
    #: Eager rounds per ``(dispatch, combine)`` name pair on this object (same caveat).
    _d8_round_counts: Optional[Dict[Tuple[str, str], int]] = None

    @classmethod
    def adopt(cls, comm: NVLinkOneSided) -> "Dep8NVLinkOneSided":
        """Re-class one built-in communication object (idempotent).

        Raises:
            TypeError: if ``comm`` is neither the built-in ``NVLinkOneSided`` nor this class.
        """
        if type(comm) not in (NVLinkOneSided, cls):
            raise TypeError(
                f"{TAG} dep8 re-classes the built-in NVLinkOneSided, got {type(comm).__name__}"
            )
        comm.__class__ = cls
        if comm._d8_round_counts is None:
            comm._d8_round_counts = {}
        return comm

    # ------------------------------------------------------------------ choice

    def _d8_round_protocol(
        self,
        hidden_states: torch.Tensor,
        hidden_states_sf: Optional[torch.Tensor],
        token_selected_slots: torch.Tensor,
        token_final_scales: Optional[torch.Tensor],
        all_rank_num_tokens: List[int],
        kwargs: dict,
    ) -> Optional[Any]:
        """The protocol that takes this round, or None for the stock protocol. Agreed facts only."""
        if not self._d8_protocols or not all_rank_num_tokens:
            return None
        runtime_max = max(all_rank_num_tokens)
        payloads = _payloads(
            hidden_states, hidden_states_sf, token_selected_slots, token_final_scales
        )
        index = _expert_id_payload_index(payloads, token_final_scales)
        for protocol in self._d8_protocols:
            why = protocol.dispatch_refusal(
                self, runtime_max, payloads, token_selected_slots, index, kwargs
            )
            if why is None:
                return protocol
            if why != getattr(
                protocol, "EXPECTED", None
            ):  # the expected case: prefill-sized rounds
                logger.info_once(
                    f"{TAG} dep8 {protocol.name}: stock kernels for a round of this layer: {why}",
                    key=("dep8_a2a_decline", protocol.name, why),
                )
        return None

    def _d8_round_combine(self, final_hidden_states: torch.Tensor) -> Optional[Any]:
        """The stock-protocol combine kernel that takes this round, or None for the stock combine."""
        state = self._dispatch_state
        if not self._d8_combines or state.get("phase") != "dispatched":
            return None
        runtime_max = state.get("runtime_max_tokens_per_rank")
        if runtime_max is None:
            return None
        for kernel in self._d8_combines:
            why = kernel.combine_refusal(self, final_hidden_states, int(runtime_max))
            if why is None:
                return kernel
            if why != getattr(kernel, "EXPECTED", None):  # the expected case: decode-sized rounds
                logger.info_once(
                    f"{TAG} dep8 {kernel.name}: stock combine for a round of this layer: {why}",
                    key=("dep8_a2a_combine_decline", kernel.name, why.split(";")[0]),
                )
        return None

    def _d8_record(self, dispatch_name: str, combine_name: str, runtime_max: int) -> None:
        pair = (dispatch_name, combine_name)
        self._d8_last_round = pair
        counts = self._d8_round_counts
        if counts is not None:
            if pair not in counts:
                logger.info_once(
                    f"{TAG} dep8 a2a: first round on dispatch {dispatch_name} / combine {combine_name}: "
                    f"runtime_max_tokens_per_rank={runtime_max}",
                    key=("dep8_a2a_first", pair),
                )
            counts[pair] = counts.get(pair, 0) + 1

    # ------------------------------------------------------------------ dispatch

    def dispatch(
        self,
        hidden_states: torch.Tensor,
        hidden_states_sf: Optional[torch.Tensor],
        token_selected_slots: torch.Tensor,
        token_final_scales: Optional[torch.Tensor],
        all_rank_num_tokens: List[int],
        use_dp_padding: Optional[bool] = None,
        **kwargs,
    ):
        protocol = self._d8_round_protocol(
            hidden_states,
            hidden_states_sf,
            token_selected_slots,
            token_final_scales,
            all_rank_num_tokens,
            kwargs,
        )
        if protocol is None:
            return super().dispatch(
                hidden_states,
                hidden_states_sf,
                token_selected_slots,
                token_final_scales,
                all_rank_num_tokens,
                use_dp_padding,
                **kwargs,
            )
        return self._d8_protocol_dispatch(
            protocol,
            hidden_states,
            hidden_states_sf,
            token_selected_slots,
            token_final_scales,
            all_rank_num_tokens,
            kwargs,
        )

    def _d8_protocol_dispatch(
        self,
        protocol: Any,
        hidden_states: torch.Tensor,
        hidden_states_sf: Optional[torch.Tensor],
        token_selected_slots: torch.Tensor,
        token_final_scales: Optional[torch.Tensor],
        all_rank_num_tokens: List[int],
        kwargs: dict,
    ):
        """The built-in ``dispatch`` with its kernel call replaced by ``protocol.dispatch``."""
        from tensorrt_llm._torch.alltoall_watchdog import reject_rank_mask_cuda_graph_capture

        self._require_mapped()
        if self._dispatch_state.get("phase") == "dispatched":
            raise RuntimeError("dispatch called twice without an intervening combine")
        reject_rank_mask_cuda_graph_capture(self._rank_mask_enabled)

        runtime_max_tokens_per_rank = max(all_rank_num_tokens)
        # A local copy only where a payload is strided or misaligned (never in this target's
        # chain): the kernel reads 8-B words at row * bytes. Local placement, not a round fact.
        token_selected_slots = _aligned(token_selected_slots)
        payloads = _payloads(
            _aligned(hidden_states),
            None if hidden_states_sf is None else _aligned(hidden_states_sf),
            token_selected_slots,
            None if token_final_scales is None else _aligned(token_final_scales),
        )
        dispatch_payload_end = self._check_dispatch_region(payloads, runtime_max_tokens_per_rank)
        expert_id_payload_index = _expert_id_payload_index(payloads, token_final_scales)

        requested_active_rank_mask = kwargs.get("active_rank_mask")
        if not self._rank_mask_enabled and requested_active_rank_mask is not None:
            raise ValueError("active_rank_mask requires committed EP group health")
        active_rank_mask_snapshot = self._watchdog_coordinator.capture_active_rank_mask(
            requested_active_rank_mask
        )
        active_rank_mask = active_rank_mask_snapshot.active_rank_mask

        recv_buffers, combine_payload_offset = protocol.dispatch(
            self,
            token_selected_slots,
            payloads,
            runtime_max_tokens_per_rank,
            expert_id_payload_index,
        )
        self._watchdog_coordinator.watch_collective(
            self._alltoall_watchdog, "dispatch", active_rank_mask
        )
        self._dispatch_state["eplb_gathered_stats"] = None
        if int(combine_payload_offset) != dispatch_payload_end:
            raise RuntimeError("native A2A dispatch layout disagrees with the reserved layout")
        self._dispatch_state["dispatch_payload_end"] = dispatch_payload_end
        self._dispatch_state["combine_payload_offset"] = self._workspace_state.get(
            "combine_storage_offset", dispatch_payload_end
        )
        self._dispatch_state["local_num_tokens"] = token_selected_slots.size(0)
        self._dispatch_state["runtime_max_tokens_per_rank"] = runtime_max_tokens_per_rank
        self._dispatch_state["active_rank_mask_snapshot"] = active_rank_mask_snapshot
        self._dispatch_state["d8_protocol"] = protocol
        self._dispatch_state["phase"] = "dispatched"

        hidden_states_recv = recv_buffers[0]
        if hidden_states_sf is not None:
            hidden_states_sf_recv = recv_buffers[1]
            token_selected_slots_recv = recv_buffers[2]
            token_final_scales_recv = recv_buffers[3] if token_final_scales is not None else None
        else:
            hidden_states_sf_recv = None
            token_selected_slots_recv = recv_buffers[1]
            token_final_scales_recv = recv_buffers[2] if token_final_scales is not None else None

        if not protocol.sanitizes:
            torch.ops.trtllm.moe_a2a_sanitize_expert_ids(
                token_selected_slots_recv,
                self.workspace,
                self.moe_a2a_metainfo,
                self.ep_rank,
                int(self.invalid_token_expert_id),
            )

        hidden_states_recv = hidden_states_recv.view(-1, hidden_states_recv.shape[-1])
        if hidden_states_sf_recv is not None:
            hidden_states_sf_recv = hidden_states_sf_recv.view(-1, hidden_states_sf_recv.shape[-1])
        token_selected_slots_recv = token_selected_slots_recv.view(
            -1, token_selected_slots_recv.shape[-1]
        )
        if token_final_scales_recv is not None:
            token_final_scales_recv = token_final_scales_recv.view(
                -1, token_final_scales_recv.shape[-1]
            )
        return (
            hidden_states_recv,
            hidden_states_sf_recv,
            token_selected_slots_recv,
            token_final_scales_recv,
        )

    # ------------------------------------------------------------------ combine

    def combine(self, final_hidden_states: torch.Tensor, **kwargs) -> torch.Tensor:
        state = self._dispatch_state
        runtime_max = state.get("runtime_max_tokens_per_rank")
        protocol = state.get("d8_protocol") if state.get("phase") == "dispatched" else None
        if protocol is not None:
            output = self._d8_protocol_combine(protocol.combine, final_hidden_states, kwargs)
            self._d8_record(protocol.name, protocol.name, runtime_max)
            return output
        kernel = self._d8_round_combine(final_hidden_states)
        if kernel is not None:
            output = self._d8_protocol_combine(kernel.combine, final_hidden_states, kwargs)
            self._d8_record(STOCK, kernel.name, runtime_max)
            return output
        output = super().combine(final_hidden_states, **kwargs)
        if runtime_max is not None:
            self._d8_record(STOCK, STOCK, runtime_max)
        return output

    def _d8_protocol_combine(
        self, combine_fn: Any, final_hidden_states: torch.Tensor, kwargs: dict
    ) -> torch.Tensor:
        """The built-in ``combine`` with its kernel call replaced by ``combine_fn``."""
        from tensorrt_llm._torch.alltoall_watchdog import (
            ActiveRankMaskSnapshot,
            reject_rank_mask_cuda_graph_capture,
        )

        self._require_mapped()
        if self._dispatch_state.get("phase") != "dispatched":
            raise RuntimeError("combine called before a successful dispatch")
        reject_rank_mask_cuda_graph_capture(self._rank_mask_enabled)

        local_num_tokens = self._dispatch_state.get("local_num_tokens")
        combine_payload_offset = self._dispatch_state.get("combine_payload_offset")
        runtime_max_tokens_per_rank = self._dispatch_state.get("runtime_max_tokens_per_rank")
        if (
            local_num_tokens is None
            or combine_payload_offset is None
            or runtime_max_tokens_per_rank is None
        ):
            raise RuntimeError("combine called but dispatch state is missing")

        if final_hidden_states.dim() == 2:
            hidden_size = final_hidden_states.shape[-1]
            final_hidden_states = final_hidden_states.view(
                self.ep_size, runtime_max_tokens_per_rank, hidden_size
            )
        elif final_hidden_states.dim() != 3:
            raise ValueError(
                f"final_hidden_states must be 2D or 3D, got {final_hidden_states.dim()}D"
            )
        active_rank_mask_snapshot = self._dispatch_state.get("active_rank_mask_snapshot")
        if not isinstance(active_rank_mask_snapshot, ActiveRankMaskSnapshot):
            raise RuntimeError("combine called but dispatch rank-mask snapshot is missing")
        requested_active_rank_mask = kwargs.get("active_rank_mask")
        if not self._rank_mask_enabled and requested_active_rank_mask is not None:
            raise ValueError("active_rank_mask requires committed EP group health")
        active_rank_mask = self._watchdog_coordinator.active_rank_mask_for_combine(
            active_rank_mask_snapshot,
            requested_active_rank_mask,
        )
        combine_payload_offset = self._reserve_combine_region(
            final_hidden_states.shape[-1], final_hidden_states.dtype
        )
        output = combine_fn(
            self,
            final_hidden_states,
            int(local_num_tokens),
            int(runtime_max_tokens_per_rank),
            int(combine_payload_offset),
        )
        self._watchdog_coordinator.watch_collective(
            self._alltoall_watchdog, "combine", active_rank_mask
        )
        # The round is complete: idle without reset_state (which would resync an abandoned dispatch).
        self._dispatch_state = {"phase": "idle"}
        return output

    # ------------------------------------------------------------------ state

    def reset_state(self) -> None:
        """The built-in reset; a protocol dispatch abandoned without its combine is resynchronised
        by its protocol first (every rank must take this path, as for any aborted round)."""
        state = getattr(self, "_dispatch_state", None) or {}
        protocol = state.get("d8_protocol")
        if state.get("phase") == "dispatched" and protocol is not None:
            protocol.abandon(self)
        super().reset_state()

    def checkpoint_prepare(self) -> None:
        """The built-in checkpoint, refused while a protocol is installed: its synchronisation region
        lies outside the workspace the lifecycle detaches and restores."""
        if self._d8_protocols:
            raise RuntimeError(
                f"{TAG} dep8: checkpointing the MoE all-to-all workspace is not supported with the "
                f"round protocols {[p.name for p in self._d8_protocols]} installed"
            )
        super().checkpoint_prepare()


def _payloads(
    hidden_states, hidden_states_sf, token_selected_slots, token_final_scales
) -> List[torch.Tensor]:
    """The built-in dispatch's payload list, in its order: rows, their scales, ids, routing scales."""
    payloads = [hidden_states]
    if hidden_states_sf is not None:
        payloads.append(hidden_states_sf)
    payloads.append(token_selected_slots)
    if token_final_scales is not None:
        payloads.append(token_final_scales)
    return payloads


def _expert_id_payload_index(payloads: List[torch.Tensor], token_final_scales) -> int:
    return len(payloads) - (2 if token_final_scales is not None else 1)


def _aligned(tensor: torch.Tensor) -> torch.Tensor:
    """``tensor``, or a contiguous 16-B aligned copy of it when it is neither."""
    if tensor.is_contiguous() and tensor.data_ptr() % 16 == 0:
        return tensor
    return tensor.contiguous().clone()

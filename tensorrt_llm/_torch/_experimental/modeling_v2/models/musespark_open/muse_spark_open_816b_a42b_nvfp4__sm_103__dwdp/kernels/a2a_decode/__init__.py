# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Host side of ``a2a_decode``: the v2 round protocol of the MoE all-to-all, and its install.

``V2Protocol`` is one round protocol of ``comm.Dep8NVLinkOneSided``: one dispatch kernel
(``ops/comm/a2a_v2_dispatch``) and one combine kernel (``ops/comm/a2a_v2_combine``) instead of the
stock five (prepare, dispatch, sanitize; prepare, combine), synchronised through the protocol's
own sync region (``transport``). It takes a round when every fact it reads is one all eight ranks
agree on -- the round's ``runtime_max_tokens_per_rank`` (1..128) and the layer's payload rows (a
construction fact: the NVFP4 layers' 2,352 B fit an LL row, the BF16-expert layers' 8,240 B do
not) -- so every rank takes the same protocol for the same round, whichever target it runs.

``install`` (the ``load`` hook) re-classes every MoE layer's communication as
``Dep8NVLinkOneSided`` and gives it this protocol, after the weights load (the shell is
constructed under meta initialisation, and the sync region is real device memory). Collective, in
this order on every rank: the refusal, agreed; the library's build and load, agreed; the sync
region of each shared workspace (its allocation is collective); the re-class. Idempotent.
"""

from __future__ import annotations

from typing import Any, List, Optional, Sequence, Tuple

import torch

from ... import gen_levers as _gen_levers
from ...dispatch import TAG
from . import transport

#: gen lever ``gen_pad_route``: the process's real-row word (a CUDA int32 tensor of one element) every v2 dispatch
#: reads, or None (off: every row of a round routes). Process-wide like the protocol object: one target model per
#: process.
_REAL_ROWS: List[Optional[torch.Tensor]] = [None]


def set_real_rows(word: Optional[torch.Tensor]) -> None:
    """``gen_pad_route``: every later v2 dispatch of this process routes only the rows before ``word`` (None: all)."""
    _REAL_ROWS[0] = word


class V2Protocol:
    """The v2 round protocol: ``a2a_v2_dispatch`` + ``a2a_v2_combine`` over ``transport``'s region."""

    name = "a2a_v2"
    #: The dispatch kernel writes invalid expert ids into the empty receive slots itself.
    sanitizes = True

    def __init__(
        self, timeout_cycles: int, max_tokens: int, ll_row_bytes: int, wide_rows: bool = False
    ) -> None:
        self.timeout_cycles = int(timeout_cycles)
        self.max_tokens = int(max_tokens)
        self.ll_row_bytes = int(ll_row_bytes)
        #: gen lever ``a2a_bf16_rows``: a round whose dispatch row exceeds the LL row (the BF16-expert layers' 8,240 B)
        #: runs the fence-protocol dispatch (``a2a_v2_dispatch(ll=False)``: plain rows into the workspace, one
        #: ``fence.acq_rel.sys`` per CTA and a per-(source, slot) flag) instead of the stock kernels. The row size is
        #: a construction fact of the layer, so every rank takes the same variant for the same round.
        self.wide_rows = bool(wide_rows)
        #: The refusal of a prefill-sized round (expected: not logged).
        self.EXPECTED = f"rounds outside 1..{self.max_tokens} tokens per rank"

    def dispatch_refusal(
        self,
        comm: Any,
        runtime_max_tokens_per_rank: int,
        payloads: Sequence[torch.Tensor],
        token_selected_slots: torch.Tensor,
        expert_id_payload_index: int,
        kwargs: dict,
    ) -> Optional[str]:
        """Why this protocol does not take the round, or None. Agreed facts only: the round's
        maximum, the dtypes and widths of the payloads (the layer's construction), the keyword
        arguments the layer's code path passes."""
        if not 0 < runtime_max_tokens_per_rank <= self.max_tokens:
            return self.EXPECTED
        if kwargs.get("eplb_local_stats") is not None or kwargs.get("active_rank_mask") is not None:
            return "EPLB statistics or a rank mask"
        if (
            len(payloads) > 4
            or token_selected_slots.dtype != torch.int32
            or token_selected_slots.dim() != 2
            or token_selected_slots.shape[1] != 8
            or payloads[expert_id_payload_index] is not token_selected_slots
        ):
            return "the payloads are not the top-8 int32 ids beside at most 3 other payloads"
        row = 0
        for payload in payloads:
            nbytes = payload.shape[1] * payload.element_size() if payload.dim() == 2 else -1
            if nbytes <= 0 or nbytes % 16:
                return f"a payload of {tuple(payload.shape[1:])} {payload.dtype} is not whole 16-B rows"
            row += nbytes
        if 2 * row > self.ll_row_bytes and not self.wide_rows:
            return f"a dispatch row of {row} B exceeds the LL row ({self.ll_row_bytes // 2} B of payload)"
        return None

    def uses_ll(self, payloads: Sequence[torch.Tensor]) -> bool:
        """The LL dispatch for rows that fit an LL row; the fence dispatch for wider rows (``wide_rows`` only)."""
        row = sum(p.shape[1] * p.element_size() for p in payloads)
        return transport.DISPATCH_LL and 2 * row <= self.ll_row_bytes

    def dispatch(
        self,
        comm: Any,
        token_selected_slots: torch.Tensor,
        payloads: List[torch.Tensor],
        runtime_max_tokens_per_rank: int,
        expert_id_payload_index: int,
    ) -> Tuple[List[torch.Tensor], int]:
        """Launch the dispatch; the receive buffers (``[ep, rmax, row]`` views of this rank's
        workspace row, the stock layout) and the end of the dispatch region."""
        from tensorrt_llm.math_utils import pad_up

        from ...ops.comm.a2a_v2_dispatch import a2a_v2_dispatch

        state = comm._workspace_state[transport.SYNC_KEY]
        ep, rmax = comm.ep_size, int(runtime_max_tokens_per_rank)
        offsets = []
        cur = int(comm.moe_a2a_metainfo[comm.PAYLOAD_DATA_OFFSET_INDEX])
        for payload in payloads:
            offsets.append(cur)
            cur = pad_up(cur + ep * rmax * payload.shape[1] * payload.element_size(), 128)
        a2a_v2_dispatch(
            token_selected_slots,
            payloads,
            comm.workspace,
            state["sync"],
            offsets,
            *state["topk_offsets"],
            comm.ep_rank,
            ep,
            comm.num_experts,
            rmax,
            expert_id_payload_index,
            int(comm.invalid_token_expert_id),
            self.timeout_cycles,
            ll=self.uses_ll(payloads),
            # gen lever gen_pad_route: the rank's real-row word (None: every row routes)
            real_rows=_REAL_ROWS[0],
        )
        row = comm.workspace[comm.ep_rank]
        recv = []
        for payload, offset in zip(payloads, offsets):
            nbytes = ep * rmax * payload.shape[1] * payload.element_size()
            recv.append(
                row[offset : offset + nbytes].view(payload.dtype).view(ep, rmax, payload.shape[1])
            )
        return recv, pad_up(cur, 128)

    def combine(
        self,
        comm: Any,
        final_hidden_states: torch.Tensor,
        local_num_tokens: int,
        runtime_max_tokens_per_rank: int,
        combine_payload_offset: int,
    ) -> torch.Tensor:
        """Stage the payload into this rank's combine region unless it is already there (what the
        stock prepare-combine kernel does), then launch the combine. The payload must be BF16:
        the v2 dispatch took the round, so the stock combine cannot run it."""
        from ...ops.comm.a2a_v2_combine import a2a_v2_combine

        state = comm._workspace_state[transport.SYNC_KEY]
        ep, rmax = comm.ep_size, int(runtime_max_tokens_per_rank)
        hidden = final_hidden_states.shape[-1]
        if final_hidden_states.dtype != torch.bfloat16 or (hidden * 2) % 16:
            raise RuntimeError(
                f"{TAG} dep8 a2a_decode: the combine after a v2 dispatch takes a BF16 payload of whole "
                f"16-B rows, got {final_hidden_states.dtype} x {hidden}"
            )
        row = comm.workspace[comm.ep_rank]
        region = (
            row[combine_payload_offset : combine_payload_offset + ep * rmax * hidden * 2]
            .view(torch.bfloat16)
            .view(ep, rmax, hidden)
        )
        if final_hidden_states.data_ptr() != region.data_ptr():
            region.copy_(final_hidden_states.reshape(ep, rmax, hidden))
        out = torch.empty(
            (local_num_tokens, hidden), dtype=torch.bfloat16, device=final_hidden_states.device
        )
        a2a_v2_combine(
            comm.workspace,
            state["sync"],
            combine_payload_offset,
            *state["topk_offsets"],
            out,
            comm.ep_rank,
            ep,
            local_num_tokens,
            rmax,
            hidden,
            transport.COMBINE_SPLIT,
            self.timeout_cycles,
        )
        return out

    def abandon(self, comm: Any) -> None:
        """A dispatch of this protocol without its combine (``reset_state``): resync the epochs."""
        transport.epoch_resync(comm._workspace_state[transport.SYNC_KEY]["sync"], comm.ep_rank)


def refusal(comm: Any) -> Optional[str]:
    """Why a layer's communication cannot carry the v2 protocol, or None. Construction facts only."""
    from tensorrt_llm._torch.moe.fused_moe.communication.nvlink_one_sided import NVLinkOneSided

    if not isinstance(comm, NVLinkOneSided):
        return f"MoE communication {type(comm).__name__}, not NVLinkOneSided"
    reasons = []
    if comm.can_use_cft_counted_writes:
        reasons.append("CFT counted writes")
    if comm._rank_mask_enabled:
        reasons.append("a rank mask (EP group health)")
    if comm.enable_eplb:
        reasons.append("EPLB statistics")
    if comm.top_k != 8:
        reasons.append(f"top_k {comm.top_k}")
    if comm.use_low_precision_combine:
        reasons.append("the low-precision combine")
    dtype = comm._workspace_state.get("dtype")
    hidden = comm._workspace_state.get("hidden_size")
    if dtype != torch.bfloat16 or not hidden or (int(hidden) * 2) % 16:
        reasons.append(
            f"a combine payload of {dtype} x {hidden}, not BF16 rows of whole 16-B vectors"
        )
    return "; ".join(reasons) or None


def install(shell: Any, plan: Any) -> None:
    """``a2a_decode``: every MoE layer's communication runs decode-sized rounds on the v2 protocol.

    Raises:
        ValueError: if a layer's communication cannot carry it (agreed over the TP group).
        RuntimeError: if the library fails to load on a rank (agreed).
    """
    from tensorrt_llm.logger import logger

    from ... import dispatch as _dispatch
    from ...comm import Dep8NVLinkOneSided, moe_comms
    from ...ops.comm._a2a import library

    comms = moe_comms(shell.llm.model)
    if comms and all(
        isinstance(comm, Dep8NVLinkOneSided)
        and any(isinstance(p, V2Protocol) for p in comm._d8_protocols)
        for _, comm in comms
    ):
        return
    mapping = getattr(getattr(shell, "model_config", None), "mapping", None)
    local = None if comms else "the model has no MoE layer"
    if local is None:
        bad = [
            f"layer {index}: {why}" for index, comm in comms if (why := refusal(comm)) is not None
        ]
        local = "; ".join(bad) or None
    refused = _dispatch.agreed_refusal(mapping, local)
    if refused is not None:
        raise ValueError(f"{TAG} dep8 a2a_decode cannot serve: {refused}")
    v2 = library.load_agreed(mapping, "a2a_v2")
    ep = comms[0][1].ep_size
    if ep > v2.max_ep:
        raise ValueError(
            f"{TAG} dep8 a2a_decode cannot serve: EP {ep} above the kernels' {v2.max_ep}"
        )
    regions = {}
    for _, comm in comms:
        state = transport.attach(comm, v2)
        regions[id(state)] = state["bytes"]
    # The v2 kernels take 256 tokens per rank; the rounds taken stop at 128 unless the gen lever a2a_verify_256 is
    # named (gen_levers).
    protocol = V2Protocol(
        transport.timeout_cycles(),
        _gen_levers.a2a_round_max(min(transport.MAX_TOKENS, v2.max_tokens)),
        v2.ll_row_bytes,
        wide_rows=_gen_levers.enabled("a2a_bf16_rows"),
    )
    for _, comm in comms:
        Dep8NVLinkOneSided.adopt(comm)
        comm._d8_protocols = (protocol,) + tuple(
            p for p in comm._d8_protocols if not isinstance(p, V2Protocol)
        )
    logger.info(
        f"{TAG} dep8 a2a_decode installed: the MoE dispatch / combine of all {len(comms)} layers run "
        f"rounds of 1..{protocol.max_tokens} tokens per rank whose rows fit an LL row on the v2 kernels "
        + (
            "(wider rows on the v2 fence dispatch: gen lever a2a_bf16_rows) "
            if protocol.wide_rows
            else ""
        )
        + f"(library {v2.digest}, LL dispatch, pull combine split {transport.COMBINE_SPLIT}); "
        f"{len(regions)} sync region(s) of {max(regions.values()) / 2**20:.1f} MiB per rank; "
        "other rounds on the stock kernels"
    )

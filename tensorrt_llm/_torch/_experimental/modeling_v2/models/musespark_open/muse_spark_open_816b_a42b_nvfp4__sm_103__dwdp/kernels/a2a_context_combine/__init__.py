# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Host side of ``a2a_context_combine``: the persistent-grid combine for the stock protocol's large rounds.

``CtxCombine`` is a combine kernel of ``comm.Dep8NVLinkOneSided._d8_combines``: after a stock
dispatch, it replaces the stock combine (prepare + one CTA per token) when the round has at least
``MIN_TOKENS`` tokens per rank -- an agreed fact -- and the payload is the BF16
``[ep, rmax, hidden]`` tensor already in this rank's combine region (the flat chain's
``finalize_in_workspace``; a layer whose payload is staged keeps the stock combine). The kernel
uses the stock protocol's flags and workspace words with the same values and instructions, so a
peer that combines the same round with the stock kernel interoperates; the payload test is a local
fact for exactly that reason. Rounds of 1..128 tokens per rank are the v2 protocol's
(``a2a_decode``), whose dispatch comes first, so this kernel never sees them.

``install`` (the ``load`` hook, after ``a2a_decode``'s re-class): the refusal, agreed; the
library's build and load, agreed; the stock protocol's word offsets of each shared workspace
(read once from its metadata, no allocation); the kernel on every layer's communication.
Idempotent.
"""

from __future__ import annotations

from typing import Any, Optional

import torch

from ...dispatch import TAG

#: The smallest round, in tokens per rank, the persistent combine takes (decode-sized rounds of
#: up to 128 tokens are the v2 protocol's).
MIN_TOKENS = 129

#: The key of the stock protocol's word offsets in the shared workspace state.
OFFSETS_KEY = "d8_a2a_ctx_offsets"


class CtxCombine:
    """The persistent-grid combine (``ops/comm/a2a_ctx_combine``) for a stock-dispatched round."""

    name = "a2a_ctx"
    #: The refusal of a decode-sized round (expected: not logged).
    EXPECTED = f"rounds below {MIN_TOKENS} tokens per rank"

    def __init__(self, timeout_cycles: int, pdl: bool, min_tokens: int = MIN_TOKENS) -> None:
        self.timeout_cycles = int(timeout_cycles)
        self.pdl = bool(pdl)
        self.min_tokens = int(min_tokens)

    def combine_refusal(
        self, comm: Any, final_hidden_states: torch.Tensor, runtime_max_tokens_per_rank: int
    ) -> Optional[str]:
        """Why the stock combine runs this round, or None. The round size is agreed; the payload's
        placement is local (the two kernels interoperate)."""
        if runtime_max_tokens_per_rank < self.min_tokens:
            return self.EXPECTED
        if comm.use_low_precision_combine or comm.use_cft_for_combine(runtime_max_tokens_per_rank):
            return "a low-precision or CFT combine"
        hidden = final_hidden_states.shape[-1]
        offset = comm._dispatch_state.get("combine_payload_offset")
        region = (
            None
            if offset is None
            else (comm.workspace.data_ptr() + comm.ep_rank * comm.workspace.stride(0) + int(offset))
        )
        if (
            final_hidden_states.dtype != torch.bfloat16
            or (hidden * 2) % 16
            or final_hidden_states.numel() != comm.ep_size * runtime_max_tokens_per_rank * hidden
            or not final_hidden_states.is_contiguous()
            or final_hidden_states.data_ptr() != region
        ):
            return (
                "the payload is not a BF16 [ep, rmax, hidden] tensor already in the combine region "
                f"(got {final_hidden_states.dtype} {tuple(final_hidden_states.shape)})"
            )
        return None

    def combine(
        self,
        comm: Any,
        final_hidden_states: torch.Tensor,
        local_num_tokens: int,
        runtime_max_tokens_per_rank: int,
        combine_payload_offset: int,
    ) -> torch.Tensor:
        from ...ops.comm.a2a_ctx_combine import a2a_ctx_combine

        flag_val, combine_flags, topk_target, topk_send = comm._workspace_state[OFFSETS_KEY]
        hidden = final_hidden_states.shape[-1]
        out = torch.empty(
            (local_num_tokens, hidden), dtype=torch.bfloat16, device=final_hidden_states.device
        )
        a2a_ctx_combine(
            comm.workspace,
            combine_payload_offset,
            flag_val,
            combine_flags,
            topk_target,
            topk_send,
            out,
            comm.ep_rank,
            comm.ep_size,
            local_num_tokens,
            runtime_max_tokens_per_rank,
            hidden,
            self.timeout_cycles,
            self.pdl,
        )
        return out


def word_offsets(comm: Any) -> tuple:
    """The stock protocol's word offsets the kernel reads: ``flag_val``, the combine completion
    flags, ``topk_target_ranks``, ``topk_send_indices`` (``moe_a2a_metainfo``, a host tensor)."""
    from tensorrt_llm.bindings import internal as _tllm_internal

    thop = _tllm_internal.thop
    meta = comm.moe_a2a_metainfo
    return (
        int(meta[comm.FLAG_VAL_OFFSET_INDEX]),
        int(meta[comm.COMBINE_COMPLETION_FLAGS_OFFSET_INDEX]),
        int(meta[int(thop.MOE_A2A_TOPK_TARGET_RANKS_OFFSET_INDEX)]),
        int(meta[int(thop.MOE_A2A_TOPK_SEND_INDICES_OFFSET_INDEX)]),
    )


def install(shell: Any, plan: Any) -> None:
    """``a2a_context_combine``: every MoE layer's stock-protocol rounds of >= 129 tokens per rank
    combine on the persistent-grid kernel when their payload is in the workspace.

    Raises:
        ValueError: if a layer's communication is not the ``a2a_decode`` re-class or cannot carry
            the kernel (agreed over the TP group).
        RuntimeError: if the library fails to load on a rank (agreed).
    """
    from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
    from tensorrt_llm.logger import logger

    from ... import dispatch as _dispatch
    from ...comm import Dep8NVLinkOneSided, moe_comms
    from ...ops.comm._a2a import library
    from ..a2a_decode import refusal as _refusal
    from ..a2a_decode import transport

    comms = moe_comms(shell.llm.model)
    if comms and all(
        isinstance(comm, Dep8NVLinkOneSided)
        and any(isinstance(k, CtxCombine) for k in comm._d8_combines)
        for _, comm in comms
    ):
        return
    mapping = getattr(getattr(shell, "model_config", None), "mapping", None)
    local = None if comms else "the model has no MoE layer"
    if local is None:
        bad = []
        for index, comm in comms:
            why = _refusal(comm)
            if why is None and not isinstance(comm, Dep8NVLinkOneSided):
                why = "the communication is not the a2a_decode re-class (Dep8NVLinkOneSided)"
            if why is not None:
                bad.append(f"layer {index}: {why}")
        local = "; ".join(bad) or None
    refused = _dispatch.agreed_refusal(mapping, local)
    if refused is not None:
        raise ValueError(f"{TAG} dep8 a2a_context_combine cannot serve: {refused}")
    ctx = library.load_agreed(mapping, "a2a_ctx")
    ep = comms[0][1].ep_size
    if ep > ctx.max_ep:
        raise ValueError(
            f"{TAG} dep8 a2a_context_combine cannot serve: EP {ep} above the kernel's {ctx.max_ep}"
        )
    for _, comm in comms:
        if OFFSETS_KEY not in comm._workspace_state:
            comm._workspace_state[OFFSETS_KEY] = word_offsets(comm)
    kernel = CtxCombine(transport.timeout_cycles(), bool(get_env_enable_pdl()))
    for _, comm in comms:
        comm._d8_combines = (kernel,) + tuple(
            k for k in comm._d8_combines if not isinstance(k, CtxCombine)
        )
    logger.info(
        f"{TAG} dep8 a2a_context_combine installed: the stock-protocol rounds of >= {kernel.min_tokens} tokens "
        f"per rank of all {len(comms)} layers combine on the persistent-grid kernel (library {ctx.digest}, "
        f"2 x 256 threads per SM, pdl {int(kernel.pdl)}) when their BF16 payload is in the workspace; "
        "other rounds on the stock combine"
    )

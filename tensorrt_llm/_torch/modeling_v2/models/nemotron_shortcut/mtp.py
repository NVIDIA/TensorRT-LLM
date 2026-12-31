# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The repeated prediction layer and shared vocabulary used by the one-model MTP worker."""

from __future__ import annotations

import os
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import torch
from torch.nn import functional as F

from tensorrt_llm._torch.speculative.interface import DISABLE_DRAFT_ROW_PICK_ENV_VAR

from .attention_metadata import attention_step_args
from .decoder import add_rms_norm, embedding_ids, fused_rms_norm
from .kernels.dense.mtp_eh_norm import supports_mtp_embed_eh_norm
from .ops.norm.mtp_embed_eh_norm import mtp_embed_eh_norm
from .ops.norm.mtp_embed_eh_norm_fp8 import mtp_embed_eh_norm_fp8
from .ops.norm.mtp_embed_eh_norm_nvfp4 import mtp_embed_eh_norm_nvfp4

if TYPE_CHECKING:
    from tensorrt_llm._torch.speculative.kept_rows import DraftKeptRows


def _embed_eh_norm_q(
    core: Any,
    ids: torch.Tensor,
    embed_tokens: torch.Tensor,
    hidden_states: torch.Tensor,
    enorm: torch.Tensor,
    hnorm: torch.Tensor,
    plan: Any,
    fused: bool,
) -> tuple[torch.Tensor, Any]:
    """Fuse embedding lookup, dual RMSNorm, concatenation, and optional input quantization."""
    eps = core.eps
    if fused and supports_mtp_embed_eh_norm(ids, embed_tokens, hidden_states, enorm, hnorm):
        rows = hidden_states.shape[0]
        if plan is not None and plan.wants(rows):
            if plan.kind == "fp8":
                return mtp_embed_eh_norm_fp8(
                    ids, embed_tokens, hidden_states, enorm, hnorm, eps, plan.scale
                )
            if plan.kind == "nvfp4":
                joined, q_data, q_sf = mtp_embed_eh_norm_nvfp4(
                    ids, embed_tokens, hidden_states, enorm, hnorm, eps, plan.scale
                )
                return joined, (q_data, q_sf)
        return mtp_embed_eh_norm(ids, embed_tokens, hidden_states, enorm, hnorm, eps), None
    embedding = F.embedding(ids, embed_tokens)
    if fused:
        width = embedding.shape[1]
        joined = embedding.new_empty((embedding.shape[0], 2 * width))
        fused_rms_norm(embedding, enorm, eps, out=joined[:, :width])
        fused_rms_norm(hidden_states, hnorm, eps, out=joined[:, width:])
        return joined, None
    joined = torch.cat(
        (core._norm(embedding, enorm), core._norm(hidden_states, hnorm)),
        dim=-1,
    )
    return joined, None


class DraftLayer:
    # forward takes `pick_rows`: attention runs on every row, MoE + final norm on `pick_rows` only.
    supports_pick_rows = True

    def __init__(self, core: Any, logits_processor: Any) -> None:
        self.core = core
        self.shared_head = logits_processor

    def __call__(
        self,
        *,
        embed_tokens: torch.Tensor,
        all_rank_num_tokens: Sequence[int] | None,
        input_ids: torch.Tensor,
        hidden_states: torch.Tensor,
        attn_metadata: Any,
        pick_rows: torch.Tensor | None = None,
        kept_rows: DraftKeptRows | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        core = self.core
        rows = hidden_states.shape[0]
        use_kept = kept_rows is not None and pick_rows is None
        if use_kept:
            pick_rows = kept_rows.ids
            counts = (
                kept_rows.all_rank_counts
                if kept_rows.all_rank_counts is not None
                else all_rank_num_tokens
            )
        else:
            counts = all_rank_num_tokens
        moe_rows = pick_rows.shape[0] if pick_rows is not None else rows
        sizes = core._dp_sizes(counts, moe_rows) if core.attn_dp else None
        peer_active = core.attn_dp and bool(counts) and any(counts)
        md = attn_metadata
        layer = core.num_layers
        local_layer = md.kv_cache_manager.layer_offsets[layer] if rows else None
        step = attention_step_args(md, decode=md.num_contexts == 0, n_rows=rows) if rows else None
        plan = core.index.plan(md, rows) if rows and core.index is not None else None
        out = self.forward(
            embed_tokens,
            input_ids,
            hidden_states,
            md,
            local_layer,
            step,
            plan,
            sizes,
            peer_active,
            pick_rows=pick_rows,
            all_rank_num_tokens=counts,
        )
        if use_kept and not kept_rows.compact and rows > 0:
            # Only the selected kept_rows.ids slots hold valid values; callers read only those rows.
            full = out.new_empty((rows, out.shape[-1]))
            full.index_copy_(0, kept_rows.ids.long(), out)
            return full
        return out

    def forward(
        self,
        embed_tokens: torch.Tensor,
        input_ids: torch.Tensor,
        hidden_states: torch.Tensor,
        md: Any,
        local_layer: int | None,
        step: dict[str, Any] | None,
        plan: Any,
        sizes: list[int] | None,
        peer_active: bool,
        *,
        pick_rows: torch.Tensor | None = None,
        all_rank_num_tokens: Sequence[int] | None = None,
    ) -> torch.Tensor:
        """Run the MTP Target in checkpoint order on the core's prediction-layer weights."""
        core = self.core
        weights = core.mtp
        if hidden_states.shape[0] == 0:
            if peer_active:
                core.moe(
                    weights,
                    hidden_states,
                    hidden_states,
                    sizes,
                    core.tp_reduce,
                    release_placement=False,
                )
            return hidden_states
        fused = not core.batch_invariant
        joined, joined_q = _embed_eh_norm_q(
            core,
            embedding_ids(input_ids),
            embed_tokens,
            hidden_states,
            weights["enorm"],
            weights["hnorm"],
            weights.get("plan_eh"),
            fused,
        )
        x = core.mm(joined, weights["eh"], quantized=joined_q)

        layer = core.num_layers
        attn_in, attn_in_q = core._norm_rounded_q(x, weights["norm_in"], weights.get("plan_x"))
        mixed = core.attention(
            local_layer,
            weights,
            attn_in,
            step,
            md,
            core.tp_reduce,
            plan,
            layer,
            x_q=attn_in_q,
        )
        if pick_rows is not None:
            x = x[pick_rows]
            mixed = mixed[pick_rows]
        if core.batch_invariant:
            x = x + mixed
            moe_input = core._norm(x, weights["pre_moe_norm"])
            x = x + core.moe(
                weights, moe_input, moe_input, sizes, core.tp_reduce, release_placement=False
            )
            return core._norm(x, weights["final_norm"])
        # Both expert paths consume the post-attention state of this ordinary residual block.
        # Each residual addition runs in the norm that follows it.
        x, moe_input = add_rms_norm(x, (mixed,), weights["pre_moe_norm"], core.eps, fused=fused)
        if core._moe_stream is not None and moe_input.shape[0] > 0:
            main_stream = torch.cuda.current_stream(moe_input.device)
            ev_fork = core._fork_evs[0]
            ev_join = core._join_evs[0]
            if core.attn_dp:
                use_lam = (
                    core._dep_lam is not None
                    and sizes is None
                    and core._dep_lam.fits_rows(moe_input.shape[0])
                )
                use_ovl_rag = (
                    not use_lam
                    and all_rank_num_tokens is not None
                    and all(n > 0 for n in all_rank_num_tokens)
                )
                if use_lam or use_ovl_rag:
                    rag_sizes = None
                    if use_ovl_rag:
                        cand = sizes if sizes is not None else [moe_input.shape[0]] * core.dp_size
                        if core._dep_lam_rag is not None and core._dep_lam_rag.fits_sizes(cand):
                            rag_sizes = cand
                    ev_fork.record(main_stream)
                    core._moe_stream.wait_event(ev_fork)
                    try:
                        moe_input.record_stream(core._moe_stream)
                        with torch.cuda.stream(core._moe_stream):
                            if use_lam:
                                routed = core._moe_routed_dep_lamport(
                                    weights, moe_input, release_placement=False
                                )
                            else:
                                routed = core._moe_routed_dep_nccl(
                                    weights,
                                    moe_input,
                                    sizes,
                                    rag_sizes,
                                    release_placement=False,
                                )
                            routed.record_stream(main_stream)
                            ev_join.record(core._moe_stream)
                        shared = core._mlp(
                            moe_input,
                            weights["shared_up"],
                            weights["shared_down"],
                            core.tp_reduce,
                            plan_down=weights.get("plan_shared_down"),
                        )
                    except BaseException:
                        main_stream.wait_stream(core._moe_stream)
                        raise
                    main_stream.wait_event(ev_join)
                else:
                    routed, shared = core.moe(
                        weights,
                        moe_input,
                        moe_input,
                        sizes,
                        core.tp_reduce,
                        release_placement=False,
                        split_output=True,
                    )
            else:
                ev_fork.record(main_stream)
                core._moe_stream.wait_event(ev_fork)
                try:
                    moe_input.record_stream(core._moe_stream)
                    with torch.cuda.stream(core._moe_stream):
                        mixed_r = core._moe_routed_tp_local(
                            weights, moe_input, release_placement=False
                        )
                        mixed_r = core.tp_reduce(mixed_r)
                        core._ar2_evs[0].record(core._moe_stream)
                        fc2_in, fc2_q = core._norm_rounded_q(
                            mixed_r, weights["fc2_norm"], weights.get("plan_fc2")
                        )
                        routed = core.mm(fc2_in, weights["fc2_latent"], quantized=fc2_q)
                        routed.record_stream(main_stream)
                        ev_join.record(core._moe_stream)
                    shared_raw = core._mlp(
                        moe_input,
                        weights["shared_up"],
                        weights["shared_down"],
                        lambda t: t,
                        plan_down=weights.get("plan_shared_down"),
                    )
                    main_stream.wait_event(core._ar2_evs[0])
                    shared = core.tp_reduce(shared_raw)
                except BaseException:
                    main_stream.wait_stream(core._moe_stream)
                    raise
                main_stream.wait_event(ev_join)
        else:
            routed, shared = core.moe(
                weights,
                moe_input,
                moe_input,
                sizes,
                core.tp_reduce,
                release_placement=False,
                split_output=True,
            )
        _, out = add_rms_norm(
            x, (routed, shared), weights["final_norm"], core.eps, keep_sum=False, fused=fused
        )
        return out


class DraftModel:
    """Expose the repeated layer and the target's embedding and head to MTPEagleWorker."""

    def __init__(self, core: Any, lm_head: Any, logits_processor: Any) -> None:
        self.core = core
        self.lm_head = lm_head
        self.mtp_layers = [DraftLayer(core, logits_processor)]

    @property
    def takes_kept_rows(self) -> bool:
        """Allow step-0 kept-row selection unless draft row picking is disabled."""
        return os.environ.get(DISABLE_DRAFT_ROW_PICK_ENV_VAR, "0") != "1"

    @property
    def promotes_target_state_beside(self) -> bool:
        """Allow target recurrent-state promotion beside drafting outside batch-invariant mode."""
        return not self.core.batch_invariant

    @property
    def embed_tokens(self) -> torch.Tensor:
        return self.core.w["embed"]

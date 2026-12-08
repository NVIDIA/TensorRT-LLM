# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MiniMax-M3.1 TP8 implementation."""

from __future__ import annotations

import time
from typing import Tuple

import torch
from torch import nn

from tensorrt_llm._torch.distributed import allgather
from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.models.modeling_speculative import (
    external_drafter_config_kwargs,
    get_draft_model,
)
from tensorrt_llm._torch.speculative.dspark import DSparkWorker
from tensorrt_llm._torch.speculative.interface import (
    _FORCE_ACCEPT_RNG_COUNTER_STRIDE,
    _FORCE_ACCEPT_RNG_POOL_SIZE,
    _FORCE_ACCEPT_RNG_SLOT_STRIDE,
    _RNG_SLOT_SPAN,
    should_use_separate_draft_kv_cache,
)
from tensorrt_llm.logger import logger

from ..m31_tail_bookkeep import tail_bookkeep_draft_len, tail_bookkeep_log_once
from .dspark_s4 import MAX_FAST_BATCH, S4WorkerMixin
from .mxdraft import route_mx_linears
from .ops import m3_step_nodes as _step_nodes
from .ops import m3_verify_bookkeep as _verify_bookkeep
from .ops.comm import allgather_cast as _allgather_cast
from .ops.dspark import dspark_ctx_store as _ctx_store_mod
from .ops.dspark import strict_accept as _strict_accept
from .ops.dspark.dspark_block_tables import enable_parallel_refresh, refresh_block_tables
from .ops.dspark.dspark_ctx_advance import (
    advance_ctx_and_read_view,
    advance_ctx_fold,
    enable_wide_advance,
    fold_buffers,
)
from .ops.dspark.dspark_ctx_store import enable_in_place_k_norm, fold_k_norm_weight, fused_ctx_store
from .ops.dspark.dspark_drafter_inputs import drafter_inputs as _drafter_inputs
from .ops.dspark.dspark_forward_indices import forward_indices
from .ops.dspark.dspark_qk_norm_rope import qk_norm_rope, qk_norm_rope_append
from .ops.embedding.m3_embedding import m3_embedding
from .ops.gemm import m31_vocab16_head as _vocab16_head
from .ops.gemm.m31_fc_shard import FcShard
from .ops.gemm.m31_vocab16_head import PairHalfHead

MXDRAFT = True
# VERIFY_FUSED: in a captured decode-only step, the post-verify bookkeeping (the forced-acceptance override, the
# draft-forward KV rewind and the drafter's resumed context lengths, about twenty one-element launches) in one launch
# (ops/m3_verify_bookkeep), bitwise.
VERIFY_FUSED = True
DRAFT_APPEND_FUSE = True
# DRAFT_SWIGLU_EPI / DRAFT_QK_NORM_ROPE_EPI: under MXDRAFT, the drafter's gate_up GEMV writes the swigluoai activation
# in its owner epilogue (no silu_and_mul launch), and its qkv GEMV runs the q / k norm + RoPE + K / V append there (no
# EX-11 launch; needs DRAFT_APPEND_FUSE). Same bits: the epilogues round the rows to bf16 as stored and repeat the
# separate kernels' arithmetic (mxdraft.py). ALLGATHER_CAST_ILP: the multicast allgather_cast kernels (verify logits,
# draft logits, drafter fc) raise their ready flag from a thread that polls none and issue every peer slot's load before
# the stores (catalog/comm/allgather_cast_kernel peer_ilp). Same bits.
ALLGATHER_CAST_ILP = True
DRAFT_SWIGLU_EPI = True
DRAFT_QK_NORM_ROPE_EPI = True
DRAFT_ATTN_PDL = True
_APPEND_FUSE_LOGGED = [False]
# CAPTURE_COPY_KERNEL and TAIL_NODE_PDL: in a captured step, the layer captures into the DSpark capture buffer as a copy
# kernel instead of a memcpy node; the drafter's first-layer residual clone as a PDL copy kernel and PDL on the sharded
# draw's main-stream launches.
CAPTURE_COPY_KERNEL = True
TAIL_NODE_PDL = True
_CAPTURE_COPY_LOGGED = [False]


def _capture_copy(spec_metadata, layer_id: int, hidden_states) -> bool:
    """CAPTURE_COPY_KERNEL: DSparkSpecMetadata.maybe_capture_hidden_states for a residual-free [tokens, hidden] tap
    of the buffer's dtype (its ``destination[:num_tokens].copy_(to_save)``) as one copy kernel; False (the in-tree
    capture runs) for anything else."""
    buf = getattr(spec_metadata, "captured_hidden_states", None)
    layer_to_idx = getattr(spec_metadata, "_layer_to_idx", None)
    hidden_size = getattr(spec_metadata, "hidden_size", None)
    if buf is None or layer_to_idx is None or hidden_size is None:
        return False
    i = layer_to_idx.get(layer_id)
    if (
        i is None
        or not isinstance(hidden_states, torch.Tensor)
        or hidden_states.dim() != 2
        or hidden_states.shape[-1] != hidden_size
        or hidden_states.dtype != buf.dtype
        or buf.dim() != 2
        or hidden_states.shape[0] > buf.shape[0]
    ):
        return False
    dst = buf[: hidden_states.shape[0], i * hidden_size : (i + 1) * hidden_size]
    # No PDL on the kernel's own launch: its edge from the boundary all-reduce stays a full one, as the memcpy node's.
    if not _step_nodes.rows_copy(dst, hidden_states, pdl=False):
        return False
    if not _CAPTURE_COPY_LOGGED[0]:
        _CAPTURE_COPY_LOGGED[0] = True
        logger.info(
            "[M3 dispatch] CAPTURE_COPY_KERNEL taken: drafter layer captures as a copy kernel in the step graph"
        )
    return True


# DRAFT_FAST: the drafter layers on this target's decode kernels (same math and precision; the summation order of the
# GEMV split-K, the all-reduce and the attention's key chunks changes, so not bitwise):
#   * both all-reduces of each layer fused with the add + RMSNorm after them, on the target's multicast all-reduce +
#     norm (one launch instead of the all-reduce and the flashinfer add + RMSNorm);
#   * the windowed block attention (left window + later block keys) as one split-KV launch
#       (ops/attention/m3_draft_swa_decode) instead of the TRTLLM-Gen decode, its LSE and the 3-kernel later-key merge.
DRAFT_FAST = True
# DRAFT_OD_SEQ (on top of DRAFT_FAST's all-reduce): the drafter o_proj / down_proj GEMMs on ops/gemm/m3_draft_od_seq,
# which issues cuBLAS's k16 MMA steps in cuBLAS's order (the same bits) with the weight staged before the grid wait;
# DRAFT_OD_PUSH: the GEMV also pushes its rows into the drafter all-reduce (prepushed), which then skips its own load
# and push.
DRAFT_OD_SEQ = True
DRAFT_OD_SEQ_MX = False
DRAFT_OD_PUSH = True
DRAFT_OD_PUSH_RELEASE = 1
_DRAFT_FAST_TAKEN: set = set()


def _draft_fast_log_once(what: str) -> None:
    """Log the first taken call of a DRAFT_FAST piece in this process (a host call: eager or captured)."""
    if what not in _DRAFT_FAST_TAKEN:
        _DRAFT_FAST_TAKEN.add(what)
        logger.info(f"[M3 dispatch] DRAFT_FAST taken: {what}")


def _od_take_pushed(partial) -> int:
    from .ops.gemm.m3_draft_od_seq import take_pushed

    return take_pushed(partial)


def _draft_fast_ar_op(mapping):
    """The drafter's fused all-reduce + add + RMSNorm on the multicast kernel: (normed, residual + reduced), or None
    (the Linear's own fused all-reduce runs) for operands it does not take. Shapes and the collectively created
    workspace decide, so every TP rank agrees."""
    from .ops import m3_mc_allreduce
    from .ops.comm import m3_mc_allreduce_b1

    def op(partial, residual, norm_weight, eps):
        # DRAFT_OD_PUSH: the GEMV that produced ``partial`` already pushed its rows into this all-reduce's exchange
        # (its checks mirror the ordered build's below, so a pushed call is always taken there).
        prepushed = _od_take_pushed(partial)
        if partial.dim() != 2 or not 1 <= partial.shape[0] <= m3_mc_allreduce.max_rows():
            assert not prepushed
            return None
        workspace = m3_mc_allreduce.get_workspace(mapping, partial.shape[-1])
        if workspace is None:
            assert not prepushed
            return None
        out = None
        if prepushed:
            out = m3_mc_allreduce_b1.m3_mc_allreduce_norm_ordered(
                partial.contiguous(),
                residual.contiguous(),
                norm_weight,
                eps,
                workspace,
                use_pdl=get_env_enable_pdl(),
                prepushed=prepushed,
            )
            if out is None:
                raise RuntimeError("DRAFT_OD_PUSH: the ordered all-reduce declined a pushed call")
            _draft_fast_log_once(
                "drafter all-reduce + add + RMSNorm on the multicast kernel, rows pushed by the GEMV"
            )
            return out
        # AR2_ORDER_FIX: the same exchange on the ordered build (bit-identical outputs), as the target's
        # all-reduces; a rank without the build runs the built-in kernel without PDL.
        out = m3_mc_allreduce_b1.m3_mc_allreduce_norm_ordered(
            partial.contiguous(),
            residual.contiguous(),
            norm_weight,
            eps,
            workspace,
            use_pdl=get_env_enable_pdl(),
        )
        if out is None:
            out = m3_mc_allreduce.m3_mc_allreduce_norm(
                partial.contiguous(),
                residual.contiguous(),
                norm_weight,
                eps,
                workspace,
                use_pdl=False,
            )
        if out is not None:
            _draft_fast_log_once("drafter all-reduce + add + RMSNorm on the multicast kernel")
        return out

    return op


def _draft_fast_attention(
    q, layer_cache, block_tables, seq_lens, out, block_size, num_heads, scale, window_size, causal
) -> bool:
    """The drafter block's windowed attention in one split-KV launch, or False (the TRTLLM-Gen decode + merge run)."""
    from .ops.attention.m3_draft_swa_decode import m3_draft_swa_decode

    window_left, window_right = window_size
    if window_left < 0 or not m3_draft_swa_decode(
        q,
        layer_cache,
        block_tables,
        seq_lens,
        out,
        block_size,
        num_heads,
        scale,
        window_left,
        window_right,
        causal,
    ):
        return False
    _draft_fast_log_once("drafter split-KV block attention")
    return True


def _qk_norm_rope_append_logged(*args):
    """catalog qk_norm_rope_append, logging the engagement once per process on its first taken call (host only; a
    captured step logs while it is captured)."""
    out = qk_norm_rope_append(*args)
    if out is not None and (not _APPEND_FUSE_LOGGED[0]):
        _APPEND_FUSE_LOGGED[0] = True
        logger.info(
            "[M3 dispatch] DRAFT_APPEND_FUSE taken: drafter K / V append in the EX-11 launch"
        )
    return out


# The DSpark worker's drafter hooks that prebuild arms (engine side, the DFlash / DSpark worker's ``enable_*``). On
# an engine without them prebuild sets up nothing: every drafter path it owns stays off and the in-tree DSpark
# worker paths run.
_WORKER_HOOKS = (
    "enable_attention_pdl",
    "enable_block_attention",
    "enable_draft_logits_gather_op",
    "enable_fused_ar_norm",
    "enable_fused_ar_norm_op",
    "enable_fused_block_refresh",
    "enable_fused_ctx_advance",
    "enable_fused_ctx_store",
    "enable_fused_drafter_inputs",
    "enable_fused_forward_indices",
    "enable_fused_kv_rewind",
    "enable_fused_prep_fold",
    "enable_fused_qk_norm_rope",
    "enable_fused_qk_norm_rope_append",
    "enable_fused_qkv_norm_rope_append",
    "enable_lean_glue",
)


def _enable_tail_pdl(rank) -> None:
    """The drafter tail's process-wide launch settings (before any capture and before the gathers compile), logged
    once: PDL on the drafter step kernels and the multicast gathers, the gathers' peer loads issued together, and PDL
    on the sharded draw's main-stream launches. The engine's own hooks (``silu_and_mul`` PDL, the drafter residual
    clone as a PDL copy kernel) are armed where this engine has them."""
    from tensorrt_llm._torch.models import modeling_dflash
    from tensorrt_llm._torch.modules import swiglu

    from . import dspark_sharded_draw
    from .ops.dspark import enable_launch_pdl

    enable_launch_pdl(True)
    _allgather_cast.LAUNCH_PDL = True
    _allgather_cast.PEER_ILP = True
    dspark_sharded_draw.LAUNCH_PDL[0] = True
    silu_pdl = getattr(swiglu, "enable_silu_and_mul_pdl", None)
    if silu_pdl is not None:
        silu_pdl(True)
    arm_clone = getattr(modeling_dflash, "arm_residual_clone", None)
    if arm_clone is not None:
        arm_clone(_step_nodes.pdl_clone)
    logger.info(
        f"M3.1 drafter tail PDL on rank {rank}: drafter step kernels and multicast gathers (peer loads issued "
        f"together), sharded draw main-stream launches; silu_and_mul PDL {'on' if silu_pdl else 'not on this engine'}, "
        f"drafter residual clone {'as a PDL copy kernel' if arm_clone else 'the engine default'}"
    )


def is_standalone_dspark(spec_config) -> bool:
    """Whether the run speculates with a standalone DSpark drafter (its own checkpoint, ``decoding_type: DSpark``)."""
    return bool(
        spec_config is not None
        and spec_config.spec_dec_mode.use_one_engine()
        and spec_config.spec_dec_mode.is_dspark()
        and (not getattr(spec_config, "draft_is_embedded_in_target", False))
    )


class M3EmbedTokens(nn.Module):
    """The target's token embedding as the module the in-tree drafter borrows (``load_weights_from_target_model``).

    The drafter embeds the bonus and mask tokens through ``embed_tokens(ids)``; the target keeps its replicated
    table as a raw tensor and gathers it with ``m3_embedding``, so this module calls the same gather on the same
    table (an exact gather, so the drafter sees the rows the target embeds).
    """

    def __init__(self, core: nn.Module) -> None:
        super().__init__()
        self._core = [core]  # not a submodule: the table belongs to the target

    @property
    def weight(self) -> torch.Tensor:
        return self._core[0].w["embed"]

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return m3_embedding(ids, self.weight)


def s10c_c_drafter_inputs(
    embed_tokens,
    accepted,
    num_accepted,
    slots,
    ctx_len,
    max_ctx,
    mask_token_id,
    trained_mask_embedding,
    block_size,
    tokens_per_request,
):
    """S10c-C: the drafter's step inputs in one launch (catalog/spec_decode/dspark_drafter_inputs), for this target's
    embedding only: ``M3EmbedTokens`` is an exact gather of the replicated table, so the noise block is table rows (the
    trained mask row if the drafter keeps one). None for any other embedding: the stock path runs."""
    _PREP_RESID[0] = None
    if not isinstance(embed_tokens, M3EmbedTokens):
        return None
    table = embed_tokens.weight
    mask_row = (
        trained_mask_embedding if trained_mask_embedding is not None else table[int(mask_token_id)]
    )
    copy = _PREP_RESID_ARMED[0] and torch.cuda.is_current_stream_capturing()
    out = _drafter_inputs(
        accepted,
        num_accepted,
        slots,
        ctx_len,
        max_ctx,
        table,
        mask_row,
        block_size,
        tokens_per_request,
        noise_copy=copy,
    )
    if out is not None and copy:
        # DRAFT_PREP_FOLD: the noise block's second copy is the first drafter layer's residual clone (_prep_clone).
        _PREP_RESID[0] = (out[3], out[4], _version(out[3]))
        out = out[:4]
    return out


# DRAFT_PREP_FOLD: fewer launches in the drafter's step prep (S10c on, DRAFT_PREP_FUSE's wide advance), the same values
# in the same places:
#   * the fused ctx store and advance read the accepted counts as int32 (no widening launch);
#   * the context k_norm reads the K rows of the fused K / V GEMM in place (no K copy launch; dspark_ctx_store);
#   * the wide advance also stores the step's seq_lens (no fill launch) and computes the drafter forward's index
#     prelude (no forward-indices launch; dspark_ctx_advance.advance_ctx_fold);
#   * the step-inputs launch writes the noise block twice; the second copy is the first layer's residual (no clone
#     launch; captured steps only);
#   * DRAFT_PREP_SIDE_ADVANCE (part; Each record below holds its tensors, so a matching data pointer is the same storage
#       (no reuse while it is held), and is consumed by its one reader.
DRAFT_PREP_FOLD = True
# DRAFT_PREP_SPLITK: the drafter's fused context K / V projection (a cuBLAS split-K GEMM + splitKreduce) on
# ops/gemm/m3_draft_splitk_seq: cuBLAS's split points, per-split k16 MMA order and in-order reduce, with the reduce in
# the GEMM's launch. Routed per row count only where the load-time check against F.linear is bitwise.
DRAFT_PREP_SPLITK = True
_PREP_RESID_ARMED = [False]
_PREP_RESID = [None]  # (noise, its copy, noise._version) from the last captured step-inputs launch
_PREP_IDX = [None]  # the last folded advance's index prelude and the operands it was computed for
_PREP_SIDE = [None]  # DRAFT_PREP_SIDE_ADVANCE's stream (prebuild), or None
# DRAFT_PREP_OVERLAP: in a decode-only step, the drafter prep that reads neither the accepted counts nor the draft cache
# (the FC_SHARD fc column GEMM, its tagged-word all-gather, hidden_norm, the context K / V GEMM and k_norm) runs on a
# side stream beside the verify instead of after it; the context store joins it. The same kernels on the same inputs, so
# the same bits. Two stages, ordered against the main stream so that no two kernels that wait on other CTAs ever share a
# GPU: 1. at the step's start (after the target logits and their gathers): the fc column GEMM, a finite kernel, beside
# the verify (whose fused softmax / top-p and rejection kernels need their CTAs co-resident); 2. after the verify's last
# kernel (sample_and_accept_draft_tokens returned): the all-gather (polls the peers), then hidden_norm, the K / V GEMM
# and k_norm, beside the post-verify bookkeeping, the step inputs and the context advance (finite kernels, no
# collective). The store (main stream) waits for stage 2; every rank runs the gather once per step, as before, on its
# own workspace.
DRAFT_PREP_OVERLAP = True
_OVERLAP_SIDE = [None]  # DRAFT_PREP_OVERLAP's stream (prebuild), or None
# DRAFT_PREP_EARLY_PUSH (needs DRAFT_PREP_OVERLAP): stage 1 also pushes this rank's fc columns into the peers'
# tagged-word workspace right after the fc column GEMM (a finite kernel, no poll), and stage 2's all-gather only
# collects the landed words (ops/comm/m31_ll_split: allgather_ll split at its push). The same words, buffer and epoch,
# so the same bits; the push leaves the critical post-verify side chain.
DRAFT_PREP_EARLY_PUSH = True
_OVERLAP_KV = [
    None
]  # (projected, (kv_flat, k)) of the joined overlap, for the store that reads that projected


class PrepOverlap:
    """One step's drafter prep on ``side``: ``start`` (stage 1), ``finish`` (stage 2, once), ``take`` (join; the
    projected rows and their (kv_flat, k), or None for rows it did not compute). Every launch is the stock call's:
    ``project_target_hidden``'s ``hidden_norm(shard.gather(shard.partial(rows)))`` and the store's
    ``ctx_kv_project``."""

    def __init__(self, side, draft_model, shard, rows: torch.Tensor, kv: bool = True) -> None:
        self.side = side
        self.main = torch.cuda.current_stream()
        self.draft_model = draft_model
        self.shard = shard
        self.rows = rows
        self.kv_on = kv
        self.partial = None
        self.pushed = False  # stage 1 pushed the partial (DRAFT_PREP_EARLY_PUSH): stage 2 collects
        self.out = None  # (projected, (kv_flat, k) or None)
        self.joined = False

    def start(self) -> "PrepOverlap":
        self.side.wait_stream(self.main)
        with torch.cuda.stream(self.side):
            self.partial = self.shard.partial(self.rows.to(self.draft_model.fc.weight.dtype))
            if self.shard.split_applies(int(self.partial.shape[0])):
                self.shard.push(self.partial)
                self.pushed = True
        return self

    def finish(self) -> None:
        if self.out is not None or self.joined:
            return
        dm = self.draft_model
        self.side.wait_stream(self.main)
        with torch.cuda.stream(self.side):
            gathered = (
                self.shard.collect(self.partial) if self.pushed else self.shard.gather(self.partial)
            )
            projected = dm.hidden_norm(gathered)
            kv = _ctx_store_mod.ctx_kv_project(dm, projected) if self.kv_on else None
        self.partial = None
        for t in (projected, *(kv or ())):
            if t is not None:
                t.record_stream(self.main)
        self.out = (projected, kv)

    def join(self) -> None:
        if not self.joined:
            self.finish()
            self.main.wait_stream(self.side)
            self.joined = True

    def take(self, rows: torch.Tensor):
        self.join()
        if (
            self.out is None
            or rows.data_ptr() != self.rows.data_ptr()
            or tuple(rows.shape) != tuple(self.rows.shape)
            or rows.stride() != self.rows.stride()
            or rows.dtype != self.rows.dtype
        ):
            return None
        out, self.out = self.out, None
        return out


def _overlap_ctx_store(draft_model, projected, *args, **kwargs):
    """``fused_ctx_store``, with the K / V GEMM and k_norm DRAFT_PREP_OVERLAP already ran for this very
    ``projected``."""
    rec, _OVERLAP_KV[0] = _OVERLAP_KV[0], None
    if rec is not None and rec[0] is projected and rec[1] is not None:
        return fused_ctx_store(draft_model, projected, *args, kv=rec[1], **kwargs)
    return fused_ctx_store(draft_model, projected, *args, **kwargs)


def _overlap_log_once(key: str, what: str) -> None:
    if key not in _PREP_LOGGED:
        _PREP_LOGGED.add(key)
        logger.info(f"[M3 dispatch] DRAFT_PREP_OVERLAP taken: {what}")


def _prep_fold_advance(
    slots, rows, num_accepted, ctx_len, max_ctx, dummy_slot, block_counts, base_pages, tables, tables_read,
    page_size, block_size, *, seq_lens=None, seq_len_value=0, query_positions=None, early=None,
):  # fmt: skip
    """DFlashWorker's prep fold (enable_fused_prep_fold): advance_ctx_fold, its index prelude kept for
    _prep_forward_indices; (context lengths, seq_lens written) or None. With ``early`` (draft_model, ctx kv buffer):
    the same launch on the side stream when the fused store will take this step, returning (context lengths,
    seq_lens written, join), or None."""
    _PREP_IDX[0] = None
    kw = dict(seq_lens=seq_lens, seq_len_value=seq_len_value, query_positions=query_positions)
    args = (slots, rows, num_accepted, ctx_len, max_ctx, dummy_slot, block_counts, base_pages, tables, tables_read,
            page_size, block_size)  # fmt: skip
    if early is not None:
        side = _PREP_SIDE[0]
        draft_model, kv_buf = early
        if (
            side is None
            or kv_buf is None
            or block_counts.dtype != torch.int64
            or not _ctx_store_mod.ctx_store_supported(draft_model, kv_buf)
            or _ctx_store_mod._cache_arg(kv_buf) is None
        ):
            return None
        main = torch.cuda.current_stream()
        bufs = fold_buffers(
            slots.shape[0], int(block_size), ctx_len.device
        )  # allocated on the stream that reads them
        side.wait_stream(main)
        with torch.cuda.stream(side):
            res = advance_ctx_fold(*args, **kw, buffers=bufs, wide_only=True)
        if res is None:
            main.wait_stream(side)  # nothing was launched there; rejoin the fork
            return None
        _prep_log_once(
            "side",
            "drafter context advance on a side stream beside the fc / K / V / store launches",
        )
    else:
        res = advance_ctx_fold(*args, **kw)
        if res is None:
            return None
    out, idx, filled = res
    if idx is not None:
        _PREP_IDX[0] = (
            out,
            _version(out),
            rows,
            _version(rows),
            query_positions,
            _version(query_positions),
            int(block_size),
            int(tables_read.shape[1]),
            int(page_size),
            idx,
        )
    if early is not None:
        return out, filled, (lambda _m=main, _s=side: _m.wait_stream(_s))
    return out, filled


def _version(t: torch.Tensor):
    """``t``'s in-place version counter, or None for an inference tensor (torch keeps none for those; the records then
    rest on holding their tensors and on the step's order)."""
    return None if t.is_inference() else t._version


def _same(a: torch.Tensor, b: torch.Tensor, version) -> bool:
    return (
        a.data_ptr() == b.data_ptr()
        and a.dtype == b.dtype
        and tuple(a.shape) == tuple(b.shape)
        and a.stride() == b.stride()
        and _version(a) == version
    )


def _prep_forward_indices(
    num_ctx, batch_idx, query_positions, block_size, pages_per_slot, page_size
):
    """S10c-E's forward_indices, or the index prelude the folded advance already computed for exactly these operands
    (the advertised lengths it returned, its request rows and query positions, unmodified since)."""
    rec, _PREP_IDX[0] = _PREP_IDX[0], None
    if rec is not None:
        out, out_v, rows, rows_v, qpos, qpos_v, blk, pps, page, idx = rec
        if (
            isinstance(num_ctx, torch.Tensor)
            and _same(num_ctx, out, out_v)
            and _same(batch_idx, rows, rows_v)
            and _same(query_positions, qpos, qpos_v)
            and int(block_size) == blk
            and int(pages_per_slot) == pps
            and int(page_size) == page
        ):
            _prep_log_once("idx", "drafter forward index prelude from the context advance's launch")
            return idx
    return forward_indices(
        num_ctx, batch_idx, query_positions, block_size, pages_per_slot, page_size
    )


def _prep_clone(t):
    """The first drafter layer's residual clone in a captured step: the step-inputs launch's second copy when ``t`` is
    that launch's noise block, unmodified since; else TAIL_NODE_PDL's copy kernel (or None: the stock clone)."""
    rec, _PREP_RESID[0] = _PREP_RESID[0], None
    if rec is not None and isinstance(t, torch.Tensor):
        noise, copy, version = rec
        if (
            t.data_ptr() == noise.data_ptr()
            and t.dtype == noise.dtype
            and t.numel() == noise.numel()
            and t.is_contiguous()
            and _version(t) == version
        ):
            _prep_log_once("resid", "first drafter layer residual from the step-inputs launch")
            return copy.view(t.shape)
    return _step_nodes.pdl_clone(t)


_PREP_LOGGED: set = set()


def _prep_log_once(key: str, what: str) -> None:
    if key not in _PREP_LOGGED:
        _PREP_LOGGED.add(key)
        logger.info(f"[M3 dispatch] DRAFT_PREP_FOLD taken: {what}")


N3A_DISABLED = False
N3A_KV_DISABLED = False
N3A_KV_CHECK = False
N3P_DISABLED = False
A1_DISABLED = False
A1_MAX_ROWS = 64
MCAG = True
A1_K7_DISABLED = False
# Sampled-mode Markov draw on the vocab shard (dspark_sharded_draw): default on (bitwise the in-tree draw, checked at
# load);
SHARDED_DRAW = True
# Check mode: every sharded draw also runs the in-tree draw (NCCL all-gather + sample_markov_block) into scratch and
# counts token / proposal mismatches on the device; logged every SHARDED_DRAW_CHECK_EVERY generation steps and at exit.
# A greedy step (temperature 0, as the accuracy eval sends) never takes the sampled draw, so check mode also draws its
# real draft logits both ways at T = 1 into scratch (shadow: its own seeds, offsets, slots and q buffers; the step's
# tokens and buffers are untouched). Both run inside the step, so graph-replayed steps are counted. Only real rows
# count: a CUDA-graph padding row (slot == dummy_slot_row; every row of the graph warmup's dummy batch) has no request
# behind it (unset RNG state, every padding row's q written to the one scratch slot), so its mismatches are counted
# apart and logged as excluded. SHARDED_DRAW_QPUSH (on top of SHARDED_DRAW): each position's proposal q is pushed to
# every rank as soon as its statistics are final (beside the next position's draw) instead of an end-of-chain
# all-gather; one request, K <= 8.
SHARDED_DRAW_QPUSH = True
# SHARDED_DRAW_SPLIT4 (on top of SHARDED_DRAW, one request): each chunk's draw split over its four quarter tiles,
# combined in quarter order (bitwise).
SHARDED_DRAW_SPLIT4 = True
# SHARDED_DRAW_CHAIN (on top of SPLIT4 and QPUSH, one request): every chain position in one launch whose tile CTAs stay
# resident and pick each token as soon as its entries land (bitwise: the same tile arithmetic). Off here.
SHARDED_DRAW_CHAIN = False
# SHARDED_DRAW_CLUSTER (on top of SPLIT4, one request): each chain position's step as a CuTe kernel with one 16-CTA
# cluster per owned chunk (dspark_draw_cluster), the tile -> quarter -> chunk hand-offs over distributed shared memory;
# bitwise the Triton step (the load-time check covers it).
SHARDED_DRAW_CLUSTER = True
# SHARDED_DRAW_EARLY_POLL (on top of SHARDED_DRAW_CLUSTER): positions after the first launch before their predecessor
# completes and poll its tagged entries without the grid wait; each releases the next position once its token is known
# and waits for its predecessor before it exits (dspark_draw_cluster). Launch timing only, the same bits.
SHARDED_DRAW_EARLY_POLL = True
SHARDED_DRAW_CHECK = False
SHARDED_DRAW_CHECK_EVERY = 2000
# FC_SHARD: the drafter fc as 768-column shards (the full fc's cuBLASLt algo, bitwise) + an all-gather (multicast
# allgather_cast, exact bf16 round trip;
FC_SHARD = True
FC_SHARD_MC = True
# DRAFT_PREP_FUSE: fewer launches between the target head and the first drafter layer, same values: the FC_SHARD
# multicast gather as one-trip tagged bf16 words (allgather_ll: no fp32 round trip, no cast launch), and the context
# advance + read view as one multi-program launch instead of one program copying the whole read-view row.
DRAFT_PREP_FUSE = True
# TAIL_PDL: programmatic dependent launch across the spec tail's own launches, same arithmetic. TAIL_PDL_KERNELS: the
# drafter step's catalog Triton kernels (block-table refresh, step inputs, ctx store, ctx advance, forward indices, q /
# k norm + RoPE) and trtllm::silu_and_mul, each waiting on its predecessor grid before its first access and releasing
# its dependents at once. TAIL_PDL_GATHER: the multicast all-gathers (verify logits, drafter fc) launched with PDL; the
# kernel already waits on its predecessor grid before it reads the shard or the call epoch.
TAIL_PDL = True
TAIL_PDL_KERNELS = True
TAIL_PDL_GATHER = True
DRAFT_MERGE_FOLD = True
# HYBRID_VOCAB16: on the 16-rank decode worker, the BF16 lm_head (the verify rows and the drafter's block rows) as two
# world-16 halves of the TP8 shard, one per rank of a replica pair, exchanged over the pair
# (ops/gemm/m31_vocab16_head.py): half the head bytes per rank, bitwise (checked at load on every rank).
HYBRID_VOCAB16 = True
_n3a_logged = False


def _n3a_log_once() -> None:
    global _n3a_logged
    if not _n3a_logged:
        _n3a_logged = True
        logger.info(
            "[M3 dispatch] n3_strict_accept taken: fused strict acceptance + next-step input tokens"
        )


_n3p_logged = False
_n3a_kv_logged = False


def _n3a_kv_log_once() -> None:
    global _n3a_kv_logged
    if not _n3a_kv_logged:
        _n3a_kv_logged = True
        logger.info(
            "[M3 dispatch] n3a_kv_rewind taken: draft-forward KV rewind + kv_lens bump in one launch"
        )


_a1_logged = set()


def _a1_log_once(key, message: str) -> None:
    if key not in _a1_logged:
        _a1_logged.add(key)
        logger.info(message)


def _n3p_log_once() -> None:
    global _n3p_logged
    if not _n3p_logged:
        _n3p_logged = True
        logger.info(
            "[M3 dispatch] n3p_target_logits taken: verify-row logits without the gather_ids copy and the concat"
        )


class M3DSparkWorker(S4WorkerMixin, DSparkWorker):
    """The in-tree ``DSparkWorker`` with the calls this target's shell makes on its worker. W1: the one-launch Markov
    chain (``S4WorkerMixin``). N3 A2: the strict acceptance and the next-step input tokens in one launch each. TAILBK
    R1 / Z1: the one-request Philox rows from the per-token window and no padding-row zeroing in captured batch-1
    graphs, bitwise (spec_metadata's tail_bookkeep). Everything else is the in-tree path."""

    def capture_hidden_states(
        self, spec_metadata, layer_id: int, hidden_states, residual=None
    ) -> None:
        """The in-tree DFlash capture: layer output (hidden + residual) into the static capture buffer (under
        CAPTURE_COPY_KERNEL, in a captured step, the same bytes by a copy kernel)."""
        if (
            residual is None
            and torch.cuda.is_current_stream_capturing()
            and _capture_copy(spec_metadata, layer_id, hidden_states)
        ):
            return
        spec_metadata.maybe_capture_hidden_states(layer_id, hidden_states, residual)

    def arm_capture_norm(
        self, attn_metadata, spec_metadata, lm_head: nn.Module, draft_model
    ) -> None:
        """No capture norm: DSpark's fc reads the raw captured layers."""
        return None

    def tail_eligible(self, attn_metadata, spec_metadata, lm_head: nn.Module) -> bool:
        """Never: the target logits always go through the logits processor and the in-tree strict accept."""
        return False

    _a1 = None

    def prebuild(self, lm_head: nn.Module, draft_model) -> None:
        """The one-launch Markov chain's shards, buffers, exchange workspace and compiles, then the N3 A2 compiles
        (rank-local) and the N3 A1 workspace and compiles (collective), outside capture, every rank, in this order;
        no fused verify, no coded target head, no fused draft loop."""
        rank = getattr(getattr(self, "mapping", None), "tp_rank", None)
        missing = [name for name in _WORKER_HOOKS if not hasattr(self, name)]
        if missing:
            logger.info(
                f"M3.1 DSpark: prebuild skipped on rank {rank}: the DSpark worker has no {missing[0]} hook "
                f"({len(missing)} of {len(_WORKER_HOOKS)} missing); the in-tree DSpark worker paths run"
            )
            return None
        _enable_tail_pdl(rank)
        if lm_head is not None:
            _step_nodes.warm_up(lm_head.weight.device, int(lm_head.weight.shape[-1]), 1)
        lean = True
        self.enable_lean_glue(draft_model, lean)
        k = getattr(getattr(self, "spec_config", None), "max_draft_len", 0) or 0
        logger.info(
            f"M3.1 DSpark S10: lean drafter glue {('on' if lean else 'off')} on rank {rank}"
        )
        s10c_a = self.enable_fused_ctx_store(fused_ctx_store)
        tailbk_f = fold_k_norm_weight(bool(s10c_a))
        logger.info(
            (
                "M3.1 DSpark S10c-A: fused drafter ctx store "
                f"{('on' if s10c_a else 'off')}"
                "; TAILBK_SPEC F k_norm weight in the store kernel "
                f"{('on' if tailbk_f else 'off')}"
                " on rank "
                f"{rank}"
            )
        )
        s10c_c = self.enable_fused_drafter_inputs(s10c_c_drafter_inputs)
        logger.info(
            f"M3.1 DSpark S10c-C: fused drafter step inputs {('on' if s10c_c else 'off')} on rank {rank}"
        )
        s10c_d = self.enable_fused_ctx_advance(advance_ctx_and_read_view)
        adv_wide = enable_wide_advance(bool(s10c_d))
        logger.info(
            f"M3.1 DSpark S10c-D: fused drafter context advance {('on' if s10c_d else 'off')} "
            f"(DRAFT_PREP_FUSE one-launch wide copy {('on' if adv_wide else 'off')}) on rank {rank}"
        )
        s10c_b = self.enable_fused_block_refresh(refresh_block_tables)
        s10c_b2 = enable_parallel_refresh(bool(s10c_b))
        logger.info(
            (
                "M3.1 DSpark S10c-B: fused drafter block-table refresh "
                f"{('on' if s10c_b else 'off')}"
                " on rank "
                f"{rank}"
                " (S10c-B2 2-D grid "
                f"{('on' if s10c_b2 else 'off')}"
                ")"
            )
        )
        s10c_e = self.enable_fused_forward_indices(draft_model, forward_indices)
        logger.info(
            f"M3.1 DSpark S10c-E: fused drafter forward indices {('on' if s10c_e else 'off')} on rank {rank}"
        )
        self._prebuild_prep_fold(
            draft_model, bool(s10c_a), bool(s10c_c), bool(s10c_d and adv_wide), bool(s10c_e)
        )
        if s10c_a:
            self._prebuild_prep_splitk_kv(draft_model)
        ex11 = self.enable_fused_qk_norm_rope(draft_model, qk_norm_rope)
        logger.info(
            f"M3.1 DSpark EX-11: fused drafter q/k norm + RoPE {('on' if ex11 else 'off')} on rank {rank}"
        )
        append_fuse = self.enable_fused_qk_norm_rope_append(
            draft_model, _qk_norm_rope_append_logged if ex11 else None
        )
        logger.info(
            (
                "M3.1 DSpark DRAFT_APPEND_FUSE: drafter K / V append in the EX-11"
                " launch "
                f"{('on' if append_fuse else 'off')}"
                " on rank "
                f"{rank}"
            )
        )
        attn_pdl = self.enable_attention_pdl(draft_model, True)
        logger.info(
            f"M3.1 DSpark DRAFT_ATTN_PDL: drafter attention PDL {('on' if attn_pdl else 'off')} on rank {rank}"
        )
        mx = (
            0
            if k <= 0
            else route_mx_linears(draft_model, [b * k for b in range(1, MAX_FAST_BATCH + 1)])
        )
        logger.info(f"M3.1 DSpark MXDRAFT: MXFP8 drafter GEMV on {mx} projections on rank {rank}")
        from .mxdraft import qkv_norm_rope_append, route_mx_qk_norm_rope, route_mx_swiglu

        n_sw = route_mx_swiglu(draft_model) if mx else 0
        n_qk = route_mx_qk_norm_rope(draft_model) if mx and ex11 and append_fuse else 0
        qk_on = n_qk > 0 and self.enable_fused_qkv_norm_rope_append(
            draft_model, qkv_norm_rope_append
        )
        logger.info(
            f"M3.1 DSpark DRAFT_SWIGLU_EPI: gate_up GEMV + activation in one launch on {n_sw} layers; "
            f"DRAFT_QK_NORM_ROPE_EPI: qkv GEMV + q / k norm + RoPE + K / V append "
            f"{f'on {n_qk} layers' if qk_on else 'off'} on rank {rank}"
        )
        self._prebuild_draft_fast(draft_model, k)
        self._prebuild_fc_shard(draft_model)
        self._prebuild_prep_overlap(draft_model, bool(s10c_a))
        self._vocab16 = self._prebuild_vocab16(lm_head)
        self.prebuild_s4(lm_head, draft_model)
        if lm_head is not None:
            _strict_accept.precompile((self.max_draft_len,), lm_head.weight.device)
        self._a1 = self._prebuild_a1(lm_head) if lm_head is not None else None
        self._mcag_cols = self._prebuild_mcag(lm_head) if self._a1 is not None else 0
        mcag = self.enable_draft_logits_gather_op(self._mcag_gather if self._mcag_cols else None)
        self._prebuild_vocab16_verify(lm_head)
        logger.info(
            f"M3.1 MCAG: draft-logits all-gather on the multicast kernel {('on' if mcag else 'off')} on rank {rank}"
        )
        self._sdraw = self._prebuild_sharded_draw(lm_head, draft_model)
        n3a_kv = False
        if lm_head is not None:
            _strict_accept.precompile_kv_rewind(lm_head.weight.device)
            self._n3a_kv_buf = torch.empty(
                _strict_accept.max_requests(), dtype=torch.int32, device=lm_head.weight.device
            )
            n3a_kv = self.enable_fused_kv_rewind(self._n3a_kv_rewind)
        logger.info(
            (
                "M3.1 N3A-KV: one-launch draft-forward KV bookkeeping "
                f"{('on' if n3a_kv else 'off')}"
                " on rank "
                f"{getattr(getattr(self, 'mapping', None), 'tp_rank', None)}"
            )
        )
        self._vbk_ready = bool(n3a_kv)
        if self._vbk_ready:
            _verify_bookkeep.warm_up(lm_head.weight.device)
        logger.info(
            "M3.1 VERIFY_FUSED: post-verify bookkeeping (forced acceptance, KV rewind, resumed context lengths) "
            f"in one launch: {('on' if self._vbk_ready else 'off (needs N3A-KV, no check mode)')} (rank {rank})"
        )

    # VERIFY_FUSED state: set up by prebuild; one step's deferred forced acceptance and whether its resumed context
    # lengths were written by the fused launch (both reset at every step's start and end).
    _vbk_ready = False
    _vbk_force = None
    _vbk_ctx_done = False
    _vbk_position_ids = None
    _vbk_logged = False
    # STEP_TAIL_FOLD state: the model's BOUNDARY_PACK fold (set by arm_step_tail_fold) and this step's deferred rewind /
    # next input tokens for its graph tail, or None.
    _step_tail_fold = None
    _step_tail = None

    @staticmethod
    def _aligned16(*tensors) -> bool:
        return all(t.data_ptr() % 16 == 0 for t in tensors)

    def _apply_force_accepted_tokens(
        self, num_accepted_tokens, num_contexts, runtime_draft_len: int, spec_metadata=None
    ):
        """VERIFY_FUSED: in a captured decode-only step the forced-acceptance override is deferred to the fused
        post-verify launch (``_prepare_kv_for_draft_forward``), which writes the same counts into the same tensor
        before anything reads them; any other step runs the in-tree override. Not deferred when
        occurrence penalties are on (``_commit_occurrence_counts`` reads the forced counts right after the accept) or
        under ragged verification (the accept clamps the forced counts to ``verify_lens`` right after the override):
        there the in-tree override runs here and the fused launch does the rest."""
        if (
            self._vbk_ready
            and self.force_num_accepted_tokens != 0.0
            and spec_metadata is not None
            and not getattr(spec_metadata, "enable_penalty", False)
            and not getattr(spec_metadata, "is_ragged_verify", False)
            and num_contexts == 0
            and torch.cuda.is_current_stream_capturing()
            and num_accepted_tokens.dtype == torch.int32
            and num_accepted_tokens.dim() == 1
            and num_accepted_tokens.is_contiguous()
            and 0 < num_accepted_tokens.numel() <= _verify_bookkeep.MAX_ROWS
        ):
            self._vbk_force = (num_contexts, runtime_draft_len, spec_metadata)
            return num_accepted_tokens
        return super()._apply_force_accepted_tokens(
            num_accepted_tokens, num_contexts, runtime_draft_len, spec_metadata=spec_metadata
        )

    def _vbk_force_args(self, runtime_draft_len: int, device):
        """The fused launch's forced-acceptance arguments, drawn as _apply_force_accepted_tokens draws."""
        int_part = int(self.force_num_accepted_tokens)
        frac_part = self.force_num_accepted_tokens - int_part
        max_total = runtime_draft_len + 1
        base_total = min(int_part + 1, max_total)
        if frac_part > 0.0 and base_total < max_total:
            self._ensure_force_accept_rng_state(device)
            return (
                _verify_bookkeep.FORCE_FRAC,
                self._force_accept_rng_pool,
                self._force_accept_rng_counter,
                base_total,
                max_total,
                float(frac_part),
                _FORCE_ACCEPT_RNG_COUNTER_STRIDE,
                _FORCE_ACCEPT_RNG_SLOT_STRIDE,
                _FORCE_ACCEPT_RNG_POOL_SIZE - 1,
            )
        return (_verify_bookkeep.FORCE_INT, base_total)

    def _vbk_ctx_args(self, attn_metadata, n: int):
        """The resumed-context-length part (``prepare_1st_drafter_inputs``' block over the stored context), or None
        (the in-tree lines run there)."""
        if self._ctx_block_tables is None or self._ctx_len is None or self._ctx_stored is None:
            return None
        position_ids = self._vbk_position_ids
        if position_ids is None:
            return None
        position_ids = position_ids[0, 0] if position_ids.ndim == 3 else position_ids.squeeze(0)
        slots = self._batch_to_slot[0:n]
        if not _verify_bookkeep.supports_ctx(
            position_ids, slots, self._ctx_stored, self._ctx_len, n
        ) or not self._aligned16(position_ids, slots, self._ctx_stored, self._ctx_len):
            return None
        return (
            position_ids,
            int(attn_metadata.num_ctx_tokens),
            int(self._draft_tokens_per_req),
            slots,
            self._ctx_stored,
            self._ctx_len,
            int(self._max_ctx),
        )

    def _prepare_kv_for_draft_forward(
        self, attn_metadata, num_accepted_tokens, num_contexts: int, batch_size: int
    ):
        """VERIFY_FUSED: in a captured decode-only step, the deferred forced acceptance, N3A-KV's rewind amount and
        kv_lens increment, and the drafter's resumed context lengths in one launch; the bookkeeping after them is the
        in-tree one. Any other step (or operands the launch does not take) runs the in-tree lines, the deferred
        override first."""
        force, self._vbk_force = self._vbk_force, None
        kv_lens = getattr(attn_metadata, "kv_lens_cuda", None)
        buf = self._n3a_kv_buf
        n = batch_size - num_contexts
        if (
            self._vbk_ready
            and kv_lens is not None
            and buf is not None
            and self._fused_kv_rewind is not None
            and num_contexts == 0
            and n > 0
            and torch.cuda.is_current_stream_capturing()
            and _verify_bookkeep.supports(num_accepted_tokens, kv_lens, buf, 0, n)
            and self._aligned16(num_accepted_tokens, kv_lens, buf)
        ):
            fargs = (
                self._vbk_force_args(force[1], num_accepted_tokens.device)
                if force is not None
                else None
            )
            ctx = self._vbk_ctx_args(attn_metadata, n)
            self._kv_rewind_amount = _verify_bookkeep.verify_bookkeep(
                num_accepted_tokens, kv_lens, buf, 0, n, force=fargs, ctx=ctx
            )
            self._vbk_ctx_done = ctx is not None
            self._kv_rewind_nc = 0
            self._kv_rewind_bs = batch_size
            self._kv_rewind_pending = True
            attn_metadata.update_for_spec_dec()
            if not self._vbk_logged:
                self._vbk_logged = True
                logger.info(
                    "[M3 dispatch] VERIFY_FUSED post-verify bookkeeping: one launch (forced acceptance "
                    f"{'on' if fargs is not None else 'off'}, resumed context lengths {'on' if ctx else 'off'}) "
                    f"on rank {getattr(getattr(self, 'mapping', None), 'tp_rank', None)}"
                )
            return
        if force is not None:
            super()._apply_force_accepted_tokens(
                num_accepted_tokens, force[0], force[1], spec_metadata=force[2]
            )
        return super()._prepare_kv_for_draft_forward(
            attn_metadata, num_accepted_tokens, num_contexts, batch_size
        )

    def arm_step_tail_fold(self, fold) -> None:
        """STEP_TAIL_FOLD: the model's BOUNDARY_PACK fold whose graph tail takes this worker's last two lines."""
        self._step_tail_fold = fold

    def take_step_tail(self):
        """The step's deferred tail work for the graph tail (``graph_tail``), or None; cleared."""
        tail, self._step_tail = self._step_tail, None
        return tail

    def flush_step_tail(self, tail) -> None:
        """The deferred tail work as the in-tree lines, for a graph tail that did not fold it."""
        if not tail:
            return
        rewind = tail.pop("rewind", None)
        if rewind is not None:
            kv, amount = rewind
            kv -= amount
            kv.clamp_(min=0)
        nnew = tail.pop("nnew", None)
        if nnew is not None:
            accepted, num_accepted, batch_idx, next_draft, out = nnew
            out.copy_(self._next_new_tokens_now(accepted, next_draft, batch_idx, 1, num_accepted))

    def _step_tail_armed(self, attn_metadata) -> bool:
        fold = self._step_tail_fold
        return (
            fold is not None
            and attn_metadata.num_contexts == 0
            and attn_metadata.num_seqs == 1
            and torch.cuda.is_current_stream_capturing()
            and fold.tail_fold_ready()
        )

    def _apply_kv_rewind_after_draft(self, attn_metadata, spec_metadata):
        """STEP_TAIL_FOLD: the one row's post-draft rewind (``kv_lens -= amount``, clamped at 0) is left to the graph
        tail's launch; any other step, or a rewind the chain already applied, runs the in-tree lines."""
        tail = self._step_tail
        amount = getattr(self, "_kv_rewind_amount", None)
        kv_lens = getattr(attn_metadata, "kv_lens_cuda", None)
        if (
            tail is not None
            and not getattr(self, "_tailbk_rewound", False)
            and amount is not None
            and kv_lens is not None
            and getattr(self, "_kv_rewind_nc", None) == 0
            and getattr(self, "_kv_rewind_bs", None) == 1
            and amount.numel() == 1
            and torch.cuda.is_current_stream_capturing()
        ):
            self._kv_rewind_pending = False
            tail["rewind"] = (kv_lens[0:1], amount)
            return
        return super()._apply_kv_rewind_after_draft(attn_metadata, spec_metadata)

    def _prebuild_prep_fold(
        self, draft_model, store: bool, inputs: bool, wide: bool, indices: bool
    ) -> None:
        """DRAFT_PREP_FOLD's parts (each needs the fused launch it folds into), outside capture; logged once."""
        rank = getattr(getattr(self, "mapping", None), "tp_rank", None)
        fold = self.enable_fused_prep_fold(_prep_fold_advance if store and wide else None)
        side = bool(fold)
        _PREP_SIDE[0] = None
        if side:
            _PREP_SIDE[0] = torch.cuda.Stream(device=torch.cuda.current_device())
        idx = (
            fold
            and indices
            and self.enable_fused_forward_indices(draft_model, _prep_forward_indices)
        )
        _PREP_RESID_ARMED[0] = inputs
        if inputs:
            from tensorrt_llm._torch.models import modeling_dflash

            modeling_dflash.arm_residual_clone(_prep_clone)
        knorm = False
        if store and getattr(draft_model, "_build_fused_kv_buffers", None) is not None:
            if getattr(draft_model, "_fused_kv_weight", None) is None:
                draft_model._build_fused_kv_buffers()
            eps = getattr(draft_model, "_k_norm_eps", None)
            if eps is not None and getattr(draft_model, "_num_kv_heads", 0) == 1:
                knorm = enable_in_place_k_norm(
                    True,
                    int(draft_model._num_attn_layers),
                    int(draft_model._head_dim),
                    float(eps),
                    draft_model._fused_kv_weight.device,
                )
        logger.info(
            f"M3.1 DSpark DRAFT_PREP_FOLD: int32 accepted counts + advance with seq_lens store "
            f"{'on' if fold else 'off'} (side stream {'on' if side else 'off'}), forward indices in the advance "
            f"{'on' if idx else 'off'}, residual copy in "
            f"the step-inputs launch {'on' if inputs else 'off'}, in-place context k_norm "
            f"{'on (bitwise check passed)' if knorm else 'off'} on rank {rank}"
        )

    def _prebuild_prep_splitk_kv(self, draft_model) -> None:
        """DRAFT_PREP_SPLITK for the fused ctx store's K / V GEMM (rank-local; outside capture); logged once."""
        import torch.nn.functional as F

        from .ops.dspark.dspark_ctx_store import set_kv_gemm
        from .ops.gemm import m3_draft_splitk_seq as _sk

        rank = getattr(getattr(self, "mapping", None), "tp_rank", None)
        if getattr(draft_model, "_fused_kv_weight", None) is None and hasattr(
            draft_model, "_build_fused_kv_buffers"
        ):
            draft_model._build_fused_kv_buffers()
        weight = getattr(draft_model, "_fused_kv_weight", None)
        split = 2048  # cuBLAS's 3 splits of K 6144 (nvjet ..._4x1_v_bz_splitK)
        rows = ()
        why = "not served"
        if (
            weight is not None
            and getattr(draft_model, "_fused_kv_bias", None) is None
            and _sk.load()
            and _sk.serves(int(weight.shape[0]), int(weight.shape[1]), 1, split)
        ):
            norm = getattr(draft_model, "hidden_norm", None)
            scale = getattr(norm, "weight", None)
            rows, why = _sk.self_check(weight, split, lambda x: F.linear(x, weight), scale=scale)
        if rows:
            ok_rows = frozenset(rows)
            pdl = True

            def kv_gemm(x, w, _w=weight, _rows=ok_rows, _pdl=pdl):
                if w is not _w or x.shape[0] not in _rows:
                    return None
                y = _sk.gemm(x, w, split, _pdl)
                if y is not None:
                    _prep_log_once(
                        "splitk-kv",
                        "context K / V GEMM + split-K reduce in one launch (cuBLAS's order)",
                    )
                return y

            set_kv_gemm(kv_gemm)
        logger.info(
            f"M3.1 DSpark DRAFT_PREP_SPLITK: context K / V GEMM {f'on at rows {sorted(rows)}' if rows else 'off'}"
            f"{'' if not why else f' ({why})'} on rank {rank}"
        )

    def _prebuild_draft_fast(self, draft_model, k: int) -> None:
        """DRAFT_FAST's all-reduce + norm op and block attention (each declines per call to the stock path), and the
        attention's workspace for up to MAX_FAST_BATCH requests, outside capture."""
        rank = getattr(getattr(self, "mapping", None), "tp_rank", None)
        ar = attn = False
        ar = self.enable_fused_ar_norm(draft_model, True) and self.enable_fused_ar_norm_op(
            draft_model, _draft_fast_ar_op(self.mapping)
        )
        attn = self.enable_block_attention(draft_model, _draft_fast_attention)
        layers = list(getattr(getattr(draft_model, "model", None), "layers", []) or [])
        if attn and layers and k > 0:
            from .ops.attention.m3_draft_swa_decode import reserve

            window_left = draft_model._resolve_block_attention(0)[1][0]
            device = next(draft_model.parameters()).device
            reserve(layers[0].self_attn.num_heads, k, window_left, MAX_FAST_BATCH, device)
        od = ""
        if ar:
            from .ops.gemm.m3_draft_od_seq import route as _od_route

            n_od = _od_route(
                draft_model,
                self.mapping,
                get_env_enable_pdl(),
                False,
                True,
                DRAFT_OD_PUSH_RELEASE,
                True,
            )
            od = (
                f", DRAFT_OD_SEQ on {n_od} projections ({'bf16'} weight"
                f"{', DRAFT_OD_PUSH release ' + str(DRAFT_OD_PUSH_RELEASE)})"
            )
        logger.info(
            f"M3.1 DSpark DRAFT_FAST: drafter multicast all-reduce + norm {'on' if ar else 'off'}, split-KV block "
            f"attention {'on' if attn else 'off'}{od} on rank {rank}"
        )

    _n3a_kv_buf = None
    _n3a_kv_counts = None

    def _n3a_kv_rewind(self, num_accepted, kv_lens, nc: int, bs: int):
        """N3A-KV for the DFlash hook: ``1 - num_accepted[nc:bs]`` (a view of the persistent buffer) with
        ``kv_lens[nc:bs] += 1`` in one launch, or None (the stock lines) for operands or a variant it does not take."""
        n = bs - nc
        buf = self._n3a_kv_buf
        if buf is None or not _strict_accept.supports_kv_rewind(num_accepted, kv_lens, buf, nc, n):
            return None
        if not _strict_accept.is_compiled_kv_rewind(num_accepted, kv_lens):
            return None
        _n3a_kv_log_once()
        return _strict_accept.spec_kv_rewind(num_accepted, kv_lens, buf, nc, n)

    def _a1_all_ok(self, local: bool) -> bool:
        """Whether ``local`` holds on every rank of the TP group: A1 is set up on every rank or on none (a rank that
        is not eligible, or whose compile failed, turns it off everywhere)."""
        from tensorrt_llm._torch.distributed.ops import (
            _get_mnnvl_workspace_comm,
            _mnnvl_workspace_all_succeeded,
        )

        return _mnnvl_workspace_all_succeeded(_get_mnnvl_workspace_comm(self.mapping), local)

    def _prebuild_a1(self, lm_head: nn.Module):
        """The N3 A1 workspace and its K3 verify-row compiles, or None (every rank alike): off by its switch, at
        another draft length, without a column-parallel bf16 head over a TP group, or when a compile fails on any
        rank."""
        from tensorrt_llm._torch.modules.linear import TensorParallelMode

        mapping = self.mapping
        if mapping.tp_size <= 1 or mapping.enable_attention_dp:
            return None
        cols = int(getattr(lm_head, "out_features", 0))
        sms = torch.cuda.get_device_properties(lm_head.weight.device).multi_processor_count
        off = [
            why
            for why, bad in (
                (
                    f"draft length {int(self.max_draft_len)}: more than {A1_MAX_ROWS} verify rows at batch 1",
                    int(self.max_draft_len) + 1 > A1_MAX_ROWS,
                ),
                (
                    "not a column-parallel, gathered, unpadded, bias-free head",
                    getattr(lm_head, "tp_mode", None) != TensorParallelMode.COLUMN
                    or not getattr(lm_head, "gather_output", False)
                    or getattr(lm_head, "padding_size", 0) != 0
                    or (getattr(lm_head, "bias", None) is not None),
                ),
                (f"head dtype {lm_head.weight.dtype}", lm_head.weight.dtype != torch.bfloat16),
                (
                    f"{cols} shard columns (whole 16-byte vectors needed)",
                    cols <= 0 or cols % 8 != 0,
                ),
                (
                    f"{sms} SMs (fewer than {_allgather_cast.MAX_GRID})",
                    sms < _allgather_cast.MAX_GRID,
                ),
            )
            if bad
        ]
        if not self._a1_all_ok(not off):
            logger.info(
                (
                    "M3.1 N3 A1: off on rank "
                    f"{mapping.tp_rank}"
                    " ("
                    f"{'; '.join(off) or 'off on another rank'}"
                    "); the verify logits use the NCCL all-gather"
                )
            )
            return None
        k1 = int(self.max_draft_len) + 1
        rows = tuple((b * k1 for b in range(1, A1_MAX_ROWS // k1 + 1)))
        start = time.perf_counter()
        if not _allgather_cast.precompile(
            lm_head.mapping, cols, rows, lm_head.weight.device, agree=self._a1_all_ok
        ):
            logger.warning(
                "M3.1 N3 A1: a compile failed on some rank; every rank keeps the NCCL all-gather"
            )
            return None
        ws = _allgather_cast.workspace_args(lm_head.mapping, cols)
        logger.info(
            (
                "M3.1 N3 A1: one-launch verify all-gather set up on rank "
                f"{mapping.tp_rank}"
                "/"
                f"{mapping.tp_size}"
                " (shard "
                f"{cols}"
                " columns, rows "
                f"{rows}"
                ", workspace "
                f"{ws['ws_uc'].numel() * 4}"
                " bytes/rank, set-up "
                f"{time.perf_counter() - start:.2f}"
                " s)"
            )
        )
        return ws

    def _prebuild_mcag(self, lm_head: nn.Module) -> int:
        """Compile the fp32 draft-logits gather for B * K rows up to its capacity, on every rank (A1's workspace and
        agreement); its shard columns, or 0 (every rank alike) when a compile fails anywhere."""
        cols = int(getattr(lm_head, "out_features", 0))
        k = int(self.max_draft_len)
        if k <= 0 or cols % 4 != 0:
            return 0
        rows = tuple((b * k for b in range(1, _allgather_cast.MAX_ROWS_FP32 // k + 1)))
        if not _allgather_cast.precompile_f32(
            lm_head.mapping, cols, rows, lm_head.weight.device, agree=self._a1_all_ok
        ):
            logger.warning(
                "M3.1 MCAG: a compile failed on some rank; every rank keeps the NCCL all-gather"
            )
            return 0
        return cols

    def _mcag_gather(self, logits: torch.Tensor):
        """The draft logits gathered in one launch on the A1 workspace, or None (the stock all-gather) for a shape
        that is not compiled; the decision depends on the shape only, the same on every rank."""
        rows = logits.numel() // max(int(logits.shape[-1]), 1)
        if (
            logits.dtype != torch.float32
            or int(logits.shape[-1]) != self._mcag_cols
            or (
                not _allgather_cast.is_compiled(
                    rows, self._mcag_cols, self._a1["world"], device=logits.device, fp32=True
                )
            )
        ):
            _a1_log_once(
                ("mcag", rows, logits.dtype),
                f"[M3 dispatch] MCAG draft-logits all-gather not taken: {rows} rows {logits.dtype}; NCCL all-gather",
            )
            return None
        _a1_log_once(
            "mcag",
            "[M3 dispatch] MCAG draft-logits all-gather taken: one launch on the A1 workspace",
        )
        return _allgather_cast.gather_last_dim_f32(logits.contiguous(), **self._a1)

    def _prebuild_fc_shard(self, draft_model) -> None:
        """FC_SHARD (collective: every rank builds or every rank declines, FcShard.build's agreement)."""
        rank = getattr(self.mapping, "tp_rank", None)
        if not hasattr(draft_model, "_dflash_fc_shard"):
            return
        fc = getattr(draft_model, "fc", None)
        shard = None
        if getattr(draft_model, "_dflash_fc_split", None) is None:
            shard = FcShard.build(fc, self.mapping)
        mc = shard.set_multicast_gather(True) if shard is not None else False
        ll = shard.set_ll_gather(True) if mc else False
        draft_model._dflash_fc_shard = shard
        logger.info(
            f"M3.1 FC_SHARD: drafter fc column shards {'on' if shard is not None else 'off'} (gather "
            f"{('tagged-word' if ll else 'multicast') if mc else 'NCCL'}) on rank {rank}"
        )

    _overlap = None  # this step's DRAFT_PREP_OVERLAP (PrepOverlap) between its start and the drafter inputs, or None

    def _prebuild_prep_overlap(self, draft_model, store: bool) -> None:
        """DRAFT_PREP_OVERLAP: its stream and, with the fused ctx store, the store that takes the precomputed K / V;
        outside capture, after FC_SHARD (whose every-rank agreement it rests on); logged once."""
        _OVERLAP_SIDE[0] = None
        from tensorrt_llm._torch.models.modeling_dflash import DFlashForCausalLM

        rank = getattr(getattr(self, "mapping", None), "tp_rank", None)
        shard = getattr(draft_model, "_dflash_fc_shard", None)
        why = None
        if shard is None or getattr(shard, "_ll", None) is None:
            why = "needs FC_SHARD with the tagged-word gather (DRAFT_PREP_FUSE)"
        elif getattr(draft_model, "_dflash_fc_split", None) is not None:
            why = "the fc is split over the ranks (FC_TP_SPLIT)"
        elif (
            getattr(type(draft_model), "project_target_hidden", None)
            is not DFlashForCausalLM.project_target_hidden
        ):
            why = "the drafter projects its target rows its own way"
        elif getattr(draft_model, "hidden_norm", None) is None:
            why = "the drafter has no hidden_norm"
        kv = False
        if why is None:
            _OVERLAP_SIDE[0] = torch.cuda.Stream(device=torch.cuda.current_device())
            kv = bool(store) and self.enable_fused_ctx_store(_overlap_ctx_store)
        if shard is not None and getattr(shard, "_ll", None) is not None:
            # Collective over the drafter's group (every rank reaches it: the shard and its gather are agreed).
            early = shard.set_ll_split(why is None)
            logger.info(
                f"M3.1 DSpark DRAFT_PREP_EARLY_PUSH: drafter fc columns pushed at the step's start, the gather after "
                f"the verify only collects: {'on' if early else 'off'} on rank {rank}"
            )
        logger.info(
            f"M3.1 DSpark DRAFT_PREP_OVERLAP: drafter fc / gather / hidden_norm"
            f"{' / context K / V GEMM / k_norm' if kv else ''} on a side stream beside the verify: "
            f"{'on' if why is None else f'off ({why})'} on rank {rank}"
        )

    def _overlap_begin(self, input_ids, attn_metadata, spec_metadata, draft_model):
        """This step's PrepOverlap, stage 1 launched, when the step is decode-only and the drafter inputs will project
        exactly these rows on the FC_SHARD tagged-word path; else None. Host state only (the same on every rank)."""
        side = _OVERLAP_SIDE[0]
        if (
            side is None
            or input_ids is None
            or attn_metadata is None
            or spec_metadata is None
            or draft_model is None
            or attn_metadata.num_contexts != 0
            or attn_metadata.num_seqs <= 0
            or (getattr(spec_metadata, "runtime_draft_len", 0) or 0) <= 0
            or not hasattr(spec_metadata, "get_hidden_states")
        ):
            return None
        captured = spec_metadata.get_hidden_states(input_ids.shape[0])
        if captured is None:
            return None
        n = attn_metadata.num_seqs * self._draft_tokens_per_req
        start = attn_metadata.num_ctx_tokens
        rows = captured[start : start + n]
        rows = rows.reshape(-1, rows.shape[-1])
        shard = getattr(draft_model, "_dflash_fc_shard", None)
        fc = getattr(draft_model, "fc", None)
        if (
            rows.shape[0] != n
            or fc is None
            or shard is None
            or getattr(shard, "_ll", None) is None
            or getattr(draft_model, "_dflash_fc_split", None) is not None
            or not shard.applies(fc, n)
        ):
            return None
        buf = getattr(self, "_ctx_kv_buf", None)
        kv = (
            self._fused_ctx_store is _overlap_ctx_store
            and bool(getattr(self, "_ctx_paged", False))
            and buf is not None
            and buf[0].dtype == fc.weight.dtype
            and getattr(draft_model, "_fused_kv_weight", None) is not None
            and _ctx_store_mod.ctx_store_supported(draft_model, buf)
        )
        ov = PrepOverlap(side, draft_model, shard, rows, kv=kv).start()
        if ov.pushed and "early_push" not in _PREP_LOGGED:
            _PREP_LOGGED.add("early_push")
            logger.info(
                f"[M3 dispatch] DRAFT_PREP_EARLY_PUSH taken: drafter fc columns pushed beside the verify ({n} rows); "
                "the gather after the verify only collects"
            )
        _overlap_log_once(
            "start",
            f"drafter fc column GEMM on a side stream at the step's start ({n} rows; gather / hidden_norm"
            f"{' / K / V GEMM / k_norm' if kv else ''} after the verify)",
        )
        return ov

    def sample_and_accept_draft_tokens(self, logits, attn_metadata, spec_metadata):
        """The in-tree verify; then DRAFT_PREP_OVERLAP's stage 2 (after the verify's last kernel)."""
        out = super().sample_and_accept_draft_tokens(logits, attn_metadata, spec_metadata)
        if self._overlap is not None:
            self._overlap.finish()
        return out

    def _project_target_rows(self, draft_model, rows):
        """DRAFT_PREP_OVERLAP's projected rows (joined here) when it computed exactly these rows; else the stock
        projection."""
        ov = self._overlap
        if ov is not None:
            got = ov.take(rows)
            if got is not None:
                projected, kv = got
                _OVERLAP_KV[0] = (projected, kv) if kv is not None else None
                _overlap_log_once(
                    "join",
                    "drafter prep joined at the context store (side stream overlapped the verify)",
                )
                return projected
            if "miss" not in _PREP_LOGGED:
                _PREP_LOGGED.add("miss")
                logger.warning(
                    "[M3 dispatch] DRAFT_PREP_OVERLAP: the drafter projected other rows; stock projection"
                )
        return super()._project_target_rows(draft_model, rows)

    def prepare_1st_drafter_inputs(self, *args, **kwargs):
        """The in-tree drafter inputs; DRAFT_PREP_OVERLAP's side stream is joined before they return (before any
        drafter collective), whether or not they took its rows."""
        try:
            return super().prepare_1st_drafter_inputs(*args, **kwargs)
        finally:
            if self._overlap is not None:
                self._overlap.join()
            _OVERLAP_KV[0] = None

    _vocab16 = None
    # The 16-rank layout's facts (hybrid.Tp16Layout), set by the target before prebuild.
    hybrid_facts = None

    def _prebuild_vocab16(self, lm_head: nn.Module):
        """HYBRID_VOCAB16: this rank's half of the head shard and the pair exchange, built on all 16 ranks of the
        hybrid worker or on none (PairHalfHead.build's agreement); None when off or not a hybrid worker."""
        facts = self.hybrid_facts
        if lm_head is None:
            return None
        if facts is None:
            logger.info(
                "[M3 dispatch] HYBRID_VOCAB16 not taken: not a 16-rank decode worker "
                f"(rank {getattr(self.mapping, 'tp_rank', None)})"
            )
            return None
        from tensorrt_llm._torch.distributed.ops import (
            _get_mnnvl_workspace_comm,
            _mnnvl_workspace_all_succeeded,
        )

        comm = _get_mnnvl_workspace_comm(facts.moe_mapping)
        head = PairHalfHead.build(
            lm_head, facts, lambda local: _mnnvl_workspace_all_succeeded(comm, local)
        )
        return head

    def _prebuild_vocab16_verify(self, lm_head: nn.Module) -> None:
        """HYBRID_VOCAB16's verify gather over the 16 ranks (no pair exchange for the verify rows), where A1 gathers
        the verify logits: set up on all 16 ranks or none, then checked bitwise against A1's TP8 gather of the full
        shard on probes at every compiled row count (any rank's mismatch drops it on every rank)."""
        head = self._vocab16
        if head is None:
            return
        facts = self.hybrid_facts
        from tensorrt_llm._torch.distributed.ops import (
            _get_mnnvl_workspace_comm,
            _mnnvl_workspace_all_succeeded,
        )

        comm = _get_mnnvl_workspace_comm(facts.moe_mapping)
        agree = lambda local: _mnnvl_workspace_all_succeeded(comm, local)  # noqa: E731
        k1 = int(self.max_draft_len) + 1
        rows = tuple(b * k1 for b in range(1, _vocab16_head.MAX_ROWS // k1 + 1))
        if not head.set_verify_gather(
            facts.moe_mapping, rows, lambda local: agree(local and self._a1 is not None)
        ):
            logger.info(
                f"[M3 dispatch] HYBRID_VOCAB16: verify logits keep the pair exchange + A1 gather on rank {facts.rank} "
                f"({'A1 off' if self._a1 is None else f'the world-16 gather is not set up for rows {rows}'})"
            )
            return
        ok = True
        dev = lm_head.weight.device
        for r in rows:
            for x in _vocab16_head.probes(r, int(lm_head.weight.shape[1]), dev):
                want = _allgather_cast.allgather_cast(lm_head.apply_linear(x, None), **self._a1)
                ok = ok and torch.equal(
                    head.verify_logits(x).view(torch.int32), want.view(torch.int32)
                )
        torch.cuda.synchronize()
        if not agree(ok):
            head.drop_verify_gather()
            logger.warning(
                f"[M3 dispatch] HYBRID_VOCAB16: the world-16 verify gather differs from A1's TP8 gather on "
                f"{'this rank' if not ok else 'another rank'} (rank {facts.rank}); the verify logits keep the pair "
                f"exchange + A1 gather"
            )
            return
        logger.info(
            f"[M3 prebuild] HYBRID_VOCAB16: verify logits as half GEMM + one world-16 gather on rank {facts.rank} "
            f"(rows {rows}), bitwise to the TP8 gather of the full shard"
        )

    def _head_shard(self, lm_head: nn.Module, hidden_states: torch.Tensor) -> torch.Tensor:
        """This rank's TP8 vocab shard of the head's logits: the half head + pair exchange (HYBRID_VOCAB16) on a call it
        serves, else the head's own GEMM; the same bits either way. Shapes only, so all 16 ranks agree."""
        head = self._vocab16
        if head is not None and head.applies(lm_head, hidden_states):
            return head(hidden_states)
        return lm_head.apply_linear(hidden_states, None)

    _sdraw = None
    _sdraw_logged = False

    def _prebuild_sharded_draw(self, lm_head: nn.Module, draft_model):
        """SHARDED_DRAW: the sampled-mode Markov draw on this rank's vocab shard (no all-gather of the draft logits),
        set up and compiled on every rank or on none; None when off."""
        from .dspark_sharded_draw import BMAX, KMAX, ShardedMarkovDraw

        mapping = self.mapping
        rank = getattr(mapping, "tp_rank", None)
        w1 = getattr(draft_model, "markov_w1", None)
        w2 = getattr(draft_model, "markov_w2", None)
        k = int(self.max_draft_len)
        tp = mapping.tp_size
        off = [
            why
            for why, bad in (
                ("no Markov head", w1 is None or w2 is None),
                ("TP 1 or attention DP", tp <= 1 or mapping.enable_attention_dp),
                (
                    "Markov weights not bf16 [vocab, 256]",
                    w1 is not None
                    and w2 is not None
                    and (
                        w1.dtype != torch.bfloat16
                        or w2.dtype != torch.bfloat16
                        or tuple(w1.shape) != tuple(w2.shape)
                        or w1.shape[1] != 256
                    ),
                ),
                (
                    "vocab does not split over the TP ranks",
                    w1 is not None and w1.shape[0] % tp != 0,
                ),
                (f"draft length {k} outside 1..{KMAX}", not 1 <= k <= KMAX),
                (
                    "the drafter head's logits are not this rank's shard (sharded logits off)",
                    self._s4 is None or not getattr(self, "_s4_logits_on", False),
                ),
            )
            if bad
        ]
        if not self._a1_all_ok(not off):
            logger.info(
                f"M3.1 SHARDED_DRAW: off on rank {rank} ({'; '.join(off) or 'off on another rank'})"
            )
            return None
        vocab = int(w1.shape[0])
        # The q-push buffers are a collective allocation: every rank agrees before any allocates.
        qpush = self._a1_all_ok(True)
        draw = ShardedMarkovDraw.create(mapping, vocab, int(w1.shape[1]), w1.device, qpush=qpush)
        draw.split4 = True
        draw.chain = False
        draw.cluster = True
        draw.early_poll = True
        # Compile and run once on every rank together (outside capture): no rank waits on a peer's compile later.
        dev = w1.device
        shard = vocab // tp
        probs = torch.zeros(2, k, vocab, dtype=torch.float32, device=dev)
        one = torch.ones(1, dtype=torch.int64, device=dev)
        draw(
            torch.zeros(1, k, shard, dtype=torch.bfloat16, device=dev), one.clone(), w1, w2,
            torch.ones(1, dtype=torch.float32, device=dev), one.clone(), one.clone(), _RNG_SLOT_SPAN, probs,
            one.clone(), -1, self._sharded_draw_gather,
        )  # fmt: skip
        torch.cuda.synchronize()
        # Bitwise against the in-tree draw on this image (Triton bias vs cuBLAS F.linear, tokens, q bits); any rank's
        # mismatch turns it off on every rank.
        ok, detail = draw.self_check(w1, w2, k, _RNG_SLOT_SPAN, self._sharded_draw_gather)
        if draw.cluster and not self._a1_all_ok(ok):
            # CLUSTER failed the check on some rank: every rank drops it and checks the Triton step instead.
            logger.warning(
                f"M3.1 SHARDED_DRAW_CLUSTER: off on rank {rank}: load-time bitwise check failed "
                f"({detail if not ok else 'on another rank'}); the Triton step runs"
            )
            draw.cluster = False
            draw.cluster_info = "off (load-time check failed)"
            ok, detail = draw.self_check(w1, w2, k, _RNG_SLOT_SPAN, self._sharded_draw_gather)
        if not self._a1_all_ok(ok):
            logger.warning(
                f"M3.1 SHARDED_DRAW: off on rank {rank}: load-time bitwise check vs the in-tree draw failed "
                f"({detail if not ok else 'on another rank'})"
            )
            return None
        logger.info(
            f"M3.1 SHARDED_DRAW: load-time bitwise check vs the in-tree draw passed on rank {rank} ({detail})"
        )
        g = draw.geo
        chain_txt = ""
        if draw.chain:
            if draw._chain_fit:
                chain_txt = "; CHAIN on, " + draw.chain_info
            else:
                chain_txt = "; CHAIN off (" + getattr(draw, "chain_info", "not taken") + ")"
        cluster_txt = ""
        cluster_txt = "; CLUSTER " + (
            "on, " + draw.cluster_info if draw.cluster and draw._cluster else draw.cluster_info
        )
        logger.info(
            (
                f"M3.1 SHARDED_DRAW: sampled Markov draw on the vocab shard set up on rank {rank}/{tp} (shard "
                f"{shard} columns, chunks {g['C0']}..{g['C0'] + g['N_OWNED'] - 1}, prefix {g['PREFIX']}, halo "
                f"{g['HALO']}, batches 1..{BMAX}, K={k}; q gather "
                f"{'multicast' if self._mcag_cols == shard else 'NCCL'}; q push per position "
                f"{'on (one request)' if qpush else 'off'}; chunk draw over quarter tiles "
                f"{'on (one request)' if draw.split4 else 'off'}"
                f"{chain_txt}{cluster_txt})"
            )
        )
        return draw

    def s4_skips_logits_copy(self, mode, spec_metadata, draft_model) -> bool:
        """SHARDED_DRAW: an ancestrally sampled step never reaches the chain's _refine_block_logits, the only reader of
        its padded copy of the shard logits; host state only, fixed per captured graph."""
        return (
            self._sdraw is not None
            and mode == "logits"
            and self._samples_block_ancestrally(draft_model, spec_metadata)
        )

    def _sharded_draw_gather(self, q: torch.Tensor) -> torch.Tensor:
        """``torch.cat(all_gather(q), -1)`` of the fp32 [B, K, S] proposal shard: the multicast gather when compiled
        for the shape, else NCCL (both copies; shapes decide, the same on every rank)."""
        if self._mcag_cols == q.shape[-1] and self._a1 is not None:
            rows = q.numel() // q.shape[-1]
            if _allgather_cast.is_compiled(
                rows, q.shape[-1], self._a1["world"], device=q.device, fp32=True
            ):
                out = _allgather_cast.gather_last_dim_f32(q.contiguous(), **self._a1)
                if out is not None:
                    return out
        return allgather(q.contiguous(), self.mapping, dim=-1)

    def _sample_block_ancestrally(
        self, draft_model, gen_logits, inputs, spec_metadata, num_contexts, batch_size
    ):
        """SHARDED_DRAW: the in-tree ancestral draw (``sample_markov_block`` over the all-gathered draft logits) run
        on this rank's vocab shard, the same tokens and proposal bits; any step it does not take (shapes and host
        state only, the same on every rank) runs the in-tree path."""
        draw = self._sdraw
        if (
            draw is None
            or spec_metadata is None
            or spec_metadata.is_all_greedy_sample
            or not self._draft_logits_are_sharded(gen_logits, spec_metadata)
            or not draw.supports(gen_logits, int(self.max_draft_len))
        ):
            return super()._sample_block_ancestrally(
                draft_model, gen_logits, inputs, spec_metadata, num_contexts, batch_size
            )
        seed, offset = self._rng_state_per_request(
            spec_metadata, num_contexts, batch_size, slot=spec_metadata.rng_draft_slot(0)
        )
        # A dummy_slot_row of 0 is not published yet: row 0 is then a live request's, not padding.
        padding_slot = getattr(spec_metadata, "dummy_slot_row", 0)
        tokens = draw(
            gen_logits,
            inputs["first_prev_tokens"],
            draft_model.markov_w1,
            draft_model.markov_w2,
            spec_metadata.request_temperatures[num_contexts:batch_size],
            seed,
            offset,
            _RNG_SLOT_SPAN,
            spec_metadata.draft_probs,
            spec_metadata.batch_slot_ids[num_contexts:batch_size],
            padding_slot if padding_slot > 0 else -1,
            self._sharded_draw_gather,
        )
        if spec_metadata.draft_probs is not None:
            spec_metadata.draft_probs_last_dim = draw.vocab
        if not self._sdraw_logged:
            self._sdraw_logged = True
            logger.info(
                (
                    "[M3 dispatch] SHARDED_DRAW taken: sampled Markov draw on the vocab shard, no draft-logits "
                    f"all-gather (batch {gen_logits.shape[0]}) on rank {self.mapping.tp_rank}"
                )
            )
        return tokens, draw.vocab

    _sdraw_chk = None
    _sdraw_chk_steps = 0
    _sdraw_chk_num_contexts = None

    def _refine_block_logits(self, draft_model, gen_logits, inputs, spec_metadata):
        """Check mode on a greedy step (no sampled draw): the shadow check of this step's draft logits first."""
        return super()._refine_block_logits(draft_model, gen_logits, inputs, spec_metadata)

    def _n3a_eligible(
        self, logits, draft_tokens, num_contexts: int, batch_size: int, spec_metadata
    ) -> bool:
        """Whether this step's strict acceptance takes the fused op: a decode-only, non-ragged step whose logits hold
        exactly batch_size x (D + 1) verify rows and whose drafts the op takes. Host state and shapes only, so it is
        fixed per captured graph and the same on every rank. Decided before the target tokens are sampled, so the
        sampler runs exactly once either way."""
        if spec_metadata is None or spec_metadata.is_ragged_verify:
            return False
        if num_contexts != 0 or batch_size <= 0 or draft_tokens.dim() != 2:
            return False
        n_req, draft_len = draft_tokens.shape
        if n_req != batch_size or draft_len <= 0 or n_req > _strict_accept.max_requests():
            return False
        rows = logits.shape[0] if logits.dim() > 1 else 1
        return rows == batch_size * (draft_len + 1) and draft_tokens.is_contiguous()

    def _sample_and_accept_draft_tokens_base(
        self, logits, draft_tokens, num_contexts, batch_size, spec_metadata
    ):
        """The in-tree strict acceptance with its epilogue in one launch (N3 A2): the same target tokens (the in-tree
        sampler, called once), the same accepted tokens and counts, then the in-tree forced-acceptance override (its
        RNG pool and counters advance as on an in-tree step)."""
        if not self._n3a_eligible(logits, draft_tokens, num_contexts, batch_size, spec_metadata):
            return super()._sample_and_accept_draft_tokens_base(
                logits, draft_tokens, num_contexts, batch_size, spec_metadata
            )
        if logits.dim() == 1:
            logits = logits.unsqueeze(0)
        target_tokens = self._sample_tokens_for_batch(
            logits, spec_metadata, num_contexts, batch_size
        )
        if _strict_accept.supports_strict_accept(
            target_tokens, draft_tokens
        ) and _strict_accept.is_compiled_strict_accept(target_tokens, draft_tokens):
            accepted, num_accepted = _strict_accept.spec_strict_accept(target_tokens, draft_tokens)
            _n3a_log_once()
        else:
            accepted, num_accepted = _strict_accept.spec_strict_accept.reference(
                target_tokens, draft_tokens
            )
        num_accepted = self._apply_force_accepted_tokens(
            num_accepted, num_contexts, draft_tokens.shape[-1], spec_metadata=spec_metadata
        )
        return (accepted, num_accepted)

    def target_logits(self, hidden_states, attn_metadata, spec_metadata, lm_head: nn.Module):
        """The verify rows' gathered fp32 target logits (N3 P-gid + P-cat), or None for the logits processor.

        On a decode-only, non-ragged step every row is a verify row and ``gather_ids`` is ``arange(num_tokens)`` (each
        generation request extends it with the next ``1 + D`` row indices), so the rows are a slice, not a gather.
        The processor's head is the column-parallel BF16 GEMM, an all-gather along the vocab (NCCL, then a concat)
        and ``.float()``; here the same all-gather runs along dim 0 (no concat) and one strided copy writes the
        rank-major shards into the fp32 output: the same bytes, an exact widening. Shapes and host state only, so
        the decision is fixed per captured graph and the same on every rank."""
        from tensorrt_llm._torch.modules.linear import TensorParallelMode

        if spec_metadata is None or getattr(spec_metadata, "is_ragged_verify", False):
            return None
        if attn_metadata.num_contexts != 0 or spec_metadata.gather_ids is None:
            return None
        rows = hidden_states.shape[0]
        if spec_metadata.gather_ids.shape[0] != rows or rows == 0:
            return None
        if (
            getattr(lm_head, "tp_mode", None) != TensorParallelMode.COLUMN
            or not getattr(lm_head, "gather_output", False)
            or getattr(lm_head, "padding_size", 0) != 0
            or (getattr(lm_head, "bias", None) is not None)
        ):
            return None
        head = self._vocab16
        if head is not None and self._a1 is not None and head.gathers(lm_head, hidden_states):
            # HYBRID_VOCAB16: the half GEMM + one gather over the 16 ranks, the bytes of A1's TP8 gather.
            _n3p_log_once()
            return head.verify_logits(hidden_states)
        shard = self._head_shard(lm_head, hidden_states)
        _n3p_log_once()
        tp = lm_head.tp_size
        if tp == 1:
            return shard.float()
        if self._a1 is not None:
            if rows <= A1_MAX_ROWS and _allgather_cast.is_compiled(
                rows, shard.shape[-1], tp, 0, shard.device
            ):
                _a1_log_once(
                    "taken",
                    "[M3 dispatch] n3_a1 allgather_cast taken: verify logits gathered in one launch",
                )
                return _allgather_cast.allgather_cast(shard, **self._a1)
            _a1_log_once(
                rows,
                (
                    "[M3 dispatch] n3_a1 allgather_cast not taken: "
                    f"{rows}"
                    " verify rows (compiled: verify rows up to "
                    f"{A1_MAX_ROWS}"
                    "); NCCL all-gather"
                ),
            )
        gathered = allgather(shard, lm_head.mapping, dim=0)
        vocab_shard = shard.shape[-1]
        out = torch.empty((rows, tp * vocab_shard), dtype=torch.float32, device=shard.device)
        out.view(rows, tp, vocab_shard).copy_(gathered.view(tp, rows, vocab_shard).transpose(0, 1))
        return out

    def _prepare_next_new_tokens(
        self,
        accepted_tokens,
        next_draft_tokens,
        batch_indices_cuda,
        batch_size,
        num_accepted_tokens,
    ):
        """STEP_TAIL_FOLD: for the one row of an armed step, an int32 output the graph tail's launch fills (the same
        values); else ``_next_new_tokens_now``."""
        tail = self._step_tail
        if (
            tail is not None
            and batch_size == 1
            and accepted_tokens.dtype == torch.int32
            and accepted_tokens.dim() == 2
            and accepted_tokens.stride(1) == 1
            and num_accepted_tokens.dtype == torch.int32
            and next_draft_tokens.dtype == torch.int32
            and next_draft_tokens.dim() == 2
            and next_draft_tokens.shape[0] == 1
            and next_draft_tokens.stride(1) == 1
        ):
            out = torch.empty(
                (1, next_draft_tokens.shape[1] + 1),
                dtype=torch.int32,
                device=next_draft_tokens.device,
            )
            tail["nnew"] = (
                accepted_tokens,
                num_accepted_tokens,
                batch_indices_cuda[:1],
                next_draft_tokens,
                out,
            )
            return out
        return self._next_new_tokens_now(
            accepted_tokens, next_draft_tokens, batch_indices_cuda, batch_size, num_accepted_tokens
        )

    def _next_new_tokens_now(
        self,
        accepted_tokens,
        next_draft_tokens,
        batch_indices_cuda,
        batch_size,
        num_accepted_tokens,
    ):
        """The next step's input tokens in one launch (N3 A2), else the in-tree index + concat."""
        batch_idx = batch_indices_cuda[:batch_size]
        if (
            next_draft_tokens.dim() == 2
            and (next_draft_tokens.shape[0] == batch_size)
            and _strict_accept.supports_next_new_tokens(
                accepted_tokens, num_accepted_tokens, batch_idx, next_draft_tokens
            )
            and _strict_accept.is_compiled_next_new_tokens(
                accepted_tokens, num_accepted_tokens, batch_idx, next_draft_tokens
            )
        ):
            return _strict_accept.spec_next_new_tokens(
                accepted_tokens, num_accepted_tokens, batch_idx, next_draft_tokens
            )
        return super()._prepare_next_new_tokens(
            accepted_tokens, next_draft_tokens, batch_indices_cuda, batch_size, num_accepted_tokens
        )

    _tailbk_win = None

    def _forward_impl(self, *args, **kwargs):
        """The S4 / DFlash step; R1's offsets window lives for one step only (set by its accept call, read by its
        draft block), so a step whose accept did not stash one recomputes it."""
        self._tailbk_win = None
        self._vbk_force = None
        self._vbk_ctx_done = False
        self._vbk_position_ids = kwargs.get("position_ids", args[1] if len(args) > 1 else None)
        attn_metadata = kwargs.get("attn_metadata", args[4] if len(args) > 4 else None)
        self._step_tail = (
            {}
            if self._step_tail_fold is not None
            and attn_metadata is not None
            and self._step_tail_armed(attn_metadata)
            else None
        )
        self._overlap = None
        _OVERLAP_KV[0] = None
        try:
            if _OVERLAP_SIDE[0] is not None:
                self._overlap = self._overlap_begin(
                    kwargs.get("input_ids", args[0] if len(args) > 0 else None),
                    attn_metadata,
                    kwargs.get("spec_metadata", args[5] if len(args) > 5 else None),
                    kwargs.get("draft_model", args[6] if len(args) > 6 else None),
                )
            return super()._forward_impl(*args, **kwargs)
        finally:
            ov, self._overlap = self._overlap, None
            _OVERLAP_KV[0] = None
            if ov is not None:
                ov.join()
            self._tailbk_win = None
            self._vbk_force = None
            self._vbk_ctx_done = False
            self._vbk_position_ids = None

    def _rng_state_per_request(self, spec_metadata, start=0, end=None, repeat=1, *, slot):
        """TAILBK R1: at one decode request, the accept and draft-block Philox (seed, offset) rows read from the
        per-token buffers (one int64 add per step instead of eight launches), else the in-tree expansion.

        ``_populate_request_rng_state`` writes row r (0..K) of the request's per-token window as
        ``seeds[r] = seed`` and ``offsets[r] = o + r * SPAN`` (o = ``request_offsets[0]``; the host sum fits int64,
        or its upload would have raised), uploaded with ``request_seeds`` / ``request_offsets`` on every sampled step.
        The in-tree rows are ``(o + slot * SPAN) + k * SPAN``: draft row k at slot K + 1 is ``offsets[k] + (K + 1) *
        SPAN`` and the accept row at slot 2K + 1 is ``offsets[K] + (K + 1) * SPAN``. Integer addition is associative
        and commutative mod 2^64, so the window ``offsets[0:K + 1] + (K + 1) * SPAN`` holds exactly the in-tree
        offsets, even where they wrap, and the seeds are the request's seed by construction. The returned tensors are
        contiguous int64 views with one entry per row, as the in-tree ones. Preconditions are host state and shapes
        (``tail_bookkeep_draft_len``), so the choice is fixed per captured graph."""
        state = self._tailbk_rng_window(spec_metadata, start, end, repeat, slot)
        if state is not None:
            return state
        return super()._rng_state_per_request(spec_metadata, start, end, repeat, slot=slot)

    def _tailbk_rng_window(self, spec_metadata, start, end, repeat: int, slot: int):
        """R1's (seed, offset) rows, or None (the in-tree expansion) outside its preconditions."""
        k = tail_bookkeep_draft_len(spec_metadata, start, end)
        if k == 0:
            return None
        first = spec_metadata.rng_draft_slot(0)
        if first != k + 1 or spec_metadata.rng_accept_slot != first + k:
            return None
        accept = repeat == 1 and slot == spec_metadata.rng_accept_slot
        block = repeat == k and slot == first
        if not (accept or block):
            return None
        stash = self._tailbk_win
        if block and stash is not None and (stash[0] is spec_metadata):
            win = stash[1]
        else:
            win = spec_metadata.offsets[: k + 1] + first * _RNG_SLOT_SPAN
        tail_bookkeep_log_once(
            "R1", "Philox seeds / offsets from the per-token window (one add per step)"
        )
        if accept:
            self._tailbk_win = (spec_metadata, win)
            return (spec_metadata.request_seeds[0:1], win[k : k + 1])
        self._tailbk_win = None
        return (spec_metadata.seeds[:k], win[:k])

    def _zero_padding_rows(
        self,
        logits,
        spec_metadata,
        num_contexts: int,
        batch_size: int,
        rows_per_request: int,
        *,
        packed_verify: bool = False,
    ):
        """TAILBK Z1: no padding-row zeroing while a batch-1 decode graph is captured, else the in-tree zeroing.

        Why the in-tree result is a bitwise copy of ``logits`` on every replay of such a graph:
        (i) a batch-1 graph replays exactly one real request. ``CUDAGraphRunner._get_padded_batch`` only appends
            dummies after the batch's own requests, up to the graph's size, and the executor forwards no empty batch
            without attention DP (``_can_queue``: batch_size > 0), so a size-1 graph never holds a dummy. Under
            attention DP an empty rank does run a dummy, so attention DP is excluded.
        (ii) a real request's slot is its ``py_seq_slot`` in ``[0, slot_capacity)`` and the padding marker is
            ``dummy_slot_row == slot_capacity`` (``prepare_rejection_sampling_buffers``), so the padding mask is
            all-false and the in-tree ``masked_fill`` copies ``logits`` unchanged.
        (iii) every consumer is out-of-place (the non-fused probs: the softmax / top-k mask ops and the m31_softmax_mc
            override allocate their outputs, top-p reads probs), so returning ``logits`` itself instead of that copy
            exposes no write to the caller's verify logits. The fused modes are not audited and keep the copy.
        (iv) the consumers see the layout the copy would have: the skip needs contiguous logits at a 256-byte aligned
            address (the copy is a fresh contiguous allocation, which the caching allocator aligns at least that much),
            since the m31_softmax_mc override takes contiguous, 16-byte aligned inputs only.
        Eager steps (the graph warmup's dummy included) keep the in-tree zeroing; so do padded graphs (2..8), which
        can hold dummies, and ragged verification (its layout check). Host state only, fixed per captured graph."""
        if self._tailbk_skips_padding_rows(logits, spec_metadata, num_contexts, batch_size):
            tail_bookkeep_log_once("Z1", "padding-row zeroing skipped in captured batch-1 graphs")
            return logits
        return super()._zero_padding_rows(
            logits,
            spec_metadata,
            num_contexts,
            batch_size,
            rows_per_request,
            packed_verify=packed_verify,
        )

    def _tailbk_skips_padding_rows(
        self, logits, spec_metadata, num_contexts: int, batch_size: int
    ) -> bool:
        """Z1's exact condition: tail bookkeeping on, one generation request and no context rows (num_gens == 1),
        no ragged verification, a non-fused sampling mode, no attention DP, contiguous 256-byte aligned logits and a
        capturing stream."""
        if not getattr(spec_metadata, "tail_bookkeep", False):
            return False
        if not logits.is_contiguous() or logits.data_ptr() % 256 != 0:
            return False
        if num_contexts != 0 or batch_size != 1 or getattr(spec_metadata, "is_ragged_verify", True):
            return False
        mode = getattr(spec_metadata, "advanced_sampling_mode", None)
        if mode is None or mode.is_fused:
            return False
        mapping = getattr(self, "mapping", None)
        if mapping is None or getattr(mapping, "enable_attention_dp", True):
            return False
        return torch.cuda.is_current_stream_capturing()


def build_dspark(
    shell, model_config: ModelConfig
) -> Tuple[ModelConfig, nn.Module, M3DSparkWorker, bool]:
    """The drafter config, the drafter and the worker of one-model standalone DSpark (mirrors
    ``SpecDecOneEngineForCausalLM`` for an external drafter)."""
    spec = model_config.spec_config
    if not is_standalone_dspark(spec):
        raise ValueError("build_dspark serves the standalone DSpark drafter only")
    draft_config = ModelConfig.from_pretrained(
        spec.speculative_model, **external_drafter_config_kwargs(model_config, spec)
    )
    keep_drafter_kv_dtype(draft_config)
    draft_config.extra_attrs = model_config.extra_attrs
    use_separate = should_use_separate_draft_kv_cache(spec)
    draft = get_draft_model(model_config, draft_config, shell.lm_head, shell.model)
    draft.logits_processor = shell.logits_processor
    worker = M3DSparkWorker(spec, model_config.mapping, use_separate_draft_kv_cache=use_separate)
    worker.set_draft_model(draft)
    shell.epilogue.append(draft)
    shell.epilogue.append(worker)
    logger.info(
        (
            "M3.1 target DSpark: "
            f"{type(worker).__name__}"
            " over "
            f"{type(draft).__name__}"
            ", K="
            f"{spec.max_draft_len}"
            ", separate draft KV cache="
            f"{use_separate}"
        )
    )
    return (draft_config, draft, worker, use_separate)


def load_dspark_draft_weights(shell, weights, weight_mapper=None) -> None:
    """The drafter's own checkpoint, then the target's embedding and head (mirrors
    ``SpecDecOneEngineForCausalLM.load_draft_weights`` for DSpark).

    The drafter borrows the target's embedding and head, and ``M3EmbedTokens.weight`` IS the target's table, so a
    drafter checkpoint that ships either would load into a module the target owns or be shadowed by it: refused.
    """
    borrowed = sorted(
        (k for k in weights.keys() if "embed_tokens." in k or k.split(".")[-2:-1] == ["lm_head"])
    )
    if borrowed:
        raise ValueError(
            f"the DSpark drafter checkpoint ships tensors this target lends it (embedding / head): {borrowed[:4]}"
        )
    shell.draft_model.load_weights(weights=weights, weight_mapper=weight_mapper)
    shell.draft_model.load_weights_from_target_model(shell)
    if (
        shell.draft_model.lm_head is not shell.lm_head
        or shell.draft_model.draft_model_full.model.embed_tokens is not shell.model.embed_tokens
    ):
        raise RuntimeError("the DSpark drafter does not borrow this target's embedding and head")
    own = sorted(
        (n for n, _ in shell.named_parameters() if not n.startswith(("model.w.", "draft_model.")))
    )
    logger.info(f"M3.1 target DSpark: shell parameters outside the core and the drafter: {own}")


def keep_drafter_kv_dtype(draft_config: ModelConfig) -> None:
    """Drop any KV quantization from the drafter's config, so its context pool is allocated in its projection dtype.

    The one-engine construction copies the target's KV algo onto the drafter; on this target that is NVFP4, which
    allocates a packed int8 pool the worker refuses to bind (it falls back to its private arena, and a reused
    prefix's drafter K/V is lost). The cached quant modes are dropped with it, as the draft KV budget does.
    """
    for quant in [draft_config.quant_config, *(draft_config.quant_config_dict or {}).values()]:
        quant.kv_cache_quant_algo = None
        quant.__dict__.pop("quant_mode", None)
        quant.__dict__.pop("layer_quant_mode", None)


def draft_kv_override_applies(spec_config) -> bool:
    """The target's FP8 draft-KV override is an Eagle3 need; a DSpark drafter keeps its BF16 context pool."""
    return not is_standalone_dspark(spec_config)


__all__ = [
    "M3DSparkWorker",
    "M3EmbedTokens",
    "build_dspark",
    "draft_kv_override_applies",
    "is_standalone_dspark",
    "keep_drafter_kv_dtype",
    "load_dspark_draft_weights",
]

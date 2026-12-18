# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``prep_append_fold`` (gen lever): a multi-request decode step's K/V append, E4M3 query and FMHA scale words written
by the pre-attention prep, so the built-in generation preprocess launches nothing.

Today every layer of a DEP8 verify step (B requests x 8 rows) runs, between the QKV projection and the FMHA: the catalog
``preattn_prep``, then the attention op's generation preprocess -- ``computeSeqAndPaddingOffsets`` and
``applyBiasRopeUpdateKVCacheV2`` (192 rows: 3.4 + 4.2 + 6.0 us on the critical path per layer).
The TEP fast path ``multi_request_prep_append`` does the prep and those writes in one
launch (``ops/attention/multi_request_prep_append``: the same K/V bytes, ``e4m3_rn_satfinite(bf16(x * bf16(s)))`` as the
built-in append; the same E4M3 query, scale words and cumulative query lengths; the prep's BF16 operand and gate bit for
bit ``preattn_prep``'s), and stands the built-in preprocess call down for the FMHA (``attention_forward.eliding``: the
``thop`` of ``flashinfer_trtllm_gen`` swapped for the one call; the call is checked against what the prep wrote,
``MultiRequestFoldedPreprocess.mismatch``, and any mismatch runs the real call, which rewrites the same bytes).

This module is the DEP8 host code around those TEP pieces (called unchanged): ``Dep8Attention`` holds a
``PrepAppendFold`` in ``_d8_fold`` and asks it, per call, whether the step is a uniform multi-request decode step it
takes (``takes``), why a projection does not fit (``decline``: the TEP checks), and to run the fold (``prep``);
``_attn_impl`` runs inside ``scope(folded)`` (the eliding swap) and reports the outcome (``after``). The 16 global
layers keep ``global_verify_split_kv``'s interception inside the scope (its armed library's ``run_generation`` is the
built-in one, whose preprocess the swap reaches).

Bitwise on served state (a graph-shadow run, every call eager and captured compared with the built-in path:
70,180 calls through the round end, 0 differing bytes a live request or a later step reads; the only differences were on
the reserved CUDA-graph padding dummy's page, which every padding row shares and where padding rows with different
inputs race in the built-in path too). Padding-page guard: on the first fold layer of every step the K pages the padding
rows write are compared on the device with the live rows' pages (live = below gen_pad_route's real-row word); polled
every ``GUARD_POLL`` steps without a host sync, an overlap raises. The shadow diagnostics that established this live on
a development branch (``MUSESPARK_OPEN_DEP8_PREP_APPEND_SHADOW[_GRAPH]``).

``MUSESPARK_OPEN_DEP8_PREP_GUARD_FUSED=1`` (default off): the guard as one kernel (``_guard_pages_kernel``)
instead of the ~20 torch launches of ``_guard_pages`` (traces: 25 kernels, ~54 us of the step's critical path
on layer 0, one of them a 1,921-CTA int64 copy of the whole block-table slice). The same counters: steps checked + 1,
overlaps + 1 when a padding row's K page (positions len - Q .. len - 1) equals a live row's."""

from __future__ import annotations

import importlib
import os
from typing import Any, Dict, Optional

import torch
import triton
import triton.language as tl

from tensorrt_llm._utils import prefer_pinned
from tensorrt_llm.logger import logger

from ...dispatch import TAG

TEP_PACKAGE = (
    "tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open."
    "muse_spark_open_816b_a42b_nvfp4__sm_103__tep"
)
#: Padding-page guard poll period (steps).
GUARD_POLL = 100
#: The guard as one kernel (default off): ``MUSESPARK_OPEN_DEP8_PREP_GUARD_FUSED=1``.
GUARD_FUSED_ENV = "MUSESPARK_OPEN_DEP8_PREP_GUARD_FUSED"


def guard_fused_enabled() -> bool:
    return os.environ.get(GUARD_FUSED_ENV, "0").strip() == "1"


@triton.jit
def _guard_pages_kernel(
    lens_ptr,
    tables_ptr,
    t_s0,
    t_s2,
    rows_ptr,
    guard_ptr,
    seqs,
    q,
    page,
    maxcol,
    BLOCK: tl.constexpr,
):
    """``_guard_pages`` in one program, at ``q <= page``: sequence ``i``'s rows write the K pages of positions
    ``max(len_i - q + r, 0)``, r < q -- consecutive positions spanning fewer than ``page``, so the columns
    ``min(pos // page, maxcol)`` are the two (possibly equal) columns of its first and last row, and the pages it
    writes are exactly ``tables[i, 0, lo_i]`` and ``tables[i, 0, hi_i]``. An overlap (the torch guard's
    ``same & ~live & live``) is then a padding sequence (``i >= min(real rows // q, seqs)``) sharing a page value with a
    live one. ``guard[0] += 1``, ``guard[1] += overlap``."""
    i = tl.arange(0, BLOCK)
    valid = i < seqs
    nlive = tl.minimum(tl.load(rows_ptr).to(tl.int64) // q, seqs)
    ln = tl.load(lens_ptr + i, mask=valid, other=0).to(tl.int64)
    col_lo = tl.minimum(tl.maximum(ln - q, 0) // page, maxcol)
    col_hi = tl.minimum(tl.maximum(ln - 1, 0) // page, maxcol)
    row = tables_ptr + i.to(tl.int64) * t_s0
    lo = tl.load(row + col_lo * t_s2, mask=valid, other=0)
    hi = tl.load(row + col_hi * t_s2, mask=valid, other=0)
    pad = valid & (i >= nlive)
    live = valid & (i < nlive)
    eq = (
        (
            (lo[:, None] == lo[None, :])
            | (lo[:, None] == hi[None, :])
            | (hi[:, None] == lo[None, :])
            | (hi[:, None] == hi[None, :])
        )
        & pad[:, None]
        & live[None, :]
    )
    overlap = tl.max(tl.max(eq.to(tl.int32), axis=1), axis=0).to(tl.int64)
    checked = tl.load(guard_ptr)
    seen = tl.load(guard_ptr + 1)
    tl.store(guard_ptr, checked + 1)
    tl.store(guard_ptr + 1, seen + overlap)


def _tep(name: str):
    return importlib.import_module(TEP_PACKAGE + name)


class PrepAppendFold:
    """The model's fold: the TEP pieces, the fewest sequences it folds, the outcome counts and the padding-page
    guard."""

    def __init__(self, min_seqs: int = 2) -> None:
        self.mr = _tep(".kernels.multi_request_prep_append.attention")
        self.op = _tep(".ops.attention.multi_request_prep_append").multi_request_prep_append
        self.af = _tep(".attention_forward")
        self.fmha_of = _tep(".attention").trtllm_gen_fmha
        self.min_seqs = int(min_seqs)
        self.counts: Dict[str, int] = {
            "folded": 0,
            "consumed": 0,
            "fallback": 0,
            "declined": 0,
            "unconsumed": 0,
        }
        #: The model (weak), for gen_pad_route's device real-row word (which rows are live vs CUDA-graph padding).
        self.model_ref = None
        #: Padding-page guard (served fold): every CUDA-graph padding row shares the one reserved dummy
        #: request's page, and its K/V writes race there (a graph-shadow run: 0 live-owned differences over
        #: 70,180 calls, all differences on that page). The fold is bitwise on served state only while that page is
        #: never a live request's page: on the first fold layer of every step, the pages the padding rows write are
        #: compared with the live rows' pages on the device (``guard`` = [steps checked, overlaps]); polled every
        #: ``GUARD_POLL`` steps, an overlap raises.
        self.guard = None
        self.guard_layer = None
        self._guard_logged = False
        #: guard poll without a host sync: the counters are copied (non-blocking) into pinned memory at a poll step and
        #: read at the next poll step once the copy's event completed
        self._guard_host = None
        self._guard_event = None
        self._guard_off_logged = False
        #: The guard as one kernel (``GUARD_FUSED_ENV``), read once here (fixed for every captured graph)
        self.guard_fused = guard_fused_enabled()

    # ------------------------------------------------------------------ decisions
    def takes(self, attn_metadata) -> bool:
        return self.mr.takes_step(attn_metadata, self.min_seqs)

    def decline(self, attention, qkv: torch.Tensor, md) -> Optional[str]:
        """Why this call cannot fold, or None (the TEP ``_mr_append_decline`` checks; host reads only)."""
        from tensorrt_llm._torch.attention.backends.fmha import flashinfer_trtllm_gen as _fi_gen
        from tensorrt_llm.quantization.mode import QuantMode

        attn = attention.attn
        mode = QuantMode(int(getattr(attn, "quant_mode", 0)))
        rows = qkv.shape[0]
        seqs = int(md.num_seqs)
        per_seq = self.mr.MAX_ROWS_PER_SEQ if hasattr(self.mr, "MAX_ROWS_PER_SEQ") else 8
        checks = (
            (md.num_tokens != rows, f"{rows} rows other than the step's tokens"),
            (rows % seqs != 0, f"{rows} rows over {seqs} sequences"),
            (
                rows % seqs == 0 and not 1 <= rows // seqs <= per_seq,
                f"{rows} rows of {seqs} sequences",
            ),
            (getattr(attn, "position_embedding_type", None) != 0, "a rotary append"),
            (not mode.has_fp8_kv_cache() or mode.has_fp4_kv_cache(), "the KV cache is not FP8"),
            (getattr(md, "kv_cache_manager", None) is None, "no KV cache manager"),
            (getattr(md, "kv_cache_block_offsets", None) is None, "no paged KV cache"),
            (getattr(md, "is_cross", False), "cross attention"),
            (getattr(md, "is_spec_decoding_enabled", False), "multi-token generation"),
            (getattr(md, "effective_workspace", None) is None, "no attention workspace"),
            (self.fmha_of(attn) is None, "no trtllm-gen FMHA library"),
        )
        for failed, reason in checks:
            if failed:
                return reason
        tokens_per_block = md.tokens_per_block
        if not tokens_per_block or tokens_per_block & (tokens_per_block - 1):
            return f"{tokens_per_block}-token pages"
        workspace = md.effective_workspace
        required = _fi_gen._get_workspace_size(
            dtype=qkv.dtype,
            num_tokens=max(rows, md.max_context_length),
            num_gen_tokens=max(rows, md.max_num_requests),
            num_heads=attn.num_heads,
            num_kv_heads=attn.num_kv_heads,
            head_size=attn.head_dim,
            max_num_requests=md.max_num_requests,
            rotary_embedding_dim=attn.rope_dim,
            fp8_context_fmha=True,
        )
        layout = self.mr.generation_layout(
            qkv.dtype,
            seqs,
            rows,
            attention.num_heads,
            attention.num_key_value_heads,
            attn.rope_params.dim,
        )
        if workspace.numel() * workspace.element_size() < max(required, layout["total_size"]):
            return "a workspace the attention grows first"
        return None

    # ------------------------------------------------------------------ the fold
    def _views(self, attention, qkv: torch.Tensor, md):
        """``(layer_idx, total_num_blocks, kv_pool, block_tables, layout, q_buf, bmm1, bmm2, cu_seqlens)`` of the
        call."""
        from tensorrt_llm.bindings.internal import thop

        attn = attention.attn
        rows, seqs = qkv.shape[0], int(md.num_seqs)
        layer_idx = attn.get_local_layer_idx(md)
        total_num_blocks = self.fmha_of(attn)._get_total_num_blocks(md)
        kv_pool, block_tables, _ = thop.build_trtllm_gen_kv_cache_metadata(
            md.host_kv_cache_pool_pointers,
            md.host_kv_cache_pool_mapping,
            md.kv_cache_block_offsets,
            layer_idx,
            attention.num_key_value_heads,
            md.tokens_per_block,
            attention.head_dim,
            2,
            total_num_blocks,
            attn.quant_mode,
            0,
            seqs,
            qkv.dtype,
        )
        workspace = md.effective_workspace
        layout = self.mr.generation_layout(
            qkv.dtype,
            seqs,
            rows,
            attention.num_heads,
            attention.num_key_value_heads,
            attn.rope_params.dim,
        )
        wv = self.mr._workspace_view
        q_buf = wv(workspace, layout["q_buf_offset"], layout["q_buf_size"], qkv.dtype)
        bmm1 = wv(workspace, layout["bmm1_scale_offset"], layout["bmm1_scale_size"], torch.float32)
        bmm2 = wv(workspace, layout["bmm2_scale_offset"], layout["bmm2_scale_size"], torch.float32)
        cu = wv(workspace, layout["cu_seqlens_offset"], layout["cu_seqlens_size"], torch.int32)
        return layer_idx, total_num_blocks, kv_pool, block_tables, layout, q_buf, bmm1, bmm2, cu

    def prep(self, attention, qkv: torch.Tensor, position_ids: Optional[torch.Tensor], md):
        """Run the fold: ``(qkv_out, gate, folded)``. Raises ``ValueError`` before any launch when the op refuses the
        operands (the caller then serves the built-in path)."""
        from tensorrt_llm._torch.attention.backends.fmha.utils import get_bmm1_scale

        attn = attention.attn
        rows, seqs = qkv.shape[0], int(md.num_seqs)
        layer_idx, total, kv_pool, tables, layout, q_buf, bmm1, bmm2, cu = self._views(
            attention, qkv, md
        )
        seq_lens = md.kv_lens_cuda_runtime
        bmm1_host = get_bmm1_scale(attn)
        rope = not attention.skip_rope
        qkv_out, gate = self.op(
            qkv,
            attention.rotary_emb.rotary_cos_sin if rope else None,
            position_ids if rope else None,
            attention.num_heads,
            attention.num_key_value_heads,
            attention.q_norm.variance_epsilon,
            attention.scale_query_by,
            False,
            seqs,
            kv_pool,
            tables,
            seq_lens,
            attn.kv_scale_orig_quant,
            attn.kv_scale_quant_orig,
            q_buf,
            bmm1,
            bmm2,
            cu,
            bmm1_host,
            1.0,
            attention._d8_pdl,
        )
        folded = self.mr.MultiRequestFoldedPreprocess(
            qkv_out=qkv_out,
            rows=rows,
            num_seqs=seqs,
            rows_per_seq=rows // seqs,
            num_heads=attention.num_heads,
            num_kv_heads=attention.num_key_value_heads,
            workspace_ptr=md.effective_workspace.data_ptr(),
            layout=layout,
            seq_lens_ptr=seq_lens.data_ptr(),
            block_offsets_ptr=md.kv_cache_block_offsets.data_ptr(),
            pool_pointers=md.host_kv_cache_pool_pointers,
            pool_mapping=md.host_kv_cache_pool_mapping,
            orig_quant_ptr=attn.kv_scale_orig_quant.data_ptr(),
            quant_orig_ptr=attn.kv_scale_quant_orig.data_ptr(),
            layer_idx=layer_idx,
            tokens_per_block=md.tokens_per_block,
            total_num_blocks=total,
            quant_mode=int(attn.quant_mode),
            bmm1_host=bmm1_host,
        )
        self.counts["folded"] += 1
        if self.guard is not None and attention.layer_idx == self.guard_layer:
            self._guard_pages(tables, md, rows, seqs)
        return qkv_out, gate, folded

    def _guard_pages(self, tables: torch.Tensor, md, rows: int, seqs: int) -> None:
        """Padding-page guard: count this step, and an overlap when a padding row writes a page a live row writes
        (pages of positions len - Q and len - 1; live = rows below gen_pad_route's real-row word). Device ops only."""
        writer = getattr(
            self.model_ref() if self.model_ref is not None else None, "_d8_forward_rows", None
        )
        if writer is None:
            return
        q = max(1, rows // max(1, seqs))
        page = int(md.tokens_per_block)
        if self.guard_fused and q <= page:
            _guard_pages_kernel[(1,)](
                md.kv_lens_cuda_runtime,
                tables,
                tables.stride(0),
                tables.stride(2),
                writer.rows,
                self.guard,
                seqs,
                q,
                page,
                tables.shape[2] - 1,
                BLOCK=max(16, triton.next_power_of_2(seqs)),
                num_warps=4,
            )
            return
        lens = md.kv_lens_cuda_runtime[:seqs].to(torch.int64)
        idx = torch.arange(seqs, device=lens.device)
        live = idx < torch.clamp(writer.rows[0].to(torch.int64) // q, max=seqs)
        pos = (lens[:, None] - q + torch.arange(q, device=lens.device)[None, :]).clamp(
            min=0
        )  # every row's position
        cols = (pos // page).clamp(max=tables.shape[2] - 1)  # [seqs, q]
        pages = tables[:seqs, 0, :].long().gather(1, cols)  # K pages written this step
        same = (
            (pages[:, :, None, None] == pages[None, None, :, :]).any(-1).any(1)
        )  # [pad candidate, other]
        overlap = (same & ~live[:, None] & live[None, :]).any()
        self.guard[0:1].add_(1)
        self.guard[1:2].add_(overlap.to(torch.int64))

    def poll_guard(self, step: int) -> None:
        """Every ``GUARD_POLL`` steps (host, between steps): raise when a padding row ever wrote a live row's page."""
        if self.guard is None or step % GUARD_POLL != 1 or torch.cuda.is_current_stream_capturing():
            return
        if self._guard_host is None:
            self._guard_host = torch.zeros(2, dtype=torch.int64, pin_memory=prefer_pinned())
        ready = self._guard_event is not None and self._guard_event.query()
        values = (
            tuple(int(x) for x in self._guard_host.tolist()) if ready else None
        )  # host memory: no device sync
        if self._guard_event is None or ready:
            self._guard_host.copy_(self.guard, non_blocking=True)
            self._guard_event = torch.cuda.Event()
            self._guard_event.record()
        if values is None:
            return
        checked, overlaps = values
        if not checked and not self._guard_off_logged and step > 2 * GUARD_POLL:
            self._guard_off_logged = True
            writer = getattr(
                self.model_ref() if self.model_ref is not None else None, "_d8_forward_rows", None
            )
            logger.warning(
                f"{TAG} dep8 gen lever prep_append_fold guard: no step checked by step {step}"
                + (
                    " (gen_pad_route is not installed: the guard needs its real-row word)"
                    if writer is None
                    else " (no folded multi-request decode step yet)"
                )
            )
        if overlaps:
            raise RuntimeError(
                f"{TAG} dep8 gen lever prep_append_fold guard: a CUDA-graph padding "
                f"row wrote a page a live "
                f"request writes ({overlaps} of {checked} steps): the dummy page is "
                f"not reserved; the fold "
                "is not bitwise on served state"
            )
        if checked and not self._guard_logged:
            self._guard_logged = True
            logger.info(
                f"{TAG} dep8 gen lever prep_append_fold guard: {checked} steps checked by step {step}, the "
                f"padding rows' pages never a live request's (polled every {GUARD_POLL} steps)"
            )

    def scope(self, folded):
        return self.af.eliding(folded)

    def after(self, layer_idx: int, folded) -> None:
        """Count what the built-in attention did with a folded call (consumed / ran the real preprocess / never
        reached)."""
        fallback = getattr(folded, "fallback", None)
        if folded.consumed and fallback is None:
            self.counts["consumed"] += 1
            if self.counts["consumed"] == 1:
                logger.info(
                    f"{TAG} dep8 gen lever prep_append_fold: first folded call consumed (layer {layer_idx}, "
                    f"{folded.num_seqs} sequences x {folded.rows_per_seq} rows): the generation preprocess "
                    "launched nothing"
                )
        elif fallback is not None:
            self.counts["fallback"] += 1
            logger.warning_once(
                f"{TAG} dep8 gen lever prep_append_fold: the built-in preprocess "
                f"ran after a folded prep "
                f"({fallback}); the same bytes are rewritten",
                key=f"dep8.prep_append_fold.fallback.{fallback}",
            )
        else:
            self.counts["unconsumed"] += 1
            logger.warning_once(
                f"{TAG} dep8 gen lever prep_append_fold: the attention did not reach the generation "
                "preprocess after a folded prep",
                key="dep8.prep_append_fold.unconsumed",
            )

    def declined(self, reason: str) -> None:
        self.counts["declined"] += 1
        logger.warning_once(
            f"{TAG} dep8 gen lever prep_append_fold: a multi-request decode step "
            f"runs the built-in path "
            f"({reason})",
            key=f"dep8.prep_append_fold.decline.{reason}",
        )


def install(text_model: Any, min_seqs: int = 2) -> int:
    """Give every ``Dep8Attention`` that runs ``preattn_prep`` (and neither ``swa_persist`` nor
    ``global_decode_splitkv``) one shared ``PrepAppendFold``. Returns how many layers (idempotent).

    Raises:
        ValueError: when ``eliding`` cannot reach the built-in preprocess, a layer is not on the TRTLLM backend over
        fused
            QKV with 64-wide heads, or no layer runs ``preattn_prep``.
    """
    from ...attention import Dep8Attention

    fold_reason = _tep(".attention_forward").preprocess_reachable()
    if fold_reason is not None:
        raise ValueError(
            f"{TAG} dep8 gen lever prep_append_fold cannot skip the built-in preprocess: {fold_reason}"
        )
    attentions = [getattr(layer, "self_attn", None) for layer in getattr(text_model, "layers", ())]
    attentions = [a for a in attentions if isinstance(a, Dep8Attention)]
    refused = []
    for a in attentions:
        for failed, why in (
            (a._d8_prep is None, "no preattn_prep"),
            (a._d8_swaf is not None, "swa_persist installed"),
            (a._d8_decode is not None, "global_decode_splitkv installed"),
            (getattr(a, "attn_backend", None) != "TRTLLM", "the attention backend is not TRTLLM"),
            (not getattr(a, "support_fused_qkv", False), "split Q/K/V"),
            (getattr(a, "head_dim", None) != 64, "head_dim is not 64"),
        ):
            if failed:
                refused.append(f"layer {a.layer_idx}: {why}")
    if refused or not attentions:
        raise ValueError(
            f"{TAG} dep8 gen lever prep_append_fold: "
            + (" | ".join(refused) or "no Dep8Attention layer")
        )
    shared = None
    for a in attentions:
        if a._d8_fold is None:
            shared = shared or PrepAppendFold(min_seqs)
            a._d8_fold = shared
    if shared is not None:
        import weakref

        shared.model_ref = weakref.ref(text_model)
        observers = getattr(text_model, "_d8_step_observers", None)
        if observers is None:
            observers = text_model._d8_step_observers = []
        # the padding-page guard (needs gen_pad_route's real-row word on the model at the first step)
        shared.guard = torch.zeros(2, dtype=torch.int64, device="cuda")
        shared.guard_layer = min(a.layer_idx for a in attentions)
        observers.append(shared.poll_guard)
    logger.info(
        f"{TAG} dep8 gen lever prep_append_fold: {len(attentions)} layers write the K/V append, E4M3 query and FMHA "
        f"scales in the decode prep (TEP multi_request_prep_append) on steps of {min_seqs}..128 "
        f"sequences; the built-in "
        f"generation preprocess launches nothing there (GEN LEVER, bitwise on served state); padding-page guard on "
        f"layer {shared.guard_layer if shared is not None else '-'}, polled every {GUARD_POLL} steps"
        + (
            " (one fused kernel, MUSESPARK_OPEN_DEP8_PREP_GUARD_FUSED)"
            if shared is not None and shared.guard_fused
            else ""
        )
    )
    return len(attentions)

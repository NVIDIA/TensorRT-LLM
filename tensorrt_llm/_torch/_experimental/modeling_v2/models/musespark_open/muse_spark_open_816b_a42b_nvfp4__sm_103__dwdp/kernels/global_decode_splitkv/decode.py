# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``global_decode_splitkv``: the global layers' pure decode steps on the split-KV CuTe kernel.

``LayerDecode.forward`` is what ``attention.Dep8Attention._attn_impl`` asks first on each
of the 16 global (NoPE, full-attention) layers. It decides from the live attention
metadata only -- ``_attn_impl`` runs eagerly between the segments of a breakable prefill
CUDA graph, so a decode-only rank whose rows ride a prefill bucket is served too -- and
returns None (the built-in attention runs) unless the step is a pure decode step this path
was written for:

* the rank's step: no context request, one token per request, beam 1, no speculative
  decoding, no extra KV tokens, not cross attention, no helix, no attention-window
  override;
* the KV cache: the KV cache manager V2 pool in its shared page-index layout (no per-layer
  page tables), a page width the kernel has, the layer's view base equal to the C++ op's
  (``pool pointer + K page offset * page bytes``: the pool mapping's third column when the
  manager wrote one -- ``kv_slot_colocate``'s co-located K/V order, which the rebuilt op
  reads -- else the image's ``layer-in-pool * 2``), V half page = K half page +
  ``kv_offset``, and the layer's window not below ``max_seq_len``;
* the batch size: ``SPLITS_BY_BATCH`` does not keep the trtllm-gen kernel there;
* a plan for this metadata and batch size exists or can be built (never inside a capture).

Then ``decode_append_q8`` appends the step's K/V into the cache (the bytes the C++ op
writes), quantizes Q to e4m3 and zeroes the output for the atomic reduction, and
``global_decode_splitkv`` runs the kernel on the pool in place. Plans live in the
metadata's ``fmha_plan_caches`` (one per metadata object, so each captured decode graph has
its own), keyed by the batch size and the device buffers they alias.
"""

from __future__ import annotations

import weakref
from typing import Any, Optional

import torch

from tensorrt_llm.logger import logger

from ...dispatch import TAG

#: The key of this path's plans in ``attn_metadata.fmha_plan_caches``.
PLAN_CACHE = "dep8_global_decode_splitkv"


def decode_refusal(attention: Any) -> Optional[str]:
    """Why ``global_decode_splitkv`` cannot serve this global layer, or None. Changes nothing.

    Reads only what the attention module fixes in its constructor, so it holds under the
    engine's deferred weight creation too; the KV cache's quantization and the output
    projection's kernel are set when the weights are created and are read at the first
    call instead (``runtime_refusal``), where a mismatch runs the built-in attention.
    """
    from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttention

    backend = attention.attn
    reasons = [
        reason
        for failed, reason in (
            (
                attention.is_sliding or attention.uses_rope or attention.attention_window_size,
                "not a global NoPE layer",
            ),
            (attention.attn_backend != "TRTLLM", "not the TRTLLM attention backend"),
            (not isinstance(backend, TrtllmAttention), "the backend is not TrtllmAttention"),
            (getattr(backend, "is_mla_enable", False), "MLA"),
            (getattr(backend, "sparse_params", None) is not None, "sparse attention"),
            (getattr(backend, "position_embedding_type", 0) != 0, "RoPE inside the attention op"),
            (attention.sparse_attn_hooks is not None, "sparse attention hooks"),
            (attention.mapping.has_cp_helix(), "helix context parallelism"),
            (attention.head_dim % 64, "head_dim is not a multiple of 64"),
            (attention.num_heads % attention.num_key_value_heads, "uneven GQA groups"),
        )
        if failed
    ]
    return "; ".join(reasons) if reasons else None


def runtime_refusal(attention: Any) -> Optional[str]:
    """What the weights' creation decided against a global layer's attention fast path, or None:
    the KV cache must be FP8 and not FP4 (the composition requires the FP8 KV config; this is the
    backend's own view of it) and the output projection not Marlin. Shared by the split-KV decode
    path and the context route (``kernels/context_gen_fmha/route``)."""
    backend = attention.attn
    reasons = [
        reason
        for failed, reason in (
            (not getattr(backend, "has_fp8_kv_cache", False), "the KV cache is not FP8"),
            (getattr(backend, "has_fp4_kv_cache", False), "the KV cache is FP4"),
            (getattr(attention, "is_marlin_enabled", False), "Marlin output projection"),
        )
        if failed
    ]
    return "; ".join(reasons) if reasons else None


class LayerDecode:
    """One global layer's decode path: its KV views per live manager and its FP8 KV scale."""

    def __init__(self, attention: Any, append_op: Any, decode_op: Any, enable_pdl: bool) -> None:
        self.append_op = append_op
        self.decode_op = decode_op
        self.enable_pdl = enable_pdl
        self.sm_scale = attention.head_dim**-0.5 / attention.attn.q_scaling
        #: ``(weakref to the manager, pool base pointer, view or False)``
        self._kv = None
        #: The layer's FP8 KV scale (``kv_scale_quant_orig``), read once, eagerly.
        self.kv_scale: Optional[float] = None
        #: ``runtime_refusal`` at the first call: None (unknown), "" (serves) or the reason.
        self.refused: Optional[str] = None
        #: Calls served (eager calls only: a graph replay runs no host code). Tests read it.
        self.calls = 0

    # ------------------------------------------------------------------
    def _kv_view(self, attention: Any, manager: Any):
        """``(layer in the manager, pool, half pages, K view, V view)`` or False.

        One entry per layer for the live manager only: the engine builds an estimation
        manager (and captures graphs on it), frees it, then builds the serving one, which
        can reuse the same ``id()``; a weak reference plus the pool base pointer tell them
        apart.
        """
        entry = self._kv
        if entry is not None:
            ref, base0, view = entry
            if (ref() if ref is not None else None) is manager and (
                view is False
                or int(manager.kv_cache_pool_pointers[view[1]].reshape(-1)[0]) == base0
            ):
                return view
        self._kv = None
        view, base0 = False, None
        try:
            kv_heads, dim, page = (
                attention.num_key_value_heads,
                attention.head_dim,
                manager.tokens_per_block,
            )
            local = manager.layer_offsets[attention.layer_idx]
            row = [int(x) for x in manager.kv_cache_pool_mapping[local].tolist()]
            pool = row[0]
            # The layer's K page offset in its pool slot: the mapping's third column when the
            # manager wrote one (kv_slot_colocate; the rebuilt attention op reads the same
            # column), else the image's layer-in-pool x 2 (K, V) half pages.
            k_page = row[2] if len(row) >= 3 and row[2] >= 0 else row[1] * 2
            base0 = int(manager.kv_cache_pool_pointers[pool].reshape(-1)[0])
            base = base0 + k_page * page * kv_heads * dim
            kv_offset = int(manager.kv_offset[pool])
            buffer = manager.get_buffers(attention.layer_idx, kv_layout="HND")
            if (
                not getattr(manager, "_use_per_layer_page_tables", False)
                and buffer is not None
                and buffer.element_size() == 1
                and tuple(buffer.shape[1:]) == (2, kv_heads, page, dim)
                and buffer.data_ptr() == base
                and kv_offset >= 1
            ):
                halves = buffer.reshape(-1, kv_heads, page, dim).view(torch.float8_e4m3fn)
                count = halves.shape[0]
                view = (
                    local,
                    pool,
                    halves,
                    halves[: count - kv_offset].transpose(1, 2),
                    halves[kv_offset:].transpose(1, 2),
                )
        except Exception as error:  # an unknown manager layout: keep the built-in attention
            logger.warning(
                f"{TAG} dep8 global_decode_splitkv: layer {attention.layer_idx}: {error!r}"
            )
        if view is False:
            logger.warning_once(
                f"{TAG} dep8 global_decode_splitkv: the KV cache layout is not the shared-page-index "
                "V2 pool this path reads; running the built-in attention",
                key="musespark_open.dep8.global_decode_splitkv.layout",
            )
        try:
            ref = weakref.ref(manager)
        except TypeError:  # not weak-referenceable: resolved again on every call
            ref = None
        self._kv = (ref, base0, view)
        return view

    # ------------------------------------------------------------------
    def forward(self, attention: Any, q: torch.Tensor, md: Any, output: Optional[torch.Tensor]):
        """The attention output ``[B, H * D]`` of this decode step, or None (built-in)."""
        from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttentionMetadata

        from ...ops.attention.global_decode_splitkv import make_plan, splits_for

        if not isinstance(md, TrtllmAttentionMetadata):
            return None
        if self.refused is None:
            self.refused = runtime_refusal(attention) or ""
            if self.refused:
                logger.warning(
                    f"{TAG} dep8 global_decode_splitkv: layer {attention.layer_idx} runs the built-in "
                    f"attention: {self.refused}"
                )
        if self.refused:
            return None
        batch = md.num_seqs
        heads, kv_heads, dim = (
            attention.num_heads,
            attention.num_key_value_heads,
            attention.head_dim,
        )
        manager = md.kv_cache_manager
        if (
            batch <= 0
            or md.num_contexts != 0
            or md.num_tokens != batch
            or manager is None
            or md.kv_cache_block_offsets is None
            or md.beam_width != 1
            or md.is_cross
            or md.enable_helix
            or md.use_spec_decoding
            or getattr(md.kv_cache_params, "num_extra_kv_tokens", 1)
            or md.max_context_q_len_override is not None
            or manager.tokens_per_block not in (8, 16, 32, 64)
            or md.kv_lens_cuda_runtime.data_ptr() != md.kv_lens_cuda.data_ptr()
            or q.dim() != 2
            or q.dtype != torch.bfloat16
            or q.shape[0] < batch
            or q.shape[1] != (heads + 2 * kv_heads) * dim
            or q.stride(1) != 1
            or (output is not None and not output[:batch].is_contiguous())
            or attention._use_quantize_output()
        ):
            return None
        choice = splits_for(batch, kv_heads)
        if choice is None:
            return None
        splits, reduction = choice
        view = self._kv_view(attention, manager)
        if not view:
            return None
        local, pool, halves, k_view, v_view = view
        window = manager.max_attention_window_vec[local]
        if (
            window is not None and window < md.max_seq_len
        ) or pool >= md.kv_cache_block_offsets.shape[0]:
            return None
        capturing = torch.cuda.is_current_stream_capturing()
        if self.kv_scale is None:
            if capturing:
                return None
            self.kv_scale = float(attention.attn.kv_scale_quant_orig.reshape(-1)[0])
        plans = md.fmha_plan_caches.setdefault(PLAN_CACHE, {})
        key = (
            batch,
            pool,
            md.kv_cache_block_offsets.data_ptr(),
            md.kv_lens_cuda.data_ptr(),
            splits,
            reduction,
        )
        plan = plans.get(key)
        if plan is None:
            if capturing:
                logger.warning_once(
                    f"{TAG} dep8 global_decode_splitkv: first use of a batch size inside a CUDA-graph "
                    "capture; running the built-in attention there",
                    key="musespark_open.dep8.global_decode_splitkv.capture",
                )
                return None
            plan = make_plan(
                md.kv_cache_block_offsets[pool],
                md.kv_lens_cuda,
                batch,
                splits,
                reduction,
                heads,
                kv_heads,
                dim,
                manager.tokens_per_block,
            )
            if (
                plan.seq_lens.data_ptr() != md.kv_lens_cuda.data_ptr()
                or plan.page_table.data_ptr() != md.kv_cache_block_offsets[pool].data_ptr()
            ):
                raise RuntimeError(f"{TAG} dep8 global_decode_splitkv: a plan copied its inputs")
            plans[key] = plan
            logger.info_once(
                f"{TAG} dep8 global_decode_splitkv in use: layer {attention.layer_idx}, batch {batch}, "
                f"kv_splits {splits}, reduction {reduction}, kv_scale {self.kv_scale}",
                key="musespark_open.dep8.global_decode_splitkv.first_use",
            )
        kv_scale = self.kv_scale
        q_fp8 = torch.empty((batch, heads, dim), dtype=torch.float8_e4m3fn, device=q.device)
        out = output[:batch] if output is not None else q.new_empty((batch, heads * dim))
        self.append_op(
            q[:batch],
            halves,
            plan.block_offsets,
            plan.seq_lens,
            q_fp8,
            out,
            attention.attn.kv_scale_orig_quant,
            heads,
            kv_heads,
            dim,
            manager.tokens_per_block,
            kv_scale != 1.0,
            plan.reduction == "atomic",
        )
        self.decode_op(
            plan,
            q_fp8,
            k_view,
            v_view,
            out,
            self.sm_scale * kv_scale * kv_scale,
            kv_scale,
            self.enable_pdl,
        )
        self.calls += 1
        return out

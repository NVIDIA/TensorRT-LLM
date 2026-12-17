# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DEP_DRAFT_BOOKKEEP: the in-tree DSpark worker's integer bookkeeping at the drafter start on this target as the
family's one-launch forms the TP targets already run (all bitwise: integer lines, or the same bf16 rounding).

* CTXLEN_FUSE: ``prepare_1st_drafter_inputs``' stored-context length refresh (9 launches) as
  ``minimax_m31_ctx_len_refresh`` (``ops/spec_bookkeep.make_ctx_len_refresh``).
* FORCEVEC_CUDA: the fractional forced acceptance (``TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS``, the benchmark
  knob; ~11 launches) as ``minimax_m31_force_vec`` (``ForceVecCudaMixin``, mixed into the worker's class here). Inert
  without a fractional forced count.
* DEP_INT32_ACCEPT: the fused context store / advance take the int32 accept counts as they arrive (no int64 copy;
  ``DFlashWorker.enable_int32_accept_counts``), when both fused ops are installed.
* DEP_KNORM_FOLD: the fused context store also runs the k_norm weight multiply (``dspark_ctx_store.fold_k_norm_weight``;
  one elementwise launch fewer), when the fused store is installed.

* DEP_OWN_NOISE: the noise block the fused drafter inputs write each step (a fresh tensor only the drafter forward
  reads) starts the drafter's layer-0 residual stream instead of a copy of it
  (``DFlashWorker.enable_owned_noise_block``; one [requests, K, hidden] device copy fewer per step). Layer 0 reads the
  block only through its input norm, before the residual's first write, so every value read is the copy's.

* DEP_KNORM_STORE: the fused context store also runs the K contiguous copy + k_norm (F.rms_norm) in its launch
  (``dspark_ctx_store.fold_k_norm_in_store``; two launches fewer), when the fused store is installed and the build's
  op takes it.
* KV_REWIND_APPLY: ``_apply_kv_rewind_after_draft``'s deferred KV-length rewind (``-=`` then ``clamp_``) as one
  ``minimax_m31_kv_rewind_apply`` launch (``ops/spec_bookkeep.make_kv_rewind_apply``), when the build has the op.
* DEP_RNG_PAIR: the verify acceptance's and the draft block's Philox offsets of a step (``_rng_state_per_request`` at
  the accept slot and at the first draft slot, one int64 add each) as one broadcast add at the accept call, the draft
  row kept for the draft block of the same forward (``RngPairMixin``). Integer adds of the same operands: bitwise.

* DEP_PROLOGUE_ONE: the drafter start's KV-length rewind, stored-context length refresh (CTXLEN_FUSE) and
  generation sequence-length fill as part of the drafter-inputs launch
  (``dspark_drafter_inputs.drafter_inputs_bookkeep``): three launches fewer on the step's serial chain
  (``PrologueOneMixin``). Each request computes the length its slot ends with under the refresh's last-writer rule,
  so every value written and read is the one the separate launches give; nothing between the deferred launches and
  the fused one reads what they write. Any operand it does not take runs the deferred launches as before.
* DEP_ADV_IDX: the drafter forward's index prelude (``minimax_m31_dspark_indices``) as part of the ADV_ONE
  context advance + read-view launch (``dspark_ctx_advance.advance_one_with_indices``): one launch fewer on the
  step's serial chain. The advance's first CTA of each request writes the prelude's entries from the context length it
  stores and the request's row; the forward takes them when its operands are the advance's own (same tensors), else
  launches the prelude as before. Nothing between the two launches writes what the prelude reads. (Its
  CUDA-graph replay with changed inputs is bitwise the two launches).

Every item keeps the stock lines for operands its op does not take.
"""

from __future__ import annotations

from typing import Dict

import torch

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.dspark.dspark_ctx_store import (
    fold_k_norm_in_store,
    fold_k_norm_weight,
)

from ..ops import spec_bookkeep as _spec_bk

ITEMS = (
    "CTXLEN_FUSE",
    "FORCEVEC_CUDA",
    "DEP_INT32_ACCEPT",
    "DEP_KNORM_FOLD",
    "DEP_OWN_NOISE",
    "DEP_KNORM_STORE",
    "KV_REWIND_APPLY",
    "DEP_RNG_PAIR",
    "DEP_PROLOGUE_ONE",
    "DEP_ADV_IDX",
)

# Per worker class: its ForceVecCudaMixin subclass.
_FORCE_CLASSES: dict = {}
# Per worker class: its RngPairMixin subclass.
_RNG_PAIR_CLASSES: dict = {}
# Per (device, accept slot, draft slot): the int64 [[accept * SPAN], [draft * SPAN]] column, built outside capture.
_SLOT_COLUMNS: dict = {}
# Per worker class: its PrologueOneMixin subclass.
_PROLOGUE_CLASSES: dict = {}


class RngPairMixin:
    """DEP_RNG_PAIR: at the verify acceptance's ``_rng_state_per_request`` call (one row per request, the accept slot),
    ``request_offsets[start:end] + [[accept * SPAN], [draft * SPAN]]`` in one launch; row 0 is the accept call's
    offsets and row 1 is kept for the draft block's call of the same forward (same rows, the first draft slot), which
    then launches nothing. Every value is the stock ``request_offsets[start:end] + slot * SPAN`` (an int64 add of the
    same operands); the seeds are the stock slice. Any other call, or a draft call without a kept row of this forward,
    runs the stock expansion."""

    _rngpair_kept = (
        None  # (spec_metadata, start, end, draft slot, offsets row) from this forward's accept call
    )
    _rngpair_logged = False

    def _forward_impl(self, *args, **kwargs):
        self._rngpair_kept = None
        try:
            return super()._forward_impl(*args, **kwargs)
        finally:
            self._rngpair_kept = None

    def _rng_state_per_request(self, spec_metadata, start=0, end=None, repeat=1, *, slot):
        if repeat == 1:
            state = self._rngpair_state(spec_metadata, start, end, slot)
            if state is not None:
                return state
        return super()._rng_state_per_request(spec_metadata, start, end, repeat, slot=slot)

    def _rngpair_state(self, spec_metadata, start, end, slot):
        kept = self._rngpair_kept
        if kept is not None:
            self._rngpair_kept = None
            if kept[0] is spec_metadata and kept[1] == start and kept[2] == end and kept[3] == slot:
                return spec_metadata.request_seeds[start:end], kept[4]
        accept = getattr(spec_metadata, "rng_accept_slot", None)
        offsets = getattr(spec_metadata, "request_offsets", None)
        if accept is None or slot != accept or not isinstance(offsets, torch.Tensor):
            return None
        if offsets.dtype != torch.int64 or offsets.dim() != 1:
            return None
        from tensorrt_llm._torch.speculative.interface import _RNG_SLOT_SPAN

        draft = spec_metadata.rng_draft_slot(0)
        key = (offsets.device, accept, draft)
        column = _SLOT_COLUMNS.get(key)
        if column is None:
            if torch.cuda.is_current_stream_capturing():
                return None
            column = torch.tensor(
                [[accept * _RNG_SLOT_SPAN], [draft * _RNG_SLOT_SPAN]],
                dtype=torch.int64,
                device=offsets.device,
            )
            _SLOT_COLUMNS[key] = column
        both = torch.add(offsets[start:end].unsqueeze(0), column)
        self._rngpair_kept = (spec_metadata, start, end, draft, both[1])
        if not self._rngpair_logged:
            self._rngpair_logged = True
            from tensorrt_llm.logger import logger

            logger.info(
                "[M3.1 DEP] DEP_RNG_PAIR taken: accept + draft Philox offsets in one add "
                f"({'captured' if torch.cuda.is_current_stream_capturing() else 'eager'})"
            )
        return spec_metadata.request_seeds[start:end], both[0]


def _host_only_spec_update(attn_metadata) -> bool:
    """Whether ``attn_metadata.update_for_spec_dec()`` launches nothing (only host-side invalidation), so a KV-length
    rewind deferred past it is read by nothing before it lands."""
    from tensorrt_llm._torch.attention.backends.interface import AttentionMetadata
    from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttentionMetadata

    fn = getattr(type(attn_metadata), "update_for_spec_dec", None)
    if fn is AttentionMetadata.update_for_spec_dec:
        return True
    return (
        fn is TrtllmAttentionMetadata.update_for_spec_dec
        and getattr(attn_metadata, "fp4_mla_state", None) is None
    )


class _DeferredRewind:
    """The KV-length rewind hook, deferring its launch to the drafter-inputs launch of the same step when the worker
    opened the
    window (no context rows, a host-only metadata update); the amount handed back is the view the launch fills."""

    def __init__(self, worker, inner):
        self.worker = worker
        self.inner = inner

    def __call__(self, num_accepted, kv_lens, nc: int, bs: int):
        from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.dspark import (
            strict_accept as _sa,
        )

        w = self.worker
        n = bs - nc
        buf = getattr(self.inner, "buf", None)
        if (
            w._p1_kv_window
            and nc == 0
            and buf is not None
            and _sa.supports_kv_rewind(num_accepted, kv_lens, buf, nc, n)
            and _sa.is_compiled_kv_rewind(num_accepted, kv_lens)
        ):
            w._p1_kv = (num_accepted, kv_lens, n)
            return buf[:n]
        return self.inner(num_accepted, kv_lens, nc, bs)

    def launch(self, pending) -> None:
        num_accepted, kv_lens, n = pending
        if self.inner(num_accepted, kv_lens, 0, n) is None:
            raise RuntimeError("DEP_PROLOGUE_ONE: the deferred KV-length rewind was declined")


class _DeferredRefresh:
    """The CTXLEN_FUSE hook, deferring its launch to the drafter-inputs launch right after it (inside the worker's
    prepare_1st_drafter_inputs call) for the operands the one-launch refresh takes."""

    def __init__(self, worker, inner):
        self.worker = worker
        self.inner = inner

    def __call__(
        self,
        ctx_len,
        ctx_stored,
        slots,
        position_ids,
        num_ctx_tokens,
        tokens_per_req,
        max_ctx,
        num_gens,
    ) -> bool:
        args = (
            ctx_len,
            ctx_stored,
            slots,
            position_ids,
            num_ctx_tokens,
            tokens_per_req,
            max_ctx,
            num_gens,
        )
        if self.worker._p1_open and _spec_bk.ctx_len_refresh_takes(
            ctx_len, ctx_stored, slots, position_ids, num_ctx_tokens, tokens_per_req, num_gens
        ):
            self.worker._p1_ref = args
            return True
        return self.inner(*args)

    def launch(self, pending) -> None:
        if not self.inner(*pending):
            raise RuntimeError("DEP_PROLOGUE_ONE: the deferred context-length refresh was declined")


class _FusedInputs:
    """The drafter-inputs hook: with a deferred refresh, the inputs + refresh (+ the deferred rewind, + the generation
    sequence lengths) in one launch; otherwise, or for operands it does not take, the deferred launches in order and
    then the inner hook."""

    def __init__(self, worker, inner):
        self.worker = worker
        self.inner = inner

    def __call__(
        self,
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
        out = self._fused(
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
        )
        if out is not None:
            return out
        self.worker._p1_flush()
        return self.inner(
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
        )

    def _fused(
        self,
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
        from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.dspark import (
            dspark_drafter_inputs as _dsi,
        )
        from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.dspark import (
            dspark_glue_install as _dsg,
        )

        w = self.worker
        ref = w._p1_ref
        if ref is None:
            return None
        r_ctx, r_stored, r_slots, r_pos, r_nct, r_tpr, r_max, r_n = ref
        n = num_accepted.shape[0]
        if not (r_ctx is ctx_len and r_slots is slots and int(r_n) == n):
            return None
        rows = _dsg.replicated_embedding_rows(embed_tokens, mask_token_id, trained_mask_embedding)
        if rows is None:
            return None
        kv = w._p1_kv
        kv_lens = rewind = None
        if kv is not None:
            k_acc, k_lens, k_n = kv
            if not (
                k_n == n
                and k_acc.dtype == num_accepted.dtype
                and k_acc.data_ptr() == num_accepted.data_ptr()
            ):
                return None
            kv_lens, rewind = k_lens, w._p1_rewind_hook.inner.buf
        attn = w._p1_attn
        seq = getattr(attn, "_seq_lens_cuda", None) if attn is not None else None
        seq_ok = (
            isinstance(seq, torch.Tensor)
            and int(getattr(attn, "num_contexts", -1)) == 0
            and seq.dim() == 1
            and seq.numel() >= n
        )
        out = _dsi.drafter_inputs_bookkeep(
            accepted,
            num_accepted,
            slots,
            ctx_len,
            max_ctx,
            rows[0],
            rows[1],
            block_size,
            tokens_per_request,
            r_stored,
            r_pos,
            r_nct,
            r_tpr,
            r_max,
            kv_lens=kv_lens,
            rewind=rewind,
            seq_lens=seq if seq_ok else None,
            seq_value=int(r_tpr),
        )
        if out is None:
            return None
        w._p1_ref = None
        w._p1_kv = None
        w._p1_seq = (seq, n, int(r_tpr)) if seq_ok else None
        if not w._p1_logged:
            w._p1_logged = True
            from tensorrt_llm.logger import logger

            logger.info(
                "[M31 DEP] DEP_PROLOGUE_ONE taken: KV-length rewind "
                f"{'in' if kv is not None else 'not deferred'}, context-length refresh in, sequence-length fill "
                f"{'in' if seq_ok else 'stock'}: one drafter-inputs launch ({n} requests, "
                f"{'captured' if torch.cuda.is_current_stream_capturing() else 'eager'})"
            )
        return out


class PrologueOneMixin:
    """DEP_PROLOGUE_ONE (see the module docstring). The rewind is deferred from ``_prepare_kv_for_draft_forward`` (no
    context rows, a host-only metadata update between) and the refresh from inside ``prepare_1st_drafter_inputs``;
    the drafter-inputs hook runs them in its launch or, declining, launches them first. Anything still deferred when
    ``prepare_1st_drafter_inputs`` returns is launched then (nothing in it reads the KV lengths)."""

    _p1_kv_window = False
    _p1_open = False
    _p1_kv = None  # (num_accepted, kv_lens, n): the deferred rewind
    _p1_ref = None  # the deferred refresh's arguments
    _p1_attn = None
    _p1_seq = None  # (seq_lens tensor, n, value) the fused launch stored
    _p1_logged = False
    _p1_rewind_hook = None
    _p1_refresh_hook = None

    def _p1_flush(self) -> None:
        kv, ref = self._p1_kv, self._p1_ref
        self._p1_kv = None
        self._p1_ref = None
        if kv is not None:
            self._p1_rewind_hook.launch(kv)
        if ref is not None:
            self._p1_refresh_hook.launch(ref)

    def _prepare_kv_for_draft_forward(
        self, attn_metadata, num_accepted_tokens, num_contexts, batch_size
    ):
        self._p1_flush()
        self._p1_kv_window = (
            int(num_contexts) == 0
            and isinstance(getattr(self, "_fused_kv_rewind", None), _DeferredRewind)
            and _host_only_spec_update(attn_metadata)
        )
        try:
            return super()._prepare_kv_for_draft_forward(
                attn_metadata, num_accepted_tokens, num_contexts, batch_size
            )
        finally:
            self._p1_kv_window = False

    def prepare_1st_drafter_inputs(self, *args, **kwargs):
        self._p1_attn = kwargs.get("attn_metadata")
        self._p1_open = True
        self._p1_seq = None
        try:
            return super().prepare_1st_drafter_inputs(*args, **kwargs)
        finally:
            self._p1_open = False
            self._p1_attn = None
            self._p1_seq = None
            self._p1_flush()

    def _gen_seq_lens_stored(self, attn_metadata, num_contexts, num_gens, tokens_per_req) -> bool:
        seq = self._p1_seq
        self._p1_seq = None
        if (
            seq is not None
            and seq[0] is getattr(attn_metadata, "_seq_lens_cuda", None)
            and int(num_contexts) == 0
            and seq[1] == int(num_gens)
            and seq[2] == int(tokens_per_req)
        ):
            return True
        return super()._gen_seq_lens_stored(attn_metadata, num_contexts, num_gens, tokens_per_req)


def _with_prologue_one(worker) -> bool:
    """Give ``worker`` the PrologueOneMixin (a subclass of its class) and wrap its three hooks; False (nothing
    changed) unless the worker has the KV-length rewind (its CuTe op), the one-launch refresh, the replicated-embedding
    inputs hook and the build has the fused op."""
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.dspark import (
        dspark_drafter_inputs as _dsi,
    )
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.dspark import (
        dspark_glue_install as _dsg,
    )

    cls = type(worker)
    rewind = getattr(worker, "_fused_kv_rewind", None)
    refresh = getattr(worker, "_fused_ctx_len_refresh", None)
    inputs = getattr(worker, "_fused_drafter_inputs", None)
    if (
        _dsi.bookkeep_op() is None
        or not isinstance(rewind, _dsg.KvRewind)
        or refresh is None
        or inputs is not _dsg.replicated_embedding_inputs
        or not hasattr(cls, "_gen_seq_lens_stored")
        or not hasattr(cls, "prepare_1st_drafter_inputs")
        or not hasattr(cls, "_prepare_kv_for_draft_forward")
    ):
        return False
    if not issubclass(cls, PrologueOneMixin):
        sub = _PROLOGUE_CLASSES.get(cls)
        if sub is None:
            sub = type(f"DepP1{cls.__name__}", (PrologueOneMixin, cls), {})
            _PROLOGUE_CLASSES[cls] = sub
        worker.__class__ = sub
    worker._p1_rewind_hook = _DeferredRewind(worker, rewind)
    worker._p1_refresh_hook = _DeferredRefresh(worker, refresh)
    worker._fused_kv_rewind = worker._p1_rewind_hook
    worker._fused_ctx_len_refresh = worker._p1_refresh_hook
    worker._fused_drafter_inputs = _FusedInputs(worker, inputs)
    return True


def _same_tensor(a, b) -> bool:
    """Whether ``a`` and ``b`` view the same elements (storage, dtype, shape, strides)."""
    return (
        isinstance(a, torch.Tensor)
        and isinstance(b, torch.Tensor)
        and a.device == b.device
        and a.dtype == b.dtype
        and a.shape == b.shape
        and a.stride() == b.stride()
        and a.data_ptr() == b.data_ptr()
    )


class _KeepQueryPositions:
    """The drafter-inputs hook, keeping this step's query positions (its second output) for the advance hook."""

    def __init__(self, worker, inner):
        self.worker = worker
        self.inner = inner

    def __call__(self, *args, **kwargs):
        out = self.inner(*args, **kwargs)
        self.worker._ai_qpos = out[1] if out is not None else None
        return out


class _AdvanceWithIndices:
    """The context-advance hook: the ADV_ONE launch that also writes the index prelude for this step's query positions
    (kept
    with its operands for the index-prelude hook), else the inner hook."""

    def __init__(self, worker, inner):
        self.worker = worker
        self.inner = inner

    def __call__(
        self,
        slots,
        rows,
        num_accepted,
        ctx_len,
        max_ctx,
        dummy_slot,
        block_counts,
        base_pages,
        tables,
        tables_read,
        page_size,
        block_size,
    ):
        from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.dspark import (
            dspark_ctx_advance as _adv,
        )

        w = self.worker
        w._ai_kept = None
        qpos = w._ai_qpos
        w._ai_qpos = None
        if isinstance(qpos, torch.Tensor):
            got = _adv.advance_one_with_indices(
                slots,
                rows,
                num_accepted,
                ctx_len,
                max_ctx,
                dummy_slot,
                block_counts,
                base_pages,
                tables,
                tables_read,
                page_size,
                block_size,
                qpos,
            )
            if got is not None:
                out, idx = got
                w._ai_kept = (out, rows, qpos, int(tables_read.shape[1]), int(page_size), idx)
                return out
        return self.inner(
            slots,
            rows,
            num_accepted,
            ctx_len,
            max_ctx,
            dummy_slot,
            block_counts,
            base_pages,
            tables,
            tables_read,
            page_size,
            block_size,
        )


class _KeptIndices:
    """The index-prelude hook: the prelude the advance launch wrote when the forward's operands are that launch's own
    (the
    same tensors and sizes), else the inner hook."""

    def __init__(self, worker, inner):
        self.worker = worker
        self.inner = inner

    def __call__(self, num_ctx, batch_idx, query_positions, block_size, pages_per_slot, page_size):
        w = self.worker
        kept = w._ai_kept
        w._ai_kept = None
        if kept is not None:
            out, rows, qpos, width, page, idx = kept
            if (
                _same_tensor(num_ctx, out)
                and _same_tensor(batch_idx, rows)
                and _same_tensor(query_positions, qpos)
                and int(block_size) == int(qpos.shape[1])
                and int(pages_per_slot) == width
                and int(page_size) == page
            ):
                mode = "captured" if torch.cuda.is_current_stream_capturing() else "eager"
                if mode not in w._ai_logged:  # once per process for each of eager and captured
                    w._ai_logged.add(mode)
                    from tensorrt_llm.logger import logger

                    logger.info(
                        "[M31 DEP] DEP_ADV_IDX taken: drafter index prelude in the ctx advance + read-view launch "
                        f"({out.shape[0]} requests, {mode})"
                    )
                return idx
        return self.inner(
            num_ctx, batch_idx, query_positions, block_size, pages_per_slot, page_size
        )


def _with_adv_idx(worker, draft_model) -> bool:
    """Wrap the worker's drafter-inputs and context-advance hooks and the draft model's index-prelude hook for
    DEP_ADV_IDX; False (nothing changed) unless the advance hook is the ADV_ONE layout, the prelude hook is the C++
    forward_indices, the inputs hook is installed and the build has the op."""
    import functools

    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.dspark import (
        dspark_ctx_advance as _adv,
    )
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.dspark import (
        dspark_forward_indices as _fwi,
    )

    adv = getattr(worker, "_fused_ctx_advance", None)
    inputs = getattr(worker, "_fused_drafter_inputs", None)
    fwd = getattr(draft_model, "_dflash_fused_indices", None)
    if (
        _adv.advance_one_idx_op() is None
        or not isinstance(adv, functools.partial)
        or adv.func is not _adv.advance_ctx_and_read_view
        or adv.args
        or adv.keywords != {"parallel": True, "one_launch": True}
        or inputs is None
        or fwd is not _fwi.forward_indices
    ):
        return False
    worker._ai_qpos = None
    worker._ai_kept = None
    worker._ai_logged = set()
    worker._fused_drafter_inputs = _KeepQueryPositions(worker, inputs)
    worker._fused_ctx_advance = _AdvanceWithIndices(worker, adv)
    draft_model._dflash_fused_indices = _KeptIndices(worker, fwd)
    return True


def _with_rng_pair(worker) -> bool:
    """Give ``worker`` the RngPairMixin override (a subclass of its class); False where its class already overrides
    the per-request RNG state some other way (a TAILBK worker)."""
    cls = type(worker)
    if issubclass(cls, RngPairMixin):
        return True
    if not hasattr(cls, "_rng_state_per_request") or not hasattr(cls, "_forward_impl"):
        return False
    if any("_tailbk_rng_window" in vars(k) for k in cls.__mro__):
        return False
    sub = _RNG_PAIR_CLASSES.get(cls)
    if sub is None:
        sub = type(f"DepRng{cls.__name__}", (RngPairMixin, cls), {})
        _RNG_PAIR_CLASSES[cls] = sub
    worker.__class__ = sub
    return True


def _with_force_vec(worker) -> bool:
    """Give ``worker`` the ForceVecCudaMixin override (a subclass of its class); False where its class already has
    another forced-acceptance override."""
    cls = type(worker)
    if issubclass(cls, _spec_bk.ForceVecCudaMixin):
        return True
    if not hasattr(cls, "_apply_force_accepted_tokens") or not hasattr(
        cls, "_ensure_force_accept_rng_state"
    ):
        return False
    sub = _FORCE_CLASSES.get(cls)
    if sub is None:
        sub = type(f"Dep{cls.__name__}", (_spec_bk.ForceVecCudaMixin, cls), {})
        _FORCE_CLASSES[cls] = sub
    worker.__class__ = sub
    return True


def _fractional(force) -> bool:
    try:
        force = float(force)
    except (TypeError, ValueError):
        return False
    return force - int(force) > 0.0


def install(worker, rank: int, device, draft_model=None) -> Dict[str, bool]:
    """Arm the items on the DSpark ``worker`` (after the DSpark glue install; ``draft_model``, the worker's draft
    model, for the items that also wrap its hooks); returns {item: engaged}."""
    state = {item: False for item in ITEMS}
    if worker is None or not hasattr(worker, "enable_fused_ctx_len_refresh"):
        return state
    pdl = get_env_enable_pdl()
    if _spec_bk.available():
        state["CTXLEN_FUSE"] = worker.enable_fused_ctx_len_refresh(
            _spec_bk.make_ctx_len_refresh("dep", rank, pdl)
        )
    if (
        device is not None
        and _fractional(getattr(worker, "force_num_accepted_tokens", 0.0))
        and _with_force_vec(worker)
    ):
        state["FORCEVEC_CUDA"] = worker.arm_force_vec_cuda(device, True, "dep")
    if hasattr(worker, "enable_int32_accept_counts"):
        state["DEP_INT32_ACCEPT"] = worker.enable_int32_accept_counts(
            "[M3.1 DEP] DEP_INT32_ACCEPT taken:"
        )
    if getattr(worker, "_fused_ctx_store", None) is not None:
        state["DEP_KNORM_FOLD"] = fold_k_norm_weight(True)
        state["DEP_KNORM_STORE"] = fold_k_norm_in_store(True)
    if getattr(worker, "_fused_drafter_inputs", None) is not None and hasattr(
        worker, "enable_owned_noise_block"
    ):
        state["DEP_OWN_NOISE"] = worker.enable_owned_noise_block(True)
    if hasattr(worker, "enable_kv_rewind_apply"):
        state["KV_REWIND_APPLY"] = worker.enable_kv_rewind_apply(
            _spec_bk.make_kv_rewind_apply("dep", rank, pdl)
        )
    state["DEP_RNG_PAIR"] = _with_rng_pair(worker)
    if state["CTXLEN_FUSE"]:
        state["DEP_PROLOGUE_ONE"] = _with_prologue_one(worker)
    if draft_model is not None:
        state["DEP_ADV_IDX"] = _with_adv_idx(worker, draft_model)
    return state


def engagement(state: Dict[str, bool]) -> str:
    """The install line's state."""
    if not state:
        return "not installed"
    return ", ".join(f"{item} {'on' if on else 'off'}" for item, on in state.items())

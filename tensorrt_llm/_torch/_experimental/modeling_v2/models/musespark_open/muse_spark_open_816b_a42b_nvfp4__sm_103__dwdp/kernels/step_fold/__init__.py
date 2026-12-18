# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Gen levers ``path_walk_tail`` and ``verify_fold``: the DFlash step's bookkeeping folded into two launches.

``path_walk_tail``: the step's tail in one launch (the sm103 TEP target's ``ops/spec/draft_path_walk_tail``, called
unchanged).

Served chain (``speculative/dflash.py`` ``DFlashWorker._forward_impl``, a generation-only verify step with a DFlash 2
drafter and greedy drafting; one traced rank: 178 us and 36 launches of the step's main stream, all on the
critical path): ``_apply_dflash2_selector`` -> ``select_candidate_path`` -- the selector's gate projection, the codebook
gathers, the bilinear einsum and the unary add (``dflash2_score_edges``), the walk (``dflash2_walk_candidate_paths``: a
gather, a copy and an argmax per position), ``fill_(-inf)`` of the ``[B, K, vocab]`` FP32 block logits and the
``scatter_`` of each position's realized scores -- then ``sample_draft_tokens`` (``torch.argmax`` over the vocabulary,
``.type(int32)``), ``_apply_kv_rewind_after_draft`` (``kv_lens_cuda[:B] -= rewind``, ``clamp_(min=0)``) and
``_prepare_next_new_tokens`` (each request's last accepted token, then its drafts).

With the lever the gate projection, the gathers and the einsum are the built-in statements (the same calls on the same
tensors: the same bits), and ``draft_path_walk_tail`` (one program per request) adds the unary term with the same
single FP32 add, walks with torch's argmax rule over the candidates, takes each position's draft token as the argmax the
vocabulary-wide row would give (the best candidate; ties and NaN to the lowest vocabulary id; 0 for an all -inf row:
torch's ``ArgMaxOps``), writes the next input tokens and rewinds the request's KV length. Bitwise the built-in draft
tokens, next input tokens and ``kv_lens_cuda``; the ``[B, K, vocab]`` tensor is not written (nothing reads it after the
argmax). ``_apply_dflash2_selector`` returns a stand-in of the block logits' shape that carries the tokens, which this
worker's ``sample_draft_tokens`` hands back; ``_apply_kv_rewind_after_draft`` and ``_prepare_next_new_tokens`` take
what the walk wrote.

Scope (anything else runs the built-in methods): a step of ``_forward_impl`` outside the eager CUDA-graph warmup, with
no context row and ``num_seqs`` requests, non-ragged verification, greedy drafting (``wants_advanced_draft_sampling``
False: the only branch that calls ``_apply_dflash2_selector``), no ``d2t``, the built-in DFlash 2 selector
(``DFlash2CandidateSelector.forward``, ``select_candidate_path``, ``dflash2_score_edges``,
``dflash2_walk_candidate_paths``), a power-of-two top-k, FP32 block logits, and this step's accepted tokens and counts
(int32, recorded from ``sample_and_accept_draft_tokens``). The rewind is folded exactly when the built-in
``_apply_kv_rewind_after_draft`` would apply this step's rewind (``_prepare_kv_for_draft_forward`` set it for rows
``[0, B)``); a step whose rewind state is anything else runs the built-in tail.

The walk kernel is built at install (both rewind variants), never inside a CUDA-graph capture; a capture that would
have to build it runs the built-in methods (logged once).

``verify_fold``: the acceptance and the step's integer bookkeeping in one launch (``ops/spec/verify_fold``: the
TEP target's ``dflash_verify_fold`` design and reference, every request in one vectorized program). Served chain
(one traced rank): after the target sampler, ~45 launches on the sampling branch (strict acceptance, the forced
override's counter / pool draw, the ``_seq_lens_cuda`` clone, the rewind and ``kv_lens_cuda += 1``, and
``prepare_1st_drafter_inputs``' arange, bonus gather, context lengths, query / context positions, offsets, the embedding
ids) while the context hoist's branch waits at the join, and ~12 more on the main stream after the join (the store's
physical columns, write mask, slot rows and in-place window offsets). With the lever
``_sample_and_accept_draft_tokens_base`` runs the built-in sampler and then the fold;
``_prepare_attn_metadata_for_dflash``, ``_prepare_kv_for_draft_forward`` and ``prepare_1st_drafter_inputs`` take the
fold's outputs (``FOLD_CONSUMERS``; the store's tensor work -- the context hoist's join, the masked K / V scatter into
the arena (``_store_step_context``'s statements), then the built-in ``_commit_context``: the length update, the dummy
slot emptied, the window settled (``_settle_context``) and the drafter's lengths -- stays the built-in statements in the
built-in order). Every tensor the built-in writes is written with the same bits (graph inputs of the next step --
``kv_lens_cuda``, the forced-acceptance counter -- in place, at the same addresses). Scope (else the built-in methods):
a step outside the eager CUDA-graph warmup with no context rows, 1..64 requests, K <= 63, non-ragged verification, the
dense (VANILLA, unpaged, no per-request block table) drafter arena, the built-in ``prepare_for_spec_dec``, and a built
fold kernel. The kernel is built at the first eager call of the target sampler (the CUDA-graph runner's warmup), never
inside a capture. Once the fold ran in a step it has applied ``kv_lens_cuda += 1`` and owes the rewind, so each consumer
refuses (``FoldStateError``) a call that is not this step's, and ``_forward_impl`` refuses a step whose fold a consumer
did not take.

Dummy-slot handling (dflash.py): the built-in step empties the dummy slot (length, window base and, in place, window
offset) after every length update (``_advance_ctx_len`` / ``_empty_dummy_slot``), so every step starts with the dummy
slot at (0, 0, 0); the fold reads it as the built-in does, its written-out store calls the built-in commit, and
``store_fold``'s length kernel empties the dummy slot at the same point (between the clamp and the window advance).

Install (``install``): the DFlash worker (``llm.spec_worker``) is re-classed as ``StepFoldDFlashWorker`` composed with
its class (rank-local, no collective, idempotent; each lever's flag is turned on, never off); a worker class that
already overrides one of ``OVERRIDDEN`` is refused.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass, field
from typing import Any, Optional

import torch

from tensorrt_llm._torch.attention.backends.interface import AttentionMetadata
from tensorrt_llm._torch.models import modeling_dflash as _md
from tensorrt_llm._torch.speculative.dflash import DFlashWorker, dflash_allocated_ctx_limit
from tensorrt_llm._torch.speculative.interface import SpecWorkerBase
from tensorrt_llm.logger import logger

from ...ops.spec import store_fold as _sf
from ...ops.spec import verify_fold as _vf

#: The attribute of ``_apply_dflash2_selector``'s stand-in that carries the walk's ``[B, K]`` int32 draft tokens.
TOKENS_ATTR = "_d8_walk_tokens"

#: Worker methods this module overrides.
OVERRIDDEN = (
    "_forward_impl",
    "sample_and_accept_draft_tokens",
    "_sample_tokens_for_batch",
    "_sample_and_accept_draft_tokens_base",
    "_prepare_attn_metadata_for_dflash",
    "_prepare_kv_for_draft_forward",
    "prepare_1st_drafter_inputs",
    "_apply_dflash2_selector",
    "sample_draft_tokens",
    "_apply_kv_rewind_after_draft",
    "_prepare_next_new_tokens",
)

#: The worker methods that take a step's fold in place of their built-in work; once the fold ran, each must take it.
FOLD_CONSUMERS = (
    "_prepare_attn_metadata_for_dflash",
    "_prepare_kv_for_draft_forward",
    "prepare_1st_drafter_inputs",
)

#: The TEP target's op module (``TEP_PACKAGE`` + this), imported at install.
WALK_TAIL_MODULE = ".ops.spec.draft_path_walk_tail"


def _capturing() -> bool:
    """``torch.cuda.is_current_stream_capturing()``, False on a host without CUDA (the CPU emulation)."""
    return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


class FoldStateError(RuntimeError):
    """A step's walk has applied state a built-in method would apply again, or its stand-in reached another reader."""


@dataclass
class _Tail:
    """What ``draft_path_walk_tail`` wrote this step."""

    tokens: torch.Tensor
    next_tokens: torch.Tensor
    stand_in: torch.Tensor
    rewound: bool
    batch_indices: torch.Tensor


@dataclass
class _Step:
    """The per-forward state the overridden methods hand to each other."""

    attn_metadata: Any
    spec_metadata: Any
    warmup: bool
    draft_model: Any = None
    accepted: Optional[torch.Tensor] = None
    num_accepted: Optional[torch.Tensor] = None
    tail: Optional[_Tail] = None
    #: verify_fold: the fold's outputs, the ``_seq_lens_cuda`` it copied, the consumers that took it.
    fold: Any = None
    seq_lens_source: Optional[torch.Tensor] = None
    consumed: set = field(default_factory=set)


#: A spec-metadata stand-in for ``_fold_force_plan`` outside the warmup (the fold kernel's build).
_NON_WARMUP = type("_NonWarmup", (), {"is_cuda_graph": False})()

_FORWARD_ARGS = (
    "input_ids",
    "position_ids",
    "hidden_states",
    "logits",
    "attn_metadata",
    "spec_metadata",
    "draft_model",
)


def _forward_arg(name: str, args: tuple, kwargs: dict):
    if name in kwargs:
        return kwargs[name]
    index = _FORWARD_ARGS.index(name)
    return args[index] if index < len(args) else None


def _builtin_selector(draft_model) -> bool:
    """Whether ``draft_model``'s DFlash 2 selection is the built-in one this module reproduces."""
    selector = getattr(draft_model, "candidate_selector", None)
    return (
        selector is not None
        and type(draft_model).select_candidate_path is _md.DFlashForCausalLM.select_candidate_path
        and type(selector).forward is _md.DFlash2CandidateSelector.forward
        and not selector._forward_hooks
        and not selector._forward_pre_hooks
        and getattr(_md.dflash2_score_edges, "__module__", None) == _md.__name__
        and getattr(_md.dflash2_walk_candidate_paths, "__module__", None) == _md.__name__
    )


def selector_edges(selector, candidate_ids, block_hidden_states, anchor_token_ids) -> torch.Tensor:
    """``dflash2_score_edges``'s bilinear term, statement for statement, without the unary add.

    ``DFlash2CandidateSelector.forward``'s gate projection, then ``dflash2_score_edges``' codebook gathers and einsum
    (the built-in adds ``unary_logits.float()[:, :, None]`` to this tensor; the walk kernel makes that same FP32 add).
    """
    gate = selector.hidden_projection(
        block_hidden_states.to(selector.hidden_projection.weight.dtype)
    )
    top_k = candidate_ids.shape[-1]
    successors = selector.successor_codebook[candidate_ids].float()
    predecessor_ids = torch.cat(
        (anchor_token_ids[:, None, None].expand(-1, 1, top_k), candidate_ids[:, :-1]), dim=1
    )
    predecessors = selector.predecessor_codebook[predecessor_ids].float()
    return torch.einsum("blpr,blcr->blpc", predecessors * gate.float()[:, :, None], successors)


class StepFoldDFlashWorker(DFlashWorker):
    """The DFlash worker with the step's tail folded into the path walk (``path_walk_tail``).

    Never constructed: ``install`` re-classes the worker as this class composed with the worker's own class.
    """

    _fold_path_walk_tail: bool = False
    _fold_verify: bool = False
    _fold_store: bool = False
    #: Whether install built the walk kernel (outside a capture); a capture before that runs the built-in tail.
    _fold_walk_built: bool = False
    #: Whether the fold kernel was built (at the first eager sampler call); a capture before that runs the built-in.
    _fold_verify_built: bool = False

    # -- per-step state ---------------------------------------------------------------------------------------------
    def _forward_impl(self, *args, **kwargs):
        spec_metadata = _forward_arg("spec_metadata", args, kwargs)
        step = _Step(
            attn_metadata=_forward_arg("attn_metadata", args, kwargs),
            spec_metadata=spec_metadata,
            warmup=bool(getattr(spec_metadata, "is_cuda_graph", False)) and not _capturing(),
            draft_model=_forward_arg("draft_model", args, kwargs),
        )
        self.__dict__["_d8_fold_step"] = step
        try:
            outputs = super()._forward_impl(*args, **kwargs)
        finally:
            self.__dict__["_d8_fold_step"] = None
        if step.fold is not None and step.consumed != set(FOLD_CONSUMERS):
            missing = ", ".join(name for name in FOLD_CONSUMERS if name not in step.consumed)
            raise FoldStateError(
                f"dep8 gen lever verify_fold: the step's fold was not taken by {missing}; the step does not follow "
                "DFlashWorker._forward_impl's order that the fold relies on"
            )
        return outputs

    def _fold_current(self) -> Optional[_Step]:
        step = self.__dict__.get("_d8_fold_step")
        return None if step is None or step.warmup else step

    def sample_and_accept_draft_tokens(self, logits, attn_metadata, spec_metadata):
        accepted, num_accepted = super().sample_and_accept_draft_tokens(
            logits, attn_metadata, spec_metadata
        )
        step = self._fold_current()
        if step is not None and attn_metadata is step.attn_metadata:
            step.accepted, step.num_accepted = accepted, num_accepted
        return accepted, num_accepted

    # -- verify_fold ------------------------------------------------------------------------------------------------
    def _fold_folded(self) -> Optional[_Step]:
        """The current step if its fold ran (``kv_lens_cuda`` bumped, rewind owed), else None."""
        step = self._fold_current()
        return None if step is None or step.fold is None else step

    @staticmethod
    def _fold_refuse(method: str, got: str) -> FoldStateError:
        return FoldStateError(
            f"dep8 gen lever verify_fold: {method} got {got} after this step's fold ran; the fold has applied "
            "kv_lens_cuda += 1 and owes the rewind, so the built-in method cannot take the step over (it would apply "
            "both again)"
        )

    def _fold_force_plan(self, runtime_draft_len: int, spec_metadata) -> tuple:
        """``_apply_force_accepted_tokens``' branches as ``(mode, base_total, max_total, frac)``."""
        rate = self.force_num_accepted_tokens
        if rate == 0.0:
            return _vf.FORCE_NONE, 0, 0, 0.0
        if spec_metadata.is_cuda_graph and not _capturing():
            return _vf.FORCE_NONE, 0, 0, 0.0  # the eager warmup: no override
        int_part = int(rate)
        frac_part = rate - int_part
        max_total = runtime_draft_len + 1
        base_total = min(int_part + 1, max_total)
        if frac_part > 0.0 and base_total < max_total:
            return _vf.FORCE_FRACTIONAL, base_total, max_total, frac_part
        return _vf.FORCE_FIXED, base_total, max_total, 0.0

    def _fold_col_max(self) -> int:
        """The store's column bound in ``_store_step_context`` (dense arena, no per-request block table): the slot's
        logical width in place, the arena's width otherwise (windowed), ``_max_ctx`` for the full-length arena."""
        if not self._ctx_keep:
            return self._max_ctx - 1
        return (self._ctx_cols if self._ctx_off is not None else self._ctx_k_buf.size(2)) - 1

    def _fold_arena_ok(self) -> bool:
        """The dense drafter arena the fold's store indices are written for."""
        return (
            getattr(self, "_ctx_buf_inited", False)
            and not self._ctx_paged
            and self._ctx_block_tables is None
            and self._ctx_k_buf is not None
            and isinstance(self._batch_to_slot, torch.Tensor)
            and self._batch_to_slot.dtype == torch.int64
            and self._batch_to_slot.is_contiguous()
            and isinstance(self._ctx_len, torch.Tensor)
            and self._ctx_len.dtype == torch.int64
            and self._ctx_len.is_contiguous()
            and all(
                t is None or (t.dtype == torch.int64 and t.is_contiguous())
                for t in (self._ctx_base, self._ctx_off)
            )
            and self._compute_block_size is not None
            and 1 <= self._compute_block_size <= 64
        )

    def _verify_fold_applies(
        self, step, logits, draft_tokens, num_contexts, batch_size, spec_metadata
    ) -> bool:
        if step is None or not self._fold_verify:
            return False
        attn_metadata = step.attn_metadata
        num_gens = batch_size - num_contexts
        seq_lens = getattr(attn_metadata, "_seq_lens_cuda", None)
        kv_lens = getattr(attn_metadata, "kv_lens_cuda", None)
        if _capturing() and not self._fold_verify_built:
            if not self.__dict__.get("_d8_fold_verify_unbuilt_logged"):
                self.__dict__["_d8_fold_verify_unbuilt_logged"] = True
                logger.warning(
                    "dep8 gen lever verify_fold: a capture before the fold kernel was built runs the "
                    "built-in acceptance"
                )
            return False
        return (
            num_contexts == 0
            and spec_metadata is step.spec_metadata
            and not spec_metadata.is_ragged_verify
            and draft_tokens.dim() == 2
            and draft_tokens.shape[0] == num_gens
            and 1 <= num_gens <= _vf.MAX_REQUESTS
            and 1 <= draft_tokens.shape[1] <= 63
            # The fold's rows per request (K + 1) are the store's: _store_step_context stores
            # gen_hs.shape[0] // num_gens = _draft_tokens_per_req rows per request.
            and draft_tokens.shape[1] + 1 == self._draft_tokens_per_req
            and draft_tokens.stride(-1) == 1
            and not draft_tokens.dtype.is_floating_point
            and logits.shape[0] == num_gens * (draft_tokens.shape[1] + 1)
            and getattr(attn_metadata, "num_contexts", None) == 0
            and getattr(attn_metadata, "num_seqs", None) == batch_size
            and type(attn_metadata).prepare_for_spec_dec is AttentionMetadata.prepare_for_spec_dec
            and self._fold_arena_ok()
            and isinstance(seq_lens, torch.Tensor)
            and seq_lens.is_contiguous()
            and (
                not hasattr(attn_metadata, "kv_lens_cuda")
                or (
                    isinstance(kv_lens, torch.Tensor)
                    and kv_lens.dtype == torch.int32
                    and kv_lens.is_contiguous()
                    and kv_lens.numel() >= num_gens
                )
            )
        )

    def _sample_tokens_for_batch(self, logits, spec_metadata, num_contexts, batch_size):
        tokens = super()._sample_tokens_for_batch(logits, spec_metadata, num_contexts, batch_size)
        if self._fold_verify and not self._fold_verify_built and not _capturing():
            self._fold_build_verify(tokens.dtype, spec_metadata)
        return tokens

    def _fold_build_verify(self, target_dtype, spec_metadata) -> None:
        """Build the fold kernel for this deployment's argument types and flags on a one-request call (dummy
        buffers: the real counter and lengths are not touched), outside any capture."""
        step = self.__dict__.get("_d8_fold_step")
        attn_metadata = None if step is None else step.attn_metadata
        if attn_metadata is None or not self._fold_arena_ok():
            return
        draft = getattr(spec_metadata, "draft_tokens", None)
        draft_dtype = torch.int if draft is None else draft.dtype
        seq_lens = getattr(attn_metadata, "_seq_lens_cuda", None)
        if not isinstance(seq_lens, torch.Tensor):
            return
        device = seq_lens.device
        k = int(spec_metadata.runtime_draft_len)
        mode, base_total, max_total, frac = self._fold_force_plan_for_build(k)
        pool = None
        if mode == _vf.FORCE_FRACTIONAL:
            self._ensure_force_accept_rng_state(
                device
            )  # the pool, as the built-in's first non-warmup call makes it
            pool = self._force_accept_rng_pool
        i64 = dict(dtype=torch.int64, device=device)
        kv = getattr(attn_metadata, "kv_lens_cuda", None)
        _vf.dep8_verify_fold(
            torch.zeros((k + 1,), dtype=target_dtype, device=device),
            torch.zeros((1, k), dtype=draft_dtype, device=device),
            mode,
            base_total,
            max_total,
            frac,
            pool,
            torch.zeros((1,), **i64) if pool is not None else None,
            torch.zeros((_vf.MAX_REQUESTS,), **i64),
            torch.zeros((8,), **i64),
            None if self._ctx_base is None else torch.zeros((8,), **i64),
            None if self._ctx_off is None else torch.zeros((8,), **i64),
            int(self._max_ctx),
            int(self._fold_col_max()),
            int(self._compute_block_size),
            int(self._fold_mask_token_id(step.draft_model)) if step.draft_model is not None else 0,
            None if kv is None else torch.zeros((_vf.MAX_REQUESTS,), dtype=kv.dtype, device=device),
            torch.zeros_like(seq_lens),
        )
        if self._fold_store and self._ctx_off is not None and self._ctx_v_buf is not None:
            # store_fold's three kernels on a one-request dummy arena of the served layout (the relocation op is
            # built by the arena's own init); the real arena is not touched.
            kb = self._ctx_k_buf
            layers, nkv, hd = int(kb.shape[1]), int(kb.shape[3]), int(kb.shape[4])
            bufs = [
                torch.zeros((2, layers, 4, nkv, hd), dtype=kb.dtype, device=device)
                for _ in range(2)
            ]
            rows = [
                torch.zeros((k + 1, layers, nkv, hd), dtype=kb.dtype, device=device)
                for _ in range(2)
            ]
            _sf.dep8_store_fold(
                rows[0], rows[1], bufs[0], bufs[1], torch.zeros((1, k + 1), dtype=torch.bool, device=device),
                torch.zeros((k + 1,), **i64), torch.zeros((k + 1,), **i64), torch.zeros((1,), **i64),
                torch.zeros((1,), **i64), torch.zeros((2,), **i64), torch.zeros((2,), **i64), torch.zeros((2,), **i64),
                int(self._max_ctx), int(self._ctx_keep), int(self._ctx_inplace.runway), lambda *a: None,
                torch.zeros_like(seq_lens), int(k + 1), dummy_slot=1,
            )  # fmt: skip
        self.__dict__["_fold_verify_built"] = True
        logger.info(
            f"dep8 gen lever verify_fold: fold kernel built (target {target_dtype}, drafts {draft_dtype}, "
            f"force mode {mode}, window base {self._ctx_base is not None}, in-place offsets "
            f"{self._ctx_off is not None})"
        )

    def _fold_force_plan_for_build(self, runtime_draft_len: int) -> tuple:
        """``_fold_force_plan`` of a non-warmup step (the build runs in the warmup, which has no override)."""
        return self._fold_force_plan(runtime_draft_len, _NON_WARMUP)

    def _fold_mask_token_id(self, draft_model) -> int:
        """``prepare_1st_drafter_inputs``' mask-token resolution, cached the same way."""
        if self._resolved_mask_token_id is None:
            if getattr(self.spec_config, "mask_token_id", None) is not None:
                self._resolved_mask_token_id = self.spec_config.mask_token_id
            elif hasattr(draft_model, "mask_token_id"):
                self._resolved_mask_token_id = draft_model.mask_token_id
            elif hasattr(draft_model.model, "mask_token_id"):
                self._resolved_mask_token_id = draft_model.model.mask_token_id
            else:
                raise ValueError(
                    "DFlash requires mask_token_id to be set. Please set it in DFlashDecodingConfig "
                    "or ensure the draft model config has 'dflash_config.mask_token_id' or 'mask_token_id'."
                )
        return self._resolved_mask_token_id

    def _sample_and_accept_draft_tokens_base(
        self, logits, draft_tokens, num_contexts, batch_size, spec_metadata
    ):
        if logits.dim() == 1:
            logits = logits.unsqueeze(0)
        step = self._fold_current()
        if not self._verify_fold_applies(
            step, logits, draft_tokens, num_contexts, batch_size, spec_metadata
        ):
            return super()._sample_and_accept_draft_tokens_base(
                logits, draft_tokens, num_contexts, batch_size, spec_metadata
            )
        attn_metadata = step.attn_metadata
        num_gens = batch_size - num_contexts
        k = draft_tokens.shape[1]
        # The built-in's sampler call, unchanged; then the fold in place of the acceptance statements.
        target_tokens = self._sample_tokens_for_batch(
            logits, spec_metadata, num_contexts, batch_size
        )
        mode, base_total, max_total, frac = self._fold_force_plan(k, spec_metadata)
        pool = counter = None
        if mode == _vf.FORCE_FRACTIONAL:
            self._ensure_force_accept_rng_state(logits.device)
            pool, counter = self._force_accept_rng_pool, self._force_accept_rng_counter
        seq_lens = attn_metadata._seq_lens_cuda
        bumps = hasattr(attn_metadata, "kv_lens_cuda")
        fold = _vf.dep8_verify_fold(
            target_tokens.reshape(-1),
            draft_tokens,
            mode,
            base_total,
            max_total,
            frac,
            pool,
            counter,
            self._batch_to_slot,
            self._ctx_len,
            self._ctx_base,
            self._ctx_off,
            int(self._max_ctx),
            int(self._fold_col_max()),
            int(self._compute_block_size),
            int(self._fold_mask_token_id(step.draft_model)),
            attn_metadata.kv_lens_cuda if bumps else None,
            seq_lens,
        )
        step.fold, step.seq_lens_source = fold, seq_lens
        if bumps:
            # kv_lens_cuda[0:g] += 1 is applied: the rewind is owed from here on (the built-in sets these with its
            # += 1), so a forward that fails before the draft still gets it from _ensure_spec_dec_state_restored.
            self._kv_rewind_amount = fold.rewind
            self._kv_rewind_nc = 0
            self._kv_rewind_bs = num_gens
            self._kv_rewind_pending = True
        if not self.__dict__.get("_d8_fold_engaged"):
            self.__dict__["_d8_fold_engaged"] = True
            logger.info(
                f"dep8 gen lever verify_fold: first folded step ({num_gens} requests, K "
                f"{k}, force mode {mode})"
            )
        return fold.accepted, fold.num_accepted

    def _prepare_attn_metadata_for_dflash(self, attn_metadata, spec_metadata):
        method = "_prepare_attn_metadata_for_dflash"
        step = self._fold_folded()
        if step is None:
            return super()._prepare_attn_metadata_for_dflash(attn_metadata, spec_metadata)
        if attn_metadata is not step.attn_metadata:
            raise self._fold_refuse(method, "another attention metadata than the step's")
        if attn_metadata._seq_lens_cuda is not step.seq_lens_source:
            raise self._fold_refuse(method, "a _seq_lens_cuda other than the one the fold copied")
        # The built-in's branch outside the warmup, prepare_for_spec_dec("_seq_lens", "_seq_lens_cuda"), with the
        # fold's copy as the clone of _seq_lens_cuda (saved in the same order: restore iterates the saved fields).
        attn_metadata.prepare_for_spec_dec("_seq_lens")
        attn_metadata._saved_tensors["_seq_lens_cuda"] = attn_metadata._seq_lens_cuda
        attn_metadata._seq_lens_cuda = step.fold.seq_lens_copy
        step.consumed.add(method)

    def _prepare_kv_for_draft_forward(
        self, attn_metadata, num_accepted_tokens, num_contexts, batch_size
    ):
        method = "_prepare_kv_for_draft_forward"
        step = self._fold_folded()
        if step is None:
            return super()._prepare_kv_for_draft_forward(
                attn_metadata, num_accepted_tokens, num_contexts, batch_size
            )
        fold = step.fold
        if attn_metadata is not step.attn_metadata:
            raise self._fold_refuse(method, "another attention metadata than the step's")
        if num_accepted_tokens is not fold.num_accepted:
            raise self._fold_refuse(method, "accepted counts other than the fold's tensor")
        if (num_contexts, batch_size) != (0, fold.accepted.shape[0]):
            raise self._fold_refuse(
                method, f"rows [{num_contexts}, {batch_size}), not [0, {fold.accepted.shape[0]})"
            )
        if hasattr(attn_metadata, "kv_lens_cuda"):
            # kv_lens_cuda[0:g] += 1 and the rewind state were applied with the fold.
            attn_metadata.update_for_spec_dec()
        step.consumed.add(method)

    def prepare_1st_drafter_inputs(
        self,
        input_ids,
        position_ids,
        hidden_states,
        accepted_tokens,
        num_accepted_tokens,
        attn_metadata,
        spec_metadata,
        draft_model,
        total_target_tokens=0,
    ):
        """The built-in method on a step whose fold ran, its integer values from the fold, every tensor statement of
        the store unchanged and in the built-in order (``speculative/dflash.py``: ``_store_step_context``'s masked
        scatter, then the built-in ``_commit_context``); otherwise the built-in."""
        method = "prepare_1st_drafter_inputs"
        step = self._fold_folded()
        if step is None:
            return super().prepare_1st_drafter_inputs(
                input_ids, position_ids, hidden_states, accepted_tokens, num_accepted_tokens, attn_metadata,
                spec_metadata, draft_model, total_target_tokens,
            )  # fmt: skip
        fold = step.fold
        if attn_metadata is not step.attn_metadata:
            raise self._fold_refuse(method, "another attention metadata than the step's")
        if accepted_tokens is not fold.accepted or num_accepted_tokens is not fold.num_accepted:
            raise self._fold_refuse(
                method, "accepted tokens / counts other than the fold's tensors"
            )
        num_contexts = attn_metadata.num_contexts
        num_gens = attn_metadata.num_seqs - num_contexts
        if num_contexts != 0 or num_gens != fold.accepted.shape[0]:
            raise self._fold_refuse(
                method, f"{num_contexts} context and {num_gens} generation rows"
            )
        step.consumed.add(method)
        self._fold_mask_token_id(draft_model)
        embed_tokens = draft_model.draft_model_full.model.embed_tokens
        total_tokens_per_req = self._draft_tokens_per_req  # K+1
        captured_hs = spec_metadata.get_hidden_states(total_target_tokens)
        has_target_features = (
            captured_hs is not None
            and hasattr(draft_model, "fc")
            and hasattr(draft_model, "hidden_norm")
        )
        block_size = self._compute_block_size
        slots = self._batch_to_slot[0:num_gens]
        gen_rows_out = fold.gen_rows
        bonus = fold.bonus
        combined_embed = embed_tokens(fold.embed_ids)
        embed_bonus = combined_embed[:num_gens]
        embed_mask = combined_embed[num_gens]
        noise_embed_2d = embed_mask.expand(num_gens, block_size, -1).clone()
        noise_embed_2d[:, 0, :] = embed_bonus
        if has_target_features:
            gen_start = attn_metadata.num_ctx_tokens
            gen_hs = captured_hs[gen_start : gen_start + num_gens * total_tokens_per_req]
            gen_hs_to_project = gen_hs.reshape(-1, gen_hs.shape[-1])
            hoisted = self._join_ctx_hoist()
            if hoisted is None:
                projected_to_store = draft_model.project_target_hidden(gen_hs_to_project)
            else:
                projected_to_store = hoisted[0]
            mask_1d = fold.write_mask.reshape(-1)
            cache_dtype = self._ctx_k_buf.dtype
            if hoisted is None:
                k_new, v_new = draft_model.precompute_context_kv(
                    projected_to_store.to(cache_dtype), fold.ctx_positions.reshape(-1)
                )
            else:
                k_new, v_new = hoisted[1], hoisted[2]
            if self._store_fold_takes(k_new, v_new, num_gens):
                # store_fold: the store, the length / window updates, the drafter's lengths and view rows and the
                # seq_lens fill in three launches around the relocation op (ops/spec/store_fold).
                stored = _sf.dep8_store_fold(
                    k_new, v_new, self._ctx_k_buf, self._ctx_v_buf, fold.write_mask, fold.slot_flat, fold.col_flat,
                    slots, fold.num_accepted_long, self._ctx_len, self._ctx_base, self._ctx_off, int(self._max_ctx),
                    int(self._ctx_keep), int(self._ctx_inplace.runway), self._ctx_inplace.relocate,
                    attn_metadata._seq_lens_cuda, int(total_tokens_per_req), dummy_slot=int(self._dummy_slot),
                )  # fmt: skip
                if not self.__dict__.get("_d8_store_engaged"):
                    self.__dict__["_d8_store_engaged"] = True
                    logger.info(
                        f"dep8 gen lever store_fold: first folded store ({num_gens} requests, "
                        f"{k_new.shape[0]} rows; in-place windowed arena: {self._ctx_k_buf.shape[1]} layers, "
                        f"keep {int(self._ctx_keep)}, region {self._ctx_region}, runway "
                        f"{int(self._ctx_inplace.runway)}, K / V planes {2 if v_new is not None else 1})"
                    )
                attn_metadata._seq_lens[0:num_gens] = total_tokens_per_req
                return self._fold_inputs(noise_embed_2d, fold, stored.num_ctx, stored.vrows, bonus)
            mask_bc = mask_1d.view(-1, 1, 1, 1).to(k_new.dtype)
            k_new.mul_(mask_bc)
            if v_new is not None:
                v_new.mul_(mask_bc)
            # VANILLA arena: the fold's slot rows and storage columns (in place: plus the window offset).
            slot_long = fold.slot_flat
            col_long = fold.col_flat
            self._ctx_k_buf[slot_long, :, col_long] = k_new
            if v_new is not None:
                self._ctx_v_buf[slot_long, :, col_long] = v_new
            # The built-in commit: the length update and clamp, the dummy slot emptied, the window
            # settled (compacted, or in place advanced), then the lengths the drafter reads.
            num_ctx_per_req_t = self._commit_context(slots, fold.num_accepted_long, gen_rows_out)
        else:
            num_ctx_per_req_t = self._drafter_context_lengths(slots, gen_rows_out)
        attn_metadata._seq_lens_cuda[0:num_gens] = total_tokens_per_req
        attn_metadata._seq_lens[0:num_gens] = total_tokens_per_req
        # The built-in's inputs (slots, or in place the view rows _ctx_virtual_rows; no block table here).
        return self._drafter_inputs(
            noise_embed_2d, fold.query_positions, num_ctx_per_req_t, slots, gen_rows_out, bonus
        )

    def _fold_inputs(self, noise_embed_2d, fold, num_ctx_per_req_t, batch_idx, bonus) -> dict:
        """``prepare_1st_drafter_inputs``' return value on the dense arena (no per-request block table)."""
        return {
            "noise_embedding": noise_embed_2d,
            "query_positions": fold.query_positions,
            "num_ctx_per_req": num_ctx_per_req_t,
            "ctx_k_cache": self._ctx_k_buf if self._ctx_off is None else self._ctx_k_view,
            "ctx_v_cache": self._ctx_v_buf if self._ctx_off is None else self._ctx_v_view,
            "ctx_cache_batch_idx": batch_idx,
            "first_prev_tokens": bonus,
            "ctx_kv_cache": self._ctx_kv_buf,
            "ctx_page_table": self._ctx_page_table,
        }

    def _store_fold_takes(self, k_new, v_new, num_gens) -> bool:
        """store_fold's layout: the in-place windowed dense arena with contiguous BF16 K / V rows."""
        return (
            self._fold_store
            and not self._ctx_paged
            and self._ctx_block_tables is None
            and self._ctx_off is not None
            and self._ctx_base is not None
            and bool(self._ctx_keep)
            and getattr(self, "_ctx_inplace", None) is not None
            and self._ctx_k_buf.is_contiguous()
            and self._ctx_k_buf.size(2) == self._ctx_region
            and k_new.is_contiguous()
            and k_new.dtype == self._ctx_k_buf.dtype
            and (v_new is None) == (self._ctx_v_buf is None)
            and (v_new is None or (v_new.is_contiguous() and self._ctx_v_buf.is_contiguous()))
            and 1 <= num_gens <= _sf.MAX_REQUESTS
        )

    # -- path_walk_tail ---------------------------------------------------------------------------------------------
    def _walk_tail_args(self, step: Optional[_Step], draft_model, gen_logits, spec_metadata):
        """``(kv_lens, rewind, batch_indices)`` for the walk (``kv_lens``/``rewind`` None: no rewind owed), or None
        when the step is outside the lever's scope (module docstring)."""
        if step is None or not self._fold_path_walk_tail or spec_metadata is not step.spec_metadata:
            return None
        attn_metadata = step.attn_metadata
        accepted, num_accepted = step.accepted, step.num_accepted
        if accepted is None or num_accepted is None or gen_logits.dim() != 3:
            return None
        requests, positions = gen_logits.shape[0], gen_logits.shape[1]
        batch_indices = getattr(spec_metadata, "batch_indices_cuda", None)
        if not (
            getattr(attn_metadata, "num_contexts", None) == 0
            and getattr(attn_metadata, "num_seqs", None) == requests
            and not getattr(spec_metadata, "is_ragged_verify", False)
            and not getattr(spec_metadata, "wants_advanced_draft_sampling", False)
            and getattr(spec_metadata, "runtime_draft_len", None) == positions
            and getattr(self, "_d2t", None) is None
            # Confidence recording reads the draft step's tensors (eager only); keep the built-in tensors for it.
            and getattr(getattr(self, "_accept_stats", None), "confidence_provider", None) is None
            and _builtin_selector(draft_model)
            and isinstance(batch_indices, torch.Tensor)
            and batch_indices.dtype == torch.int32
            and batch_indices.numel() >= requests
            and accepted.dtype == torch.int32
            and accepted.dim() == 2
            and tuple(accepted.shape) == (requests, positions + 1)
            and accepted.stride(-1) == 1
            and num_accepted.dtype == torch.int32
            and num_accepted.dim() == 1
            and num_accepted.numel() == requests
        ):
            return None
        if _capturing() and not self._fold_walk_built:
            if not self.__dict__.get("_d8_fold_unbuilt_logged"):
                self.__dict__["_d8_fold_unbuilt_logged"] = True
                logger.warning(
                    "dep8 gen lever path_walk_tail: a capture before the walk kernel was built runs the "
                    "built-in tail"
                )
            return None
        # The built-in _apply_kv_rewind_after_draft outside the warmup: rewinds whenever an amount is set and the
        # metadata keeps device KV lengths. Fold only this step's rewind of rows [0, B).
        if getattr(self, "_kv_rewind_amount", None) is not None and hasattr(
            attn_metadata, "kv_lens_cuda"
        ):
            kv_lens, rewind = attn_metadata.kv_lens_cuda, self._kv_rewind_amount
            if not (
                getattr(self, "_kv_rewind_pending", False)
                and self._kv_rewind_nc == 0
                and self._kv_rewind_bs == requests
                and isinstance(kv_lens, torch.Tensor)
                and kv_lens.dtype == torch.int32
                and kv_lens.is_contiguous()
                and kv_lens.numel() >= requests
                and isinstance(rewind, torch.Tensor)
                and rewind.dtype == torch.int32
                and rewind.numel() == requests
                and rewind.is_contiguous()
            ):
                return None
            return kv_lens, rewind, batch_indices
        return None, None, batch_indices

    def _apply_dflash2_selector(
        self, draft_model, gen_logits, block_hidden_states, anchor_tokens, spec_metadata
    ):
        step = self._fold_current()
        args = self._walk_tail_args(step, draft_model, gen_logits, spec_metadata)
        if args is None:
            return super()._apply_dflash2_selector(
                draft_model, gen_logits, block_hidden_states, anchor_tokens, spec_metadata
            )
        selector = draft_model.candidate_selector
        full_vocab = selector.predecessor_codebook.shape[0]
        # The built-in method's first statement (the top-k, with the logit fold when installed), unchanged.
        candidate_ids, unary_logits, block_logits = self._dflash2_global_top_k(
            gen_logits, spec_metadata, top_k=selector.top_k, full_vocab=full_vocab
        )
        top_k = candidate_ids.shape[-1]
        if (
            block_logits.dtype != torch.float32
            or candidate_ids.dtype != torch.int64
            or top_k & (top_k - 1)
            or tuple(candidate_ids.shape) != tuple(gen_logits.shape[:2]) + (top_k,)
        ):
            # Its second statement, unchanged: argmax over the scattered rows may differ from the walk's tokens
            # outside FP32 block logits / a power-of-two top-k.
            return draft_model.select_candidate_path(
                block_logits, candidate_ids, unary_logits, block_hidden_states, anchor_tokens.long()
            )
        kv_lens, rewind, batch_indices = args
        edges = selector_edges(selector, candidate_ids, block_hidden_states, anchor_tokens.long())
        tokens, next_tokens = self._fold_walk_op(
            edges.contiguous(),
            unary_logits.float().contiguous(),
            candidate_ids.contiguous(),
            step.accepted,
            step.num_accepted,
            batch_indices,
            kv_lens,
            rewind,
        )
        if kv_lens is not None:
            # The walk rewound kv_lens_cuda after every reader of the bumped lengths in this step: nothing is owed,
            # also not to _ensure_spec_dec_state_restored if the step fails from here.
            self._kv_rewind_pending = False
        stand_in = tokens.unsqueeze(-1).expand(*tokens.shape, full_vocab)
        setattr(stand_in, TOKENS_ATTR, tokens)
        step.tail = _Tail(tokens, next_tokens, stand_in, kv_lens is not None, batch_indices)
        if not self.__dict__.get("_d8_walk_engaged"):
            self.__dict__["_d8_walk_engaged"] = True
            logger.info(
                f"dep8 gen lever path_walk_tail: first folded tail ({tokens.shape[0]} requests, K "
                f"{tokens.shape[1]}, top-k {candidate_ids.shape[-1]}, rewind {kv_lens is not None})"
            )
        return stand_in

    def sample_draft_tokens(
        self,
        logits,
        spec_metadata,
        batch_size,
        *,
        num_contexts=0,
        draft_step=None,
        mapping_lm_head_tp=None,
    ):
        tokens = getattr(logits, TOKENS_ATTR, None)
        if tokens is None:
            return super().sample_draft_tokens(
                logits,
                spec_metadata,
                batch_size,
                num_contexts=num_contexts,
                draft_step=draft_step,
                mapping_lm_head_tp=mapping_lm_head_tp,
            )
        step = self._fold_current()
        if (
            step is None
            or step.tail is None
            or logits is not step.tail.stand_in
            or draft_step is not None
            or mapping_lm_head_tp is not None
            or num_contexts != 0
            or getattr(spec_metadata, "wants_advanced_draft_sampling", False)
            or getattr(self, "_d2t", None) is not None
        ):
            raise FoldStateError(
                "dep8 gen lever path_walk_tail: the walk's stand-in block logits reached sample_draft_tokens outside "
                "the step that made them, or for a sampling mode the walk does not reproduce"
            )
        # The built-in greedy branch returns argmax(...).type(torch.int32): the walk's int32 tokens.
        return tokens

    def _apply_kv_rewind_after_draft(self, attn_metadata, spec_metadata):
        step = self._fold_current()
        if step is not None and step.tail is not None and step.tail.rewound:
            if attn_metadata is not step.attn_metadata:
                raise FoldStateError(
                    "dep8 gen lever path_walk_tail: _apply_kv_rewind_after_draft got another attention metadata than "
                    "the step's after the walk applied the rewind (the built-in would subtract it again)"
                )
            self._kv_rewind_pending = False
            return
        return super()._apply_kv_rewind_after_draft(attn_metadata, spec_metadata)

    def _prepare_next_new_tokens(
        self,
        accepted_tokens,
        next_draft_tokens,
        batch_indices_cuda,
        batch_size,
        num_accepted_tokens,
    ):
        step = self._fold_current()
        tail = None if step is None else step.tail
        if (
            tail is not None
            and next_draft_tokens is tail.tokens
            and accepted_tokens is step.accepted
            and num_accepted_tokens is step.num_accepted
            and batch_indices_cuda is tail.batch_indices
            and batch_size == tail.tokens.shape[0]
        ):
            return tail.next_tokens
        # A pure function of its arguments: the built-in recomputes it.
        return super()._prepare_next_new_tokens(
            accepted_tokens, next_draft_tokens, batch_indices_cuda, batch_size, num_accepted_tokens
        )


#: ``StepFoldDFlashWorker`` composed with another ``DFlashWorker`` subclass, by that class.
_COMPOSED: dict = {}


def unsupported_reason(spec_worker) -> Optional[str]:
    """Why the fold cannot be installed on ``spec_worker``, or None."""
    if not isinstance(spec_worker, DFlashWorker):
        return f"the spec worker is {type(spec_worker).__name__}, not a DFlashWorker"
    cls = type(spec_worker)
    allowed = {DFlashWorker, SpecWorkerBase, StepFoldDFlashWorker}
    allowed.update(_COMPOSED.values())
    for name in OVERRIDDEN:
        owner = next((klass for klass in cls.__mro__ if name in vars(klass)), None)
        if owner is not None and owner not in allowed:
            return f"the spec worker class {cls.__name__} overrides {name} in {owner.__name__}"
        if name in vars(spec_worker):
            return f"{name} is already replaced on this worker instance"
    return None


def build_walk(op, top_k: int, positions: int, device=None) -> None:
    """Build the walk kernel's two variants (with and without the rewind) on a one-request call, outside any capture,
    with the served argument layout (contiguous FP32 edges / unary, int64 ids, int32 accepted ``[1, K + 1]``, counts,
    batch indices, KV lengths and rewind)."""
    device = device or torch.device("cuda", torch.cuda.current_device())
    edges = torch.zeros((1, positions, top_k, top_k), dtype=torch.float32, device=device)
    unary = torch.zeros((1, positions, top_k), dtype=torch.float32, device=device)
    ids = torch.arange(positions * top_k, dtype=torch.int64, device=device).view(
        1, positions, top_k
    )
    accepted = torch.zeros((1, positions + 1), dtype=torch.int32, device=device)
    num_accepted = torch.ones((1,), dtype=torch.int32, device=device)
    batch_indices = torch.zeros((64,), dtype=torch.int32, device=device)
    kv_lens = torch.zeros((64,), dtype=torch.int32, device=device)
    rewind = torch.zeros((1,), dtype=torch.int32, device=device)
    op(edges, unary, ids, accepted, num_accepted, batch_indices, kv_lens, rewind)
    op(edges, unary, ids, accepted, num_accepted, batch_indices, None, None)


def install(
    spec_worker,
    *,
    path_walk_tail: bool = False,
    verify_fold: bool = False,
    store_fold: bool = False,
    tep_package: Optional[str] = None,
    top_k: Optional[int] = None,
    positions: Optional[int] = None,
    device=None,
) -> bool:
    """Re-class ``spec_worker`` and turn on the folds asked for; return whether anything changed.

    Idempotent; a fold already on stays on (never turned off). ``path_walk_tail`` imports the TEP walk op from
    ``tep_package`` and builds it for ``top_k`` candidates and ``positions`` drafts (the drafter selector's top-k, the
    draft length) outside any capture; ``verify_fold``'s kernel is built at the first eager sampler call.

    Raises:
        ValueError: when the worker cannot take the folds (``unsupported_reason``) or there is no worker.
    """
    selected = [
        name
        for name, on in (
            ("path_walk_tail", path_walk_tail),
            ("verify_fold", verify_fold),
            ("store_fold", store_fold),
        )
        if on
    ]
    if not selected:
        return False
    if spec_worker is None:
        raise ValueError(f"dep8 gen lever {','.join(selected)}: no spec worker")
    reason = unsupported_reason(spec_worker)
    if reason is not None:
        raise ValueError(f"dep8 gen lever {','.join(selected)} cannot run here: {reason}")
    folded = isinstance(spec_worker, StepFoldDFlashWorker)
    want_walk = path_walk_tail and not (folded and spec_worker._fold_path_walk_tail)
    want_verify = verify_fold and not (folded and spec_worker._fold_verify)
    want_store = store_fold and not (folded and spec_worker._fold_store)
    if not (want_walk or want_verify or want_store):
        return False
    if want_store and not (verify_fold or (folded and spec_worker._fold_verify)):
        raise ValueError(
            "dep8 gen lever store_fold stores with verify_fold's indices: name verify_fold with it"
        )
    op = None
    if want_walk:
        op = importlib.import_module(tep_package + WALK_TAIL_MODULE).draft_path_walk_tail
        if not _capturing():
            build_walk(op, int(top_k), int(positions), device)
    if not folded:
        cls = type(spec_worker)
        if cls is DFlashWorker:
            composed = StepFoldDFlashWorker
        else:
            composed = _COMPOSED.get(cls)
            if composed is None:
                composed = type(
                    f"StepFold{cls.__name__}",
                    (StepFoldDFlashWorker, cls),
                    {
                        "__module__": __name__,
                        "__doc__": f"``{cls.__qualname__}`` with ``StepFoldDFlashWorker``.",
                    },
                )
                _COMPOSED[cls] = composed
        spec_worker.__class__ = composed
    if want_walk:
        spec_worker.__dict__["_fold_walk_op"] = op
        spec_worker.__dict__["_fold_walk_built"] = not _capturing()
        spec_worker.__dict__["_fold_path_walk_tail"] = True
    if want_verify:
        spec_worker.__dict__["_fold_verify"] = True
    if want_store:
        spec_worker.__dict__["_fold_store"] = True
    return True

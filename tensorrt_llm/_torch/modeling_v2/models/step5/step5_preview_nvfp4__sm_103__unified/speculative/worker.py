# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Step-5 MTP-Eagle worker: multi-head L92..L94 step dispatch and vectorized rejection rows."""

from __future__ import annotations

from typing import Optional

import torch

import tensorrt_llm._torch.speculative.interface as _spec_iface
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modules.bf16_draft_head import is_plain_mtp_shared_head
from tensorrt_llm._torch.speculative.eagle3 import MTPEagleWorker
from tensorrt_llm._torch.speculative.interface import SpecMetadata, SpecWorkerBase
from tensorrt_llm.mapping import Mapping

from . import rejection_rows


class _SharedHeadProxy:
    """Delegate ``mtp_layers[0].shared_head`` calls to the active draft step's head."""

    def __init__(self, layers, worker: "Step5MtpEagleWorker") -> None:
        self._layers = layers
        self._worker = worker

    def _current(self):
        idx = self._worker._active_draft_step
        if idx < len(self._layers):
            return self._layers[idx].shared_head
        return self._layers[0].shared_head

    def __call__(self, *args, **kwargs):
        return self._current()(*args, **kwargs)

    def forward_local_full_vocab(self, *args, **kwargs):
        return self._current().forward_local_full_vocab(*args, **kwargs)

    def __getattr__(self, name: str):
        return getattr(self._current(), name)


class _StepLayerZeroProxy:
    """Expose step-selected ``shared_head`` via ``mtp_layers[0]`` inside stock draft loop."""

    def __init__(self, layers, worker: "Step5MtpEagleWorker") -> None:
        self._layers = layers
        self.shared_head = _SharedHeadProxy(layers, worker)

    def __call__(self, *args, **kwargs):
        return self._layers[0](*args, **kwargs)

    def __getattr__(self, name: str):
        return getattr(self._layers[0], name)


class _StepDraftModelProxy:
    """View over ``Step5MTPDraftModel`` that advances ``mtp_layers[0]`` per draft step."""

    def __init__(self, draft_model, worker: "Step5MtpEagleWorker") -> None:
        self._base = draft_model
        self.mtp_layers = [_StepLayerZeroProxy(draft_model.mtp_layers, worker)]

    def __getattr__(self, name: str):
        return getattr(self._base, name)


class Step5MtpEagleWorker(MTPEagleWorker):
    """Model-owned ``MTPEagleWorker`` for Step-5's shared-KV 3-head MTP drafter.

    Keeps two Step-5 specializations inside the ``step5`` target rather than in
    the shared speculative engine:
    1. Multi-head step dispatch across untied ``L92..L94`` layers sharing Layer 92's KV pool.
    2. Contiguous Triton slot gather/scatter/masking for linear rejection sampling.
    """

    def __init__(
        self,
        spec_config,
        model_config: Optional[ModelConfig] = None,
        use_separate_draft_kv_cache: bool = False,
        *,
        mapping: Optional[Mapping] = None,
        key_exchange=None,
        spec_decode_fast_paths: bool = False,
        vectorized_rejection_rows: bool = False,
    ) -> None:
        super().__init__(
            spec_config,
            model_config,
            use_separate_draft_kv_cache,
            mapping=mapping,
            key_exchange=key_exchange,
            spec_decode_fast_paths=spec_decode_fast_paths,
        )
        self.vectorized_rejection_rows = vectorized_rejection_rows
        self._active_draft_step = 0
        self._step_draft_proxy: _StepDraftModelProxy | None = None

    def set_draft_model(self, draft_model) -> None:
        super().set_draft_model(draft_model)
        self._step_draft_proxy = _StepDraftModelProxy(draft_model, self)

    def _fused_draft_lm_head(self, draft_model):
        mtp_layers = getattr(draft_model, "mtp_layers", None)
        if not mtp_layers or any(
            not is_plain_mtp_shared_head(layer.shared_head) for layer in mtp_layers
        ):
            return None
        return getattr(draft_model, "lm_head", None)

    def _forward_draft_loop(
        self,
        inputs,
        attn_metadata,
        spec_metadata,
        draft_model,
        draft_kv_cache_manager,
        num_contexts,
        num_gens,
        batch_size,
        num_accepted_tokens,
        original_all_rank_num_tokens,
        resource_manager,
        accepted_tokens,
        pre_draft_seq_lens,
    ):
        proxy = (
            self._step_draft_proxy
            if self._step_draft_proxy is not None and self._step_draft_proxy._base is draft_model
            else _StepDraftModelProxy(draft_model, self)
        )
        self._active_draft_step = 0
        try:
            return super()._forward_draft_loop(
                inputs,
                attn_metadata,
                spec_metadata,
                proxy,
                draft_kv_cache_manager,
                num_contexts,
                num_gens,
                batch_size,
                num_accepted_tokens,
                original_all_rank_num_tokens,
                resource_manager,
                accepted_tokens,
                pre_draft_seq_lens,
            )
        finally:
            self._active_draft_step = 0

    def _run_draft_forward(self, draft_model, inputs, spec_metadata, step_idx: int):
        base = getattr(draft_model, "_base", draft_model)
        mtp_layers = base.mtp_layers
        mtp_layer = mtp_layers[step_idx] if step_idx < len(mtp_layers) else mtp_layers[0]
        all_rank_num_tokens = self._get_step_all_rank_num_tokens(
            spec_metadata, step_idx, picks_rows="pick_rows" in inputs
        )
        hidden_states = mtp_layer(
            embed_tokens=base.embed_tokens,
            all_rank_num_tokens=all_rank_num_tokens,
            **inputs,
        )
        self._active_draft_step = step_idx + 1
        return hidden_states, None

    def _zero_padding_rows(
        self,
        logits: torch.Tensor,
        spec_metadata,
        num_contexts: int,
        batch_size: int,
        rows_per_request: int,
        *,
        packed_verify: bool = False,
    ) -> torch.Tensor:
        if (
            self.vectorized_rejection_rows
            and not _spec_iface._CHEAP_PADDING_ROWS
            and _spec_iface._PADDING_FILL_OVERRIDE is None
            and not (packed_verify and spec_metadata.is_ragged_verify)
        ):
            slots = getattr(spec_metadata, "batch_slot_ids", None)
            dummy = getattr(spec_metadata, "dummy_slot_row", 0)
            if slots is not None and dummy > 0:
                out = rejection_rows.mask_logits(
                    logits, slots[num_contexts:batch_size], dummy, rows_per_request
                )
                if out is not None:
                    return out
        return SpecWorkerBase._zero_padding_rows(
            logits,
            spec_metadata,
            num_contexts,
            batch_size,
            rows_per_request,
            packed_verify=packed_verify,
        )

    def advanced_sample_draft(
        self,
        logits: torch.Tensor,
        spec_metadata: SpecMetadata,
        batch_size: int,
        draft_step: Optional[int] = None,
    ):
        if not (
            self.vectorized_rejection_rows
            and spec_metadata.use_rejection_sampling
            and draft_step is not None
        ):
            return super().advanced_sample_draft(
                logits, spec_metadata, batch_size, draft_step=draft_step
            )

        temperatures, top_ks, top_ps, min_ps = self._draft_sampling_params(
            spec_metadata, end=batch_size
        )
        seed, offset = self._rng_state_per_request(
            spec_metadata,
            end=batch_size,
            slot=spec_metadata.rng_draft_slot(draft_step),
        )
        logits = self._zero_padding_rows(logits, spec_metadata, 0, batch_size, 1)
        draft_tokens, probs = self._sample_from_logits_with_probs(
            spec_metadata.advanced_sampling_mode,
            logits,
            temperatures,
            top_ks,
            top_ps,
            min_ps,
            seed=seed,
            offset=offset,
        )
        probs = self._uniform_padding_probs(probs, spec_metadata, 0, batch_size, 1)
        assert spec_metadata.batch_slot_ids is not None, (
            "batch_slot_ids must be populated by populate_sampling_params_for_one_model "
            "before draft probs storage"
        )
        batch_slots = spec_metadata.batch_slot_ids[:batch_size]
        vocab = probs.shape[-1]
        rejection_rows.scatter_proposals(spec_metadata.draft_probs, batch_slots, draft_step, probs)
        spec_metadata.draft_probs_last_dim = vocab
        if _spec_iface._watermark_active(spec_metadata) and spec_metadata.watermark.keys_drafts:
            draft_tokens = self._watermark_draft_step(
                spec_metadata, batch_size, draft_step, draft_tokens, probs
            )
        return draft_tokens.type(torch.int32)

    def _accept_draft_tokens(self, logits, draft_tokens, num_contexts, batch_size, spec_metadata):
        if (
            not self.vectorized_rejection_rows
            or self._slot_verifier is not None
            or _spec_iface._CHAIN_SPEC_SLOT_OVERRIDE is not None
        ):
            return super()._accept_draft_tokens(
                logits, draft_tokens, num_contexts, batch_size, spec_metadata
            )
        logits = self._edit_target_logits(
            logits, draft_tokens, num_contexts, batch_size, spec_metadata
        )
        num_gens = batch_size - num_contexts
        if num_gens > 0 and self._can_use_rejection_sampling(spec_metadata):
            draft_len = draft_tokens.shape[1]
            stored_vocab = (
                spec_metadata.draft_probs_last_dim
                if spec_metadata.draft_probs_last_dim > 0
                else spec_metadata.draft_probs_vocab_size
            )
            if self._rejection_buffers_valid(
                draft_tokens,
                draft_len,
                stored_vocab,
                num_contexts,
                batch_size,
                logits,
                spec_metadata,
            ):
                gen_slot_ids = spec_metadata.batch_slot_ids[num_contexts:batch_size]
                draft_probs = rejection_rows.gather_proposals(
                    spec_metadata.draft_probs, gen_slot_ids, draft_len, stored_vocab
                )
                accepted = self._sample_and_accept_draft_tokens_rejection(
                    logits,
                    draft_tokens,
                    draft_probs,
                    num_contexts,
                    batch_size,
                    spec_metadata,
                    draft_probs_slot_rows=None,
                )
                return self._commit_accepted_tokens(accepted, batch_size, spec_metadata)
        accepted = self._sample_and_accept_draft_tokens_base(
            logits, draft_tokens, num_contexts, batch_size, spec_metadata
        )
        return self._commit_accepted_tokens(accepted, batch_size, spec_metadata)

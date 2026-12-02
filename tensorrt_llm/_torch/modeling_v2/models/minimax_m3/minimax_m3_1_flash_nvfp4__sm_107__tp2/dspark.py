# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One-model DSpark on this target: the in-tree DSpark drafter and worker, with S9BVR (the drafter's row-parallel
all-reduces take the one-shot all-reduce at decode rows: family ``ops/dspark/m31_draft_allreduce``), FRONT_CAPFORK
(the capture copy on the capture stream), N3 P (the verify-row target logits: family
``ops/dspark/m31_verify_logits_gather``), N3 A2's strict acceptance epilogue, S4FE (the in-tree Markov chain with its
elementwise tail fused per position: ``ops/spec/m31_markov_epilogue``) and TAIL16_G2 (the padding-row zeroing in one
launch: ``ops/spec/m31_zero_padding_rows``).

Kept apart from the tp4 ModelCore's ``dspark.py``, which differs in more than one constant: tp4 forks the capture copy
at every row count, this target up to ``FRONT_CAPFORK_MAX_ROWS`` only, and only this target's worker runs S4FE and
TAIL16_G2 (its own ops); the ops both use are the family's.

The target keeps its own forward; the shell hands the step to ``M3DSparkWorker``, which is the in-tree
``DSparkWorker`` plus the calls the shell makes on any worker (``capture_hidden_states``, ``arm_capture_norm``,
``tail_eligible``, ``target_logits``, ``prebuild``, ``__call__``).

The drafter is the in-tree standalone DSpark drafter for the checkpoint's architecture, built through the draft
model registry. Its context K/V lives in the separate draft KV cache, which must keep the drafter's projection
dtype (BF16): a pool of another dtype is not bound and the worker falls back to a private arena sized by the
served sequence length. So the drafter never takes the target's KV quantization: neither the FP8 draft-KV
override (an Eagle3 need) nor the target's own KV algo (NVFP4 under ``kv_cache_config.dtype="nvfp4"``).
"""

from __future__ import annotations

from typing import Tuple

import torch
from torch import nn

from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.dspark import (
    m31_draft_allreduce as _draft_allreduce,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.dspark import (
    strict_accept as _strict_accept,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.dspark.m31_verify_logits_gather import (
    m31_verify_logits_gather,
)
from tensorrt_llm._torch.models.modeling_speculative import (
    external_drafter_config_kwargs,
    get_draft_model,
)
from tensorrt_llm._torch.modules.linear import TensorParallelMode
from tensorrt_llm._torch.speculative.dspark import DSparkWorker
from tensorrt_llm._torch.speculative.interface import should_use_separate_draft_kv_cache
from tensorrt_llm.logger import logger

from .. import m31_capture_fork
from ..ops.embedding.m31_embedding import m3_embedding
from .ops.spec import m31_markov_epilogue as _s4fe
from .ops.spec.m31_zero_padding_rows import m31_zero_padding_rows

# FRONT_CAPFORK: a decode capture layer's plain Eagle3 capture copy (no residual addend, not the final hidden state)
# runs on the family capture stream (``m31_capture_fork``), off the boundary -> QKV PDL edge; the target forward joins
# it after the decoder stack, before any capture consumer. Bitwise the same buffer. Rows above FRONT_CAPFORK_MAX_ROWS
# keep the inline copy. FRONT_CAPFORK_WIDE: the K7 2..4-request verifies (16 / 24 / 32 rows) fork the same plain copy
# (the copy is row-generic: one cudaMemcpy2DAsync of the step's rows into the capture buffer's column block, bit for bit
# the in-line copy; the source is held until the join).
FRONT_CAPFORK_MAX_ROWS = 32  # capacity: fixed: the K7 4-request verify (4 x (7 + 1) rows)


def is_standalone_dspark(spec_config) -> bool:
    """Whether the run speculates with a standalone DSpark drafter (its own checkpoint, ``decoding_type: DSpark``)."""
    return bool(
        spec_config is not None
        and spec_config.spec_dec_mode.use_one_engine()
        and spec_config.spec_dec_mode.is_dspark()
        and not getattr(spec_config, "draft_is_embedded_in_target", False)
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


# S4FE: the in-tree full-vocab Markov chain of the draft block with its elementwise tail fused per position
# (ops/spec/m31_markov_epilogue.py): the same embedding and F.linear, then one C++ pass for the add, the corrected
# write, torch's argmax and the next embedding. Bitwise the in-tree corrected logits. SM107 TP2 K3: the in-tree chain
# costs 357 / 401 / 444 us per step at 46 / 56 / 64 requests, about 30-45 us of it the GEMM.
# TAIL16_G2 (``_zero_padding_rows``): zero the uniform CUDA-graph padding rows in place, in one launch. Real rows are
# untouched; padding rows become +0.0. Ragged verify layouts keep the stock path.


def _verify_head_gathers(lm_head: nn.Module) -> bool:
    """Whether the target head's verify logits gather as ``m31_verify_logits_gather`` reads them: a column-parallel,
    gathered, unpadded, bias-free head over a TP group (the processor's head on this target)."""
    return (
        getattr(lm_head, "tp_mode", None) == TensorParallelMode.COLUMN
        and getattr(lm_head, "gather_output", False)
        and getattr(lm_head, "padding_size", 0) == 0
        and getattr(lm_head, "bias", None) is None
        and getattr(lm_head, "tp_size", 1) > 1
    )


def _all_verify_rows(attn_metadata, spec_metadata, rows: int) -> bool:
    """Whether every one of this step's ``rows`` target rows is a verify row (a decode-only, non-ragged step whose
    ``gather_ids`` is ``arange(rows)``): this step's input, read on the host before the captured part."""
    return (
        spec_metadata is not None
        and not getattr(spec_metadata, "is_ragged_verify", False)
        and attn_metadata.num_contexts == 0
        and spec_metadata.gather_ids is not None
        and spec_metadata.gather_ids.shape[0] == rows
        and rows > 0
    )


class M3DSparkWorker(DSparkWorker):
    """The in-tree ``DSparkWorker`` with the calls this target's shell makes on its worker: the capture copy on the
    capture stream (FRONT_CAPFORK), the verify-row target logits (N3 P), the strict acceptance's epilogue (N3 A2), the
    fused Markov chain tail (S4FE) and the one-launch padding-row zeroing (TAIL16_G2). Everything else is the in-tree
    path.

    Per step (shell, then the engine's worker): ``capture_hidden_states`` per capture layer, ``arm_capture_norm``,
    ``tail_eligible``, ``target_logits``, then the engine's step, which calls ``_sample_and_accept_draft_tokens_base``,
    ``_refine_block_logits`` and (rejection sampling) ``_zero_padding_rows``. Each branch reads this step's input
    (which capture, context rows, ragged verify, rows) or a value fixed at load (``prebuild``)."""

    # N3 P: the target head's verify logits gather as the op reads them (``prebuild``, at load).
    _n3p_head: bool = False
    # S4FE: the epilogue's (partials, counters) when the drafter has a Markov head over full-vocab logits, else None
    # (``prebuild``, at load).
    _s4fe_ws = None

    def capture_hidden_states(
        self, spec_metadata, layer_id: int, hidden_states, residual=None
    ) -> None:
        """The in-tree DFlash capture: layer output (hidden + residual) into the static capture buffer; a decode
        capture layer's plain copy of up to FRONT_CAPFORK_MAX_ROWS rows runs on the capture stream (FRONT_CAPFORK)."""
        m31_capture_fork.capture_or_inline(
            spec_metadata,
            layer_id,
            hidden_states,
            residual,
            "sm107_tp2",
            True,
            max_rows=FRONT_CAPFORK_MAX_ROWS,
        )

    def arm_capture_norm(
        self, attn_metadata, spec_metadata, lm_head: nn.Module, draft_model
    ) -> None:
        """No capture norm: DSpark's fc reads the raw captured layers."""
        return None

    def tail_eligible(self, attn_metadata, spec_metadata, lm_head: nn.Module) -> bool:
        """Never: the target logits always go through ``target_logits`` and the strict accept."""
        return False

    def prebuild(self, lm_head: nn.Module, draft_model) -> None:
        """Load time, before the warmup: whether the target head's verify logits gather as N3 P reads them, and S4FE's
        workspace when the drafter's block logits reach ``_refine_block_logits`` full-vocab (the borrowed head
        gathers its shards) and the drafter has a Markov head."""
        self._n3p_head = _verify_head_gathers(lm_head)
        markov = getattr(draft_model, "has_markov_head", False)
        full_vocab = markov and (
            getattr(lm_head, "gather_output", False)
            and getattr(lm_head, "padding_size", 0) == 0
            and draft_model.markov_w2.shape[0] == lm_head.out_features * lm_head.tp_size
        )
        self._s4fe_ws = _s4fe.workspace(lm_head.weight.device) if full_vocab else None

    def _n3a_eligible(
        self, logits, draft_tokens, num_contexts: int, batch_size: int, spec_metadata
    ) -> bool:
        """Whether this step's strict acceptance takes the N3 A2 epilogue: a decode-only, non-ragged step whose logits
        hold exactly batch_size x (D + 1) verify rows. Host state and shapes only, so it is fixed per captured graph
        and the same on every rank. Decided before the target tokens are sampled, so the sampler runs exactly once
        either way."""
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
        """The in-tree strict acceptance on a decode-only step: the same target tokens (the in-tree sampler, called
        once), the accepted tokens and counts from the strict-accept torch epilogue (``spec_strict_accept``'s
        reference, the in-tree code without context rows), then the in-tree forced-acceptance override (its RNG pool
        and counters advance as on an in-tree step). Other steps (context rows, ragged verify): the in-tree method."""
        if not self._n3a_eligible(logits, draft_tokens, num_contexts, batch_size, spec_metadata):
            return super()._sample_and_accept_draft_tokens_base(
                logits, draft_tokens, num_contexts, batch_size, spec_metadata
            )
        if logits.dim() == 1:
            logits = logits.unsqueeze(0)
        target_tokens = self._sample_tokens_for_batch(
            logits, spec_metadata, num_contexts, batch_size
        )
        accepted, num_accepted = _strict_accept.spec_strict_accept.reference(
            target_tokens, draft_tokens
        )
        num_accepted = self._apply_force_accepted_tokens(
            num_accepted, num_contexts, draft_tokens.shape[-1], spec_metadata=spec_metadata
        )
        return accepted, num_accepted

    def target_logits(self, hidden_states, attn_metadata, spec_metadata, lm_head: nn.Module):
        """N3 P: the verify rows' gathered fp32 target logits, or None for the logits processor (a step with context
        rows or a ragged verify, or a head the op does not gather: fixed at load).

        On a decode-only, non-ragged step every row is a verify row and ``gather_ids`` is ``arange(num_tokens)``, so
        the rows are a slice, not a gather: the head's column-parallel BF16 GEMM, then ``m31_verify_logits_gather``
        (the NCCL all-gather and one strided copy into fp32: the processor's bytes, an exact widening)."""
        if not self._n3p_head or not _all_verify_rows(
            attn_metadata, spec_metadata, hidden_states.shape[0]
        ):
            return None
        shard = lm_head.apply_linear(hidden_states, None)
        return m31_verify_logits_gather(shard, lm_head.mapping)

    def _refine_block_logits(self, draft_model, gen_logits, inputs, spec_metadata):
        """S4FE: the in-tree Markov chain's corrected block logits with the fused tail (``m31_markov_chain_fused``),
        where ``prebuild`` set it up; the in-tree refinement otherwise."""
        if self._s4fe_ws is None:
            return super()._refine_block_logits(draft_model, gen_logits, inputs, spec_metadata)
        return _s4fe.m31_markov_chain_fused(
            gen_logits,
            inputs["first_prev_tokens"],
            draft_model.markov_w1,
            draft_model.markov_w2,
            *self._s4fe_ws,
        )

    @staticmethod
    def _zero_padding_rows(
        logits, spec_metadata, num_contexts, batch_size, rows_per_request, *, packed_verify=False
    ):
        """TAIL16_G2: the CUDA-graph padding requests' rows zeroed in place (``m31_zero_padding_rows``)."""
        return m31_zero_padding_rows(
            logits,
            spec_metadata,
            num_contexts,
            batch_size,
            rows_per_request,
            packed_verify=packed_verify,
        )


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
    # The drop is safe only because draft_config owns its QuantConfig: from_pretrained reads the drafter checkpoint
    # and takes no quant_config from the target. Never pass the target's quant_config in here.
    keep_drafter_kv_dtype(draft_config)
    draft_config.extra_attrs = model_config.extra_attrs
    use_separate = should_use_separate_draft_kv_cache(spec)
    draft = get_draft_model(model_config, draft_config, shell.lm_head, shell.model)
    # A parallel drafter (DSpark) projects its block rows through the target's logits processor, as the one-engine
    # construction sets it.
    draft.logits_processor = shell.logits_processor
    # S9BVR: the drafter's row-parallel all-reduces run m31_draft_allreduce (one-shot up to its row bound).
    wrapped = _draft_allreduce.install(draft)
    logger.info(
        f"[M3 prebuild] S9b-VR-a: {wrapped} drafter row-parallel all-reduce(s) take ONESHOT up to "
        f"{_draft_allreduce.MAX_ONESHOT_ROWS} rows"
    )
    worker = M3DSparkWorker(spec, model_config.mapping, use_separate_draft_kv_cache=use_separate)
    worker.set_draft_model(draft)
    shell.epilogue.append(draft)
    shell.epilogue.append(worker)
    logger.info(
        f"M3.1 target DSpark: {type(worker).__name__} over {type(draft).__name__}, K={spec.max_draft_len}, "
        f"separate draft KV cache={use_separate}"
    )
    return draft_config, draft, worker, use_separate


def load_dspark_draft_weights(shell, weights, weight_mapper=None) -> None:
    """The drafter's own checkpoint, then the target's embedding and head (mirrors
    ``SpecDecOneEngineForCausalLM.load_draft_weights`` for DSpark).

    The drafter borrows the target's embedding and head, and ``M3EmbedTokens.weight`` IS the target's table, so a
    drafter checkpoint that ships either would load into a module the target owns or be shadowed by it: refused.
    """
    borrowed = sorted(
        k for k in weights.keys() if "embed_tokens." in k or k.split(".")[-2:-1] == ["lm_head"]
    )
    if borrowed:
        raise ValueError(
            f"the DSpark drafter checkpoint ships tensors this target lends it (embedding / head): {borrowed[:4]}"
        )
    shell.draft_model.load_weights(weights=weights, weight_mapper=weight_mapper)
    shell.draft_model.load_weights_from_target_model(shell)
    if shell.draft_model.lm_head is not shell.lm_head or (
        shell.draft_model.draft_model_full.model.embed_tokens is not shell.model.embed_tokens
    ):
        raise RuntimeError("the DSpark drafter does not borrow this target's embedding and head")
    own = sorted(
        n for n, _ in shell.named_parameters() if not n.startswith(("model.w.", "draft_model."))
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

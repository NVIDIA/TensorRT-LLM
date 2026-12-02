# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One-model standalone DSpark on this ModelCore: the in-tree DSpark drafter and worker, with three per-step parts of
this ModelCore's own.

The target keeps its own forward; the shell hands the step to ``M3DSparkWorker``, the in-tree ``DSparkWorker`` with:

* ``capture_hidden_states`` (called by the Targets on the drafter's capture layers): the capture copy runs on the
  capture stream (``m31_capture_fork.fork_capture``, FRONT_CAPFORK), joined by the shell right after the decoder stack;
* ``target_logits`` (called by the shell): a decode-only step's verify-row logits as the head's shard, one all-gather
  and one strided widening copy (N3 P), bitwise the logits processor's;
* ``_sample_and_accept_draft_tokens_base`` (the in-tree worker's strict acceptance): a decode-only verify step accepts
  with torch's cumprod form instead of the in-tree Triton kernel; every other step runs the in-tree acceptance.

Everything else -- the drafter forward, its context store and block tables, the draft sampling, the KV rewind -- is
the in-tree worker's. The drafter is the in-tree standalone DSpark drafter for the checkpoint's architecture, built
through the draft model registry. Its context K/V lives in the separate draft KV cache, which must keep the drafter's
projection dtype (BF16): a pool of another dtype is not bound and the worker falls back to a private arena sized by the
served sequence length. So the drafter never takes the target's KV quantization (NVFP4 under
``kv_cache_config.dtype="nvfp4"``).
"""

from __future__ import annotations

from typing import Tuple

import torch
from torch import nn

from tensorrt_llm._torch.distributed import allgather
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modeling_v2.models.minimax_m3 import m31_capture_fork
from tensorrt_llm._torch.models.modeling_speculative import (
    external_drafter_config_kwargs,
    get_draft_model,
)
from tensorrt_llm._torch.modules.linear import TensorParallelMode
from tensorrt_llm._torch.speculative.dspark import DSparkWorker
from tensorrt_llm._torch.speculative.interface import should_use_separate_draft_kv_cache
from tensorrt_llm.logger import logger

from ..ops.embedding.m31_embedding import m3_embedding

# A decode-only verify step of up to this many requests accepts with ``_strict_accept_decode``; a larger one takes the
# in-tree acceptance (as it did when this bound was the one-CTA request bound of a fused acceptance op this engine
# never compiled).
DECODE_ACCEPT_MAX_REQUESTS = 64  # capacity: fixed: the decode-only acceptance's request bound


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


def _decode_only_verify(
    logits, draft_tokens, num_contexts: int, batch_size: int, spec_metadata
) -> bool:
    """Whether this step is a decode-only, non-ragged verify whose logits hold exactly batch_size x (D + 1) rows, of
    at most ``DECODE_ACCEPT_MAX_REQUESTS`` requests. Host state and shapes only, so it is fixed per captured graph and
    the same on every rank."""
    if spec_metadata is None or spec_metadata.is_ragged_verify:
        return False
    if num_contexts != 0 or batch_size <= 0 or draft_tokens.dim() != 2:
        return False
    n_req, draft_len = draft_tokens.shape
    if n_req != batch_size or draft_len <= 0 or n_req > DECODE_ACCEPT_MAX_REQUESTS:
        return False
    rows = logits.shape[0] if logits.dim() > 1 else 1
    return rows == batch_size * (draft_len + 1) and draft_tokens.is_contiguous()


def _strict_accept_decode(target: torch.Tensor, draft: torch.Tensor):
    """Strict acceptance of a decode-only batch in torch ops: ``target`` [n_req * (D + 1)] (the target's sampled token
    per verify row, request-major), ``draft`` [n_req, D]. Returns ``(accepted [n_req, D + 1] int32, num_accepted [n_req]
    int32)``: the target tokens, and 1 + the length of the prefix of drafts equal to the target's tokens (the in-tree
    strict acceptance's values; no forced-acceptance override)."""
    n_req, draft_len = draft.shape
    accepted = torch.empty((n_req, draft_len + 1), dtype=torch.int, device=target.device)
    num_accepted = torch.ones(n_req, dtype=torch.int, device=target.device)
    gen_target = target.reshape(n_req, draft_len + 1)
    num_accepted += torch.cumprod((draft == gen_target[:, :draft_len]).int(), dim=-1).sum(1)
    accepted[:, : draft_len + 1] = gen_target
    return accepted, num_accepted


def check_verify_head(lm_head: nn.Module) -> None:
    """The head ``target_logits`` slices and gathers: column-parallel over the TP group, gathered, unpadded, bias-free,
    BF16. Structural facts of this ModelCore's shell at TP8 (vocab 200,064 = 8 x 25,008), checked once at load."""
    tp_mode = getattr(lm_head, "tp_mode", None)
    checks = (
        (f"tp_mode {tp_mode}", tp_mode != TensorParallelMode.COLUMN),
        ("no gathered output", not getattr(lm_head, "gather_output", False)),
        (
            f"padding {getattr(lm_head, 'padding_size', 0)}",
            getattr(lm_head, "padding_size", 0) != 0,
        ),
        ("a bias", getattr(lm_head, "bias", None) is not None),
        (f"tp_size {getattr(lm_head, 'tp_size', None)}", getattr(lm_head, "tp_size", 1) <= 1),
        (f"weight dtype {lm_head.weight.dtype}", lm_head.weight.dtype != torch.bfloat16),
    )
    bad = [why for why, wrong in checks if wrong]
    if bad:
        raise ValueError(
            f"the DSpark verify logits need a column-parallel BF16 head over TP ranks; this head has {bad}"
        )


class M3DSparkWorker(DSparkWorker):
    """The in-tree ``DSparkWorker`` with this ModelCore's capture, verify logits and decode-only acceptance."""

    def capture_hidden_states(
        self, spec_metadata, layer_id: int, hidden_states, residual=None
    ) -> None:
        """A capture layer's output into the static capture buffer (the in-tree DFlash capture's bytes), copied on the
        capture stream (FRONT_CAPFORK), which the shell joins right after the decoder stack, before the head and this
        worker read the buffer. Every Target passes the layer output with ``residual`` None."""
        m31_capture_fork.fork_capture(spec_metadata, layer_id, hidden_states, "sm107_tp8")

    def target_logits(self, hidden_states, attn_metadata, spec_metadata, lm_head: nn.Module):
        """The verify rows' gathered fp32 target logits (N3 P), or None for the logits processor.

        On a decode-only, non-ragged step every row is a verify row and ``gather_ids`` is ``arange(num_tokens)``, so
        the rows are a slice, not a gather. The processor's head is the column-parallel BF16 GEMM, an all-gather along
        the vocab (NCCL, then a concat) and ``.float()``; here the same all-gather runs along dim 0 (no concat) and one
        strided copy writes the rank-major shards into the fp32 output: the same bytes, an exact widening. Host state
        and shapes only, so the choice is fixed per captured graph and the same on every rank. The head was checked at
        load (``check_verify_head``)."""
        if spec_metadata is None or getattr(spec_metadata, "is_ragged_verify", False):
            return None
        if attn_metadata.num_contexts != 0 or spec_metadata.gather_ids is None:
            return None
        rows = hidden_states.shape[0]
        if spec_metadata.gather_ids.shape[0] != rows or rows == 0:
            return None
        shard = lm_head.apply_linear(hidden_states, None)
        tp = lm_head.tp_size
        gathered = allgather(shard, lm_head.mapping, dim=0)
        vocab_shard = shard.shape[-1]
        out = torch.empty((rows, tp * vocab_shard), dtype=torch.float32, device=shard.device)
        out.view(rows, tp, vocab_shard).copy_(gathered.view(tp, rows, vocab_shard).transpose(0, 1))
        return out

    def _sample_and_accept_draft_tokens_base(
        self, logits, draft_tokens, num_contexts, batch_size, spec_metadata
    ):
        """A decode-only verify step: the in-tree sampler (called once), ``_strict_accept_decode``, then the in-tree
        forced-acceptance override (its RNG pool and counters advance as on an in-tree step). Every other step: the
        in-tree acceptance."""
        if not _decode_only_verify(logits, draft_tokens, num_contexts, batch_size, spec_metadata):
            return super()._sample_and_accept_draft_tokens_base(
                logits, draft_tokens, num_contexts, batch_size, spec_metadata
            )
        target_tokens = self._sample_tokens_for_batch(
            logits, spec_metadata, num_contexts, batch_size
        )
        accepted, num_accepted = _strict_accept_decode(target_tokens, draft_tokens)
        num_accepted = self._apply_force_accepted_tokens(
            num_accepted, num_contexts, draft_tokens.shape[-1], spec_metadata=spec_metadata
        )
        return accepted, num_accepted


def build_dspark(
    shell, model_config: ModelConfig
) -> Tuple[ModelConfig, nn.Module, M3DSparkWorker, bool]:
    """The drafter config, the drafter and the worker of one-model standalone DSpark (mirrors
    ``SpecDecOneEngineForCausalLM`` for an external drafter)."""
    spec = model_config.spec_config
    if not is_standalone_dspark(spec):
        raise ValueError(
            "this MiniMax-M3.1 target speculates with a standalone DSpark drafter only"
        )
    check_verify_head(shell.lm_head)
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
    worker = M3DSparkWorker(spec, model_config.mapping, use_separate_draft_kv_cache=use_separate)
    worker.set_draft_model(draft)
    shell.epilogue.append(draft)
    shell.epilogue.append(worker)
    logger.info(
        f"M3.1 target DSpark: {type(worker).__name__} over {type(draft).__name__}, K={spec.max_draft_len}, "
        f"separate draft KV cache={use_separate}; decode-only verify steps take the head shard + all-gather + "
        "strided fp32 copy (N3 P) and the torch acceptance"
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


__all__ = [
    "DECODE_ACCEPT_MAX_REQUESTS",
    "M3DSparkWorker",
    "M3EmbedTokens",
    "build_dspark",
    "check_verify_head",
    "is_standalone_dspark",
    "keep_drafter_kv_dtype",
    "load_dspark_draft_weights",
]

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
import contextlib
import inspect
import os
from dataclasses import replace
from typing import ClassVar, Dict, Generic, Iterator, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn
from transformers import LlamaConfig, PretrainedConfig

from tensorrt_llm._errors import ModelLoadError
from tensorrt_llm.checkpoint_format import CheckpointFormat
from tensorrt_llm.llmapi.llm_args import (MoeLoadBalancerConfigType,
                                          auto_moe_backend_for_load_balancer)
from tensorrt_llm.logger import logger
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.quantization.mode import QuantAlgo

from ...functional import PositionEmbeddingType
from ..attention.attention import Attention
from ..attention.backends import AttentionMetadata
from ..attention.backends.interface import PositionalEmbeddingParams, RopeParams
from ..attention.mla import MLA
from ..model_config import ModelConfig, MoESelection, TConfig
from ..modules.decoder_layer import DecoderLayer
from ..modules.embedding import Embedding, LMHead, get_masked_input_and_mask
from ..modules.gated_mlp import GatedMLP
from ..modules.linear import (Linear, TensorParallelMode, WeightMode,
                              WeightsLoadingConfig)
from ..modules.logits_processor import LogitsProcessor
from ..modules.rms_norm import RMSNorm
from ..moe.fused_moe import moe_load_balancer_set_repeated_for_next_layer
from ..pyexecutor.dwdp import get_global_dwdp_manager
from ..pyexecutor.guided_decoder import CapturableGuidedDecoder
from ..pyexecutor.runtime_hooks import RuntimeHooks
from ..speculative import (SpecMetadata, get_spec_worker,
                           should_use_separate_draft_kv_cache)
from ..speculative.interface import SpeculativeDecodingMode
from ..utils import AuxStreamType, is_torch_compiling
from .checkpoints.base_weight_mapper import BaseWeightMapper
from .modeling_auto import AutoModelForCausalLM
from .modeling_utils import (DecoderModel, DecoderModelForCausalLM, TModel,
                             apply_layerwise_quant_config,
                             apply_quant_config_exclude_modules,
                             get_model_architecture,
                             get_registered_draft_model_builder,
                             register_auto_model, register_draft_model)

_SPECULATIVE_POSITION_HEADROOM = "_speculative_position_headroom"


def _ensure_draft_vocab_size(config: PretrainedConfig) -> None:
    if hasattr(config,
               "draft_vocab_size") and config.draft_vocab_size is not None:
        return

    logger.warning(
        "Missing 'draft_vocab_size' in pretrained config; defaulting to 'vocab_size'. "
        "Set 'draft_vocab_size' explicitly if the draft head uses a different vocabulary."
    )
    config.draft_vocab_size = config.vocab_size


_D2T_MISMATCH_HINT = (
    "The draft checkpoint's d2t and t2d disagree, so one of them is corrupt. "
    "A common cause is a conversion that casts d2t through BF16, which keeps "
    "integers exact only up to 256. Restore both maps from the original draft "
    "checkpoint, with d2t stored as an integer tensor.")


def _check_d2t_matches_t2d(t2d: Optional[torch.Tensor],
                           d2t: Optional[torch.Tensor]) -> None:
    """Raise if ``arange + d2t`` does not map onto the target ids that ``t2d`` marks.

    ``t2d`` is the mask of target ids in the draft vocab: a bool tensor, or
    any dtype holding only 0 and 1. Each draft id ``i`` must map to a distinct
    marked target id ``i + d2t[i]``, and ``t2d`` must mark no other id; the
    order of the draft ids is free.

    Nothing is checked when either map is absent. Maps that are not 1-D, and
    a ``t2d`` holding other values, are not interpreted: a warning is logged
    and nothing is checked.

    Args:
        t2d: The checkpoint's target-to-draft mask, or None if absent.
        d2t: The checkpoint's draft-to-target offsets, or None if absent.

    Raises:
        ModelLoadError: If ``d2t`` does not match the ``t2d`` mask.
    """
    if t2d is None or d2t is None:
        return
    # Maps may be lazy safetensors slices; [:] materializes them. Tensors are
    # used as they are, since [:] fails on a 0-d tensor.
    t2d, d2t = (x if isinstance(x, torch.Tensor) else x[:] for x in (t2d, d2t))
    if t2d.dim() != 1 or d2t.dim() != 1 or not (t2d.dtype == torch.bool or bool(
        ((t2d == 0) | (t2d == 1)).all())):
        logger.warning(
            "Skipping the Eagle3 d2t check: it needs a 1-D d2t and a 1-D bool "
            f"or 0/1 t2d mask, got d2t {tuple(d2t.shape)} and t2d "
            f"{t2d.dtype} {tuple(t2d.shape)}.")
        return
    t2d = t2d.bool()
    # Use the integer offsets the int32 d2t parameter will hold, also for
    # maps stored in floating point.
    mapped = torch.arange(len(d2t), device=d2t.device) + d2t.long()
    mapped = mapped[(mapped >= 0) & (mapped < len(t2d))]
    num_wrong = len(d2t) - mapped[t2d[mapped]].unique().numel()
    num_marked = int(t2d.count_nonzero())
    if num_wrong:
        problem = (f"{num_wrong} of {len(d2t)} draft ids map to an unmarked, "
                   "out-of-range or duplicate target id")
    elif num_marked != len(d2t):
        problem = (f"t2d marks {num_marked} target ids but d2t has "
                   f"{len(d2t)} entries")
    else:
        return
    raise ModelLoadError(
        f"d2t does not match t2d: {problem} (d2t is stored as {d2t.dtype}).",
        hint=_D2T_MISMATCH_HINT)


def _set_draft_kv_cache_quant_algo(draft_config: ModelConfig,
                                   target_config: ModelConfig) -> None:
    """Inherit the target KV dtype unless the model requests a draft override."""
    algo = target_config.quant_config.kv_cache_quant_algo
    override = target_config.extra_attrs.get(
        "draft_kv_cache_quant_algo_override")
    if override is not None:
        algo = QuantAlgo(override)
    draft_config._preserve_kv_cache_quant_algo = override is not None
    draft_config.quant_config.kv_cache_quant_algo = algo
    if override is not None and draft_config.quant_config_dict is not None:
        for layer_quant_config in draft_config.quant_config_dict.values():
            layer_quant_config.kv_cache_quant_algo = algo


def _replacement_mtp_model_config(model_config: ModelConfig) -> ModelConfig:
    """Build an independent quantization scope for replacement MTP weights."""
    from .checkpoints.auto_mapper import AutoCheckpointMapper

    checkpoint_dir = str(model_config.spec_config.speculative_model)
    architecture = model_config.pretrained_config.architectures[0]
    quant_path = os.path.join(checkpoint_dir, "hf_quant_config.json")
    quant_config, layer_configs = QuantConfig(), None
    if os.path.isfile(quant_path):
        # Parsed for the selection the heads' MTP layers make, with AUTO
        # hinted by architecture as ModelConfig.from_pretrained hints it.
        moe_kwargs = _draft_loader_moe_kwargs(
            model_config,
            _draft_moe_selection(model_config,
                                 model_config.spec_config,
                                 load_balancer=model_config.moe_load_balancer))
        moe_kwargs["moe_backend"] = ModelConfig.resolve_moe_backend(
            moe_kwargs["moe_backend"], architecture)
        quant_config, layer_configs = ModelConfig.load_modelopt_quant_config(
            quant_path, checkpoint_dir, architecture=architecture, **moe_kwargs)

    mapper = AutoCheckpointMapper.get(CheckpointFormat.HF, architecture)
    start_layer_idx = model_config.pretrained_config.num_hidden_layers
    if layer_configs is not None:
        normalized = {}
        for name, config in layer_configs.items():
            if name != "lm_head" and not name.startswith("mtp."):
                continue
            candidates = [name]
            if name.endswith((".q_proj", ".k_proj", ".v_proj")):
                candidates.append(name.rsplit(".", 1)[0] + ".qkv_proj")
            if any(
                    quant_config.is_module_excluded_from_quantization(candidate)
                    for candidate in candidates):
                raise ValueError(
                    f"Replacement quantization exclusion conflicts with {name}")
            mapped_name = mapper.map_mtp_module_name(name, start_layer_idx)
            if mapped_name.startswith("mtp."):
                raise ValueError(
                    f"{type(mapper).__name__} does not map replacement MTP "
                    f"quantization for {name}")
            normalized[mapped_name] = config
        layer_configs = normalized
    if quant_config.exclude_modules is not None:
        quant_config.exclude_modules = [
            mapper.map_mtp_module_name(name, start_layer_idx)
            for name in quant_config.exclude_modules
        ]

    draft_config = replace(model_config,
                           quant_config=quant_config,
                           quant_config_dict=layer_configs,
                           skip_create_weights_in_init=True)
    draft_config.extra_attrs = model_config.extra_attrs
    _set_draft_kv_cache_quant_algo(draft_config, model_config)
    for config in (draft_config.quant_config_dict or {}).values():
        config.kv_cache_quant_algo = draft_config.quant_config.kv_cache_quant_algo
    return draft_config


def _slice_spec_position_ids(position_ids: Optional[torch.Tensor],
                             num_tokens: int) -> Optional[torch.Tensor]:
    """Slice speculative position IDs along the token dimension."""
    if position_ids is None:
        return None
    return position_ids[..., :num_tokens]


# ---------------------------------------------------------------------------
# DSpark draft-network heads, shared by both drafters that implement DSpark:
# the DFlash path (modeling_dflash.py, standalone Kimi K3 style drafters) and
# the DeepSeek-V4-Pro path (modeling_dspark.py, mtp.* stages inside the target
# checkpoint). DFlash is the degenerate case -- DSpark with the Markov and
# confidence heads switched off -- so the math below is the *only* copy; the
# two drafters differ solely in how they store the weights and whether their
# draft lm_head is TP vocab-sharded.
#
# Ported from DeepSeek's DeepSpec reference implementation
# (https://github.com/deepseek-ai/DeepSpec, MIT License).
# ---------------------------------------------------------------------------


def greedy_or_sample(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """Argmax for temperature<=0, else temperature-scaled multinomial.

    Args:
        logits: ``[..., vocab]``.
    Returns:
        token ids with the trailing vocab dim reduced.
    """
    if temperature <= 0.0:
        return logits.argmax(dim=-1)
    probs = torch.softmax(logits.float() / temperature, dim=-1)
    flat = probs.reshape(-1, probs.shape[-1])
    sampled = torch.multinomial(flat, num_samples=1).squeeze(-1)
    return sampled.view(probs.shape[:-1])


def markov_prev_embeddings(prev_tokens: torch.Tensor,
                           markov_w1: torch.Tensor) -> torch.Tensor:
    """``markov_w1[prev_tokens]`` with out-of-vocab anchors masked to zero.

    The anchor is the last accepted token, which on the one-model rejection path
    comes from ``trtllm::chain_speculative_sampling``: it pads non-accepted
    positions with ``-1``. Mask like modules/embedding.py does, so such a
    position contributes no bias instead of tripping a device assert.

    Args:
        prev_tokens: previous token ids (draft vocab), any shape.
        markov_w1: [vocab, rank].
    Returns:
        ``prev_tokens.shape + (rank,)`` in ``markov_w1``'s dtype.
    """
    prev_tokens, invalid = get_masked_input_and_mask(prev_tokens.long(), 0,
                                                     markov_w1.shape[0])
    return F.embedding(prev_tokens, markov_w1).masked_fill(invalid, 0)


def dspark_markov_step_bias(prev_tokens: torch.Tensor, markov_w1: torch.Tensor,
                            markov_w2: torch.Tensor) -> torch.Tensor:
    """Vanilla Markov head logit bias for one intra-block draft step.

    Reference: DeepSpec ``VanillaMarkov`` (deepspec/modeling/dspark/
    markov_head.py): ``bias = markov_w2(markov_w1(prev_token))`` where
    markov_w1 is nn.Embedding(vocab, rank) and markov_w2 is
    nn.Linear(rank, vocab, bias=False). With both weights stored
    [vocab, rank] this is ``markov_w1[prev] @ markov_w2.T``.

    Args:
        prev_tokens: [B] long, previous token per request (draft vocab).
        markov_w1: [vocab, rank].
        markov_w2: [vocab_or_shard, rank] (rows may be a TP vocab shard).
    Returns:
        [B, vocab_or_shard] bias in the markov weights' dtype.
    """
    return F.linear(markov_prev_embeddings(prev_tokens, markov_w1), markov_w2)


def dspark_markov_chain(
    base_logits: torch.Tensor,
    first_prev_tokens: torch.Tensor,
    step_bias_fn,
    *,
    hidden_states: Optional[torch.Tensor] = None,
    next_token_fn=None,
    cast_bias_to_logits: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """The intra-block Markov refinement loop, shared by every DSpark head.

    Reference: DeepSpec ``VanillaMarkov.sample_block_tokens``. For step i,
    ``logits_i += bias(prev_i)`` with ``prev_0`` = the anchor token (the last
    accepted token, block slot 0) and ``prev_{i>0}`` = the token drawn from
    step i-1's *biased* logits. llama.cpp PR #25173 implements the same chain.

    The chain being sequential is load-bearing and is NOT derivable from a
    checkpoint: published DSpark drafters ship only the training-time
    ``apply_block_logits``, which biases the whole block in one teacher-forced
    pass. SGLang ``srt/models/dspark.py:34-64 run_markov_block`` settles it --
    it steps the same way, feeding back the token drawn from the biased logits.

    Two callers drive this, and a change here has to satisfy both: the embedded
    flavour chains it inside the model, which owns its sampler, while the
    standalone flavour is driven from the worker through ``next_token_fn`` so
    the chain can advance on a TP-gathered global argmax the model cannot
    compute on its own.

    Args:
        base_logits: [B, K, vocab_or_shard] shared-lm_head logits.
        first_prev_tokens: [B] long, anchor token ids (draft vocab).
        step_bias_fn: ``(prev_tokens [B], step_hidden or None) -> bias``. A
            closure, so a stateful head (RNN) can carry its recurrent state
            across positions without a second loop.
        hidden_states: [B, K, d] fed to ``step_bias_fn`` one position at a
            time; None for the memoryless heads.
        next_token_fn: ``([B, vocab_or_shard]) -> [B]`` token ids in the FULL
            draft vocab; defaults to a plain argmax. Drafters whose draft
            logits are TP vocab-sharded pass a shard-aware argmax here.
        cast_bias_to_logits: cast the bias down to ``base_logits.dtype``
            before adding. The DFlash drafter does; the V4-Pro drafter does
            not (its Markov weights and its logits already agree), and adding
            the cast there would silently narrow its accumulation dtype.
    Returns:
        sampled_tokens [B, K], corrected_logits [B, K, vocab_or_shard].
        Greedy per-position argmax of the corrected logits reproduces the
        reference sampled chain exactly.
    """
    batch_size, block_size = base_logits.shape[:2]
    if block_size == 0:
        empty = torch.empty(batch_size,
                            0,
                            dtype=torch.long,
                            device=base_logits.device)
        return empty, base_logits
    sampled, corrected = [], []
    prev = first_prev_tokens.long()
    for k in range(block_size):
        step_hidden = None if hidden_states is None else hidden_states[:, k]
        bias = step_bias_fn(prev, step_hidden)
        if cast_bias_to_logits:
            bias = bias.to(base_logits.dtype)
        step_logits = base_logits[:, k] + bias
        corrected.append(step_logits.unsqueeze(1))
        if next_token_fn is None:
            prev = torch.argmax(step_logits, dim=-1)
        else:
            prev = next_token_fn(step_logits).long()
        sampled.append(prev)
    return torch.stack(sampled, dim=1), torch.cat(corrected, dim=1)


class VanillaMarkov(nn.Module):
    """Low-rank token-bigram logit bias: ``bias = W2(W1[token])``."""

    markov_head_type = "vanilla"

    def __init__(self, *, vocab_size: int, markov_rank: int):
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.markov_rank = int(markov_rank)
        assert self.markov_rank > 0, (
            f"VanillaMarkov requires markov_rank > 0, got {self.markov_rank}.")
        self.markov_w1 = nn.Embedding(self.vocab_size, self.markov_rank)
        self.markov_w2 = nn.Linear(self.markov_rank,
                                   self.vocab_size,
                                   bias=False)

    def get_prev_embeddings(self, token_ids: torch.Tensor) -> torch.Tensor:
        return markov_prev_embeddings(token_ids, self.markov_w1.weight)

    def project_bias(self,
                     latent_states: torch.Tensor,
                     *,
                     vocab_slice: Optional[slice] = None) -> torch.Tensor:
        w2 = self.markov_w2.weight
        if vocab_slice is not None:
            w2 = w2[vocab_slice]
        return F.linear(latent_states, w2)

    def compute_step_bias(self,
                          token_ids: torch.Tensor,
                          hidden_states: Optional[torch.Tensor],
                          *,
                          vocab_slice: Optional[slice] = None) -> torch.Tensor:
        del hidden_states
        w2 = self.markov_w2.weight
        if vocab_slice is not None:
            w2 = w2[vocab_slice]
        return dspark_markov_step_bias(token_ids.long(), self.markov_w1.weight,
                                       w2)

    def apply_step_logits(
        self,
        logits: torch.Tensor,
        *,
        token_ids: torch.Tensor,
        hidden_states: Optional[torch.Tensor],
    ) -> torch.Tensor:
        return logits + self.compute_step_bias(token_ids, hidden_states)

    def sample_block_tokens(
        self,
        base_logits: torch.Tensor,
        *,
        first_prev_token_ids: torch.Tensor,
        hidden_states: Optional[torch.Tensor],
        temperature: float = 0.0,
        vocab_slice: Optional[slice] = None,
        next_token_fn=None,
        cast_bias_to_logits: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Autoregressive block sampling with the (memoryless) Markov bias.

        Args:
            base_logits: ``[batch, block_size, vocab]`` from backbone+lm_head.
            first_prev_token_ids: ``[batch]`` token preceding the 1st position.
            hidden_states: ``[batch, block_size, d]`` (unused by vanilla).
            vocab_slice / next_token_fn / cast_bias_to_logits: see
                :func:`dspark_markov_chain`; only the TP vocab-sharded DFlash
                drafter sets them.
        Returns:
            sampled_tokens ``[batch, block_size]``,
            corrected_logits ``[batch, block_size, vocab]``.
        """

        def _step_bias(prev_tokens, step_hidden):
            return self.compute_step_bias(prev_tokens,
                                          step_hidden,
                                          vocab_slice=vocab_slice)

        def _sample_step(step_logits):
            return greedy_or_sample(step_logits, temperature)

        return dspark_markov_chain(
            base_logits,
            first_prev_token_ids,
            _step_bias,
            hidden_states=hidden_states,
            next_token_fn=_sample_step
            if next_token_fn is None else next_token_fn,
            cast_bias_to_logits=cast_bias_to_logits,
        )


class GatedMarkovHead(VanillaMarkov):
    """Markov bias gated by a sigmoid of [hidden, prev_embedding]."""

    markov_head_type = "gated"

    def __init__(self, *, vocab_size: int, markov_rank: int, hidden_size: int):
        super().__init__(vocab_size=vocab_size, markov_rank=markov_rank)
        self.gate_proj = nn.Linear(hidden_size + markov_rank, markov_rank)

    def compute_step_bias(self,
                          token_ids: torch.Tensor,
                          hidden_states: Optional[torch.Tensor],
                          *,
                          vocab_slice: Optional[slice] = None) -> torch.Tensor:
        assert hidden_states is not None
        prev_emb = self.get_prev_embeddings(token_ids)
        gate = torch.sigmoid(
            self.gate_proj(torch.cat([hidden_states, prev_emb],
                                     dim=-1))).to(dtype=prev_emb.dtype)
        return self.project_bias(gate * prev_emb, vocab_slice=vocab_slice)


class RNNHead(VanillaMarkov):
    """GRU-style head carrying recurrent state across block positions."""

    markov_head_type = "rnn"

    def __init__(self, *, vocab_size: int, markov_rank: int, hidden_size: int):
        super().__init__(vocab_size=vocab_size, markov_rank=markov_rank)
        self.hidden_size = int(hidden_size)
        # [s_{k-1}; W1[x_{k-1}]; h_k] -> [gate; candidate; output]
        self.joint_proj = nn.Linear(2 * markov_rank + hidden_size,
                                    3 * markov_rank)

    def _rnn_step(self,
                  state,
                  prev_embeddings,
                  hidden_states,
                  *,
                  vocab_slice: Optional[slice] = None):
        z = torch.cat([state, prev_embeddings, hidden_states], dim=-1)
        gate_raw, cand_raw, out_raw = self.joint_proj(z).chunk(3, dim=-1)
        gate = torch.sigmoid(gate_raw)
        candidate = torch.tanh(cand_raw)
        new_state = gate * state + (1.0 - gate) * candidate
        bias = self.project_bias(torch.tanh(out_raw), vocab_slice=vocab_slice)
        return new_state, bias

    def sample_block_tokens(
        self,
        base_logits: torch.Tensor,
        *,
        first_prev_token_ids: torch.Tensor,
        hidden_states: Optional[torch.Tensor],
        temperature: float = 0.0,
        vocab_slice: Optional[slice] = None,
        next_token_fn=None,
        cast_bias_to_logits: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        assert hidden_states is not None
        state = torch.zeros(base_logits.shape[0],
                            self.markov_rank,
                            device=base_logits.device,
                            dtype=hidden_states.dtype)

        def _step_bias(prev_tokens, step_hidden):
            nonlocal state
            prev_emb = self.get_prev_embeddings(prev_tokens)
            state, bias = self._rnn_step(state,
                                         prev_emb,
                                         step_hidden,
                                         vocab_slice=vocab_slice)
            return bias

        def _sample_step(step_logits):
            return greedy_or_sample(step_logits, temperature)

        return dspark_markov_chain(
            base_logits,
            first_prev_token_ids,
            _step_bias,
            hidden_states=hidden_states,
            next_token_fn=_sample_step
            if next_token_fn is None else next_token_fn,
            cast_bias_to_logits=cast_bias_to_logits,
        )


def build_markov_head(*, markov_head_type: str, vocab_size: int,
                      markov_rank: int,
                      hidden_size: int) -> Optional[nn.Module]:
    """Factory mirroring DeepSpec ``build_markov_head``; None if rank==0."""
    if int(markov_rank) <= 0:
        return None
    kind = str(markov_head_type).lower()
    if kind == "vanilla":
        return VanillaMarkov(vocab_size=vocab_size, markov_rank=markov_rank)
    if kind == "gated":
        return GatedMarkovHead(vocab_size=vocab_size,
                               markov_rank=markov_rank,
                               hidden_size=hidden_size)
    if kind == "rnn":
        return RNNHead(vocab_size=vocab_size,
                       markov_rank=markov_rank,
                       hidden_size=hidden_size)
    raise ValueError(f"Unsupported markov_head_type: {markov_head_type!r}")


class DSparkConfidenceHead(nn.Module):
    """Per-position acceptance-confidence predictor.

    Emits one raw logit per position. :meth:`apply_sts` converts logits to
    calibrated conditional acceptance probabilities.
    """

    def __init__(self,
                 *,
                 hidden_size: int,
                 markov_rank: int = 0,
                 with_markov: bool = False,
                 bias: bool = False,
                 block_size: int = 0):
        super().__init__()
        self.with_markov = bool(with_markov)
        input_dim = int(hidden_size) + (int(markov_rank) if with_markov else 0)
        self.proj = nn.Linear(input_dim,
                              1,
                              bias=bool(bias),
                              dtype=torch.float32)
        self.register_buffer(
            "sts_temperatures",
            torch.ones(max(int(block_size), 1), dtype=torch.float32),
            persistent=False,
        )
        self._sts_temperatures_host: Optional[torch.Tensor] = None

    def forward(self,
                hidden_states: torch.Tensor,
                prev_embeddings: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Return raw, uncalibrated logits with shape ``[..., block]``."""
        if self.with_markov:
            assert prev_embeddings is not None
            features = torch.cat(
                [hidden_states,
                 prev_embeddings.to(hidden_states.dtype)],
                dim=-1)
        else:
            features = hidden_states
        # fp32 matmul for a stable confidence score (mirrors the reference).
        return self.proj(features.float()).squeeze(-1)

    def apply_sts(self, confidence_logits: torch.Tensor) -> torch.Tensor:
        """Convert raw logits to calibrated acceptance probabilities."""
        temperatures = self.sts_temperatures
        if temperatures.device != confidence_logits.device:
            if confidence_logits.device.type == "cpu":
                temperatures = self._host_sts_temperatures()
            else:
                temperatures = temperatures.to(confidence_logits.device)
        return torch.sigmoid(confidence_logits.float() / temperatures)

    def _host_sts_temperatures(self) -> torch.Tensor:
        """Return a lazily materialized CPU mirror of the STS table."""
        cached = self._sts_temperatures_host
        if cached is None:
            cached = self.sts_temperatures.detach().to("cpu")
            self._sts_temperatures_host = cached
        return cached

    @torch.no_grad()
    def load_sts_temperatures(self, temperatures: torch.Tensor) -> None:
        """Update the fixed-address STS table in place."""
        flat = temperatures.reshape(-1).to(device=self.sts_temperatures.device,
                                           dtype=torch.float32)
        if flat.numel() != self.sts_temperatures.numel():
            raise ValueError(
                f"STS temperature table has {flat.numel()} entries but the confidence "
                f"head expects {self.sts_temperatures.numel()} (one per block position)"
            )
        if not bool(torch.all(flat > 0.0)):
            raise ValueError("STS temperatures must be strictly positive")
        self.sts_temperatures.copy_(flat)
        self._sts_temperatures_host = None

    def load_weights(self, weights: list) -> None:
        """Load every confidence-head checkpoint parameter strictly."""
        (module_weights, ) = weights
        self._validate_checkpoint_weights(module_weights)
        for name, param in self.named_parameters():
            param.data.copy_(module_weights[name][:])

    def _validate_checkpoint_weights(
            self, module_weights: dict[str, torch.Tensor]) -> None:
        """Validate a head namespace before generic embedded parameter loading."""
        expected = dict(self.named_parameters())
        unexpected = [key for key in module_weights if key not in expected]
        missing = [key for key in expected if key not in module_weights]
        if unexpected:
            raise ValueError(
                f"DSpark confidence head checkpoint has unsupported key(s) {sorted(unexpected)}; "
                f"the module exposes {sorted(expected)}. A checkpoint bias requires constructing "
                "DSparkConfidenceHead(bias=True); silently dropping it would bias every score."
            )
        if missing:
            raise ValueError(
                f"DSpark confidence head checkpoint is missing key(s) {sorted(missing)}"
            )
        for name, param in expected.items():
            actual_shape = tuple(module_weights[name].shape)
            if actual_shape != tuple(param.shape):
                raise ValueError(
                    f"DSpark confidence head checkpoint {name} has shape {actual_shape}; "
                    f"expected {tuple(param.shape)}")


class Eagle3Attention(Attention):

    def __init__(
        self,
        model_config: ModelConfig[LlamaConfig],
        layer_idx: Optional[int] = None,
        next_layer_regular: bool = False,
    ):
        config = model_config.pretrained_config
        self._next_layer_regular = next_layer_regular
        super().__init__(
            hidden_size=config.hidden_size,
            num_attention_heads=config.num_attention_heads,
            num_key_value_heads=config.num_key_value_heads,
            max_position_embeddings=config.max_position_embeddings,
            bias=config.attention_bias,
            pos_embd_params=PositionalEmbeddingParams(
                type=PositionEmbeddingType.rope_gpt_neox,
                rope=RopeParams.from_config(config),
            ),
            layer_idx=layer_idx,
            dtype=config.torch_dtype,
            config=model_config,
        )

        tp_size = model_config.mapping.tp_size
        if model_config.mapping.enable_attention_dp:
            tp_size = 1
        # Override the QKV projection. The number of input features
        # is twice as big for EAGLE3 draft models.
        if not self._next_layer_regular:
            qkv_shard_indices_mapping = {
                "q": (0, self.q_size),
                "k": (self.q_size, self.kv_size),
                "v": (self.q_size + self.kv_size, self.kv_size),
            }
            self.qkv_proj = Linear(
                2 * self.hidden_size,
                tp_size * self.q_size + 2 * tp_size * self.kv_size,
                bias=config.attention_bias,
                dtype=config.torch_dtype,
                mapping=self.qkv_proj.mapping,
                tensor_parallel_mode=TensorParallelMode.COLUMN,
                weights_loading_config=WeightsLoadingConfig(
                    weight_mode=WeightMode.FUSED_QKV_LINEAR),
                quant_config=model_config.get_quant_config(),
                skip_create_weights_in_init=model_config.
                skip_create_weights_in_init,
                fused_weight_shard_indices_mapping=qkv_shard_indices_mapping,
            )


class Eagle3MLAttention(MLA):
    """
    MLA (Multi-head Latent Attention) for Eagle3 draft model (e.g., DeepSeekV3).
    The first layer takes concatenated [embeds, hidden_states] as input (2x hidden_size),
    while subsequent layers take regular hidden_states (1x hidden_size).
    """

    def __init__(
        self,
        model_config: ModelConfig[PretrainedConfig],
        layer_idx: Optional[int] = None,
        aux_stream_dict: Optional[Dict[AuxStreamType,
                                       torch.cuda.Stream]] = None,
        next_layer_regular: bool = False,
    ):
        config = model_config.pretrained_config
        self._next_layer_regular = next_layer_regular

        predicted_tokens_per_seq = (model_config.spec_config.tokens_per_gen_step
                                    if model_config.spec_config is not None else
                                    1)

        super().__init__(
            hidden_size=config.hidden_size,
            num_attention_heads=config.num_attention_heads,
            num_key_value_heads=config.num_key_value_heads,
            qk_rope_head_dim=config.qk_rope_head_dim,
            qk_nope_head_dim=config.qk_nope_head_dim,
            q_lora_rank=config.q_lora_rank,
            kv_lora_rank=config.kv_lora_rank,
            v_head_dim=config.v_head_dim,
            predicted_tokens_per_seq=predicted_tokens_per_seq,
            max_position_embeddings=config.max_position_embeddings,
            bias=False,
            pos_embd_params=PositionalEmbeddingParams(
                type=PositionEmbeddingType.yarn,
                rope=RopeParams.from_config(config),
                is_neox=False,
            ),
            layer_idx=layer_idx,
            dtype=config.torch_dtype,
            config=model_config,
            aux_stream_dict=aux_stream_dict,
        )

        # Override the kv_a_proj_with_mqa projection for first layer.
        # The number of input features is twice as big for EAGLE3 draft models.
        if not self._next_layer_regular:
            quant_config = model_config.get_quant_config()
            # For Eagle3, first layer takes [embeds, hidden_states] concatenated
            self.kv_a_proj_with_mqa = Linear(
                2 * config.hidden_size,  # Double input size
                self.q_lora_rank + self.kv_lora_rank + self.qk_rope_head_dim,
                bias=False,
                dtype=config.torch_dtype,
                quant_config=quant_config,
                skip_create_weights_in_init=model_config.
                skip_create_weights_in_init,
                use_custom_cublas_mm=True,
            )


class Eagle3DecoderLayer(DecoderLayer):
    """
    Unified decoder layer for Eagle3 speculative decoding.
    Supports both standard attention (Llama-style) and MLA (DeepSeekV3-style).
    """

    def __init__(
        self,
        model_config: ModelConfig[PretrainedConfig],
        layer_idx: int = 0,
        is_first_layer: bool = True,
        use_mla: bool = False,
        aux_stream: Optional[torch.cuda.Stream] = None,
    ) -> None:
        super().__init__()
        config = model_config.pretrained_config
        eagle_config = config.eagle_config if hasattr(config,
                                                      "eagle_config") else {}
        self.layer_idx = layer_idx
        self._next_layer_regular = (eagle_config.get("next_layer_regular", True)
                                    and not is_first_layer) or eagle_config.get(
                                        "eh_proj_before_attn", False)

        # Select attention type based on config
        if use_mla:
            self.self_attn = Eagle3MLAttention(
                model_config,
                layer_idx,
                aux_stream_dict={AuxStreamType.Attention: aux_stream},
                next_layer_regular=self._next_layer_regular,
            )
        else:
            self.self_attn = Eagle3Attention(model_config, layer_idx,
                                             self._next_layer_regular)

        if config.model_type == "llama4_text":
            inter_size = config.intermediate_size_mlp
        else:
            inter_size = config.intermediate_size

        self.mlp = GatedMLP(
            hidden_size=config.hidden_size,
            intermediate_size=inter_size,
            bias=getattr(config, "mlp_bias", False),
            dtype=config.torch_dtype,
            config=model_config,
            overridden_tp_size=1
            if model_config.mapping.enable_attention_dp else None,
        )

        if not self._next_layer_regular:
            self.input_layernorm = RMSNorm(
                hidden_size=config.hidden_size,
                eps=config.rms_norm_eps,
                dtype=config.torch_dtype,
            )

        self.hidden_norm = RMSNorm(
            hidden_size=config.hidden_size,
            eps=config.rms_norm_eps,
            dtype=config.torch_dtype,
        )

        self.post_attention_layernorm = RMSNorm(
            hidden_size=config.hidden_size,
            eps=config.rms_norm_eps,
            dtype=config.torch_dtype,
        )

    def forward(
        self,
        position_ids: torch.LongTensor,
        embeds: torch.Tensor,
        hidden_states: torch.Tensor,
        attn_metadata: AttentionMetadata,
        spec_metadata: SpecMetadata,
        pick_rows: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """With ``pick_rows`` the attention runs on every input row and the
        rest of the layer on ``pick_rows`` only."""
        residual = hidden_states

        hidden_states = self.hidden_norm(hidden_states)
        if not self._next_layer_regular:
            embeds = self.input_layernorm(embeds)
            hidden_states = torch.cat([embeds, hidden_states], dim=-1)

        hidden_states = self.self_attn(
            position_ids=position_ids,
            hidden_states=hidden_states,
            attn_metadata=attn_metadata,
        )
        if pick_rows is not None:
            hidden_states = hidden_states[pick_rows]
            residual = residual[pick_rows]

        hidden_states, residual = self.post_attention_layernorm(
            hidden_states, residual)
        hidden_states = self.mlp(hidden_states)

        # We save the hidden states in the spec metadata here. In _prepare_draft_tokens,
        # PyExecutor will extract these from the draft model engine's spec metadata.
        # They will be passed to the draft model engine on the next iteration.
        # TODO: can we support multiple model outputs instead?
        spec_metadata.maybe_capture_hidden_states(self.layer_idx, hidden_states,
                                                  residual)
        return hidden_states, residual


class Eagle3DraftModel(DecoderModel):
    """
    Unified Eagle3 draft model supporting both standard attention (Llama-style)
    and MLA attention (DeepSeekV3-style).
    """

    def __init__(
        self,
        model_config: ModelConfig[PretrainedConfig],
        start_layer_idx: int = 0,
        use_mla: bool = False,
    ) -> None:
        super().__init__(model_config)

        config = model_config.pretrained_config
        eagle_config = config.eagle_config if hasattr(config,
                                                      "eagle_config") else {}
        self.spec_config = model_config.spec_config
        self.dtype = config.torch_dtype
        self.hidden_size = config.hidden_size
        self.mapping = model_config.mapping
        self.num_layers = model_config.pretrained_config.num_hidden_layers
        self._eh_proj_before_attn = eagle_config.get("eh_proj_before_attn",
                                                     False)
        self._norm_before_fc = eagle_config.get("norm_before_fc", False)
        self._use_mla = use_mla

        if hasattr(config, "target_hidden_size"):
            self.hidden_size_in = config.target_hidden_size
        else:
            self.hidden_size_in = config.hidden_size

        self._return_hidden_post_norm = eagle_config.get(
            "return_hidden_post_norm", False) or getattr(
                config, "norm_output", False)

        # Create auxiliary CUDA stream for MLA operations (only needed for MLA)
        self.aux_stream = torch.cuda.Stream() if use_mla else None

        if self.spec_config.num_capture_layers > 1:
            self.fc = Linear(
                self.hidden_size_in * self.spec_config.num_capture_layers,
                config.hidden_size,
                bias=getattr(config, "bias", False),
                dtype=config.torch_dtype,
                quant_config=model_config.get_quant_config(),
            )
        if self._norm_before_fc:
            self.input_norm = RMSNorm(
                hidden_size=self.hidden_size_in *
                self.spec_config.num_capture_layers,
                eps=config.rms_norm_eps,
                dtype=config.torch_dtype,
            )
        else:
            self.input_norm = None

        self._use_fc_norm = getattr(config, "fc_norm", False)
        if self._use_fc_norm:
            self.fc_norm = nn.ModuleList([
                RMSNorm(
                    hidden_size=self.hidden_size_in,
                    eps=config.rms_norm_eps,
                    dtype=config.torch_dtype,
                ) for _ in range(self.spec_config.num_capture_layers)
            ])
        else:
            self.fc_norm = None

        if self.num_layers > 1:
            self.midlayer = nn.ModuleList([
                Eagle3DecoderLayer(
                    model_config,
                    start_layer_idx + i,
                    is_first_layer=(i == 0),
                    use_mla=use_mla,
                    aux_stream=self.aux_stream,
                ) for i in range(self.num_layers)
            ])
        else:
            self.midlayer = Eagle3DecoderLayer(
                model_config,
                start_layer_idx,
                use_mla=use_mla,
                aux_stream=self.aux_stream,
            )
        # forward takes ``pick_rows`` (see speculative.interface.
        # draft_layer_picks_rows) with one decoder layer: a later layer's
        # attention would need every row.
        self.supports_pick_rows = self.num_layers == 1

        self.norm = RMSNorm(
            hidden_size=config.hidden_size,
            eps=config.rms_norm_eps,
            dtype=config.torch_dtype,
        )

        if (config.draft_vocab_size is not None
                and config.vocab_size != config.draft_vocab_size):
            self.d2t = nn.Parameter(
                torch.empty((config.draft_vocab_size, ), dtype=torch.int32),
                requires_grad=False,
            )

        if self._eh_proj_before_attn:
            self.enorm = RMSNorm(
                hidden_size=config.hidden_size,
                eps=config.rms_norm_eps,
                dtype=config.torch_dtype,
            )
            self.eh_proj = nn.Linear(
                config.hidden_size * 2,
                config.hidden_size,
                bias=eagle_config.get("eh_proj_bias", False),
                dtype=config.torch_dtype,
            )

        if self.hidden_size_in != config.hidden_size:
            if model_config.mapping.enable_attention_dp:
                self.embed_tokens = Embedding(
                    config.vocab_size,
                    config.hidden_size,
                    dtype=config.torch_dtype,
                )
            else:
                self.embed_tokens = Embedding(
                    config.vocab_size,
                    config.hidden_size,
                    dtype=config.torch_dtype,
                    mapping=model_config.mapping,
                    tensor_parallel_mode=TensorParallelMode.COLUMN,
                    gather_output=True,
                )
        else:
            # Shared with target model.
            self.embed_tokens = None

    def forward(
        self,
        attn_metadata: AttentionMetadata,
        input_ids: Optional[torch.LongTensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        spec_metadata: Optional[SpecMetadata] = None,
        hidden_states: Optional[torch.Tensor] = None,
        all_rank_num_tokens: Optional[List[int]] = None,
        pick_rows: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """``pick_rows`` (single decoder layer only, see
        ``supports_pick_rows``): the layer's attention runs on every input row,
        everything after it on ``pick_rows`` only, so both outputs have
        ``len(pick_rows)`` rows."""
        # The worker passes pick_rows only when supports_pick_rows: a second
        # decoder layer's attention would need every row.
        assert pick_rows is None or self.supports_pick_rows, (
            "pick_rows needs a single draft decoder layer")
        # When ``all_rank_num_tokens`` is supplied the caller wants this draft
        # forward to run with a different attention-DP token distribution
        # (e.g. the worker's per-step value); restore the original on exit so
        # the next call sees the same attn_metadata it had on entry.
        previous_all_rank_num_tokens = attn_metadata.all_rank_num_tokens
        if all_rank_num_tokens is not None:
            attn_metadata.all_rank_num_tokens = all_rank_num_tokens

        try:
            if (input_ids is None) ^ (inputs_embeds is not None):
                raise ValueError(
                    "You cannot specify both input_ids and inputs_embeds at the same time, and must specify either one"
                )

            if inputs_embeds is None:
                assert self.embed_tokens is not None
                inputs_embeds = self.embed_tokens(input_ids).to(self.dtype)

            assert hidden_states is not None
            # NOTE: If hidden states from the target model have to be concatenated,
            # ideally, we expect that to happen outside the model definition. This
            # helps us avoid data-dependent control flow and gives us better CUDA
            # graph coverage.
            if self._eh_proj_before_attn:
                input_embeds = self.enorm(inputs_embeds)
                hidden_states = torch.cat([input_embeds, hidden_states], dim=-1)
                hidden_states = self.eh_proj(hidden_states)

            residual = None
            if self.num_layers > 1:
                for layer in self.midlayer:
                    if residual is not None:
                        hidden_states = hidden_states + residual
                    hidden_states, residual = layer(
                        position_ids=position_ids,
                        embeds=inputs_embeds,
                        hidden_states=hidden_states,
                        attn_metadata=attn_metadata,
                        spec_metadata=spec_metadata,
                    )
            else:
                hidden_states, residual = self.midlayer(
                    position_ids=position_ids,
                    embeds=inputs_embeds,
                    hidden_states=hidden_states,
                    attn_metadata=attn_metadata,
                    spec_metadata=spec_metadata,
                    pick_rows=pick_rows,
                )

            hidden_states, hidden_states_to_save = self.norm(
                hidden_states, residual)
            if self._return_hidden_post_norm:
                return hidden_states, hidden_states
            return hidden_states, hidden_states_to_save
        finally:
            if all_rank_num_tokens is not None:
                attn_metadata.all_rank_num_tokens = previous_all_rank_num_tokens


# We use Llama3 as the base architecture for EAGLE3 draft layers
@register_auto_model("EAGLE3LlamaForCausalLM")
@register_auto_model("Eagle3DeepSeekV3ForCausalLM")
class Eagle3ForCausalLM(DecoderModelForCausalLM[Eagle3DraftModel,
                                                PretrainedConfig]):

    def __init__(
        self,
        model_config: ModelConfig[PretrainedConfig],
        start_layer_idx: int = 0,
    ):
        config = model_config.pretrained_config
        _ensure_draft_vocab_size(config)

        # Determine if we should use MLA attention based on config
        # MLA is used for DeepSeekV3-style models that have kv_lora_rank
        config = model_config.pretrained_config
        self._use_mla = hasattr(config, 'kv_lora_rank') and config.kv_lora_rank

        draft_model = Eagle3DraftModel(
            model_config,
            start_layer_idx,
            use_mla=self._use_mla,
        )

        super().__init__(
            draft_model,
            config=model_config,
            hidden_size=config.hidden_size,
            vocab_size=config.draft_vocab_size,
        )
        self.load_lm_head_from_target = True

    def forward(
        self,
        attn_metadata: AttentionMetadata,
        input_ids: torch.LongTensor = None,
        position_ids: Optional[torch.LongTensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        return_context_logits: bool = False,
        spec_metadata: Optional[SpecMetadata] = None,
        hidden_states: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        hidden_states = self.apply_eagle3_fc(spec_metadata.get_hidden_states())
        output, _ = self.model(
            input_ids=input_ids,
            attn_metadata=attn_metadata,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            spec_metadata=spec_metadata,
            hidden_states=hidden_states,
        )

        return self.logits_processor.forward(
            output,
            self.lm_head,
            attn_metadata,
            return_context_logits,
        )

    def load_weights(self, weights: Dict, weight_mapper: BaseWeightMapper):
        """Check the draft's vocab maps, then load the draft weights."""
        if hasattr(self.model, "d2t"):
            _check_d2t_matches_t2d(weights.get("t2d"), weights.get("d2t"))
        # Remap weight names: some Eagle3 checkpoints use "layers.X.*" naming convention
        # while the model expects "midlayer.*" naming. Handle both formats.
        import re
        remapped_weights = {}
        # Access num_layers from the inner draft model (self.model is Eagle3DraftModel)
        num_layers = self.model.num_layers
        for k, v in weights.items():
            new_k = k
            # For single-layer models: "layers.0.*" -> "midlayer.*"
            # For multi-layer models: "layers.X.*" -> "midlayer.X.*"
            if num_layers == 1:
                # Single layer: layers.0.foo -> midlayer.foo
                new_k = re.sub(r'^layers\.0\.', 'midlayer.', new_k)
            else:
                # Multi-layer: layers.X.foo -> midlayer.X.foo
                new_k = re.sub(r'^layers\.(\d+)\.', r'midlayer.\1.', new_k)
            remapped_weights[new_k] = v

        new_weights = {}
        for k, v in remapped_weights.items():
            if 'lm_head' not in k:
                new_k = "model." + k
            else:
                self.load_lm_head_from_target = False
                new_k = k
            new_weights[new_k] = v

        if self._use_mla:
            # Use DeepseekV3WeightLoader for proper MLA weight handling
            from .modeling_deepseekv3 import DeepseekV3WeightLoader
            weight_loader = DeepseekV3WeightLoader(self, is_draft_model=False)
            if self.load_lm_head_from_target:
                weight_loader.load_weights(new_weights,
                                           skip_modules=['lm_head'])
            else:
                weight_loader.load_weights(new_weights)
        else:
            if self.load_lm_head_from_target:
                super().load_weights(weights=new_weights,
                                     weight_mapper=weight_mapper,
                                     skip_modules=['lm_head'])
            else:
                super().load_weights(weights=new_weights,
                                     weight_mapper=weight_mapper)

    def load_weights_from_target_model(self,
                                       target_model: torch.nn.Module) -> None:
        if self.model.embed_tokens is None:
            self.model.embed_tokens = target_model.model.embed_tokens
        if self.load_lm_head_from_target:
            self.lm_head = target_model.lm_head

    def apply_eagle3_fc(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """
        Hack for eagle3. We might need to run a matmul to reduce
        the dimensionality of the hidden states on the first pass
        through the draft model. Shape dependent control flow will
        not work with CUDA graphs. So we have hoisted this logic out
        of the forward pass - the pyexecutor will call this function
        before running forward when applicable.
        """
        hidden_states = hidden_states.to(self.model.dtype)

        expected_hidden_size = self.model.hidden_size
        if hidden_states.shape[-1] != expected_hidden_size:
            if self.model.fc_norm is not None:
                chunks = hidden_states.chunk(len(self.model.fc_norm), dim=-1)
                hidden_states = torch.cat([
                    norm(chunk)
                    for norm, chunk in zip(self.model.fc_norm, chunks)
                ],
                                          dim=-1)
            elif self.model._norm_before_fc:
                hidden_states = self.model.input_norm(hidden_states)
            hidden_states = self.model.fc(hidden_states)

        return hidden_states


class MistralLarge3DraftModel(DecoderModel):

    def __init__(
        self,
        model_config: ModelConfig,
        start_layer_idx: int,
        aux_stream_dict: Dict[AuxStreamType, torch.cuda.Stream],
    ) -> None:
        super().__init__(model_config)

        from .modeling_deepseekv3 import DeepseekV3DecoderLayer
        config = model_config.pretrained_config
        self.spec_config = model_config.spec_config
        self.dtype = config.torch_dtype
        self.hidden_size = config.hidden_size
        self.mapping = model_config.mapping
        self.num_layers = model_config.pretrained_config.num_hidden_layers

        self.fc = Linear(
            self.hidden_size * 2,
            config.hidden_size,
            bias=getattr(config, "bias", False),
            dtype=config.torch_dtype,
            quant_config=model_config.get_quant_config(),
        )
        self.layers = nn.ModuleList([
            DeepseekV3DecoderLayer(model_config, start_layer_idx,
                                   aux_stream_dict)
        ])

        self.norm = RMSNorm(hidden_size=config.hidden_size,
                            eps=config.rms_norm_eps,
                            dtype=config.torch_dtype)
        self.embed_tokens = None

    def post_load_weights(self):
        self.layers[0].next_layer_layernorm = self.norm

    def forward(
        self,
        attn_metadata: AttentionMetadata,
        input_ids: torch.LongTensor | None = None,
        position_ids: torch.LongTensor | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        spec_metadata: SpecMetadata | None = None,
        hidden_states: torch.Tensor | None = None,
        all_rank_num_tokens: Optional[List[int]] = None,
    ) -> torch.Tensor:
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError(
                "You cannot specify both input_ids and inputs_embeds at the same time, and must specify either one"
            )

        if inputs_embeds is None:
            assert self.embed_tokens is not None
            inputs_embeds = self.embed_tokens(input_ids).to(self.dtype)

        assert hidden_states is not None

        previous_all_rank_num_tokens = attn_metadata.all_rank_num_tokens
        if all_rank_num_tokens is not None:
            attn_metadata.all_rank_num_tokens = all_rank_num_tokens

        try:
            # NOTE: If hidden states from the target model have to be concatenated,
            # we expect that to happen outside the model definition. This helps us
            # avoid data-dependent control flow and gives us better CUDA graph
            # coverage.
            residual = None
            hidden_states = torch.cat([inputs_embeds, hidden_states], dim=-1)
            hidden_states = self.fc(hidden_states)
            hidden_states, residual = self.layers[0](
                position_ids=position_ids,
                hidden_states=hidden_states,
                attn_metadata=attn_metadata,
                residual=None,
                spec_metadata=spec_metadata)
        finally:
            if all_rank_num_tokens is not None:
                attn_metadata.all_rank_num_tokens = previous_all_rank_num_tokens

        return hidden_states, hidden_states


# We use MistralLarge3 as the base architecture for EAGLE3 draft layers
# NOTE: Class name says "Eagle" not "Eagle3" to match checkpoint naming (e.g., "Mistral-Large-3-675B-Instruct-2512-Eagle")
@register_auto_model("MistralLarge3EagleForCausalLM")
class MistralLarge3EagleForCausalLM(DecoderModelForCausalLM):

    def __init__(
        self,
        model_config: ModelConfig,
        start_layer_idx: int,
        aux_stream_dict: Dict[AuxStreamType, torch.cuda.Stream],
    ):
        draft_vocab_size = model_config.pretrained_config.vocab_size
        super().__init__(MistralLarge3DraftModel(model_config, start_layer_idx,
                                                 aux_stream_dict),
                         config=model_config,
                         hidden_size=model_config.pretrained_config.hidden_size,
                         vocab_size=draft_vocab_size)
        self.load_lm_head_from_target = True

    def forward(
        self,
        attn_metadata: AttentionMetadata,
        input_ids: torch.LongTensor = None,
        position_ids: torch.LongTensor | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        return_context_logits: bool = False,
        spec_metadata: SpecMetadata | None = None,
        hidden_states: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        hidden_states = spec_metadata.get_hidden_states()
        output, _ = self.model(
            input_ids=input_ids,
            attn_metadata=attn_metadata,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            spec_metadata=spec_metadata,
            hidden_states=hidden_states,
        )

        return self.logits_processor.forward(
            output,
            self.lm_head,
            attn_metadata,
            return_context_logits,
        )

    def load_weights(self, weights: Dict, *args, **kwargs):
        from tensorrt_llm._torch.models.checkpoints.mistral.weight_mapper import \
            MistralLarge3WeightMapper
        params_map = kwargs.get("params_map")
        weight_mapper = MistralLarge3WeightMapper()
        if params_map is None:
            params_map = weight_mapper.mistral_llm_mapping

        llm_weights = weight_mapper.rename_by_params_map(weights=weights,
                                                         params_map=params_map)
        from .modeling_deepseekv3 import DeepseekV3WeightLoader
        weight_loader = DeepseekV3WeightLoader(self, is_draft_model=False)
        weight_loader.load_weights(llm_weights, skip_modules=['lm_head'])

    def load_weights_from_target_model(self,
                                       target_model: torch.nn.Module) -> None:
        if self.model.embed_tokens is None:
            self.model.embed_tokens = target_model.model.embed_tokens
        if self.load_lm_head_from_target:
            self.lm_head = target_model.lm_head

    def apply_eagle3_fc(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = hidden_states.to(self.model.dtype)
        return hidden_states


class PARDForCausalLM(nn.Module):
    """Draft model wrapper for PARD (Parallel Draft) speculative decoding.

    See PARDWorker for the full algorithm description.
    """

    def __init__(self, draft_config):
        super().__init__()
        DraftModelClass, _ = get_model_architecture(
            draft_config.pretrained_config)

        # Remove spec_config to prevent recursive spec-dec initialization
        draft_config_no_spec = replace(draft_config,
                                       spec_config=None,
                                       lm_head_gather_output=False)
        # ModelConfig.extra_attrs is init=False, so dataclasses.replace() does
        # not preserve the shared custom-op registries.
        draft_config_no_spec.extra_attrs = draft_config.extra_attrs

        # Weights will be loaded later by ModelLoader.load_draft_weights()
        self.draft_model_full = DraftModelClass(draft_config_no_spec)
        self.model = self.draft_model_full.model
        self.lm_head = self.draft_model_full.lm_head

        # Required by weight mappers
        self.model_config = draft_config_no_spec
        self.config = draft_config_no_spec.pretrained_config

        # Fall back: pard_token -> mask_token_id -> vocab_size
        pretrained_config = draft_config.pretrained_config
        self.mask_token_id = getattr(
            pretrained_config, 'pard_token',
            getattr(pretrained_config, 'mask_token_id',
                    pretrained_config.vocab_size))
        logger.info(
            f"PARD draft model initialized with mask_token_id: {self.mask_token_id}"
        )

        self.logits_processor = None  # Set by caller after construction

    def load_weights(self, weights: Dict, weight_mapper=None, **kwargs):
        """Load weights into the PARD draft model."""
        self.draft_model_full.load_weights(weights=weights,
                                           weight_mapper=weight_mapper,
                                           **kwargs)

    def forward(
        self,
        attn_metadata,
        input_ids: torch.LongTensor = None,
        position_ids: torch.LongTensor | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        return_context_logits: bool = False,
        spec_metadata=None,
        hidden_states: torch.Tensor | None = None,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hidden_states_out = self.model(
            input_ids=input_ids,
            attn_metadata=attn_metadata,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            spec_metadata=spec_metadata,
            **kwargs,
        )

        return hidden_states_out, hidden_states_out


class MTPForCausalLM(nn.Module):

    def __init__(
        self,
        model_config: ModelConfig[PretrainedConfig],
        start_layer_idx: int = 0,
        lm_head: nn.Module = None,
        model: nn.Module = None,
    ) -> None:
        super().__init__()
        self.model_config = model_config
        self.config = model_config.pretrained_config
        self.start_layer_idx = start_layer_idx
        spec_config = model_config.spec_config
        # Import here to avoid circular import
        model_type = model_config.pretrained_config.model_type
        mtp_layer = None
        lm_head_quant_config = None
        # Whether the MTP layer's forward takes the draft loop's deferred
        # ``kv_lens_increment``.
        folds_kv_lens_increment = False
        # A target model that owns its MTP layer class (a Modeling V2
        # target, for example) names it, and the drafter builds that class
        # instead of the built-in one registered for the model type.
        owned_mtp_layer = getattr(model, "mtp_layer_cls", None)
        match model_type:
            case _ if owned_mtp_layer is not None:
                mtp_layer = owned_mtp_layer
            case "glm4_moe":
                from .modeling_glm import Glm4MTP
                mtp_layer = Glm4MTP
            case "deepseek_v3" | "deepseek_v32" | "glm_moe_dsa":
                from .modeling_deepseekv3 import DeepseekV3MTP
                mtp_layer = DeepseekV3MTP
            case "exaone_moe":
                from .modeling_exaone_moe import ExaoneMoeMTP
                mtp_layer = ExaoneMoeMTP
            case "nemotron_h" | "nemotron_h_puzzle":
                from .modeling_nemotron_h import NemotronHMTP
                mtp_layer = NemotronHMTP
            case "qwen3_next" | "qwen3_5_text" | "qwen3_5_moe_text":
                from .modeling_qwen3_next import Qwen3NextMTP
                mtp_layer = Qwen3NextMTP
                folds_kv_lens_increment = True
            case "qwen4_exp_text":
                from .modeling_qwen4_exp import Qwen4ExpMTP
                mtp_layer = Qwen4ExpMTP
            case "step3p7" | "step3p5":
                from .modeling_step3p7 import Step3p7MTP
                mtp_layer = Step3p7MTP
            case "deepseek_v4":
                from .modeling_deepseekv4 import DeepseekV4MTP
                mtp_layer = DeepseekV4MTP
            case "glm5_next" | "glm5_next_text":
                from .modeling_glm5_next import Glm5NextMTP
                mtp_layer = Glm5NextMTP
            case _:
                raise ValueError(
                    f"Model type {model_type} not supported for MTP")

        # Optional layer capabilities: whether its forward takes pass 0's
        # ``kept_rows``, and whether the target's recurrent-state promotion
        # may run beside the draft loop.
        takes_kept_rows = getattr(mtp_layer, "takes_kept_rows",
                                  lambda _: False)(model_config)
        promotes_target_state_beside = getattr(mtp_layer,
                                               "promotes_target_state_beside",
                                               lambda _: False)(model_config)

        if (spec_config.uses_replacement_heads
                and getattr(mtp_layer, "uses_shared_lm_head", True)):
            if model_config.quant_config_dict is not None:
                lm_head_quant_config = model_config.quant_config_dict.get(
                    "lm_head")
            elif (model_config.quant_config.quant_algo is not None
                  and DecoderModelForCausalLM._checkpoint_has_lm_head_scale(
                      model_config,
                      checkpoint_dir=str(spec_config.speculative_model))):
                lm_head_quant_config = model_config.quant_config
            if model_config.quant_config.is_module_excluded_from_quantization(
                    "lm_head"):
                lm_head_quant_config = None

        spec_dec_mode = spec_config.spec_dec_mode
        assert spec_dec_mode.is_mtp_one_model()
        checkpoint_mtp_num_layers = model_config.pretrained_config.num_nextn_predict_layers
        if spec_dec_mode.is_mtp_eagle_one_model():
            mtp_num_layers = 1
            mtp_repeat_count = spec_config.max_draft_len
        else:
            mtp_num_layers = min(spec_config.max_draft_len,
                                 checkpoint_mtp_num_layers)
            mtp_repeat_count = 1

        moe_load_balancer_set_repeated_for_next_layer(mtp_repeat_count)

        self.mtp_layers = nn.ModuleList([
            mtp_layer(model_config, layer_idx + start_layer_idx,
                      model.aux_stream_dict)
            for layer_idx in range(mtp_num_layers)
        ])
        self.folds_kv_lens_increment = folds_kv_lens_increment
        self.takes_kept_rows = takes_kept_rows
        self.promotes_target_state_beside = promotes_target_state_beside
        # Whether draft step 0 reads prompt-embedding rows: only the MTP-Eagle
        # loop hands them to a layer that declares it takes them.
        self.takes_prompt_embeds_rows = (
            spec_dec_mode.is_mtp_eagle_one_model()
            and getattr(mtp_layer, "takes_prompt_embeds_rows", False))
        dwdp_manager = get_global_dwdp_manager()
        if dwdp_manager is not None and mtp_repeat_count > 1:
            for layer_idx in range(mtp_num_layers):
                dwdp_manager.add_repeated_layer(layer_idx + start_layer_idx)
        self.owns_lm_head = lm_head_quant_config is not None
        if self.owns_lm_head:
            if getattr(model_config.pretrained_config, "tie_word_embeddings",
                       False):
                raise ValueError(
                    "A quantized replacement MTP head cannot tie embeddings")
            if (model_config.mapping.enable_attention_dp
                    and model_config.mapping.enable_lm_head_tp_in_adp):
                raise ValueError("Quantized replacement MTP LM heads require "
                                 "enable_lm_head_tp_in_adp=False")
            self.lm_head = LMHead(
                model_config.pretrained_config.vocab_size,
                model_config.pretrained_config.hidden_size,
                dtype=model_config.pretrained_config.torch_dtype,
                mapping=model_config.mapping,
                tensor_parallel_mode=TensorParallelMode.COLUMN,
                gather_output=model_config.lm_head_gather_output,
                reduce_output=False,
                use_custom_cublas_mm=getattr(lm_head, "use_custom_cublas_mm",
                                             False),
                quant_config=lm_head_quant_config,
            )
        else:
            self.lm_head = lm_head
        self.embed_tokens = model.embed_tokens

    def _quantization_named_modules(self) -> Iterator[tuple[str, nn.Module]]:
        for name, module in self.named_modules():
            if name.startswith("mtp_layers."):
                _, layer_idx, *suffix = name.split(".")
                prefix = f"model.layers.{self.start_layer_idx + int(layer_idx)}"
                yield ".".join([prefix, *suffix]), module
            elif self.owns_lm_head and (name == "lm_head"
                                        or name.startswith("lm_head.")):
                yield name, module

    def apply_quant_config(self) -> None:
        apply_layerwise_quant_config(self.model_config,
                                     self._quantization_named_modules())
        apply_quant_config_exclude_modules(self.model_config,
                                           self._quantization_named_modules())


def _draft_moe_selection(
    model_config: ModelConfig,
    spec_config: object,
    *,
    load_balancer: Optional[MoeLoadBalancerConfigType],
) -> Optional[MoESelection]:
    """``MoESelection.for_draft`` for the target ``model_config``.

    ``load_balancer`` is the EPLB config the draft's MoE layers register into
    when they share the target's balancer, else None. Every caller passes it,
    so that each draft path states whether it shares the balancer.
    """
    target_pinned = model_config.moe_tactic is not None
    return MoESelection.for_draft(spec_config,
                                  target_pinned=target_pinned,
                                  load_balancer=load_balancer)


def _draft_loader_moe_kwargs(
        model_config: ModelConfig, draft_moe_selection: Optional[MoESelection]
) -> Dict[str, Optional[str]]:
    """The MoE kwargs that load a separate draft checkpoint for ``draft_moe_selection``.

    With ``draft_moe_selection`` None the draft inherits the target's resolved
    literal. A separate checkpoint never inherits a tactic, which names the
    target's implementations: when ``moe_config.tactic`` is set,
    ``_draft_moe_selection`` returns an AUTO selection instead of None.
    """
    selection = draft_moe_selection or MoESelection(
        backend=model_config.moe_backend)
    return selection.loader_kwargs()


def _copy_model_config_with_moe_selection(
    model_config: ModelConfig,
    selection: MoESelection,
    quant_config: Optional[QuantConfig] = None,
    layer_quant_overrides: Optional[Dict[str, QuantConfig]] = None,
) -> ModelConfig:
    """Copy a ModelConfig and resolve ``selection`` against its own weights.

    ``quant_config`` describes the copied layers when they are not quantized
    as the checkpoint is globally. ``layer_quant_overrides`` replaces
    ``quant_config_dict`` entries in a dict the copy owns, so the original's
    is untouched. The copy drops any implementation the target pinned through
    ``moe_config.tactic``.
    """
    architectures = getattr(model_config.pretrained_config, "architectures",
                            None) or []
    # An explicit quant_config describes the copied layers alone, so the
    # checkpoint's other layer formats must not widen a tactic's family.
    resolved_moe_backend = selection.resolve_backend(
        architectures[0] if architectures else "",
        model_config.quant_config if quant_config is None else quant_config,
        model_config.quant_config_dict if quant_config is None else None)
    changes = {
        "moe_backend": resolved_moe_backend,
        "moe_tactic": selection.tactic,
    }
    if layer_quant_overrides:
        changes["quant_config_dict"] = {
            **(model_config.quant_config_dict or {}),
            **layer_quant_overrides
        }
    return model_config.copy_with(**changes)


# The formats MXFP4 expert weights run as. The checkpoint stores MXFP4 alone;
# the MoE selection picks the format (moe_resolution.mxfp4_quant_algo).
_MXFP4_RUN_FORMATS = frozenset({
    QuantAlgo.W4A8_MXFP4_MXFP8,
    QuantAlgo.W4A8_MXFP4_FP8,
    QuantAlgo.W4A16_MXFP4,
})


def _mxfp4_run_quant_config(model_config: ModelConfig, selection: MoESelection,
                            quant_config: QuantConfig) -> QuantConfig:
    """``quant_config`` running in the MXFP4 format ``selection`` picks.

    Checkpoint parsing writes the format the target's selection picks, so a
    draft that selects for itself picks again. A format outside
    ``_MXFP4_RUN_FORMATS`` is the checkpoint's and is returned as is.
    """
    if quant_config.quant_algo not in _MXFP4_RUN_FORMATS:
        return quant_config
    if selection.tactic is None:
        # AUTO names its implementations only once resolved.
        architectures = getattr(model_config.pretrained_config, "architectures",
                                None) or []
        selection = MoESelection(backend=selection.resolve_backend(
            architectures[0] if architectures else "", quant_config))
    quant_algo = ModelConfig.get_mxfp4_quant_algo(**selection.loader_kwargs())
    if quant_algo is None or quant_algo == quant_config.quant_algo:
        return quant_config
    run_quant_config = quant_config.model_copy(
        update={"quant_algo": quant_algo})
    # model_copy keeps the cached quant modes derived from the stored format.
    run_quant_config.__dict__.pop("quant_mode", None)
    run_quant_config.__dict__.pop("layer_quant_mode", None)
    return run_quant_config


def _get_mtp_moe_quant_config(model_config: ModelConfig,
                              layer_idx: int) -> QuantConfig:
    """Return the routed-expert quant config for an embedded MTP layer.

    The first constructed MTP layer represents all MTP layers when resolving
    AUTO because they share one backend setting. Experts the checkpoint
    excludes from quantization, or a MIXED_PRECISION checkpoint lists no entry
    for, are unquantized, as the MTP layers build them.
    """
    global_quant_config = model_config.quant_config
    unquantized = QuantConfig(
        kv_cache_quant_algo=global_quant_config.kv_cache_quant_algo)
    # Exclusion wins over a per-layer entry, as in moe_experts_quant_config.
    for module in (f"model.layers.{layer_idx}",
                   f"model.layers.{layer_idx}.mlp.experts"):
        if global_quant_config.is_module_excluded_from_quantization(module):
            return unquantized

    layer_quant_configs = model_config.quant_config_dict or {}
    prefixes = [f"model.layers.{layer_idx}."]
    num_hidden_layers = getattr(model_config.pretrained_config,
                                "num_hidden_layers", None)
    if num_hidden_layers is not None and layer_idx >= num_hidden_layers:
        prefixes.append(f"mtp.layers.{layer_idx - num_hidden_layers}.")

    for prefix in prefixes:
        quant_config = layer_quant_configs.get(f"{prefix}mlp.experts")
        if quant_config is not None:
            return quant_config
    for prefix in prefixes:
        for name, quant_config in layer_quant_configs.items():
            if name.startswith(prefix) and ".experts" in name:
                return quant_config
    if global_quant_config.quant_algo == QuantAlgo.MIXED_PRECISION:
        # MIXED_PRECISION lists every quantized module.
        return unquantized
    return global_quant_config


def _mtp_experts_modules(quant_config_dict: Dict[str, QuantConfig],
                         start_layer_idx: int) -> List[str]:
    """The experts modules of MTP layers, numbered from ``start_layer_idx``,
    that ``quant_config_dict`` has entries for, by the module name the layers
    look their experts up by (``layerwise_moe_quant_config``): an entry of the
    module itself or of a per-expert key below it."""
    modules = []
    for name in quant_config_dict:
        segments = name.split(".")
        if (len(segments) > 3 and segments[:2] == ["model", "layers"]
                and segments[2].isdigit()
                and int(segments[2]) >= start_layer_idx
                and "experts" in segments[3:]):
            module = ".".join(segments[:segments.index("experts") + 1])
            if module not in modules:
                modules.append(module)
    return modules


def _copy_mtp_model_config_with_moe_selection(
        mtp_model_config: ModelConfig, selection: MoESelection,
        start_layer_idx: int) -> ModelConfig:
    """Copy the config of MTP layers numbered from ``start_layer_idx`` and
    resolve ``selection`` against their routed experts' format.

    MXFP4 experts run in the format ``selection`` picks
    (``_mxfp4_run_quant_config``), which the copy's own ``quant_config_dict``
    records for the experts module of every MTP layer it has entries for; any
    other format is the checkpoint's. ``selection`` is resolved against the
    format the layers are then built in.
    """
    mtp_quant_config = _get_mtp_moe_quant_config(mtp_model_config,
                                                 start_layer_idx)
    layer_quant_overrides = None
    # The MXFP4 run format is written per layer, so only a per-layer map can
    # carry the one the draft's selection picks.
    if mtp_model_config.quant_config_dict is not None:
        run_quant_config = _mxfp4_run_quant_config(mtp_model_config, selection,
                                                   mtp_quant_config)
        if run_quant_config is not mtp_quant_config:
            # An entry of the module itself is what a layer reads first, so it
            # overrides per-expert entries below it too.
            layer_quant_overrides = {
                module: run_quant_config
                for module in _mtp_experts_modules(
                    mtp_model_config.quant_config_dict, start_layer_idx)
            }
            if layer_quant_overrides:
                mtp_quant_config = run_quant_config
    return _copy_model_config_with_moe_selection(
        mtp_model_config,
        selection,
        quant_config=mtp_quant_config,
        layer_quant_overrides=layer_quant_overrides)


def _enable_trtllm_moe_preload_for_draft(model: nn.Module,
                                         moe_backend: str) -> None:
    """Preserve TRTLLM-Gen's serial weight-loading order for draft-only use."""
    preload_weight_modules = getattr(model, "preload_weight_modules", None)
    if moe_backend != "TRTLLM" or preload_weight_modules is None:
        return
    for module_name in ("experts", "routing_method", "all_reduce"):
        if module_name not in preload_weight_modules:
            preload_weight_modules.append(module_name)


def external_drafter_config_kwargs(model_config, spec_config) -> dict:
    """`ModelConfig.from_pretrained` kwargs for a one-model external drafter.

    The drafter is a separate checkpoint, so it gets its own `ModelConfig`; the
    kwargs below are the execution-layout properties it must inherit from the
    target engine it runs inside.

    `moe_load_balancer` is propagated for DSpark ONLY. DSpark's draft stages are
    full DeepSeek-V4 blocks sharing the target's expert topology and layer-index
    namespace (`layer_idx = num_hidden_layers + stage_id`), so they can register
    into the target's EPLB manager. Other external drafters (PARD, DFlash,
    draft-target) are independent checkpoints whose expert topology and layer
    numbering need not match the target's, and whose EPLB configs would therefore
    be keyed against a different namespace -- do not generalize this without
    designing a per-drafter EPLB config domain and layer identity first.
    """
    # Only the embedded DSpark draft shares the target's EPLB namespace (its
    # stages are target decoder blocks registered into the target's balancer).
    # A standalone DSpark drafter is an independent checkpoint, so it falls
    # under the "other external drafters" rule above.
    shares_load_balancer = (spec_config.spec_dec_mode.is_dspark()
                            and spec_config.draft_is_embedded_in_target)
    load_balancer = (model_config.moe_load_balancer
                     if shares_load_balancer else None)
    draft_moe_selection = _draft_moe_selection(model_config,
                                               spec_config,
                                               load_balancer=load_balancer)
    if (shares_load_balancer and draft_moe_selection is not None
            and draft_moe_selection.tactic is not None):
        # The embedded draft loads the target checkpoint, whose expert map
        # describes the main layers, not the draft stages a draft tactic pins.
        # DSv4DSparkDraftModel resolves the tactic against the stages' entries,
        # so load the checkpoint as an AUTO draft selection would.
        draft_moe_selection = MoESelection(
            backend=auto_moe_backend_for_load_balancer(load_balancer))
    kwargs = dict(
        trust_remote_code=True,
        attn_backend=model_config.attn_backend,
        **_draft_loader_moe_kwargs(model_config, draft_moe_selection),
        # The drafter runs on every row; keep it TP where the TP group shares
        # requests (helix + attention DP at tp_size 1).
        mapping=model_config.mapping.mapping_for_full_rows(),
        spec_config=None,  # Avoid recursive spec-dec
        max_num_tokens=model_config.max_num_tokens,
        moe_max_num_tokens=model_config.moe_max_num_tokens,
        use_cute_dsl_blockscaling_mm=model_config.use_cute_dsl_blockscaling_mm,
        # The user's value, NOT the engine's: py_executor_creator raises it past
        # this and never writes back, so drafters read _runtime_position_ceiling.
        # None sizes position tables from max_position_embeddings: 1M for K3.
        max_seq_len=model_config.max_seq_len,
        # Only MegaMoE ignores the engine flag and overrides on a draft.
        is_speculative_draft=True,
        use_low_precision_moe_combine=model_config.
        use_low_precision_moe_combine,
        # Only matching layouts and combine formats share bucket workspaces.
        megamoe_fuse_shared_expert=model_config.megamoe_fuse_shared_expert,
    )
    if shares_load_balancer:
        kwargs["moe_load_balancer"] = load_balancer
    return kwargs


@register_draft_model(SpeculativeDecodingMode.EAGLE3_ONE_MODEL)
def _build_eagle3_one_model_draft(model_config, draft_config, lm_head, model):
    """Build the EAGLE3 one-model drafter for the configured draft arch."""
    eagle3_model_arch = model_config.spec_config.eagle3_model_arch
    if eagle3_model_arch == "llama3":
        # Eagle3ForCausalLM handles both Llama3 and DeepSeekV3 architectures
        return Eagle3ForCausalLM(
            draft_config, model_config.pretrained_config.num_hidden_layers)
    elif eagle3_model_arch == "mistral_large3":
        return MistralLarge3EagleForCausalLM(
            draft_config, model_config.pretrained_config.num_hidden_layers,
            model.aux_stream_dict)
    else:
        raise ValueError(
            f"Unsupported eagle3 model architecture: {eagle3_model_arch}")


@register_draft_model(SpeculativeDecodingMode.MTP)
@register_draft_model(SpeculativeDecodingMode.MTP_EAGLE_ONE_MODEL)
def _build_mtp_one_model_draft(model_config, draft_config, lm_head, model):
    """Build the one-model MTP drafter (vanilla MTP and MTP-Eagle share it)."""
    mtp_model_config = draft_config if draft_config is not None else model_config
    spec_config = model_config.spec_config
    embedded_nemotron_h = (draft_config is None
                           and model_config.pretrained_config.model_type
                           in {"nemotron_h", "nemotron_h_puzzle"})
    # The MTP layers register into the target's load balancer.
    draft_moe_selection = _draft_moe_selection(
        model_config, spec_config, load_balancer=model_config.moe_load_balancer)
    if draft_moe_selection is not None:
        mtp_model_config = _copy_mtp_model_config_with_moe_selection(
            mtp_model_config, draft_moe_selection,
            model_config.pretrained_config.num_hidden_layers)
        if embedded_nemotron_h and ((mtp_model_config.moe_backend == "VANILLA")
                                    != (model_config.moe_backend == "VANILLA")):
            raise ValueError(
                "Nemotron-H embedded MTP layers must run VANILLA exactly when "
                "the target does, because the target's checkpoint weight "
                "mapper lays out VANILLA expert weights differently from every "
                "other backend. "
                f"speculative_config selects {mtp_model_config.moe_backend} "
                f"while the target runs {model_config.moe_backend}.")
        _enable_trtllm_moe_preload_for_draft(model,
                                             mtp_model_config.moe_backend)
    if mtp_model_config.moe_backend == "MEGAMOE_CUTEDSL":
        mtp_model_config = mtp_model_config.copy_with(is_speculative_draft=True)
    return MTPForCausalLM(mtp_model_config,
                          model_config.pretrained_config.num_hidden_layers,
                          lm_head, model)


@register_draft_model(SpeculativeDecodingMode.PARD)
def _build_pard_draft(model_config, draft_config, lm_head, model):
    """Build the PARD drafter."""
    return PARDForCausalLM(draft_config)


@register_draft_model(SpeculativeDecodingMode.DRAFT_TARGET_ONE_MODEL)
def _build_draft_target_one_model_draft(model_config, draft_config, lm_head,
                                        model):
    """Build the one-model draft-target drafter from its own checkpoint."""
    # Keep the draft LM head vocab-sharded so greedy draft sampling uses the
    # lighter TP gather (see SpecWorkerBase.greedy_sample_draft_with_tp_gather).
    was_frozen = draft_config._frozen
    draft_config._frozen = False
    draft_config.lm_head_gather_output = False
    draft_config._frozen = was_frozen
    return AutoModelForCausalLM.from_config(draft_config)


def get_draft_model(model_config, draft_config, lm_head, model):
    """Construct the draft model for the configured speculative-decoding mode.

    Dispatch is registry-based: each mode's builder lives next to the draft
    model it constructs and registers itself via ``@register_draft_model``, so
    this function never imports a concrete draft implementation (which is what
    used to force a lazy import for DSpark, whose provider imports back into
    this module through modeling_deepseekv4).

    Args:
        model_config: the target engine's ``ModelConfig``, carrying spec_config.
        draft_config: the drafter's own ``ModelConfig``, or None when the mode
            builds its draft from the target config alone.
        lm_head: the target's LM head, shared by the one-model MTP drafter.
        model: the target model, for drafters reusing its aux streams.

    Returns:
        The draft ``nn.Module`` for this mode.
    """
    assert getattr(model_config, 'spec_config', None) is not None
    spec_config = model_config.spec_config
    spec_dec_mode = spec_config.spec_dec_mode
    # An external draft model is loaded straight from its own checkpoint, so it
    # has no mode-specific builder to register: this stays an explicit pre-check
    # ahead of the registry lookup rather than becoming a registry key.
    #
    # No mode guard is needed. `uses_external_draft_model` already implies
    # `is_mtp_one_model()` (llm_args), which is disjoint from every other mode,
    # so this branch cannot divert a drafter that a builder would have claimed.
    # Pinned by test_draft_model_registry.py::
    # test_external_draft_model_bypasses_the_registry.
    if spec_config.uses_external_draft_model:
        if draft_config is None:
            raise ValueError(
                "MTP speculative decoding with an external draft model requires "
                "its model config.")
        return AutoModelForCausalLM.from_config(draft_config)
    builder = get_registered_draft_model_builder(spec_dec_mode)
    if builder is None:
        raise NotImplementedError(
            f"get_draft_model does not support speculative decoding mode {spec_dec_mode}."
        )
    return builder(model_config, draft_config, lm_head, model)


def drafter_hidden_extra_attrs(
        model_cls: type, spec_config: object,
        draft_config: Optional[ModelConfig]) -> Tuple[str, ...]:
    """The target's ``extra_attrs`` keys to hide while its drafter is built:
    the model's ``target_only_extra_attrs`` when the drafter comes from
    another checkpoint (an Eagle3 head, an external MTP or PARD /
    draft-target drafter; its ``draft_config`` shares the target's
    ``extra_attrs``), none for the target's own MTP layers (no
    ``draft_config``, or replacement MTP heads of the same architecture).

    Args:
        model_cls: The target model class.
        spec_config: The speculative config.
        draft_config: The drafter's config, or None.

    Returns:
        The keys to hide (possibly empty).
    """
    if draft_config is None or spec_config.uses_replacement_heads:
        return ()
    return tuple(model_cls.target_only_extra_attrs)


@contextlib.contextmanager
def hidden_extra_attrs(extra_attrs: Dict, keys: Tuple[str,
                                                      ...]) -> Iterator[None]:
    """Remove ``keys`` from ``extra_attrs`` for the block and put back the
    values they had (also when the block raises).

    Args:
        extra_attrs: A model config's ``extra_attrs``.
        keys: The keys to hide; absent ones are skipped.

    Yields:
        None.
    """
    saved = {key: extra_attrs.pop(key) for key in keys if key in extra_attrs}
    try:
        yield
    finally:
        extra_attrs.update(saved)


def _key_exchange_max_rows(model_config: ModelConfig) -> int:
    """Rows the TP key exchange of a one-model speculative worker is sized for.

    The exchange takes the target rows (at most ``tokens_per_gen_step`` per
    request: one per context request, the verified window per generation
    request, PARD's 2K) and the draft rows (one per request and draft step, K
    per request for a block drafter); a launch with more rows takes the NCCL
    path of the same decision. Bounded by ``max_num_tokens``; without a known
    batch bound (only Eagle and MTP configs carry ``_max_batch_size``), sized
    by ``max_num_tokens``.
    """
    spec_config = model_config.spec_config
    max_rows = model_config.max_num_tokens
    max_batch_size = getattr(spec_config, "_max_batch_size", None)
    if max_batch_size:
        max_rows = min(max_rows,
                       max_batch_size * spec_config.tokens_per_gen_step)
    return max_rows


def _logits_processor_supports_fused_target_head(
        logits_processor: object) -> bool:
    """Whether ``logits_processor`` invokes ``lm_head(x)`` once on a 2-D
    ``[rows, hidden]`` input and returns its output untouched (no post-projection edits)."""
    return (type(logits_processor) is LogitsProcessor or bool(
        getattr(logits_processor, "supports_fused_target_head", False)))


class SpecDecOneEngineForCausalLM(DecoderModelForCausalLM[TModel, TConfig],
                                  Generic[TModel, TConfig]):

    # Set per instance from supports_spec_decode_fast_paths in __init__.
    spec_decode_fast_paths: bool = False
    # Declared by the model: under the fast paths, temperature rows of the TP
    # key exchange draw Gumbel noise four entries per Philox call (another
    # noise stream; TPKeyExchange fast_gumbel).
    spec_decode_fast_gumbel: ClassVar[bool] = False
    # Declared by the model: under the fast paths, the TP key exchange's
    # argmax splits rows by its row-split bounds (TPKeyExchange
    # argmax_row_split; same tokens, another launch shape).
    spec_decode_argmax_row_split: ClassVar[bool] = False
    # Declared by the model: its step-loop hooks under the fast paths (None:
    # the defaults).
    spec_decode_fast_path_runtime_hooks: ClassVar[Optional[RuntimeHooks]] = None
    # Declared by the model: ``extra_attrs`` keys its construction writes for
    # its own modules, hidden while a drafter from another checkpoint is built
    # (drafter_hidden_extra_attrs).
    target_only_extra_attrs: ClassVar[Tuple[str, ...]] = ()

    @property
    def runtime_hooks(self) -> Optional[RuntimeHooks]:
        """The model's ``spec_decode_fast_path_runtime_hooks`` under the fast
        paths, else None."""
        return (self.spec_decode_fast_path_runtime_hooks
                if self.spec_decode_fast_paths else None)

    @classmethod
    def supports_spec_decode_fast_paths(cls, model_config: ModelConfig) -> bool:
        """Whether one-engine speculative decoding of this model takes the
        fast paths (``spec_decode_fast_paths``): greedy and temperature-only
        tokens of vocabulary-sharded logits through the TP key exchange, the
        temperature-only CUDA graph variant, the overlap loop on the execution
        stream, the hoisted position ids, the MTP-Eagle draft loop's step-0
        epilogue and the recorded steady decode-step prepare. A model enables
        them where they are validated."""
        return False

    @classmethod
    def supports_ragged_verification(cls, model_config: ModelConfig) -> bool:
        """Whether this target verifies a different number of draft tokens for
        each request of a step, which DSpark confidence scheduling relies on.
        A model enables it for the configurations where it is validated."""
        return False

    def __init__(self,
                 model: TModel,
                 model_config: ModelConfig[TConfig],
                 hidden_size: int | None = None,
                 vocab_size: int | None = None) -> None:
        # Composite configs (e.g. vision-language wrappers) may not expose
        # hidden_size/vocab_size at the top level; callers can pass the
        # text-config values explicitly.
        if hidden_size is None:
            hidden_size = model_config.pretrained_config.hidden_size
        if vocab_size is None:
            vocab_size = model_config.pretrained_config.vocab_size
        super().__init__(model,
                         config=model_config,
                         hidden_size=hidden_size,
                         vocab_size=vocab_size)
        self.draft_model = None
        self.draft_config = None
        self.spec_worker = None
        self.use_separate_draft_kv_cache = False
        spec_config = getattr(model_config, 'spec_config', None)
        self.spec_config = spec_config
        self.spec_decode_fast_paths = False
        key_exchange = None
        if spec_config and spec_config.spec_dec_mode.use_one_engine():
            self.spec_decode_fast_paths = self.supports_spec_decode_fast_paths(
                model_config)
            if self.spec_decode_fast_paths:
                # Greedy tokens of vocabulary-sharded draft / target logits
                # come from one peer-memory key exchange per step (TP groups
                # only; None elsewhere).
                from ..distributed import ll_exchange
                key_exchange = ll_exchange.create_tp_key_exchange(
                    model_config.mapping,
                    _key_exchange_max_rows(model_config),
                    fast_gumbel=self.spec_decode_fast_gumbel,
                    argmax_row_split=self.spec_decode_argmax_row_split)
            # Only create draft_model for modes MTP, Eagle3 (not SA)
            if not spec_config.spec_dec_mode.is_sa():
                if spec_config.spec_dec_mode.is_eagle3_one_model():
                    # Of the Eagle3 drafts, only the Mistral one registers into
                    # the target's load balancer.
                    shares_load_balancer = (
                        spec_config.eagle3_model_arch == "mistral_large3")
                    draft_moe_selection = _draft_moe_selection(
                        model_config,
                        spec_config,
                        load_balancer=(model_config.moe_load_balancer
                                       if shares_load_balancer else None))
                    draft_loader_moe_kwargs = _draft_loader_moe_kwargs(
                        model_config, draft_moe_selection)
                    if spec_config.eagle3_model_arch == "mistral_large3":
                        from tensorrt_llm._torch.models.checkpoints.mistral.config_loader import \
                            MistralConfigLoader
                        self.draft_config = MistralConfigLoader().load(
                            spec_config.speculative_model,
                            mapping=model_config.mapping.mapping_for_full_rows(
                            ),
                            is_speculative_draft=True,
                            **draft_loader_moe_kwargs,
                            moe_max_num_tokens=model_config.moe_max_num_tokens,
                            max_num_tokens=model_config.max_num_tokens,
                            moe_load_balancer=model_config.moe_load_balancer,
                            skip_create_weights_in_init=True,
                        )
                        if draft_moe_selection is not None:
                            # Unlike ModelConfig.from_pretrained, the Mistral
                            # loader does not resolve AUTO after loading quant
                            # metadata. Resolve the selection against the draft
                            # config now, before constructing any draft modules;
                            # a tactic resolves to the family the loader
                            # already derived.
                            self.draft_config = _copy_model_config_with_moe_selection(
                                self.draft_config, draft_moe_selection)
                    elif spec_config.eagle3_model_arch == "llama3":
                        self.draft_config = ModelConfig.from_pretrained(
                            model_config.spec_config.speculative_model,
                            trust_remote_code=True,
                            attn_backend=model_config.attn_backend,
                            is_speculative_draft=True,
                            **draft_loader_moe_kwargs,
                            mapping=model_config.mapping.mapping_for_full_rows(
                            ),
                            spec_config=model_config.spec_config,
                            max_num_tokens=model_config.max_num_tokens,
                            moe_max_num_tokens=model_config.moe_max_num_tokens)
                    else:
                        raise ValueError(
                            f"Unsupported eagle3 model architecture for draft model: {spec_config.eagle3_model_arch}"
                        )
                    self.draft_config.extra_attrs = model_config.extra_attrs
                    _set_draft_kv_cache_quant_algo(self.draft_config,
                                                   model_config)

                elif spec_config.uses_external_draft_model:
                    self.draft_config = ModelConfig.from_pretrained(
                        spec_config.speculative_model,
                        trust_remote_code=True,
                        attn_backend=model_config.attn_backend,
                        is_speculative_draft=True,
                        **_draft_loader_moe_kwargs(
                            model_config,
                            _draft_moe_selection(model_config,
                                                 spec_config,
                                                 load_balancer=None)),
                        mapping=model_config.mapping.mapping_for_full_rows(),
                        spec_config=None,
                        max_num_tokens=model_config.max_num_tokens,
                        moe_max_num_tokens=model_config.moe_max_num_tokens)
                    self.draft_config.extra_attrs = model_config.extra_attrs
                    _set_draft_kv_cache_quant_algo(self.draft_config,
                                                   model_config)
                    self.draft_config.extra_attrs[
                        _SPECULATIVE_POSITION_HEADROOM] = (
                            2 * spec_config.tokens_per_gen_step)

                elif spec_config.spec_dec_mode.is_external_drafter():
                    self.draft_config = ModelConfig.from_pretrained(
                        model_config.spec_config.speculative_model,
                        **external_drafter_config_kwargs(
                            model_config, spec_config))
                    self.draft_config.extra_attrs = model_config.extra_attrs
                    _set_draft_kv_cache_quant_algo(self.draft_config,
                                                   model_config)

                elif spec_config.uses_replacement_heads:
                    self.draft_config = _replacement_mtp_model_config(
                        model_config)

                self.use_separate_draft_kv_cache = should_use_separate_draft_kv_cache(
                    spec_config)

                # A drafter of another checkpoint shares extra_attrs: it must
                # not build the target's declared decode kernels.
                with hidden_extra_attrs(
                        model_config.extra_attrs,
                        drafter_hidden_extra_attrs(type(self), spec_config,
                                                   self.draft_config)):
                    self.draft_model = get_draft_model(model_config,
                                                       self.draft_config,
                                                       self.lm_head, self.model)
                if spec_config.uses_replacement_heads:
                    self.draft_config = self.draft_model.model_config
                if self.draft_model is not None:
                    self.epilogue.append(self.draft_model)
                if (spec_config.spec_dec_mode.is_parallel_draft()
                    ) and self.draft_model is not None:
                    self.draft_model.logits_processor = self.logits_processor

            # spec_worker is created for all one-engine modes (MTP, Eagle3, SA)
            self.spec_worker = get_spec_worker(
                model_config.spec_config,
                model_config,
                model_config.mapping.mapping_for_full_rows(),
                use_separate_draft_kv_cache=self.use_separate_draft_kv_cache,
                key_exchange=key_exchange,
                spec_decode_fast_paths=self.spec_decode_fast_paths)
            if self.spec_worker is not None:
                self._enable_vocab_parallel_argmax(model_config, key_exchange)
                # Cache the static draft->target vocab map now that the draft
                # model is loaded, so workers read self._d2t instead of probing
                # draft_model.model.d2t on every forward.
                self.spec_worker.set_draft_model(self.draft_model)
                self.spec_worker.set_target_model(self)
                self.epilogue.append(self.spec_worker)
        self.layer_idx = -1

    def _enable_vocab_parallel_argmax(self, model_config: ModelConfig,
                                      key_exchange) -> None:
        """Let the spec worker take its greedy target and draft tokens from
        vocabulary-sharded logits (cross-rank argmax, no logits all-gather)
        where the worker and the LM head allow it, unless
        ``TLLM_SPEC_VOCAB_PARALLEL_ARGMAX=0``.

        Collective over the TP group: the decision depends only on the
        configuration, which every rank shares, and the key exchange is
        built by every rank in step."""
        from ..speculative.vocab_parallel import (is_vocab_sharded_lm_head,
                                                  vocab_parallel_argmax_enabled)
        mapping = model_config.mapping
        if not (vocab_parallel_argmax_enabled()
                and self.spec_worker.verifies_on_target_shard
                and not mapping.has_pp() and mapping.cp_size == 1
                and is_vocab_sharded_lm_head(self.lm_head)):
            return
        if key_exchange is None:
            from ..distributed import ll_exchange
            key_exchange = ll_exchange.create_tp_key_exchange(
                mapping, _key_exchange_max_rows(model_config))
        self.spec_worker.enable_vocab_parallel_argmax(self.lm_head,
                                                      key_exchange)

    @property
    def spec_samples_sharded_temperature(self) -> bool:
        """Whether the spec worker captures a dedicated ``temperature_only`` CUDA graph variant:
        either sampling temperature-only batches from vocabulary shards (stock ``LogitsProcessor``)
        or drawing directly in a replicated fused Gumbel-Max target head (stock or opt-in
        ``supports_fused_target_head`` processor).
        Configuration only: identical on every rank."""
        return self.spec_worker is not None and (
            (self.spec_worker.samples_sharded_temperature
             and type(self.logits_processor) is LogitsProcessor) or
            (self.spec_worker.samples_fused_target_temperature
             and _logits_processor_supports_fused_target_head(
                 self.logits_processor)))

    def prewarm_decode_kernels(self, max_num_tokens: int,
                               verify_batches: bool) -> int:
        """Pre-compile reachable fused Blackwell LM-head kernels before serving."""
        if (self.model_config.mapping is not None
                and not self.model_config.mapping.is_last_pp_rank()):
            return 0
        max_batch_size = getattr(self.model_config, "max_batch_size", None)
        max_requests = min(max_num_tokens, max_batch_size or max_num_tokens)
        compiled = 0
        if verify_batches and self.spec_worker is not None:
            try:
                compiled += self.spec_worker.prewarm_fused_heads(
                    self.lm_head, max_num_tokens, max_requests=max_requests)
            except Exception as e:
                logger.warning(
                    f"Fused target head prewarm skipped: {type(e).__name__}: {e}"
                )
        draft_head = getattr(self.spec_worker, "draft_head", None)
        if draft_head is not None and hasattr(draft_head, "prewarm_fused_gemm"):
            try:
                compiled += draft_head.prewarm_fused_gemm(max_requests)
            except Exception as e:
                logger.warning(
                    f"MXFP8DraftHead persistent GEMM prewarm skipped: {type(e).__name__}: {e}"
                )
        return compiled

    def setup_aliases(self) -> None:
        if (self.draft_model is not None
                and getattr(self.draft_model, "shares_target_kv_cache", False)):
            self.draft_model.load_weights_from_target_model(self)

    def cache_derived_state(self) -> None:
        super().cache_derived_state()
        if self.spec_worker is not None:
            # Fused BF16 LM head + argmax + key exchange for greedy draft
            # steps, from the current draft LM head weights.
            self.spec_worker.build_fused_draft_head(self.draft_model)
        spec_config = self.spec_config
        if (self.spec_worker is not None and spec_config is not None
                and spec_config.spec_dec_mode.is_mtp_eagle_one_model()
                and spec_config.draft_lm_head_dtype == "mxfp8"):
            from ..modules.bf16_draft_head import is_plain_mtp_shared_head
            from ..modules.mxfp8_draft_head import build_mxfp8_draft_head

            # Rebuilt from the current BF16 weights (idempotent on reloads),
            # from the LM head the draft passes project with. Decline when the
            # draft shared_head applies preprocessing (e.g. DeepSeek-V4 HCHead+norm)
            # that MXFP8DraftHead would bypass.
            self.spec_worker.draft_head = None
            mtp_layers = getattr(self.draft_model, "mtp_layers", None)
            if mtp_layers and not all(
                    is_plain_mtp_shared_head(layer.shared_head)
                    for layer in mtp_layers):
                logger.warning(
                    "draft_lm_head_dtype=mxfp8 ignored: draft shared_head requires preprocessing"
                )
            else:
                draft_lm_head = getattr(self.draft_model, "lm_head", None)
                self.spec_worker.draft_head = build_mxfp8_draft_head(
                    self.lm_head if draft_lm_head is None else draft_lm_head,
                    self.model_config.mapping, self.spec_worker.key_exchange)

    def post_load_weights(self) -> None:
        super().post_load_weights()
        if self.spec_worker is not None:
            # Collective over the TP group; every rank loads in step.
            self.spec_worker.prepare_vocab_sharded_sampling(self.lm_head)

    @property
    def samples_from_vocab_shards(self) -> bool:
        return (self.spec_worker is not None
                and self.spec_worker.samples_from_vocab_shards)

    def _verify_logits(
            self, hidden_states: torch.Tensor, attn_metadata: AttentionMetadata,
            spec_metadata: SpecMetadata) -> Tuple[torch.Tensor, bool]:
        """The target logits the worker verifies (or a ``[rows, 0]`` sentinel when target tokens
        were computed in a fused argmax/Gumbel epilogue), and whether they are this rank's
        vocabulary columns."""
        gather_ids = spec_metadata.gather_ids
        if (spec_metadata.skip_verify_row_gather
                and attn_metadata.num_contexts == 0
                and gather_ids.shape[0] == hidden_states.shape[0]):
            # A generation-only step gathers every row in order.
            rows = hidden_states
        else:
            rows = hidden_states[gather_ids]
        worker = self.spec_worker
        assert worker is not None
        vocab_sharded = worker.takes_vocab_sharded_target_logits(
            attn_metadata, spec_metadata)
        if not vocab_sharded and not worker.reads_lm_head_dtype_logits:
            # The target logits, in the layout the worker's acceptance reads.
            return worker.target_logits(
                rows,
                self.lm_head,
                self.logits_processor,
                attn_metadata,
                spec_metadata,
                self.draft_model,
            ), False
        if vocab_sharded:
            head = worker.vocab_sharded_head(self.lm_head, spec_metadata)
        elif (_logits_processor_supports_fused_target_head(
                self.logits_processor) and worker.takes_fused_target_head(
                    self.lm_head, attn_metadata, spec_metadata)):
            head = worker.fused_target_head(self.lm_head, spec_metadata)
        else:
            head = self.lm_head
        logits = self.logits_processor.forward(
            rows,
            head,
            attn_metadata,
            True,
            keep_lm_head_dtype=worker.reads_lm_head_dtype_logits,
        )
        return logits, vocab_sharded

    def prompt_embeds_model_inputs(
            self, input_ids: torch.Tensor,
            embed_rows: torch.Tensor) -> dict[str, torch.Tensor]:
        """Also hand the drafter the ids (placeholders at ``embed_rows``); it
        reads the rows from ``SpecMetadata.prompt_embeds_draft_rows``."""
        return {
            **super().prompt_embeds_model_inputs(input_ids, embed_rows),
            "draft_input_ids":
            input_ids,
        }

    def forward(
        self,
        attn_metadata: AttentionMetadata,
        input_ids: torch.LongTensor = None,
        position_ids: Optional[torch.LongTensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        return_context_logits: bool = False,
        spec_metadata: Optional[SpecMetadata] = None,
        resource_manager=None,
        **kwargs,
    ) -> torch.Tensor:
        # Ids of a pass that takes prompt embeddings, for the drafter only.
        draft_input_ids = kwargs.pop("draft_input_ids", None)
        # A padded generation batch's (mrope) positions are a strided view; one
        # copy here instead of one per attention layer that needs them dense.
        # Not with context requests: a breakable prefill CUDA graph replays its
        # body against the capture-time position tensor.
        # Not under torch.compile: the inference-mode copy differs from the
        # position-buffer view context batches pass, so every switch between
        # them would recompile; the compiled graph makes its own dense copies.
        hoist_positions = (self.spec_decode_fast_paths
                           and self.spec_worker is not None
                           and position_ids is not None
                           and attn_metadata.num_contexts == 0
                           and not is_torch_compiling())
        if hoist_positions:
            position_ids = position_ids.contiguous()
        hidden_states = self.model(
            input_ids=input_ids,
            attn_metadata=attn_metadata,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            spec_metadata=spec_metadata,
            **kwargs,
        )
        if getattr(attn_metadata, "csa2_remote_tail_mode", None) == "source":
            # The context worker intentionally stopped at the encoder/decoder
            # boundary. Produce a disposable token for the existing context-only
            # completion machinery, but do not run an embedded draft worker from
            # an encoder-boundary activation. The handoff strips this token.
            return self.logits_processor.forward(
                hidden_states,
                self.lm_head,
                attn_metadata,
                False,
            )
        if spec_metadata is not None and spec_metadata.is_layer_capture(
                self.layer_idx):
            spec_metadata.maybe_capture_hidden_states(self.layer_idx,
                                                      hidden_states)
        if attn_metadata.padded_num_tokens is not None:
            hidden_states = hidden_states[:attn_metadata.num_tokens]

        if self.spec_worker is not None:
            logits, vocab_sharded = self._verify_logits(hidden_states,
                                                        attn_metadata,
                                                        spec_metadata)
            worker_kwargs = {
                "vocab_sharded_logits": True
            } if vocab_sharded else {}

            # VLM wrappers (e.g. Qwen3VLModelBase) replace input_ids with
            # fused inputs_embeds; fall back to the pre-fusion token IDs
            # they forward via `orig_input_ids` so MTP / Eagle drafters
            # can still access the prompt tokens.
            spec_input_ids = input_ids if input_ids is not None else kwargs.get(
                "orig_input_ids", draft_input_ids)
            spec_position_ids = position_ids
            if attn_metadata.padded_num_tokens is not None:
                if spec_input_ids is not None:
                    # Slice along the first dimension
                    spec_input_ids = spec_input_ids[:attn_metadata.num_tokens]
                if position_ids is not None:
                    spec_position_ids = _slice_spec_position_ids(
                        position_ids, attn_metadata.num_tokens)
                    if hoist_positions:
                        # The padded batch's slice is strided again.
                        spec_position_ids = spec_position_ids.contiguous()

            # get accepted tokens and next draft tokens
            return self.spec_worker(input_ids=spec_input_ids,
                                    position_ids=spec_position_ids,
                                    hidden_states=hidden_states,
                                    logits=logits,
                                    attn_metadata=attn_metadata,
                                    spec_metadata=spec_metadata,
                                    draft_model=self.draft_model,
                                    resource_manager=resource_manager,
                                    **worker_kwargs)
        else:
            logits = self.logits_processor.forward(
                hidden_states,
                self.lm_head,
                attn_metadata,
                return_context_logits,
            )

        return logits

    def _quantization_named_modules(self) -> Iterator[tuple[str, nn.Module]]:
        if not getattr(self.spec_config, "uses_replacement_heads", False):
            return super()._quantization_named_modules()
        owned_ids = {
            id(module)
            for _, module in self.draft_model._quantization_named_modules()
        }
        return ((name, module) for name, module in self.named_modules()
                if id(module) not in owned_ids)

    def __post_init__(self) -> None:
        if getattr(self.spec_config, "uses_replacement_heads", False):
            self.draft_model.apply_quant_config()
        super().__post_init__()

    def mtp_head_module_names(self) -> List[str]:
        """Names of the MTP heads under every alias they are reachable by.

        One-model MTP registers the same head objects twice: under
        ``draft_model.mtp_layers.{h}`` and, after the target model extends its
        layer list, under ``model.layers.{num_hidden_layers + h}``. A load that
        wants to leave the heads untouched has to exclude both aliases.
        """
        mtp_layers = getattr(self.draft_model, "mtp_layers", None)
        if not mtp_layers:
            return []
        head_ids = {id(layer) for layer in mtp_layers}
        return [
            name for name, module in self.named_modules(remove_duplicate=False)
            if name and id(module) in head_ids
        ]

    def load_weights(self,
                     weights: Dict,
                     weight_mapper: Optional[BaseWeightMapper] = None,
                     params_map: Optional[Dict[str, str]] = None,
                     allow_partial_loading: bool = False):
        from tensorrt_llm._torch.speculative.utils import (
            filter_mtp_checkpoint_weights, uses_mtp_head_checkpoint)

        skip_modules = ["draft_model"]
        if uses_mtp_head_checkpoint(self.spec_config):
            # The heads come from speculative_model in a second pass
            # (load_draft_weights), so exclude them here. They must be
            # *skipped* rather than tolerated via allow_partial_loading:
            # partial loading suppresses process_weights_after_loading() on
            # every quantized Linear/MoE it touches, which would leave the
            # target model's quant scales (NVFP4 alphas, MoE input scales)
            # uninitialized.
            weights = filter_mtp_checkpoint_weights(weights)
            skip_modules.extend(self.mtp_head_module_names())
        super().load_weights(weights=weights,
                             weight_mapper=weight_mapper,
                             skip_modules=skip_modules,
                             params_map=params_map,
                             allow_partial_loading=allow_partial_loading)

    def load_draft_weights(self,
                           weights: Dict,
                           weight_mapper: Optional[BaseWeightMapper] = None):
        from tensorrt_llm._torch.models.modeling_utils import \
            _load_weights_impl_v2
        from tensorrt_llm._torch.speculative.utils import (
            remap_preprocessed_mtp_weights_for_draft_model,
            select_mtp_checkpoint_weights,
            skip_modules_for_separate_mtp_checkpoint, uses_mtp_head_checkpoint)

        if uses_mtp_head_checkpoint(self.spec_config):
            # Load MTP heads into draft_model only, and verify every non-shared
            # MTP parameter has a matching tensor. The previous parent-model
            # load used allow_partial_loading=True, which silently left MTP
            # modules at random init when keys did not bind.
            n_total = len(weights)
            lm_head_weights = {}
            if getattr(self.draft_model, "owns_lm_head", False):
                lm_head_weights = {
                    name: value
                    for name, value in weights.items()
                    if name.startswith("lm_head.")
                }
                required_head_tensors = {"lm_head.weight"}
                head_quant_algo = self.draft_model.lm_head.quant_config.quant_algo
                if head_quant_algo in (QuantAlgo.FP8, QuantAlgo.W4A16_NVFP4):
                    required_head_tensors.add("lm_head.weight_scale")
                if head_quant_algo == QuantAlgo.W4A16_NVFP4:
                    required_head_tensors.add("lm_head.weight_scale_2")
                missing = sorted(required_head_tensors - lm_head_weights.keys())
                if missing:
                    raise ValueError(
                        "Quantized replacement MTP checkpoint is missing " +
                        ", ".join(missing))
            weights = select_mtp_checkpoint_weights(weights)
            if not weights:
                raise ValueError(
                    "speculative_model was set for MTP but no 'mtp.*' weights "
                    f"were found in {self.spec_config.speculative_model!r}. "
                    "Expected keys like 'mtp.layers.0.*'.")
            n_dropped = n_total - len(weights) - len(lm_head_weights)
            if n_dropped:
                logger.warning(
                    "Ignoring %d unrelated tensors from speculative_model while "
                    "loading MTP heads (kept %d MTP and %d LM head tensors).",
                    n_dropped, len(weights), len(lm_head_weights))
            if weight_mapper is None:
                raise ValueError(
                    "weight_mapper is required to load separate MTP heads")
            weights = weight_mapper.preprocess_weights(weights)
            num_hidden_layers = self.config.num_hidden_layers
            num_mtp_layers = len(self.draft_model.mtp_layers)
            weights = remap_preprocessed_mtp_weights_for_draft_model(
                weights,
                num_hidden_layers=num_hidden_layers,
                num_mtp_layers=num_mtp_layers,
            )
            weights.update(lm_head_weights)

            # Skip optional modules (e.g. shared_head) only when absent from
            # this checkpoint; architectures that ship those tensors still load
            # them under allow_partial_loading=False.
            _load_weights_impl_v2(
                self.draft_model,
                weights,
                weight_mapper,
                skip_modules=skip_modules_for_separate_mtp_checkpoint(weights),
                allow_partial_loading=False,
            )
            return

        args = inspect.getfullargspec(self.draft_model.load_weights).args
        if "weight_mapper" in args:
            self.draft_model.load_weights(weights=weights,
                                          weight_mapper=weight_mapper)
        else:
            self.draft_model.load_weights(weights=weights)

        if self.spec_config and (
                not self.spec_config.spec_dec_mode.is_external_drafter()
                or self.spec_config.spec_dec_mode.is_dflash()
                or self.spec_config.spec_dec_mode.is_dspark()):
            self.draft_model.load_weights_from_target_model(self)

    def set_guided_decoder(self,
                           guided_decoder: CapturableGuidedDecoder) -> bool:
        if hasattr(self.spec_worker, "set_guided_decoder"):
            return self.spec_worker.set_guided_decoder(guided_decoder)
        return False

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The Kimi K3.1 DSpark drafter: a standalone GQA drafter with the DSpark heads.

The drafter is a stack of Qwen3-style layers (per-head RMSNorm of Q and K, RoPE, grouped-query attention, a SwiGLU
MLP) that decodes a block with one causal sliding window, the projection of the captured target features (``fc`` +
``hidden_norm``) and the DSpark heads: the ``shift_label`` slot convention and the vanilla Markov head. The
embedding and the LM head are the target's. The confidence head is not built: the K3.1 targets verify a fixed block
on every step.

:class:`K31DSparkDraftModel` is a plain ``nn.Module`` with the declarations the K3.1 DFlash worker and the engine's
``DFlashWorker`` read off a drafter. Its context is one row per token and layer, ``[K | V]`` of every KV head (K
normalized and rotated), which it declares as a single-latent cache (``_kv_factor`` 1, one ``_head_dim``-wide head).
The worker's context ring, the draft pages of the unified draft cache and the Helix page sharding therefore carry it
as they carry the DFlash2 drafter's MLA latent, and a row is the same on every rank of every layout, so a context
server's rows serve any generation layout.

Sharding. Under attention TP the query heads (``q_proj`` rows, ``o_proj`` columns) and the MLP are split over the
TP group and their outputs all-reduced; ``k_proj`` / ``v_proj`` stay whole on every rank, which reads its own KV
heads out of the row. Attention DP keeps every projection whole. Under Helix (TP x CP) the context rows are sharded
by page over the ranks of each CP group, as the target's pages are, and every CP group holds all of them: a rank
projects the queries of its TP rank's heads (every head's at TP 1), attends over the pages it owns
(``ops/attention/dspark_window.helix_gqa_window_attention``, merged over its CP group) and keeps its ``1 / cp`` of
those heads before ``o_proj``, which is row-parallel over the TP x CP group. A target that hands the drafter its
Helix CP mapping (``helix_exchange_mapping``) has the ranks exchange those head shards and merge them in one kernel
instead (``ops/attention/dspark_window.helix_gqa_window_shard_attention``).
"""

from __future__ import annotations

from dataclasses import replace
from typing import Dict, Optional

import torch
import torch.nn.functional as F
from torch import nn

from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modeling_v2.catalog.norm.flashinfer_fused_add_rmsnorm import (
    flashinfer_fused_add_rmsnorm,
)
from tensorrt_llm._torch.modeling_v2.catalog.norm.flashinfer_rmsnorm import flashinfer_rmsnorm
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.activation.silu_and_mul import silu_and_mul
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.dspark_window import (
    dspark_window_rows,
    gqa_window_attention,
    helix_gqa_window_attention,
    helix_gqa_window_plan,
    helix_gqa_window_shard_attention,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.gemm.bf16_linear import K31Linear
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.norm.rms_norm import K31RMSNorm
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec.dflash2_ring import (
    dflash2_ring_positions,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec.mla_norm_rope import (
    build_mla_yarn_freqs_cis,
)
from tensorrt_llm._torch.speculative.vocab_parallel import markov_chain_logits
from tensorrt_llm.logger import logger
from tensorrt_llm.mapping import Mapping

#: The spellings of a DSpark head switch in a drafter config.
_HEAD_KEY_ALIASES = {"use_confidence_head": ("use_confidence_head", "enable_confidence_head")}
#: Checkpoint names of the Markov head's tensors.
_MARKOV_WEIGHT_NAMES = {
    "markov_w1": ("markov_head.markov_w1.weight", "markov_w1.weight"),
    "markov_w2": ("markov_head.markov_w2.weight", "markov_w2.weight"),
}
#: Context tokens whose rows are normalized and rotated at once: bounds the FP32 intermediates of a long prefill
#: chunk.
_CONTEXT_SLAB = 8192
#: Checkpoint tensors the drafter does not load: the confidence head (not built) and the embedding and LM head it
#: takes from the target (the embedding's mask-token row aside).
_UNUSED_WEIGHT_PREFIXES = ("confidence_head.", "confidence_proj.", "lm_head.", "embed_tokens.")


def dspark_head_config(pretrained_config, key: str):
    """One DSpark head switch of a parsed drafter config, in the order the engine resolves it (``dspark_config``,
    ``dflash_config``, ``dspark_<key>``, ``<key>``, for each spelling of ``key``); None where it is declared nowhere."""
    dspark_cfg = getattr(pretrained_config, "dspark_config", None) or {}
    dflash_cfg = getattr(pretrained_config, "dflash_config", None) or {}
    for name in _HEAD_KEY_ALIASES.get(key, (key,)):
        for value in (
            dspark_cfg.get(name),
            dflash_cfg.get(name),
            getattr(pretrained_config, f"dspark_{name}", None),
            getattr(pretrained_config, name, None),
        ):
            if value is not None:
                return value
    return None


def rms_norm_rope(
    x: torch.Tensor, weight: torch.Tensor, eps: float, rotation: torch.Tensor
) -> torch.Tensor:
    """``RoPE(RMSNorm(x) * weight)`` over the last dimension, in FP32, rounded once to ``x``'s dtype.

    The rotation is the half-split one of the Qwen3 backbone: lanes ``i`` and ``i + head_dim / 2`` rotate by
    ``rotation[..., i]``. The drafter's context keys, block keys and queries all go through this function, so they
    share one rounding.

    Args:
        x: ``[..., head_dim]`` projections.
        weight: the norm weight, broadcastable to ``x``.
        eps: the norm epsilon.
        rotation: complex64 ``cos + i sin`` of each position's angles, broadcastable to ``[..., head_dim / 2]``.
    """
    head_dim = x.shape[-1]
    normed = F.rms_norm(x.float(), (head_dim,), eps=eps) * weight.float()
    first, second = normed[..., : head_dim // 2], normed[..., head_dim // 2 :]
    cos, sin = rotation.real, rotation.imag
    rotated = torch.cat((first * cos - second * sin, second * cos + first * sin), dim=-1)
    return rotated.to(x.dtype)


def _helix_exchange_mapping(
    helix_mapping: Optional[Mapping], exchange_mapping: Optional[Mapping]
) -> Optional[Mapping]:
    """``exchange_mapping`` when it can carry the block decode's partials: the Helix CP mapping of the very group
    and rank that ``helix_mapping`` shards the context rows over. None without one."""
    if exchange_mapping is None:
        return None
    if helix_mapping is None:
        raise ValueError(
            "The DSpark drafter exchanges Helix partials only over a page-sharded context."
        )
    if not exchange_mapping.has_cp_helix() or (
        exchange_mapping.cp_size,
        exchange_mapping.cp_rank,
        list(exchange_mapping.cp_group),
    ) != (helix_mapping.cp_size, helix_mapping.cp_rank, list(helix_mapping.cp_group)):
        raise ValueError(
            "The DSpark drafter's Helix exchange needs the CP group that shards its context rows: got CP"
            f"{exchange_mapping.cp_size} rank {exchange_mapping.cp_rank} for a context sharded over CP"
            f"{helix_mapping.cp_size} rank {helix_mapping.cp_rank}."
        )
    return exchange_mapping


def _one_rank_groups(mapping: Mapping) -> Mapping:
    """``mapping`` with its TP group folded into one-rank subgroups (attention DP: whole projections per rank)."""
    return Mapping(
        world_size=mapping.pp_size * mapping.tp_size,
        rank=mapping.rank,
        gpus_per_node=mapping.gpus_per_node,
        tp_size=1,
        pp_size=mapping.pp_size * mapping.tp_size,
        enable_attention_dp=mapping.enable_attention_dp,
    )


class DSparkAttention(nn.Module):
    """Parameter holder; not a layer.

    One drafter layer's grouped-query attention projections and per-head norms. ``q_proj`` is column-sharded by
    head and ``o_proj`` row-sharded over the attention TP group, which attention DP collapses to one rank;
    ``k_proj`` / ``v_proj`` are whole on every rank. ``context_kv_only`` keeps only ``k_proj``, ``v_proj`` and
    ``k_norm`` (the other names stay, as None). Under Helix (``mapping_with_cp``) ``q_proj`` is column-sharded over
    the TP ranks alone, so every rank of a CP group projects the same heads' queries (every head's at TP 1), and
    ``o_proj`` stays row-parallel over the flattened TP x CP group (``model_config.mapping``, already repurposed):
    the rank with TP rank ``t`` and CP rank ``c`` projects the ``c``-th ``1 / cp`` of TP rank ``t``'s heads.
    """

    def __init__(
        self,
        model_config: ModelConfig,
        context_kv_only: bool = False,
        mapping_with_cp: Optional[Mapping] = None,
    ):
        super().__init__()
        config = model_config.pretrained_config
        dtype = config.torch_dtype
        hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = getattr(config, "head_dim", None) or hidden_size // self.num_heads
        o_mapping = model_config.mapping
        mapping = o_mapping if mapping_with_cp is None else mapping_with_cp
        tp_size, replicas = mapping.tp_size, 1
        cp_size = 1 if mapping_with_cp is None else mapping_with_cp.cp_size
        if mapping.enable_attention_dp:
            tp_size, replicas = 1, mapping.tp_size
        # The ranks of a CP group hold identical head projections: the group keeps its place in the mapping, so
        # a rank's TP rank is its CP group's.
        self.mapping = Mapping(
            world_size=mapping.pp_size * replicas * tp_size * cp_size,
            tp_size=tp_size,
            pp_size=mapping.pp_size * replicas,
            cp_size=cp_size,
            cp_config=mapping.cp_config if cp_size > 1 else None,
            rank=mapping.rank,
            gpus_per_node=mapping.gpus_per_node,
            enable_attention_dp=mapping.enable_attention_dp,
        )
        if self.num_heads % tp_size or self.num_kv_heads % tp_size:
            raise ValueError(
                f"The DSpark drafter's {self.num_heads} query heads and {self.num_kv_heads} KV heads do not split "
                f"over {tp_size} attention TP ranks."
            )
        self.num_heads_tp = self.num_heads // tp_size
        self.num_kv_heads_tp = self.num_kv_heads // tp_size
        # This rank's KV heads within a context row, which holds every KV head.
        self.kv_head_start = self.mapping.tp_rank * self.num_kv_heads_tp
        if self.num_heads_tp % cp_size:
            raise ValueError(
                f"The DSpark drafter's {self.num_heads_tp} query heads of a TP rank do not split over {cp_size} "
                "Helix CP ranks."
            )
        self.num_heads_tp_cp = self.num_heads_tp // cp_size
        eps = config.rms_norm_eps
        kv_size = self.num_kv_heads * self.head_dim
        self.k_proj = K31Linear(hidden_size, kv_size, dtype=dtype)
        self.v_proj = K31Linear(hidden_size, kv_size, dtype=dtype)
        self.k_norm = K31RMSNorm(self.head_dim, eps, dtype=dtype)
        if context_kv_only:
            self.q_proj = self.q_norm = self.o_proj = None
            return
        self.q_proj = K31Linear(
            hidden_size,
            self.num_heads * self.head_dim,
            dtype=dtype,
            mapping=self.mapping,
            tp_mode="column",
        )
        self.q_norm = K31RMSNorm(self.head_dim, eps, dtype=dtype)
        # The row-parallel o_proj sums over the group only when the heads are split.
        self.o_proj = K31Linear(
            self.num_heads * self.head_dim,
            hidden_size,
            dtype=dtype,
            mapping=self.mapping if mapping_with_cp is None else o_mapping,
            tp_mode="row",
            reduce_output=not o_mapping.enable_attention_dp and o_mapping.tp_size > 1,
            allreduce_strategy=model_config.allreduce_strategy,
        )


class DSparkMLP(nn.Module):
    """Parameter holder; not a layer.

    One drafter layer's SwiGLU MLP weights: ``gate_up_proj`` holds this rank's ``[gate | up]`` rows
    (column-parallel), ``down_proj`` the matching input columns (row-parallel, summed over the group). Attention DP
    replicates it (a one-rank group)."""

    def __init__(self, model_config: ModelConfig):
        super().__init__()
        config = model_config.pretrained_config
        mapping = model_config.mapping
        if mapping.enable_attention_dp:
            mapping = _one_rank_groups(mapping)
        self.gate_up_proj = K31Linear(
            config.hidden_size,
            2 * config.intermediate_size,
            dtype=config.torch_dtype,
            mapping=mapping,
            tp_mode="column",
        )
        self.down_proj = K31Linear(
            config.intermediate_size,
            config.hidden_size,
            dtype=config.torch_dtype,
            mapping=mapping,
            tp_mode="row",
            allreduce_strategy=model_config.allreduce_strategy,
        )


class DSparkDecoderLayer(nn.Module):
    """Parameter holder; not a layer.

    One drafter layer's weights: attention projections, SwiGLU MLP and the two norms (``context_kv_only``: the K and
    V projections and the K norm alone)."""

    def __init__(
        self,
        model_config: ModelConfig,
        context_kv_only: bool = False,
        mapping_with_cp: Optional[Mapping] = None,
    ):
        super().__init__()
        config = model_config.pretrained_config
        self.self_attn = DSparkAttention(model_config, context_kv_only, mapping_with_cp)
        if context_kv_only:
            self.mlp = self.input_layernorm = self.post_attention_layernorm = None
            return
        self.mlp = DSparkMLP(model_config)
        self.input_layernorm = K31RMSNorm(
            config.hidden_size, config.rms_norm_eps, dtype=config.torch_dtype
        )
        self.post_attention_layernorm = K31RMSNorm(
            config.hidden_size, config.rms_norm_eps, dtype=config.torch_dtype
        )


class DSparkBackbone(nn.Module):
    """Parameter holder; not a layer.

    The drafter's layers and final norm. ``embed_tokens`` is the target's (set when the target's weights are shared
    with the drafter); a context-only drafter has neither it nor the final norm."""

    def __init__(
        self,
        model_config: ModelConfig,
        context_kv_only: bool = False,
        mapping_with_cp: Optional[Mapping] = None,
    ):
        super().__init__()
        config = model_config.pretrained_config
        self.embed_tokens = None
        self.layers = nn.ModuleList(
            DSparkDecoderLayer(model_config, context_kv_only, mapping_with_cp)
            for _ in range(config.num_hidden_layers)
        )
        self.norm = (
            None
            if context_kv_only
            else K31RMSNorm(config.hidden_size, config.rms_norm_eps, dtype=config.torch_dtype)
        )


def split_fused_qkv(weights: Dict, q_size: int, kv_size: int) -> Dict:
    """``weights`` with every fused ``self_attn.qkv_proj.weight`` split into ``q_proj`` / ``k_proj`` / ``v_proj``
    rows (``[q | k | v]``), and a leading ``model.`` dropped from every name."""
    split = {}
    for name, value in weights.items():
        if name.startswith("model."):
            name = name[len("model.") :]
        if name.endswith("self_attn.qkv_proj.weight"):
            base = name[: -len("qkv_proj.weight")]
            split[base + "q_proj.weight"] = value[:q_size]
            split[base + "k_proj.weight"] = value[q_size : q_size + kv_size]
            split[base + "v_proj.weight"] = value[q_size + kv_size :]
        else:
            split[name] = value
    return split


class K31DSparkDraftModel(nn.Module):
    """The GQA DSpark drafter of Kimi K3.1 (see the module docstring).

    The worker stores the context rows (``precompute_context_kv``) in a paged pool, runs ``dflash_forward`` and draws
    the draft tokens from the target's LM head with the Markov head's bias (``apply_markov_chain_logits``); the
    attributes below are the ones it and the engine ``DFlashWorker`` it subclasses read.

    Args:
        draft_config: the drafter's ``ModelConfig`` (its checkpoint under the target's execution layout).
        max_draft_len: the draft length the worker verifies; the block is that wide under ``shift_label``, one
            wider without it.
        window: the drafter's causal sliding window (``ops/spec/dspark_config.dspark_sliding_window``).
        mask_token_id: the speculative config's mask token, which overrides the drafter config's.
        context_kv_only: a disaggregated context server's drafter, which only stores the prompt's context rows.
        helix_mapping: the drafter's own Helix mapping when its context rows are sharded by page over the CP ranks;
            ``draft_config.mapping`` is then that mapping.
        helix_exchange_mapping: the target's Helix CP mapping, when the drafter's CP group is the target's. The
            block decode then exchanges the ranks' partials as the target's attention layers do, over the
            transport that mapping's ``cp_config`` picks; without it the partials are all-gathered.
    """

    # The engine DFlashWorker pages the context for a drafter that asks; dflash_forward reads a paged pool only.
    _paged_ctx_cache = True
    # One row per token and layer in the worker's context cache: [K | V] of every KV head.
    _kv_factor = 1
    _num_kv_heads = 1
    # Rows per slot of the worker's context ring (ops/spec/dflash2_ring), which it sets when it sizes its private
    # arena by _ctx_ring_window; None reads the table densely by position.
    _ctx_ring_rows = None
    # The positions the worker serves, published before the first forward; None keeps the config's table length.
    _runtime_position_ceiling = None
    # No LiLiCorr head, DFlash2 convolutions or candidate selector, and no logit transform.
    _uses_lilicorr = False
    is_dflash2 = False
    has_candidate_selector = False
    logit_multiplier = 1.0
    logit_softcap = None
    # The trained embedding row of the mask token, when the checkpoint ships an embedding.
    mask_token_embedding = None
    # Checkpoint tensors the drafter builds outside its backbone, and requires.
    WRAPPER_OWNED_WEIGHTS = ("fc.weight", "hidden_norm.weight")

    def __init__(
        self,
        draft_config: ModelConfig,
        *,
        max_draft_len: int,
        window: int,
        mask_token_id: Optional[int] = None,
        context_kv_only: bool = False,
        helix_mapping: Optional[Mapping] = None,
        helix_exchange_mapping: Optional[Mapping] = None,
    ):
        super().__init__()
        cfg = draft_config.pretrained_config
        if getattr(cfg, "kv_lora_rank", None) or not getattr(cfg, "num_key_value_heads", None):
            raise ValueError(
                "The Kimi K3.1 DSpark drafter is a GQA drafter (num_key_value_heads, no kv_lora_rank)."
            )
        if getattr(cfg, "attention_bias", False):
            raise ValueError("The Kimi K3.1 DSpark drafter's attention projections have no bias.")
        # The block decode is the drafter's own (the engine worker's attention op sets do not run it).
        self.dflash_attention_backend = "VANILLA"
        self._helix_mapping = helix_mapping
        self._helix_exchange_mapping = _helix_exchange_mapping(
            helix_mapping, helix_exchange_mapping
        )
        if self._helix_exchange_mapping is not None:
            exchange_cp_config = self._helix_exchange_mapping.cp_config
            transport = (
                "NCCL" if exchange_cp_config.get("use_nccl_for_alltoall", True) else "MNNVL FIFO"
            )
            logger.info(
                f"DSpark block decode exchanges its Helix partials by head shard over CP{helix_mapping.cp_size} "
                f"({transport} all-to-all); rank {helix_mapping.cp_rank} merges its own heads"
            )
        model_config = replace(draft_config, spec_config=None, lm_head_gather_output=False)
        # ModelConfig.extra_attrs is init=False, so replace() does not carry the shared custom-op registries.
        model_config.extra_attrs = draft_config.extra_attrs
        self.model_config = model_config
        self.config = model_config.pretrained_config

        dflash_config = getattr(cfg, "dflash_config", None) or {}
        config_mask = dflash_config.get(
            "mask_token_id", getattr(cfg, "mask_token_id", cfg.vocab_size)
        )
        self.mask_token_id = int(config_mask if mask_token_id is None else mask_token_id)
        shift_label = dspark_head_config(cfg, "shift_label")
        # On unless the checkpoint turns it off: block slot j predicts draft token j + 1, and slot 0 holds the
        # anchor.
        self.shift_label = True if shift_label is None else bool(shift_label)
        self._markov_rank = int(dspark_head_config(cfg, "markov_rank") or 0)
        head_type = str(dspark_head_config(cfg, "markov_head_type") or "vanilla").lower()
        if self._markov_rank > 0 and head_type != "vanilla":
            raise ValueError(
                f"The Kimi K3.1 DSpark drafter runs the vanilla Markov head, got markov_head_type {head_type!r}."
            )
        self.markov_w1 = None  # [vocab, rank]
        self.markov_w2 = None  # [vocab, rank]
        # The configured width replaces the checkpoint's block_size for the draft block and the worker.
        self.block_size = int(max_draft_len) + (0 if self.shift_label else 1)
        # The target's, set after construction (logits processor) and at load (embedding and LM head).
        self.logits_processor = None
        self.lm_head = None
        self.context_kv_only = context_kv_only

        if helix_mapping is not None:
            # Only the attention sees CP: the rest is built on the repurposed mapping (CP ranks become TP ranks),
            # which is then restored.
            frozen, model_config._frozen = model_config._frozen, False
            model_config.mapping = helix_mapping.repurpose_helix_cp_to_tp()
            model_config._frozen = frozen
        self.model = DSparkBackbone(model_config, context_kv_only, helix_mapping)
        if helix_mapping is not None:
            frozen, model_config._frozen = model_config._frozen, False
            model_config.mapping = helix_mapping
            model_config._frozen = frozen

        self._window = int(window)
        # Every read is inside the window, so the worker may keep a window-bounded context ring.
        self._ctx_ring_window = self._window
        # Set by the worker (max requests x block width); this drafter sizes nothing by it.
        self._max_block_rows = 0

        attn0 = self.model.layers[0].self_attn
        self.num_kv_heads = attn0.num_kv_heads
        self.head_dim = attn0.head_dim
        # The worker's cache contract: one [K | V] row of every KV head per token and layer.
        self._num_attn_layers = len(self.model.layers)
        self._num_heads = attn0.num_heads_tp
        self._head_dim = 2 * self.num_kv_heads * self.head_dim
        # Every layer's [k_proj | v_proj] stacked and its K norms: built on first use.
        self._fused_kv_weight = None
        self._k_norm_stacked = None
        self._k_norm_eps = cfg.rms_norm_eps

        rope = getattr(cfg, "rope_parameters", None) or getattr(cfg, "rope_scaling", None) or {}
        rope_type = rope.get("rope_type") or rope.get("type") or "default"
        if rope_type != "default":
            raise ValueError(
                f"The Kimi K3.1 DSpark drafter rotates with plain RoPE, got rope_type {rope_type!r}."
            )
        self._rope_theta = float(rope.get("rope_theta") or getattr(cfg, "rope_theta", 10000.0))
        self._rope_positions = int(
            getattr(draft_config, "max_seq_len", None)
            or getattr(cfg, "max_position_embeddings", 163840)
        )
        self._rope_freqs = None
        self._rope_freqs_cap = None
        logger.info(
            f"K3.1 DSpark drafter: {self._num_attn_layers} layers, {self._num_heads} query heads per rank over "
            f"{self.num_kv_heads} KV heads, block {self.block_size} (shift_label {self.shift_label}), window "
            f"{self._window}, Markov rank {self._markov_rank}, mask token {self.mask_token_id}"
        )

    @property
    def draft_model_full(self) -> "K31DSparkDraftModel":
        """The drafter itself: the engine worker's input preparation for a Helix drafter reads the embedding as
        ``draft_model_full.model.embed_tokens``."""
        return self

    @property
    def has_markov_head(self) -> bool:
        return self._markov_rank > 0 and self.markov_w1 is not None

    def reads_managed_ctx_pages(self, tokens_per_block: int) -> bool:
        """The engine does not append this drafter's layers to the target's KV cache manager: its context lives in
        the worker's ring or the family's unified draft cache."""
        del tokens_per_block
        return False

    @property
    def reads_helix_sharded_ctx_pages(self) -> bool:
        """Not through the engine's appended draft layers (:meth:`reads_managed_ctx_pages`); the family's unified
        draft cache carries the Helix-sharded context."""
        return False

    # -- weights -----------------------------------------------------------

    def load_weights(self, weights: Dict, weight_mapper=None, **kwargs) -> None:
        """The drafter checkpoint: ``fc`` / ``hidden_norm``, the Markov head, the mask token's trained embedding
        row, and this rank's shards of the backbone. A context-only drafter takes only ``fc`` / ``hidden_norm`` and
        each layer's K and V projections and K norm. The checkpoint's names are the modules' own, so
        ``weight_mapper`` is not used."""
        del weight_mapper, kwargs
        attn0 = self.model.layers[0].self_attn
        weights = split_fused_qkv(
            weights, attn0.num_heads * attn0.head_dim, attn0.num_kv_heads * attn0.head_dim
        )
        missing = [k for k in self.WRAPPER_OWNED_WEIGHTS if k not in weights]
        if missing:
            raise ValueError(f"The DSpark drafter checkpoint is missing {missing}.")
        device = torch.device("cuda")
        fc = weights["fc.weight"]
        self.fc = nn.Linear(fc.shape[1], fc.shape[0], bias=False, device=device, dtype=fc.dtype)
        self.fc.weight.data.copy_(fc)
        norm = weights["hidden_norm.weight"]
        self.hidden_norm = nn.RMSNorm(
            norm.shape[0],
            eps=getattr(self.config, "rms_norm_eps", 1e-6),
            device=device,
            elementwise_affine=True,
            dtype=norm.dtype,
        )
        self.hidden_norm.weight.data.copy_(norm)
        consumed = set(self.WRAPPER_OWNED_WEIGHTS)
        if not self.context_kv_only:
            consumed |= self._load_markov_head(weights, device)
            self._load_mask_row(weights, device)
        consumed |= self._load_backbone_weights(weights, device)
        unused = sorted(
            k for k in weights if k not in consumed and not k.startswith(_UNUSED_WEIGHT_PREFIXES)
        )
        if unused and not self.context_kv_only:
            logger.warning(
                f"K3.1 DSpark drafter: {len(unused)} checkpoint tensors are not loaded: "
                f"{unused[:8]}{' ...' if len(unused) > 8 else ''}"
            )

    def _load_markov_head(self, weights: Dict, device: torch.device) -> set:
        """The vanilla Markov head's ``[vocab, rank]`` tensors; returns the checkpoint names it took."""
        found = {
            key: next((name for name in names if name in weights), None)
            for key, names in _MARKOV_WEIGHT_NAMES.items()
        }
        if self._markov_rank <= 0:
            if any(found.values()):
                raise ValueError(
                    "The DSpark drafter ships a Markov head but its config resolves markov_rank 0: loading it "
                    "would drop the head silently."
                )
            return set()
        vocab = self.config.vocab_size
        for key, name in found.items():
            if name is None:
                raise ValueError(
                    f"The DSpark drafter declares markov_rank {self._markov_rank} but its checkpoint has no "
                    f"{_MARKOV_WEIGHT_NAMES[key][0]}."
                )
            if tuple(weights[name].shape) != (vocab, self._markov_rank):
                raise ValueError(
                    f"The DSpark drafter's {name} has shape {tuple(weights[name].shape)}, expected "
                    f"[vocab, markov_rank] = ({vocab}, {self._markov_rank})."
                )
        self.markov_w1 = weights[found["markov_w1"]].to(device).contiguous()
        self.markov_w2 = weights[found["markov_w2"]].to(device).contiguous()
        return set(found.values())

    def _load_mask_row(self, weights: Dict, device: torch.device) -> None:
        """Keep the checkpoint's own embedding row of the mask token (``mask_token_embedding``), which the target's
        embedding has not trained; the block's masked slots read it instead of the shared lookup."""
        weight = weights.get("embed_tokens.weight")
        if weight is None:
            return
        if weight.dim() != 2 or weight.shape[1] != self.config.hidden_size:
            raise ValueError(
                f"The DSpark drafter's embed_tokens.weight has shape {list(weight.shape)}, expected "
                f"[rows, {self.config.hidden_size}]."
            )
        if not 0 <= self.mask_token_id < weight.shape[0]:
            raise ValueError(
                f"The DSpark drafter's mask token {self.mask_token_id} is not a row of its embed_tokens.weight "
                f"({weight.shape[0]} rows)."
            )
        self.mask_token_embedding = weight[self.mask_token_id].to(
            device=device, dtype=self.config.torch_dtype
        )

    def _load_backbone_weights(self, weights: Dict, device: torch.device) -> set:
        """This rank's shards of the backbone tensors (``K31Linear.load_shard``, the engine ``Linear``'s even split;
        ``gate_up_proj`` is this rank's ``[gate | up]`` rows), copied into the holders through ``device``. Returns
        the checkpoint names it took."""
        sources = {}
        for name, module in self.model.named_modules():
            if isinstance(module, K31RMSNorm):
                sources[name] = (module, (f"{name}.weight",))
            elif isinstance(module, K31Linear):
                if name.endswith(".mlp.gate_up_proj"):
                    mlp = name[: -len("gate_up_proj")]
                    sources[name] = (module, (f"{mlp}gate_proj.weight", f"{mlp}up_proj.weight"))
                else:
                    sources[name] = (module, (f"{name}.weight",))
        missing = sorted(k for _, keys in sources.values() for k in keys if k not in weights)
        if missing:
            raise ValueError(
                f"The DSpark drafter checkpoint provides no {missing[:8]}{' ...' if len(missing) > 8 else ''}."
            )
        for module, keys in sources.values():
            if isinstance(module, K31RMSNorm):
                module.weight.data.copy_(weights[keys[0]])
            else:
                module.weight.data.copy_(
                    torch.cat([module.load_shard(weights[k], device) for k in keys])
                )
        return {k for _, keys in sources.values() for k in keys}

    def load_weights_from_target_model(self, target_model: torch.nn.Module) -> None:
        """Share the target's embedding and LM head; a context-only drafter reads neither."""
        if self.context_kv_only:
            return
        self.model.embed_tokens = target_model.model.embed_tokens
        self.lm_head = target_model.lm_head

    # -- heads -------------------------------------------------------------

    def apply_markov_chain_logits(
        self, base_logits: torch.Tensor, first_prev_tokens: torch.Tensor, tp_exchange=None
    ) -> torch.Tensor:
        """The block logits with the vanilla Markov head's greedy-chained bias: step ``i`` adds
        ``markov_w2 @ markov_w1[prev_i]``, ``prev_0`` the anchor token and ``prev_i`` the argmax of step ``i - 1``'s
        biased logits. ``base_logits`` is ``[B, K, vocab]`` float32, or this rank's vocab shard with the TP group's
        ``tp_exchange``. Unchanged without a Markov head."""
        if not self.has_markov_head:
            return base_logits
        return markov_chain_logits(
            base_logits, first_prev_tokens, self.markov_w1, self.markov_w2, tp_exchange
        )

    # -- target features ---------------------------------------------------

    def project_target_hidden(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """``hidden_norm(fc(hidden_states))``: the captured target features in the drafter's hidden space."""
        return self.hidden_norm(self.fc(hidden_states.to(self.fc.weight.dtype)))

    # -- shape / buffers ---------------------------------------------------

    def _mla_rope_kwargs(self) -> dict:
        """``build_mla_yarn_freqs_cis`` arguments of the drafter's RoPE table, sized from the worker's ceiling. A
        scaling factor of 1 makes that table plain RoPE: entry ``[p, i]`` is ``exp(i p theta^(-2i / head_dim))``.
        The name is the one the draft-pages carrier reads (``ops/spec/dflash2_draft_pages.dflash2_rope_rows``)."""
        positions = self._rope_positions
        if self._runtime_position_ceiling is not None:
            positions = int(self._runtime_position_ceiling)
        return dict(
            dim=self.head_dim,
            base=self._rope_theta,
            scaling_factor=1.0,
            original_max_position_embeddings=positions,
            max_position_embeddings=positions,
        )

    def _rope_table(self, device) -> torch.Tensor:
        """``[positions, head_dim // 2]`` complex64 RoPE table on ``device``. A context-only drafter never builds
        it: its stores rotate only their positions (``dflash2_rope_rows``)."""
        kwargs = self._mla_rope_kwargs()
        if self._rope_freqs is None or self._rope_freqs_cap != kwargs["max_position_embeddings"]:
            self._rope_freqs = build_mla_yarn_freqs_cis(device=device, **kwargs)
            self._rope_freqs_cap = kwargs["max_position_embeddings"]
        return self._rope_freqs

    def _build_fused_kv_buffers(self) -> None:
        """Stack every layer's ``[k_proj | v_proj]`` rows and K norm weights. The per-layer projections then read
        their rows of the stack, so the weights are held once."""
        if self._fused_kv_weight is not None:
            return
        attns = [layer.self_attn for layer in self.model.layers]
        self._fused_kv_weight = torch.cat(
            [torch.cat((a.k_proj.weight, a.v_proj.weight), 0) for a in attns], 0
        ).contiguous()
        kv_size = attns[0].k_proj.weight.shape[0]
        for i, a in enumerate(attns):
            a.k_proj.weight.data = self._fused_kv_weight[2 * i * kv_size : (2 * i + 1) * kv_size]
            a.v_proj.weight.data = self._fused_kv_weight[
                (2 * i + 1) * kv_size : (2 * i + 2) * kv_size
            ]
        self._k_norm_stacked = torch.stack([a.k_norm.weight.data for a in attns])
        self._k_norm_eps = attns[0].k_norm.variance_epsilon

    def precompute_context_kv(self, projected_hidden, positions, freqs=None):
        """Context rows of every layer: ``([N, L, 1, 2 * num_kv_heads * head_dim], None)``.

        ``projected_hidden`` is ``hidden_norm(fc(captures))``; no input norm. Each row is ``[K | V]`` of every KV
        head, K normalized per head and rotated to its position. ``freqs`` replaces the RoPE table that
        ``positions`` index (``dflash2_rope_rows``).
        """
        if self._fused_kv_weight is None:
            self._build_fused_kv_buffers()
        n = projected_hidden.shape[0]
        layers, heads, head_dim = self._num_attn_layers, self.num_kv_heads, self.head_dim
        weight = self._fused_kv_weight
        table = freqs if freqs is not None else self._rope_table(projected_hidden.device)
        positions = positions.reshape(-1).long()
        norm_weight = self._k_norm_stacked.view(1, layers, 1, head_dim)
        rows = torch.empty(
            (n, layers, 1, 2 * heads * head_dim), dtype=weight.dtype, device=weight.device
        )
        for start in range(0, n, _CONTEXT_SLAB):
            stop = min(n, start + _CONTEXT_SLAB)
            kv = F.linear(projected_hidden[start:stop].to(weight.dtype), weight)
            kv = kv.view(stop - start, layers, 2, heads, head_dim)
            rotation = table.index_select(0, positions[start:stop])[:, None, None]
            keys = rms_norm_rope(kv[:, :, 0], norm_weight, self._k_norm_eps, rotation)
            rows[start:stop, :, 0, : heads * head_dim] = keys.reshape(stop - start, layers, -1)
            rows[start:stop, :, 0, heads * head_dim :] = kv[:, :, 1].reshape(
                stop - start, layers, -1
            )
        return rows, None

    def dflash_forward(
        self,
        noise_embedding,
        query_positions,
        num_ctx_per_req,
        ctx_cache_batch_idx,
        ctx_kv_cache=None,
        ctx_page_table=None,
        block_placement=None,
    ):
        """Block decode of ``[B, block, hidden]`` noise embeddings; returns ``[B * block, hidden]``.

        ``ctx_kv_cache`` is the paged row pool (``[pages, 1, 1, page_size, 2 * num_kv_heads * head_dim]`` per
        layer), ``ctx_page_table`` its page table, whose rows ``ctx_cache_batch_idx`` names. The block's rows are
        stored at ``ctx_len + j`` (the slots the next step's accepted rows overwrite) before each layer's decode.
        With a context ring (``_ctx_ring_rows``) position ``p`` is table row ``p mod _ctx_ring_rows``. Under Helix
        (``_helix_mapping``) the pool holds this rank's CP-owned pages of the history and the block's rows stay in
        a transient buffer: each rank attends over what it owns and the CP partials are combined.
        """
        del block_placement
        if ctx_kv_cache is None or ctx_page_table is None:
            raise NotImplementedError("The K3.1 DSpark drafter reads a paged context pool only.")
        if self._fused_kv_weight is None:
            self._build_fused_kv_buffers()
        batch, block_size, hidden = noise_embedding.shape
        num_tokens = batch * block_size
        device = noise_embedding.device
        head_dim = self.head_dim
        num_kv_heads = self.num_kv_heads

        ctx_len = num_ctx_per_req[:batch].long()
        page_tables = ctx_page_table.index_select(0, ctx_cache_batch_idx.long()).long()
        page_size = ctx_kv_cache[0].shape[-2]
        helix = self._helix_mapping
        exchange = self._helix_exchange_mapping
        if helix is None:
            block_pos = ctx_len.view(-1, 1) + torch.arange(block_size, device=device)
            block_pos = dflash2_ring_positions(block_pos, self._ctx_ring_rows)
            store_pages = page_tables.gather(1, block_pos // page_size).view(-1)
            store_offsets = (block_pos % page_size).view(-1)
            rows, visible = dspark_window_rows(
                ctx_len, page_tables, block_size, page_size, self._window, self._ctx_ring_rows
            )
        else:
            helix_plan = helix_gqa_window_plan(
                page_tables,
                ctx_len,
                block_size,
                self._window,
                page_size,
                helix.cp_size,
                helix.cp_rank,
            )
        rotation = self._rope_table(device).index_select(0, query_positions.reshape(-1).long())
        rotation = rotation[:, None]

        hidden_states = noise_embedding.reshape(num_tokens, hidden)
        residual = None
        for layer_idx, layer in enumerate(self.model.layers):
            attn = layer.self_attn
            norm = layer.input_layernorm
            if residual is None:
                # A copy: the fused add + norm below updates the residual in place.
                residual = hidden_states.clone()
                h = flashinfer_rmsnorm(hidden_states, norm.weight, norm.variance_epsilon)
            else:
                h, residual = flashinfer_fused_add_rmsnorm(
                    hidden_states, residual, norm.weight, norm.variance_epsilon
                )

            query = rms_norm_rope(
                attn.q_proj(h).view(num_tokens, attn.num_heads_tp, head_dim),
                attn.q_norm.weight,
                attn.q_norm.variance_epsilon,
                rotation,
            )
            keys = rms_norm_rope(
                attn.k_proj(h).view(num_tokens, num_kv_heads, head_dim),
                attn.k_norm.weight,
                attn.k_norm.variance_epsilon,
                rotation,
            )
            block_rows = torch.cat((keys.reshape(num_tokens, -1), attn.v_proj(h)), dim=-1)
            pool = ctx_kv_cache[layer_idx][
                :, 0, 0
            ]  # [pages, page_size, 2 * num_kv_heads * head_dim]
            if helix is None:
                pool[store_pages, store_offsets] = block_rows.to(pool.dtype)
                attn_out = gqa_window_attention(
                    query.view(batch, block_size, attn.num_heads_tp, head_dim),
                    pool.reshape(-1, pool.shape[-1]),
                    rows,
                    visible,
                    num_kv_heads,
                    head_dim,
                    attn.kv_head_start,
                    attn.num_kv_heads_tp,
                )
                a = attn.o_proj(attn_out.reshape(num_tokens, attn.num_heads_tp * head_dim))
            elif exchange is None:
                # Only the proposed block is replicated; committed history remains in CP-owned pages.
                attn_out = helix_gqa_window_attention(
                    query,
                    pool,
                    helix_plan,
                    block_rows,
                    num_kv_heads,
                    head_dim,
                    helix,
                    attn.kv_head_start,
                    attn.num_kv_heads_tp,
                )
                # o_proj is row-parallel over the TP x CP group: this rank's heads of its TP rank's.
                heads = attn.num_heads_tp_cp
                attn_out = attn_out[:, helix.cp_rank * heads : (helix.cp_rank + 1) * heads]
                a = attn.o_proj(attn_out.reshape(num_tokens, -1))
            else:
                # The same decode with the ranks' partials exchanged by head shard: this rank's heads come back.
                attn_out = helix_gqa_window_shard_attention(
                    query, pool, helix_plan, block_rows, num_kv_heads, head_dim, exchange
                )
                a = attn.o_proj(attn_out.reshape(num_tokens, -1))

            norm = layer.post_attention_layernorm
            h2, residual = flashinfer_fused_add_rmsnorm(
                a, residual, norm.weight, norm.variance_epsilon
            )
            hidden_states = layer.mlp.down_proj(silu_and_mul(layer.mlp.gate_up_proj(h2)))

        norm = self.model.norm
        hidden_states, _ = flashinfer_fused_add_rmsnorm(
            hidden_states, residual, norm.weight, norm.variance_epsilon
        )
        return hidden_states


__all__ = [
    "DSparkAttention",
    "DSparkBackbone",
    "DSparkDecoderLayer",
    "DSparkMLP",
    "K31DSparkDraftModel",
    "dspark_head_config",
    "rms_norm_rope",
    "split_fused_qkv",
]

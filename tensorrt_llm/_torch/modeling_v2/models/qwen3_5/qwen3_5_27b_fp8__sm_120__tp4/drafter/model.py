# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The Qwen3.6-27B DFlash drafter for the v2 target (bf16, TP split), run by the engine's ``DFlashWorker``.

The worker owns the request state: it projects the target's captured hidden states once per token
(``project_target_hidden``), turns them into every layer's context K/V (``precompute_context_kv``) and keeps those in a
pooled per-slot cache. Each step it hands the drafter the block (the accepted anchor token and mask tokens, embedded)
and the cache, and ``dflash_forward`` returns the block's final hidden states, which the worker takes through the
target's LM head. Only the contiguous-cache (VANILLA) attention backend exists here.

Per layer, with ``x`` the block activations (``[B * block, hidden]``) and ``w`` this rank's shards::

    n = rmsnorm(x, input_layernorm);  q, k, v = n @ qkv_proj.T                       # this rank's heads
    q, k = rmsnorm_per_head(q, q_norm), rmsnorm_per_head(k, k_norm);  rope_neox(q, k, query_positions)
    cache[slot, layer, ctx_len : ctx_len + block] = (k, v)                          # the block's own K/V
    a = block_attention(q, cache[:, layer], seqlens = ctx_len + block, mask of the layer)
    x = allreduce(a @ o_proj.T) + x;   n = rmsnorm(x, post_attention_layernorm)
    x = allreduce(silu_mul(n @ gate_up_proj.T) @ down_proj.T) + x

and ``norm`` after the last layer. Every norm adds the residual and normalizes in fp32 with one bf16 rounding.
``allreduce(x)`` is the TP sum the shell passes in (the identity at tp 1).
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Callable, Dict, Mapping, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn

from ..ops.activation.silu_mul import silu_mul
from .config import DrafterDims
from .ops.block_attention import block_attention
from .weights import DictReader, load_rank_weights


def _rms(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (y * weight.float()).to(x.dtype)


def _add_rms(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float
) -> Tuple[torch.Tensor, torch.Tensor]:
    """``(rmsnorm(x + residual) * weight, x + residual)``; the sum is formed in fp32 and rounded once."""
    h = x.float() + residual.float()
    y = h * torch.rsqrt(h.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (y * weight.float()).to(x.dtype), h.to(x.dtype)


def _rope_neox(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """NeoX rotary embedding in fp32, one rounding. ``x`` ``[..., head_dim]``; ``cos`` / ``sin`` broadcast over its
    leading dims with a trailing ``head_dim / 2``."""
    xf = x.float()
    x1, x2 = xf.chunk(2, dim=-1)
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1).to(x.dtype)


class _Linear(nn.Module):
    """A weight holder with the ``weight`` the worker reads (``fc.weight.dtype``)."""

    def __init__(self, weight: torch.Tensor) -> None:
        super().__init__()
        self.weight = nn.Parameter(weight, requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight)


class _Layer(nn.Module):
    def __init__(self, w: Mapping[str, torch.Tensor], i: int) -> None:
        super().__init__()
        p = f"layers.{i}."
        self.input_layernorm = _Linear(w[p + "input_layernorm.weight"])
        self.post_attention_layernorm = _Linear(w[p + "post_attention_layernorm.weight"])
        self.qkv_proj = _Linear(w[p + "self_attn.qkv_proj.weight"])
        self.o_proj = _Linear(w[p + "self_attn.o_proj.weight"])
        self.q_norm = _Linear(w[p + "self_attn.q_norm.weight"])
        self.k_norm = _Linear(w[p + "self_attn.k_norm.weight"])
        self.gate_up_proj = _Linear(w[p + "mlp.gate_up_proj.weight"])
        self.down_proj = _Linear(w[p + "mlp.down_proj.weight"])


class _Backbone(nn.Module):
    """``model`` of the worker's view: the layers, the final norm, the shared embedding and the vocabulary map (none:
    the drafter shares the target's vocabulary)."""

    def __init__(self, w: Mapping[str, torch.Tensor], dims: DrafterDims) -> None:
        super().__init__()
        self.layers = nn.ModuleList(_Layer(w, i) for i in range(dims.layers))
        self.norm = _Linear(w["norm.weight"])
        self.d2t = None
        self.embed_tokens: Optional[Callable[[torch.Tensor], torch.Tensor]] = None


class Qwen3DFlashDrafter(nn.Module):
    """See the module docstring. Build with the dimensions and the TP reduction, then ``load_weights`` (a dict of the
    full checkpoint tensors, as the engine's draft loader hands them) or ``load_checkpoint(path)``; the shell calls
    ``load_weights_from_target_model(target)`` for the target's LM head and logits processor and passes the target's
    embedding as ``embed_tokens``.

    Everything below ``# worker contract`` is what ``DFlashWorker`` reads of a drafter; the features it probes for
    with ``hasattr`` / ``getattr`` (DFlash 2 selector, block convolutions, LiLiCorr, the ``_dflash_*`` fast-path
    switches) are absent on purpose.
    """

    # worker contract
    dflash_attention_backend = "VANILLA"
    shift_label = False
    is_dflash2 = False
    has_candidate_selector = False
    has_block_conv = False
    lilicorr = None
    _uses_lilicorr = False
    logit_multiplier = 1.0
    logit_softcap = None
    mask_token_embedding = None
    _kv_factor = 2
    _runtime_position_ceiling = None

    def __init__(
        self,
        dims: DrafterDims,
        *,
        rank: int = 0,
        allreduce: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
        embed_tokens: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
        device: torch.device | str = "cuda",
    ) -> None:
        super().__init__()
        if dims.tp_size > 1 and allreduce is None:
            raise ValueError("a tensor-parallel drafter needs the TP all-reduce")
        self.dims = dims
        self.rank = rank
        self._allreduce = allreduce if allreduce is not None else (lambda x: x)
        self._device = torch.device(device)
        self.block_size = dims.block_size
        self.mask_token_id = dims.mask_token_id
        self.config = SimpleNamespace(
            hidden_size=dims.hidden,
            vocab_size=dims.vocab,
            max_position_embeddings=dims.max_positions,
            num_hidden_layers=dims.layers,
            rms_norm_eps=dims.eps,
        )
        self._num_attn_layers = dims.layers
        self._num_heads = dims.heads_tp
        self._num_kv_heads = dims.kv_heads_tp
        self._head_dim = dims.head_dim
        self._embed_tokens = embed_tokens
        self.logits_processor = None
        self.lm_head = None
        self.model: Optional[_Backbone] = None
        self.fc: Optional[_Linear] = None
        self.hidden_norm: Optional[_Linear] = None
        self._fused_kv_weight: Optional[torch.Tensor] = None
        self._k_norm_stacked: Optional[torch.Tensor] = None
        self._inv_freq = 1.0 / (
            dims.rope_theta ** (torch.arange(0, dims.head_dim, 2, dtype=torch.float32, device=self._device) / dims.head_dim)
        )

    @property
    def draft_model_full(self) -> "Qwen3DFlashDrafter":
        return self

    # -- loading -------------------------------------------------------------

    def load_rank_tensors(self, w: Mapping[str, torch.Tensor]) -> None:
        """Adopt this rank's tensors (``weights.load_rank_weights``)."""
        self.model = _Backbone(w, self.dims)
        self.model.embed_tokens = self._embed_tokens
        self.fc = _Linear(w["fc.weight"])
        self.hidden_norm = _Linear(w["hidden_norm.weight"])
        self._fused_kv_weight = None

    def load_weights(self, weights: Dict[str, torch.Tensor], weight_mapper=None, **kwargs) -> None:
        """The engine's draft loader hands the whole checkpoint as a dict; this rank keeps its shards."""
        del weight_mapper, kwargs
        self.load_rank_tensors(load_rank_weights(DictReader(weights), self.dims, self.rank, self._device))

    def load_checkpoint(self, reader) -> None:
        """Load straight from a ``weights.CheckpointReader`` (only this rank's slices are read)."""
        self.load_rank_tensors(load_rank_weights(reader, self.dims, self.rank, self._device))

    def set_embed_tokens(self, embed_tokens: Callable[[torch.Tensor], torch.Tensor]) -> None:
        """The target's token embedding (a gather from its replicated table); the worker embeds the block with it."""
        self._embed_tokens = embed_tokens
        if self.model is not None:
            self.model.embed_tokens = embed_tokens

    def load_weights_from_target_model(self, target) -> None:
        """Draft through the target's LM head and logits processor (the checkpoint has neither)."""
        self.lm_head = target.lm_head
        self.logits_processor = target.logits_processor

    def apply_draft_logit_transform(self, logits: torch.Tensor) -> torch.Tensor:
        return logits

    def _build_fused_kv_buffers(self) -> None:
        """Every layer's K and V projection stacked ``[L0_K | L0_V | L1_K | ...]`` (one GEMM for all layers'
        context K/V) and the per-layer ``k_norm`` weights. After the weights are loaded."""
        if self._fused_kv_weight is not None:
            return
        qs, ks = self.dims.q_size, self.dims.kv_size
        layers = self.model.layers
        self._fused_kv_weight = torch.cat([layer.qkv_proj.weight[qs : qs + 2 * ks] for layer in layers]).contiguous()
        self._k_norm_stacked = torch.stack([layer.k_norm.weight for layer in layers])

    # -- context ---------------------------------------------------------------

    def project_target_hidden(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """``hidden_norm(fc(captured target layers))``: ``[N, n_capture * hidden]`` -> ``[N, hidden]``."""
        x = hidden_states.to(self.fc.weight.dtype)
        return _rms(F.linear(x, self.fc.weight), self.hidden_norm.weight, self.dims.eps)

    def _cos_sin(self, positions: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        angles = positions.reshape(-1).float().unsqueeze(-1) * self._inv_freq
        return torch.cos(angles), torch.sin(angles)

    def precompute_context_kv(
        self, projected_hidden: torch.Tensor, positions: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Post-``k_norm``, post-RoPE K and V of every layer for ``N`` context rows: ``[N, L, Hkv, D]`` each."""
        if self._fused_kv_weight is None:
            self._build_fused_kv_buffers()
        n = projected_hidden.shape[0]
        L, nkv, hd = self._num_attn_layers, self._num_kv_heads, self._head_dim
        kv = F.linear(projected_hidden.to(self._fused_kv_weight.dtype), self._fused_kv_weight).view(n, L, 2, nkv, hd)
        k = kv[:, :, 0]
        v = kv[:, :, 1].contiguous()
        kf = k.float()
        kf = kf * torch.rsqrt(kf.pow(2).mean(dim=-1, keepdim=True) + self.dims.eps) * self._k_norm_stacked.float().view(1, L, 1, hd)
        cos, sin = self._cos_sin(positions)
        k = _rope_neox(kf, cos.view(n, 1, 1, -1), sin.view(n, 1, 1, -1)).to(kv.dtype)
        return k.contiguous(), v

    # -- block -------------------------------------------------------------------

    def dflash_forward(
        self,
        noise_embedding: torch.Tensor,
        query_positions: torch.Tensor,
        num_ctx_per_req: torch.Tensor,
        ctx_k_cache: torch.Tensor,
        ctx_v_cache: torch.Tensor,
        ctx_cache_batch_idx: torch.Tensor,
        ctx_kv_cache=None,
        ctx_page_table=None,
        block_placement=None,
    ) -> torch.Tensor:
        """Draft block forward: ``noise_embedding`` ``[B, block, hidden]`` over the pooled context cache
        ``[pool, L, S, Hkv, D]`` (``num_ctx_per_req`` rows valid per request, at slot ``ctx_cache_batch_idx``).
        Appends the block's K/V after each request's context in every layer, returns ``[B * block, hidden]``.
        Fixed shapes, no host sync: capturable in a CUDA graph."""
        del ctx_kv_cache, ctx_page_table, block_placement  # paged backends only
        d = self.dims
        B, block, hidden = noise_embedding.shape
        hq, hkv, hd = self._num_heads, self._num_kv_heads, self._head_dim
        qs, ks = d.q_size, d.kv_size

        seqlens_ctx = num_ctx_per_req[:B].to(torch.int32)
        slot = ctx_cache_batch_idx.to(torch.int32)
        seqlens_after = seqlens_ctx + block
        offsets = torch.arange(block, dtype=torch.int32, device=noise_embedding.device)
        append_slot = slot.view(-1, 1).expand(-1, block).reshape(-1).long()
        append_pos = (seqlens_ctx.view(-1, 1) + offsets).reshape(-1).long()
        cos, sin = self._cos_sin(query_positions)  # [B * block, hd / 2]
        cos, sin = cos.view(-1, 1, hd // 2), sin.view(-1, 1, hd // 2)

        x = noise_embedding.reshape(-1, hidden)
        residual = x
        layers = self.model.layers
        normed = _rms(x, layers[0].input_layernorm.weight, d.eps)
        for i, layer in enumerate(layers):
            qkv = F.linear(normed, layer.qkv_proj.weight)
            q = _rms(qkv[:, :qs].reshape(-1, hq, hd), layer.q_norm.weight, d.eps)
            k = _rms(qkv[:, qs : qs + ks].reshape(-1, hkv, hd), layer.k_norm.weight, d.eps)
            v = qkv[:, qs + ks :].reshape(-1, hkv, hd)
            q = _rope_neox(q, cos, sin)
            k = _rope_neox(k, cos, sin)
            ctx_k_cache[append_slot, i, append_pos] = k
            ctx_v_cache[append_slot, i, append_pos] = v
            out = block_attention(
                q.view(B, block, hq, hd),
                ctx_k_cache[:, i],
                ctx_v_cache[:, i],
                seqlens_after,
                slot,
                d.layer_causal[i],
                d.layer_windows[i],
            )
            attn = self._allreduce(F.linear(out.reshape(B * block, qs), layer.o_proj.weight))
            normed, residual = _add_rms(attn, residual, layer.post_attention_layernorm.weight, d.eps)
            mlp = self._allreduce(F.linear(silu_mul(F.linear(normed, layer.gate_up_proj.weight)), layer.down_proj.weight))
            nxt = layers[i + 1].input_layernorm.weight if i + 1 < len(layers) else self.model.norm.weight
            normed, residual = _add_rms(mlp, residual, nxt, d.eps)
        return normed

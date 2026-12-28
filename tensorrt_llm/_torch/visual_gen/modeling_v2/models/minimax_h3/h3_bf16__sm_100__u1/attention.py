# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F

from tensorrt_llm._torch.visual_gen.config import DiffusionModelConfig
from tensorrt_llm.visual_gen.args import AttentionConfig

from ....catalog.attention import KeyPadding
from ..components.attention import MiniMaxH3Attention, _dense_attention_model_config
from ..components.attention_adapters.base import H3AdapterBase, H3StepContext
from ..components.attention_adapters.runtime import H3AttentionRuntime
from ..ops.vsa import H3VSAMetadata
from .ops.dit_attn_cute import h3_dit_attn_cute
from .ops.qkv_qk_rope import h3_qkv_qk_norm_rope

# Per-block bitmask of heads whose online-softmax path stays enabled to avoid
# fast-exp2 polynomial retries on extreme-logit outlier heads.
BLOCK_ONLINE_HEAD_MASK: dict[int, int] = {
    45: 1 << 27,
    48: (1 << 9) | (1 << 34),
    49: 0x258000F262CE0C,
}


class H3Bf16Sm100U1DenseAttention(H3AdapterBase):
    """Single-GPU BF16 SM100 dense attention backed by 2-CTA CuTe-DSL FMHA."""

    accepted_inputs = frozenset({"key_padding_mask", "valid_seq_len", "precomputed_head_norm_max"})
    padded_config_description = "CUTEDSL_U1"

    def __init__(
        self,
        config: DiffusionModelConfig,
        backend: str,
        num_heads: int,
        head_dim: int,
        layer_idx: int,
        fallback_attn: H3AdapterBase,
        *,
        is_token_refiner: bool = False,
        module_name: str = "",
    ) -> None:
        super().__init__(num_heads=num_heads, head_dim=head_dim)
        del config
        self.backend = backend
        self.layer_idx = int(layer_idx) if layer_idx is not None else -1
        self.module_name = str(module_name or "")
        self._fallback_attn = fallback_attn
        self.deco = False
        self.sol = None
        self._is_token_refiner = bool(is_token_refiner or ("token_refiner" in self.module_name))
        self._online_head_mask = (
            0 if self._is_token_refiner else BLOCK_ONLINE_HEAD_MASK.get(self.layer_idx, 0)
        )
        self._poly_chunks = 0 if self._is_token_refiner else 2
        self._use_sm100_dit_attn = h3_dit_attn_cute.supports_attention(
            backend="VANILLA" if backend == "CUTEDSL" else backend,
            num_heads=num_heads,
            head_dim=head_dim,
        )
        self.heads_first = (backend in ("VANILLA", "CUTEDSL")) and not self._use_sm100_dit_attn

    @staticmethod
    def claims(attention_config: AttentionConfig) -> bool:
        return (
            attention_config.backend in ("VANILLA", "CUTEDSL")
            and getattr(attention_config, "quant_attention_config", None) is None
            and getattr(attention_config, "sparse_attention_config", None) is None
        )

    @staticmethod
    def key_padding(attention_config: AttentionConfig) -> KeyPadding:
        del attention_config
        return KeyPadding.MASK

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        batch_size: int | None = None,
        seq_len: int | None = None,
        seq_len_kv: int | None = None,
        key_padding_mask: torch.Tensor | None = None,
        valid_seq_len: int | None = None,
        precomputed_head_norm_max: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        del batch_size, seq_len, seq_len_kv, kwargs
        k_eff = k
        v_eff = v
        if valid_seq_len is not None and key_padding_mask is None:
            keys = int(valid_seq_len)
            if keys < 0 or keys > k.shape[1]:
                raise ValueError(
                    f"valid_seq_len must be in [0, {k.shape[1]}], got {valid_seq_len}."
                )
            if keys == 0:
                return q.new_zeros(q.shape)
            if keys < k.shape[1]:
                k_eff = k[:, :keys]
                v_eff = v[:, :keys]
        if self.backend in ("VANILLA", "CUTEDSL") and self._use_sm100_dit_attn:
            if h3_dit_attn_cute.can_use(
                enabled=self._use_sm100_dit_attn,
                q=q,
                k=k_eff,
                v=v_eff,
                key_padding_mask=key_padding_mask,
                sm_scale=self.scale,
                precomputed_head_norm_max=precomputed_head_norm_max,
            ):
                return h3_dit_attn_cute(
                    q,
                    k_eff,
                    v_eff,
                    sm_scale=self.scale,
                    is_token_refiner=self._is_token_refiner,
                    online_head_mask=self._online_head_mask,
                    poly_chunks=self._poly_chunks,
                    precomputed_head_norm_max=precomputed_head_norm_max,
                )
            mask = key_padding_mask[:, None, None, :] if key_padding_mask is not None else None
            return F.scaled_dot_product_attention(
                q.transpose(1, 2),
                k_eff.transpose(1, 2),
                v_eff.transpose(1, 2),
                attn_mask=mask,
                scale=self.scale,
            ).transpose(1, 2)
        if valid_seq_len is not None and key_padding_mask is None:
            return self._fallback_attn.forward(q, k, v, valid_seq_len=valid_seq_len)
        return self._fallback_attn.forward(q, k, v, key_padding_mask=key_padding_mask)


class H3Bf16Sm100U1Attention(MiniMaxH3Attention):
    """Single-GPU BF16 SM100 DiT attention with fused QKV head-norm-max co-design."""

    def __init__(
        self,
        *,
        hidden_size: int,
        num_attention_heads: int,
        attention_head_dim: int,
        qk_norm_eps: float,
        model_config: DiffusionModelConfig,
        layer_idx: int,
        module_name: str,
        attention_runtime: H3AttentionRuntime | None = None,
    ) -> None:
        super().__init__(
            hidden_size=hidden_size,
            num_attention_heads=num_attention_heads,
            attention_head_dim=attention_head_dim,
            qk_norm_eps=qk_norm_eps,
            model_config=model_config,
            layer_idx=layer_idx,
            module_name=module_name,
            attention_runtime=attention_runtime,
        )
        attn_cfg = getattr(model_config, "attention", None)
        backend = str(getattr(attn_cfg, "backend", "VANILLA") or "VANILLA").upper()
        if isinstance(self.attn, H3AdapterBase) and backend in ("VANILLA", "CUTEDSL"):
            dense_config = _dense_attention_model_config(model_config)
            self.attn = H3Bf16Sm100U1DenseAttention(
                dense_config,
                backend,
                self.attn.num_heads,
                self.attn.head_dim,
                layer_idx,
                self.attn,
                is_token_refiner=("token_refiner" in str(module_name or "")),
                module_name=str(module_name or ""),
            )
        vgm = model_config.visual_gen_mapping
        ulysses_size = vgm.ulysses_size if vgm is not None else 1
        self._fuse_qkv_head_norm_max = bool(
            ulysses_size == 1
            and self.fuse_qkv_qk_epilogue
            and getattr(self.attn, "backend", None) in ("VANILLA", "CUTEDSL")
            and getattr(self.attn, "_use_sm100_dit_attn", False)
            and not getattr(self.attn, "deco", False)
            and getattr(self.attn, "sol", None) is None
            and not getattr(self.attn, "_is_token_refiner", False)
        )

    def _project_qkv_with_norm(
        self,
        hidden_states: torch.Tensor,
        rotary_emb: Optional[tuple[torch.Tensor, torch.Tensor]],
        *,
        want_head_norm_max: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        if (
            want_head_norm_max
            and self._fuse_qkv_head_norm_max
            and h3_qkv_qk_norm_rope.can_use(
                enabled=self.fuse_qkv_qk_epilogue and self.fuse_qk_norm_rope,
                weight=self.qkv_proj.weight,
                norm_q_weight=self.norm_q.weight,
                norm_k_weight=self.norm_k.weight,
                hidden_states=hidden_states,
                rotary_emb=rotary_emb,
            )
        ):
            assert rotary_emb is not None
            batch_size, sequence_length = hidden_states.shape[:2]
            cos, sin = rotary_emb
            q_2d, k_2d, v_2d, head_norm_max = h3_qkv_qk_norm_rope.with_norm(
                hidden_states.reshape(sequence_length, hidden_states.shape[-1]),
                self.qkv_proj.weight,
                self.norm_q.weight,
                self.norm_k.weight,
                cos,
                sin,
            )
            return (
                q_2d.view(batch_size, sequence_length, self.local_q_dim),
                k_2d.view(batch_size, sequence_length, self.local_kv_dim),
                v_2d.view(batch_size, sequence_length, self.local_kv_dim),
                head_norm_max,
            )
        query, key, value = self._project_qkv(hidden_states, rotary_emb)
        return query, key, value, None

    def forward(
        self,
        hidden_states: torch.Tensor,
        rotary_emb: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        key_padding_mask: Optional[torch.Tensor] = None,
        timestep: Optional[torch.Tensor] = None,
        valid_seq_len: Optional[int] = None,
        vsa_metadata: H3VSAMetadata | None = None,
        token_tags: Optional[torch.Tensor] = None,
        step_context: H3StepContext | None = None,
    ) -> torch.Tensor:
        if self.use_async_ulysses:
            return self.forward_async(
                hidden_states,
                rotary_emb,
                key_padding_mask=key_padding_mask,
                timestep=timestep,
                valid_seq_len=valid_seq_len,
                token_tags=token_tags,
                step_context=step_context,
            )
        query, key, value, head_norm_max = self._project_qkv_with_norm(
            hidden_states,
            rotary_emb,
            want_head_norm_max=(key_padding_mask is None and valid_seq_len is None),
        )
        if head_norm_max is not None:
            hidden_states = self._attn_impl(
                query,
                key,
                value,
                key_padding_mask=key_padding_mask,
                discard_padded_queries=True,
                valid_seq_len=valid_seq_len,
                timestep=timestep,
                token_tags=token_tags,
                step_context=step_context,
                precomputed_head_norm_max=head_norm_max,
            )
        else:
            hidden_states = self._attn_impl(
                query,
                key,
                value,
                key_padding_mask=key_padding_mask,
                discard_padded_queries=True,
                valid_seq_len=valid_seq_len,
                timestep=timestep,
                token_tags=token_tags,
                step_context=step_context,
            )
        return self.to_out[0](hidden_states)

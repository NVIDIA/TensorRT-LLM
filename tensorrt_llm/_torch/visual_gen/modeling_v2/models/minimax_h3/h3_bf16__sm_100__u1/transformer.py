# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from tensorrt_llm._torch.visual_gen.config import DiffusionModelConfig

from ..components.attention import (
    MiniMaxH3Attention,
    MiniMaxH3VSAAttention,
    _dense_attention_model_config,
)
from ..components.attention_adapters.base import H3AdapterBase
from ..components.attention_adapters.runtime import H3AttentionRuntime
from ..components.linear import Linear
from ..components.mlp import GatedMLP
from ..components.sequence_sharder import shard_dit_inputs
from ..components.transformer import (
    MINIMAX_H3_MODALITY_NUM,
    MiniMaxH3LayoutInfo,
    MiniMaxH3StaticContext,
    MiniMaxH3StepAdaLN,
    MiniMaxH3Transformer3DModel,
    MiniMaxH3TransformerBlock,
    MiniMaxH3TransformerOutput,
    _detect_contiguous_pack_layout,
    _supports_xblk_adaln,
    _tensor_version,
)
from ..ops.adaln import gate_res_norm_mod as h3_gate_res_norm_mod
from ..ops.adaln import gate_res_norm_mod_ext as h3_gate_res_norm_mod_ext
from ..ops.adaln import norm_mod as h3_norm_mod
from ..ops.ffn_swiglu import h3_gate_up_swiglu
from ..ops.vsa import H3VSAMetadata, h3_vsa_attention
from .attention import H3Bf16Sm100U1Attention, H3Bf16Sm100U1DenseAttention
from .kernels.ffn_swiglu_cute import (
    ffn_swiglu_cute_available,
    ffn_swiglu_cute_fast,
    ffn_swiglu_cute_shape_ok,
)
from .kernels.gemm_gated_res_cute import (
    H3_DOWN_PROJ_K,
    H3_HIDDEN_DIM,
    H3_TO_OUT_K,
    gemm_gated_res_cute,
    gemm_gated_res_cute_available,
)
from .kernels.step_boundary_triton import (
    h3_fused_proj_in_fp32_to_bf16,
    h3_fused_proj_out_bf16_to_fp32,
)

try:
    import triton as _triton_mod  # noqa: F401

    _IS_TRITON_AVAILABLE = True
except Exception:
    _IS_TRITON_AVAILABLE = False

_ADALN_PLAN_CACHE: dict[tuple[Any, ...], list[Any]] = {}
_ADALN_PLAN_CACHE_MAX = 8


def clear_u1_adaln_plan_cache() -> None:
    """Release cached cross-request GPU AdaLN plan tensors."""
    _ADALN_PLAN_CACHE.clear()


def _uses_tf32_matmul() -> bool:
    """Match PyTorch's active FP32 matmul precision policy (TF32 vs IEEE FP32)."""
    try:
        fp32_prec = getattr(torch.backends.cuda.matmul, "fp32_precision", None)
        if isinstance(fp32_prec, str):
            if fp32_prec == "tf32":
                return True
            if fp32_prec == "ieee":
                return False
    except Exception:
        pass
    return bool(torch.backends.cuda.matmul.allow_tf32)


def _adaln_weight_fingerprint(transformer: Any) -> tuple[Any, ...]:
    """CPU-only fingerprint of all weights consumed by ``prepare_adaln_plan``."""
    raw_blocks = [getattr(block, "_orig_mod", block) for block in transformer.transformer_blocks]
    raw_norm_out = getattr(transformer.norm_out, "_orig_mod", transformer.norm_out)
    time_embedder = transformer.time_embedder

    def _tensor_fp(tensor: Any) -> Any:
        return None if tensor is None else (tensor.data_ptr(), tensor._version, tensor.dtype)

    parts: list[Any] = [
        id(transformer),
        _uses_tf32_matmul(),
        torch.get_float32_matmul_precision(),
        _tensor_fp(time_embedder.linear_1.weight),
        _tensor_fp(getattr(time_embedder.linear_1, "bias", None)),
        _tensor_fp(time_embedder.linear_2.weight),
        _tensor_fp(getattr(time_embedder.linear_2, "bias", None)),
        _tensor_fp(raw_norm_out.linear.weight),
        _tensor_fp(getattr(raw_norm_out.linear, "bias", None)),
    ]
    for block in raw_blocks:
        linear = block.adaln_proj.linear
        parts.append((_tensor_fp(linear.weight), _tensor_fp(getattr(linear, "bias", None))))
    return tuple(parts)


def h3_prepare_adaln_plan_fast(
    transformer: Any,
    unique_timesteps_per_step: list[torch.Tensor],
    *,
    schedule_key: tuple[Any, ...] | None = None,
    use_cache: bool = True,
    batched: bool = False,
    step_adaln_cls: type | None = MiniMaxH3StepAdaLN,
) -> list[Any] | None:
    """Fast ``prepare_adaln_plan`` with zero-sync cross-request cache."""
    if not unique_timesteps_per_step or not transformer.transformer_blocks:
        return None
    raw_blocks = [getattr(block, "_orig_mod", block) for block in transformer.transformer_blocks]
    raw_norm_out = getattr(transformer.norm_out, "_orig_mod", transformer.norm_out)
    if not all(
        hasattr(block, "adaln_proj") and hasattr(block.adaln_proj, "linear") for block in raw_blocks
    ):
        return None
    if any(
        getattr(block.adaln_proj.linear, "has_any_quant", False) for block in raw_blocks
    ) or getattr(raw_norm_out.linear, "has_any_quant", False):
        return None

    counts = [int(ts.shape[0]) for ts in unique_timesteps_per_step]
    if sum(counts) == 0:
        return None

    cache_key = None
    if use_cache and schedule_key is not None:
        dev = unique_timesteps_per_step[0].device
        cache_key = (
            schedule_key,
            str(dev),
            bool(batched),
            _adaln_weight_fingerprint(transformer),
        )
        cached_plan = _ADALN_PLAN_CACHE.get(cache_key)
        if cached_plan is not None:
            return cached_plan

    all_ts = (
        unique_timesteps_per_step[0]
        if len(unique_timesteps_per_step) == 1
        else torch.cat(unique_timesteps_per_step, dim=0)
    )
    time_embed_dtype = transformer.time_embedder.linear_1.weight.dtype
    all_proj = transformer.time_proj(all_ts).to(time_embed_dtype)
    if batched:
        all_temb = transformer.time_embedder(all_proj)
        per_step_temb = all_temb.split(counts, dim=0)
    else:
        per_step_proj = all_proj.split(counts, dim=0)
        per_step_temb = [transformer.time_embedder(proj) for proj in per_step_proj]
        all_temb = torch.cat(per_step_temb, dim=0)

    all_silu_fp32 = F.silu(all_temb)
    silu_by_dtype: dict[torch.dtype, torch.Tensor] = {}

    def _silu_for(dtype: torch.dtype) -> torch.Tensor:
        cached_tensor = silu_by_dtype.get(dtype)
        if cached_tensor is None:
            cached_tensor = all_silu_fp32.to(dtype)
            silu_by_dtype[dtype] = cached_tensor
        return cached_tensor

    mod_cols = 6 * transformer.config.hidden_size
    num_steps = len(counts)
    step_block_mods: list[list[torch.Tensor]] = [[] for _ in range(num_steps)]
    for raw_block in raw_blocks:
        linear = raw_block.adaln_proj.linear
        lin_dtype = getattr(linear, "dtype", linear.weight.dtype)
        all_mod = linear(_silu_for(lin_dtype))
        for step_mods, step_mod, num_ts in zip(
            step_block_mods, all_mod.split(counts, dim=0), counts, strict=True
        ):
            step_mods.append(step_mod.view(num_ts * MINIMAX_H3_MODALITY_NUM, mod_cols))

    norm_linear = raw_norm_out.linear
    norm_dtype = getattr(norm_linear, "dtype", norm_linear.weight.dtype)
    norm_in_all = _silu_for(norm_dtype)
    if batched:
        all_norm_out_mod = raw_norm_out.linear(norm_in_all)
        per_step_norm_out = all_norm_out_mod.split(counts, dim=0)
    else:
        per_step_norm_out = [
            raw_norm_out.linear(norm_in) for norm_in in norm_in_all.split(counts, dim=0)
        ]

    if step_adaln_cls is None:
        plan = [
            {
                "temb": temb,
                "block_mods": tuple(step_block_mods[step_idx]),
                "norm_out_mod": norm_mod,
            }
            for step_idx, (temb, norm_mod) in enumerate(
                zip(per_step_temb, per_step_norm_out, strict=True)
            )
        ]
    else:
        plan = [
            step_adaln_cls(
                temb=temb,
                block_mods=tuple(step_block_mods[step_idx]),
                norm_out_mod=norm_mod,
            )
            for step_idx, (temb, norm_mod) in enumerate(
                zip(per_step_temb, per_step_norm_out, strict=True)
            )
        ]

    if cache_key is not None:
        if len(_ADALN_PLAN_CACHE) >= _ADALN_PLAN_CACHE_MAX:
            _ADALN_PLAN_CACHE.pop(next(iter(_ADALN_PLAN_CACHE)))
        _ADALN_PLAN_CACHE[cache_key] = plan
    return plan


def _can_use_fused_fp32_proj(linear: nn.Module) -> bool:
    """True when a media projection is an unquantized, hook-free CUDA FP32 Linear."""
    return (
        _IS_TRITON_AVAILABLE
        and not torch.is_grad_enabled()
        and isinstance(linear, Linear)
        and not linear.has_any_quant
        and linear.tp_mode is None
        and linear.all_reduce is None
        and linear.weight is not None
        and linear.weight.is_cuda
        and linear.weight.dtype == torch.float32
        and not linear.weight.requires_grad
        and (
            linear.bias is None
            or (
                linear.bias.is_cuda
                and linear.bias.dtype == torch.float32
                and not linear.bias.requires_grad
            )
        )
        and not linear._forward_hooks
        and not linear._forward_pre_hooks
    )


def _supports_cute_bf16_linear(linear: object, in_features: int, out_features: int) -> bool:
    return (
        type(linear) is Linear
        and not linear.has_any_quant
        and not linear.has_bias
        and linear.all_reduce is None
        and linear.tp_size == 1
        and linear.in_features == in_features
        and linear.out_features == out_features
        and not linear._forward_hooks
        and not linear._forward_pre_hooks
    )


class H3Bf16Sm100U1TransformerBlock(MiniMaxH3TransformerBlock):
    """Single-GPU BF16 SM100 DiT block with CuTe-DSL gated-residual GEMM epilogues."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        model_config = kwargs.get("model_config")
        torch_dtype = (
            getattr(model_config, "torch_dtype", None) if model_config is not None else None
        )
        self._init_u1_fusion_flags(torch_dtype=torch_dtype)

    def _init_u1_fusion_flags(self, *, torch_dtype: Optional[torch.dtype] = None) -> None:
        if torch_dtype is None:
            norm_weight = getattr(self.norm1, "weight", None)
            torch_dtype = norm_weight.dtype if norm_weight is not None else torch.bfloat16
        self._cute_gemm_available = bool(
            self._fused_adaln and torch_dtype == torch.bfloat16 and gemm_gated_res_cute_available()
        )
        self._can_fuse_to_out_static = bool(
            self._cute_gemm_available
            and isinstance(self.attn, (MiniMaxH3Attention, MiniMaxH3VSAAttention))
            and not self.attn.use_async_ulysses
            and len(self.attn.to_out) == 1
            and _supports_cute_bf16_linear(self.attn.to_out[0], H3_TO_OUT_K, H3_HIDDEN_DIM)
        )
        self._can_fuse_down_proj_static = bool(
            self._cute_gemm_available
            and type(self.ff) is GatedMLP
            and self.ff._fuse_gate_up_swiglu_static
            and _supports_cute_bf16_linear(self.ff.down_proj, H3_DOWN_PROJ_K, H3_HIDDEN_DIM)
        )

    @classmethod
    def from_base_block(
        cls,
        base_block: MiniMaxH3TransformerBlock,
        *,
        torch_dtype: Optional[torch.dtype] = None,
    ) -> "H3Bf16Sm100U1TransformerBlock":
        block = cls.__new__(cls)
        nn.Module.__init__(block)
        block.norm1 = base_block.norm1
        block.attn = base_block.attn
        block.norm2 = base_block.norm2
        block.ff = base_block.ff
        block.adaln_proj = base_block.adaln_proj
        block._fused_adaln = bool(base_block._fused_adaln)
        block._init_u1_fusion_flags(torch_dtype=torch_dtype)
        return block

    def _can_use_cute_to_out(self, hidden_states: torch.Tensor) -> bool:
        if not self._can_fuse_to_out_static:
            return False
        to_out = self.attn.to_out[0]
        return (
            not self.attn._forward_hooks
            and not self.attn._forward_pre_hooks
            and not to_out._forward_hooks
            and not to_out._forward_pre_hooks
            and not to_out.has_any_quant
            and to_out.weight is not None
            and to_out.weight.dtype == torch.bfloat16
            and hidden_states.is_cuda
            and hidden_states.dtype == torch.bfloat16
            and hidden_states.ndim == 3
            and hidden_states.shape[0] == 1
            and hidden_states.shape[1] > 0
            and hidden_states.shape[-1] == H3_HIDDEN_DIM
            and not torch.is_grad_enabled()
        )

    def _can_use_cute_down_proj(
        self,
        hidden_states: torch.Tensor,
        norm_2d: torch.Tensor,
        adaln_indices: torch.Tensor,
    ) -> bool:
        if not self._can_fuse_down_proj_static:
            return False
        down = self.ff.down_proj
        gate_up = self.ff.gate_up_proj
        return (
            hidden_states.ndim == 3
            and hidden_states.shape[0] == 1
            and norm_2d.shape[0] == adaln_indices.shape[0]
            and not self.ff._forward_hooks
            and not self.ff._forward_pre_hooks
            and not gate_up._forward_hooks
            and not gate_up._forward_pre_hooks
            and not down._forward_hooks
            and not down._forward_pre_hooks
            and not down.has_any_quant
            and down.weight is not None
            and down.weight.dtype == torch.bfloat16
            and self.ff._can_fuse_gate_up_swiglu_bf16(norm_2d)
            and norm_2d.is_cuda
            and norm_2d.dtype == torch.bfloat16
            and norm_2d.shape[0] > 0
            and norm_2d.shape[-1] == H3_HIDDEN_DIM
            and not torch.is_grad_enabled()
        )

    def _can_use_u1_fast_swiglu(self, norm_2d: torch.Tensor) -> bool:
        if type(self.ff) is not GatedMLP or not self.ff._fuse_gate_up_swiglu_static:
            return False
        gate_up = self.ff.gate_up_proj
        return (
            not self.ff._forward_hooks
            and not self.ff._forward_pre_hooks
            and not gate_up._forward_hooks
            and not gate_up._forward_pre_hooks
            and ffn_swiglu_cute_available()
            and gate_up.weight is not None
            and ffn_swiglu_cute_shape_ok(tuple(gate_up.weight.shape), norm_2d.shape[-1])
            and self.ff._can_fuse_gate_up_swiglu_bf16(norm_2d)
            and norm_2d.is_cuda
            and norm_2d.dtype == torch.bfloat16
            and norm_2d.shape[0] > 0
            and not torch.is_grad_enabled()
        )

    def _forward_fused_adaln(
        self,
        hidden_states: torch.Tensor,
        temb: torch.Tensor,
        adaln_indices: torch.Tensor,
        rotary_emb: tuple[torch.Tensor, torch.Tensor],
        key_padding_mask: Optional[torch.Tensor] = None,
        timestep: Optional[torch.Tensor] = None,
        valid_seq_len: Optional[int] = None,
        vsa_metadata: H3VSAMetadata | None = None,
        token_tags: Optional[torch.Tensor] = None,
        *,
        step_context: Any = None,
        precomputed_mod: Optional[torch.Tensor] = None,
        prev_ff_output: Optional[torch.Tensor] = None,
        prev_gate_mlp: Optional[torch.Tensor] = None,
        defer_mlp_residual: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hidden_size = hidden_states.shape[-1]
        mod = precomputed_mod if precomputed_mod is not None else self.adaln_proj.table(temb)
        if prev_ff_output is not None:
            if prev_gate_mlp is None:
                raise ValueError("prev_gate_mlp must be provided with prev_ff_output.")
            hidden_states, norm_hidden_states = h3_gate_res_norm_mod_ext(
                hidden_states,
                prev_ff_output,
                prev_gate_mlp,
                self.norm1.weight,
                mod,
                adaln_indices,
                self.norm1.variance_epsilon,
                1,
                0,
            )
        else:
            norm_hidden_states = h3_norm_mod(
                hidden_states,
                self.norm1.weight,
                mod,
                adaln_indices,
                self.norm1.variance_epsilon,
                1,
                0,
            )

        is_vsa_attn = isinstance(self.attn, MiniMaxH3VSAAttention)
        if self._can_use_cute_to_out(hidden_states) and (
            not is_vsa_attn or vsa_metadata is not None
        ):
            if is_vsa_attn:
                query, key, value = self.attn._project_qkv(norm_hidden_states, rotary_emb)
                vsa_shape = (
                    *norm_hidden_states.shape[:2],
                    self.attn.local_num_attention_heads,
                    self.attn.head_dim,
                )
                vsa_gate = self.attn.to_gate_compress(norm_hidden_states).view(vsa_shape)
                attn_core = h3_vsa_attention(
                    query.view(vsa_shape),
                    key.view(vsa_shape),
                    value.view(vsa_shape),
                    vsa_gate,
                    vsa_metadata,
                    self.attn._attn_impl,
                    backend=self.attn._vsa_backend,
                ).flatten(2)
            else:
                if hasattr(self.attn, "_project_qkv_with_norm"):
                    query, key, value, head_norm_max = self.attn._project_qkv_with_norm(
                        norm_hidden_states,
                        rotary_emb,
                        want_head_norm_max=(key_padding_mask is None and valid_seq_len is None),
                    )
                else:
                    query, key, value = self.attn._project_qkv(norm_hidden_states, rotary_emb)
                    head_norm_max = None
                if head_norm_max is not None:
                    attn_core = self.attn._attn_impl(
                        query,
                        key,
                        value,
                        key_padding_mask=key_padding_mask,
                        discard_padded_queries=True,
                        valid_seq_len=valid_seq_len,
                        timestep=timestep,
                        token_tags=token_tags,
                        precomputed_head_norm_max=head_norm_max,
                    )
                else:
                    attn_core = self.attn._attn_impl(
                        query,
                        key,
                        value,
                        key_padding_mask=key_padding_mask,
                        discard_padded_queries=True,
                        valid_seq_len=valid_seq_len,
                        timestep=timestep,
                        token_tags=token_tags,
                    )
            to_out_w = self.attn.to_out[0].weight
            gate_msa = mod[:, 2 * hidden_size : 3 * hidden_size]
            hidden_states = gemm_gated_res_cute(
                attn_core, to_out_w, hidden_states, gate_msa, adaln_indices
            )
            norm_hidden_states = h3_norm_mod(
                hidden_states,
                self.norm2.weight,
                mod,
                adaln_indices,
                self.norm2.variance_epsilon,
                4,
                3,
            )
        else:
            attn_output = self.attn(
                norm_hidden_states,
                rotary_emb,
                key_padding_mask,
                timestep,
                valid_seq_len,
                vsa_metadata=vsa_metadata,
                token_tags=token_tags,
                step_context=step_context,
            )
            hidden_states, norm_hidden_states = h3_gate_res_norm_mod(
                hidden_states,
                attn_output,
                self.norm2.weight,
                mod,
                adaln_indices,
                self.norm2.variance_epsilon,
                2,
                4,
                3,
            )

        gate_mlp = mod[:, 5 * hidden_size : 6 * hidden_size]
        norm_2d = norm_hidden_states.reshape(-1, hidden_size)
        if not defer_mlp_residual and self._can_use_cute_down_proj(
            hidden_states, norm_2d, adaln_indices
        ):
            if self._can_use_u1_fast_swiglu(norm_2d):
                swiglu_out = ffn_swiglu_cute_fast(norm_2d, self.ff.gate_up_proj.weight)
            else:
                swiglu_out = h3_gate_up_swiglu(norm_2d, self.ff.gate_up_proj.weight)
            down_w = self.ff.down_proj.weight
            hidden_2d = hidden_states.reshape(-1, hidden_size)
            out_2d = gemm_gated_res_cute(swiglu_out, down_w, hidden_2d, gate_mlp, adaln_indices)
            return out_2d.reshape_as(hidden_states)

        if self._can_use_u1_fast_swiglu(norm_2d):
            swiglu_out = ffn_swiglu_cute_fast(norm_2d, self.ff.gate_up_proj.weight)
            ff_output = self.ff.down_proj(swiglu_out).reshape_as(norm_hidden_states)
        else:
            ff_output = self.ff(norm_2d).reshape_as(norm_hidden_states)
        if defer_mlp_residual:
            return hidden_states, ff_output, gate_mlp
        return hidden_states + gate_mlp.index_select(0, adaln_indices) * ff_output


def _supports_fused_down_proj_res(block: nn.Module) -> bool:
    """True when ``block`` fuses ``down_proj`` gated-residual into its own output."""
    orig = getattr(block, "_orig_mod", block)
    return (
        isinstance(orig, H3Bf16Sm100U1TransformerBlock)
        and bool(orig._fused_adaln)
        and bool(orig._can_fuse_down_proj_static)
        and not orig.ff._forward_hooks
        and not orig.ff._forward_pre_hooks
        and not orig.ff.gate_up_proj._forward_hooks
        and not orig.ff.gate_up_proj._forward_pre_hooks
        and not orig.ff.down_proj._forward_hooks
        and not orig.ff.down_proj._forward_pre_hooks
        and not orig.ff.down_proj.has_any_quant
        and not orig.ff.gate_up_proj.has_any_quant
        and orig.ff.down_proj.weight is not None
        and orig.ff.down_proj.weight.dtype == torch.bfloat16
        and orig.ff.gate_up_proj.weight is not None
        and orig.ff.gate_up_proj.weight.dtype == torch.bfloat16
    )


class H3Bf16Sm100U1Transformer3DModel(MiniMaxH3Transformer3DModel):
    """Single-GPU BF16 SM100 MiniMax-H3 DiT with fused step boundaries and CuTe-DSL blocks."""

    _supports_step_check_out = True

    def __init__(
        self,
        model_config: DiffusionModelConfig,
        *,
        attention_cls: type[MiniMaxH3Attention] | None = H3Bf16Sm100U1Attention,
        attention_runtime: H3AttentionRuntime | None = None,
    ) -> None:
        super().__init__(
            model_config, attention_cls=attention_cls, attention_runtime=attention_runtime
        )
        self._projection_act_dtype = (
            model_config.torch_dtype if self.proj_in.has_nvfp4 else torch.float32
        )
        self.transformer_blocks = nn.ModuleList(
            [
                H3Bf16Sm100U1TransformerBlock.from_base_block(
                    block, torch_dtype=model_config.torch_dtype
                )
                for block in self.transformer_blocks
            ]
        )
        dense_config = _dense_attention_model_config(model_config)
        attn_cfg = getattr(model_config, "attention", None)
        backend = str(getattr(attn_cfg, "backend", "VANILLA") or "VANILLA").upper()
        for layer_idx, refiner_block in enumerate(self.token_refiner.refiner_blocks):
            inner_attn = refiner_block.attn.attn
            if isinstance(inner_attn, H3AdapterBase) and backend in ("VANILLA", "CUTEDSL"):
                refiner_block.attn.attn = H3Bf16Sm100U1DenseAttention(
                    dense_config,
                    backend,
                    inner_attn.num_heads,
                    inner_attn.head_dim,
                    layer_idx,
                    inner_attn,
                    is_token_refiner=True,
                    module_name=f"token_refiner.refiner_blocks.{layer_idx}.attn",
                )

    def attach_layout_info(
        self,
        static_context: MiniMaxH3StaticContext,
        *,
        token_tags: torch.Tensor,
        video_indices: torch.Tensor,
        audio_indices: torch.Tensor,
        text_indices: torch.Tensor,
        cpu_token_tags: Optional[torch.Tensor] = None,
        cpu_video_indices: Optional[torch.Tensor] = None,
        cpu_audio_indices: Optional[torch.Tensor] = None,
        cpu_text_indices: Optional[torch.Tensor] = None,
        num_condition_video_rows: int = 0,
        timestep_plan: Optional[list[tuple[torch.Tensor, torch.Tensor]]] = None,
        cpu_timestep_plan: Optional[list[tuple[torch.Tensor, torch.Tensor]]] = None,
        proven_t2va_counts: Optional[tuple[int, int, int]] = None,
        precomputed_adaln_by_ts_idx: Optional[dict[int, tuple[torch.Tensor, torch.Tensor]]] = None,
        prevalidated_ts_idx_bounds: Optional[dict[int, tuple[torch.Tensor, int, int]]] = None,
    ) -> MiniMaxH3LayoutInfo:
        """Validate request-static layout tensors once and cache layout metadata."""
        sequence_length = static_context.sequence_length
        if token_tags.shape != (sequence_length,):
            raise ValueError(
                "token_tags and timestep_indices must match the packed sequence length."
            )

        has_existing_padding = False
        valid_seq_len_if_padded = None
        has_interior_padding = False

        if (
            proven_t2va_counts is not None
            and num_condition_video_rows == 0
            and sum(proven_t2va_counts) == sequence_length
            and int(text_indices.numel()) == proven_t2va_counts[0]
            and int(audio_indices.numel()) == proven_t2va_counts[1]
            and int(video_indices.numel()) == proven_t2va_counts[2]
        ):
            pack_kind: Optional[str] = "t2va"
            n_text, n_audio, n_video = proven_t2va_counts
            n_cond_video = 0
        else:
            tags_cpu = token_tags.detach().cpu() if cpu_token_tags is None else cpu_token_tags
            if tags_cpu.shape != (sequence_length,):
                raise ValueError(
                    "token_tags and timestep_indices must match the packed sequence length."
                )
            if tags_cpu.numel():
                tag_min = int(tags_cpu.min().item())
                tag_max = int(tags_cpu.max().item())
                if tag_min < -1 or tag_max >= MINIMAX_H3_MODALITY_NUM:
                    raise ValueError("token_tags values must be one of -1, 0, 1, or 2.")
                has_existing_padding = tag_min < 0
                if has_existing_padding:
                    valid_seq_len_if_padded = int((tags_cpu >= 0).sum().item())
                    if sequence_length > 1:
                        has_interior_padding = bool(
                            ((tags_cpu[:-1] < 0) & (tags_cpu[1:] >= 0)).any()
                        )

            vid_cpu = (
                video_indices.detach().cpu() if cpu_video_indices is None else cpu_video_indices
            )
            aud_cpu = (
                audio_indices.detach().cpu() if cpu_audio_indices is None else cpu_audio_indices
            )
            txt_cpu = text_indices.detach().cpu() if cpu_text_indices is None else cpu_text_indices
            pack_kind, n_text, n_audio, n_video, n_cond_video = _detect_contiguous_pack_layout(
                sequence_length,
                has_existing_padding,
                vid_cpu,
                aud_cpu,
                txt_cpu,
                num_condition_video_rows=num_condition_video_rows,
            )

        token_tags_nonneg = token_tags if not has_existing_padding else token_tags.clamp(min=0)
        validated_timesteps: dict[
            tuple[int, int], tuple[torch.Tensor, torch.Tensor, int | None, int | None]
        ] = {}
        adaln_indices_i32: dict[tuple[int, int], torch.Tensor] = {}
        if timestep_plan is not None:
            cpu_pairs = cpu_timestep_plan if cpu_timestep_plan is not None else timestep_plan
            idx_bounds_by_id: dict[int, tuple[torch.Tensor, int, int]] = (
                dict(prevalidated_ts_idx_bounds) if prevalidated_ts_idx_bounds is not None else {}
            )
            adaln_by_ts_idx: dict[int, tuple[torch.Tensor, torch.Tensor]] = (
                dict(precomputed_adaln_by_ts_idx) if precomputed_adaln_by_ts_idx is not None else {}
            )
            for (unique_ts, ts_idx), (_cpu_unique_ts, cpu_ts_idx) in zip(
                timestep_plan, cpu_pairs, strict=True
            ):
                if ts_idx.shape != (sequence_length,):
                    raise ValueError(
                        "token_tags and timestep_indices must match the packed sequence length."
                    )
                if ts_idx.numel():
                    cached_bounds = idx_bounds_by_id.get(id(ts_idx))
                    if cached_bounds is not None and cached_bounds[0] is ts_idx:
                        idx_min, idx_max = cached_bounds[1], cached_bounds[2]
                    else:
                        cached_cpu_bounds = idx_bounds_by_id.get(id(cpu_ts_idx))
                        if cached_cpu_bounds is not None and cached_cpu_bounds[0] is cpu_ts_idx:
                            idx_min, idx_max = cached_cpu_bounds[1], cached_cpu_bounds[2]
                        else:
                            idx_min = int(cpu_ts_idx.min().item())
                            idx_max = int(cpu_ts_idx.max().item())
                            idx_bounds_by_id[id(cpu_ts_idx)] = (cpu_ts_idx, idx_min, idx_max)
                    if idx_min < 0 or idx_max >= unique_ts.shape[0]:
                        raise ValueError(
                            "timestep_indices contains an index outside the timestep table."
                        )
                key = (id(ts_idx), id(unique_ts))
                validated_timesteps[key] = (
                    ts_idx,
                    unique_ts,
                    _tensor_version(ts_idx),
                    _tensor_version(unique_ts),
                )
                if ts_idx.device == token_tags_nonneg.device:
                    cached_adaln = adaln_by_ts_idx.get(id(ts_idx))
                    if cached_adaln is not None and cached_adaln[0] is ts_idx:
                        adaln_i32 = cached_adaln[1]
                    else:
                        adaln_i32 = (
                            (ts_idx * MINIMAX_H3_MODALITY_NUM + token_tags_nonneg)
                            .to(torch.int32)
                            .contiguous()
                        )
                        adaln_by_ts_idx[id(ts_idx)] = (ts_idx, adaln_i32)
                    adaln_indices_i32[key] = adaln_i32

        layout_info = MiniMaxH3LayoutInfo(
            sequence_length=sequence_length,
            token_tags=token_tags,
            token_tags_version=_tensor_version(token_tags),
            token_tags_nonneg=token_tags_nonneg,
            video_indices=video_indices,
            video_indices_version=_tensor_version(video_indices),
            audio_indices=audio_indices,
            audio_indices_version=_tensor_version(audio_indices),
            text_indices=text_indices,
            text_indices_version=_tensor_version(text_indices),
            has_existing_padding=has_existing_padding,
            valid_seq_len_if_padded=valid_seq_len_if_padded,
            has_interior_padding=has_interior_padding,
            pack_kind=pack_kind,
            n_text=n_text,
            n_audio=n_audio,
            n_video=n_video,
            n_cond_video=n_cond_video,
            validated_timesteps=validated_timesteps,
            adaln_indices_i32=adaln_indices_i32,
        )
        static_context.layout_info = layout_info
        return layout_info

    def prepare_adaln_plan(
        self,
        unique_timesteps_per_step: list[torch.Tensor],
        *,
        schedule_key: tuple[tuple[float, ...], ...] | None = None,
    ) -> Optional[list[MiniMaxH3StepAdaLN]]:
        try:
            return h3_prepare_adaln_plan_fast(
                self,
                unique_timesteps_per_step,
                schedule_key=schedule_key,
                use_cache=True,
                batched=False,
                step_adaln_cls=MiniMaxH3StepAdaLN,
            )
        except Exception:
            return super().prepare_adaln_plan(unique_timesteps_per_step)

    def forward(
        self,
        hidden_states: torch.Tensor,
        audio_hidden_states: torch.Tensor,
        encoder_hidden_states: Optional[torch.Tensor],
        timestep: torch.Tensor,
        conditioning_timesteps: torch.Tensor,
        timestep_indices: torch.Tensor,
        token_tags: torch.Tensor,
        position_ids: Optional[torch.Tensor],
        video_indices: torch.Tensor,
        audio_indices: torch.Tensor,
        text_indices: torch.Tensor,
        attention_kwargs: Optional[dict[str, object]] = None,
        return_dict: bool = True,
        static_context: Optional[MiniMaxH3StaticContext] = None,
        vsa_metadata: H3VSAMetadata | None = None,
        precomputed_adaln: Optional[MiniMaxH3StepAdaLN] = None,
        stack_cache: Any = None,
        step_check_out: Optional[
            tuple[torch.Tensor, int, int, list[bool]]
            | tuple[torch.Tensor, int, int, int, list[bool]]
        ] = None,
        *,
        step_context: Any = None,
    ) -> MiniMaxH3TransformerOutput | tuple[torch.Tensor, torch.Tensor]:
        del attention_kwargs, stack_cache
        if position_ids is None:
            if static_context is None:
                raise ValueError("position_ids is required when static_context is not provided.")
            sequence_length = static_context.sequence_length
        else:
            if position_ids.ndim != 2 or position_ids.shape[-1] != 3:
                raise ValueError(
                    f"position_ids must have shape [sequence_length, 3], got {list(position_ids.shape)}."
                )
            sequence_length = position_ids.shape[0]
        layout_info: Optional[MiniMaxH3LayoutInfo] = None
        if static_context is not None and static_context.layout_info is not None:
            candidate_info = static_context.layout_info
            if candidate_info.matches_layout(
                sequence_length, token_tags, video_indices, audio_indices, text_indices
            ):
                layout_info = candidate_info

        skip_tags = layout_info is not None
        skip_ts = layout_info is not None and layout_info.has_validated_timesteps(
            timestep_indices, conditioning_timesteps
        )
        self._validate_layout(
            sequence_length,
            token_tags,
            timestep_indices,
            conditioning_timesteps,
            skip_token_tags=skip_tags,
            skip_timestep_indices=skip_ts,
        )

        if static_context is None:
            if encoder_hidden_states is None or position_ids is None:
                raise ValueError(
                    "encoder_hidden_states and position_ids are required to prepare static context."
                )
            static_context = self.prepare_static_context(
                encoder_hidden_states,
                position_ids,
            )

        if static_context.sequence_length != sequence_length:
            raise ValueError("static_context RoPE length must match the packed sequence length.")

        if static_context.text_embeds.shape[1] != text_indices.numel():
            raise ValueError("text_indices must contain one entry for every cached text embedding.")

        text_embeds = static_context.text_embeds
        use_fused_proj_in = (
            self._projection_act_dtype == torch.float32
            and text_embeds.is_cuda
            and text_embeds.dtype == torch.bfloat16
            and hidden_states.is_cuda
            and audio_hidden_states.is_cuda
            and hidden_states.dtype in (torch.float32, torch.bfloat16, torch.float16)
            and audio_hidden_states.dtype in (torch.float32, torch.bfloat16, torch.float16)
            and layout_info is not None
            and layout_info.pack_kind in ("t2va", "fl2va")
            and hidden_states.shape[1] == layout_info.n_video
            and audio_hidden_states.shape[1] == layout_info.n_audio
            and not (
                text_embeds.requires_grad
                or hidden_states.requires_grad
                or audio_hidden_states.requires_grad
            )
            and _can_use_fused_fp32_proj(self.proj_in)
            and _can_use_fused_fp32_proj(self.audio_proj_in)
        )
        if use_fused_proj_in:
            assert layout_info is not None
            packed_hidden_states = torch.empty(
                (text_embeds.shape[0], sequence_length, text_embeds.shape[-1]),
                dtype=text_embeds.dtype,
                device=text_embeds.device,
            )
            n_text = layout_info.n_text
            n_audio = layout_info.n_audio
            if n_text > 0:
                packed_hidden_states[:, :n_text].copy_(text_embeds)
            if layout_info.pack_kind == "t2va":
                v_start = n_text + n_audio
                h3_fused_proj_in_fp32_to_bf16(
                    audio_hidden_states,
                    self.audio_proj_in.weight,
                    self.audio_proj_in.bias,
                    packed_hidden_states[:, n_text:v_start],
                )
                h3_fused_proj_in_fp32_to_bf16(
                    hidden_states,
                    self.proj_in.weight,
                    self.proj_in.bias,
                    packed_hidden_states[:, v_start:],
                )
            else:
                cond_video = layout_info.n_cond_video
                a_start = n_text + cond_video
                a_end = a_start + n_audio
                if cond_video > 0:
                    h3_fused_proj_in_fp32_to_bf16(
                        hidden_states[:, :cond_video],
                        self.proj_in.weight,
                        self.proj_in.bias,
                        packed_hidden_states[:, n_text:a_start],
                    )
                h3_fused_proj_in_fp32_to_bf16(
                    audio_hidden_states,
                    self.audio_proj_in.weight,
                    self.audio_proj_in.bias,
                    packed_hidden_states[:, a_start:a_end],
                )
                h3_fused_proj_in_fp32_to_bf16(
                    hidden_states[:, cond_video:],
                    self.proj_in.weight,
                    self.proj_in.bias,
                    packed_hidden_states[:, a_end:],
                )
        else:
            video_embeds = self.proj_in(hidden_states.to(self._projection_act_dtype))
            audio_embeds = self.audio_proj_in(audio_hidden_states.to(self._projection_act_dtype))
            if (
                layout_info is not None
                and layout_info.pack_kind == "t2va"
                and video_embeds.shape[1] == layout_info.n_video
                and audio_embeds.shape[1] == layout_info.n_audio
            ):
                packed_hidden_states = torch.cat(
                    (
                        text_embeds,
                        audio_embeds.to(text_embeds.dtype),
                        video_embeds.to(text_embeds.dtype),
                    ),
                    dim=1,
                )
            elif (
                layout_info is not None
                and layout_info.pack_kind == "fl2va"
                and video_embeds.shape[1] == layout_info.n_video
                and audio_embeds.shape[1] == layout_info.n_audio
            ):
                video_bf16 = video_embeds.to(text_embeds.dtype)
                cond_video = layout_info.n_cond_video
                packed_hidden_states = torch.cat(
                    (
                        text_embeds,
                        video_bf16[:, :cond_video],
                        audio_embeds.to(text_embeds.dtype),
                        video_bf16[:, cond_video:],
                    ),
                    dim=1,
                )
            else:
                packed_hidden_states = text_embeds.new_zeros(
                    (text_embeds.shape[0], sequence_length, text_embeds.shape[-1])
                )
                if not (
                    packed_hidden_states.requires_grad
                    or text_embeds.requires_grad
                    or video_embeds.requires_grad
                    or audio_embeds.requires_grad
                ):
                    packed_hidden_states.index_copy_(1, text_indices, text_embeds)
                    packed_hidden_states.index_copy_(
                        1, video_indices, video_embeds.to(text_embeds.dtype)
                    )
                    packed_hidden_states.index_copy_(
                        1, audio_indices, audio_embeds.to(text_embeds.dtype)
                    )
                else:
                    packed_hidden_states = packed_hidden_states.index_copy(
                        1, text_indices, text_embeds
                    )
                    packed_hidden_states = packed_hidden_states.index_copy(
                        1, video_indices, video_embeds.to(text_embeds.dtype)
                    )
                    packed_hidden_states = packed_hidden_states.index_copy(
                        1, audio_indices, audio_embeds.to(text_embeds.dtype)
                    )

        if precomputed_adaln is not None:
            temb = precomputed_adaln.temb
        else:
            temb = self.time_proj(conditioning_timesteps)
            temb = self.time_embedder(temb.to(self.time_embedder.linear_1.weight.dtype))
        cached_adaln_i32 = (
            layout_info.get_adaln_indices_i32(timestep_indices, conditioning_timesteps)
            if layout_info is not None
            else None
        )
        if cached_adaln_i32 is not None:
            adaln_indices = cached_adaln_i32
        else:
            token_tags_nonneg = (
                layout_info.token_tags_nonneg
                if layout_info is not None
                else token_tags.clamp(min=0)
            )
            adaln_indices = (timestep_indices * MINIMAX_H3_MODALITY_NUM + token_tags_nonneg).to(
                torch.int32
            )
        rotary_emb = static_context.rotary_emb
        (
            packed_hidden_states,
            adaln_indices,
            timestep_indices_for_norm,
            rotary_emb,
            key_padding_mask,
            valid_seq_len,
            padded_token_tags,
        ) = shard_dit_inputs(
            packed_hidden_states,
            adaln_indices,
            timestep_indices,
            token_tags,
            rotary_emb,
            self.sharder,
            self._padding_delivery,
            self._requires_trailing_padding,
            has_existing_padding=(
                layout_info.has_existing_padding if layout_info is not None else None
            ),
            valid_seq_len_if_padded=(
                layout_info.valid_seq_len_if_padded if layout_info is not None else None
            ),
            has_interior_padding=(
                layout_info.has_interior_padding if layout_info is not None else None
            ),
        )

        attention_inputs = {} if vsa_metadata is None else {"vsa_metadata": vsa_metadata}
        if self._takes_token_tags:
            attention_inputs["token_tags"] = padded_token_tags
        can_fuse_mlp_res = (
            packed_hidden_states.is_cuda
            and packed_hidden_states.dtype == torch.bfloat16
            and packed_hidden_states.ndim == 3
            and packed_hidden_states.shape[0] == 1
            and packed_hidden_states.shape[1] > 0
            and packed_hidden_states.shape[-1] == H3_HIDDEN_DIM
            and not torch.is_grad_enabled()
            and len(self.transformer_blocks) >= 1
            and all(_supports_fused_down_proj_res(block) for block in self.transformer_blocks)
        )
        can_defer = (
            not can_fuse_mlp_res
            and packed_hidden_states.dtype == torch.bfloat16
            and len(self.transformer_blocks) >= 2
            and all(_supports_xblk_adaln(block) for block in self.transformer_blocks)
        )
        pending_ff: Optional[torch.Tensor] = None
        pending_gate: Optional[torch.Tensor] = None
        block_mods: tuple[Optional[torch.Tensor], ...] = (
            precomputed_adaln.block_mods
            if precomputed_adaln is not None
            else (None,) * len(self.transformer_blocks)
        )
        for block, block_mod in zip(self.transformer_blocks, block_mods, strict=True):
            block_kwargs = dict(
                valid_seq_len=valid_seq_len, step_context=step_context, **attention_inputs
            )
            if block_mod is not None:
                block_kwargs["precomputed_mod"] = block_mod
            if can_defer:
                packed_hidden_states, pending_ff, pending_gate = block(
                    packed_hidden_states,
                    temb,
                    adaln_indices,
                    rotary_emb,
                    key_padding_mask,
                    timestep,
                    prev_ff_output=pending_ff,
                    prev_gate_mlp=pending_gate,
                    defer_mlp_residual=True,
                    **block_kwargs,
                )
            else:
                packed_hidden_states = block(
                    packed_hidden_states,
                    temb,
                    adaln_indices,
                    rotary_emb,
                    key_padding_mask,
                    timestep,
                    **block_kwargs,
                )

        norm_out_mod = precomputed_adaln.norm_out_mod if precomputed_adaln is not None else None
        if pending_ff is not None:
            packed_hidden_states = self.norm_out(
                packed_hidden_states,
                temb,
                timestep_indices_for_norm,
                precomputed_mod=norm_out_mod,
                prev_residual_add=(pending_ff, pending_gate, adaln_indices),
            )
        else:
            packed_hidden_states = self.norm_out(
                packed_hidden_states,
                temb,
                timestep_indices_for_norm,
                precomputed_mod=norm_out_mod,
            )
        packed_hidden_states = self.sharder.gather(
            packed_hidden_states,
            dim=1,
            unpad_to=sequence_length,
        )

        use_fused_proj_out = (
            self._projection_act_dtype == torch.float32
            and packed_hidden_states.is_cuda
            and packed_hidden_states.dtype == torch.bfloat16
            and not packed_hidden_states.requires_grad
            and layout_info is not None
            and layout_info.pack_kind in ("t2va", "fl2va")
            and _can_use_fused_fp32_proj(self.proj_out)
            and _can_use_fused_fp32_proj(self.audio_proj_out)
        )
        if use_fused_proj_out:
            assert layout_info is not None
            v_check: Optional[torch.Tensor] = None
            a_check: Optional[torch.Tensor] = None
            v_check_off = 0
            a_check_off = 0
            cond_v = 0
            cond_a = 0
            check_done_flag: Optional[list[bool]] = None
            if step_check_out is not None:
                if len(step_check_out) == 5:
                    check_base, row_offset, cond_v, cond_a, check_done_flag = step_check_out
                    v_check = check_base
                    a_check = check_base
                    v_check_off = int(row_offset)
                    a_check_off = int(row_offset) + 1
                else:
                    check_row, cond_v, cond_a, check_done_flag = step_check_out
                    v_check = check_row[0:1]
                    a_check = check_row[1:2]
            if layout_info.pack_kind == "t2va":
                a_start = layout_info.n_text
                v_start = a_start + layout_info.n_audio
                video_output = h3_fused_proj_out_bf16_to_fp32(
                    packed_hidden_states[:, v_start:],
                    self.proj_out.weight,
                    self.proj_out.bias,
                    check_bits=v_check,
                    check_offset=v_check_off,
                    cond_rows=cond_v,
                )
                audio_output = h3_fused_proj_out_bf16_to_fp32(
                    packed_hidden_states[:, a_start:v_start],
                    self.audio_proj_out.weight,
                    self.audio_proj_out.bias,
                    check_bits=a_check,
                    check_offset=a_check_off,
                    cond_rows=cond_a,
                )
            else:
                t_end = layout_info.n_text
                cond_video = layout_info.n_cond_video
                a_start = t_end + cond_video
                a_end = a_start + layout_info.n_audio
                video_output = torch.empty(
                    (
                        packed_hidden_states.shape[0],
                        layout_info.n_video,
                        self.proj_out.weight.shape[0],
                    ),
                    dtype=torch.float32,
                    device=packed_hidden_states.device,
                )
                if cond_video > 0:
                    h3_fused_proj_out_bf16_to_fp32(
                        packed_hidden_states[:, t_end:a_start],
                        self.proj_out.weight,
                        self.proj_out.bias,
                        out=video_output[:, :cond_video],
                        check_bits=(v_check if cond_v < cond_video else None),
                        check_offset=v_check_off,
                        cond_rows=cond_v,
                    )
                h3_fused_proj_out_bf16_to_fp32(
                    packed_hidden_states[:, a_end:],
                    self.proj_out.weight,
                    self.proj_out.bias,
                    out=video_output[:, cond_video:],
                    check_bits=v_check,
                    check_offset=v_check_off,
                    cond_rows=max(0, cond_v - cond_video),
                )
                audio_output = h3_fused_proj_out_bf16_to_fp32(
                    packed_hidden_states[:, a_start:a_end],
                    self.audio_proj_out.weight,
                    self.audio_proj_out.bias,
                    check_bits=a_check,
                    check_offset=a_check_off,
                    cond_rows=cond_a,
                )
            if check_done_flag is not None:
                check_done_flag[0] = True
        elif not self.proj_out.has_any_quant and not self.audio_proj_out.has_any_quant:
            if layout_info is not None and layout_info.pack_kind == "t2va":
                a_start = layout_info.n_text
                v_start = a_start + layout_info.n_audio
                video_hidden = packed_hidden_states[:, v_start:]
                audio_hidden = packed_hidden_states[:, a_start:v_start]
            elif layout_info is not None and layout_info.pack_kind == "fl2va":
                t_end = layout_info.n_text
                a_start = t_end + layout_info.n_cond_video
                a_end = a_start + layout_info.n_audio
                video_hidden = torch.cat(
                    (packed_hidden_states[:, t_end:a_start], packed_hidden_states[:, a_end:]),
                    dim=1,
                )
                audio_hidden = packed_hidden_states[:, a_start:a_end]
            else:
                video_hidden = packed_hidden_states.index_select(1, video_indices)
                audio_hidden = packed_hidden_states.index_select(1, audio_indices)
            video_output = self.proj_out(video_hidden.to(self._projection_act_dtype))
            audio_output = self.audio_proj_out(audio_hidden.to(self._projection_act_dtype))
        else:
            video_output = self.proj_out(
                packed_hidden_states.to(self._projection_act_dtype)
            ).index_select(1, video_indices)
            audio_output = self.audio_proj_out(
                packed_hidden_states.to(self._projection_act_dtype)
            ).index_select(1, audio_indices)

        if not return_dict:
            return video_output, audio_output
        return MiniMaxH3TransformerOutput(
            sample=video_output,
            audio_sample=audio_output,
        )

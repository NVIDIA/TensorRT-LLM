# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import math
import os
from typing import TYPE_CHECKING, Optional

import torch
from transformers import PretrainedConfig

from tensorrt_llm.functional import RotaryScalingType
from tensorrt_llm.mapping import Mapping

from ..model_config import ModelConfig
from ..modules.multi_stream_utils import maybe_execute_in_parallel
from ..modules.rms_norm import RMSNorm
from .attention import Attention
from .backends.fmha.registry import FmhaCls
from .backends.interface import PositionalEmbeddingParams
from .kernels.fused_qk_norm_rope_gate import (fused_qkv_gemma_rmsnorm_rope_gate,
                                              fused_sigmoid_mul_fp8,
                                              fused_sigmoid_mul_inplace)

_QKV_ROPE_TILING_ENABLED = os.environ.get("TRTLLM_ENABLE_QKV_ROPE_TILING",
                                          "0") == "1"

if TYPE_CHECKING:
    from .backends.trtllm import TrtllmAttention


# Move out from this class
def compute_yarn_parameters(
    config: PretrainedConfig, ) -> tuple[float, float, float, float]:
    """
    Refer to https://github.com/huggingface/transformers/blob/main/src/transformers/modeling_rope_utils.py#L197C1-L288C1
    Computes the inverse frequencies with NTK scaling. Please refer to the
    [original paper](https://huggingface.co/papers/2309.00071)
    Args:
        config ([`~transformers.PretrainedConfig`]):
            The original context length comes from
            ``rope_scaling["original_max_position_embeddings"]`` and defaults
            to ``config.max_position_embeddings`` when that key is absent.
    Returns:
        factor: float, the scaling factor for the RoPE embeddings
        low: float, the lower bound of the dimension range
        high: float, the upper bound of the dimension range
        attention_factor: float, the post-processing scaling factor applied to the computed cos/sin
    """

    # If config does not contain rope_scaling or rope_type is not yarn, it means the model is not using yarn
    rope_scaling = getattr(config, "rope_scaling", None)
    if rope_scaling is None or rope_scaling.get("rope_type", None) != "yarn":
        return 1.0, 0, 0, 1.0

    base = config.rope_theta
    partial_rotary_factor = config.partial_rotary_factor if hasattr(
        config, "partial_rotary_factor") else 1.0
    head_dim = getattr(config, "head_dim",
                       config.hidden_size // config.num_attention_heads)
    dim = int(head_dim * partial_rotary_factor)
    factor = rope_scaling.get("factor")
    attention_factor = rope_scaling.get("attention_factor")
    mscale = rope_scaling.get("mscale")
    mscale_all_dim = rope_scaling.get("mscale_all_dim")

    original_max_position_embeddings = rope_scaling.get(
        "original_max_position_embeddings", config.max_position_embeddings)
    if factor is None:
        factor = config.max_position_embeddings / original_max_position_embeddings

    def get_mscale(scale, mscale=1):
        if scale <= 1:
            return 1.0
        return 0.1 * mscale * math.log(scale) + 1.0

    # Sets the attention factor as suggested in the paper
    if attention_factor is None:
        if mscale and mscale_all_dim:
            attention_factor = float(
                get_mscale(factor, mscale) / get_mscale(factor, mscale_all_dim))
        else:
            attention_factor = get_mscale(factor)

    # Optional config options
    # beta_fast/beta_slow: as suggested in the paper, default to 32/1 (correspondingly)
    beta_fast = rope_scaling.get("beta_fast") or 32
    beta_slow = rope_scaling.get("beta_slow") or 1

    # Compute the inverse frequencies
    def find_correction_dim(num_rotations, dim, base, max_position_embeddings):
        """Inverse dimension formula to find the dimension based on the number of rotations"""
        return (dim *
                math.log(max_position_embeddings /
                         (num_rotations * 2 * math.pi))) / (2 * math.log(base))

    def find_correction_range(low_rot, high_rot, dim, base,
                              max_position_embeddings, truncate):
        """Find dimension range bounds based on rotations"""
        low = find_correction_dim(low_rot, dim, base, max_position_embeddings)
        high = find_correction_dim(high_rot, dim, base, max_position_embeddings)
        if truncate:
            low = math.floor(low)
            high = math.ceil(high)
        return max(low, 0), min(high, dim - 1)

    truncate = rope_scaling.get("truncate", True)
    low, high = find_correction_range(beta_fast, beta_slow, dim, base,
                                      original_max_position_embeddings,
                                      truncate)

    # These parts are implemented in the fusedQKNormRopeKernel.cu
    # # def linear_ramp_factor(min, max, dim):
    # #     if min == max:
    # #         max += 0.001  # Prevent singularity

    # #     linear_func = (torch.arange(dim, dtype=torch.float32) - min) / (max - min)
    # #     ramp_func = torch.clamp(linear_func, 0, 1)
    # #     return ramp_func

    # # Note on variable naming: "interpolation" comes from the original technique, where we interpolate the position IDs
    # # to expand the possible context length. In other words, interpolation = apply scaling factor.
    # # pos_freqs = base ** (torch.arange(0, dim, 2).to(device=device, dtype=torch.float) / dim)
    # # inv_freq_extrapolation = 1.0 / pos_freqs
    # # inv_freq_interpolation = 1.0 / (factor * pos_freqs)

    # # # Get n-dimensional rotational scaling corrected for extrapolation
    # # inv_freq_extrapolation_factor = 1 - linear_ramp_factor(low, high, dim // 2).to(device=device, dtype=torch.float)
    # # inv_freq = (
    # #     inv_freq_interpolation * (1 - inv_freq_extrapolation_factor)
    # #     + inv_freq_extrapolation * inv_freq_extrapolation_factor
    # # )
    # # return inv_freq, attention_factor
    return factor, low, high, attention_factor


class QKNormRoPEAttention(Attention):
    """
    QKNormRoPEAttention is a custom attention layer that applies QK norm and RoPE to the input tensor.
    It is used in the ExaOne4, Gemma3 and Qwen3 models.
    It is a subclass of Attention, and overrides the apply_rope method to apply QK norm and RoPE.
    """

    # Prefill output gates write o_proj's E4M3 input (_output_gate_fp8_scale).
    fp8_output_gate: bool = False

    def __init__(
        self,
        *,
        hidden_size: int,
        num_attention_heads: int,
        num_key_value_heads: int,
        max_position_embeddings: int,
        bias: bool,
        pos_embd_params: Optional[PositionalEmbeddingParams] = None,
        skip_rope: bool = False,
        fuse_qk_norm_rope: bool = True,
        layer_idx: Optional[int] = None,
        dtype: torch.dtype = None,
        dense_bias: Optional[bool] = None,
        config: ModelConfig,
        q_scaling: float = 1.0,
        disable_deep_gemm: bool = False,
        use_gemma_rms_norm: bool = False,
        attn_output_gate: Optional[bool] = None,
        is_qk_norm: bool = True,
        reduce_output: bool = True,
        rope_fusion: Optional[bool] = True,
        mapping_with_cp: Optional[Mapping] = None,
        head_dim: Optional[int] = None,
        use_gqa_decode_fmha: bool = False,
        fp8_output_gate: bool = False,
        context_fmha_head_dim_per_stage_kv: int = 0,
        context_last_rows_only: bool = False,
        fmha_libs: list[str | FmhaCls] | None = None,
    ):
        self.pretrained_config = config.pretrained_config

        self.fuse_qk_norm_rope = fuse_qk_norm_rope
        self.skip_rope = skip_rope
        # Gemma-style RMSNorm (scale by (1 + weight)) is supported by the fused
        # qk_norm_rope kernel via the use_gemma flag threaded through below.
        self.use_gemma_rms_norm = use_gemma_rms_norm
        self._fuse_qk_norm_rope_gate = False
        self.fp8_output_gate = fp8_output_gate

        # If fuse_qk_norm_rope is true, do not apply fused RoPE in attention OP, and self.rotary_emb
        # will be skipped in the overridden apply_rope. rope_fusion=None lets
        # the attention backend decide.
        if (self.fuse_qk_norm_rope or skip_rope or attn_output_gate
                or use_gemma_rms_norm):
            rope_fusion = False
        self.is_qk_norm = is_qk_norm
        assert not (fuse_qk_norm_rope and skip_rope
                    ), "Fusing qk norm and skipping rope is not supported"

        super().__init__(
            hidden_size=hidden_size,
            num_attention_heads=num_attention_heads,
            num_key_value_heads=num_key_value_heads,
            max_position_embeddings=max_position_embeddings,
            bias=bias,
            pos_embd_params=pos_embd_params,
            rope_fusion=rope_fusion,
            layer_idx=layer_idx,
            dtype=dtype,
            dense_bias=dense_bias,
            config=config,
            q_scaling=q_scaling,
            disable_deep_gemm=disable_deep_gemm,
            attn_output_gate=attn_output_gate,
            reduce_output=reduce_output,
            mapping_with_cp=mapping_with_cp,
            head_dim=head_dim,
            use_gqa_decode_fmha=use_gqa_decode_fmha,
            context_fmha_head_dim_per_stage_kv=
            context_fmha_head_dim_per_stage_kv,
            context_last_rows_only=context_last_rows_only,
            fmha_libs=fmha_libs,
        )

        self.q_norm = RMSNorm(hidden_size=self.head_dim,
                              eps=self.pretrained_config.rms_norm_eps,
                              dtype=self.pretrained_config.torch_dtype,
                              has_weights=is_qk_norm,
                              use_gemma=use_gemma_rms_norm)
        self.k_norm = RMSNorm(hidden_size=self.head_dim,
                              eps=self.pretrained_config.rms_norm_eps,
                              dtype=self.pretrained_config.torch_dtype,
                              has_weights=is_qk_norm,
                              use_gemma=use_gemma_rms_norm)
        self.aux_stream = torch.cuda.Stream()
        self.ln_events = [torch.cuda.Event(), torch.cuda.Event()]

    def _get_qk_norm_rotary_dim(self) -> int:
        partial_rotary_factor = getattr(self.pretrained_config,
                                        "partial_rotary_factor", 1.0)
        return int(self.head_dim * partial_rotary_factor)

    def _can_use_fused_qk_norm_rope_gate(
            self, qkv: torch.Tensor,
            position_ids: Optional[torch.Tensor]) -> bool:
        if not self._fuse_qk_norm_rope_gate:
            return False
        # YaRN takes its factor from max_position_embeddings, so it can be on
        # while the config factor (rope.scale below) is 1.0. The fused gate
        # kernel rotates with a table that has no YaRN; apply_qk_norm_rope
        # applies it.
        if compute_yarn_parameters(self.pretrained_config)[0] != 1.0:
            return False
        if torch.version.hip is not None or qkv.device.type != "cuda":
            return False
        if qkv.dim() != 2 or qkv.stride(-1) != 1:
            return False
        if qkv.dtype not in (torch.bfloat16, torch.float16):
            return False
        if position_ids is None or position_ids.dim() > 3:
            return False
        if position_ids.dtype not in (torch.int32, torch.int64):
            return False
        use_mrope = position_ids.dim() == 3
        if use_mrope and not (getattr(
                self.pos_embd_params, "mrope_interleaved", False) and getattr(
                    self.pos_embd_params, "mrope_section", None) is not None
                              and position_ids.shape[0] == 3):
            return False
        expected_positions = qkv.shape[0] * (3 if use_mrope else 1)
        if position_ids.numel() != expected_positions:
            return False
        if not (self.attn_output_gate and self.fuse_qk_norm_rope
                and self.is_qk_norm and self.use_gemma_rms_norm
                and not self.skip_rope):
            return False
        if self.pos_embd_params is None or self.pos_embd_params.rope is None:
            return False
        if not self.pos_embd_params.is_neox or self.rotary_emb is None:
            return False
        rope = self.pos_embd_params.rope
        if rope.scale_type not in (RotaryScalingType.none,
                                   RotaryScalingType.mrope):
            return False
        if rope.scale != 1.0:
            return False
        rotary_dim = self._get_qk_norm_rotary_dim()
        return (rotary_dim == rope.dim and rotary_dim > 0
                and rotary_dim <= self.head_dim and rotary_dim % 2 == 0)

    def preprocess_qkv(self, qkv, position_ids, attn_metadata=None):
        """Fuse gate split + gemma QK norm + RoPE into a single Triton kernel
        when supported; otherwise fall back to the generic unfused path.

        With attn_metadata (a GQA decode layer) and a generation-only step the
        GQA decode library takes, the kernel also writes the FP8 query and
        appends FP8 K / V, or the library's split-KV decode kernel runs it.
        """
        if not self._can_use_fused_qk_norm_rope_gate(qkv, position_ids):
            return super().preprocess_qkv(qkv, position_ids, attn_metadata)
        use_mrope = position_ids.dim() == 3
        positions = (position_ids.reshape(3, -1)
                     if use_mrope else position_ids.reshape(-1)).contiguous()
        mrope_section = (tuple(self.pos_embd_params.mrope_section)
                         if use_mrope else None)
        gqa_decode = None
        if attn_metadata is not None:
            attn: "TrtllmAttention" = self.attn
            gqa_decode = attn.gqa_decode_fmha
        if gqa_decode is not None and qkv.dtype == torch.bfloat16:
            plan = gqa_decode.kv_append_plan(attn_metadata, qkv.shape[0])
            # The split-KV decode kernel runs the prologue itself when it takes
            # the call; it always applies the gate, so the gate is offered.
            if (plan is not None and self.attn_output_gate
                    and self.sparse_attn_hooks is None):
                plan.fold = gqa_decode.fold_inputs(
                    plan, qkv, self.q_norm.weight, self.k_norm.weight,
                    self.rotary_emb.rotary_cos_sin,
                    positions, self.q_norm.variance_epsilon,
                    self._get_qk_norm_rotary_dim(), mrope_section)
            if plan is not None and plan.fold is not None:
                num_tokens = qkv.shape[0]
                packed = (self.num_heads +
                          2 * self.num_key_value_heads) * self.head_dim
                # The prologue is deferred: q is the raw projection, which the
                # FMHA manager hands only to libraries declaring
                # supports_deferred_prologue. The gate is the raw gate columns,
                # as the prologue would copy them.
                gate = qkv[:, :2 * self.q_size].view(
                    num_tokens, self.num_heads,
                    2 * self.head_dim)[:, :, self.head_dim:]
                return qkv[:, :packed], None, None, gate, plan
            if plan is not None:
                qkv, gate = gqa_decode.run_prologue(
                    plan, qkv, self.q_norm.weight, self.k_norm.weight,
                    self.rotary_emb.rotary_cos_sin,
                    positions, self.q_norm.variance_epsilon,
                    self._get_qk_norm_rotary_dim(), mrope_section)
                return qkv, None, None, gate, plan
        qkv, gate = fused_qkv_gemma_rmsnorm_rope_gate(
            qkv,
            self.q_norm.weight,
            self.k_norm.weight,
            self.rotary_emb.rotary_cos_sin,
            positions,
            self.q_norm.variance_epsilon,
            self.num_heads,
            self.num_key_value_heads,
            self.head_dim,
            self._get_qk_norm_rotary_dim(),
            mrope_section,
            enable_tiling=_QKV_ROPE_TILING_ENABLED,
        )
        return qkv, None, None, gate, None

    def apply_output_gate(self, attention_output: torch.Tensor,
                          gate: torch.Tensor) -> torch.Tensor:
        if (self._fuse_qk_norm_rope_gate and torch.version.hip is None
                and attention_output.device.type == "cuda"
                and attention_output.dim() == 2
                and attention_output.stride(-1) == 1 and gate.dim() in (2, 3)
                and gate.stride(-1) == 1
                and gate.numel() == attention_output.numel()):
            fp8_scale = self._output_gate_fp8_scale(attention_output)
            if fp8_scale is not None:
                return fused_sigmoid_mul_fp8(attention_output, gate, fp8_scale)
            fused_sigmoid_mul_inplace(attention_output, gate)
            return attention_output
        return super().apply_output_gate(attention_output, gate)

    # With fp8_output_gate, calls of at least this many rows (prefill-sized) have the gate kernel write o_proj's
    # E4M3 input where o_proj takes one (Linear.static_fp8_input_scale); smaller calls keep the BF16 gate.
    _OUTPUT_GATE_FP8_MIN_TOKENS = 1024

    def _output_gate_fp8_scale(
            self, attention_output: torch.Tensor) -> Optional[torch.Tensor]:
        rows = attention_output.shape[0]
        if (not self.fp8_output_gate or rows < self._OUTPUT_GATE_FP8_MIN_TOKENS
                or attention_output.dtype != torch.bfloat16):
            return None
        return self.o_proj.static_fp8_input_scale(rows)

    def apply_qk_norm(self, q, k):

        def q_l2norm():
            return self.q_norm(q.reshape(-1, self.head_dim)).reshape(
                -1, self.q_size)

        def k_l2norm():
            return self.k_norm(k.reshape(-1, self.head_dim)).reshape(
                -1, self.kv_size)

        q, k = maybe_execute_in_parallel(
            q_l2norm,
            k_l2norm,
            self.ln_events[0],
            self.ln_events[1],
            self.aux_stream,
            disable_on_compile=True,
        )

        return q, k

    def apply_qk_norm_rope(self, qkv, position_ids):
        factor, low, high, attention_factor = compute_yarn_parameters(
            self.pretrained_config)

        rotary_dim = self._get_qk_norm_rotary_dim()

        # Interleaved mRoPE: position_ids is 3D [3, ...] (temporal/height/width)
        # and each rotary half-dim picks a section per
        # MRotaryEmbedding.apply_interleaved_rope. Fall back to plain RoPE for
        # 2D/1D position_ids (e.g. dummy requests), mirroring the unfused path.
        mrope_section = getattr(self.pos_embd_params, "mrope_section", None)
        use_mrope = bool(
            getattr(self.pos_embd_params, "mrope_interleaved", False)
        ) and mrope_section is not None and position_ids.dim() == 3
        if use_mrope:
            # [3, num_tokens] row-major (sec*num_tokens + token); the upstream 3D
            # position_ids may be a non-contiguous view, and the op requires
            # contiguous, so force it here.
            position_ids_arg = position_ids.reshape(3, -1).contiguous().to(
                torch.int32)
            mrope_section1, mrope_section2 = mrope_section[1], mrope_section[2]
        else:
            position_ids_arg = position_ids.reshape(-1).contiguous().to(
                torch.int32)
            mrope_section1, mrope_section2 = 0, 0

        torch.ops.trtllm.fused_qk_norm_rope(
            qkv, self.num_heads, self.num_key_value_heads,
            self.num_key_value_heads, self.head_dim, rotary_dim,
            self.q_norm.variance_epsilon, self.q_norm.weight,
            self.k_norm.weight, self.pos_embd_params.rope.theta,
            self.pos_embd_params.is_neox, position_ids_arg, factor, low, high,
            attention_factor, self.is_qk_norm, self.use_gemma_rms_norm,
            use_mrope, mrope_section1, mrope_section2)
        return qkv, None, None

    def apply_rope(self, q: torch.Tensor, k: Optional[torch.Tensor],
                   v: Optional[torch.Tensor], position_ids: torch.Tensor):
        """
        The apply_rope method is called in the forward method of the Attention class.
        The apply_rope method is overridden in this class to apply QK norm and RoPE to the input tensor.
        """
        # Apply QK norm before RoPE.
        if not self.fuse_qk_norm_rope:
            q, k, v = self.split_qkv(q, k, v)
            q, k = self.apply_qk_norm(q, k)
            if not self.skip_rope:
                return super().apply_rope(q, k, v, position_ids)
            else:
                return q, k, v

        qkv = q
        if k is not None and v is not None:
            qkv = torch.concat([q, k, v], dim=-1)
        return self.apply_qk_norm_rope(qkv, position_ids)

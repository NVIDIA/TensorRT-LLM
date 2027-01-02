# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
"""TensorRT-LLM PyTorch backend implementation for Gemma4 text model."""

import copy
import dataclasses
import functools
import math
import weakref
from typing import TYPE_CHECKING, Any, Dict, Literal, Optional, Tuple, Union

import torch
import torch.nn.functional as F
import transformers
from packaging.version import Version
from torch import nn

from tensorrt_llm._torch.attention.qk_norm_attention import QKNormRoPEAttention
from tensorrt_llm._torch.models.checkpoints.base_weight_mapper import BaseWeightMapper
from tensorrt_llm._torch.moe.fused_moe.activation import SimpleActivation
from tensorrt_llm._torch.moe.fused_moe.create_moe import create_moe
from tensorrt_llm._torch.moe.fused_moe.interface import MoEWeightLoadingMode
from tensorrt_llm._torch.moe.fused_moe.routing import BaseMoeRoutingMethod
from tensorrt_llm._utils import env_switch, get_sm_version, is_sm_100f
from tensorrt_llm.functional import PositionEmbeddingType, RotaryScalingType
from tensorrt_llm.logger import logger
from tensorrt_llm.mapping import Mapping

from ..attention.backends import (
    AttentionMetadata,
    FlashInferAttentionMetadata,
    TrtllmAttentionMetadata,
)
from ..attention.backends.interface import (
    AttentionMask,
    CustomAttentionMask,
    PositionalEmbeddingParams,
    PredefinedAttentionMask,
    RopeParams,
)
from ..attention.backends.trtllm import trtllm_supports_swa_scratch_reuse
from ..attention.metadata.core import TrtllmCoreMetadata
from ..distributed import AllReduce
from ..flashinfer_utils import IS_FLASHINFER_AVAILABLE
from ..kernels.fused_ops.gelu_tanh_mul import gelu_tanh_mul
from ..kernels.fused_ops.gelu_tanh_mul_fp4_quant import gelu_tanh_mul_fp4_quant
from ..kernels.fused_ops.gelu_tanh_mul_fp8_quant import gelu_tanh_mul_fp8_quant
from ..kernels.fused_ops.rmsnorm_fp4_quant import rmsnorm_fp4_quant, rmsnorm_fp4_quant_available
from ..kernels.fused_ops.rmsnorm_residual_add import (
    rmsnorm_fp8_quant,
    rmsnorm_residual_add,
    rmsnorm_residual_add_scale,
)
from ..kernels.fused_ops.soft_cap_logits import soft_cap_logits
from ..model_config import KVCacheLayerSpec, ModelConfig
from ..modules.decoder_layer import DecoderLayer
from ..modules.embedding import Embedding, embedding_gather
from ..modules.gated_mlp import GatedMLP
from ..modules.gemma4.clustered_logits import clustered_logits
from ..modules.gemma4.fused_qkv import gemma4_fused_qkv_norm_rope_quant
from ..modules.linear import (
    FP8QDQLinearMethod,
    Linear,
    TensorParallelMode,
    WeightMode,
    WeightsLoadingConfig,
)
from ..modules.rms_norm import RMSNorm
from ..pyexecutor.breakable_cuda_graph import is_in_breakable_cuda_graph
from ..pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from ..speculative.interface import SpecMetadata
from ..utils import ActivationType, Fp4QuantizedTensor, is_torch_compiling
from .modeling_gemma3 import build_gemma_attention_mask, build_gemma_context_variable_window
from .modeling_speculative import (
    _SPECULATIVE_POSITION_HEADROOM,
    SpecDecOneEngineForCausalLM,
    _slice_spec_position_ids,
)
from .modeling_utils import (
    DecoderModel,
    DecoderModelForCausalLM,
    moe_experts_quant_config,
    register_auto_model,
)

if TYPE_CHECKING:
    from tensorrt_llm.llmapi.llm_args import TorchLlmArgs

    from .modeling_gemma4mm import Gemma4ForConditionalGeneration

_MIN_TRANSFORMERS_FOR_GEMMA4 = "5.5.0"

# Runs the trailing KV-shared layers on the last row of each sequence during prefill.
KV_SHARED_LAST_ROWS_ENV = "TRTLLM_GEMMA4_KV_SHARED_LAST_ROWS_ENABLED"
if Version(transformers.__version__) < Version(_MIN_TRANSFORMERS_FOR_GEMMA4):
    raise ImportError(
        f"Gemma4 requires transformers>={_MIN_TRANSFORMERS_FOR_GEMMA4}, "
        f"but found transformers=={transformers.__version__}. "
        f"Please upgrade: pip install 'transformers>={_MIN_TRANSFORMERS_FOR_GEMMA4}'"
    )

from transformers import Gemma4TextConfig  # noqa: E402


def _get_gemma4_per_layer_config(
    config: Gemma4TextConfig,
    layer_idx: int,
) -> Optional[Gemma4TextConfig]:
    """Return concrete layer geometry when Transformers provides it."""
    per_layer_config = getattr(config, "per_layer_config", None)
    if per_layer_config is None:
        return None
    return per_layer_config[layer_idx]


def _get_gemma4_layer_head_dim(config: Gemma4TextConfig, layer_idx: int) -> int:
    """Resolve one layer's head dimension across Gemma4 config schemas."""
    layer_config = _get_gemma4_per_layer_config(config, layer_idx)
    if layer_config is not None:
        return layer_config.head_dim

    head_dim = config.head_dim
    if config.layer_types[layer_idx] == "sliding_attention":
        return head_dim
    global_head_dim = getattr(config, "global_head_dim", None)
    return global_head_dim if global_head_dim is not None else head_dim


def _get_gemma4_layer_num_q_heads(config: Gemma4TextConfig, layer_idx: int) -> int:
    """Resolve the query-head count from concrete per-layer geometry."""
    layer_config = _get_gemma4_per_layer_config(config, layer_idx)
    if layer_config is not None:
        return layer_config.num_attention_heads
    return config.num_attention_heads


def _get_gemma4_layer_num_kv_heads(config: Gemma4TextConfig, layer_idx: int) -> int:
    """Resolve one layer's KV-head count across Gemma4 config schemas."""
    layer_config = _get_gemma4_per_layer_config(config, layer_idx)
    if layer_config is not None:
        return layer_config.num_key_value_heads

    num_kv_heads = config.num_key_value_heads
    is_sliding = config.layer_types[layer_idx] == "sliding_attention"
    if not is_sliding and getattr(config, "attention_k_eq_v", False):
        return getattr(config, "num_global_key_value_heads", None) or num_kv_heads
    return num_kv_heads


def _get_gemma4_kv_cache_layer_specs(config: Gemma4TextConfig) -> list[KVCacheLayerSpec]:
    """Translate Gemma4 config schemas into model-agnostic KV geometry."""
    sliding_window = getattr(config, "sliding_window", None)
    return [
        KVCacheLayerSpec(
            head_dim=_get_gemma4_layer_head_dim(config, layer_idx),
            num_kv_heads=_get_gemma4_layer_num_kv_heads(config, layer_idx),
            num_q_heads=_get_gemma4_layer_num_q_heads(config, layer_idx),
            attention_window=(
                int(sliding_window)
                if sliding_window is not None
                and config.layer_types[layer_idx] == "sliding_attention"
                else None
            ),
        )
        for layer_idx in range(config.num_hidden_layers)
    ]


def _gemma4_rope_max_positions(model_config: ModelConfig) -> int:
    """Size RoPE for transient speculative positions beyond max_seq_len."""
    max_positions = model_config.pretrained_config.max_position_embeddings
    spec_config = model_config.spec_config
    if spec_config is not None:
        # Overlap can have one pending verification width, while the current target and shared,
        # Q-only assistant consume the next one.
        max_positions += 2 * spec_config.tokens_per_gen_step
    return max_positions


# ---------------------------------------------------------------------------
# Scaled embedding (reused from Gemma3 pattern)
# ---------------------------------------------------------------------------
class Gemma4TextScaledWordEmbedding(Embedding):
    def __init__(
        self,
        vocab_size: int,
        hidden_size: int,
        dtype: Optional[torch.dtype] = None,
        mapping: Optional[Mapping] = None,
        tensor_parallel_mode: Optional[TensorParallelMode] = None,
        gather_output: bool = False,
        embed_scale: Optional[float] = None,
    ):
        super().__init__(
            num_embeddings=vocab_size,
            embedding_dim=hidden_size,
            dtype=dtype,
            mapping=mapping,
            tensor_parallel_mode=tensor_parallel_mode,
            gather_output=gather_output,
        )
        if embed_scale is None:
            embed_scale = math.sqrt(hidden_size)
        self.embed_scale = torch.tensor(embed_scale, dtype=self.dtype)
        # The scale as rounded to the table dtype, for the gather kernel's fused multiply.
        self._embed_scale_value = float(self.embed_scale)

    @torch.inference_mode()
    def forward(self, input_ids):
        if (
            self.tp_size == 1
            and input_ids.is_cuda
            and self.weight.dim() == 2
            and self.weight.is_contiguous()
            and self.weight.dtype in (torch.bfloat16, torch.float16)
        ):
            return embedding_gather(input_ids, self.weight, self._embed_scale_value)
        return super().forward(input_ids) * self.embed_scale


# ---------------------------------------------------------------------------
# Activation helper (same as Gemma3)
# ---------------------------------------------------------------------------
def _fp8_static_input_scale(linear: Optional[nn.Module]) -> Optional[torch.Tensor]:
    """Static per-tensor FP8 input scale of a Linear that can take pre-quantized FP8 input.

    None unless ``linear`` is an FP8 QDQ Linear with a static input scale, no
    bias, and not row-parallel.
    """
    quant_method = getattr(linear, "quant_method", None)
    if (
        not isinstance(quant_method, FP8QDQLinearMethod)
        or quant_method.requires_unquantized_activation
        or getattr(linear, "bias", None) is not None
        or (linear.tp_size > 1 and linear.tp_mode == TensorParallelMode.ROW)
    ):
        return None
    return quant_method.get_static_input_scale(linear)


def _fusable_bf16(x) -> bool:
    """Whether the fused Triton norm/activation kernels can take ``x``: an eager 2-D bf16 tensor."""
    return (
        isinstance(x, torch.Tensor)
        and x.dim() == 2
        and x.dtype == torch.bfloat16
        and not is_torch_compiling()
    )


def gelu_tanh(gate_x: torch.Tensor) -> torch.Tensor:
    if IS_FLASHINFER_AVAILABLE:
        return torch.ops.trtllm.flashinfer_gelu_tanh_and_mul(gate_x)
    gate, x = gate_x.chunk(2, dim=-1)
    return nn.functional.gelu(gate, approximate="tanh") * x


class _Gemma4GeluQuantMLP(GatedMLP):
    """GatedMLP that fuses gelu_tanh+mul into the down_proj NVFP4 or FP8 quantize.

    On the NVFP4 down_proj path the unfused chain writes the bf16 activation
    to HBM (flashinfer_gelu_tanh_and_mul) and immediately reads it back to
    quantize (fp4_quantize).  The fused Triton kernel does both in one pass
    and returns an Fp4QuantizedTensor, which Linear's NVFP4 method consumes
    directly (using the same static input_scale / alpha the unfused quantize
    would use) - so down_proj sees byte-identical inputs.  The unfused path
    remains only for configurations the kernel does not support.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Decided lazily on first use: down_proj quant attributes are
        # finalized after __init__.
        self._fused_gelu_quant: Optional[bool] = None

    @functools.cached_property
    def _gelu_fp8_scale(self) -> Optional[torch.Tensor]:
        """Static FP8 input scale of down_proj when gelu_tanh+mul can emit FP8 for it."""
        scale = _fp8_static_input_scale(self.down_proj) if self.activation is gelu_tanh else None
        logger.info_once(
            f"Gemma4 fused gelu_tanh+FP8-quant MLP path: "
            f"{'enabled' if scale is not None else 'disabled'}",
            key="gemma4_fused_gelu_fp8",
        )
        return scale

    def _fused_gelu_quant_enabled(self) -> bool:
        if self._fused_gelu_quant is None:
            dp = self.down_proj
            self._fused_gelu_quant = (
                self.activation is gelu_tanh
                # Mirror the checks the pre-quantized-input path in
                # Linear._input_prepare enforces for Fp4QuantizedTensor.
                and getattr(dp, "has_nvfp4", False)
                and not getattr(dp, "force_dynamic_quantization", True)
                and getattr(dp, "input_scale", None) is not None
                and getattr(dp, "pre_quant_scale", None) is None
                and getattr(dp, "scaling_vector_size", None) == 16
            )
            logger.info_once(
                f"Gemma4 fused gelu_tanh+NVFP4-quant MLP path: "
                f"{'enabled' if self._fused_gelu_quant else 'disabled'}",
                key="gemma4_fused_gelu_quant",
            )
        return self._fused_gelu_quant

    def _apply_activation(self, x, *, has_lora: bool = False):
        if (
            not has_lora
            and isinstance(x, torch.Tensor)
            and x.dim() == 2
            and x.dtype == torch.bfloat16
            and x.shape[-1] % 32 == 0
            and not is_torch_compiling()
            and self._fused_gelu_quant_enabled()
        ):
            fp4, sf = gelu_tanh_mul_fp4_quant(x, self.down_proj.input_scale)
            return Fp4QuantizedTensor(fp4, sf)
        if not has_lora and _fusable_bf16(x) and self._gelu_fp8_scale is not None:
            return gelu_tanh_mul_fp8_quant(x, self._gelu_fp8_scale)
        return super()._apply_activation(x, has_lora=has_lora)


# ---------------------------------------------------------------------------
# Q-only linear for KV shared layers
# ---------------------------------------------------------------------------
class _QOnlyLinear(Linear):
    """Q-only linear with load_weights compatible with QKV fused path.

    Used by KV shared layers where HF doesn't create k/v projections.  Must
    be a TRT-LLM Linear so that out_features are sharded correctly under
    tensor parallelism (COLUMN mode).  The weight mapper routes the usual
    QKV list-of-three [q, k, v] dict-payload through ``load_weights``; the
    k/v entries are empty (HF does not emit them for shared layers) so we
    only consume index 0 and delegate to the vanilla TP-aware loader.
    """

    def load_weights(self, weights, allow_partial_loading=False):
        q_weights = weights[0] if isinstance(weights, list) else weights
        super().load_weights([q_weights], allow_partial_loading=allow_partial_loading)


# ---------------------------------------------------------------------------
# Gemma4 Attention
# ---------------------------------------------------------------------------
class Gemma4Attention(QKNormRoPEAttention):
    def __init__(
        self,
        model_config: ModelConfig[Gemma4TextConfig],
        layer_idx: Optional[int] = None,
        is_sliding: bool = False,
        is_kv_shared: bool = False,
        cache_layer_idx: Optional[int] = None,
    ):
        self.is_sliding = is_sliding
        self.is_kv_shared = is_kv_shared
        config = model_config.pretrained_config
        geometry_layer_idx = layer_idx
        if geometry_layer_idx is None:
            if (
                getattr(config, "per_layer_attributes", None)
                or getattr(config, "per_layer_config", None) is not None
            ):
                raise ValueError(
                    "Gemma4Attention requires layer_idx with a heterogeneous Transformers config."
                )
            geometry_layer_idx = next(
                (
                    idx
                    for idx, layer_type in enumerate(config.layer_types)
                    if (layer_type == "sliding_attention") == is_sliding
                ),
                None,
            )
            if geometry_layer_idx is None:
                raise ValueError(
                    "Gemma4Attention could not infer layer_idx: no layer type "
                    f"matches is_sliding={is_sliding}."
                )

        self._num_kv_writing_layers = config.num_hidden_layers - getattr(
            config, "num_kv_shared_layers", 0
        )
        self._validated_scratch_source: Optional[
            tuple[weakref.ReferenceType[KVCacheManagerV2], int]
        ] = None

        # Native TRTLLM's SM100 FP8-KV path consumes BF16 Q/K/V and quantizes
        # while appending to the cache. Keep RoPE at the model layer so the
        # fused Gemma4 prep kernel can produce those BF16 inputs for both
        # sliding and full-attention layers.
        self._use_trtllm_fused_qkv_prep = (
            not is_kv_shared
            and model_config.attn_backend == "TRTLLM"
            and model_config.get_quant_config().layer_quant_mode.has_fp8_kv_cache()
            and is_sm_100f()
        )

        # Transformers 5.14+ exposes heterogeneous geometry only through
        # per_layer_config, while older versions keep flat global fields.
        # Resolve both schemas without enabling ambiguous global access.
        use_k_eq_v = getattr(config, "attention_k_eq_v", False) and not is_sliding
        layer_head_dim = _get_gemma4_layer_head_dim(config, geometry_layer_idx)
        layer_num_kv_heads = _get_gemma4_layer_num_kv_heads(config, geometry_layer_idx)
        layer_num_q_heads = _get_gemma4_layer_num_q_heads(config, geometry_layer_idx)

        # Build RoPE params per layer type
        rope_params = RopeParams()
        rope_params.max_positions = _gemma4_rope_max_positions(model_config)
        partial_rotary_factor = 1.0
        if is_sliding:
            # Sliding: default RoPE, theta=10K, full rotation
            rope_config = (
                config.rope_parameters.get("sliding_attention", {})
                if config.rope_parameters
                else {}
            )
            rope_params.theta = rope_config.get("rope_theta", 10_000.0)
            rope_params.scale_type = RotaryScalingType.none
            rope_params.scale = 1.0
            rope_params.dim = layer_head_dim
        else:
            # Full: proportional RoPE, theta=1M, partial_rotary_factor=0.25
            rope_config = (
                config.rope_parameters.get("full_attention", {}) if config.rope_parameters else {}
            )
            rope_params.theta = rope_config.get("rope_theta", 1_000_000.0)
            rope_params.scale_type = RotaryScalingType.none
            rope_params.scale = 1.0
            partial_rotary_factor = rope_config.get("partial_rotary_factor", 0.25)
            rope_params.dim = int(layer_head_dim * partial_rotary_factor)

        pos_embd_params = PositionalEmbeddingParams(
            type=PositionEmbeddingType.rope_gpt_neox,
            rope=rope_params,
        )

        self.attention_window_size = None
        if is_sliding:
            self.attention_window_size = config.sliding_window

        # Gemma4 uses scaling=1.0 (no query_pre_attn_scalar).
        # Attention base: softmax_scale = 1 / (sqrt(head_dim) * q_scaling)
        # For scaling=1.0: q_scaling = 1 / sqrt(head_dim)
        q_scaling = 1.0 / math.sqrt(layer_head_dim)

        self.use_k_eq_v = use_k_eq_v

        super().__init__(
            hidden_size=config.hidden_size,
            num_attention_heads=layer_num_q_heads,
            num_key_value_heads=layer_num_kv_heads,
            max_position_embeddings=config.max_position_embeddings,
            bias=False,
            pos_embd_params=pos_embd_params,
            fuse_qk_norm_rope=False,
            layer_idx=layer_idx,
            dtype=config.torch_dtype,
            dense_bias=False,
            config=model_config,
            q_scaling=q_scaling,
            head_dim=layer_head_dim,
            # Full-attention layers use proportional RoPE whose active
            # frequencies are paired across the full head. Apply it at the
            # module layer because fused preprocessing cannot represent that
            # pairing with only the logical rotary dimension. Sliding layers
            # let the backend decide whether it can fuse RoPE.
            rope_fusion=None if is_sliding and not self._use_trtllm_fused_qkv_prep else False,
        )

        # Fix proportional RoPE for full-attention layers.
        #
        # HF proportional RoPE produces cos/sin of shape [seq, head_dim] (512)
        # with only the first `rope_angles` (64) frequency pairs non-trivial;
        # the rest are zero-frequency (cos=1, sin=0).  Crucially, HF's
        # `rotate_half` splits at head_dim//2 = 256, pairing dim[i] with
        # dim[i+256].
        #
        # TRT-LLM's default RoPE with dim=128 only rotates the first 128
        # dimensions, pairing dim[i] with dim[i+64].  This is wrong because
        # the pairing dimension differs from HF (i+256 vs i+64).
        #
        # Fix: set rope dim = head_dim (512) so that rotate_half splits at
        # 256, matching HF. Pad inv_freq with zeros for non-rotary pairs.
        if not is_sliding and self.rotary_emb is not None:
            import numpy as np

            theta = rope_params.theta
            max_pos = rope_params.max_positions
            rope_angles = int(partial_rotary_factor * layer_head_dim // 2)
            half_dim = layer_head_dim // 2  # 256

            # Build inv_freq: first rope_angles (64) have real freq, rest zeros
            inv_freq_rotated = 1.0 / (
                theta ** (np.arange(0, 2 * rope_angles, 2, dtype=np.float32) / layer_head_dim)
            )
            inv_freq = np.concatenate(
                [
                    inv_freq_rotated,
                    np.zeros(half_dim - rope_angles, dtype=np.float32),
                ]
            )  # [256] — matches HF's proportional RoPE

            positions = np.arange(max_pos, dtype=np.float32)
            sinusoid = np.einsum("i,j->ij", positions, inv_freq)  # [max_pos, 256]
            cos_sin = np.stack([np.cos(sinusoid), np.sin(sinusoid)], axis=1)
            self.rotary_emb.rotary_cos_sin = torch.tensor(
                cos_sin, dtype=torch.float32, device="cuda"
            )
            # Update head_dim so apply_rotary_pos_emb uses full head_dim for
            # the rotate split, matching HF's rotate_half(head_dim//2) pairing.
            self.rotary_emb.head_dim = layer_head_dim

        # With FlashInfer, use trtllm-gen only on datacenter Blackwell and FA2
        # elsewhere. The TRTLLM backend selects phased FMHA directly and does
        # not expose this FlashInfer option.
        if hasattr(self.attn, "flashinfer_backend"):
            setattr(self.attn, "flashinfer_backend", "trtllm-gen" if is_sm_100f() else "fa2")

        # KV shared layers: use target layer's index for KV cache access
        # so the attention backend reads from the target layer's cache slot.
        if cache_layer_idx is not None and cache_layer_idx != layer_idx:
            self.attn.layer_idx = cache_layer_idx

        # KV shared layers: replace fused QKV with Q-only projection.
        # HF doesn't create k/v for shared layers, so we match that.
        #
        # Reuse the parent's fused-QKV Linear's local Mapping (which has
        # ``tp_size=1`` under AttentionDP and ``tp_size=N`` under pure TP), so
        # the Q-only Linear follows the same sharding rule as q_proj inside
        # the parent's fused qkv_proj.
        if is_kv_shared:
            qkv_mapping = self.qkv_proj.mapping
            self.qkv_proj = _QOnlyLinear(
                in_features=config.hidden_size,
                out_features=qkv_mapping.tp_size * self.q_size,
                bias=False,
                dtype=config.torch_dtype,
                mapping=qkv_mapping,
                tensor_parallel_mode=TensorParallelMode.COLUMN,
                weights_loading_config=WeightsLoadingConfig(weight_mode=WeightMode.VANILLA),
                quant_config=None,
                skip_create_weights_in_init=model_config.skip_create_weights_in_init,
                allreduce_strategy=model_config.allreduce_strategy,
            )

        # v_norm: always present in Gemma4 (no learnable scale).
        # For K=V layers, weight mapper duplicates k_proj→v_proj, so v equals
        # the raw k_proj output.  v_norm is applied to that raw value BEFORE
        # k_norm/RoPE — matching HF semantics: V = v_norm(k_proj(x)).
        # For regular layers, v_norm is applied to the v_proj output.
        self.v_norm = RMSNorm(
            hidden_size=layer_head_dim,
            eps=config.rms_norm_eps,
            dtype=config.torch_dtype,
            has_weights=False,
        )

        # Fused QKV prep (norm+rope with optional FP8 output in one Triton
        # kernel). Decided lazily on first apply_rope because the attention
        # backend's quantization state is finalized after __init__. The
        # unfused path below stays as the reference / fallback.
        self._fused_qkv_prep: Optional[bool] = None
        self._fused_qkv_prep_out_fp8 = False
        self._fused_qkv_prep_kv_fp8 = False
        self._fused_prep_blocked = False

    def _fused_qkv_prep_enabled(self) -> bool:
        if self._fused_qkv_prep is None:
            rot = self.rotary_emb
            has_fp8_kv = getattr(self.attn, "has_fp8_kv_cache", False)
            use_flashinfer_fp8 = (
                getattr(self.attn, "flashinfer_backend", None) == "trtllm-gen" and has_fp8_kv
            )
            self._fused_qkv_prep = (
                not self.fuse_qk_norm_rope
                and not self.skip_rope
                # KV-shared layers rope only Q, which every backend takes as
                # BF16. Otherwise: FlashInfer consumes separate Q/K/V (FP8 on
                # trtllm-gen with an FP8 cache, BF16 elsewhere), and native
                # TRTLLM consumes the kernel's packed BF16 output.
                and (
                    self.is_kv_shared
                    or self.attn_backend == "FLASHINFER"
                    or self._use_trtllm_fused_qkv_prep
                )
                and rot is not None
                and getattr(rot, "is_neox", False)
                and not getattr(rot, "inverse", False)
                and rot.head_dim == self.head_dim
                and rot.rotary_cos_sin.dtype == torch.float32
                and rot.rotary_cos_sin.dim() == 3
                and rot.rotary_cos_sin.shape[1] == 2
                and rot.rotary_cos_sin.shape[2] * 2 == self.head_dim
                and rot.rotary_cos_sin.is_contiguous()
                # Triton's reduction and tile ranges require powers of two.
                and self.head_dim > 0
                and self.head_dim & (self.head_dim - 1) == 0
                and self.q_norm.weight.shape == (self.head_dim,)
                and self.k_norm.weight.shape == (self.head_dim,)
                and self.q_norm.variance_epsilon == self.k_norm.variance_epsilon
                and self.q_norm.variance_epsilon == self.v_norm.variance_epsilon
            )
            self._fused_qkv_prep_out_fp8 = use_flashinfer_fp8 and not self.is_kv_shared
            # Other FlashInfer kernels (FA2, XQA) take BF16 Q over an FP8 cache: emit FP8 K/V only.
            self._fused_qkv_prep_kv_fp8 = (
                has_fp8_kv and self.attn_backend == "FLASHINFER" and not self.is_kv_shared
            )
        return self._fused_qkv_prep

    def _fused_qkv_prep_applicable(self, q: torch.Tensor, position_ids) -> bool:
        return (
            position_ids is not None
            and q.dtype == torch.bfloat16
            and not self._fused_prep_blocked
            and not is_torch_compiling()
            and self._fused_qkv_prep_enabled()
        )

    def apply_rope(
        self,
        q: torch.Tensor,
        k: Optional[torch.Tensor],
        v: Optional[torch.Tensor],
        position_ids: torch.Tensor,
    ):
        # Split QKV, apply QK norm
        if not self.fuse_qk_norm_rope:
            # KV shared layers: only q was produced (no k/v proj).  Apply
            # q_norm and rotary directly to q (Q-only fast path) without
            # the zero-padding / split_qkv / rope-on-zeros round-trip.
            if self.is_kv_shared:
                if k is None and v is None and self._fused_qkv_prep_applicable(q, position_ids):
                    q, _, _ = gemma4_fused_qkv_norm_rope_quant(
                        q,
                        position_ids,
                        self.rotary_emb.rotary_cos_sin,
                        self.q_norm.weight,
                        self.k_norm.weight,
                        self.q_norm.variance_epsilon,
                        self.num_heads,
                        0,
                        self.head_dim,
                        out_fp8=False,
                    )
                    return q, None, None
                q_raw = self.q_norm(q.reshape(-1, self.head_dim)).reshape(-1, self.q_size)
                if not self.skip_rope and self.rotary_emb is not None:
                    # self.rotary_emb.forward supports a list of targets;
                    # pass only [q] to rotate Q in place.  The single-target
                    # path rejects the 2-target flashinfer fast path and
                    # falls through to the reference rotate_half
                    # implementation — correct regardless of head_dim.
                    [q_raw] = self.rotary_emb(position_ids, [q_raw])
                # Return None for k/v so FlashInfer skips cache append.
                return q_raw, None, None

            # Fused path: one Triton kernel reads the packed QKV GEMM output
            # (strided per-head views), applies q/k/v RMSNorm + RoPE, and
            # emits Q/K/V directly — replacing the reshape copies, three
            # norms, and the rope launch. With an FP8 cache on FlashInfer it
            # also emits FP8 K/V (and FP8 Q on trtllm-gen) instead of
            # launching backend casts.
            if k is None and v is None and self._fused_qkv_prep_applicable(q, position_ids):
                return gemma4_fused_qkv_norm_rope_quant(
                    q,
                    position_ids,
                    self.rotary_emb.rotary_cos_sin,
                    self.q_norm.weight,
                    self.k_norm.weight,
                    self.q_norm.variance_epsilon,
                    self.num_heads,
                    self.num_key_value_heads,
                    self.head_dim,
                    out_fp8=self._fused_qkv_prep_out_fp8,
                    packed_output=self._use_trtllm_fused_qkv_prep,
                    kv_out_fp8=self._fused_qkv_prep_kv_fp8,
                )

            q, k, v = self.split_qkv(q, k, v)
            # For K=V layers, weight mapper duplicates k_proj weights into
            # v_proj, so after split_qkv v already equals k_proj(x).
            # HF order: v_norm is applied to the raw k_proj output, NOT
            # after k_norm.  So we must apply v_norm BEFORE qk_norm
            # mutates k.
            v = self.v_norm(v.reshape(-1, self.head_dim)).reshape(-1, self.kv_size)

            q, k = self.apply_qk_norm(q, k)

            if not self.skip_rope:
                return super(QKNormRoPEAttention, self).apply_rope(q, k, v, position_ids)
            else:
                return q, k, v

        # Fused path (not expected for Gemma4 since fuse_qk_norm_rope=False)
        qkv = q
        if k is not None and v is not None:
            qkv = torch.concat([q, k, v], dim=-1)
        return self.apply_qk_norm_rope(qkv, position_ids)

    def convert_qkv(self, q, k, v):
        """Override: KV-shared layers return q-only, skip convert/split."""
        if self.is_kv_shared and k is None and v is None:
            return q, None, None
        return super().convert_qkv(q, k, v)

    @torch.inference_mode()
    def forward(
        self,
        position_ids: Optional[torch.IntTensor],
        hidden_states: torch.Tensor,
        attn_metadata: AttentionMetadata,
        attention_mask: AttentionMask = PredefinedAttentionMask.CAUSAL,
        attention_mask_data: Optional[torch.Tensor] = None,
        variable_window_token_starts: Optional[torch.Tensor] = None,
        variable_window_token_ends: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        manager = attn_metadata.kv_cache_manager
        if (
            self.is_kv_shared
            and isinstance(manager, KVCacheManagerV2)
            and manager.enable_swa_scratch_reuse
            and (
                self._validated_scratch_source is None
                or self._validated_scratch_source[0]() is not manager
                or self._validated_scratch_source[1] != self.attn.layer_idx
            )
        ):
            source = manager.layer_offsets[self.attn.layer_idx]
            if manager.max_attention_window_vec[source] is not None:
                group = manager.impl.get_layer_group_id(source)
                writers = [
                    layer
                    for layer in manager.impl.layer_grouping[group]
                    if manager.pp_layers[layer] < self._num_kv_writing_layers
                ]
                # Later writers in this group would overwrite the shared scratch pages.
                assert source == max(writers), (
                    "Gemma4 shared KV with SWA scratch reuse requires the source "
                    "to be the last KV-writing layer in its lifecycle group."
                )
            self._validated_scratch_source = (weakref.ref(manager), self.attn.layer_idx)
        if attention_mask_data is not None:
            assert isinstance(
                attn_metadata,
                (FlashInferAttentionMetadata, TrtllmAttentionMetadata, TrtllmCoreMetadata),
            ), "Only FlashInfer and TRTLLM backends support custom attention masks."
            assert attention_mask == CustomAttentionMask.CUSTOM
        assert (variable_window_token_starts is None) == (variable_window_token_ends is None), (
            "Variable-window starts and ends must be provided together."
        )
        # Dense custom masks use the Triton fallback, which consumes BF16
        # q/k/v. Variable-window masks run in TRTLLM-Gen and allow fused prep.
        self._fused_prep_blocked = attention_mask_data is not None
        return super().forward(
            position_ids=position_ids,
            hidden_states=hidden_states,
            attn_metadata=attn_metadata,
            attention_mask=attention_mask,
            attention_window_size=self.attention_window_size,
            attention_mask_data=attention_mask_data,
            variable_window_token_starts=variable_window_token_starts,
            variable_window_token_ends=variable_window_token_ends,
            **kwargs,
        )


# ---------------------------------------------------------------------------
# Gemma4 MoE routing
# ---------------------------------------------------------------------------
class Gemma4Router(nn.Module):
    """Router for Gemma4 MoE.

    Applies: RMSNorm(no weight) -> scale * hidden_size^{-0.5} -> Linear proj
    to produce raw logits for expert selection.  Under TP/EP the router
    output must be computed on the FULL hidden state so every rank sees
    the full routing table before top-k dispatch; we therefore keep
    ``self.proj`` replicated (no ``tensor_parallel_mode``).
    """

    def __init__(self, model_config: ModelConfig[Gemma4TextConfig]):
        super().__init__()
        config = model_config.pretrained_config
        self.hidden_size = config.hidden_size
        self.scalar_root_size = self.hidden_size**-0.5

        self.norm = RMSNorm(
            hidden_size=self.hidden_size,
            eps=config.rms_norm_eps,
            dtype=config.torch_dtype,
            has_weights=False,
        )
        self.scale = nn.Parameter(torch.ones(self.hidden_size, dtype=config.torch_dtype))
        self.proj = Linear(
            in_features=config.hidden_size,
            out_features=config.num_experts,
            bias=False,
            dtype=config.torch_dtype,
            mapping=model_config.mapping,
            quant_config=None,
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = self.norm(hidden_states)
        hidden_states = hidden_states * self.scale * self.scalar_root_size
        return self.proj(hidden_states)


class Gemma4MoeRoutingMethod(BaseMoeRoutingMethod):
    """Gemma4 routing: softmax -> topk -> renormalize -> per_expert_scale.

    The per_expert_scale is fetched at runtime via a callable so the parameter
    stays on the correct device.
    """

    def __init__(
        self,
        top_k: int,
        callable_per_expert_scale: callable,
        output_dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        self.top_k = top_k
        self.callable_per_expert_scale = callable_per_expert_scale
        self.output_dtype = output_dtype

    def apply(
        self,
        router_logits: torch.Tensor,
        input_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # Match HF's FP32 softmax for numerically stable top-k routing.
        router_probabilities = F.softmax(router_logits, dim=-1, dtype=torch.float32)
        topk_weights, topk_indices = torch.topk(router_probabilities, k=self.top_k, dim=-1)
        topk_weights /= topk_weights.sum(dim=-1, keepdim=True)
        per_expert_scale = self.callable_per_expert_scale()
        expert_scales = per_expert_scale[topk_indices].to(topk_weights.dtype)
        topk_weights *= expert_scales
        return topk_indices.to(torch.int32), topk_weights.to(self.output_dtype)


class Gemma4MoE(nn.Module):
    """Gemma4 Mixture of Experts block.

    Contains a router (for logit computation) and fused experts
    dispatched via the custom Gemma4 routing method.
    """

    def __init__(
        self,
        model_config: ModelConfig[Gemma4TextConfig],
        layer_idx: Optional[int] = None,
    ):
        super().__init__()
        config = model_config.pretrained_config
        self.router = Gemma4Router(model_config)
        self.per_expert_scale = nn.Parameter(
            torch.ones(config.num_experts, dtype=config.torch_dtype)
        )

        routing_method = Gemma4MoeRoutingMethod(
            top_k=config.top_k_experts,
            callable_per_expert_scale=lambda: self.per_expert_scale,
        )

        self.experts = create_moe(
            routing_method=routing_method,
            num_experts=config.num_experts,
            hidden_size=config.hidden_size,
            intermediate_size=config.moe_intermediate_size,
            dtype=config.torch_dtype,
            reduce_results=True,
            model_config=model_config,
            override_quant_config=moe_experts_quant_config(
                model_config, f"model.layers.{layer_idx}.moe.experts"
            ),
            layer_idx=layer_idx,
            activation=SimpleActivation(kind=ActivationType.Geglu),
            # VANILLA mode: preprocess_weights splits 3D gate_up_proj into per-expert w1/w3
            weight_loading_mode=MoEWeightLoadingMode.VANILLA,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        router_input: torch.Tensor,
        all_rank_num_tokens: Optional[list] = None,
    ) -> torch.Tensor:
        router_logits = self.router(router_input)
        return self.experts(
            hidden_states,
            router_logits,
            all_rank_num_tokens=all_rank_num_tokens,
        )


# ---------------------------------------------------------------------------
# Gemma4 Decoder Layer
# ---------------------------------------------------------------------------
class Gemma4DecoderLayer(DecoderLayer):
    def __init__(
        self,
        model_config: ModelConfig[Gemma4TextConfig],
        layer_idx: int,
    ) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        config = model_config.pretrained_config

        is_sliding = config.layer_types[layer_idx] == "sliding_attention"
        self.is_sliding = is_sliding

        # Determine if this is a KV-shared layer
        num_kv_shared = getattr(config, "num_kv_shared_layers", 0)
        first_kv_shared_layer_idx = config.num_hidden_layers - num_kv_shared
        self.is_kv_shared_layer = num_kv_shared > 0 and layer_idx >= first_kv_shared_layer_idx

        # For shared layers, find the target layer to read KV cache from:
        # last non-shared layer of the same attention type (sliding/full).
        cache_layer_idx = layer_idx
        if self.is_kv_shared_layer:
            non_shared_types = config.layer_types[:first_kv_shared_layer_idx]
            current_type = config.layer_types[layer_idx]
            if current_type in non_shared_types:
                cache_layer_idx = (
                    len(non_shared_types) - 1 - non_shared_types[::-1].index(current_type)
                )

        # Double-wide MLP for KV-shared layers when configured
        intermediate_size = config.intermediate_size
        if getattr(config, "use_double_wide_mlp", False) and self.is_kv_shared_layer:
            intermediate_size = config.intermediate_size * 2

        # Attention
        self.self_attn = Gemma4Attention(
            model_config,
            layer_idx=layer_idx,
            is_sliding=is_sliding,
            is_kv_shared=self.is_kv_shared_layer,
            cache_layer_idx=cache_layer_idx,
        )

        # Dense MLP.  Under AttentionDP each rank runs its own MLP on its
        # own tokens (no TP sharding), so we force ``overridden_tp_size=1``
        # which also disables the internal down_proj allreduce.  Under pure
        # TP we take the default (full tp_size) and rely on the down_proj
        # allreduce to produce a full-rank activation.
        mlp_tp_size = 1 if model_config.mapping.enable_attention_dp else None
        self.mlp = _Gemma4GeluQuantMLP(
            hidden_size=config.hidden_size,
            intermediate_size=intermediate_size,
            bias=False,
            activation=gelu_tanh,
            dtype=config.torch_dtype,
            config=model_config,
            layer_idx=layer_idx,
            overridden_tp_size=mlp_tp_size,
        )

        # Layer norms (same pattern as Gemma3)
        self.input_layernorm = RMSNorm(
            hidden_size=config.hidden_size,
            eps=config.rms_norm_eps,
            dtype=config.torch_dtype,
        )
        self.post_attention_layernorm = RMSNorm(
            hidden_size=config.hidden_size,
            eps=config.rms_norm_eps,
            dtype=config.torch_dtype,
        )
        self.pre_feedforward_layernorm = RMSNorm(
            hidden_size=config.hidden_size,
            eps=config.rms_norm_eps,
            dtype=config.torch_dtype,
        )
        self.post_feedforward_layernorm = RMSNorm(
            hidden_size=config.hidden_size,
            eps=config.rms_norm_eps,
            dtype=config.torch_dtype,
        )

        # Layer scalar
        self.register_buffer("layer_scalar", torch.ones(1))

        # Fused layer tail (post_ffn norm + residual add + layer_scalar).
        # Decided lazily on first forward: norm/scalar buffers are finalized
        # after weight loading.
        self._fused_tail: Optional[bool] = None
        # Fused post_attention norm + residual add, and fused pre_ffn norm +
        # gate_up NVFP4 quantize (both decided lazily like the tail).
        self._fused_norm_add: Optional[bool] = None
        self._fused_norm_quant: Optional[bool] = None
        # The next layer's input_layernorm (wired by Gemma4TextModel); when
        # set, the fused tail can emit that norm as a second output so the
        # next layer skips its standalone input-norm pass.
        self._next_input_layernorm: Optional[RMSNorm] = None
        self._fused_tail_norm2: Optional[bool] = None
        # The next layer's QKV projection (wired with the norm above), so the
        # fused tail can emit that norm already quantized when it is FP8.
        self._next_qkv_proj: Optional[nn.Module] = None
        # Fused PLE tail (post_ffn norm+add, then post-PLE norm+add+scale).
        self._fused_ple_tail: Optional[bool] = None
        # Static FP8 input scales of the norm consumers (qkv_proj, gate_up_proj
        # and the next layer's qkv_proj); resolved after weight loading.
        self._fp8_norm_scales: Optional[Dict[str, Optional[torch.Tensor]]] = None

        # MoE block (parallel with dense MLP)
        self.enable_moe_block = getattr(config, "enable_moe_block", False)
        if self.enable_moe_block:
            self.moe = Gemma4MoE(model_config, layer_idx=layer_idx)
            self.post_feedforward_layernorm_1 = RMSNorm(
                hidden_size=config.hidden_size,
                eps=config.rms_norm_eps,
                dtype=config.torch_dtype,
            )
            self.post_feedforward_layernorm_2 = RMSNorm(
                hidden_size=config.hidden_size,
                eps=config.rms_norm_eps,
                dtype=config.torch_dtype,
            )
            self.pre_feedforward_layernorm_2 = RMSNorm(
                hidden_size=config.hidden_size,
                eps=config.rms_norm_eps,
                dtype=config.torch_dtype,
            )

        # Per-Layer Embedding (PLE) components in decoder layer
        self.hidden_size_per_layer_input = getattr(config, "hidden_size_per_layer_input", 0)
        if self.hidden_size_per_layer_input:
            ple_dim = self.hidden_size_per_layer_input
            self.per_layer_input_gate = nn.Linear(
                config.hidden_size, ple_dim, bias=False, dtype=config.torch_dtype
            )
            self.per_layer_projection = nn.Linear(
                ple_dim, config.hidden_size, bias=False, dtype=config.torch_dtype
            )
            self.post_per_layer_input_norm = RMSNorm(
                hidden_size=config.hidden_size,
                eps=config.rms_norm_eps,
                dtype=config.torch_dtype,
            )

    def _fused_tail_enabled(self) -> bool:
        if self._fused_tail is None:
            norm = self.post_feedforward_layernorm
            self._fused_tail = (
                not self.enable_moe_block
                and not self.hidden_size_per_layer_input
                # The kernel replicates the plain (use_gemma=False)
                # flashinfer rmsnorm the module dispatches to.
                and not getattr(norm, "use_gemma", True)
                and isinstance(getattr(norm, "weight", None), torch.Tensor)
                and norm.weight.dtype == torch.bfloat16
                # aten promotes the scalar mul to fp32 only for an fp32
                # buffer; the kernel replicates exactly that recipe.
                and self.layer_scalar.dtype == torch.float32
                and self.layer_scalar.numel() == 1
            )
            logger.info_once(
                f"Gemma4 fused layer-tail (norm+add+scale) path: "
                f"{'enabled' if self._fused_tail else 'disabled'}",
                key="gemma4_fused_tail",
            )
        return self._fused_tail

    def _norm_is_plain_bf16(self, norm: RMSNorm) -> bool:
        # The fused kernels replicate the plain (use_gemma=False) flashinfer
        # rmsnorm the module dispatches to for bf16 weights.
        return (
            not getattr(norm, "use_gemma", True)
            and isinstance(getattr(norm, "weight", None), torch.Tensor)
            and norm.weight.dtype == torch.bfloat16
        )

    def _fused_norm_add_enabled(self) -> bool:
        if self._fused_norm_add is None:
            self._fused_norm_add = self._norm_is_plain_bf16(self.post_attention_layernorm)
            logger.info_once(
                f"Gemma4 fused post-attention norm+add path: "
                f"{'enabled' if self._fused_norm_add else 'disabled'}",
                key="gemma4_fused_norm_add",
            )
        return self._fused_norm_add

    def _fused_norm_quant_enabled(self) -> bool:
        if self._fused_norm_quant is None:
            gu = self.mlp.gate_up_proj
            self._fused_norm_quant = (
                # flashinfer's CuTe-DSL kernel backs this fusion (SM100+,
                # needs nvidia-cutlass-dsl importable).
                rmsnorm_fp4_quant_available()
                and not self.enable_moe_block
                and self._norm_is_plain_bf16(self.pre_feedforward_layernorm)
                # Mirror the checks the pre-quantized-input path in
                # Linear._input_prepare enforces for Fp4QuantizedTensor.
                and getattr(gu, "has_nvfp4", False)
                and not getattr(gu, "force_dynamic_quantization", True)
                and getattr(gu, "input_scale", None) is not None
                and getattr(gu, "pre_quant_scale", None) is None
                and getattr(gu, "scaling_vector_size", None) == 16
            )
            logger.info_once(
                f"Gemma4 fused pre-ffn norm+NVFP4-quant path: "
                f"{'enabled' if self._fused_norm_quant else 'disabled'}",
                key="gemma4_fused_norm_quant",
            )
        return self._fused_norm_quant

    def _fp8_norm_scale(self, consumer: str) -> Optional[torch.Tensor]:
        """Static FP8 input scale of the Linear a norm feeds, if it takes FP8 input.

        When set, the norm emits FP8 directly.
        """
        if self._fp8_norm_scales is None:
            norms = {
                "qkv": self.input_layernorm,
                "gate_up": self.pre_feedforward_layernorm,
                "next_qkv": self._next_input_layernorm,
            }
            consumers = {
                "qkv": self.self_attn.qkv_proj,
                "gate_up": self.mlp.gate_up_proj,
                "next_qkv": self._next_qkv_proj,
            }
            self._fp8_norm_scales = {
                name: (
                    _fp8_static_input_scale(consumers[name])
                    if consumers[name] is not None
                    and norms[name] is not None
                    and self._norm_is_plain_bf16(norms[name])
                    else None
                )
                for name in consumers
            }
            logger.info_once(
                "Gemma4 fused RMSNorm+FP8-quant paths: "
                + ", ".join(
                    f"{k}={'on' if v is not None else 'off'}"
                    for k, v in self._fp8_norm_scales.items()
                ),
                key="gemma4_fused_norm_fp8",
            )
        return self._fp8_norm_scales[consumer]

    def _fused_ple_tail_enabled(self) -> bool:
        if self._fused_ple_tail is None:
            self._fused_ple_tail = (
                bool(self.hidden_size_per_layer_input)
                and not self.enable_moe_block
                and self._norm_is_plain_bf16(self.post_feedforward_layernorm)
                and self._norm_is_plain_bf16(self.post_per_layer_input_norm)
                and self.layer_scalar.dtype == torch.float32
                and self.layer_scalar.numel() == 1
            )
            logger.info_once(
                f"Gemma4 fused PLE layer-tail path: "
                f"{'enabled' if self._fused_ple_tail else 'disabled'}",
                key="gemma4_fused_ple_tail",
            )
        return self._fused_ple_tail

    def _norm_add_scale_tail(
        self, x: torch.Tensor, residual: torch.Tensor, norm: RMSNorm
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """``bf16((residual + norm(x)) * layer_scalar)``, plus the next layer's input norm if wired."""
        if self._fused_tail_norm2_enabled():
            # Also emit the next layer's input norm (FP8 if its QKV takes FP8).
            nxt = self._next_input_layernorm
            return rmsnorm_residual_add_scale(
                x,
                residual,
                norm.weight,
                self.layer_scalar,
                norm.variance_epsilon,
                next_norm_weight=nxt.weight,
                next_norm_eps=nxt.variance_epsilon,
                next_norm_quant_scale=self._fp8_norm_scale("next_qkv"),
            )
        return rmsnorm_residual_add_scale(
            x, residual, norm.weight, self.layer_scalar, norm.variance_epsilon
        )

    def _fused_tail_norm2_enabled(self) -> bool:
        if self._fused_tail_norm2 is None:
            nxt = self._next_input_layernorm
            self._fused_tail_norm2 = nxt is not None and self._norm_is_plain_bf16(nxt)
            logger.info_once(
                f"Gemma4 fused tail next-layer-norm output path: "
                f"{'enabled' if self._fused_tail_norm2 else 'disabled'}",
                key="gemma4_fused_tail_norm2",
            )
        return self._fused_tail_norm2

    @torch.inference_mode()
    def forward(
        self,
        position_ids: torch.IntTensor,
        hidden_states: torch.Tensor,
        attn_metadata: AttentionMetadata,
        residual: Optional[torch.Tensor] = None,
        attention_mask_data: Optional[torch.Tensor] = None,
        variable_window_token_starts: Optional[torch.Tensor] = None,
        variable_window_token_ends: Optional[torch.Tensor] = None,
        per_layer_input: Optional[torch.Tensor] = None,
        pre_normed: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        # lora_params is handled explicitly by the MLP call below; drop it
        # from kwargs so it is not forwarded into self.self_attn (base
        # Attention.forward would raise on the extra kwarg).
        lora_params = kwargs.pop("lora_params", None)

        # Ensure dtype consistency (E2E warmup may pass float32)
        target_dtype = self.input_layernorm.weight.dtype
        if hidden_states.dtype != target_dtype:
            hidden_states = hidden_states.to(target_dtype)
            # pre_normed was computed from the un-cast tensor; recompute.
            pre_normed = None

        # Self-attention
        residual = hidden_states
        if pre_normed is not None:
            # The previous layer's fused tail already emitted this layer's
            # input norm as its second output.
            hidden_states = pre_normed
        elif (
            not lora_params
            and _fusable_bf16(hidden_states)
            and self._fp8_norm_scale("qkv") is not None
        ):
            hidden_states = rmsnorm_fp8_quant(
                hidden_states,
                self.input_layernorm.weight,
                self.input_layernorm.variance_epsilon,
                self._fp8_norm_scale("qkv"),
            )
        else:
            hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn(
            position_ids=position_ids,
            hidden_states=hidden_states,
            attn_metadata=attn_metadata,
            attention_mask=CustomAttentionMask.CUSTOM
            if attention_mask_data is not None
            else PredefinedAttentionMask.CAUSAL,
            attention_mask_data=attention_mask_data,
            variable_window_token_starts=variable_window_token_starts,
            variable_window_token_ends=variable_window_token_ends,
            **kwargs,
        )
        # Fused post_attention RMSNorm + residual add (one kernel instead of
        # a norm round-trip plus a separate add). When gate_up takes FP8 input,
        # it also emits the pre_feedforward norm in FP8. The unfused sequence
        # remains for configurations the kernel does not support.
        ffn_input = None
        if (
            isinstance(hidden_states, torch.Tensor)
            and hidden_states.dim() == 2
            and hidden_states.dtype == torch.bfloat16
            and residual.shape == hidden_states.shape
            and not is_torch_compiling()
            and self._fused_norm_add_enabled()
        ):
            gate_up_scale = self._fp8_norm_scale("gate_up") if not lora_params else None
            if gate_up_scale is not None:
                hidden_states, ffn_input = rmsnorm_residual_add(
                    hidden_states,
                    residual,
                    self.post_attention_layernorm.weight,
                    self.post_attention_layernorm.variance_epsilon,
                    next_norm_weight=self.pre_feedforward_layernorm.weight,
                    next_norm_eps=self.pre_feedforward_layernorm.variance_epsilon,
                    next_norm_quant_scale=gate_up_scale,
                )
            else:
                hidden_states = rmsnorm_residual_add(
                    hidden_states,
                    residual,
                    self.post_attention_layernorm.weight,
                    self.post_attention_layernorm.variance_epsilon,
                )
        else:
            hidden_states = self.post_attention_layernorm(hidden_states)
            hidden_states = residual + hidden_states

        # Feed-forward (dense MLP + optional MoE in parallel)
        residual = hidden_states
        # Fused pre_feedforward RMSNorm + gate_up NVFP4 quantize: the normed
        # tensor is consumed only by gate_up_proj's input quantize, so emit
        # the FP4 payload + swizzled scales directly (same static
        # input_scale / alpha the unfused quantize would use; the fused
        # kernel skips the intermediate bf16 round, so the GEMM inputs are
        # near- rather than byte-identical).
        if ffn_input is not None:
            hidden_states = self.mlp(ffn_input, lora_params=lora_params)
        elif (
            not lora_params
            and isinstance(hidden_states, torch.Tensor)
            and hidden_states.dim() == 2
            and hidden_states.dtype == torch.bfloat16
            and hidden_states.shape[-1] % 32 == 0
            and not is_torch_compiling()
            and self._fused_norm_quant_enabled()
        ):
            fp4, sf = rmsnorm_fp4_quant(
                hidden_states,
                self.pre_feedforward_layernorm.weight,
                self.pre_feedforward_layernorm.variance_epsilon,
                self.mlp.gate_up_proj.input_scale,
            )
            hidden_states = self.mlp(Fp4QuantizedTensor(fp4, sf), lora_params=lora_params)
        else:
            hidden_states = self.pre_feedforward_layernorm(hidden_states)
            hidden_states = self.mlp(hidden_states, lora_params=lora_params)

        if self.enable_moe_block:
            # MLP path: post-norm the MLP output
            hidden_states_mlp = self.post_feedforward_layernorm_1(hidden_states)
            # MoE path: router input is the residual (before MLP layernorm)
            hidden_states_flat = residual.reshape(-1, residual.shape[-1])
            moe_input = self.pre_feedforward_layernorm_2(hidden_states_flat)
            # Under AttentionDP, the FusedMoE all-to-all / all-gather needs
            # each rank's token count; under pure TP (no ADP) this list is
            # None and FusedMoE falls back to x.shape[0].
            all_rank_num_tokens = getattr(attn_metadata, "all_rank_num_tokens", None)
            hidden_states_moe = self.moe(
                moe_input,
                hidden_states_flat,
                all_rank_num_tokens=all_rank_num_tokens,
            )
            hidden_states_moe = hidden_states_moe.reshape(residual.shape)
            hidden_states_moe = self.post_feedforward_layernorm_2(hidden_states_moe)
            # Combine MLP + MoE
            hidden_states = hidden_states_mlp + hidden_states_moe

        # Fused tail: post_ffn RMSNorm + residual add + fp32 layer_scalar mul
        # + bf16 cast in one kernel (the unfused chain materializes a full
        # fp32 [M, H] tensor because layer_scalar is an fp32 buffer). The
        # unfused sequence below remains for configurations the kernel does
        # not support (MoE block, PLE, non-bf16).
        if (
            per_layer_input is None
            and isinstance(hidden_states, torch.Tensor)
            and hidden_states.dim() == 2
            and hidden_states.dtype == torch.bfloat16
            and residual.shape == hidden_states.shape
            and not is_torch_compiling()
            and self._fused_tail_enabled()
        ):
            return self._norm_add_scale_tail(
                hidden_states, residual, self.post_feedforward_layernorm
            )

        # Fused PLE tail: post_ffn norm + add, then post-PLE norm + add + layer_scalar.
        if (
            per_layer_input is not None
            and _fusable_bf16(hidden_states)
            and residual.shape == hidden_states.shape
            and self._fused_ple_tail_enabled()
        ):
            hidden_states = rmsnorm_residual_add(
                hidden_states,
                residual,
                self.post_feedforward_layernorm.weight,
                self.post_feedforward_layernorm.variance_epsilon,
            )
            residual = hidden_states
            gate = self.per_layer_input_gate(hidden_states)
            # One kernel for gelu and the multiply (per_layer_input is a strided row slice).
            gated = gelu_tanh_mul(gate, per_layer_input)
            projected = self.per_layer_projection(gated)
            return self._norm_add_scale_tail(projected, residual, self.post_per_layer_input_norm)

        hidden_states = self.post_feedforward_layernorm(hidden_states)
        hidden_states = residual + hidden_states

        # Per-Layer Embedding (PLE) injection
        if self.hidden_size_per_layer_input and per_layer_input is not None:
            residual = hidden_states
            gate = F.gelu(self.per_layer_input_gate(hidden_states), approximate="tanh")
            gated = gate * per_layer_input
            projected = self.per_layer_projection(gated)
            hidden_states = self.post_per_layer_input_norm(projected) + residual

        # Layer scalar
        hidden_states = hidden_states * self.layer_scalar

        return hidden_states


# ---------------------------------------------------------------------------
# Gemma4 Text Model
# ---------------------------------------------------------------------------
class Gemma4TextModel(DecoderModel):
    def __init__(self, model_config: ModelConfig[Gemma4TextConfig]):
        super().__init__(model_config)
        config = self.model_config
        pretrained = config.pretrained_config
        self.hidden_size = pretrained.hidden_size
        # The LM head runs trtllm::cublas_mm, whose SM120 algo table covers the tied lm_head shape.
        self.use_custom_cublas_mm = get_sm_version() == 120

        # Under AttentionDP, each rank runs the full sequence locally so the
        # embedding must be replicated (tp_size=1 effectively); otherwise
        # embed_tokens is COLUMN-sharded by vocab.  This mirrors the
        # tied-lm_head assertion in DecoderModelForCausalLM.__init__ which
        # requires embed_tokens.tp_size == lm_head.tp_size (lm_head drops to
        # tp_size=1 under ADP).
        if config.mapping.enable_attention_dp:
            self.embed_tokens = Gemma4TextScaledWordEmbedding(
                pretrained.vocab_size,
                pretrained.hidden_size,
                dtype=pretrained.torch_dtype,
                embed_scale=math.sqrt(pretrained.hidden_size),
            )
        else:
            self.embed_tokens = Gemma4TextScaledWordEmbedding(
                pretrained.vocab_size,
                pretrained.hidden_size,
                dtype=pretrained.torch_dtype,
                mapping=config.mapping,
                tensor_parallel_mode=TensorParallelMode.COLUMN,
                gather_output=True,
                embed_scale=math.sqrt(pretrained.hidden_size),
            )

        self.layers = nn.ModuleList(
            [
                Gemma4DecoderLayer(model_config, layer_idx)
                for layer_idx in range(pretrained.num_hidden_layers)
            ]
        )
        # Wire each layer to its successor's input norm so the fused tail
        # can emit that norm as a second output (the last layer keeps the
        # plain single-output tail; the model-final self.norm is separate).
        for prev_layer, next_layer in zip(self.layers[:-1], self.layers[1:]):
            object.__setattr__(prev_layer, "_next_input_layernorm", next_layer.input_layernorm)
            object.__setattr__(prev_layer, "_next_qkv_proj", next_layer.self_attn.qkv_proj)
        # The first layer that shares K/V starts the read-only part of the stack.
        self.num_kv_writing_layers = next(
            (idx for idx, layer in enumerate(self.layers) if layer.is_kv_shared_layer),
            len(self.layers),
        )

        self.norm = RMSNorm(
            hidden_size=pretrained.hidden_size,
            eps=pretrained.rms_norm_eps,
            dtype=pretrained.torch_dtype,
        )

        # Per-Layer Embedding (PLE) model-level components
        self.hidden_size_per_layer_input = getattr(pretrained, "hidden_size_per_layer_input", 0)
        if self.hidden_size_per_layer_input:
            ple_dim = self.hidden_size_per_layer_input
            num_layers = pretrained.num_hidden_layers
            vocab_size_ple = getattr(
                pretrained, "vocab_size_per_layer_input", pretrained.vocab_size
            )

            if config.mapping.enable_attention_dp:
                self.embed_tokens_per_layer = Gemma4TextScaledWordEmbedding(
                    vocab_size_ple,
                    num_layers * ple_dim,
                    dtype=pretrained.torch_dtype,
                    embed_scale=math.sqrt(ple_dim),
                )
            else:
                self.embed_tokens_per_layer = Gemma4TextScaledWordEmbedding(
                    vocab_size_ple,
                    num_layers * ple_dim,
                    dtype=pretrained.torch_dtype,
                    mapping=config.mapping,
                    tensor_parallel_mode=TensorParallelMode.COLUMN,
                    gather_output=True,
                    embed_scale=math.sqrt(ple_dim),
                )

            self.per_layer_model_projection = nn.Linear(
                pretrained.hidden_size,
                num_layers * ple_dim,
                bias=False,
                dtype=pretrained.torch_dtype,
            )
            self.per_layer_model_projection_scale = pretrained.hidden_size**-0.5
            self.per_layer_projection_norm = RMSNorm(
                hidden_size=ple_dim,
                eps=pretrained.rms_norm_eps,
                dtype=pretrained.torch_dtype,
            )
            self.per_layer_input_scale = 2.0**-0.5

    def _compute_per_layer_inputs(
        self,
        input_ids: Optional[torch.Tensor],
        inputs_embeds: torch.Tensor,
    ) -> Optional[torch.Tensor]:
        """Compute combined per-layer embeddings + projections."""
        if not self.hidden_size_per_layer_input:
            return None
        if input_ids is None:
            return None

        config = self.model_config.pretrained_config
        num_layers = config.num_hidden_layers
        ple_dim = self.hidden_size_per_layer_input

        # Per-layer token embeddings: [N, num_layers * ple_dim]
        per_layer_embed = self.embed_tokens_per_layer(input_ids)
        per_layer_embed = per_layer_embed.reshape(-1, num_layers, ple_dim).to(self.dtype)

        # Project main embeddings: [N, hidden_size] -> [N, num_layers * ple_dim]
        projection = (
            self.per_layer_model_projection(
                inputs_embeds.to(self.per_layer_model_projection.weight.dtype)
            )
            * self.per_layer_model_projection_scale
        )
        projection = projection.to(self.dtype).reshape(-1, num_layers, ple_dim)
        projection = self.per_layer_projection_norm(projection)

        # Combine and scale
        per_layer_inputs = (projection + per_layer_embed) * self.per_layer_input_scale
        return per_layer_inputs

    def _ensure_ple_dtype(self):
        """Ensure PLE nn.Linear modules match model dtype (they may be
        float32 if the weight loader didn't handle nn.Linear correctly)."""
        if not self.hidden_size_per_layer_input:
            return
        target = self.dtype
        for mod in [self.per_layer_model_projection, self.per_layer_projection_norm]:
            if hasattr(mod, "weight") and mod.weight.dtype != target:
                mod.to(target)
        for layer in self.layers:
            for name in [
                "per_layer_input_gate",
                "per_layer_projection",
                "post_per_layer_input_norm",
            ]:
                mod = getattr(layer, name, None)
                if mod is not None and hasattr(mod, "weight") and mod.weight.dtype != target:
                    mod.to(target)

    @torch.inference_mode()
    def forward(
        self,
        attn_metadata: AttentionMetadata,
        input_ids: Optional[torch.IntTensor] = None,
        position_ids: Optional[torch.IntTensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        local_attention_mask_data: Optional[torch.Tensor] = None,
        local_variable_window_token_starts: Optional[torch.Tensor] = None,
        local_variable_window_token_ends: Optional[torch.Tensor] = None,
        ple_input_ids: Optional[torch.IntTensor] = None,
        last_rows_only: bool = False,
        **kwargs,
    ) -> torch.Tensor:
        """Run the decoder layers and the final norm.

        Args:
            last_rows_only: Run the trailing KV-shared layers on one row per sequence.
                This requires causal attention and a backend that supports
                ``attn_metadata.can_present_last_rows()``.

        Returns:
            Normalized hidden states of shape [num_tokens, hidden_size].
            With ``last_rows_only``, the first dimension is num_seqs.
        """
        if input_ids is None and inputs_embeds is None:
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
        num_layers = len(self.layers)
        num_all_rows_layers = self.num_kv_writing_layers if last_rows_only else num_layers
        if last_rows_only and (
            not 0 < num_all_rows_layers < num_layers
            or local_attention_mask_data is not None
            or local_variable_window_token_starts is not None
        ):
            raise ValueError(
                "last_rows_only needs causal attention and trailing, but not only, "
                "KV-shared layers."
            )

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        hidden_states = inputs_embeds.to(self.dtype)

        # Compute PLE inputs.  When both input_ids and inputs_embeds are
        # provided (multimodal path, where inputs_embeds has audio/image
        # features scattered in), use a PLE-safe ``ple_input_ids`` with the
        # multimodal token IDs replaced by pad_token_id so the per-layer
        # embedding table is not consulted at multimodal positions.  This
        # matches the HF Gemma4Model behaviour and is required for E2B/E4B
        # (which rely on PLE) to produce coherent output for multimodal
        # requests.
        ple_ids = ple_input_ids if ple_input_ids is not None else input_ids
        per_layer_inputs = self._compute_per_layer_inputs(ple_ids, hidden_states)

        hidden_states, pre_normed = self._forward_layers(
            range(num_all_rows_layers),
            hidden_states,
            None,
            attn_metadata,
            position_ids,
            per_layer_inputs,
            local_attention_mask_data,
            local_variable_window_token_starts,
            local_variable_window_token_ends,
            **kwargs,
        )
        if last_rows_only:
            # Earlier layers have written all K/V. The remaining layers need only
            # the query for the last token of each sequence.
            last_rows = torch.cumsum(attn_metadata.seq_lens_cuda, dim=0, dtype=torch.long) - 1
            hidden_states = hidden_states.index_select(0, last_rows)
            if pre_normed is not None:
                pre_normed = pre_normed.index_select(0, last_rows)
            if per_layer_inputs is not None:
                per_layer_inputs = per_layer_inputs.index_select(0, last_rows)
            if position_ids is not None:
                position_ids = position_ids[..., last_rows]
            with attn_metadata.presented_last_rows() as last_rows_metadata:
                hidden_states, _ = self._forward_layers(
                    range(num_all_rows_layers, num_layers),
                    hidden_states,
                    pre_normed,
                    last_rows_metadata,
                    position_ids,
                    per_layer_inputs,
                    **kwargs,
                )

        if hidden_states.dtype != self.dtype:
            hidden_states = hidden_states.to(self.dtype)
        hidden_states = self.norm(hidden_states)
        return hidden_states

    def _forward_layers(
        self,
        layer_indices: range,
        hidden_states: torch.Tensor,
        pre_normed: Optional[torch.Tensor],
        attn_metadata: AttentionMetadata,
        position_ids: Optional[torch.IntTensor],
        per_layer_inputs: Optional[torch.Tensor],
        local_attention_mask_data: Optional[torch.Tensor] = None,
        local_variable_window_token_starts: Optional[torch.Tensor] = None,
        local_variable_window_token_ends: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Run the layers of ``layer_indices`` on rows that ``attn_metadata`` describes.

        Args:
            pre_normed: The first layer's input norm of ``hidden_states``, if already computed.
            per_layer_inputs: [num_rows, num_layers, ple_dim], or None without per-layer inputs.

        Returns:
            The hidden states and, from a fused layer tail, the input norm of the next layer.
        """
        for i in layer_indices:
            decoder_layer = self.layers[i]
            per_layer_input = per_layer_inputs[:, i, :] if per_layer_inputs is not None else None

            layer_out = decoder_layer(
                position_ids=position_ids,
                hidden_states=hidden_states,
                attn_metadata=attn_metadata,
                attention_mask_data=(
                    local_attention_mask_data if decoder_layer.is_sliding else None
                ),
                variable_window_token_starts=(
                    local_variable_window_token_starts if decoder_layer.is_sliding else None
                ),
                variable_window_token_ends=(
                    local_variable_window_token_ends if decoder_layer.is_sliding else None
                ),
                per_layer_input=per_layer_input,
                pre_normed=pre_normed,
                **kwargs,
            )
            # A layer whose fused tail also produced the next layer's input
            # norm returns a (hidden, pre_normed) pair.
            if isinstance(layer_out, tuple):
                hidden_states, pre_normed = layer_out
            else:
                hidden_states, pre_normed = layer_out, None
        return hidden_states, pre_normed


@register_auto_model("Gemma4ForCausalLM")
class Gemma4ForCausalLM(SpecDecOneEngineForCausalLM[Gemma4TextModel, Gemma4TextConfig]):
    supports_prompt_embeds = True

    build_mtp_draft_model_from_config = True

    def prompt_embeds_model_inputs(
        self, input_ids: torch.Tensor, embed_rows: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """Per-layer embeddings read ids; embedding rows use ``pad_token_id`` like image rows."""
        if not self.model.hidden_size_per_layer_input:
            return {}
        ple_input_ids = input_ids.clone()
        ple_input_ids.index_fill_(0, embed_rows, self.config.pad_token_id)
        return {"ple_input_ids": ple_input_ids}

    def prompt_embeds_config_unsupported_reason(self) -> Optional[str]:
        if (
            self.model.hidden_size_per_layer_input
            and getattr(self.config, "pad_token_id", None) is None
        ):
            return "per-layer embeddings need pad_token_id for embedding rows"
        return None

    def __init__(
        self,
        model_config: ModelConfig[Gemma4TextConfig],
    ):
        mapping = model_config.mapping
        assert mapping.pp_size == 1, (
            "Gemma4 does not support pipeline parallelism "
            "(layer_scalar broadcast + hybrid VSWA pool pinning not yet implemented); "
            "use tensor_parallel_size or attention_dp instead."
        )
        assert mapping.cp_size == 1, (
            "Gemma4 does not support context parallelism "
            "(conflicts with per-layer head_dim + VSWA)."
        )
        if mapping.moe_ep_size > 1:
            assert getattr(model_config.pretrained_config, "enable_moe_block", False), (
                "moe_ep_size>1 requires a Gemma4 MoE variant (only 26B-A4B-it today)."
            )

        model_config.set_kv_cache_layer_specs(
            _get_gemma4_kv_cache_layer_specs(model_config.pretrained_config)
        )
        super().__init__(Gemma4TextModel(model_config), model_config)
        self.logits_processor.allow_context_logits_plan = False
        self.kv_shared_last_rows_enabled = self._resolve_kv_shared_last_rows()

    @classmethod
    def get_model_defaults(cls, llm_args: "TorchLlmArgs") -> dict:
        """Gemma4-specific defaults.

        SM100f defaults to TRTLLM, where trtllm-gen variable windows implement
        bidirectional multimodal masks. Other architectures default to FlashInfer
        FA2 because the TRTLLM backend's non-trtllm-gen fallback (MMHA) supports
        head sizes only up to 256, while Gemma4 full-attention layers use 512;
        their bidirectional multimodal masks use the existing Triton custom-mask
        context path. External shared-KV MTP also requires FlashInfer attention
        metadata.
        """
        speculative_config = getattr(llm_args, "speculative_config", None)
        spec_dec_mode = getattr(speculative_config, "spec_dec_mode", None)
        uses_external_shared_kv = (
            spec_dec_mode is not None and spec_dec_mode.is_mtp_eagle_one_model()
        )
        default_backend = "FLASHINFER" if uses_external_shared_kv or not is_sm_100f() else "TRTLLM"
        effective_backend = default_backend
        if "attn_backend" in getattr(llm_args, "model_fields_set", set()):
            effective_backend = llm_args.attn_backend
        enable_scratch = (
            effective_backend.upper() == "TRTLLM"
            and not uses_external_shared_kv
            and trtllm_supports_swa_scratch_reuse()
        )
        kv_cache_config = llm_args.kv_cache_config
        if enable_scratch and kv_cache_config.enable_block_reuse:
            enable_scratch = False
        return {
            "attn_backend": default_backend,
            "kv_cache_config": {
                "enable_swa_scratch_reuse": enable_scratch,
            },
        }

    @classmethod
    def get_preferred_kv_cache_manager_version(cls, pretrained_config: Any = None) -> Literal["V2"]:
        """Prefer KV cache manager V2 for Gemma4's VSWA layout.

        Hybrid-attention checkpoints (per-layer head_dim) are routed to V2
        unconditionally regardless of this preference.
        """
        return "V2"

    @classmethod
    def get_preferred_transceiver_runtime(
        cls,
        pretrained_config: Any = None,
    ) -> Optional[Literal["CPP", "PYTHON"]]:
        """Prefer the Python transceiver so disaggregated serving over NIXL keeps V2."""
        return "PYTHON"

    def get_context_mask(
        self,
        mm_token_type_ids: torch.Tensor,
        effective_sliding_window: Optional[int] = None,
        prefix_len: int = 0,
    ) -> torch.Tensor:
        """Build a context mask; chunk boundaries must not split vision blobs."""
        length = len(mm_token_type_ids)
        return build_gemma_attention_mask(
            mm_token_type_ids, [length], [prefix_len], effective_sliding_window
        ).view(length, prefix_len + length)

    def get_attention_mask(
        self,
        mm_token_type_ids: torch.Tensor,
        attn_metadata: AttentionMetadata,
        effective_sliding_window: Optional[int] = None,
    ) -> torch.Tensor:
        """Build a custom attention mask for context requests."""
        num_contexts = attn_metadata.num_contexts
        assert num_contexts > 0

        context_lens = attn_metadata.context_lens.tolist()
        if (
            attn_metadata.kv_cache_params is not None
            and attn_metadata.kv_cache_params.num_cached_tokens_per_seq is not None
        ):
            cached_token_lens = attn_metadata.kv_cache_params.num_cached_tokens_per_seq[
                :num_contexts
            ]
        else:
            cached_token_lens = [0] * num_contexts

        return build_gemma_attention_mask(
            mm_token_type_ids, context_lens, cached_token_lens, effective_sliding_window
        )

    def get_context_variable_window(
        self,
        mm_token_type_ids: torch.Tensor,
        effective_sliding_window: Optional[int] = None,
        prefix_len: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Build inclusive KV bounds for each packed context query token."""
        return build_gemma_context_variable_window(
            mm_token_type_ids, effective_sliding_window, prefix_len
        )

    def get_attention_variable_window(
        self,
        mm_token_type_ids: torch.Tensor,
        attn_metadata: AttentionMetadata,
        effective_sliding_window: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Build packed variable-window bounds for all context requests."""
        num_contexts = attn_metadata.num_contexts
        assert num_contexts > 0
        context_lens = attn_metadata.context_lens.tolist()
        if (
            attn_metadata.kv_cache_params is not None
            and attn_metadata.kv_cache_params.num_cached_tokens_per_seq is not None
        ):
            cached_token_lens = attn_metadata.kv_cache_params.num_cached_tokens_per_seq[
                :num_contexts
            ]
        else:
            cached_token_lens = [0] * num_contexts

        starts_list = []
        ends_list = []
        token_offset = 0
        for context_len, prefix_len in zip(context_lens, cached_token_lens, strict=True):
            context_end = token_offset + context_len
            starts, ends = self.get_context_variable_window(
                mm_token_type_ids[token_offset:context_end],
                effective_sliding_window=effective_sliding_window,
                prefix_len=prefix_len,
            )
            starts_list.append(starts)
            ends_list.append(ends)
            token_offset = context_end
        return torch.cat(starts_list).contiguous(), torch.cat(ends_list).contiguous()

    def _forward_speculative(
        self,
        output: torch.Tensor,
        input_ids: Optional[torch.IntTensor],
        orig_input_ids: Optional[torch.IntTensor],
        position_ids: Optional[torch.IntTensor],
        attn_metadata: AttentionMetadata,
        spec_metadata: SpecMetadata,
        resource_manager,
    ) -> torch.Tensor:
        cap = self.config.final_logit_softcapping
        if cap is not None:
            # One pass casts the LM head output to fp32 and soft-caps it (bit-identical to
            # tanh(logits.float() / cap) * cap).
            logits = soft_cap_logits(self.lm_head(output[spec_metadata.gather_ids]), 1.0, cap)
        else:
            logits = self.logits_processor.forward(
                output[spec_metadata.gather_ids],
                self.lm_head,
                attn_metadata,
                True,
            )

        spec_input_ids = input_ids if input_ids is not None else orig_input_ids
        spec_position_ids = position_ids
        if attn_metadata.padded_num_tokens is not None:
            if spec_input_ids is not None:
                spec_input_ids = spec_input_ids[: attn_metadata.num_tokens]
            if position_ids is not None:
                spec_position_ids = _slice_spec_position_ids(position_ids, attn_metadata.num_tokens)

        return self.spec_worker(
            input_ids=spec_input_ids,
            position_ids=spec_position_ids,
            hidden_states=output,
            logits=logits,
            attn_metadata=attn_metadata,
            spec_metadata=spec_metadata,
            draft_model=self.draft_model,
            resource_manager=resource_manager,
        )

    def _supports_variable_window_attention(self, attn_metadata: TrtllmAttentionMetadata) -> bool:
        # Gemma4 sliding layers share head geometry and quantization settings.
        sliding_layer = next((layer for layer in self.model.layers if layer.is_sliding), None)
        if sliding_layer is None:
            return False
        attention = sliding_layer.self_attn
        backend = attention.attn
        kernel_probe = getattr(backend, "_is_variable_window_kernel_available", None)
        if kernel_probe is None:
            return False
        output_dtype = self.config.torch_dtype
        if attention._use_quantize_output():
            use_nvfp4_output = backend.use_nvfp4_output(
                attn_metadata, PredefinedAttentionMask.CAUSAL
            )
            output_dtype = backend.get_quantize_output_dtype(use_nvfp4_output) or output_dtype
        return kernel_probe(
            dtype=self.config.torch_dtype,
            output_dtype=output_dtype,
            metadata=attn_metadata,
        )

    def _resolve_kv_shared_last_rows(self) -> bool:
        """Whether the switch is on and this model can run KV-shared layers on last rows."""
        if env_switch(KV_SHARED_LAST_ROWS_ENV) is not True:
            return False
        if not 0 < self.model.num_kv_writing_layers < len(self.model.layers):
            reason = "the model has no trailing KV-shared layers"
        elif self.spec_worker is not None:
            reason = "speculative decoding can read all rows"
        elif self.model_config.mapping.enable_attention_dp:
            reason = "attention DP can pad the rows"
        else:
            return True
        logger.warning_once(
            f"{KV_SHARED_LAST_ROWS_ENV} has no effect: {reason}.",
            key="gemma4_kv_shared_last_rows_unused",
        )
        return False

    def _reads_last_rows_only(
        self,
        attn_metadata: AttentionMetadata,
        return_context_logits: bool,
        spec_metadata: Optional[SpecMetadata],
        has_local_mask: bool,
        has_lora: bool,
    ) -> bool:
        """Check whether the KV-shared layers can process one row per sequence.

        Context logits and speculative decoding can consume intermediate rows.
        Keep the full layout for masks, adapters, attention DP and graph execution.
        The forwards that size the KV cache also keep all rows. Their memory peak must cover the
        later steps that keep all rows.
        Only backends with the AttentionMetadata interface can present last rows.
        """
        return (
            self.kv_shared_last_rows_enabled
            and isinstance(attn_metadata, AttentionMetadata)
            and not getattr(attn_metadata.kv_cache_manager, "is_estimating_kv_cache", False)
            and attn_metadata.num_contexts > 0
            and attn_metadata.num_tokens > attn_metadata.num_seqs
            and not return_context_logits
            and spec_metadata is None
            and not has_local_mask
            and not has_lora
            and attn_metadata.padded_num_tokens is None
            and not is_torch_compiling()
            and not is_in_breakable_cuda_graph()
            and attn_metadata.can_present_last_rows()
        )

    @torch.inference_mode()
    def forward(
        self,
        attn_metadata: AttentionMetadata,
        input_ids: torch.IntTensor = None,
        position_ids: Optional[torch.IntTensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        return_context_logits: bool = False,
        mm_token_type_ids: Optional[torch.Tensor] = None,
        spec_metadata: Optional[SpecMetadata] = None,
        resource_manager=None,
        orig_input_ids: Optional[torch.IntTensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        local_attention_mask_data = None
        local_variable_window_token_starts = None
        local_variable_window_token_ends = None
        # Only build bidirectional masks when use_bidirectional_attention is
        # set to "vision" (26B, 31B).  E2B/E4B have this as None and should
        # use standard causal attention even for multimodal tokens. Gemma4
        # applies multimodal bidirectionality only to sliding-window layers;
        # full-attention layers retain their normal causal mask.
        use_bidir = getattr(self.config, "use_bidirectional_attention", None)
        needs_bidir = (
            mm_token_type_ids is not None
            and use_bidir == "vision"
            and attn_metadata.num_contexts > 0
        )
        if needs_bidir:
            use_variable_window = (
                is_sm_100f()
                and isinstance(attn_metadata, (TrtllmAttentionMetadata, TrtllmCoreMetadata))
                and not attn_metadata.is_cuda_graph
                and not is_torch_compiling()
                and self._supports_variable_window_attention(attn_metadata)
            )
            if use_variable_window:
                starts, ends = self.get_attention_variable_window(
                    mm_token_type_ids=mm_token_type_ids,
                    attn_metadata=attn_metadata,
                    effective_sliding_window=self.config.sliding_window,
                )
                local_variable_window_token_starts = starts
                local_variable_window_token_ends = ends
            if not use_variable_window:
                local_attention_mask_data = self.get_attention_mask(
                    mm_token_type_ids=mm_token_type_ids,
                    attn_metadata=attn_metadata,
                    effective_sliding_window=self.config.sliding_window,
                )

        last_rows_only = self._reads_last_rows_only(
            attn_metadata,
            return_context_logits,
            spec_metadata,
            has_local_mask=needs_bidir,
            has_lora=bool(kwargs.get("lora_params")),
        )
        output = self.model(
            input_ids=input_ids,
            attn_metadata=attn_metadata,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            local_attention_mask_data=local_attention_mask_data,
            local_variable_window_token_starts=local_variable_window_token_starts,
            local_variable_window_token_ends=local_variable_window_token_ends,
            ple_input_ids=kwargs.pop("ple_input_ids", None),
            last_rows_only=last_rows_only,
            **kwargs,
        )

        if spec_metadata is not None and spec_metadata.is_layer_capture(self.layer_idx):
            spec_metadata.maybe_capture_hidden_states(self.layer_idx, output)
        if attn_metadata.padded_num_tokens is not None:
            output = output[: attn_metadata.num_tokens]

        if self.spec_worker is not None:
            return self._forward_speculative(
                output,
                input_ids,
                orig_input_ids,
                position_ids,
                attn_metadata,
                spec_metadata,
                resource_manager,
            )

        logits = self.logits_processor.forward(
            output,
            self.lm_head,
            attn_metadata,
            # With last_rows_only the model returned the last row of every sequence already.
            return_context_logits or last_rows_only,
        )

        # Logit softcapping
        if self.config.final_logit_softcapping is not None:
            cap = self.config.final_logit_softcapping
            logits = torch.tanh(logits / cap) * cap

        return logits

    def load_weights(self, weights: Dict, weight_mapper: BaseWeightMapper):
        weights = weight_mapper.preprocess_weights(weights)
        super().load_weights(weights, weight_mapper)
        # Ensure PLE nn.Linear modules match model dtype (weight loader may
        # not handle raw nn.Linear correctly, leaving them as float32).
        self.model._ensure_ple_dtype()


class Gemma4AssistantMaskedEmbedder(nn.Module):
    """Compute Gemma4 assistant logits for the selected centroid clusters."""

    def __init__(self, model_config: ModelConfig):
        super().__init__()
        config = model_config.pretrained_config
        self.hidden_size = config.hidden_size
        self.num_centroids = config.num_centroids
        self.centroid_intermediate_top_k = config.centroid_intermediate_top_k
        self.vocab_size = config.vocab_size
        if self.vocab_size % self.num_centroids != 0:
            raise ValueError(
                "Gemma4 assistant vocab_size must be divisible by num_centroids: "
                f"got {self.vocab_size} and {self.num_centroids}"
            )
        self.vocab_size_per_centroid = self.vocab_size // self.num_centroids
        self.centroids = Linear(
            self.hidden_size,
            self.num_centroids,
            bias=False,
            dtype=config.torch_dtype,
        )
        self.vocab_all_reduce = AllReduce(
            mapping=model_config.mapping,
            dtype=config.torch_dtype,
        )
        self.register_buffer(
            "token_ordering",
            torch.empty(self.vocab_size, dtype=torch.long),
        )

    @staticmethod
    def _selected_logits_for_vocab_shard(
        hidden_states: torch.Tensor,
        lm_head_weight: torch.Tensor,
        canonical_positions: torch.Tensor,
        vocab_start_index: int,
    ) -> torch.Tensor:
        """Compute selected logits owned by one vocab-parallel shard."""
        local_positions = canonical_positions - vocab_start_index
        is_local = (local_positions >= 0) & (local_positions < lm_head_weight.shape[0])
        safe_positions = local_positions.clamp_(0, lm_head_weight.shape[0] - 1)
        selected_embeddings = lm_head_weight[safe_positions.reshape(-1)].view(
            hidden_states.shape[0],
            canonical_positions.shape[1],
            hidden_states.shape[1],
        )
        selected_logits = torch.bmm(
            hidden_states.unsqueeze(1), selected_embeddings.transpose(1, 2)
        ).squeeze(1)
        return selected_logits.masked_fill(~is_local, 0)

    def _fused_logits_applicable(self, hidden_states: torch.Tensor, lm_head: nn.Module) -> bool:
        weight = lm_head.weight
        powers_of_two = all(
            n > 0 and n & (n - 1) == 0
            for n in (self.hidden_size, self.num_centroids, self.vocab_size_per_centroid)
        )
        return (
            powers_of_two
            and not (lm_head.tp_mode == TensorParallelMode.COLUMN and lm_head.tp_size > 1)
            and hidden_states.is_cuda
            and hidden_states.dim() == 2
            and hidden_states.dtype == weight.dtype == torch.bfloat16
            and hidden_states.stride(-1) == 1
            and weight.dim() == 2
            and weight.shape[0] == self.vocab_size
            and weight.stride(-1) == 1
            and not is_torch_compiling()
        )

    @torch.inference_mode()
    def forward(self, hidden_states: torch.Tensor, lm_head: nn.Module) -> torch.Tensor:
        centroid_logits = self.centroids(hidden_states)
        if self._fused_logits_applicable(hidden_states, lm_head):
            # Fused top-k clusters + logits, written straight into fp32 full-vocabulary logits.
            return clustered_logits(
                hidden_states,
                lm_head.weight,
                self.token_ordering,
                centroid_logits,
                self.centroid_intermediate_top_k,
                self.vocab_size_per_centroid,
                torch.finfo(hidden_states.dtype).min,
            )
        _, top_k_indices = torch.topk(
            centroid_logits,
            k=self.centroid_intermediate_top_k,
            dim=-1,
        )
        canonical_positions = self.token_ordering.view(
            self.num_centroids, self.vocab_size_per_centroid
        )[top_k_indices].flatten(1)

        vocab_start_index = 0
        is_vocab_sharded = lm_head.tp_mode == TensorParallelMode.COLUMN and lm_head.tp_size > 1
        if is_vocab_sharded:
            vocab_start_index = lm_head.tp_rank * lm_head.out_features
        selected_logits = self._selected_logits_for_vocab_shard(
            hidden_states,
            lm_head.weight,
            canonical_positions,
            vocab_start_index,
        )
        if is_vocab_sharded:
            selected_logits = self.vocab_all_reduce(selected_logits)

        logits = torch.full(
            (hidden_states.shape[0], self.vocab_size),
            torch.finfo(hidden_states.dtype).min,
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )
        return logits.scatter_(1, canonical_positions, selected_logits)


@register_auto_model("Gemma4AssistantForCausalLM")
class Gemma4AssistantForCausalLM(DecoderModelForCausalLM[Gemma4TextModel, Gemma4TextConfig]):
    """Gemma4 MTP assistant that attends directly to the target model KV cache."""

    shares_target_kv_cache = True

    def __init__(self, model_config: ModelConfig):
        assistant_config = model_config.pretrained_config
        assistant_text_config = copy.deepcopy(assistant_config.text_config)
        # The assistant is deliberately built without `spec_config` to avoid recursive speculative
        # initialization. Carry only its fixed physical position headroom through the internal model
        # attributes instead.
        assistant_text_config.max_position_embeddings += model_config.extra_attrs.get(
            _SPECULATIVE_POSITION_HEADROOM, 0
        )
        text_model_config = dataclasses.replace(
            model_config,
            pretrained_config=assistant_text_config,
            spec_config=None,
        )
        # extra_attrs is init=False and would otherwise be reset by replace(),
        # disconnecting the assistant's custom-op registries from the engine.
        text_model_config.extra_attrs = model_config.extra_attrs
        super().__init__(
            Gemma4TextModel(text_model_config),
            config=model_config,
            hidden_size=assistant_config.hidden_size,
            vocab_size=assistant_config.vocab_size,
        )
        self.pre_projection = Linear(
            2 * assistant_config.backbone_hidden_size,
            assistant_config.hidden_size,
            bias=False,
            dtype=assistant_config.torch_dtype,
        )
        self.post_projection = Linear(
            assistant_config.hidden_size,
            assistant_config.backbone_hidden_size,
            bias=False,
            dtype=assistant_config.torch_dtype,
        )
        self.masked_embedding = (
            Gemma4AssistantMaskedEmbedder(model_config)
            if assistant_config.use_ordered_embeddings
            else None
        )
        # The assistant embedding remains tied to its own LM head. Target input
        # embeddings have the backbone width and are shared separately.
        self.target_input_embeddings = None

    def load_weights_from_target_model(
        self,
        target_model: "Gemma4ForCausalLM | Gemma4ForConditionalGeneration",
    ) -> None:
        target_llm = (
            target_model if isinstance(target_model, Gemma4ForCausalLM) else target_model.llm
        )
        self.target_input_embeddings = target_llm.model.embed_tokens

        target_config = target_llm.config
        num_source_layers = target_config.num_hidden_layers - target_config.num_kv_shared_layers
        source_layer_types = target_config.layer_types[:num_source_layers]
        for layer in self.model.layers:
            layer_type = "sliding_attention" if layer.is_sliding else "full_attention"
            if layer_type not in source_layer_types:
                raise ValueError(f"Target Gemma4 model has no KV source for {layer_type}")
            source_layer_idx = (
                len(source_layer_types) - 1 - source_layer_types[::-1].index(layer_type)
            )
            layer.self_attn.attn.layer_idx = source_layer_idx

    @staticmethod
    def _constant_position_ids(
        position_ids: torch.Tensor,
        attn_metadata: AttentionMetadata,
    ) -> torch.Tensor:
        positions = position_ids.squeeze(0) if position_ids.ndim == 2 else position_ids
        if positions.shape[0] == attn_metadata.num_seqs:
            # One token per sequence: each position is already its sequence's last.
            return positions.unsqueeze(0)
        seq_lens = attn_metadata.seq_lens_cuda[: attn_metadata.num_seqs]
        last_token_indices = torch.cumsum(seq_lens, dim=0, dtype=torch.long) - 1
        return torch.repeat_interleave(
            positions[last_token_indices],
            seq_lens,
            output_size=positions.shape[0],
        ).unsqueeze(0)

    def forward_draft_step(
        self,
        input_ids: torch.IntTensor,
        position_ids: torch.IntTensor,
        recurrent_hidden_states: torch.Tensor,
        attn_metadata: AttentionMetadata,
        spec_metadata: Optional[SpecMetadata] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run one Q-only assistant step over a frozen target KV prefix."""
        if self.target_input_embeddings is None:
            raise RuntimeError("Gemma4 assistant target embeddings have not been initialized")
        target_embeddings = self.target_input_embeddings(input_ids)
        assistant_inputs = self.pre_projection(
            torch.cat([target_embeddings, recurrent_hidden_states], dim=-1)
        )
        assistant_hidden_states = self.model(
            attn_metadata=attn_metadata,
            position_ids=self._constant_position_ids(position_ids, attn_metadata),
            inputs_embeds=assistant_inputs,
            spec_metadata=spec_metadata,
        )
        projected_hidden_states = self.post_projection(assistant_hidden_states)
        if self.masked_embedding is not None:
            logits = self.masked_embedding(assistant_hidden_states, self.lm_head).float()
        else:
            logits = self.lm_head(assistant_hidden_states).float()
        return logits, projected_hidden_states

    def load_weights(self, weights: Dict, weight_mapper: BaseWeightMapper):
        weights = weight_mapper.preprocess_weights(weights)
        ordering_weight_name = "masked_embedding.token_ordering"
        if self.masked_embedding is not None and ordering_weight_name in weights:
            # Copy this checkpoint-backed buffer and consume its exact source key.
            self.masked_embedding.token_ordering.copy_(weights[ordering_weight_name])
            del weights[ordering_weight_name]
        super().load_weights(weights, weight_mapper)

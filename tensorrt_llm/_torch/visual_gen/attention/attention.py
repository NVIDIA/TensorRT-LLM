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

import math
from enum import Enum
from typing import TYPE_CHECKING, Any, Optional, Tuple

import torch
import torch.nn as nn

from tensorrt_llm.logger import logger
from tensorrt_llm.visual_gen.sparse_attention import SkipSoftmaxAttentionConfig, SolAttentionConfig

from ...modules.linear import Linear, TensorParallelMode, WeightMode, WeightsLoadingConfig
from ...utils import Fp4QuantizedTensor
from ..config import DiffusionModelConfig, create_attention_metadata_state
from ..modules.residual_norm_quant import ResidualNormMode, residual_norm_quant
from ..modules.rms_norm import RMSNormTPAware
from ..quantization.ops import FP8_E4M3_MAX
from .backends.dense_fp8 import LOG2E, DenseFp8Attention, dense_fp8_serves
from .backends.interface import AttentionBackend, AttentionTensorLayout
from .backends.parallel import wrap_parallel_attention
from .backends.utils import create_attention, is_quant_excluded

if TYPE_CHECKING:
    from tensorrt_llm.visual_gen.args import AttentionConfig


def _needs_cudnn_fp8_fallback(attention_config: Optional["AttentionConfig"]) -> bool:
    """Whether TRTLLM per-tensor FP8 runs on the trtllm-gen dense FP8 kernels, which take
    neither cross-attention nor LSE, so cross-attention and context-parallel (Attention2D/Ring)
    layers run the same recipe on cuDNN FP8."""
    if attention_config is None:
        return False
    return dense_fp8_serves(
        attention_config.quant_attention_config,
        attention_config.sparse_attention_config is not None,
    )


# The fused RMSNorm kernel rounds to bf16 twice (the normalized value, then the weighted one);
# each rounding grows a value by at most 2^-8 relative.
_RMS_NORM_BF16_ROUNDING_MARGIN = (1.0 + 2.0**-8) ** 2
# Range of a static Q maximum: the e4m3 scale is its reciprocal, so a smaller maximum, or a zero
# RMSNorm weight, would give an infinite inverse scale (and NaN from 0 * inf in the row kernel).
FP8_CROSS_ATTENTION_Q_MIN_AMAX = 1e-30
FP8_CROSS_ATTENTION_Q_MAX_AMAX = float(torch.finfo(torch.float32).max)


class QKVMode(str, Enum):
    FUSE_QKV = "fuse_qkv"
    FUSE_KV = "fuse_kv"
    SEPARATE_QKV = "separate"


# TODO: torch compile
def apply_rotary_emb(
    x: torch.Tensor, freqs_cos: torch.Tensor, freqs_sin: torch.Tensor
) -> torch.Tensor:
    freqs_cos = freqs_cos.to(x.dtype)
    freqs_sin = freqs_sin.to(x.dtype)
    x1, x2 = x.unflatten(-1, (-1, 2)).unbind(-1)  # [B, S, H, D/2]

    cos = freqs_cos[..., 0::2]
    sin = freqs_sin[..., 1::2]

    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).flatten(-2)


class Attention(nn.Module):
    """Attention module for visual generation models."""

    def __init__(
        self,
        hidden_size: int,
        num_attention_heads: int,
        num_key_value_heads: Optional[int] = None,
        head_dim: Optional[int] = None,
        qkv_mode: QKVMode = QKVMode.FUSE_QKV,
        qk_norm: bool = True,
        qk_norm_mode: str = "full",
        eps: float = 1e-6,
        bias: bool = True,
        interleave: bool = True,
        fuse_qk_norm_rope: Optional[bool] = None,
        config: Optional[DiffusionModelConfig] = None,
        layer_idx: Optional[int] = None,
        module_name: Optional[str] = None,
        enable_sequence_parallel: bool = True,
        async_ulysses: bool = False,
        separate_qkv_is_self_attention: bool = False,
        cross_attention_layer: bool = False,
        fused_qkv_is_cross_attention: bool = False,
    ):
        super().__init__()

        config = config or DiffusionModelConfig()
        self.dtype = config.torch_dtype
        self.quant_config = config.quant_config
        self.skip_create_weights_in_init = config.skip_create_weights_in_init
        self.force_dynamic_quantization = config.force_dynamic_quantization
        self.mapping = config.mapping
        self.allreduce_strategy = config.allreduce_strategy

        self.hidden_size = hidden_size
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads or num_attention_heads
        self.head_dim = head_dim or (hidden_size // num_attention_heads)
        self.qkv_mode = QKVMode(qkv_mode) if isinstance(qkv_mode, str) else qkv_mode
        # Read by the token-sharded TP converter (parallel/token_sharded_modules.py).
        self.separate_qkv_is_self_attention = separate_qkv_is_self_attention
        self.bias = bias

        self.tp_size = self.mapping.tp_size if self.mapping else 1
        self.tp_rank = self.mapping.tp_rank if self.mapping else 0

        # Fused QK Norm + RoPE: each model class opts in via fuse_qk_norm_rope.
        # Backed by torch.ops.trtllm.fused_dit_qk_norm_rope which auto-dispatches:
        #   - per-head template (FLUX/Cosmos):   q/k_weight.shape == [head_dim]
        #   - full-dim template (LTX-2, WAN):    q/k_weight.shape == [num_heads * head_dim]
        # Full-dim template envelope: num_heads <= 64, head_dim in {64, 128}.
        self.fuse_qk_norm_rope = fuse_qk_norm_rope if fuse_qk_norm_rope is not None else False
        assert not (self.fuse_qk_norm_rope and self.tp_size > 1 and qk_norm_mode == "full"), (
            "fuse_qk_norm_rope + qk_norm_mode='full' + TP>1: fused kernel lacks cross-rank "
            "all-reduce for cross-head RMSNorm variance. Disable fuse_qk_norm_rope for TP>1."
        )
        self.interleave = interleave

        # Select compute backend (orthogonal to parallelism)
        vgm = config.visual_gen_mapping
        ulysses_size = vgm.ulysses_size if vgm else 1
        cp_size = vgm.cp_size if vgm else 1
        base_backend = config.attention.backend
        sparse_config = config.attention.sparse_attention_config
        sparse_algorithm = getattr(sparse_config, "algorithm", None)
        is_vsa = sparse_algorithm == "vsa"
        is_sol = sparse_algorithm == "sol_attn"
        # A fused projection can still attend to K/V from another sequence.
        self.is_cross_attention = (
            fused_qkv_is_cross_attention
            if self.qkv_mode == QKVMode.FUSE_QKV
            else not separate_qkv_is_self_attention
        )
        is_separate_qkv_cross_attention = (
            self.qkv_mode == QKVMode.SEPARATE_QKV and self.is_cross_attention
        )
        # A fused projection can also attend to an additional K/V prefix. Keep
        # this separate CE eligibility flag even when the backend sees self-attention.
        self._is_cross_attention_layer = cross_attention_layer or self.is_cross_attention
        cudnn_fp8_fallback = base_backend == "TRTLLM" and _needs_cudnn_fp8_fallback(
            config.attention
        )

        # Cross-attention fallback: every TRTLLM backend and every VSA backend are
        # self-attention only. The CuTeDSL SOL backend delegates cross-attention per
        # call instead; see SOLCuTeDSLAttention._can_serve. The trtllm-gen dense FP8
        # recipe keeps cross-attention in FP8 on cuDNN.
        # cuDNN takes no key_padding_mask, so cross-attention routed to cuDNN FP8 keeps a
        # VANILLA backend for calls that pass one.
        masked_fallback_backend = None
        # Attention2D self-attention on this recipe: the FP8 Q/K/V producer runs on TRTLLM (its
        # dense FP8 kernels return the LSE for prequantized Q/K/V), and every other call runs on
        # CUDNN FP8; settled once the producer is known below.
        attn2d_fp8_self_attention = (
            cudnn_fp8_fallback
            and enable_sequence_parallel
            and vgm is not None
            and vgm.attn2d_row_size * vgm.attn2d_col_size > 1
            and self.qkv_mode == QKVMode.FUSE_QKV
        )
        if is_separate_qkv_cross_attention and cudnn_fp8_fallback:
            backend_name = "CUDNN"
            masked_fallback_backend = "VANILLA"
            logger.warning_once(
                f"{type(self).__name__}: TRTLLM per-tensor FP8 attention runs cross-attention "
                "on CUDNN FP8 (VANILLA for calls with a key_padding_mask).",
                key=(type(self).__name__, "dense_fp8_cross_attention"),
            )
        elif is_separate_qkv_cross_attention and (base_backend == "TRTLLM" or is_vsa):
            backend_name = "VANILLA"
            requested = (
                f"{base_backend} (VSA)"
                if is_vsa
                else f"{base_backend} (SOL)"
                if is_sol
                else base_backend
            )
            # Warn once per (module class, requested, resolved) triple so the
            # fallback is visible without per-module-instance log spam.
            logger.warning_once(
                f"{type(self).__name__}: requested attention backend {requested} does not "
                f"support qkv_mode=SEPARATE_QKV; falling back to {backend_name}.",
                key=(type(self).__name__, requested, backend_name),
            )
        elif (
            cudnn_fp8_fallback
            and cp_size > 1
            and enable_sequence_parallel
            and not attn2d_fp8_self_attention
        ):
            # Ring merges partial results by LSE, which the trtllm-gen dense FP8 path returns
            # only for pre-quantized Q/K/V; cuDNN FP8 runs the same recipe with LSE.
            backend_name = "CUDNN"
            logger.warning_once(
                f"{type(self).__name__}: TRTLLM per-tensor FP8 attention runs on CUDNN FP8 "
                f"under context parallelism (cp_size={cp_size}).",
                key=(type(self).__name__, "dense_fp8_context_parallel"),
            )
        else:
            backend_name = base_backend

        # Every sparse algorithm here routes over the whole token sequence, so
        # none of them can be split across context-parallel ranks.
        if (is_vsa or is_sol) and cp_size > 1:
            algorithm_name = "VSA" if is_vsa else "SOL"
            raise ValueError(
                f"{algorithm_name} needs the full token sequence per rank, so it is incompatible "
                f"with context parallelism (Attention2D/Ring, cp_size={cp_size}). Use "
                f"ulysses or cfg parallelism instead."
            )
        self.attn_backend = backend_name
        self.qk_norm = qk_norm
        self.qk_norm_mode = qk_norm_mode
        self.layer_idx = layer_idx if layer_idx is not None else 0
        self.module_name = self._qualified_module_name(config.component_name, module_name)
        recipe = config.attention.quant_attention_config
        self._quantization_excluded = recipe is not None and is_quant_excluded(
            recipe, self.module_name
        )
        self.eps = eps

        self.q_dim = self.num_attention_heads * self.head_dim
        self.kv_dim = self.num_key_value_heads * self.head_dim

        self._calculate_tp_parameters(ulysses_size if enable_sequence_parallel else None)
        self._init_qkv_proj()

        # Structural eligibility for SEPARATE_QKV self-attn quantize dedup,
        # serving both the NVFP4 path in forward_async() and the FP8 path in
        # get_qkv(): one activation feeds q/k/v, so it can be quantized once and
        # handed to all three instead of once per projection. Necessary, not
        # sufficient -- each call site adds its own gate, and post_load_weights()
        # revokes this once the checkpoint's scales are known. A dynamic scale is
        # derived per Linear per call, so there is no shared scale to quantize
        # against, and a fused QKV projection already quantizes its input once.
        self._maybe_share_qkv_quantize = (
            self.qkv_mode == QKVMode.SEPARATE_QKV
            and self.quant_config is not None
            and getattr(self.quant_config, "layer_quant_mode", None) is not None
            and (
                self.quant_config.layer_quant_mode.has_nvfp4()
                or self.quant_config.layer_quant_mode.has_fp8_qdq()
            )
            and not self.force_dynamic_quantization
            # Weights quantized at load carry no calibrated scales to share.
            and not config.dynamic_weight_quant
        )

        self._attention_metadata_state = config.attention_metadata_state

        if self.qk_norm:
            # "full": norm over all heads combined (e.g. WAN, dim=q_dim)
            # "per_head": norm over each head independently (e.g. FLUX, dim=head_dim)

            q_norm_dim = self.head_dim if qk_norm_mode == "per_head" else self.q_dim
            k_norm_dim = self.head_dim if qk_norm_mode == "per_head" else self.kv_dim
            enable_tp_rms = self.tp_size > 1 and qk_norm_mode == "full"

            q_start = self.local_q_dim_start
            q_end = self.local_q_dim_end
            k_start = self.local_kv_dim_start
            k_end = self.local_kv_dim_end

            self.norm_q = RMSNormTPAware(
                hidden_size=q_norm_dim,
                eps=self.eps,
                dtype=self.dtype,
                has_weights=True,
                enable_tp=enable_tp_rms,
                mapping=self.mapping,
                override_tp_sharding=(q_start, q_end) if qk_norm_mode == "full" else None,
            )
            self.norm_k = RMSNormTPAware(
                hidden_size=k_norm_dim,
                eps=self.eps,
                dtype=self.dtype,
                has_weights=True,
                enable_tp=enable_tp_rms,
                mapping=self.mapping,
                override_tp_sharding=(k_start, k_end) if qk_norm_mode == "full" else None,
            )

        # TODO: Use weight mapper to create just a Linear module
        self.to_out = nn.ModuleList(
            [
                Linear(
                    self.q_dim,
                    self.hidden_size,
                    bias=self.bias,
                    dtype=self.dtype,
                    mapping=self.mapping,
                    quant_config=self.quant_config,
                    skip_create_weights_in_init=self.skip_create_weights_in_init,
                    force_dynamic_quantization=self.force_dynamic_quantization,
                    tensor_parallel_mode=TensorParallelMode.ROW if self.tp_size > 1 else None,
                    reduce_output=(self.tp_size > 1),
                    enable_gemm_allreduce_fusion=not config.parallel.token_sharded_tp,
                    allreduce_strategy=self.allreduce_strategy,
                    override_tp_sharding=(self.local_q_dim_start, self.local_q_dim_end),
                )
            ]
        )

        # Ulysses (head-sharding) is orthogonal to CP (sequence-sharding), so it
        # composes with pure-Ulysses, Attention2D and async alike, including for
        # SEPARATE_QKV cross-attn. Ring + SEPARATE_QKV is the only unsupported
        # combination and is rejected below.
        use_ulysses = ulysses_size > 1 and enable_sequence_parallel

        # Compute head counts for the backend
        # Ulysses shards heads across workers; inner backend sees sharded count
        # Attention2D gathers sequence (not heads); inner backend sees full count
        if use_ulysses:
            backend_num_heads = self.local_num_attention_heads // ulysses_size
            backend_num_kv_heads = self.local_num_key_value_heads // ulysses_size
        else:
            backend_num_heads = self.local_num_attention_heads
            backend_num_kv_heads = self.local_num_key_value_heads

        # Lower the user/checkpoint sparse config for each backend whose kernel
        # consumes the lowered SparseParams.
        sparse_params = None
        if isinstance(sparse_config, SkipSoftmaxAttentionConfig) and backend_name in (
            "TRTLLM",
            "CUTEDSL",
        ):
            sparse_params = sparse_config.to_sparse_params(
                module_name=self.module_name,
                pretrained_config=config.pretrained_config,
            )
        elif isinstance(sparse_config, SolAttentionConfig) and backend_name in (
            "TRTLLM",
            "CUTEDSL",
        ):
            sparse_params = sparse_config.to_sparse_params()
        self.sparse_params = sparse_params

        if enable_sequence_parallel and is_separate_qkv_cross_attention and vgm is not None:
            ring_size = vgm.ring_size
            if ring_size > 1:
                raise ValueError(
                    "SEPARATE_QKV cross-attention does not support Ring sequence "
                    "parallelism; use enable_sequence_parallel=False or Ulysses/Attention2D."
                )

        # FUSE_QKV self-attention with full-dim QK norm can hand e4m3 Q/K/V to its backend.
        fp8_qkv_layer = (
            self.qkv_mode == QKVMode.FUSE_QKV
            and self.fuse_qk_norm_rope
            and self.qk_norm
            and qk_norm_mode == "full"
            and self.tp_size == 1
            and sparse_config is None
            and self.num_attention_heads == self.num_key_value_heads
        )

        def fp8_qk_prep_supported() -> bool:
            return torch.ops.trtllm.fused_dit_qk_norm_rope_fp8_supported(
                self.num_attention_heads, self.head_dim
            )

        if attn2d_fp8_self_attention:
            # TRTLLM serves Attention2D through the FP8 Q/K/V producer only. A layer without it
            # runs on CUDNN FP8, as does one with quantization exclusions, whose BF16 calls need
            # an LSE as well.
            dense_fp8 = None
            if fp8_qkv_layer and not self._quantization_excluded and not recipe.ignore_steps:
                dense_fp8 = DenseFp8Attention.create(
                    backend_num_heads,
                    backend_num_kv_heads,
                    self.head_dim,
                    recipe,
                    has_sparse_attention=False,
                )
            if (
                dense_fp8 is None
                or not dense_fp8.supports_prequantized()
                or not fp8_qk_prep_supported()
            ):
                backend_name = self.attn_backend = "CUDNN"

        backend_kwargs = dict(
            num_heads=backend_num_heads,
            num_kv_heads=backend_num_kv_heads,
            enable_sequence_parallel=enable_sequence_parallel,
            use_ulysses=use_ulysses,
            async_ulysses=use_ulysses and async_ulysses,
        )
        self._attn, self._bf16_attn = self._create_attention_backends(config, **backend_kwargs)
        self._masked_attn = None
        if masked_fallback_backend is not None:
            self._masked_attn, _ = self._create_attention_backends(
                config, backend=masked_fallback_backend, **backend_kwargs
            )

        # The FP8 Q/K/V producer: one kernel normalizes, rotates and quantizes the packed QKV for
        # a backend that accepts e4m3 Q/K/V. Off for a layer excluded from attention
        # quantization, and in the steps that ignore it.
        self._fp8_qkv_producer = (
            fp8_qkv_layer and self._attn.accepts_fp8_qkv() and fp8_qk_prep_supported()
        )
        # Calls the FP8 producer does not take run on CUDNN FP8 when self.attn is the Attention2D
        # wrapper around TRTLLM, which serves FP8 Q/K/V only.
        self._lse_attn: Optional[AttentionBackend] = None
        if attn2d_fp8_self_attention and backend_name == "TRTLLM":
            self._lse_attn, _ = self._create_attention_backends(
                config, backend="CUDNN", **backend_kwargs
            )
            logger.warning_once(
                f"{type(self).__name__}: TRTLLM per-tensor FP8 attention runs on CUDNN FP8 "
                "under Attention2D for calls without the FP8 Q/K/V producer.",
                key=(type(self).__name__, "dense_fp8_attn2d"),
            )
        # sqrt(softmax_scale * log2(e)) on Q and K: the FP16-softmax kernels take no softmax scale.
        self._fp8_qk_mul = math.sqrt(LOG2E / math.sqrt(self.head_dim))
        # The FP8 attention output is quantized with to_out's static input scale; BF16 while False.
        self._fp8_output = False
        # Static-FP8 cross-attention (enable_fp8_cross_attention): fp32 norm_q weight and the static
        # dequant scale of the e4m3 Q; the output is e4m3 with to_out's input scale while
        # _fp8_cross_output is set.
        # Non-persistent buffers: they follow the module across devices and stay out of the
        # state dict.
        for name in ("_fp8_q_norm_weight", "_fp8_q_descale", "_fp8_q_inv_scale"):
            self.register_buffer(name, None, persistent=False)
        self._fp8_cross_output = False

    def _create_attention_backends(
        self,
        config: DiffusionModelConfig,
        *,
        num_heads: int,
        num_kv_heads: int,
        backend: Optional[str] = None,
        **parallel_kwargs,
    ) -> tuple[AttentionBackend, AttentionBackend | None]:
        """Build native backend stacks with fixed recipes and independent plan caches."""

        head_plan = config.parallel.ulysses_head_plan
        if (
            head_plan is not None
            and self._is_cross_attention_layer
            and parallel_kwargs.get("use_ulysses")
        ):
            # CE head groups handle self-attention only. Cross-attention may have
            # different K/V lengths or additional replicated K/V prefixes.
            logger.warning_once(
                f"Ulysses CE head plan {head_plan!r} applies to self-attention; "
                f"cross-attention {self.module_name} uses the existing NCCL all-to-all.",
                key=(type(self).__name__, "ulysses_ce_cross_attention", head_plan),
            )
            head_plan = None

        def build(metadata_state, *, skip_quantization: bool = False):
            inner = create_attention(
                backend=backend or self.attn_backend,
                layer_idx=self.layer_idx,
                num_heads=num_heads,
                head_dim=self.head_dim,
                num_kv_heads=num_kv_heads,
                quant_config=self.quant_config,
                dtype=self.dtype,
                attention_config=config.attention,
                attention_metadata_state=metadata_state,
                is_cross_attention=self.is_cross_attention,
                skip_quantization=skip_quantization,
                sparse_params=self.sparse_params,
            )
            return wrap_parallel_attention(
                inner,
                visual_gen_mapping=config.visual_gen_mapping,
                ulysses_head_plan=head_plan,
                ulysses_ce_context=(config.attention_metadata_state or {}).get(
                    "_ulysses_ce_context"
                ),
                head_group_fullgraph=(
                    config.torch_compile.enable and config.torch_compile.enable_fullgraph
                ),
                **parallel_kwargs,
            )

        if self._quantization_excluded:
            return build(self._attention_metadata_state, skip_quantization=True), None

        default = build(self._attention_metadata_state)
        recipe = config.attention.quant_attention_config
        bf16 = None
        if recipe is not None and recipe.ignore_steps:
            metadata = self._attention_metadata_state.setdefault(
                "bf16_attention_metadata_state", create_attention_metadata_state()
            )
            bf16 = build(metadata, skip_quantization=True)
        return default, bf16

    @property
    def attention_quantization_enabled(self) -> bool:
        """Also controls producer-fused Q/K/V quantization before attention runs."""
        return not self._quantization_excluded and not (
            self._bf16_attn is not None
            and self._attention_metadata_state.get("attention_quant_ignored", False)
        )

    @property
    def attn(self) -> AttentionBackend:
        if self._bf16_attn is not None and not self.attention_quantization_enabled:
            return self._bf16_attn
        return self._attn

    @staticmethod
    def _qualified_module_name(
        component_name: Optional[str],
        module_name: Optional[str],
    ) -> Optional[str]:
        if module_name is None:
            return None
        if component_name is None:
            return module_name
        prefix = f"{component_name}."
        return module_name if module_name.startswith(prefix) else f"{prefix}{module_name}"

    def _calculate_tp_parameters(self, ulysses_size: Optional[int]):
        assert self.num_attention_heads % self.num_key_value_heads == 0
        gqa_ratio = self.num_attention_heads // self.num_key_value_heads

        if not ulysses_size:
            ulysses_size = 1

        assert self.num_key_value_heads % ulysses_size == 0
        assert self.num_key_value_heads // ulysses_size >= self.tp_size

        kv_heads_per_ulysses = self.num_key_value_heads // ulysses_size
        self.local_key_value_head_start = (
            Linear._calc_shard(kv_heads_per_ulysses, self.tp_size, self.tp_rank) * ulysses_size
        )
        self.local_key_value_head_end = (
            Linear._calc_shard(kv_heads_per_ulysses, self.tp_size, self.tp_rank + 1) * ulysses_size
        )
        self.local_num_key_value_heads = (
            self.local_key_value_head_end - self.local_key_value_head_start
        )

        self.local_attention_head_start = gqa_ratio * self.local_key_value_head_start
        self.local_attention_head_end = gqa_ratio * self.local_key_value_head_end
        self.local_num_attention_heads = (
            self.local_attention_head_end - self.local_attention_head_start
        )

        self.local_q_dim_start = self.local_attention_head_start * self.head_dim
        self.local_q_dim_end = self.local_attention_head_end * self.head_dim
        self.local_q_dim = self.local_q_dim_end - self.local_q_dim_start

        self.local_kv_dim_start = self.local_key_value_head_start * self.head_dim
        self.local_kv_dim_end = self.local_key_value_head_end * self.head_dim
        self.local_kv_dim = self.local_kv_dim_end - self.local_kv_dim_start

    def _init_qkv_proj(self) -> None:
        tp_mode = TensorParallelMode.COLUMN if self.tp_size > 1 else None

        if self.qkv_mode == QKVMode.FUSE_QKV:
            qkv_out_dim = self.q_dim + 2 * self.kv_dim

            # Input / Output dims are the full tensor sizes
            # fused_weight_shard_indices_mapping want indexes for just _this_ shard
            self.qkv_proj = Linear(
                self.hidden_size,
                qkv_out_dim,
                bias=self.bias,
                dtype=self.dtype,
                mapping=self.mapping,
                quant_config=self.quant_config,
                skip_create_weights_in_init=self.skip_create_weights_in_init,
                force_dynamic_quantization=self.force_dynamic_quantization,
                weights_loading_config=WeightsLoadingConfig(
                    weight_mode=WeightMode.FUSED_QKV_LINEAR
                ),
                fused_weight_shard_indices_mapping={
                    "q": (0, self.local_q_dim),
                    "k": (self.local_q_dim, self.local_kv_dim),
                    "v": (self.local_q_dim + self.local_kv_dim, self.local_kv_dim),
                },
                tensor_parallel_mode=tp_mode,
                reduce_output=False,
                override_tp_sharding={
                    "q": (self.local_q_dim_start, self.local_q_dim_end),
                    "k": (self.local_kv_dim_start, self.local_kv_dim_end),
                    "v": (self.local_kv_dim_start, self.local_kv_dim_end),
                },
            )
        else:
            self.to_q = Linear(
                self.hidden_size,
                self.q_dim,
                bias=self.bias,
                dtype=self.dtype,
                mapping=self.mapping,
                quant_config=self.quant_config,
                skip_create_weights_in_init=self.skip_create_weights_in_init,
                force_dynamic_quantization=self.force_dynamic_quantization,
                tensor_parallel_mode=tp_mode,
                reduce_output=False,
                override_tp_sharding=(self.local_q_dim_start, self.local_q_dim_end),
            )
            self.to_k = Linear(
                self.hidden_size,
                self.kv_dim,
                bias=self.bias,
                dtype=self.dtype,
                mapping=self.mapping,
                quant_config=self.quant_config,
                skip_create_weights_in_init=self.skip_create_weights_in_init,
                force_dynamic_quantization=self.force_dynamic_quantization,
                tensor_parallel_mode=tp_mode,
                reduce_output=False,
                override_tp_sharding=(self.local_kv_dim_start, self.local_kv_dim_end),
            )
            self.to_v = Linear(
                self.hidden_size,
                self.kv_dim,
                bias=self.bias,
                dtype=self.dtype,
                mapping=self.mapping,
                quant_config=self.quant_config,
                skip_create_weights_in_init=self.skip_create_weights_in_init,
                force_dynamic_quantization=self.force_dynamic_quantization,
                tensor_parallel_mode=tp_mode,
                reduce_output=False,
                override_tp_sharding=(self.local_kv_dim_start, self.local_kv_dim_end),
            )

    def get_qkv(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.qkv_mode == QKVMode.FUSE_QKV:
            qkv = self.qkv_proj(hidden_states)
            q, k, v = qkv.split([self.local_q_dim, self.local_kv_dim, self.local_kv_dim], dim=-1)
        else:
            kv_source = (
                encoder_hidden_states if encoder_hidden_states is not None else hidden_states
            )
            if self._can_share_qkv_quantize(hidden_states, encoder_hidden_states):
                hidden_states = self._static_quantize_fp8(hidden_states, self.to_q.input_scale)
                kv_source = hidden_states
            q = self.to_q(hidden_states)
            k = self.to_k(kv_source)
            v = self.to_v(kv_source)
        return q, k, v

    def _can_share_qkv_quantize(self, hidden_states, encoder_hidden_states) -> bool:
        """Whether get_qkv() may quantize this activation once for all of q/k/v.

        One of the two gates on ``_maybe_share_qkv_quantize``: this one guards
        the static-FP8 quantize in get_qkv(), the other is inline in
        forward_async() and guards the NVFP4 one. Each adds the conditions its
        own quantize op needs.

        Reads no tensor values: that would sync the device every forward and make
        the graph data-dependent. Scale equality is checked at load instead.
        Cross-attention feeds k/v from a different tensor, so only self-attention
        has a single activation to share.
        """
        if not self._maybe_share_qkv_quantize:
            return False
        if encoder_hidden_states is not None:
            return False
        if (
            isinstance(hidden_states, Fp4QuantizedTensor)
            or hidden_states.dtype == torch.float8_e4m3fn
        ):
            # Something upstream already quantized it; there is nothing to share.
            return False
        # requires_unquantized_activation is per-call state rather than a
        # property of the checkpoint.
        return all(
            p.has_fp8_qdq
            and getattr(p, "input_scale", None) is not None
            and not p.requires_unquantized_activation
            for p in (self.to_q, self.to_k, self.to_v)
        )

    @staticmethod
    def _static_quantize_fp8(x: torch.Tensor, input_scale: torch.Tensor) -> torch.Tensor:
        """Quantize once so each projection can skip its own quantize pass.

        FP8QDQLinearMethod.apply passes a pre-quantized input straight through.
        The reshapes are views on contiguous activations, not copies.
        """
        shape = x.shape
        x2d = x.reshape(-1, shape[-1]) if x.dim() > 2 else x
        qx, _ = torch.ops.tensorrt_llm.static_quantize_e4m3_per_tensor(x2d, input_scale)
        return qx.reshape(shape) if x.dim() > 2 else qx

    def post_load_weights(self) -> None:
        """Settle the shared-activation decision here, never in forward().

        Each Linear applies its *own* input_scale in the GEMM epilogue, so
        quantizing once with to_q's scale is only correct when all three agree.
        ModelOpt's self-attention calibration makes that an invariant (q/k/v see
        the same input distribution), but the scales only exist once the
        checkpoint is loaded, and comparing them costs a device sync -- so it
        cannot be a forward()-time test.

        Revokes eligibility only; a checkpoint that does not satisfy the
        invariant quantizes per projection instead of loading incorrectly.
        """
        if not self._maybe_share_qkv_quantize:
            return
        scales = {
            name: getattr(getattr(self, name), "input_scale", None)
            for name in ("to_q", "to_k", "to_v")
        }
        if any(scale is None for scale in scales.values()):
            self._maybe_share_qkv_quantize = False
            return
        mismatched = {
            name: scale.item()
            for name, scale in scales.items()
            if not torch.equal(scale, scales["to_q"])
        }
        if mismatched:
            self._maybe_share_qkv_quantize = False
            logger.warning(
                "q/k/v carry different calibrated input_scales "
                f"(to_q={scales['to_q'].item()}, mismatched {mismatched}) at "
                f"layer_idx={self.layer_idx}; quantizing each projection "
                "separately instead of sharing one quantized activation."
            )

    def apply_qk_norm(self, q: torch.Tensor, k: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.qk_norm:
            q = self.norm_q(q)
            k = self.norm_k(k)
        return q, k

    def apply_packed_qk_norm_rope(
        self,
        qkv: torch.Tensor,
        freqs_cos: torch.Tensor,
        freqs_sin: torch.Tensor,
        num_txt_tokens: int = -1,
        q_add_weight: Optional[torch.Tensor] = None,
        k_add_weight: Optional[torch.Tensor] = None,
    ) -> None:
        """Apply fused QK Norm + RoPE in-place on packed QKV tensor (FUSE_QKV self-attn).

        The op auto-dispatches by tensor shapes/dtypes:
          - q_weight.shape = [head_dim]              → per-head norm (FLUX/Cosmos, w/ dual-stream)
          - q_weight.shape = [num_heads * head_dim]  → full-dim norm (LTX-2, WAN, ≤64 heads)
          - cos last dim = head_dim                  → per-token shared cos (FLUX, WAN)
          - cos last dim = num_heads * head_dim      → per-token per-head cos (LTX-2 3D RoPE)
          - cos rows < num_tokens                    → kernel broadcasts via cos_seq_per_batch

        Caller passes raw freqs_cos / freqs_sin (any rank); the op reshapes internally.
        """
        B, S, D = qkv.shape
        tokens_per_batch = S if num_txt_tokens > 0 else 0
        # Under tensor parallelism the packed projection holds this rank's heads. Per-head
        # norm is local to a head; full-dim norm takes its variance over every head, across
        # ranks, which the fused kernel does not reduce. The constructor refuses that
        # combination for fuse_qk_norm_rope; this also covers a model calling here directly.
        if self.tp_size > 1 and self.qk_norm_mode == "full":
            raise NotImplementedError(
                "fused QK norm + RoPE with qk_norm_mode='full' under TP>1: the fused kernel lacks "
                "the cross-rank all-reduce for the cross-head RMSNorm variance"
            )
        torch.ops.trtllm.fused_dit_qk_norm_rope(
            qkv.view(B * S, D),
            self.local_num_attention_heads,
            self.local_num_key_value_heads,
            self.local_num_key_value_heads,
            self.head_dim,
            self.eps,
            self.norm_q.weight,
            self.norm_k.weight,
            q_add_weight,
            k_add_weight,
            freqs_cos,
            freqs_sin,
            num_txt_tokens,
            self.interleave,
            tokens_per_batch,
        )

    def enable_fp8_output(self) -> bool:
        """Quantize the FP8 attention output to e4m3 with to_out's static input scale, so to_out
        skips its own quantization. Call after weights are loaded; returns whether it applies
        (FP8 Q/K/V producer on, an e4m3-output kernel for this head layout and a static FP8
        to_out). Off with step exclusions, whose steps return BF16 from the BF16 backend."""
        to_out = self.to_out[0]
        self._fp8_output = bool(
            self._fp8_qkv_producer
            and self._bf16_attn is None
            and self._attn.accepts_fp8_qkv(fp8_output=True)
            and to_out.quant_method.supports_cublas_epilogues(to_out)
        )
        return self._fp8_output

    def defer_fp8_rescale(self, enabled: bool) -> bool:
        """Let the FP8 self-attention defer its output rescale (lossy: the kernels quantize the
        softmax probabilities more coarsely) in calls that pass ``allow_deferred_fp8_rescale``.
        Returns whether it applies: FP8 Q/K/V producer on and a backend with the deferral.
        ``enabled=False`` always reaches the backend."""
        if not enabled:
            self._attn.defer_fp8_rescale(False)
            return False
        return self._fp8_qkv_producer and self._attn.defer_fp8_rescale(True)

    def enable_fp8_cross_attention(self, q_amax: Optional[float] = None) -> bool:
        """Static-FP8 cross-attention: norm_q + e4m3 quantization of Q in one row kernel with a
        static per-tensor scale, and an e4m3 output for a static-FP8 to_out. Call after weights
        are loaded; returns whether it applies (a backend with static FP8 I/O, full-dim QK norm,
        no TP, no step exclusions and a row kernel for this width).

        Without ``q_amax`` the Q scale needs no calibration: RMSNorm bounds every output element
        by sqrt(width) * max|weight|, since each |x_i| is at most sqrt(width) times the row RMS,
        and the scale maps that bound (plus the margin of the kernel's two bf16 roundings) to the
        e4m3 maximum, so Q never saturates. ``q_amax`` is a calibrated maximum of |norm_q(q)|
        (with its margin) that maps to the e4m3 maximum instead; it is capped at the bound, and
        values above it saturate to the e4m3 maximum. The scale and the fp32 norm_q weight are
        taken from the loaded weights: call again after the weights change.
        """
        self.disable_fp8_cross_attention()
        norm_q = getattr(self, "norm_q", None)
        width = self.local_q_dim
        if not (
            self.qkv_mode == QKVMode.SEPARATE_QKV
            and self.qk_norm
            and self.qk_norm_mode == "full"
            and self.tp_size == 1
            and isinstance(norm_q, RMSNormTPAware)
            and not norm_q.use_gemma
            and norm_q.weight is not None
            and norm_q.weight.dtype == torch.bfloat16
            and norm_q.weight.numel() == width
            and self._bf16_attn is None
            and self._attn.accepts_static_fp8_io()
            and torch.ops.trtllm.fused_residual_norm_quant_supported(width)
        ):
            return False
        weight = norm_q.weight.detach().float().contiguous()
        bound = math.sqrt(width) * weight.abs().max() * _RMS_NORM_BF16_ROUNDING_MARGIN
        if q_amax is not None:
            if not (
                math.isfinite(q_amax)
                and FP8_CROSS_ATTENTION_Q_MIN_AMAX <= q_amax <= FP8_CROSS_ATTENTION_Q_MAX_AMAX
            ):
                raise ValueError(
                    f"{self.module_name}: calibrated Q amax must be a finite number between "
                    f"{FP8_CROSS_ATTENTION_Q_MIN_AMAX} and {FP8_CROSS_ATTENTION_Q_MAX_AMAX}, "
                    f"got {q_amax}"
                )
            bound = torch.clamp(bound, max=float(q_amax))
        # An all-zero norm_q weight has a zero bound; its Q is zero for any scale.
        bound = torch.clamp(bound, min=FP8_CROSS_ATTENTION_Q_MIN_AMAX)
        self._fp8_q_norm_weight = weight
        self._fp8_q_descale = (bound / FP8_E4M3_MAX).reshape(1)
        self._fp8_q_inv_scale = self._fp8_q_descale.reciprocal()
        to_out = self.to_out[0]
        self._fp8_cross_output = bool(to_out.quant_method.supports_cublas_epilogues(to_out))
        return True

    @property
    def static_fp8_cross_attention(self) -> bool:
        """Whether enable_fp8_cross_attention() applies (fp8_cross_attention serves the layer)."""
        return self._fp8_q_descale is not None

    def disable_fp8_cross_attention(self) -> None:
        """Back to the cross-attention without static FP8 Q or output."""
        self._fp8_q_norm_weight = None
        self._fp8_q_descale = None
        self._fp8_q_inv_scale = None
        self._fp8_cross_output = False

    def fp8_cross_attention(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, **kwargs: Any
    ) -> torch.Tensor:
        """Cross-attention on the projections from ``get_qkv`` after ``enable_fp8_cross_attention``.

        Returns [B, S, H*D], e4m3 for to_out when it is static FP8, else BF16. Calls with a key
        padding mask or a K/V cache take the unquantized cross-attention, whose backends serve
        them.
        """
        if kwargs.get("key_padding_mask") is not None or kwargs.get("kv") is not None:
            q, k = self.apply_qk_norm(q, k)
            return self._attn_impl(q, k, v, **kwargs)
        _, q8 = residual_norm_quant(
            q,
            ResidualNormMode.RMS_NORM,
            q.shape[1],
            weight=self._fp8_q_norm_weight,
            eps=float(self.norm_q.variance_epsilon),
            inv_out_scale=self._fp8_q_inv_scale,
        )
        return self._attn_impl(
            q8,
            self.norm_k(k),
            v,
            q_descale=self._fp8_q_descale,
            out_inv_scale=self.to_out[0].inv_input_scale if self._fp8_cross_output else None,
            **kwargs,
        )

    def apply_packed_qk_norm_rope_fp8(
        self,
        qkv: torch.Tensor,
        freqs_cos: torch.Tensor,
        freqs_sin: torch.Tensor,
        qk_mul: float,
        v_amax: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Full-dim QK Norm + RoPE + FP8 quantization of a packed QKV tensor [B, S, 3*H*D].

        Q and K are quantized as x * qk_mul (callers fold their descale into qk_mul). V uses a
        per-tensor scale from ``v_amax`` (e.g. reduced across sequence-parallel ranks), or from the
        local |V| maximum when it is None. Returns e4m3 Q, K, V [B*S, H, D] and the fp32 [1] V
        descale.
        """
        B, S, D = qkv.shape
        assert self.tp_size == 1, "fused_dit_qk_norm_rope_fp8 does not support TP"
        return torch.ops.trtllm.fused_dit_qk_norm_rope_fp8(
            qkv.view(B * S, D),
            self.num_attention_heads,
            self.head_dim,
            self.eps,
            self.norm_q.weight,
            self.norm_k.weight,
            freqs_cos,
            freqs_sin,
            self.interleave,
            qk_mul,
            v_amax,
        )

    def _fp8_self_attention(
        self,
        qkv: torch.Tensor,
        freqs_cos: torch.Tensor,
        freqs_sin: torch.Tensor,
        allow_deferred_rescale: bool = False,
    ) -> torch.Tensor:
        """Packed BF16 QKV [B, S, 3*H*D] to the attention output [B, S, H*D] through FP8 Q/K/V.

        ``allow_deferred_rescale``: take the deferred output rescale if defer_fp8_rescale()
        enabled it."""
        batch_size, seq_len, _ = qkv.shape
        num_heads, head_dim = self.num_attention_heads, self.head_dim
        v_amax = self.attn.fp8_v_amax(qkv.view(batch_size * seq_len, -1), num_heads, head_dim)
        q8, k8, v8, v_descale = self.apply_packed_qk_norm_rope_fp8(
            qkv, freqs_cos, freqs_sin, self._fp8_qk_mul, v_amax
        )
        shape = (batch_size, seq_len, num_heads, head_dim)
        out = self.attn.forward_fp8(
            q8.view(shape),
            k8.view(shape),
            v8.view(shape),
            v_descale,
            batch_size,
            seq_len,
            out_scale=self.to_out[0].input_scale if self._fp8_output else None,
            defer_rescale=allow_deferred_rescale,
        )
        return out.reshape(batch_size, seq_len, num_heads * head_dim)

    def apply_split_norm_rope(
        self,
        tensor: torch.Tensor,
        weight: torch.Tensor,
        num_heads: int,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> None:
        """In-place fused RMSNorm + RoPE on a single Q or K tensor [B, T, H*D] (SEPARATE_QKV cross-attn).

        The op auto-dispatches by shapes/dtypes (same as `apply_packed_qk_norm_rope`):
          - cos last dim = head_dim                  → per-token shared cos
          - cos last dim = num_heads * head_dim      → per-token per-head cos (LTX-2 3D RoPE)
          - cos rows < num_tokens                    → kernel broadcasts via cos_seq_per_batch
          - cos dtype bf16 or fp32                   → kernel upcasts bf16 to fp32 in registers
        Caller passes raw cos/sin (any rank); the op reshapes internally.
        """
        B, T, _ = tensor.shape
        assert self.tp_size == 1, "fused_dit_split_norm_rope does not support TP"
        torch.ops.trtllm.fused_dit_split_norm_rope(
            tensor.view(B * T, -1),
            num_heads,
            self.head_dim,
            self.eps,
            weight,
            cos,
            sin,
            self.interleave,
        )

    def apply_split_norm(
        self,
        tensor: torch.Tensor,
        weight: torch.Tensor,
        num_heads: int,
    ) -> None:
        """In-place fused full-dim RMSNorm only (no RoPE) on a single Q or K tensor [B, T, H*D].

        Calls trtllm.fused_dit_split_norm. Used by paths that need norm but
        no RoPE -- e.g. LTX-2 text cross-attn (Q-norm with pe=None).
        """
        B, T, _ = tensor.shape
        assert self.tp_size == 1, "fused_dit_split_norm does not support TP"
        torch.ops.trtllm.fused_dit_split_norm(
            tensor.view(B * T, -1),
            num_heads,
            self.head_dim,
            self.eps,
            weight,
        )

    def apply_split_norm_or_norm_rope(
        self,
        tensor: torch.Tensor,
        weight: torch.Tensor,
        num_heads: int,
        pe: tuple[torch.Tensor, torch.Tensor] | None,
    ) -> None:
        """Dispatcher: in-place norm-only when pe is None, else norm + RoPE.

        Used to dispatch all SEPARATE_QKV cross-attn norm paths through the
        split-fuse kernels regardless of whether the path needs RoPE.
        """
        if pe is None:
            self.apply_split_norm(tensor, weight, num_heads)
        else:
            cos, sin = pe
            self.apply_split_norm_rope(tensor, weight, num_heads, cos, sin)

    def _attn_impl(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        **kwargs: Any,
    ) -> torch.Tensor:
        """
        Call attention backend with appropriate tensor layout.

        Dimensions are derived from tensor shapes. Extra **kwargs are
        forwarded to the backend. Backend-specific tensors that share
        Q/K/V's [B, S, H*D] layout (e.g. VSA's gate_compress /
        gate_fine) are reshaped here to the backend's 4-D layout.

        Two layout paths:
        1. HND backends (VANILLA): [B, S, H*D] -> [B, H, S, D]
        2. NHD backends (TRTLLM, UlyssesAttention, Attention2DAttention): [B, S, H*D] -> [B, S, H, D]

        ``seq_len`` is derived from ``q.shape[1]`` and overrides any caller value. A
        forward over a K/V cache takes ``kv``, a ``ForwardPlan`` from the cache: it
        carries the real token count of this forward across all ranks, because the rows
        may carry padding from the sequence-parallel exchange and the backend writes
        this forward's K/V into the cache. Only the caller knows where the real tokens
        end; a padding row written as history would be attended by every later forward
        of the rollout.
        """
        if self._masked_attn is not None and kwargs.get("key_padding_mask") is not None:
            attn = self._masked_attn
        else:
            attn = self._lse_attn if self._lse_attn is not None else self.attn
        backend_layout = getattr(attn, "preferred_layout", AttentionTensorLayout.NHD)

        batch_size = q.shape[0]
        seq_len = q.shape[1]
        seq_len_kv = k.shape[1] if k is not None else seq_len

        def _reshape_gate(gate: torch.Tensor) -> torch.Tensor:
            gate = gate.view(batch_size, -1, self.local_num_attention_heads, self.head_dim)
            if backend_layout == AttentionTensorLayout.HND:
                gate = gate.transpose(1, 2)
            return gate

        # Reshape inputs: [B, S, H*D] -> backend's preferred 4D layout
        if backend_layout == AttentionTensorLayout.HND:
            q = q.view(batch_size, -1, self.local_num_attention_heads, self.head_dim).transpose(
                1, 2
            )
            k = k.view(batch_size, -1, self.local_num_key_value_heads, self.head_dim).transpose(
                1, 2
            )
            v = v.view(batch_size, -1, self.local_num_key_value_heads, self.head_dim).transpose(
                1, 2
            )
        else:
            q = q.view(batch_size, -1, self.local_num_attention_heads, self.head_dim)
            k = k.view(batch_size, -1, self.local_num_key_value_heads, self.head_dim)
            v = v.view(batch_size, -1, self.local_num_key_value_heads, self.head_dim)

        kwargs.update({"batch_size": batch_size, "seq_len": seq_len, "seq_len_kv": seq_len_kv})
        for gate_key in ("gate_compress", "gate_fine"):
            if kwargs.get(gate_key) is not None:
                kwargs[gate_key] = _reshape_gate(kwargs[gate_key])

        if kwargs.get("kv") is not None and not attn.support_kv_cache():
            raise NotImplementedError(
                f"{type(attn).__name__} does not support a K/V cache "
                "(support_kv_cache() is False for this backend/parallel configuration)."
            )
        out = attn.forward(q=q, k=k, v=v, **kwargs)

        # Flatten back to [B, S, H*D]
        if backend_layout == AttentionTensorLayout.HND:
            return out.transpose(1, 2).flatten(2)
        else:
            return out.flatten(2)

    def forward(
        self,
        hidden_states: torch.Tensor | Fp4QuantizedTensor,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        freqs: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        timestep: Optional[torch.Tensor] = None,
        defer_out_bias: bool = False,
        allow_deferred_fp8_rescale: bool = False,
        **kwargs: Any,
    ) -> torch.Tensor:
        """With defer_out_bias, returns the output projection without its bias (the caller adds
        it, for example in a fused residual kernel). With allow_deferred_fp8_rescale, the FP8
        self-attention takes the deferred output rescale if defer_fp8_rescale() enabled it."""
        # hidden_states may be [B, S, H] or an Fp4QuantizedTensor from an upstream
        # fused norm+quant kernel; downstream Linear accepts either.
        if not isinstance(hidden_states, Fp4QuantizedTensor):
            assert hidden_states.ndim == 3, "hidden_states must be a 3D tensor"
        to_out = self.to_out[0].forward_without_bias if defer_out_bias else self.to_out[0]

        # Fused path: QKV projection → fused QK norm + RoPE → attention
        if (
            self.fuse_qk_norm_rope
            and freqs is not None
            and self.qkv_mode == QKVMode.FUSE_QKV
            and self.qk_norm
        ):
            qkv = self.qkv_proj(hidden_states)
            freqs_cos, freqs_sin = freqs
            if (
                self._fp8_qkv_producer
                and self.attention_quantization_enabled
                and encoder_hidden_states is None
                and not kwargs
                and qkv.dtype == torch.bfloat16
            ):
                out = self._fp8_self_attention(
                    qkv, freqs_cos, freqs_sin, allow_deferred_fp8_rescale
                )
                return to_out(out)
            self.apply_packed_qk_norm_rope(qkv, freqs_cos, freqs_sin)
            q, k, v = qkv.split([self.local_q_dim, self.local_kv_dim, self.local_kv_dim], dim=-1)
            out = self._attn_impl(q, k, v, timestep=timestep, **kwargs)
            return to_out(out)

        # Unfused path: separate QK norm → separate RoPE → attention
        q, k, v = self.get_qkv(hidden_states, encoder_hidden_states)
        q, k = self.apply_qk_norm(q, k)

        # Apply RoPE if provided (model handles RoPE, not attention backend)
        if freqs is not None:
            # From q/k, not hidden_states: a token-sharded TP projection gathers all tokens.
            batch_size, seq_len = q.shape[:2]
            kv_seq_len = k.shape[1]
            freqs_cos, freqs_sin = freqs
            q = q.view(
                batch_size, seq_len, self.local_num_attention_heads, self.head_dim
            )  # [B, S, H, D]
            k = k.view(batch_size, kv_seq_len, self.local_num_key_value_heads, self.head_dim)
            q = apply_rotary_emb(q, freqs_cos, freqs_sin)
            k = apply_rotary_emb(k, freqs_cos, freqs_sin)
            q = q.flatten(2)
            k = k.flatten(2)

        out = self._attn_impl(q, k, v, timestep=timestep, **kwargs)
        out = to_out(out)
        return out

    def forward_async(
        self,
        hidden_states: torch.Tensor,
        freqs: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        timestep: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        """Async-Ulysses self-attn driver. Structurally mirrors ``forward``:
        each closure does ``to_{q,k,v}`` + (optional) fused norm+RoPE on the
        default stream while the previous tensor's peer push runs on a side
        stream, so V/Q/K projections overlap with the all-to-all.

        Fused path: ``apply_split_norm_rope`` (SEPARATE_QKV analog of
        ``apply_packed_qk_norm_rope``) does in-place RMSNorm + RoPE in one
        kernel launch per Q/K. Same math as the packed kernel, just split
        across two launches instead of one packed launch.

        Unfused path: naive ``norm_q`` + ``apply_rotary_emb``, mirroring
        ``forward``'s unfused branch.

        Precondition: caller gates on ``_use_async_ulysses`` so ``self.attn``
        is a ``UlyssesAttention`` with ``async_ulysses=True``.

        Returns 3D ``[B, S, H*D]`` matching ``forward``'s output contract.

        TODO (kernel follow-up): the fused split kernel below writes Q/K to an
        intermediate tensor, then ``UlyssesAttention._issue_async`` permutes
        and scatters that tensor into the symm-mem slot. Folding the
        permute+scatter into a "ulyssesPermuteScatter" epilogue inside the
        fused norm+RoPE kernel would let it write directly into the slot,
        saving one alloc + one copy + one kernel launch per Q/K closure.
        """
        # Runtime precondition guard. Without async_ulysses=True at init,
        # `self.attn` is the bare backend (e.g. TrtllmAttention) which has
        # no `forward_async` method — the inner call below would otherwise
        # crash with a non-prescriptive AttributeError deep in the function.
        if not hasattr(self.attn, "forward_async"):
            raise ValueError(
                "Attention.forward_async() requires the inner attention to be a "
                "UlyssesAttention with async_ulysses=True. Build the Attention with "
                "ParallelConfig(ulysses_size > 1, async_ulysses=True), or use "
                "forward() for sync execution."
            )

        B, S = hidden_states.shape[:2]
        H = self.local_num_attention_heads
        KV = self.local_num_key_value_heads
        D = self.head_dim
        # Mirrors forward()'s fused gate. qkv_mode is implicitly SEPARATE_QKV
        # under async (caller-enforced), so the FUSE_QKV check in forward()
        # has no async analog here.
        use_fused = self.fuse_qk_norm_rope and freqs is not None and self.qk_norm

        # SEPARATE_QKV self-attn shares ONE input quant across to_q/to_k/to_v (never 3):
        #   * hidden_states already an Fp4QuantizedTensor -> an upstream fused norm+quant AdaLN
        #     pre-quantized it once (with to_q.input_scale); reuse it directly -> 0 quant here.
        #   * else eligible -> quantize once and share the Fp4QuantizedTensor -> 1 quant here.
        #   * else -> bf16, each Linear quantizes its own (non-NVFP4 / NVFP4-excluded layers).
        # Eligibility is structural (set in __init__, revoked by post_load_weights when the
        # checkpoint's q/k/v scales disagree) and covers FP8 as well, so this NVFP4 path also
        # asks the projection for its format; the runtime gate checks the checkpoint loaded an
        # input_scale (some attn Linears are NVFP4-excluded -- e.g. LTX-2 blocks.10.attn1).
        if isinstance(hidden_states, Fp4QuantizedTensor):
            qkv_input = hidden_states
        elif (
            self._maybe_share_qkv_quantize
            and self.to_q.has_nvfp4
            and getattr(self.to_q, "input_scale", None) is not None
        ):
            x_2d = hidden_states.reshape(-1, hidden_states.shape[-1])
            fp4, sf = torch.ops.trtllm.tunable_fp4_quantize(
                x_2d, self.to_q.input_scale, self.to_q.scaling_vector_size, False
            )
            qkv_input = Fp4QuantizedTensor(fp4, sf, is_sf_swizzled=False)
        else:
            qkv_input = hidden_states

        def compute_q():
            q = self.to_q(qkv_input)
            if q.dim() == 2:
                q = q.view(B, S, -1)
            if use_fused:
                self.apply_split_norm_rope(q, self.norm_q.weight, H, freqs[0], freqs[1])
                return q.view(B, S, H, D)
            if self.qk_norm:
                q = self.norm_q(q)
            q = q.view(B, S, H, D)
            if freqs is not None:
                q = apply_rotary_emb(q, freqs[0], freqs[1])
            return q

        def compute_k():
            k = self.to_k(qkv_input)
            if k.dim() == 2:
                k = k.view(B, S, -1)
            if use_fused:
                self.apply_split_norm_rope(k, self.norm_k.weight, KV, freqs[0], freqs[1])
                return k.view(B, S, KV, D)
            if self.qk_norm:
                k = self.norm_k(k)
            k = k.view(B, S, KV, D)
            if freqs is not None:
                k = apply_rotary_emb(k, freqs[0], freqs[1])
            return k

        def compute_v():
            return self.to_v(qkv_input).view(B, S, KV, D)

        for gate_key in ("gate_compress", "gate_fine"):
            gate = kwargs.get(gate_key)
            if gate is not None:
                kwargs[gate_key] = gate.view(B, S, self.local_num_attention_heads, D)

        out_4d = self.attn.forward_async(
            compute_q,
            compute_k,
            compute_v,
            timestep=timestep,
            **kwargs,
        )
        b, t = out_4d.shape[:2]
        return self.to_out[0](out_4d.reshape(b, t, H * D))

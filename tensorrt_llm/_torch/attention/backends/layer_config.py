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
"""Per-layer inputs to attention kernels."""

from __future__ import annotations

from dataclasses import dataclass, field, fields, is_dataclass
from typing import TYPE_CHECKING, Any, TypeVar

import torch

from tensorrt_llm.functional import PositionEmbeddingType
from tensorrt_llm.quantization.mode import QuantMode

from .cpp_schema import cpp_field
from .interface import AttentionMetadata, MLAParams, RopeParams
from .sparse.params import SparseParams

if TYPE_CHECKING:
    from .fmha.gqa_decode import GqaDecodeSetup
    from .fmha.interface import Fmha


class AttentionLayerConfigExtension:
    """Base class for feature-specific settings of an attention layer."""


_Extension = TypeVar("_Extension", bound=AttentionLayerConfigExtension)


@dataclass(kw_only=True, eq=False)
class AttentionLayerConfig:
    """Describe one layer independently of its attention implementation.

    The constructor computes the MLA settings and quantization flags once.
    Callers that overwrite inputs directly must also set the corresponding fields.
    Extensions expose their dataclass fields directly on this config.
    Extension types and field names must be unique within a layer.
    """

    layer_idx: int
    num_heads: int
    head_dim: int
    context_fmha_head_dim_per_stage_kv: int = 0
    context_last_rows_only: bool = False
    num_kv_heads: int
    mla_params: MLAParams | None = None
    extensions: tuple[AttentionLayerConfigExtension, ...] = ()

    # The native schema generator reads fields and properties in declaration order.
    is_mla_enable: bool = field(init=False)
    v_head_dim: int = field(init=False)

    # Native FMHA reads max_positions here. Forward can increase it as the RoPE tables grow.
    rope_params: RopeParams = field(default_factory=RopeParams)
    q_scaling: float = 1.0
    predicted_tokens_per_seq: int = field(init=False)
    skip_correction_threshold: float = 0.0
    uses_spcompress: bool = False
    q_lora_rank: int | None = field(init=False)
    kv_lora_rank: int | None = field(init=False)
    qk_nope_head_dim: int | None = field(init=False)
    qk_rope_head_dim: int | None = field(init=False)
    rope_append: bool | None = field(init=False)

    # Native FMHA reads both tensors here. Forward can replace them as the tables grow.
    rotary_inv_freq: torch.Tensor | None = None
    rotary_cos_sin: torch.Tensor | None = None
    position_embedding_type: PositionEmbeddingType = PositionEmbeddingType.learned_absolute
    # These counters belong to one forward call. Keep the buffer here while
    # the native FMHA interface reads it from AttentionLayerParams.
    skip_softmax_stat: torch.Tensor = cpp_field()
    quant_mode: QuantMode = QuantMode(0)
    kv_cache_dtype: str = "auto"
    use_fp8_ds_mla: bool = field(init=False)
    attention_chunk_size: int | None = None
    sparse_params: SparseParams | None = None
    kv_scale_quant_orig: torch.Tensor | None = None
    kv_scale_orig_quant: torch.Tensor | None = None

    @property
    def uses_dsa_sparse_mla(self) -> bool:
        return getattr(self.sparse_params, "algorithm", None) in ("deepseek_v4", "dsa")

    # Forward caches the KV manager's local layer index here because PrimTS
    # reads it directly during FMHA selection.
    local_layer_idx: int | None = None
    gqa_decode: GqaDecodeSetup | None = None

    has_fp4_kv_cache: bool = field(init=False)
    has_fp8_kv_cache: bool = field(init=False)
    has_fp8_qdq: bool = field(init=False)
    has_fp8_block_wise: bool = field(init=False)
    has_fp8_rowwise: bool = field(init=False)
    has_nvfp4: bool = field(init=False)
    has_w4a8_nvfp4_fp8: bool = field(init=False)

    # Temporary workaround for legacy DSA dispatch order.
    # New code must not depend on this snapshot of enabled FMHA classes.
    _legacy_fmha_lib_classes: tuple[type[Fmha], ...] = field(default=(), init=False, repr=False)
    _owners: dict[str, AttentionLayerConfigExtension] = field(
        init=False, default_factory=dict, repr=False
    )

    def __post_init__(self) -> None:
        stage = self.context_fmha_head_dim_per_stage_kv
        if stage < 0 or (stage > 0 and self.head_dim % stage):
            raise ValueError(
                f"context_fmha_head_dim_per_stage_kv={stage} must be 0 or divide head_dim={self.head_dim}."
            )

        # Store derived fields for direct reads on each FMHA call.
        mla = self.mla_params
        self.is_mla_enable = mla is not None
        self.v_head_dim = mla.v_head_dim if mla is not None else self.head_dim
        self.predicted_tokens_per_seq = mla.predicted_tokens_per_seq if mla is not None else 1
        self.q_lora_rank = mla.q_lora_rank if mla is not None else None
        self.kv_lora_rank = mla.kv_lora_rank if mla is not None else None
        self.qk_nope_head_dim = mla.qk_nope_head_dim if mla is not None else None
        self.qk_rope_head_dim = mla.qk_rope_head_dim if mla is not None else None
        self.rope_append = mla.rope_append if mla is not None else None
        self.use_fp8_ds_mla = self.kv_cache_dtype == "fp8_ds_mla"
        self.set_quant_mode(self.quant_mode)

        seen = set()
        for extension in self.extensions:
            if not isinstance(extension, AttentionLayerConfigExtension) or not is_dataclass(
                extension
            ):
                raise TypeError("Expected an AttentionLayerConfigExtension dataclass instance.")
            if type(extension) in seen:
                raise ValueError(f"Duplicate layer extension {type(extension).__name__}.")
            seen.add(type(extension))
            for member in fields(extension):
                name = member.name
                if name in self.__dict__ or hasattr(type(self), name) or name in self._owners:
                    raise ValueError(f"Duplicate layer field {name!r}.")
                self._owners[name] = extension

    def set_quant_mode(self, mode: QuantMode | int) -> None:
        """Set the layer mode and precompute the KV cache and output quantization flags."""
        mode = QuantMode(mode)
        self.quant_mode = mode
        self.has_fp4_kv_cache = mode.has_fp4_kv_cache()
        self.has_fp8_kv_cache = mode.has_fp8_kv_cache()
        self.has_fp8_qdq = mode.has_fp8_qdq()
        self.has_fp8_block_wise = mode.has_fp8_block_scales()
        self.has_fp8_rowwise = mode.has_fp8_rowwise()
        self.has_nvfp4 = mode.has_nvfp4()
        self.has_w4a8_nvfp4_fp8 = mode.has_w4a8_nvfp4_fp8()

    def __getattr__(self, name: str) -> Any:
        try:
            owner = self.__dict__["_owners"][name]
        except KeyError:
            raise AttributeError(name) from None
        return getattr(owner, name)

    def __setattr__(self, name: str, value: object) -> None:
        owners = self.__dict__.get("_owners")
        if owners and name in owners:
            setattr(owners[name], name, value)
        else:
            object.__setattr__(self, name, value)

    def get_extension(self, cls: type[_Extension]) -> _Extension:
        """Return the extension with this exact type."""
        for extension in self.extensions:
            if type(extension) is cls:
                return extension
        raise KeyError(cls)

    def has_extension(self, cls: type[AttentionLayerConfigExtension]) -> bool:
        return any(type(extension) is cls for extension in self.extensions)

    def out_head_size(self, is_gen_only: bool) -> int:
        """Return the per-head output width for the selected phase."""
        if not self.is_mla_enable:
            return self.head_dim
        if not is_gen_only:
            return self.v_head_dim
        assert self.kv_lora_rank is not None
        if self.rope_append:
            return self.kv_lora_rank
        assert self.qk_rope_head_dim is not None
        return self.kv_lora_rank + self.qk_rope_head_dim

    @property
    def uses_fp4_mla_attention(self) -> bool:
        return self.is_mla_enable and self.has_fp4_kv_cache and self.sparse_params is None

    @property
    def rope_dim(self) -> int:
        return self.rope_params.dim

    def get_local_layer_idx(self, metadata: AttentionMetadata) -> int:
        """Resolve a cache-local layer index without retaining the cache manager."""
        if self.local_layer_idx is not None:
            return self.local_layer_idx
        if metadata.kv_cache_manager is None:
            return self.layer_idx
        return metadata.kv_cache_manager.layer_offsets[self.layer_idx]

    def get_quantize_output_dtype(self, use_nvfp4_output: bool) -> torch.dtype | None:
        if use_nvfp4_output:
            return torch.uint8
        if (self.has_fp8_kv_cache or self.has_fp4_kv_cache) and (
            self.has_fp8_qdq
            or self.has_nvfp4
            or self.has_fp8_block_wise
            or self.has_fp8_rowwise
            or self.has_w4a8_nvfp4_fp8
        ):
            return torch.float8_e4m3fn
        return None

    def get_fp4_mla_local_layer_idx(self, metadata: AttentionMetadata) -> int:
        """Return the compact index in the FP4 MLA side pools."""
        from .fp4_mla import fp4_mla_cache_layout

        local = self.get_local_layer_idx(metadata)
        if metadata.kv_cache_manager is None:
            return local
        layout = fp4_mla_cache_layout(metadata.kv_cache_manager)
        if layout is None:
            raise RuntimeError("FP4 MLA requires a cache manager with compact layer mapping.")
        return layout._fp4_mla_compact_layer_idx(local)

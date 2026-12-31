# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Common runtime pipeline for cold-page quantization."""

import math
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Optional, Sequence

from tensorrt_llm._utils import binding_dtype_size
from tensorrt_llm.logger import logger

from ...pyexecutor.resource_manager import DataType, KVCacheCompressionManager
from ..buffers import KVCCBuffers

if TYPE_CHECKING:
    from transformers import PretrainedConfig

    from tensorrt_llm.bindings.internal.kv_cache_compression import (
        ResolvedHotBuffer,
        ResolvedHotLifecycle,
    )
    from tensorrt_llm.llmapi.llm_args import ColdPageQuantizationCompressionConfig
    from tensorrt_llm.runtime.kv_cache_manager_v2 import AttentionLayerConfig, KVCacheManagerConfig

# The native codec ABI uses indices into this order.
_RUNTIME_DTYPES = (DataType.HALF, DataType.BF16, DataType.FP8)
_ELEMENT_BYTES = tuple(map(binding_dtype_size, _RUNTIME_DTYPES))

# These models use contiguous RoPE: key-only buffers are MLA latents with RoPE
# trailing; key+value buffers are partial-rotary GQA with RoPE leading. Adding a
# model requires verifying that placement, not just its model_type. Interleaved
# RoPE or MLA caches exposing a value buffer need a separate layout rule.
# Other models ignore skip_rope_quantization.
_SKIP_ROPE_QUANTIZATION_MODEL_TYPES = frozenset(
    {"deepseek_v4", "glm_moe_dsa", "qwen3_5", "qwen3_5_moe", "qwen3_5_text", "qwen3_5_moe_text"}
)

_DEEPSEEK_V4_PREFIX = "deepseek_v4_"
_DEEPSEEK_V4_SWA = f"{_DEEPSEEK_V4_PREFIX}swa"
_DEEPSEEK_V4_COMPRESS = f"{_DEEPSEEK_V4_PREFIX}compress"
_DEEPSEEK_V4_INDEXER_COMPRESS = f"{_DEEPSEEK_V4_PREFIX}indexer_compress"
_DEEPSEEK_V4_CSA_ROLES = frozenset({_DEEPSEEK_V4_COMPRESS, _DEEPSEEK_V4_INDEXER_COMPRESS})
_DEEPSEEK_V4_HCA_ROLES = frozenset({_DEEPSEEK_V4_COMPRESS})
_DEEPSEEK_V4_ROLES = frozenset(
    {
        _DEEPSEEK_V4_SWA,
        _DEEPSEEK_V4_COMPRESS,
        _DEEPSEEK_V4_INDEXER_COMPRESS,
        f"{_DEEPSEEK_V4_PREFIX}compressor_kv",
        f"{_DEEPSEEK_V4_PREFIX}compressor_score",
        f"{_DEEPSEEK_V4_PREFIX}indexer_compressor_kv",
        f"{_DEEPSEEK_V4_PREFIX}indexer_compressor_score",
    }
)
_DEEPSEEK_V4_NOPE_DIM = 448
_DEEPSEEK_V4_ROW_STRIDE = 512
_DEEPSEEK_V4_ROPE_DIM = _DEEPSEEK_V4_ROW_STRIDE - _DEEPSEEK_V4_NOPE_DIM
_DEEPSEEK_V4_FOOTER_SCALE_ROW_BYTES = 584


@dataclass(frozen=True)
class _ColdPageBufferLayout:
    """One hot buffer; ``quantized_range_*`` picks which numbers of each K/V vector are quantized.

    A zero ``quantized_range_elements`` stores the buffer unchanged.
    """

    role: str
    quantized_range_start: int = 0
    quantized_range_elements: int = 0


@dataclass(frozen=True)
class _ColdPageLayerLayout:
    layer_id: int
    num_kv_heads: int
    tokens_per_page: int
    raw_row_stride_elements: int
    buffers: tuple[_ColdPageBufferLayout, ...]


@dataclass
class _ColdPageCodecState:
    """Format state owned by one target, draft, or retry codec."""

    layer_layouts: dict[int, _ColdPageLayerLayout]
    layer_ids: tuple[int, ...]
    runtime_type: int
    lifecycle_metadata: tuple = field(default=(), init=False)
    buffers: KVCCBuffers | None = field(default=None, init=False, repr=False)


class ColdPageQuantizationCompression(KVCacheCompressionManager):
    """Common codec registration, callbacks, and KV-row geometry for cold-page quantizers.

    A format sets ``_FORMAT_NAME``, ``_RANGE_ALIGNMENT`` and ``_RANGE_ALIGNMENT_UNIT``.
    """

    uses_iteration_lifecycle = False
    provides_cold_page_codec = True

    _FORMAT_NAME: str
    """Format name used in user-facing messages."""
    _RANGE_ALIGNMENT: int
    """Quantized ranges must start and end on multiples of this many elements."""
    _RANGE_ALIGNMENT_UNIT: str
    """What one ``_RANGE_ALIGNMENT`` of elements is called in error messages."""
    _skip_rope_quantization = False

    def __init__(
        self,
        config: "ColdPageQuantizationCompressionConfig",
        *,
        pretrained_config: "PretrainedConfig",
    ) -> None:
        super().__init__(config, pretrained_config=pretrained_config)
        self._skip_rope_quantization = bool(config.skip_rope_quantization)
        model_type = getattr(pretrained_config, "model_type", None)
        architectures = getattr(pretrained_config, "architectures", None) or []
        if architectures and architectures[0] == "GlmMoeDsaForCausalLM":
            model_type = "glm_moe_dsa"
        if self._skip_rope_quantization and model_type not in _SKIP_ROPE_QUANTIZATION_MODEL_TYPES:
            logger.warning(
                "skip_rope_quantization is supported for model types "
                f"{sorted(_SKIP_ROPE_QUANTIZATION_MODEL_TYPES)} only; ignoring it for "
                f"{model_type!r} and quantizing whole K and V vectors with {self._FORMAT_NAME}."
            )
            self._skip_rope_quantization = False

    def _skip_rope(self, is_draft: bool) -> bool:
        """Whether a KVCM keeps RoPE lossless.

        The codec holds only the target model's config, so it cannot locate RoPE in a draft
        model's K vectors: draft KVCMs always quantize whole vectors.
        """
        if self._skip_rope_quantization and is_draft:
            logger.warning(
                "skip_rope_quantization: draft-model K and V vectors are quantized in full with "
                f"{self._FORMAT_NAME}."
            )
            return False
        return self._skip_rope_quantization

    @property
    def mixed_precision_high_window(self) -> Optional[tuple[int, int]]:
        """``(first_n, last_n)`` from the config, else None."""
        return getattr(self.config, "mixed_precision_high_window", None)

    def cold_page_fingerprint_settings(self) -> dict:
        """The config (only the selected format's options) plus what this server derived from it.

        `skip_rope_quantization` is the value in effect, since a model it does not apply to
        ignores it, and the model type decides layouts such as DeepSeek-V4's.
        """
        settings = super().cold_page_fingerprint_settings()
        settings.update(
            skip_rope_quantization=self._skip_rope_quantization,
            model_type=getattr(self.pretrained_config, "model_type", None),
        )
        return settings

    def create_cold_page_codec(
        self,
        cache_config: object,
        *,
        runtime_dtype: DataType,
        pp_layers: Sequence[int],
        num_kv_heads_per_layer: Sequence[int],
        head_dim_per_layer: Sequence[int],
        is_draft: bool = False,
    ) -> object:
        """Create one native codec with state isolated to this KVCM."""

        from tensorrt_llm.bindings.internal import kv_cache_compression as native

        codec_state = self.build_codec_state(
            cache_config,
            runtime_dtype=runtime_dtype,
            pp_layers=pp_layers,
            num_kv_heads_per_layer=num_kv_heads_per_layer,
            head_dim_per_layer=head_dim_per_layer,
            is_draft=is_draft,
        )
        return native.create_python_cold_page_codec(self, codec_state)

    def configure(
        self, codec_state: _ColdPageCodecState, lifecycles: Sequence["ResolvedHotLifecycle"]
    ) -> Sequence[object]:
        """Resolve hot buffers and publish each lifecycle's cold-page size."""

        from tensorrt_llm.bindings.internal import kv_cache_compression as native

        # A KVCM can create a codec before the iteration policy binds. Its retry
        # and draft codecs have independent lifetimes and page addresses.
        buffers = None
        metadata = ()
        if lifecycles:
            buffers = KVCCBuffers()
            metadata = self.build_lifecycle_metadata(buffers, codec_state, lifecycles)
        properties = []
        for entry in metadata:
            lifecycle = native.ColdPageLifecycleProperties()
            lifecycle.cold_page_bytes = entry.cold_page_bytes
            lifecycle.page_index_location = self._page_index_location(native)
            properties.append(lifecycle)
        # Publish only after every lifecycle has a valid layout and page size.
        codec_state.buffers, codec_state.lifecycle_metadata = buffers, metadata
        return properties

    def _page_index_location(self, native: Any) -> object:
        """Where KVCM places the Page-index pairs passed to encode and decode."""
        return native.ColdPageIndexLocation.HOST

    def _attention_layers(
        self, cache_config: "KVCacheManagerConfig", runtime_dtype: DataType
    ) -> tuple[list["AttentionLayerConfig"], int]:
        """Resolve the native type once. State-only layers bypass the attention codec."""
        from tensorrt_llm.runtime.kv_cache_manager_v2 import AttentionLayerConfig

        layers = [layer for layer in cache_config.layers if isinstance(layer, AttentionLayerConfig)]
        if runtime_dtype not in _RUNTIME_DTYPES:
            if not layers:
                return layers, 0
            raise RuntimeError(
                f"{self._FORMAT_NAME} cold-page compression supports FP16, BF16, or FP8 "
                f"Attention KV, not {runtime_dtype}"
            )
        return layers, _RUNTIME_DTYPES.index(runtime_dtype)

    def build_codec_state(
        self,
        cache_config: "KVCacheManagerConfig",
        *,
        runtime_dtype: DataType,
        pp_layers: Sequence[int],
        num_kv_heads_per_layer: Sequence[int],
        head_dim_per_layer: Sequence[int],
        is_draft: bool = False,
    ) -> _ColdPageCodecState:
        """Build the format-specific state owned by one native codec."""
        raise NotImplementedError

    def build_lifecycle_metadata(
        self,
        buffers: KVCCBuffers,
        codec_state: _ColdPageCodecState,
        lifecycles: Sequence["ResolvedHotLifecycle"],
    ) -> tuple:
        """Build launch metadata for all lifecycles in a single codec allocation."""
        raise NotImplementedError

    def _hot_buffers(
        self,
        layout: _ColdPageLayerLayout,
        hot_buffers: Mapping[str, "ResolvedHotBuffer"],
        element_bytes: int,
    ) -> Iterator[tuple[_ColdPageBufferLayout, int, int, int]]:
        """Resolve KVCM addresses in layout order. Only quantized rows require aligned access."""
        if set(hot_buffers) != {buffer.role for buffer in layout.buffers}:
            raise ValueError(
                f"Cold-page layer {layout.layer_id} roles do not match its KVCM layout"
            )
        rows = layout.num_kv_heads * layout.tokens_per_page
        for buffer in layout.buffers:
            hot = hot_buffers[buffer.role]
            raw_base = int(hot.raw_base)
            raw_slot_bytes = int(hot.raw_slot_bytes)
            raw_bytes = int(hot.raw_bytes)
            if raw_base <= 0 or not 0 < raw_bytes <= raw_slot_bytes:
                raise ValueError("Cold-page hot buffer has invalid address or size")
            if buffer.quantized_range_elements:
                if raw_bytes != rows * layout.raw_row_stride_elements * element_bytes:
                    raise ValueError(f"Hot buffer size does not match {self._FORMAT_NAME} geometry")
                if raw_base % 16 or raw_slot_bytes % 16:
                    raise ValueError(
                        f"{self._FORMAT_NAME} hot address and Slot stride must be 16-byte aligned"
                    )
            yield buffer, raw_base, raw_slot_bytes, raw_bytes

    def _calculate_quantized_range(
        self,
        row_elements: int,
        *,
        skip_rope: bool,
        rope: tuple[int, int] | None = None,
        key_only: bool = False,
        buffer_name: str,
    ) -> tuple[int, int]:
        """Return (start, count) of the numbers of each K or V vector that get quantized."""

        if not skip_rope:
            return 0, row_elements
        if rope is None:
            text_config = self.pretrained_config.get_text_config()
            rope_parameters = getattr(text_config, "rope_parameters", None) or {}
            if not isinstance(rope_parameters, dict):
                raise ValueError(f"{buffer_name}: rope_parameters must be a mapping")
            if any(isinstance(value, dict) for value in rope_parameters.values()):
                raise NotImplementedError(
                    f"{buffer_name}: layer-specific rope_parameters require an explicit "
                    "cold-page RoPE layout"
                )
            # rotary_emb_base and rope_theta are rotation frequencies, never widths.
            rope_dim = None
            for width_field in ("rotary_dim", "qk_rope_head_dim"):
                width = rope_parameters.get(width_field, getattr(text_config, width_field, None))
                if width is not None:
                    if type(width) is not int:
                        raise ValueError(f"{buffer_name}: {width_field} must be an integer width")
                    rope_dim = width
                    break
            if rope_dim is None:
                rotary_factor = 1.0
                for factor_field in ("rotary_pct", "partial_rotary_factor"):
                    factor = rope_parameters.get(
                        factor_field, getattr(text_config, factor_field, None)
                    )
                    if factor is not None:
                        if type(factor) not in (int, float) or not math.isfinite(factor):
                            raise ValueError(
                                f"{buffer_name}: {factor_field} must be a finite rotary fraction"
                            )
                        rotary_factor = factor
                        break
                rope_dim = int(row_elements * rotary_factor)
            if key_only:  # MLA latent vector: kv_lora_rank NoPE numbers, then the RoPE numbers.
                kv_lora_rank = getattr(text_config, "kv_lora_rank", None)
                if not isinstance(kv_lora_rank, int) or kv_lora_rank + rope_dim != row_elements:
                    raise NotImplementedError(
                        f"{buffer_name}: head_dim {row_elements} is not kv_lora_rank + "
                        f"qk_rope_head_dim ({kv_lora_rank} + {rope_dim}) of an MLA latent vector, "
                        "so its RoPE part cannot be located; skip_rope_quantization is unsupported here"
                    )
                rope = (kv_lora_rank, rope_dim)
            else:  # GQA head: the leading numbers carry RoPE.
                rope = (0, rope_dim)
        rope_start, rope_elements = rope
        if rope_start < 0 or rope_elements < 0 or rope_start + rope_elements > row_elements:
            raise ValueError(
                f"{buffer_name}: RoPE range [{rope_start}, {rope_start + rope_elements}) lies "
                f"outside the {row_elements}-element row; check rotary_dim, qk_rope_head_dim, "
                "rotary_pct and partial_rotary_factor in the model config"
            )
        if rope_elements == 0:
            return 0, row_elements
        if rope_elements >= row_elements:
            raise ValueError(
                f"{buffer_name}: every element is position-encoded, so skip_rope_quantization would "
                "leave nothing to quantize; the K vectors of this model are entirely RoPE"
            )
        if rope_start == 0:  # RoPE leads the row (partial-rotary GQA heads).
            start, elements = rope_elements, row_elements - rope_elements
        elif rope_start + rope_elements == row_elements:  # RoPE trails the row (MLA, DeepSeek-V4).
            start, elements = 0, rope_start
        else:
            raise ValueError(
                f"{buffer_name}: RoPE elements [{rope_start}, {rope_start + rope_elements}) sit "
                "inside the row; the kernel quantizes one contiguous range per row"
            )
        alignment = self._RANGE_ALIGNMENT
        if start % alignment or elements % alignment:
            raise ValueError(
                f"{buffer_name}: the quantized range [{start}, {start + elements}) must start and "
                f"end on {alignment}-element {self._RANGE_ALIGNMENT_UNIT}"
            )
        return start, elements

    @staticmethod
    def _deepseek_v4_model_layers(
        attention_layers: Sequence["AttentionLayerConfig"], pp_layers: Sequence[int]
    ) -> tuple[dict[int, set[str]], bool, dict[int, int]]:
        """Classify DeepSeek-V4 KVCM layers by role and map them to their model layer.

        Returns the roles of every DeepSeek-V4 layer, whether a CSA cache exists, and (only then)
        the model layer each KVCM layer belongs to: every model layer starts with an SWA Page.
        """

        roles_by_layer: dict[int, set[str]] = {}
        for layer in attention_layers:
            layer_id = int(layer.layer_id)
            buffer_roles = {str(buffer.role) for buffer in layer.buffers}
            deepseek_v4_roles = {
                role for role in buffer_roles if role.startswith(_DEEPSEEK_V4_PREFIX)
            }
            if deepseek_v4_roles:
                if deepseek_v4_roles != buffer_roles or not buffer_roles <= _DEEPSEEK_V4_ROLES:
                    raise NotImplementedError(
                        f"Unsupported DeepSeek-V4 cold-page roles: {sorted(buffer_roles)}"
                    )
                roles_by_layer[layer_id] = buffer_roles

        has_csa_cache = any(roles == _DEEPSEEK_V4_CSA_ROLES for roles in roles_by_layer.values())
        model_layers: dict[int, int] = {}
        if has_csa_cache:
            model_layer = None
            num_model_layers = 0
            for layer in attention_layers:
                layer_id = int(layer.layer_id)
                roles = roles_by_layer.get(layer_id)
                if roles is None:
                    continue
                if _DEEPSEEK_V4_SWA in roles:
                    if num_model_layers == len(pp_layers):
                        raise ValueError(
                            "DeepSeek-V4 KVCM layout has more model-layer anchors than pp_layers"
                        )
                    model_layer = int(pp_layers[num_model_layers])
                    num_model_layers += 1
                elif model_layer is None:
                    raise ValueError(
                        "DeepSeek-V4 KVCM layout must begin each model layer with an SWA Page"
                    )
                model_layers[layer_id] = model_layer
            if num_model_layers != len(pp_layers):
                raise ValueError(
                    "DeepSeek-V4 KVCM layout and pp_layers have different model-layer counts"
                )
        return roles_by_layer, has_csa_cache, model_layers

    def _deepseek_v4_csa_tokens_per_page(
        self, cache_config: object, layer: "AttentionLayerConfig", *, runtime_type: int
    ) -> int:
        """Validate a DeepSeek-V4 CSA Page and return its number of compressed rows."""

        tokens_per_page = int(cache_config.tokens_per_block)
        if tokens_per_page % 4 != 0:
            raise ValueError("DeepSeek-V4 CSA Page geometry must divide tokens_per_block by 4")
        tokens_per_page //= 4

        raw_bytes = tokens_per_page * _DEEPSEEK_V4_ROW_STRIDE * _ELEMENT_BYTES[runtime_type]
        configured_bytes = next(
            int(buffer.size)
            for buffer in layer.buffers
            if str(buffer.role) == _DEEPSEEK_V4_COMPRESS
        )
        footer_bytes = tokens_per_page * _DEEPSEEK_V4_FOOTER_SCALE_ROW_BYTES
        if _RUNTIME_DTYPES[runtime_type] == DataType.FP8 and configured_bytes == footer_bytes:
            raise NotImplementedError(
                f"{self._FORMAT_NAME} cold-page compression does not support DeepSeek-V4 "
                "fp8_ds_mla footer-scale Pages"
            )
        if configured_bytes != raw_bytes:
            raise ValueError(
                f"DeepSeek-V4 {_DEEPSEEK_V4_COMPRESS} buffer has "
                f"{configured_bytes} bytes; expected {raw_bytes} for an ordinary runtime Page"
            )
        return tokens_per_page

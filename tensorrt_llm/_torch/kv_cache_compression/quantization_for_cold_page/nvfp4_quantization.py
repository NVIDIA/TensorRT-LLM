# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""NVFP4 cold-page layout, scales, metadata, and kernel dispatch."""

import json
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Sequence

import torch

from tensorrt_llm.math_utils import pad_up
from tensorrt_llm.quantization.modelopt_config import (
    is_modelopt_quant_config,
    read_modelopt_quant_config,
)

from ...pyexecutor.resource_manager import DataType
from ..buffers import KVCCBuffers
from .quantization_for_cold_page import (
    _DEEPSEEK_V4_COMPRESS,
    _DEEPSEEK_V4_CSA_ROLES,
    _DEEPSEEK_V4_HCA_ROLES,
    _DEEPSEEK_V4_NOPE_DIM,
    _DEEPSEEK_V4_ROW_STRIDE,
    _RUNTIME_TYPES,
    ColdPageQuantizationCompression,
    _ColdPageBufferLayout,
    _ColdPageCodecState,
    _ColdPageLayerLayout,
)

if TYPE_CHECKING:
    from transformers import PretrainedConfig

    from tensorrt_llm.llmapi.llm_args import ColdPageQuantizationCompressionConfig
    from tensorrt_llm.runtime.kv_cache_manager_v2 import AttentionLayerConfig

_ScalePair = tuple[float, float]
_LayerScales = dict[str, _ScalePair]

_IDENTITY_NVFP4_SCALE: _ScalePair = (1.0, 1.0)
_MODEL_OPT_LANGUAGE_KV_SCALE_KEY = re.compile(
    r"^model(?:\.language_model)?\.layers\.(?P<layer_id>\d+)\.self_attn\."
    r"(?P<kind>[kv])_proj\.(?P=kind)_scale$"
)
#: Version of the encoded page layout this codec writes, its
#: `cold_page_format_version`. Bump it with any change that makes a page encoded
#: before it decode differently, so a store that outlives a server never mixes
#: the two.
_COLD_PAGE_FORMAT_VERSION = 1
_COLD_PAGE_ALIGNMENT = 16
_ELEMENTS_PER_BYTE = 2
_ELEMENTS_PER_SCALE = 16
_ELEMENTS_PER_HALF_GROUP = 8
_MAX_HALF_GROUPS_PER_TILE = 2048
_MAX_BUFFERS_PER_LAUNCH = 256
_WIDE_FIELDS = 6
_INTEGER_FIELDS = 7
_SCALE_FIELDS = 4
_NVFP4_TRANSFORM = 0
_LOSSLESS_TRANSFORM = 1
_NVFP4_RESIDUAL_TRANSFORM = 2


@dataclass(frozen=True)
class _Nvfp4Scales:
    nvfp4_orig_quant: float
    nvfp4_quant_orig: float
    fp8_orig_quant: float = 1.0
    fp8_quant_orig: float = 1.0


@dataclass(frozen=True)
class _Nvfp4BufferLayout(_ColdPageBufferLayout):
    """A hot buffer with NVFP4 scales; a buffer without scales is stored unchanged."""

    scales: _Nvfp4Scales | None = None
    rope_residual_elements: int = 0


@dataclass(frozen=True)
class _Nvfp4ColdPageMetadata:
    """Python-owned launch metadata for one KVCM lifecycle."""

    wide: torch.Tensor
    integers: torch.Tensor
    scales: torch.Tensor
    num_buffers: int
    max_half_groups_per_tile: int
    cold_page_bytes: int


def _load_modelopt_nvfp4_scales(
    checkpoint_path: str | None,
) -> dict[int, _LayerScales]:
    """Load optional ModelOpt NVFP4 K/V global scales by model layer."""

    if checkpoint_path is None or os.environ.get("TRTLLM_LOAD_KV_SCALES", "1") != "1":
        return {}

    checkpoint_dir = Path(checkpoint_path)
    weight_files = sorted(checkpoint_dir.glob("*.safetensors"))
    ordinary_files = [path for path in weight_files if "consolidated" not in path.name]
    weight_files = ordinary_files or weight_files
    if not weight_files:
        raise FileNotFoundError(
            f"No safetensors files in ModelOpt scale checkpoint {checkpoint_dir}"
        )

    metadata_path = checkpoint_dir / "hf_quant_config.json"
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text())
    else:
        config_path = checkpoint_dir / "config.json"
        metadata = (
            json.loads(config_path.read_text()).get("quantization_config")
            if config_path.exists()
            else None
        )
    if not is_modelopt_quant_config(metadata):
        return {}
    if read_modelopt_quant_config(metadata).get("kv_cache_quant_algo") != "NVFP4":
        return {}

    from safetensors import safe_open

    values: dict[int, dict[str, list[float]]] = {}
    for file_path in weight_files:
        with safe_open(str(file_path), framework="pt", device="cpu") as checkpoint:
            for tensor_name in checkpoint.keys():
                match = _MODEL_OPT_LANGUAGE_KV_SCALE_KEY.fullmatch(tensor_name)
                if match is None:
                    continue
                value = float(checkpoint.get_tensor(tensor_name).reshape([]).item())
                if not math.isfinite(value) or value <= 0.0:
                    raise ValueError(
                        f"ModelOpt KV scale {file_path}:{tensor_name} must be finite and positive"
                    )
                layer_values = values.setdefault(int(match.group("layer_id")), {"k": [], "v": []})
                layer_values[match.group("kind")].append(value)

    result: dict[int, _LayerScales] = {}
    for layer_id, layer_values in values.items():
        stored: _LayerScales = {}
        for role in ("k", "v"):
            if not layer_values[role]:
                continue
            quant_orig = max(layer_values[role])
            stored_scales = torch.tensor(
                (1.0 / quant_orig, quant_orig), dtype=torch.float32, device="cpu"
            ).tolist()
            if any(not math.isfinite(value) or value <= 0.0 for value in stored_scales):
                raise ValueError(
                    f"ModelOpt {role.upper()} scale for layer {layer_id} "
                    "is not representable as float32"
                )
            stored[role] = (stored_scales[0], stored_scales[1])
        result[layer_id] = stored
    return result


class Nvfp4ColdPageQuantizationCompression(ColdPageQuantizationCompression):
    """NVFP4 layout, calibration metadata, and CUDA dispatch."""

    _FORMAT_NAME = "NVFP4"
    _RANGE_ALIGNMENT = _ELEMENTS_PER_SCALE
    _RANGE_ALIGNMENT_UNIT = "NVFP4 scale groups"
    cold_page_format_version = _COLD_PAGE_FORMAT_VERSION

    def __init__(
        self,
        config: "ColdPageQuantizationCompressionConfig",
        *,
        pretrained_config: "PretrainedConfig",
    ) -> None:
        super().__init__(config, pretrained_config=pretrained_config)
        self._model_scales = _load_modelopt_nvfp4_scales(config.scale_checkpoint_path)
        self._nvfp4_residual_dim = config.nvfp4_residual_dim

    def cold_page_fingerprint_settings(self) -> dict:
        """The config, adjusted to what the encoded bytes actually depend on.

        The scales are the loaded values rather than the checkpoint path: the
        same path can hold different calibrations, and `TRTLLM_LOAD_KV_SCALES`
        or a non-NVFP4 checkpoint leaves them unloaded. Every rank loads the
        whole model's scales, so the result is the same on each. Settings a
        model ignores are left out, so servers writing the same bytes share
        pages: `nvfp4_residual_dim` shapes only the DeepSeek-V4 layout.
        """
        settings = super().cold_page_fingerprint_settings()
        settings.pop("scale_checkpoint_path", None)
        if settings["model_type"] != "deepseek_v4":
            settings.pop("nvfp4_residual_dim", None)
        settings.update(
            kv_scales=[
                [layer_id, role, list(pair)]
                for layer_id, layer_scales in sorted(self._model_scales.items())
                for role, pair in sorted(layer_scales.items())
            ],
        )
        return settings

    def _build_deepseek_v4_layer_layouts(
        self,
        cache_config: object,
        *,
        attention_layers: Sequence["AttentionLayerConfig"],
        pp_layers: Sequence[int],
        runtime_type: int,
        is_draft: bool,
        skip_rope: bool,
    ) -> dict[int, _ColdPageLayerLayout | None]:
        """Build layouts for DeepSeek-V4 lifecycles; None selects lossless fallback."""

        roles_by_layer, has_csa_cache, model_layers = self._deepseek_v4_model_layers(
            attention_layers, pp_layers
        )
        layouts: dict[int, _ColdPageLayerLayout | None] = {}
        for layer in attention_layers:
            layer_id = int(layer.layer_id)
            buffer_roles = roles_by_layer.get(layer_id)
            if buffer_roles is None:
                continue
            if buffer_roles != _DEEPSEEK_V4_CSA_ROLES:
                layout = None
                if has_csa_cache and buffer_roles == _DEEPSEEK_V4_HCA_ROLES:
                    layout = _ColdPageLayerLayout(
                        layer_id=layer_id,
                        num_kv_heads=0,
                        tokens_per_page=0,
                        raw_row_stride_elements=0,
                        buffers=tuple(
                            _Nvfp4BufferLayout(role=str(buffer.role)) for buffer in layer.buffers
                        ),
                    )
                layouts[layer_id] = layout
                continue

            tokens_per_page = self._deepseek_v4_csa_tokens_per_page(
                cache_config, layer, runtime_type=runtime_type
            )

            scale = _IDENTITY_NVFP4_SCALE
            if not is_draft:
                model_scales = self._model_scales.get(model_layers[layer_id])
                if model_scales:
                    if "k" not in model_scales:
                        raise ValueError(
                            "DeepSeek-V4 NVFP4 cold pages require a K scale when "
                            "model-layer scale metadata is present"
                        )
                    scale = model_scales["k"]

            # A compressed row is 448 NoPE elements followed by 64 RoPE elements.
            range_start, range_elements = self._calculate_quantized_range(
                _DEEPSEEK_V4_ROW_STRIDE,
                skip_rope=skip_rope,
                rope=(_DEEPSEEK_V4_NOPE_DIM, _DEEPSEEK_V4_ROW_STRIDE - _DEEPSEEK_V4_NOPE_DIM),
                buffer_name=f"cold-page layer {layer_id} {_DEEPSEEK_V4_COMPRESS}",
            )
            layouts[layer_id] = _ColdPageLayerLayout(
                layer_id=layer_id,
                num_kv_heads=1,
                tokens_per_page=tokens_per_page,
                raw_row_stride_elements=_DEEPSEEK_V4_ROW_STRIDE,
                buffers=tuple(
                    _Nvfp4BufferLayout(
                        role=str(buffer.role),
                        scales=_Nvfp4Scales(*scale),
                        quantized_range_start=range_start,
                        quantized_range_elements=range_elements,
                        rope_residual_elements=(
                            self._nvfp4_residual_dim if not skip_rope and not is_draft else 0
                        ),
                    )
                    if str(buffer.role) == _DEEPSEEK_V4_COMPRESS
                    else _Nvfp4BufferLayout(role=str(buffer.role))
                    for buffer in layer.buffers
                ),
            )

        return layouts

    def build_codec_state(
        self,
        cache_config: object,
        *,
        runtime_dtype: DataType,
        pp_layers: Sequence[int],
        num_kv_heads_per_layer: Sequence[int],
        head_dim_per_layer: Sequence[int],
        is_draft: bool = False,
    ) -> _ColdPageCodecState:
        from tensorrt_llm.runtime.kv_cache_manager_v2 import AttentionLayerConfig

        runtime_type = _RUNTIME_TYPES.get(runtime_dtype)
        attention_layers = [
            layer for layer in cache_config.layers if isinstance(layer, AttentionLayerConfig)
        ]
        if attention_layers and runtime_type is None:
            raise RuntimeError(
                "NVFP4 cold-page compression supports FP16, BF16, or FP8 "
                f"Attention KV, not {runtime_dtype}"
            )

        skip_rope = self._skip_rope(is_draft)

        deepseek_v4_layouts = {}
        if self.pretrained_config.model_type == "deepseek_v4":
            deepseek_v4_layouts = self._build_deepseek_v4_layer_layouts(
                cache_config,
                attention_layers=attention_layers,
                pp_layers=pp_layers,
                runtime_type=runtime_type if runtime_type is not None else 0,
                is_draft=is_draft,
                skip_rope=skip_rope,
            )

        layer_layouts = []
        for layer in attention_layers:
            layer_id = int(layer.layer_id)
            if layer_id in deepseek_v4_layouts:
                layout = deepseek_v4_layouts[layer_id]
                if layout is not None:
                    layer_layouts.append(layout)
                continue

            buffer_roles = {str(buffer.role) for buffer in layer.buffers}
            if "key" not in buffer_roles:
                raise NotImplementedError(
                    "NVFP4 cold-page compression requires an Attention key buffer"
                )

            compressed_roles = ("key", "value") if "value" in buffer_roles else ("key",)
            model_scales = None if is_draft else self._model_scales.get(int(pp_layers[layer_id]))
            if model_scales and set(model_scales) != {"k", "v"}:
                raise ValueError(
                    f"ModelOpt KV scales for layer {pp_layers[layer_id]} must contain both K and V"
                )
            if len(compressed_roles) == 2 and model_scales:
                scales = tuple(model_scales[role] for role in ("k", "v"))
            else:
                scales = (_IDENTITY_NVFP4_SCALE,) * len(compressed_roles)

            num_kv_heads = int(num_kv_heads_per_layer[layer_id])
            tokens_per_page = int(cache_config.tokens_per_block)
            head_dim = int(head_dim_per_layer[layer_id])
            if head_dim <= 0 or head_dim % _ELEMENTS_PER_SCALE != 0:
                raise ValueError(
                    f"NVFP4 cold pages require head_dim divisible by 16, got {head_dim}"
                )
            key_range = self._calculate_quantized_range(
                head_dim,
                skip_rope=skip_rope,
                key_only=compressed_roles == ("key",),
                buffer_name=f"cold-page layer {layer_id} key",
            )
            buffer_layouts = [
                _Nvfp4BufferLayout(
                    role=role,
                    scales=_Nvfp4Scales(*scales[index]),
                    quantized_range_start=key_range[0] if role == "key" else 0,
                    quantized_range_elements=key_range[1] if role == "key" else head_dim,
                )
                for index, role in enumerate(compressed_roles)
            ]
            for buffer in layer.buffers:
                role = str(buffer.role)
                if role not in compressed_roles:
                    buffer_layouts.append(_Nvfp4BufferLayout(role=role))

            layer_layouts.append(
                _ColdPageLayerLayout(
                    layer_id=layer_id,
                    num_kv_heads=num_kv_heads,
                    tokens_per_page=tokens_per_page,
                    raw_row_stride_elements=head_dim,
                    buffers=tuple(buffer_layouts),
                )
            )

        layouts_by_layer = {layout.layer_id: layout for layout in layer_layouts}
        return _ColdPageCodecState(
            layer_layouts=layouts_by_layer,
            layer_ids=tuple(sorted(layouts_by_layer)),
            runtime_type=runtime_type if runtime_type is not None else 0,
        )

    def build_lifecycle_metadata(
        self, buffers: KVCCBuffers, codec_state: _ColdPageCodecState, lifecycles: Sequence[object]
    ) -> tuple[_Nvfp4ColdPageMetadata, ...]:
        # Each native launch takes three fixed-size tables with zero padding.
        shape = (len(lifecycles), _MAX_BUFFERS_PER_LAUNCH)
        buffers.reserve("wide", (*shape, _WIDE_FIELDS), torch.int64, host=True)
        buffers.reserve("integers", (*shape, _INTEGER_FIELDS), host=True)
        buffers.reserve("scales", (*shape, _SCALE_FIELDS), torch.float32, host=True)
        buffers.allocate()
        element_bytes = 1 if codec_state.runtime_type == 2 else 2
        metadata = []
        for lifecycle, wide, integers, scales in zip(
            lifecycles, buffers["wide"], buffers["integers"], buffers["scales"], strict=True
        ):
            layers = lifecycle.layers
            num_buffers = sum(map(len, layers.values()))
            if not 0 < num_buffers <= _MAX_BUFFERS_PER_LAUNCH:
                raise ValueError(
                    f"NVFP4 cold-page lifecycle has {num_buffers} buffers; "
                    f"the maximum is {_MAX_BUFFERS_PER_LAUNCH}"
                )
            wide_rows, integer_rows, scale_rows = wide.numpy(), integers.numpy(), scales.numpy()
            row = 0
            cold_page_bytes = 0
            max_half_groups_per_tile = 0

            for layer_id, hot_buffers in layers.items():
                layout = codec_state.layer_layouts[int(layer_id)]
                layer_buffers: tuple[_Nvfp4BufferLayout, ...] = layout.buffers
                if set(hot_buffers) != {buffer.role for buffer in layer_buffers}:
                    raise ValueError(
                        f"Cold-page layer {layer_id} roles do not match its KVCM layout"
                    )
                rows = layout.num_kv_heads * layout.tokens_per_page
                stride = layout.raw_row_stride_elements
                expected_raw_bytes = rows * stride * element_bytes

                # Cold layer: [NVFP4 data per compressed buffer][scales then copied bytes
                # per compressed buffer][buffers copied whole][16-byte padding].
                compressed = [buffer for buffer in layer_buffers if buffer.scales is not None]
                packed_bytes = {
                    buffer.role: rows
                    * (buffer.quantized_range_elements + buffer.rope_residual_elements)
                    // _ELEMENTS_PER_BYTE
                    for buffer in compressed
                }
                scale_and_lossless_bytes = {
                    buffer.role: rows
                    * (buffer.quantized_range_elements + buffer.rope_residual_elements)
                    // _ELEMENTS_PER_SCALE
                    + rows * (stride - buffer.quantized_range_elements) * element_bytes
                    for buffer in compressed
                }
                data_cursor = cold_page_bytes
                scale_cursor = data_cursor + sum(packed_bytes.values())
                cursor = scale_cursor + sum(scale_and_lossless_bytes.values())

                for buffer in layer_buffers:
                    is_compressed = buffer.scales is not None
                    hot = hot_buffers[buffer.role]
                    raw_base = int(hot.raw_base)
                    raw_slot_bytes = int(hot.raw_slot_bytes)
                    raw_bytes = int(hot.raw_bytes)
                    if raw_base <= 0 or raw_bytes <= 0 or raw_bytes > raw_slot_bytes:
                        raise ValueError("Cold-page hot buffer has invalid address or size")

                    if is_compressed:
                        data_offset, scale_offset = data_cursor, scale_cursor
                        data_cursor += packed_bytes[buffer.role]
                        scale_cursor += scale_and_lossless_bytes[buffer.role]
                        if raw_bytes != expected_raw_bytes:
                            raise ValueError("Hot buffer size does not match NVFP4 geometry")
                        if raw_base % 16 or raw_slot_bytes % 16:
                            raise ValueError(
                                "NVFP4 hot address and Slot stride must be 16-byte aligned"
                            )
                        half_groups = (
                            rows * buffer.quantized_range_elements // _ELEMENTS_PER_HALF_GROUP
                        )
                        max_half_groups_per_tile = max(
                            max_half_groups_per_tile,
                            min(half_groups, _MAX_HALF_GROUPS_PER_TILE),
                        )
                    else:
                        data_offset = cursor
                        scale_offset = 0
                        cursor += raw_bytes

                    transform = _NVFP4_TRANSFORM if is_compressed else _LOSSLESS_TRANSFORM
                    if buffer.rope_residual_elements:
                        transform = _NVFP4_RESIDUAL_TRANSFORM

                    wide_rows[row] = (
                        raw_base,
                        raw_slot_bytes,
                        raw_bytes,
                        data_offset,
                        scale_offset,
                        0,
                    )
                    integer_rows[row] = (
                        0,
                        transform,
                        layout.num_kv_heads if is_compressed else 0,
                        layout.tokens_per_page if is_compressed else 0,
                        buffer.quantized_range_elements if is_compressed else 0,
                        stride if is_compressed else 0,
                        buffer.quantized_range_start if is_compressed else 0,
                    )
                    scale = buffer.scales or _Nvfp4Scales(1.0, 1.0)
                    scale_rows[row] = (
                        scale.nvfp4_orig_quant,
                        scale.nvfp4_quant_orig,
                        scale.fp8_orig_quant,
                        scale.fp8_quant_orig,
                    )
                    row += 1
                cold_page_bytes = pad_up(cursor, _COLD_PAGE_ALIGNMENT)
                wide_rows[row - 1, 5] = cursor
                integer_rows[row - 1, 0] = cold_page_bytes - cursor

            for table in (wide_rows, integer_rows, scale_rows):
                table[num_buffers:] = 0
            metadata.append(
                _Nvfp4ColdPageMetadata(
                    wide, integers, scales, num_buffers, max_half_groups_per_tile, cold_page_bytes
                )
            )
        return tuple(metadata)

    def encode_cold_pages(
        self,
        codec_state: _ColdPageCodecState,
        lifecycle_index: int,
        cold_base: int,
        page_indices: int,
        num_pages: int,
        stream: int,
    ) -> None:
        from tensorrt_llm.bindings.internal import kv_cache_compression as native

        metadata = codec_state.lifecycle_metadata[lifecycle_index]
        native.nvfp4_cold_page_encode(
            page_indices,
            num_pages,
            metadata.wide.data_ptr(),
            metadata.integers.data_ptr(),
            metadata.scales.data_ptr(),
            metadata.num_buffers,
            metadata.max_half_groups_per_tile,
            metadata.cold_page_bytes,
            codec_state.runtime_type,
            cold_base,
            stream,
        )

    def decode_cold_pages(
        self,
        codec_state: _ColdPageCodecState,
        lifecycle_index: int,
        cold_base: int,
        page_indices: int,
        num_pages: int,
        stream: int,
    ) -> None:
        from tensorrt_llm.bindings.internal import kv_cache_compression as native

        metadata = codec_state.lifecycle_metadata[lifecycle_index]
        native.nvfp4_cold_page_decode(
            page_indices,
            num_pages,
            metadata.wide.data_ptr(),
            metadata.integers.data_ptr(),
            metadata.scales.data_ptr(),
            metadata.num_buffers,
            metadata.max_half_groups_per_tile,
            metadata.cold_page_bytes,
            codec_state.runtime_type,
            cold_base,
            stream,
        )

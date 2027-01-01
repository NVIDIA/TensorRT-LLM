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
"""CPU unit tests for Mistral 5 Flash multimodal, serving, and disagg contracts."""

from __future__ import annotations

import base64
import importlib.util
import json
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from torch import nn

from tensorrt_llm._torch.configs.mistral_5_flash import (
    Mistral5FlashConfig,
    Mistral5FlashVisionConfig,
)
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.input_processor import (
    Mistral5FlashInputProcessor,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.multimodal import (
    Mistral5FlashMultimodalModel,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.vision import (
    Mistral5FlashVisionFrontend,
    extract_vision_weights,
)
from tensorrt_llm._torch.models.modeling_mistral import _MISTRAL_IMAGE_PARTITIONS
from tensorrt_llm.inputs.multimodal import (
    MULTIMODAL_ENCODER_ITEM_METADATA_KEY,
    MultimodalInput,
    MultimodalInputLayout,
    MultimodalItemMetadata,
    MultimodalParams,
    MultimodalRuntimeData,
)
from tensorrt_llm.llmapi.llm_args import MultimodalConfig
from tensorrt_llm.llmapi.reasoning.registry import (
    MODEL_TYPE_TO_REASONING_PARSER,
    ReasoningParserFactory,
    resolve_auto_reasoning_parser,
)
from tensorrt_llm.sampling_params import GuidedDecodingParams
from tensorrt_llm.serve.extensions.mistral_large_4 import MistralLarge4ServingExtension
from tensorrt_llm.serve.openai_protocol.chat import (
    ChatCompletionNamedToolChoiceParam,
    ChatCompletionRequest,
    ChatCompletionToolsParam,
)
from tensorrt_llm.serve.parsers.tool.tool_parser_factory import (
    MODEL_TYPE_TO_TOOL_PARSER,
    ToolParserFactory,
    resolve_auto_tool_parser,
)
from tensorrt_llm.serve.serving_extensions import get_serving_extension, required_tool_choice_mode

_REPO_ROOT = Path(__file__).resolve().parents[6]


def _make_tiny_vision_config(
    *,
    hidden_size: int = 32,
    intermediate_size: int = 48,
    num_hidden_layers: int = 2,
    num_attention_heads: int = 4,
    patch_size: int = 4,
    spatial_merge_size: int = 2,
    image_size: int = 32,
) -> Mistral5FlashVisionConfig:
    return Mistral5FlashVisionConfig(
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=num_attention_heads,
        patch_size=patch_size,
        spatial_merge_size=spatial_merge_size,
        image_size=image_size,
        image_token_id=10,
        image_break_token_id=12,
        image_end_token_id=13,
    )


def _make_tiny_vision_weights(
    vision_cfg: Mistral5FlashVisionConfig,
    *,
    llm_hidden: int = 24,
    seed: int = 42,
) -> dict[str, torch.Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    h = vision_cfg.hidden_size
    inter = vision_cfg.intermediate_size
    p = vision_cfg.patch_size
    m = vision_cfg.spatial_merge_size
    c = vision_cfg.num_channels

    def _randn(*shape: int) -> torch.Tensor:
        return torch.randn(shape, generator=gen, dtype=torch.float32) * 0.05

    weights: dict[str, torch.Tensor] = {
        "vision_encoder.patch_conv.weight": _randn(h, c, p, p),
        "vision_encoder.ln_pre.weight": torch.ones(h, dtype=torch.float32),
        "pre_mm_projector_norm.weight": torch.ones(h, dtype=torch.float32),
        "patch_merger.merging_layer.weight": _randn(h, h * m * m),
        "vision_language_adapter.w_in.weight": _randn(llm_hidden, h),
        "vision_language_adapter.w_out.weight": _randn(llm_hidden, llm_hidden),
    }
    for layer_idx in range(vision_cfg.num_hidden_layers):
        prefix = f"vision_encoder.transformer.layers.{layer_idx}."
        weights.update(
            {
                f"{prefix}attention_norm.weight": torch.ones(h, dtype=torch.float32),
                f"{prefix}attention.wq.weight": _randn(h, h),
                f"{prefix}attention.wk.weight": _randn(h, h),
                f"{prefix}attention.wv.weight": _randn(h, h),
                f"{prefix}attention.wo.weight": _randn(h, h),
                f"{prefix}ffn_norm.weight": torch.ones(h, dtype=torch.float32),
                f"{prefix}feed_forward.w1.weight": _randn(inter, h),
                f"{prefix}feed_forward.w2.weight": _randn(h, inter),
                f"{prefix}feed_forward.w3.weight": _randn(inter, h),
            }
        )
    return weights


def _build_frontend(
    vision_cfg: Mistral5FlashVisionConfig,
    *,
    llm_hidden: int = 24,
    dtype: torch.dtype = torch.float32,
) -> Mistral5FlashVisionFrontend:
    frontend = Mistral5FlashVisionFrontend(vision_cfg, dtype=dtype)
    raw_weights = _make_tiny_vision_weights(vision_cfg, llm_hidden=llm_hidden)
    frontend.w = extract_vision_weights(
        raw_weights,
        num_layers=vision_cfg.num_hidden_layers,
        device=torch.device("cpu"),
        dtype=dtype,
    )
    return frontend


class _StubDecoder(nn.Module):
    """Minimal CPU decoder stub capturing fused embeddings for composite tests."""

    def __init__(self, model_config: ModelConfig) -> None:
        super().__init__()
        self.model_config = model_config
        self.config = model_config.pretrained_config
        hidden = int(self.config.hidden_size)
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(64, hidden)
        self.lm_head = self.model.embed_tokens
        self.calls: list[tuple[torch.Tensor | None, torch.Tensor | None, dict[str, Any]]] = []

    @classmethod
    def requires_kv_cache_manager_v2(cls, pretrained_config: Any = None) -> bool:
        del pretrained_config
        return True

    def forward(
        self,
        attn_metadata: Any,
        input_ids: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        del attn_metadata, position_ids
        self.calls.append((input_ids, inputs_embeds, kwargs))
        return inputs_embeds if inputs_embeds is not None else self.model.embed_tokens(input_ids)


class _StubMultimodalModel(Mistral5FlashMultimodalModel):
    llm_class = _StubDecoder


def _make_stub_composite(
    *,
    vision_cfg: Mistral5FlashVisionConfig | None = None,
    llm_hidden: int = 24,
    disable_mm_encoder: bool = False,
    dtype: torch.dtype = torch.float32,
) -> tuple[_StubMultimodalModel, Mistral5FlashVisionConfig]:
    vcfg = vision_cfg or _make_tiny_vision_config()
    cfg = Mistral5FlashConfig(
        vocab_size=64,
        hidden_size=llm_hidden,
        intermediate_size=48,
        hybrid_layer_pattern="M-*E",
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=8,
        vision_config=vcfg,
        torch_dtype=dtype,
    )
    model_cfg = ModelConfig(
        pretrained_config=cfg,
        disable_mm_encoder=disable_mm_encoder,
        multimodal_config=MultimodalConfig(encoder_cache_max_bytes=1024 * 1024),
    )
    model = _StubMultimodalModel(model_cfg)
    if not disable_mm_encoder:
        raw_weights = _make_tiny_vision_weights(vcfg, llm_hidden=llm_hidden)
        model.mm_encoders["vision"].w = extract_vision_weights(
            raw_weights,
            num_layers=vcfg.num_hidden_layers,
            device=torch.device("cpu"),
            dtype=dtype,
        )
    return model, vcfg


def _make_bare_input_processor(
    *,
    hidden_size: int = 24,
    vocab_tokens: dict[str, list[int]] | None = None,
) -> Mistral5FlashInputProcessor:
    """Create a ``Mistral5FlashInputProcessor`` without reading checkpoint files on disk."""
    vcfg = _make_tiny_vision_config()
    cfg = Mistral5FlashConfig(
        vocab_size=64,
        hidden_size=hidden_size,
        intermediate_size=48,
        hybrid_layer_pattern="M-*E",
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=8,
        vision_config=vcfg,
        torch_dtype=torch.float32,
    )
    token_map = vocab_tokens or {"hello ": [1, 2], " world": [3, 4], " and ": [5]}

    class _FakeTokenizer:
        def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
            base = token_map.get(text, [20 + (sum(ord(ch) for ch in text) % 30)]) if text else []
            return ([0] + base) if add_special_tokens else list(base)

    proc = Mistral5FlashInputProcessor.__new__(Mistral5FlashInputProcessor)
    proc._config = cfg
    proc._dtype = torch.float32
    proc._model_path = ""
    proc._tokenizer = _FakeTokenizer()
    proc._processor = None
    return proc


def _load_disagg_module():
    path = (
        _REPO_ROOT
        / "tests/integration/defs/accuracy/modeling_v2/mistral_5_flash/test_mistral_5_flash_disaggregated.py"
    )
    name = "_mistral_5_flash_disagg_test_module"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# P0-4 & P1-2: Vision Frontend, Packed Multi-Image Parity, and Encoder Cache
# ---------------------------------------------------------------------------


@pytest.mark.cpu_only
def test_vision_frontend_feature_flags() -> None:
    """Check encoder cache, device-path prefetch, and disabled P0 flags on the tower."""
    assert Mistral5FlashVisionFrontend.supports_encoder_cache is True
    assert Mistral5FlashVisionFrontend.supports_mm_encoder_item_scheduling is False
    assert Mistral5FlashVisionFrontend.supports_vision_gpu_normalize is False
    assert Mistral5FlashVisionFrontend.supported_encoder_attention_backends == frozenset()
    assert Mistral5FlashVisionFrontend.multimodal_data_device_paths == (
        "image.pixel_values",
        "multimodal_embedding",
    )


@pytest.mark.cpu_only
def test_vision_packed_multi_image_parity_fp32() -> None:
    """Verify packed multi-image encoding matches single-image outputs across aspect ratios."""
    vcfg = _make_tiny_vision_config()
    frontend = _build_frontend(vcfg, llm_hidden=24, dtype=torch.float32)
    gen = torch.Generator(device="cpu").manual_seed(7)
    images = [
        torch.randn(3, 8, 8, generator=gen, dtype=torch.float32),
        torch.randn(3, 8, 16, generator=gen, dtype=torch.float32),
        torch.randn(3, 16, 8, generator=gen, dtype=torch.float32),
    ]
    packed = frontend.forward(images)
    reference = torch.cat([frontend.forward([img]) for img in images], dim=0)

    assert packed.shape == (1 + 2 + 2, 24)
    max_abs_err = (packed - reference).abs().max().item()
    assert max_abs_err < 1e-5, f"FP32 packed parity error {max_abs_err:.3e} >= 1e-5"


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "shapes",
    [
        [(3, 8, 8), (3, 8, 16), (3, 16, 8)],
        [(3, 16, 16), (3, 16, 16)],
    ],
)
@pytest.mark.cpu_only
def test_vision_packed_multi_image_parity_bf16(shapes: list[tuple[int, int, int]]) -> None:
    """Verify BF16 parity for both heterogeneous-resolution and uniform-resolution batches."""
    vcfg = _make_tiny_vision_config()
    frontend = _build_frontend(vcfg, llm_hidden=24, dtype=torch.bfloat16)
    gen = torch.Generator(device="cpu").manual_seed(13)
    images = [torch.randn(shape, generator=gen, dtype=torch.bfloat16) for shape in shapes]

    packed = frontend.forward(images)
    reference = torch.cat([frontend.forward([img]) for img in images], dim=0)

    assert packed.shape == reference.shape
    max_abs_err = (packed.float() - reference.float()).abs().max().item()
    assert max_abs_err < 1e-3, f"BF16 packed parity error {max_abs_err:.3e} >= 1e-3"


@pytest.mark.cpu_only
def test_vision_mixed_sizes_dispatches_variable_length_thop_attention_without_square_mask(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify mixed-size batches use variable-length `thop_attention` on CUDA with zero O(N^2) mask."""
    from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash import vision as vision_mod

    assert not hasattr(Mistral5FlashVisionFrontend, "_build_block_diagonal_mask")

    vcfg = Mistral5FlashVisionConfig(
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=2,
        head_dim=128,
        image_size=64,
        patch_size=4,
        spatial_merge_size=2,
    )
    frontend = _build_frontend(vcfg, llm_hidden=32, dtype=torch.bfloat16)
    gen = torch.Generator(device="cpu").manual_seed(29)
    images = [
        torch.randn(3, 8, 8, generator=gen, dtype=torch.bfloat16),
        torch.randn(3, 8, 16, generator=gen, dtype=torch.bfloat16),
        torch.randn(3, 16, 8, generator=gen, dtype=torch.bfloat16),
    ]
    reference = torch.cat([frontend.forward([img]) for img in images], dim=0)

    recorded_calls: list[dict[str, object]] = []

    def _ref_thop_attention(**kwargs):
        recorded_calls.append(
            {
                "is_fused_qkv": kwargs["is_fused_qkv"],
                "update_kv_cache": kwargs["update_kv_cache"],
                "mask_type": kwargs["mask_type"],
                "kv_cache_block_offsets": kwargs["kv_cache_block_offsets"],
                "host_context_lengths": kwargs["host_context_lengths"].tolist(),
                "num_contexts": kwargs["num_contexts"],
                "num_ctx_tokens": kwargs["num_ctx_tokens"],
                "max_seq_len": kwargs["max_seq_len"],
                "head_size": kwargs["head_size"],
                "num_heads": kwargs["num_heads"],
                "num_kv_heads": kwargs["num_kv_heads"],
            }
        )
        qkv = kwargs["q"]
        out = kwargs["output"]
        heads = kwargs["num_heads"]
        hd = kwargs["head_size"]
        seg_lens = kwargs["host_context_lengths"].tolist()
        q_all, k_all, v_all = qkv.chunk(3, dim=-1)
        q_all = q_all.view(-1, heads, hd)
        k_all = k_all.view(-1, heads, hd)
        v_all = v_all.view(-1, heads, hd)
        parts = [
            torch.nn.functional.scaled_dot_product_attention(
                qi.transpose(0, 1).unsqueeze(0),
                ki.transpose(0, 1).unsqueeze(0),
                vi.transpose(0, 1).unsqueeze(0),
                is_causal=False,
            )
            .squeeze(0)
            .transpose(0, 1)
            .reshape(qi.shape[0], heads * hd)
            for qi, ki, vi in zip(
                q_all.split(seg_lens, dim=0),
                k_all.split(seg_lens, dim=0),
                v_all.split(seg_lens, dim=0),
            )
        ]
        out.copy_(torch.cat(parts, dim=0))
        return out

    monkeypatch.setattr(frontend, "_use_thop_attention", lambda _x: True)
    monkeypatch.setattr(vision_mod, "thop_attention", _ref_thop_attention)
    packed = frontend.forward(images)

    assert len(recorded_calls) == vcfg.num_hidden_layers
    for call in recorded_calls:
        assert call == {
            "is_fused_qkv": True,
            "update_kv_cache": True,
            "mask_type": 0,
            "kv_cache_block_offsets": None,
            "host_context_lengths": [4, 8, 8],
            "num_contexts": 3,
            "num_ctx_tokens": 20,
            "max_seq_len": 8,
            "head_size": 128,
            "num_heads": 2,
            "num_kv_heads": 2,
        }
    max_abs_err = (packed.float() - reference.float()).abs().max().item()
    assert max_abs_err < 1e-2, f"thop_attention packed parity error {max_abs_err:.3e} >= 1e-2"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_vision_mixed_sizes_thop_attention_parity_bf16() -> None:
    """Verify live CUDA `thop_attention` packed multi-image encoding at production head_dim=128."""
    vcfg = Mistral5FlashVisionConfig(
        hidden_size=2048,
        intermediate_size=1024,
        num_hidden_layers=2,
        num_attention_heads=16,
        head_dim=128,
        image_size=224,
        patch_size=14,
        spatial_merge_size=2,
    )
    weights = _make_tiny_vision_weights(vcfg, llm_hidden=64)
    frontend = Mistral5FlashVisionFrontend(vcfg, dtype=torch.bfloat16)
    frontend.load_weights(weights)

    gen = torch.Generator(device="cpu").manual_seed(41)
    images = [
        torch.randn(3, 56, 56, generator=gen, dtype=torch.bfloat16, device="cpu").cuda(),
        torch.randn(3, 56, 112, generator=gen, dtype=torch.bfloat16, device="cpu").cuda(),
        torch.randn(3, 112, 84, generator=gen, dtype=torch.bfloat16, device="cpu").cuda(),
    ]
    with torch.inference_mode():
        packed = frontend.forward(images)
        reference = torch.cat([frontend.forward([img]) for img in images], dim=0)

    assert packed.shape == reference.shape
    max_abs_err = (packed.float() - reference.float()).abs().max().item()
    assert max_abs_err < 5e-2, f"CUDA thop_attention parity error {max_abs_err:.3e} >= 5e-2"


@pytest.mark.cpu_only
def test_vision_prepare_image_avoids_redundant_copy() -> None:
    """Return already-staged tensors directly without allocating a duplicate copy."""
    vcfg = _make_tiny_vision_config()
    frontend = _build_frontend(vcfg, dtype=torch.float32)
    on_device = torch.randn(3, 8, 8, dtype=torch.float32)

    staged = frontend._prepare_image(on_device, torch.device("cpu"))
    assert staged is on_device

    casted = frontend._prepare_image(on_device.to(torch.bfloat16), torch.device("cpu"))
    assert casted.dtype == torch.float32


@pytest.mark.cpu_only
def test_vision_build_batched_input_crops_by_image_sizes() -> None:
    """Verify ``build_batched_input`` crops padded 4D image tensors using ``image_sizes``."""
    vcfg = _make_tiny_vision_config()
    frontend = _build_frontend(vcfg, dtype=torch.float32)
    req_a = MultimodalParams(
        multimodal_data={
            "image": {
                "pixel_values": torch.randn(2, 3, 16, 16),
                "image_sizes": [[8, 8], [8, 16]],
            }
        }
    )
    req_b = MultimodalParams(
        multimodal_data={
            "image": {
                "pixel_values": torch.randn(1, 3, 16, 16),
                "image_sizes": [[16, 8]],
            }
        }
    )
    batched = frontend.build_batched_input([req_a, req_b])
    assert [tuple(img.shape) for img in batched["images"]] == [
        (3, 8, 8),
        (3, 8, 16),
        (3, 16, 8),
    ]


@pytest.mark.cpu_only
def test_multimodal_composite_flags_and_disable_mm_encoder() -> None:
    """Check composite feature flags, ``support_mm_disagg``, and ``disable_mm_encoder``."""
    assert Mistral5FlashMultimodalModel.supports_encoder_cache is True
    assert Mistral5FlashMultimodalModel.supports_mm_encoder_item_scheduling is False
    assert Mistral5FlashMultimodalModel.supports_vision_gpu_normalize is False
    assert Mistral5FlashMultimodalModel.support_mm_disagg is True

    model, _ = _make_stub_composite(disable_mm_encoder=True)
    assert len(model.mm_encoders) == 0
    assert model.mm_encoder_groups == ()
    assert model.multimodal_data_device_paths == [
        "image.pixel_values",
        "multimodal_embedding",
    ]


@pytest.mark.cpu_only
def test_multimodal_build_encoder_input_trims_padding_for_partial_cache_hit() -> None:
    """Trim trailing spatial padding when selecting a subset of cached-miss images."""
    model, _ = _make_stub_composite()
    pixel_values = torch.randn(2, 3, 16, 16)
    param = MultimodalParams(
        multimodal_data={
            "image": {
                "pixel_values": pixel_values,
                "image_sizes": [[8, 8], [16, 16]],
            },
            MULTIMODAL_ENCODER_ITEM_METADATA_KEY: MultimodalItemMetadata(
                [("image", 0), ("image", 1)],
                encoder_token_lengths=[4, 16],
                output_embedding_lengths=[1, 4],
                input_partitions={"image": _MISTRAL_IMAGE_PARTITIONS.copy()},
            ),
        }
    )
    selected = model.build_multimodal_encoder_input(param, [0], modality="image")
    assert tuple(selected.multimodal_data["image"]["pixel_values"].shape) == (1, 3, 8, 8)
    assert selected.multimodal_data["image"]["image_sizes"] == [[8, 8]]
    torch.testing.assert_close(
        selected.multimodal_data["image"]["pixel_values"][0],
        pixel_values[0, :, :8, :8],
    )


@pytest.mark.cpu_only
def test_multimodal_encoder_cache_full_and_partial_hit() -> None:
    """Verify full-hit reordering and partial-hit encoding through the real encoder cache."""
    model, _ = _make_stub_composite(llm_hidden=24, dtype=torch.float32)
    assert model.encoder_cache_active
    cache = model._initialize_multimodal_encoder_cache(
        model.model_config.multimodal_config.encoder_cache_max_bytes
    )

    tower = model.mm_encoders["vision"]
    encoded_counts: list[int] = []
    orig_forward = tower.forward

    def _spy_forward(images=()):
        encoded_counts.append(len(images))
        return orig_forward(images=images)

    tower.forward = _spy_forward  # type: ignore[method-assign]

    gen = torch.Generator(device="cpu").manual_seed(99)
    img_a = torch.randn(3, 8, 8, generator=gen, dtype=torch.float32)
    img_b = torch.randn(3, 8, 16, generator=gen, dtype=torch.float32)
    img_c = torch.randn(3, 16, 8, generator=gen, dtype=torch.float32)
    ref_a = orig_forward([img_a])
    ref_b = orig_forward([img_b])
    ref_c = orig_forward([img_c])

    def _make_req(
        items: list[tuple[torch.Tensor, list[int], int]],
    ) -> tuple[torch.Tensor, MultimodalParams]:
        max_h = max(img.shape[1] for img, _, _ in items)
        max_w = max(img.shape[2] for img, _, _ in items)
        padded = torch.zeros(len(items), 3, max_h, max_w, dtype=torch.float32)
        sizes: list[list[int]] = []
        hashes: list[list[int]] = []
        enc_lens: list[int] = []
        out_lens: list[int] = []
        positions: list[int] = []
        tokens: list[int] = [1]
        for idx, (img, hval, out_len) in enumerate(items):
            h_img, w_img = img.shape[1], img.shape[2]
            padded[idx, :, :h_img, :w_img] = img
            sizes.append([h_img, w_img])
            hashes.append(hval)
            enc_lens.append((h_img // 4) * (w_img // 4))
            out_lens.append(out_len)
            positions.append(len(tokens))
            tokens.extend([10] * out_len)
            tokens.append(2 + idx)
        prompt = torch.tensor(tokens, dtype=torch.int32)
        param = MultimodalParams(
            multimodal_data={
                "image": {"pixel_values": padded, "image_sizes": sizes},
                "mm_processor_kwargs_hash": "mistral-5-flash-test",
                MULTIMODAL_ENCODER_ITEM_METADATA_KEY: MultimodalItemMetadata(
                    [("image", i) for i in range(len(items))],
                    encoder_token_lengths=enc_lens,
                    output_embedding_lengths=out_lens,
                    input_partitions={"image": _MISTRAL_IMAGE_PARTITIONS.copy()},
                ),
            },
            multimodal_input=MultimodalInput(
                multimodal_hashes=hashes,
                multimodal_positions=positions,
                multimodal_lengths=out_lens,
            ),
        )
        return prompt, param

    def _run(prompt: torch.Tensor, param: MultimodalParams) -> torch.Tensor:
        mask = prompt == 10
        view = replace(
            param, multimodal_runtime=MultimodalRuntimeData(0, len(prompt), mask.cumsum(0))
        )
        model(
            SimpleNamespace(num_contexts=1, num_generations=0),
            prompt,
            multimodal_params=[view],
            mm_token_indices=mask.nonzero().flatten(),
            text_token_indices=(~mask).nonzero().flatten(),
        )
        _, embeds, extra = model.llm.calls.pop()
        assert embeds is not None
        assert "raw_input_ids" in extra
        return embeds

    # 1. Cold pass encodes both images.
    prompt_ab, req_ab = _make_req([(img_a, [101], 1), (img_b, [202], 2)])
    embeds_ab = _run(prompt_ab, req_ab)
    assert encoded_counts == [2]
    torch.testing.assert_close(embeds_ab[prompt_ab == 10], torch.cat([ref_a, ref_b], dim=0))

    # 2. Full cache hit in reversed order skips the encoder completely.
    hits_before = cache.stats().hits
    prompt_ba, req_ba = _make_req([(img_b, [202], 2), (img_a, [101], 1)])
    embeds_ba = _run(prompt_ba, req_ba)
    assert cache.stats().hits > hits_before
    assert encoded_counts == [2]
    torch.testing.assert_close(embeds_ba[prompt_ba == 10], torch.cat([ref_b, ref_a], dim=0))

    # 3. Partial hit reuses img_b from cache and encodes only img_c.
    prompt_bc, req_bc = _make_req([(img_b, [202], 2), (img_c, [303], 2)])
    embeds_bc = _run(prompt_bc, req_bc)
    assert encoded_counts == [2, 1]
    torch.testing.assert_close(embeds_bc[prompt_bc == 10], torch.cat([ref_b, ref_c], dim=0))


# ---------------------------------------------------------------------------
# P1-2: Multimodal Disaggregated Prefill Handoff
# ---------------------------------------------------------------------------


@pytest.mark.cpu_only
def test_input_processor_support_mm_disagg_flag() -> None:
    """Confirm disaggregated multimodal support flags on both processor and composite."""
    assert Mistral5FlashInputProcessor.support_mm_disagg is True
    assert Mistral5FlashMultimodalModel.support_mm_disagg is True


@pytest.mark.cpu_only
def test_build_disagg_prefill_from_native_grid_tokens() -> None:
    """Reconstruct ``MultimodalParams`` over pre-expanded Pixtral native image grids."""
    proc = _make_bare_input_processor(hidden_size=24)
    # Image 0: 2x2 grid with [IMG_BREAK]=12 and [IMG_END]=13 (4 image slots, 6 total tokens).
    # Image 1: 1x2 grid with [IMG_END]=13 (2 image slots, 3 total tokens).
    prompt_ids = [1, 10, 10, 12, 10, 10, 13, 2, 10, 10, 13, 3]
    handles = [
        {"tensor_size": [4, 24], "handle": "h0"},
        {"tensor_size": [2, 24], "handle": "h1"},
    ]
    hashes = [[11, 22], [33, 44]]

    out_ids, params = proc.build_disagg_prefill_multimodal_inputs(
        {"prompt_token_ids": prompt_ids},
        handles,
        mm_hashes=hashes,
    )
    assert out_ids == prompt_ids
    assert params.multimodal_data["multimodal_embedding"] == handles
    assert params.item_metadata is not None
    assert params.item_metadata.output_embedding_lengths == (4, 2)
    assert params.multimodal_input is not None
    assert params.multimodal_input.multimodal_positions == [1, 8]
    assert params.multimodal_input.multimodal_lengths == [6, 3]
    assert params.multimodal_data["special_token_offsets"] == [2, 5, 8]
    assert params.multimodal_input.multimodal_hashes == hashes


@pytest.mark.cpu_only
def test_build_disagg_prefill_from_bare_placeholders_and_validation() -> None:
    """Expand bare ``[IMG]`` tokens or text placeholders and reject malformed handles."""
    proc = _make_bare_input_processor(hidden_size=24)
    handles = [
        {"tensor_size": [3, 24], "handle": "h0"},
        {"tensor_size": [2, 24], "handle": "h1"},
    ]

    # Bare [IMG]=10 placeholders in prompt_token_ids with hashes populate MultimodalInput.
    out_ids, params = proc.build_disagg_prefill_multimodal_inputs(
        {"prompt_token_ids": [1, 10, 2, 10, 3]},
        handles,
        mm_hashes=[[1, 2], [3, 4]],
    )
    assert out_ids == [1, 10, 10, 10, 2, 10, 10, 3]
    assert params.item_metadata is not None
    assert params.item_metadata.output_embedding_lengths == (3, 2)
    assert params.multimodal_input is not None
    assert params.multimodal_input.multimodal_positions == [1, 5]
    assert params.multimodal_input.multimodal_lengths == [3, 2]
    assert "special_token_offsets" not in params.multimodal_data

    # Text prompt with [IMG] placeholders without hashes retains item metadata only.
    text_ids, text_params = proc.build_disagg_prefill_multimodal_inputs(
        {"prompt": "hello [IMG] and [IMG] world"},
        handles,
    )
    assert text_ids == [0, 1, 2, 10, 10, 10, 5, 10, 10, 3, 4]
    assert text_params.multimodal_input is None
    assert text_params.item_metadata is not None
    assert text_params.item_metadata.output_embedding_lengths == (3, 2)

    # Leading-image prompt preserves BOS token ID (0) before the expanded image tokens.
    leading_ids, _ = proc.build_disagg_prefill_multimodal_inputs(
        {"prompt": "[IMG] world"},
        [{"tensor_size": [3, 24], "handle": "h0"}],
    )
    assert leading_ids == [0, 10, 10, 10, 3, 4]

    # Validation errors.
    with pytest.raises(RuntimeError, match="hidden size"):
        proc.build_disagg_prefill_multimodal_inputs(
            {"prompt_token_ids": [1, 10, 2]},
            [{"tensor_size": [3, 99]}],
        )
    with pytest.raises(ValueError, match="does not match"):
        proc.build_disagg_prefill_multimodal_inputs(
            {"prompt_token_ids": [1, 10, 2]},
            handles,
        )
    with pytest.raises(ValueError, match="missing its end token"):
        proc.build_disagg_prefill_multimodal_inputs(
            {"prompt_token_ids": [1, 10, 12, 10]},
            [{"tensor_size": [2, 24]}],
        )


@pytest.mark.cpu_only
def test_build_disagg_prefill_from_encoder_layout() -> None:
    """Honor an exported ``MultimodalInputLayout`` and reject mismatched lengths or modalities."""
    proc = _make_bare_input_processor(hidden_size=24)
    layout = MultimodalInputLayout(
        prompt_token_ids=[1, 10, 10, 13, 2],
        multimodal_positions=[1],
        multimodal_lengths=[3],
        multimodal_embedding_lengths=[2],
        multimodal_item_run_cu_offsets=[0, 1],
        multimodal_run_positions=[1],
        multimodal_run_lengths=[3],
        special_token_offsets=[2],
        item_types=[0],
    )
    handles = [{"tensor_size": [2, 24], "handle": "enc0"}]

    out_ids, params = proc.build_disagg_prefill_multimodal_inputs(
        {},
        handles,
        mm_hashes=[[9, 8]],
        encoder_inputs=layout,
    )
    assert out_ids == [1, 10, 10, 13, 2]
    assert params.multimodal_input is not None
    assert params.multimodal_input.multimodal_positions == [1]
    assert params.multimodal_data["special_token_offsets"] == [2]

    no_hash_ids, no_hash_params = proc.build_disagg_prefill_multimodal_inputs(
        {},
        handles,
        encoder_inputs=layout,
    )
    assert no_hash_ids == [1, 10, 10, 13, 2]
    assert no_hash_params.multimodal_input is None
    assert no_hash_params.multimodal_data["special_token_offsets"] == [2]

    with pytest.raises(ValueError, match="do not match"):
        proc.build_disagg_prefill_multimodal_inputs(
            {},
            [{"tensor_size": [4, 24]}],
            encoder_inputs=layout,
        )

    bad_layout = MultimodalInputLayout(
        prompt_token_ids=[1, 10, 10, 13, 2],
        multimodal_positions=[1],
        multimodal_lengths=[3],
        multimodal_embedding_lengths=[2],
        item_types=[1],
    )
    with pytest.raises(ValueError, match="only image items"):
        proc.build_disagg_prefill_multimodal_inputs({}, handles, encoder_inputs=bad_layout)


# ---------------------------------------------------------------------------
# P1-1: Tool Calling, Reasoning Parser, and Serving Extension Verification
# ---------------------------------------------------------------------------


@pytest.mark.cpu_only
def test_auto_detection_reuses_mistral_large_4_parsers(tmp_path: Path) -> None:
    """Auto-detect ``mistral_large_4`` tool and reasoning parsers for ``mistral_5_flash``."""
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "mistral_5_flash"}))

    assert resolve_auto_tool_parser(str(tmp_path)) == "mistral_large_4"
    assert resolve_auto_reasoning_parser(str(tmp_path)) == "mistral_large_4"
    assert MODEL_TYPE_TO_TOOL_PARSER["mistral_5_flash"] == "mistral_large_4"
    assert MODEL_TYPE_TO_REASONING_PARSER["mistral_5_flash"] == "mistral_large_4"


@pytest.mark.cpu_only
def test_mistral_5_flash_serving_extension_contracts() -> None:
    """Verify serving extension properties and forced ``llguidance`` tool grammar rules."""
    ext = get_serving_extension("mistral_5_flash")
    assert isinstance(ext, MistralLarge4ServingExtension)
    assert ext.tool_call_id_type == "mistral"
    assert ext.ignores_server_chat_template is True
    assert ext.required_tool_choice_mode() == "native"
    assert required_tool_choice_mode("mistral_5_flash") == "native"

    tool_schema = {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Current weather.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }
    recorded_calls: list[tuple[list[dict[str, Any]], Any, bool]] = []

    class _FakeMistralTokenizer:
        def llguidance_tool_grammar(
            self,
            tools: list[dict[str, Any]],
            choice: Any,
            parallel_tool_calls: bool,
        ) -> str:
            recorded_calls.append((tools, choice, parallel_tool_calls))
            return "start: /[a-z]+/"

    tokenizer = _FakeMistralTokenizer()
    req_required = ChatCompletionRequest(
        model="mistral-5-flash",
        messages=[{"role": "user", "content": "Weather in Paris?"}],
        tools=[tool_schema],
        tool_choice="required",
    )
    guided = ext.forced_tool_call_decoding(
        req_required,
        tokenizer,
        tool_parser="mistral_large_4",
        guided_decoding_backend="llguidance",
    )
    assert isinstance(guided, GuidedDecodingParams)
    assert guided.grammar == "start: /[a-z]+/"
    assert recorded_calls[-1][1] == "required"
    assert recorded_calls[-1][2] is True

    req_named = ChatCompletionRequest(
        model="mistral-5-flash",
        messages=[{"role": "user", "content": "Weather in Paris?"}],
        tools=[tool_schema],
        tool_choice=ChatCompletionNamedToolChoiceParam(
            type="function", function={"name": "get_weather"}
        ),
    )
    guided_named = ext.forced_tool_call_decoding(
        req_named,
        tokenizer,
        tool_parser="mistral_large_4",
        guided_decoding_backend="llguidance",
    )
    assert isinstance(guided_named, GuidedDecodingParams)
    assert recorded_calls[-1][2] is False

    # Non-llguidance backends must raise ValueError.
    for backend in ("xgrammar", None):
        with pytest.raises(ValueError, match="llguidance"):
            ext.forced_tool_call_decoding(
                req_required,
                tokenizer,
                tool_parser="mistral_large_4",
                guided_decoding_backend=backend,
            )

    # Auto choice or a different parser leaves generic handling intact.
    req_auto = ChatCompletionRequest(
        model="mistral-5-flash",
        messages=[{"role": "user", "content": "Hello"}],
        tools=[tool_schema],
        tool_choice="auto",
    )
    assert (
        ext.forced_tool_call_decoding(
            req_auto,
            tokenizer,
            tool_parser="mistral_large_4",
            guided_decoding_backend="llguidance",
        )
        is None
    )
    assert (
        ext.forced_tool_call_decoding(
            req_required,
            tokenizer,
            tool_parser="qwen3",
            guided_decoding_backend="llguidance",
        )
        is None
    )


def _sample_tools() -> list[ChatCompletionToolsParam]:
    return [
        ChatCompletionToolsParam.model_validate(
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}, "unit": {"type": "string"}},
                    },
                },
            }
        ),
        ChatCompletionToolsParam.model_validate(
            {
                "type": "function",
                "function": {
                    "name": "record_key",
                    "parameters": {
                        "type": "object",
                        "properties": {"key": {"type": "string"}},
                    },
                },
            }
        ),
    ]


@pytest.mark.cpu_only
def test_reasoning_and_tool_parsers_single_parallel_and_combined() -> None:
    """Verify one-shot parsing for single, parallel, and combined reasoning + tool outputs."""
    tools = _sample_tools()
    reasoning_parser = ReasoningParserFactory.create_reasoning_parser("mistral_large_4")
    tool_parser = ToolParserFactory.parsers["mistral_large_4"]()

    # Single call.
    single = tool_parser.detect_and_parse(
        '[TOOL_CALLS]get_weather[ARGS]{"city": "Paris", "unit": "c"}</s>',
        tools,
    )
    assert single.normal_text == ""
    assert [(c.name, json.loads(c.parameters)) for c in single.calls] == [
        ("get_weather", {"city": "Paris", "unit": "c"})
    ]

    # Parallel calls.
    parallel = tool_parser.detect_and_parse(
        '[TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}'
        '[TOOL_CALLS]record_key[ARGS]{"key": "zq-7f3k"}</s>',
        tools,
    )
    assert [(c.name, json.loads(c.parameters)) for c in parallel.calls] == [
        ("get_weather", {"city": "Paris"}),
        ("record_key", {"key": "zq-7f3k"}),
    ]

    # Combined [THINK]...[/THINK] + text + [TOOL_CALLS]...[ARGS]{...}</s>.
    combined_raw = (
        "[THINK]Check weather first.[/THINK]"
        'Checking now.[TOOL_CALLS]get_weather[ARGS]{"city": "Paris", "unit": "c"}</s>'
    )
    reasoned = reasoning_parser.parse(combined_raw)
    assert reasoned.reasoning_content == "Check weather first."
    parsed = tool_parser.detect_and_parse(reasoned.content or "", tools)
    assert parsed.normal_text == "Checking now."
    assert [(c.name, json.loads(c.parameters)) for c in parsed.calls] == [
        ("get_weather", {"city": "Paris", "unit": "c"})
    ]


@pytest.mark.cpu_only
@pytest.mark.parametrize("chunk_size", [1, 2, 3, 5, 11])
def test_reasoning_and_tool_parsers_streaming_across_chunk_boundaries(chunk_size: int) -> None:
    """Confirm streamed reasoning + parallel tool parsing matches one-shot parsing."""
    tools = _sample_tools()
    raw = (
        "[THINK]Plan both calls carefully.[/THINK]"
        'Calling tools.[TOOL_CALLS]get_weather[ARGS]{"city": "Paris", "unit": "c"}'
        '[TOOL_CALLS]record_key[ARGS]{"key": "zq-7f3k"}</s>'
    )
    expected_reasoning = ReasoningParserFactory.create_reasoning_parser("mistral_large_4").parse(
        raw
    )
    expected_tools = ToolParserFactory.parsers["mistral_large_4"]().detect_and_parse(
        expected_reasoning.content or "", tools
    )

    r_parser = ReasoningParserFactory.create_reasoning_parser("mistral_large_4")
    t_parser = ToolParserFactory.parsers["mistral_large_4"]()
    streamed_reasoning: list[str] = []
    streamed_normal: list[str] = []
    assembled_calls: dict[int, list[str]] = {}
    call_names: dict[int, str] = {}

    def _consume_tool_res(res: Any) -> None:
        if res.normal_text:
            streamed_normal.append(res.normal_text)
        for item in res.calls:
            if item.name is not None:
                call_names[item.tool_index] = item.name
            assembled_calls.setdefault(item.tool_index, []).append(item.parameters)

    for pos in range(0, len(raw), chunk_size):
        r_res = r_parser.parse_delta(raw[pos : pos + chunk_size])
        if r_res.reasoning_content:
            streamed_reasoning.append(r_res.reasoning_content)
        if r_res.content:
            _consume_tool_res(t_parser.parse_streaming_increment(r_res.content, tools))

    r_final = r_parser.finish()
    if r_final.reasoning_content:
        streamed_reasoning.append(r_final.reasoning_content)
    if r_final.content:
        _consume_tool_res(t_parser.parse_streaming_increment(r_final.content, tools))
    _consume_tool_res(t_parser.finish(tools))

    assert "".join(streamed_reasoning) == expected_reasoning.reasoning_content
    assert "".join(streamed_normal).strip() == expected_tools.normal_text
    streamed_pairs = [
        (call_names[idx], json.loads("".join(assembled_calls[idx]))) for idx in sorted(call_names)
    ]
    expected_pairs = [(c.name, json.loads(c.parameters)) for c in expected_tools.calls]
    assert streamed_pairs == expected_pairs


# ---------------------------------------------------------------------------
# P1-2 & P1-3: Disaggregated Presets, MTP Configs, and Synthetic PNG Helper
# ---------------------------------------------------------------------------


@pytest.mark.cpu_only
def test_disagg_presets_and_multimodal_png_helper(tmp_path: Path) -> None:
    """Verify disagg MTP presets, worker config builder, and image P->D PNG payload."""
    mod = _load_disagg_module()
    assert "tep4_to_tep4_fp8_mtp" in mod.PRESETS
    assert "tep4_to_dep4_fp8_mtp" in mod.PRESETS

    asym_mtp = mod.PRESETS["tep4_to_dep4_fp8_mtp"]
    assert asym_mtp.ctx_enable_attention_dp is False
    assert asym_mtp.gen_enable_attention_dp is True
    assert asym_mtp.kv_cache_dtype == "fp8"
    assert asym_mtp.mtp_layers == 3

    worker_cfg = mod.build_worker_config(
        enable_attention_dp=True,
        kv_cache_dtype="fp8",
        mtp_layers=3,
    )
    assert worker_cfg["speculative_config"] == {
        "decoding_type": "MTP",
        "num_nextn_predict_layers": 3,
    }
    assert worker_cfg["kv_cache_config"]["mamba_state_config"] == {
        "periodic_snapshot_interval": 1024
    }

    bundle = mod.write_disagg_launch_bundle(
        tmp_path / "bundle",
        preset=asym_mtp,
        model_path="/models/NemoChonk-Flash-422B-A24B-Preview",
        ctx_host="node0",
        gen_host="node1",
    )
    assert bundle["ctx_config"].is_file()
    assert bundle["gen_config"].is_file()
    assert bundle["disagg_proxy"].is_file()

    assert (
        mod._expected_generation_requests(include_mm=True, run_gsm8k=False)
        == mod._expected_generation_requests(include_mm=False, run_gsm8k=False) + 1
    )

    data_url = mod._build_synthetic_test_png_data_url(width=32, height=24)
    assert data_url.startswith("data:image/png;base64,")
    png_bytes = base64.b64decode(data_url.split(",", 1)[1])
    assert png_bytes.startswith(b"\x89PNG\r\n\x1a\n")


@pytest.mark.cpu_only
def test_routing_input_processor_registers_placeholder_metadata_and_native_dispatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ensure driver-side create_input_processor registers mistral_5_flash image placeholders."""
    from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash import routing
    from tensorrt_llm._torch.models.checkpoints.mistral.config_loader import MistralConfigLoader
    from tensorrt_llm.inputs.content_format import ContentFormat
    from tensorrt_llm.inputs.registry import MULTIMODAL_PLACEHOLDER_REGISTRY, create_input_processor
    from tensorrt_llm.inputs.utils import retrieve_multimodal_placeholder
    from tensorrt_llm.llmapi.llm_args import CheckpointFormat

    saved = MULTIMODAL_PLACEHOLDER_REGISTRY._multimodal_placeholder_by_model_type.pop(
        Mistral5FlashConfig.model_type, None
    )
    try:
        cfg = Mistral5FlashConfig(vision_config=_make_tiny_vision_config())
        assert not MULTIMODAL_PLACEHOLDER_REGISTRY.is_valid(Mistral5FlashConfig.model_type, "image")
        processor_cls = routing.input_processor(cfg)
        assert processor_cls is Mistral5FlashInputProcessor
        assert MULTIMODAL_PLACEHOLDER_REGISTRY.is_valid(Mistral5FlashConfig.model_type, "image")
        assert (
            MULTIMODAL_PLACEHOLDER_REGISTRY.get_content_format(Mistral5FlashConfig.model_type)
            == ContentFormat.OPENAI
        )
        assert (
            retrieve_multimodal_placeholder(Mistral5FlashConfig.model_type, "image", 0) == "[IMG]"
        )
        assert Mistral5FlashInputProcessor._registered_model_type == Mistral5FlashConfig.model_type

        created: list[tuple[type, str]] = []

        class _FakeMistral5FlashProcessor:
            def __init__(self, model_path: str, config: Any, tokenizer: Any, **kwargs: Any) -> None:
                del config, tokenizer, kwargs
                created.append((type(self), model_path))

        monkeypatch.setattr(
            MistralConfigLoader,
            "load",
            lambda self, path: SimpleNamespace(pretrained_config=cfg),
        )
        monkeypatch.setattr(routing, "input_processor", lambda c: _FakeMistral5FlashProcessor)
        monkeypatch.setitem(
            routing.input_processor_for.__globals__["_INPUT_PROCESSORS"],
            Mistral5FlashConfig.conditional_generation_architecture,
            lambda c: _FakeMistral5FlashProcessor,
        )
        proc = create_input_processor("/fake/mistral_5_flash", None, CheckpointFormat.MISTRAL)
        assert isinstance(proc, _FakeMistral5FlashProcessor)
        assert created == [(_FakeMistral5FlashProcessor, "/fake/mistral_5_flash")]
    finally:
        if saved is not None:
            MULTIMODAL_PLACEHOLDER_REGISTRY._multimodal_placeholder_by_model_type[
                Mistral5FlashConfig.model_type
            ] = saved


@pytest.mark.cpu_only
def test_input_processor_framing_token_ids_exclude_typed_delimiters() -> None:
    """Confirm get_mm_framing_token_ids keeps adjacent typed [IMG_END]/[IMG_BREAK] as text."""
    proc = _make_bare_input_processor(hidden_size=24)
    assert proc.get_mm_framing_token_ids() == {"image": ([[]], [[13]])}
    # A 2x2 image grid: [IMG][IMG][IMG_BREAK][IMG][IMG][IMG_END].
    image = [10, 10, 12, 10, 10, 13]
    refs = [("image", 0)]
    metadata = MultimodalItemMetadata(refs, output_embedding_lengths=[4])
    # Typed [IMG_END] before the image and typed [IMG_BREAK] after it must remain text.
    found = proc.find_mm_item_positions([5, 13, *image, 12, 5], refs, metadata)
    assert found is not None
    _, layout = found
    assert layout.multimodal_positions == [2]
    assert layout.multimodal_lengths == [6]

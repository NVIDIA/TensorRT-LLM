# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU forward conformance for every multimodal composite returned by a Modeling V2 route."""

import ast
import inspect
from dataclasses import replace
from importlib import import_module
from itertools import chain
from types import SimpleNamespace
from unittest import TestCase

import pytest
import torch
from _torch.modeling_v2.test_modeling_v2_multimodal import IMAGE_TOKEN, _model, _TinyLlm, _TinyModel
from torch import nn
from transformers import PretrainedConfig

from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modeling_v2._router_index import (
    NoTarget,
    _check_encoder_features,
    registered_routes,
)
from tensorrt_llm._torch.modeling_v2.multimodal import MultimodalModelForCausalLM
from tensorrt_llm._torch.models.modeling_multimodal_mixin import (
    MultimodalModelMixin,
    PreparedLlmInputs,
)
from tensorrt_llm.inputs.multimodal import (
    MULTIMODAL_ENCODER_ITEM_METADATA_KEY,
    MultimodalInput,
    MultimodalItemMetadata,
    MultimodalParams,
    MultimodalRuntimeData,
)
from tensorrt_llm.llmapi.llm_args import MultimodalConfig, MultimodalEncoderCudaGraphConfig

__extra_import_path__ = ["~/jenkins/scripts/cbts/cbts/rules"]
from modeling_v2_source import route_returns  # noqa: E402

pytestmark = pytest.mark.cpu_only


# Pre-existing routed MultimodalModelMixin targets not yet migrated to MultimodalModelForCausalLM.
# Do not add new targets here; remove an entry once its target migrates.
_LEGACY_MULTIMODAL_MIXIN_TARGETS = frozenset(
    {
        "ModelingV2DeepseekV41FlashNvfp4Sm103Dep2Images",
        "ModelingV2DeepseekV41FlashNvfp4Sm103DepImages",
        "ModelingV2DeepseekV41FlashNvfp4Sm103Tep8MoeTp4Ep2Images",
    }
)


def _v2_composites():
    targets = set()
    seen_legacy = set()
    skipped_names = set()
    suffix = "ForConditionalGenerationV2"
    for route in sorted(set(registered_routes().values()), key=lambda fn: fn.__module__):
        tree = ast.parse(inspect.getsource(import_module(route.__module__)))
        imports = {
            alias.asname or alias.name: (node.module, alias.name)
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom) and node.level == 1
            for alias in node.names
        }
        for node, directory in route_returns(tree, function_name=route.__name__):
            assert directory and isinstance(node.value, ast.Name), (
                f"Cannot resolve target at {route.__module__}:{node.lineno}"
            )
            module, name = imports[node.value.id]
            package = route.__module__.rpartition(".")[0]
            try:
                cls = getattr(import_module(f".{module}", package), name)
            except NoTarget:
                # This build lacks the target's native code; routing declines it the same way.
                skipped_names.add(name)
                continue
            if issubclass(cls, MultimodalModelForCausalLM):
                assert name.endswith(suffix), f"{name} must use the {suffix} suffix"
                assert cls.mm_encoder_specs, f"{name} declares no multimodal towers"
                targets.add(cls)
            else:
                assert not name.endswith(suffix) and not hasattr(cls, "mm_encoder_specs"), (
                    f"{name} must inherit MultimodalModelForCausalLM"
                )
                if issubclass(cls, MultimodalModelMixin):
                    assert name in _LEGACY_MULTIMODAL_MIXIN_TARGETS, (
                        f"{name} inherits MultimodalModelMixin and must inherit "
                        "MultimodalModelForCausalLM"
                    )
                    seen_legacy.add(name)
    stale_legacy = sorted(_LEGACY_MULTIMODAL_MIXIN_TARGETS - seen_legacy - skipped_names)
    assert not stale_legacy, (
        f"Remove migrated or removed targets from _LEGACY_MULTIMODAL_MIXIN_TARGETS: {stale_legacy}"
    )
    assert targets, "No Modeling V2 multimodal composites in the router"
    return sorted(targets, key=lambda cls: (cls.__module__, cls.__name__))


class _RecordingDecoder(_TinyLlm):
    def __init__(self, model_config):
        super().__init__(model_config)
        self.inputs = []
        self.output = torch.tensor([[3.0, 7.0]])

    def forward(
        self, attn_metadata, input_ids=None, position_ids=None, inputs_embeds=None, *args, **kwargs
    ):
        self.inputs.append((input_ids, inputs_embeds))
        return self.output


class _RecordingTower(nn.Module):
    def __init__(self, config, dtype, **kwargs):
        super().__init__()
        self.calls = []

    def build_batched_input(self, params):
        return {
            "items": [
                item
                for modality in self.modalities
                for param in params
                for item in param.multimodal_data.get(modality, {}).get("items", ())
            ]
        }

    def forward(self, items):
        self.calls.append(tuple(items))
        return torch.tensor([[item, item + 1] for item in items], dtype=torch.float32).reshape(
            -1, 1
        )


def _recording_model(cls, monkeypatch):
    monkeypatch.setattr(cls, "llm_class", _RecordingDecoder)
    monkeypatch.setattr(
        cls,
        "mm_encoder_specs",
        {name: replace(spec, cls=_RecordingTower) for name, spec in cls.mm_encoder_specs.items()},
    )
    model = _model(cls)
    for name, tower in model.mm_encoders.items():
        tower.modalities = cls.mm_encoder_specs[name].modalities
    return model


# A chunk ending after the first placeholder splits the first of two items.
_PROMPT = torch.tensor([1, IMAGE_TOKEN, IMAGE_TOKEN, 2, IMAGE_TOKEN, IMAGE_TOKEN, 3])
_MASK = _PROMPT == IMAGE_TOKEN


def _request(modality, items):
    return MultimodalParams(
        multimodal_data={
            modality: {"items": items},
            MULTIMODAL_ENCODER_ITEM_METADATA_KEY: MultimodalItemMetadata(
                [(modality, 0), (modality, 1)],
                encoder_token_lengths=[2, 2],
                output_embedding_lengths=[2, 2],
            ),
        },
        multimodal_input=MultimodalInput(
            multimodal_hashes=[[item] for item in items],
            multimodal_positions=[1, 4],
            multimodal_lengths=[2, 2],
        ),
    )


def _check_media(model, request, expected, begin=0, end=len(_PROMPT)):
    # As in the executor, the views for successive chunks share the request's media data.
    view = replace(request, multimodal_runtime=MultimodalRuntimeData(begin, end, _MASK.cumsum(0)))
    mask = _MASK[begin:end]
    output = model(
        SimpleNamespace(num_contexts=1, num_generations=0),
        _PROMPT[begin:end],
        multimodal_params=[view],
        mm_token_indices=mask.nonzero().flatten(),
        text_token_indices=(~mask).nonzero().flatten(),
    )
    assert len(model.llm.inputs) == 1, "each step must reach the decoder once"
    ids, embeddings = model.llm.inputs.pop()
    assert embeddings is not None, "decoder did not receive fused media embeddings"
    assert ids is None
    torch.testing.assert_close(output, model.llm.output, rtol=0, atol=0)
    torch.testing.assert_close(
        embeddings, torch.tensor(expected[begin:end], dtype=torch.float32)[:, None], rtol=0, atol=0
    )


class TestV2RuntimeFeatures(TestCase):
    def test_vision_graph_support(self) -> None:
        try:
            from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.qwen3_8_flash_next_fp8__sm_10x__default.modeling import (  # noqa: E501
                Qwen38FlashNextFp8Sm10xDefaultForConditionalGenerationV2 as fp8_target,
            )
        except NoTarget:
            fp8_target = None

        config = ModelConfig(
            pretrained_config=PretrainedConfig(vision_config=PretrainedConfig()),
            multimodal_config=MultimodalConfig(
                encoder_cuda_graph={"vision": MultimodalEncoderCudaGraphConfig(max_batch_size=1)}
            ),
        )
        for target in _v2_composites():
            with self.subTest(target=target.__name__):
                if target is fp8_target:
                    _check_encoder_features(config, target)
                else:
                    with pytest.raises(NoTarget) as error:
                        _check_encoder_features(config, target)
                    assert str(error.value) == (
                        f"{target.__name__} does not support encoder_cuda_graph for ['vision']"
                    )

    def test_v2_runtime_features(self):
        for target in _v2_composites():
            for name, spec in target.mm_encoder_specs.items():
                for modality in spec.modalities:
                    with (
                        self.subTest(target=target.__name__, modality=modality),
                        pytest.MonkeyPatch.context() as patch,
                    ):
                        _check_runtime_features(target, name, modality, patch)


def _check_runtime_features(target, tower_name, modality, monkeypatch):
    model = _recording_model(target, monkeypatch)
    tower = model.mm_encoders[tower_name]
    items = [10, 20]
    request = _request(modality, items)

    # The generation step still carries raw media from its original context.
    for num_contexts, params in ((1, []), (0, [request])):
        ids = torch.tensor([3])
        output = model(
            SimpleNamespace(num_contexts=num_contexts, num_generations=1 - num_contexts),
            ids,
            multimodal_params=params,
        )
        assert len(model.llm.inputs) == 1
        input_ids, embeddings = model.llm.inputs.pop()
        assert embeddings is None
        torch.testing.assert_close(input_ids, ids, rtol=0, atol=0)
        torch.testing.assert_close(output, model.llm.output, rtol=0, atol=0)
        assert all(not spy.calls for spy in model.mm_encoders.values())

    # Leave persistent caching off while testing request-local reuse across chunks.
    expected = [1, 10, 11, 2, 20, 21, 3]
    _check_media(model, request, expected, end=2)
    _check_media(model, request, expected, begin=2)
    assert sorted(chain.from_iterable(tower.calls)) == items

    if target.supports_encoder_cache:
        assert model.encoder_cache_active
        cache = model._initialize_multimodal_encoder_cache(
            model.model_config.multimodal_config.encoder_cache_max_bytes
        )
        expected = [1, 30, 31, 2, 40, 41, 3]
        _check_media(model, _request(modality, [30, 40]), expected)
        assert sorted(chain.from_iterable(tower.calls)) == [10, 20, 30, 40]
        cold_calls = len(tower.calls)
        hits = cache.stats().hits
        # A new request presents the cached items in the opposite prompt order.
        _check_media(model, _request(modality, [40, 30]), [1, 40, 41, 2, 30, 31, 3])
        assert cache.stats().hits > hits
        assert len(tower.calls) == cold_calls

    assert all(not spy.calls for name, spy in model.mm_encoders.items() if name != tower_name)


def test_v2_runtime_rejects_skipped_fusion(monkeypatch):
    class SkipsFusion(_TinyModel):
        def prepare_multimodal_inputs(self, *, input_ids, multimodal_params, **kwargs):
            self.encode_multimodal_inputs(multimodal_params)
            return PreparedLlmInputs(input_ids=input_ids, inputs_embeds=None)

    model = _recording_model(SkipsFusion, monkeypatch)
    with pytest.raises(AssertionError, match="decoder did not receive fused media embeddings"):
        _check_media(model, _request("image", [10, 20]), [1, 10, 11, 2, 20, 21, 3])
    assert sorted(chain.from_iterable(model.mm_encoders["vision"].calls)) == [10, 20]

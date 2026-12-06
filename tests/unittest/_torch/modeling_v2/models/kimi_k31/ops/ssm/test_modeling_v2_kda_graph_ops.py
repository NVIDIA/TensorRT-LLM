# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The KDA layer registry and the breakable-CUDA-graph core break (``ops/ssm/kda_graph_ops``). CPU only."""

import importlib
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.ssm import kda_graph_ops

pytestmark = pytest.mark.cpu_only


class _Layer:
    """Writes 1 into the core rows of the step (``metadata.num_tokens``), as the KDA layer fills them."""

    def _forward_impl(self, hidden_states, metadata, output):
        output[: metadata.num_tokens].fill_(1.0)
        return output

    _core = _forward_impl


@pytest.fixture
def extra_attrs(monkeypatch):
    """The model extra attributes the break reads, with a plain metadata type."""
    attrs = {}
    monkeypatch.setattr(kda_graph_ops, "get_model_extra_attrs", lambda: attrs)
    monkeypatch.setattr(kda_graph_ops, "AttentionMetadata", SimpleNamespace)
    return attrs


def test_register_suffixes_repeated_layer_indices() -> None:
    attrs = {}
    layers = [_Layer(), _Layer(), _Layer(), _Layer()]
    keys = [
        kda_graph_ops.register_kda_layer(attrs, layer, idx)
        for layer, idx in zip(layers, (3, 3, 3, 4))
    ]
    assert keys == ["3", "3_0", "3_1", "4"]
    registry = attrs[kda_graph_ops.KDA_LAYERS]
    assert [registry[key]() for key in keys] == layers


def test_core_break_zeroes_the_padding_rows(extra_attrs) -> None:
    layer = _Layer()
    key = kda_graph_ops.register_kda_layer(extra_attrs, layer, 0)
    metadata = SimpleNamespace(num_tokens=5)
    extra_attrs["attention_metadata"] = lambda: metadata
    # Graph-pool memory another capture may have left non-finite.
    output = torch.full((8, 2, 4), float("nan"))
    kda_graph_ops.kda_core_inplace(torch.zeros(8, 16), key, output)
    assert torch.equal(output[:5], torch.ones(5, 2, 4))
    assert torch.equal(output[5:], torch.zeros(3, 2, 4))


@pytest.mark.parametrize("num_tokens", [5, 8], ids=["padded", "exact"])
def test_shared_core_break_zeroes_only_padding_rows(monkeypatch, num_tokens) -> None:
    from tensorrt_llm._torch.modules.kimi_kda import kimi_kda_mixer

    metadata = SimpleNamespace(num_tokens=num_tokens)
    layer = _Layer()
    monkeypatch.setattr(
        kimi_kda_mixer, "_extract_kda_extra_attrs", lambda layer_idx: (metadata, layer)
    )
    output = torch.full((8, 2, 4), float("nan"))
    kimi_kda_mixer.kda_core_inplace(torch.zeros(8, 16), "0", output)
    assert torch.equal(output[:num_tokens], torch.ones(num_tokens, 2, 4))
    assert torch.equal(output[num_tokens:], torch.zeros(8 - num_tokens, 2, 4))


@pytest.mark.parametrize(
    "target",
    ["kimi_k3_mxfp4__sm_100__tp16_moetp16ep1", "kimi_k3_mxfp4__sm_100__tp16_moetp4ep4"],
    ids=["moetp16ep1", "moetp4ep4"],
)
@pytest.mark.parametrize("num_tokens", [5, 8], ids=["padded", "exact"])
def test_specialized_core_break_zeroes_only_padding_rows(
    monkeypatch, target: str, num_tokens: int
) -> None:
    target_kda = importlib.import_module(
        f"tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.{target}.kda"
    )
    metadata = SimpleNamespace(num_tokens=num_tokens)
    layer = _Layer()
    attrs = {"attention_metadata": lambda: metadata}
    monkeypatch.setattr(target_kda, "get_model_extra_attrs", lambda: attrs)
    monkeypatch.setitem(target_kda._BREAK_LAYERS, "0", layer)
    output = torch.full((8, 2, 128), float("nan"), dtype=torch.bfloat16)
    target_kda._core_inplace(torch.zeros(8, 16), "0", output)
    assert torch.equal(output[:num_tokens], torch.ones_like(output[:num_tokens]))
    assert torch.equal(output[num_tokens:], torch.zeros_like(output[num_tokens:]))


@pytest.mark.parametrize(
    "target",
    [
        "kimi_k3_nvfp4__sm_107__dep16",
        "kimi_k3_nvfp4__sm_107__helix8_moeep8",
        "kimi_k3_nvfp4__sm_107__helix8_moetp2ep4",
        "kimi_k3_nvfp4__sm_107__tp1",
    ],
    ids=["dep16", "helix8-moeep8", "helix8-moetp2ep4", "tp1"],
)
@pytest.mark.parametrize("num_tokens", [5, 8], ids=["padded", "exact"])
def test_target_core_break_zeroes_only_padding_rows(
    monkeypatch, target: str, num_tokens: int
) -> None:
    target_model = importlib.import_module(
        f"tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.{target}.modeling"
    )
    metadata = SimpleNamespace(num_tokens=num_tokens)
    layer = _Layer()
    monkeypatch.setattr(
        target_model, "_extract_kda_extra_attrs", lambda layer_idx: (metadata, layer)
    )
    output = torch.full((8, 2, 128), float("nan"), dtype=torch.bfloat16)
    target_model.kda_core_inplace(torch.zeros(8, 16), "0", output)
    assert torch.equal(output[:num_tokens], torch.ones_like(output[:num_tokens]))
    assert torch.equal(output[num_tokens:], torch.zeros_like(output[num_tokens:]))

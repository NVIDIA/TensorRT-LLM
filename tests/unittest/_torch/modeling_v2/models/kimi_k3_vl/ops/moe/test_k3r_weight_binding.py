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
"""Lifecycle and validation of Kimi expert parameters bound for execution."""

from importlib import import_module
from pathlib import Path

import pytest
import torch
from torch import nn

from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.ops.moe.k3r_experts import K3RoutedExperts
from tensorrt_llm._torch.modules.dwdp.setup import _LayerScalars, fixup_moe_backends
from tensorrt_llm.mapping import Mapping

__extra_import_path__ = ["../.."]
from _kimi_k3_streaming_experts import _HIDDEN, _K3, _checkpoint, _layer, _stream  # noqa: E402

pytestmark = pytest.mark.cpu_only


@pytest.mark.parametrize(
    "truncation",
    [
        "up_scale_columns",
        "both_scale_columns",
        "both_fc1_rows",
        "down_rows",
        "down_scale_dtype",
        "global_dtype",
    ],
)
def test_k3_checkpoint_validates_projections_before_copy(tmp_path: Path, truncation: str) -> None:
    layer = _layer("tp1", 1, 1, 1)
    i = layer.weights_spec.intermediate_size
    checkpoint = _checkpoint(0, i)
    error = ValueError
    if truncation in ("up_scale_columns", "both_scale_columns"):
        keys = (
            ("w3_weight_scale",)
            if truncation == "up_scale_columns"
            else (
                "w1_weight_scale",
                "w3_weight_scale",
            )
        )
        for key in keys:
            checkpoint[key] = checkpoint[key][:, :4].contiguous()
        detail = f"{keys[0][:2]}.weight_scale: expected shape {(i, _HIDDEN // 16)}, got {(i, 4)}"
    elif truncation == "both_fc1_rows":
        for key in ("w1_weight", "w3_weight", "w1_weight_scale", "w3_weight_scale"):
            checkpoint[key] = checkpoint[key][:-1]
        detail = f"w1.weight: expected shape {(i, _HIDDEN // 2)}, got {(i - 1, _HIDDEN // 2)}"
    elif truncation == "down_rows":
        checkpoint["w2_weight"] = checkpoint["w2_weight"][:-1]
        detail = f"w2.weight: expected shape {(_HIDDEN, i // 2)}, got {(_HIDDEN - 1, i // 2)}"
    elif truncation == "global_dtype":
        checkpoint["w2_weight_scale_2"] = checkpoint["w2_weight_scale_2"].half()
        detail = "w2_weight_scale_2 must be one float32 value"
    else:
        error = TypeError
        checkpoint["w2_weight_scale"] = checkpoint["w2_weight_scale"].float()
        detail = "w2.weight_scale: expected dtype"
    before = {name: param.clone() for name, param in layer.named_parameters()}
    with pytest.raises(error) as caught:
        _stream("tp1", layer, tmp_path, checkpoint=[checkpoint])
    assert detail in str(caught.value)
    assert all(torch.equal(param, before[name]) for name, param in layer.named_parameters())
    assert not layer.loaded_slots()


def test_k3_incomplete_bank_stays_unbound() -> None:
    layer = _layer("tp1", 1, 1, 2)
    layer.prepare_streaming_load()
    layer.load_expert(global_expert_id=0, local_slot_id=0, **_checkpoint(0, 128))
    with pytest.raises(RuntimeError, match="missing slots"):
        layer.finalize()
    with pytest.raises(RuntimeError, match="while streaming"):
        layer.load_state_dict(_packed_state(layer))
    with pytest.raises(RuntimeError, match="finish loading"):
        _ = layer.bound_weights
    layer.load_expert(global_expert_id=1, local_slot_id=1, **_checkpoint(1, 128))
    layer.finalize()
    assert layer.bound_weights.expert_size_per_partition == 2


def test_k3_finalize_rejects_invalid_fc2_storage(tmp_path: Path) -> None:
    layer = _layer("tp1", 1, 1, 1)
    layer.w2_weight = nn.Parameter(layer.w2_weight.view(torch.float64), requires_grad=False)
    with pytest.raises(ValueError, match="FC2 weight.*dtype"):
        _stream("tp1", layer, tmp_path)


def test_k3_binding_observes_dwdp_storage_and_alpha_replacement(tmp_path: Path) -> None:
    # Two actual streaming loads give us the rank's shard and the completed expert bank.
    full = _layer("tp1", 1, 1, 2)
    shard = _layer("tp1", 1, 2, 2)
    _stream("tp1", full, tmp_path / "full")
    _stream("tp1", shard, tmp_path / "shard")
    original = shard.bound_weights
    model = nn.Module()
    decoder = nn.Module()
    decoder.block_sparse_moe = nn.Module()
    decoder.block_sparse_moe.routed_experts = shard
    model.layers = nn.ModuleList([decoder])
    scalars = _LayerScalars({"fc31_alpha": full.fc31_alpha, "fc2_alpha": full.fc2_alpha}, None, {})
    fixup_moe_backends(model, [0], 2, {0: scalars})
    # Model the storage update in wait_and_bind. The actual fixup replaced both alpha Parameters.
    for name in ("w3_w1_weight", "w3_w1_weight_scale", "w2_weight", "w2_weight_scale"):
        getattr(shard, name).data = getattr(full, name).data
    shard.bind_dwdp_weights()
    bound = shard.bound_weights
    assert (bound.slot_start, bound.expert_size_per_partition) == (0, 2)
    assert (
        bound.fc1_global_scale is shard.fc31_alpha
        and bound.fc1_global_scale is not original.fc1_global_scale
    )
    assert (
        bound.fc2_global_scale is shard.fc2_alpha
        and bound.fc2_global_scale is not original.fc2_global_scale
    )
    assert torch.equal(bound.fc1_global_scale, full.fc31_alpha)
    assert torch.equal(bound.fc2_global_scale, full.fc2_alpha)
    for operand, name in (
        (bound.w3_w1_weight, "w3_w1_weight"),
        (bound.w2_weight, "w2_weight"),
        (bound.fc1_weight_scale, "w3_w1_weight_scale"),
        (bound.fc2_weight_scale, "w2_weight_scale"),
    ):
        parameter = getattr(shard, name)
        assert operand is parameter and operand.data_ptr() == getattr(full, name).data_ptr()
        replacement = parameter.clone()
        parameter.data = replacement
        assert operand.data_ptr() == replacement.data_ptr()
    shard.bind_dwdp_weights()
    assert shard.bound_weights is bound


def test_k3_streaming_reload_after_materialization(tmp_path: Path) -> None:
    target = import_module(f"{_K3}.kimi_k3_nvfp4__sm_107__tp1.weights")
    with torch.device("meta"):
        routed = K3RoutedExperts(
            kernels="CUTEDSL",
            num_experts=1,
            top_k=1,
            make_weights_spec=target.moe_weights_spec,
            hidden_size=_HIDDEN,
            intermediate_size=128,
            launch_sm=107,
            mapping=Mapping(world_size=1, tp_size=1, rank=0),
            layer_idx=0,
            situ_beta=4.0,
            situ_linear_beta=25.0,
            aux_stream=None,
            max_chunk_tokens=2,
        )
    layer = routed.backend
    routed.to_empty(device="cpu")
    with pytest.raises(RuntimeError, match="finish loading"):
        _ = layer.bound_weights
    # Dummy loads finish through the model hook, before the first forward.
    routed.post_load_weights()
    dummy = layer.bound_weights
    assert dummy.w3_w1_weight is layer.w3_w1_weight
    layer.prepare_streaming_load()
    with pytest.raises(RuntimeError, match="finish loading"):
        _ = layer.bound_weights
    _stream("tp1", layer, tmp_path)
    assert layer.bound_weights is not dummy
    assert layer.bound_weights.w3_w1_weight is layer.w3_w1_weight


def _packed_state(module: nn.Module) -> dict[str, torch.Tensor]:
    """Distinct values for each parameter, including each of the per-layer input scales."""
    return {
        key: (torch.arange(t.numel(), device=t.device, dtype=t.dtype) + i + 2).reshape(t.shape)
        for i, (key, t) in enumerate(module.state_dict().items())
    }


@pytest.mark.parametrize(
    "assign,already_bound",
    [(False, False), (True, False), (True, True)],
    ids=["fresh-copy", "fresh-assign", "replace-bound"],
)
def test_k3_packed_state_dict_first_forward(
    assign: bool, already_bound: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    from unittest.mock import Mock

    from tensorrt_llm._torch.autotuner import AutoTuner
    from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.ops.moe import k3r_experts as kx

    target = import_module(f"{_K3}.kimi_k3_nvfp4__sm_107__tp1.weights")
    routed = K3RoutedExperts(
        kernels="CUTEDSL",
        num_experts=1,
        top_k=1,
        mapping=Mapping(world_size=1, tp_size=1, rank=0),
        make_weights_spec=target.moe_weights_spec,
        hidden_size=_HIDDEN,
        intermediate_size=128,
        launch_sm=107,
        layer_idx=0,
        situ_beta=4.0,
        situ_linear_beta=25.0,
        aux_stream=None,
        max_chunk_tokens=1,
    )
    if already_bound:
        for param in routed.parameters():
            param.data.zero_()
        routed.post_load_weights()
    # Restore on the parent; the backend sees keys with a prefix.
    state = _packed_state(routed)
    expected = {key: t.clone() for key, t in state.items()}
    routed.load_state_dict(state, assign=assign)

    seen = {}

    def quantize(x, scale, *args):
        seen["fc31_input_scale"] = scale
        return torch.zeros(1, _HIDDEN // 2, dtype=torch.uint8), torch.zeros(1, _HIDDEN // 16)

    def experts(x, x_sf, weights, fc2_input_scale, tables, scales, output, **kwargs):
        seen.update(
            w3_w1_weight=weights.w3_w1_weight,
            w2_weight=weights.w2_weight,
            w3_w1_weight_scale=weights.fc1_weight_scale,
            w2_weight_scale=weights.fc2_weight_scale,
            fc31_alpha=weights.fc1_global_scale,
            fc2_alpha=weights.fc2_global_scale,
            fc2_input_scale=fc2_input_scale,
        )
        return output.zero_()

    monkeypatch.setattr(kx, "fp4_quantize", quantize)
    monkeypatch.setattr(kx, "cute_dsl_grouped_gemm_nvfp4_experts", experts)
    monkeypatch.setattr(kx, "get_sm_version", lambda: 107)
    monkeypatch.setattr(AutoTuner, "get", lambda: Mock(choose_one=Mock(return_value=(None, 128))))
    monkeypatch.setattr(routed, "_aux", lambda: None)
    ids = torch.zeros(1, 1, dtype=torch.int32)
    routing = kx.SortedRouting(ids, torch.ones(1, 1), kx.SortTables(128, (ids,) * 6))
    routed(
        torch.zeros(1, _HIDDEN, dtype=torch.bfloat16), ids.float(), route=Mock(), routing=routing
    )
    assert {f"backend.{name}" for name in seen} == set(state)
    for name, actual in seen.items():
        assert actual is getattr(routed.backend, name)
        assert torch.equal(actual, expected[f"backend.{name}"])
        if assign:
            assert actual.data_ptr() == state[f"backend.{name}"].data_ptr()


def test_k3_packed_state_dict_partial_restore() -> None:
    layer = _layer("tp1", 1, 1, 1)
    parent = nn.Sequential(layer)
    complete = _packed_state(parent)
    partial = {k: t for k, t in complete.items() if k != "0.fc2_alpha"}
    assert parent.load_state_dict(partial, strict=False).missing_keys == ["0.fc2_alpha"]
    with pytest.raises(RuntimeError, match="finish loading"):
        _ = layer.bound_weights

    parent.load_state_dict(complete)
    before = layer.bound_weights
    assert parent.load_state_dict({}, strict=False).missing_keys
    assert layer.bound_weights is before
    parent.load_state_dict({"0.fc31_alpha": torch.tensor([29.0])}, strict=False, assign=True)
    assert layer.bound_weights.fc1_global_scale is layer.fc31_alpha
    assert layer.bound_weights.fc1_global_scale.item() == 29.0
    assert layer.bound_weights.w2_weight is before.w2_weight


@pytest.mark.parametrize("bad_shape, assign", [(True, False), (False, True), (False, False)])
def test_k3_packed_state_dict_rejects_invalid_update(bad_shape: bool, assign: bool) -> None:
    layer = _layer("tp1", 1, 1, 1)
    parent = nn.Sequential(layer)
    state = _packed_state(parent)
    parent.load_state_dict(state)
    state["0.w2_weight"] = torch.empty(3) if bad_shape else state["0.w2_weight"].float()
    with pytest.raises(RuntimeError, match=r"0\.w2_weight"):
        parent.load_state_dict(state, assign=assign)
    with pytest.raises(RuntimeError, match="finish loading"):
        _ = layer.bound_weights


def test_k3_packed_alpha_must_be_contiguous() -> None:
    layer = _layer("tp1", 1, 1, 2)
    state = _packed_state(layer)
    state["fc2_alpha"] = torch.tensor([1.0, 99.0, 2.0, 99.0])[::2]
    with pytest.raises(RuntimeError, match="FC2 alpha must be contiguous"):
        layer.load_state_dict(state, assign=True)


def test_k3_packed_state_dict_waits_for_materialization() -> None:
    state = _packed_state(_layer("tp1", 1, 1, 1))
    with torch.device("meta"):
        layer = _layer("tp1", 1, 1, 1)
    with pytest.warns(UserWarning, match="meta parameter"):
        layer.load_state_dict(state)
    with pytest.raises(RuntimeError, match="finish loading"):
        _ = layer.bound_weights
    layer.load_state_dict(state, assign=True)
    assert layer.bound_weights.w2_weight is layer.w2_weight

    layer.prepare_streaming_load()
    layer.load_state_dict(state)
    with pytest.raises(RuntimeError, match="finish loading"):
        _ = layer.bound_weights


def test_k3_packed_state_dict_waits_for_dwdp_binding() -> None:
    layer = _layer("tp1", 1, 1, 1)
    state = _packed_state(layer)
    layer.load_state_dict(state)
    # The transport owns the large tensors between releasing their storage and wait_and_bind.
    layer.w2_weight.untyped_storage().resize_(0)
    layer.load_state_dict({"fc2_alpha": state["fc2_alpha"]}, strict=False, assign=True)
    with pytest.raises(RuntimeError, match="finish loading"):
        _ = layer.bound_weights
    with pytest.raises(RuntimeError, match="w2_weight with released storage"):
        layer.load_state_dict(state)
    layer.w2_weight.data = state["w2_weight"]
    layer.bind_dwdp_weights()
    assert layer.bound_weights.w2_weight.data_ptr() == state["w2_weight"].data_ptr()
    assert layer.bound_weights.fc2_global_scale is layer.fc2_alpha

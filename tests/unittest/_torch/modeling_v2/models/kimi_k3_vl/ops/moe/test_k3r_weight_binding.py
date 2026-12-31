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
"""CPU checks of Kimi expert weights, from loading to the first routed launch."""

from dataclasses import replace
from functools import partial
from unittest.mock import Mock, patch

import pytest
import torch
from torch import nn

from tensorrt_llm._torch.autotuner import AutoTuner, TunableRunner, TuningConfig
from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.common.weights import (
    K3CuteDslNvfp4WeightsSpec,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.ops.moe import k3r_experts as kx
from tensorrt_llm._torch.modeling_v2.weight_layout.moe.cutedsl import (
    CUTEDSL_FUSED_FC12_NVFP4_ID,
    CUTEDSL_GROUPED_GEMM_NVFP4_ID,
    CuteDslNvfp4WeightLayout,
    build_cutedsl_nvfp4_weight_layout,
)
from tensorrt_llm._torch.modules.dwdp.setup import _LayerScalars, fixup_moe_backends
from tensorrt_llm._torch.moe.core.cutedsl.autotune.runners import nvfp4 as nvfp4_runners
from tensorrt_llm._torch.moe.core.cutedsl.routing import MoeSortOutputs
from tensorrt_llm.mapping import Mapping

__extra_import_path__ = ["../.."]
from _kimi_k3_streaming_experts import _HIDDEN, _checkpoint, _layer  # noqa: E402

pytestmark = pytest.mark.cpu_only


@pytest.fixture(autouse=True)
def _rubin_target(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(kx, "get_sm_version", lambda: 107)
    monkeypatch.setattr(kx, "IS_CUTLASS_DSL_RUBIN_AVAILABLE", True)


def _routed(
    *, fc12: bool = False, producer_sm: int = 107, num_experts: int = 1
) -> kx.K3RoutedExperts:
    tp = 2 if fc12 else 1
    impl = (
        CUTEDSL_FUSED_FC12_NVFP4_ID
        if fc12 and producer_sm == 107
        else CUTEDSL_GROUPED_GEMM_NVFP4_ID
    )
    with patch.object(torch.cuda, "Event"):
        return kx.K3RoutedExperts(
            kernels="CUTEDSL_FC12" if fc12 else "CUTEDSL",
            make_weights_spec=partial(K3CuteDslNvfp4WeightsSpec, sm=producer_sm, impl_id=impl),
            hidden_size=_HIDDEN,
            intermediate_size=448 if fc12 else 128,
            launch_sm=107,
            num_experts=num_experts,
            top_k=1,
            mapping=Mapping(world_size=tp, tp_size=tp, moe_tp_size=tp, rank=0),
            layer_idx=0,
            situ_beta=4.0,
            situ_linear_beta=25.0,
            aux_stream=Mock(spec=torch.cuda.Stream),
            max_chunk_tokens=1,
        )


def _packed_state(module: nn.Module) -> dict[str, torch.Tensor]:
    """Distinct values for each parameter, including each of the per-layer input scales."""
    return {
        key: (torch.arange(t.numel(), device=t.device, dtype=t.dtype) + i + 2).reshape(t.shape)
        for i, (key, t) in enumerate(module.state_dict().items())
    }


@pytest.mark.parametrize(
    "case, error, detail",
    [
        ("up_scale_columns", ValueError, "w3.weight_scale: expected shape"),
        ("both_scale_columns", ValueError, "w1.weight_scale: expected shape"),
        ("both_fc1_rows", ValueError, "w1.weight: expected shape"),
        ("down_rows", ValueError, "w2.weight: expected shape"),
        ("down_scale_dtype", TypeError, "w2.weight_scale: expected dtype"),
        ("global_dtype", ValueError, "w2_weight_scale_2 must be one float32 value"),
    ],
)
def test_k3_checkpoint_validates_projections_before_copy(
    case: str, error: type[Exception], detail: str
) -> None:
    layer = _layer()
    layer.prepare_streaming_load()
    checkpoint = _checkpoint(0, layer.weights_spec.intermediate_size)
    if case in ("up_scale_columns", "both_scale_columns"):
        checkpoint["w3_weight_scale"] = checkpoint["w3_weight_scale"][:, :4].contiguous()
        if case == "both_scale_columns":
            checkpoint["w1_weight_scale"] = checkpoint["w1_weight_scale"][:, :4].contiguous()
    elif case == "both_fc1_rows":
        for key in ("w1_weight", "w3_weight", "w1_weight_scale", "w3_weight_scale"):
            checkpoint[key] = checkpoint[key][:-1]
    elif case == "down_rows":
        checkpoint["w2_weight"] = checkpoint["w2_weight"][:-1]
    elif case == "global_dtype":
        checkpoint["w2_weight_scale_2"] = checkpoint["w2_weight_scale_2"].half()
    else:
        checkpoint["w2_weight_scale"] = checkpoint["w2_weight_scale"].float()
    before = {name: param.clone() for name, param in layer.named_parameters()}
    with pytest.raises(error) as caught:
        layer.load_expert(global_expert_id=0, local_slot_id=0, **checkpoint)
    assert detail in str(caught.value)
    assert all(torch.equal(param, before[name]) for name, param in layer.named_parameters())
    assert not layer.loaded_slots()


def test_k3_streaming_reload_after_materialization() -> None:
    """A partial reload must not expose the dummy weights, even after a failed finalize."""
    with torch.device("meta"):
        routed = _routed(num_experts=2)
    layer = routed.backend
    routed.to_empty(device="cpu")
    with pytest.raises(RuntimeError, match="finish loading"):
        _ = layer.bound_weights
    routed.post_load_weights()
    dummy = layer.bound_weights
    assert dummy.w3_w1_weight is layer.w3_w1_weight

    layer.prepare_streaming_load()
    with pytest.raises(RuntimeError, match="finish loading"):
        _ = layer.bound_weights
    layer.load_expert(global_expert_id=0, local_slot_id=0, **_checkpoint(0, 128))
    with pytest.raises(RuntimeError, match="missing slots"):
        layer.finalize()
    with pytest.raises(RuntimeError, match="finish loading"):
        _ = layer.bound_weights
    with pytest.raises(RuntimeError, match="while streaming"):
        layer.load_state_dict(_packed_state(layer))
    with pytest.raises(RuntimeError, match="finish loading"):
        _ = layer.bound_weights
    layer.load_expert(global_expert_id=1, local_slot_id=1, **_checkpoint(1, 128))
    layer.finalize()
    assert layer.bound_weights is not dummy
    assert layer.bound_weights.w3_w1_weight is layer.w3_w1_weight
    assert layer.bound_weights.expert_size_per_partition == 2


def test_k3_finalize_rejects_invalid_fc2_storage() -> None:
    layer = _layer()
    layer.prepare_streaming_load()
    layer.load_expert(global_expert_id=0, local_slot_id=0, **_checkpoint(0, 128))
    layer.w2_weight = nn.Parameter(layer.w2_weight.view(torch.float64), requires_grad=False)
    with pytest.raises(ValueError, match="FC2 weight.*dtype"):
        layer.finalize()


@pytest.mark.parametrize("fc12", [False, True])
def test_k3_requires_rubin_helpers(fc12: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(kx, "IS_CUTLASS_DSL_RUBIN_AVAILABLE", False)
    with pytest.raises(ValueError, match="SM107 requires the Rubin CuTe DSL helpers"):
        _routed(fc12=fc12)


def test_k3_bind_rejects_wrong_producer_recipe() -> None:
    """Blackwell and Rubin have identical tensor shapes but different gate/up row order."""
    matched = _routed(fc12=True)
    matched.post_load_weights()
    layout = matched.backend.bound_weights.layout
    assert isinstance(layout, CuteDslNvfp4WeightLayout)
    assert matched.backend.intermediate_size_per_partition == 224
    assert layout.padded_inter_part == 256
    assert layout.to_dict()["launch_shape"] == [_HIDDEN, 256]

    mismatch = _routed(fc12=True, producer_sm=103)
    assert mismatch.backend.w3_w1_weight.shape == matched.backend.w3_w1_weight.shape
    with pytest.raises(ValueError, match="layout fingerprint") as error:
        mismatch.post_load_weights()
    assert "fc1_weight" in str(error.value)


def _tables(tile: int) -> MoeSortOutputs:
    """One token routed to one local expert, padded to one routing tile."""
    return MoeSortOutputs(
        tile_idx_to_expert_idx=torch.zeros(1, dtype=torch.int32),
        tile_idx_to_mn_limit=torch.ones(1, dtype=torch.int32),
        expanded_idx_to_permuted_idx=torch.zeros(1, 1, dtype=torch.int32),
        permuted_idx_to_expanded_idx=torch.zeros(tile, dtype=torch.int32),
        total_num_padded_tokens=torch.tensor([tile], dtype=torch.int32),
        num_non_exiting_tiles=torch.ones(1, dtype=torch.int32),
    )


def test_fc12_launch_inputs() -> None:
    layer = _layer("helix8_moeep8")
    layer.bind_weights()
    weights = layer.bound_weights
    x = torch.empty(1, _HIDDEN // 2, dtype=torch.uint8)
    sf = torch.empty(1, _HIDDEN // 16, dtype=torch.uint8)
    out = torch.empty(1, _HIDDEN, dtype=torch.bfloat16)
    scales = torch.ones(1, 1)
    tables = _tables(128)
    validate = partial(
        kx.k3_fc12_experts.is_valid,
        x,
        sf,
        weights=weights,
        fc2_input_scale=layer.fc2_input_scale,
        sort_outputs=tables,
        token_final_scales=scales,
        output=out,
        num_experts=1,
        tile_size=128,
    )
    validate()
    validate(
        sort_outputs=_tables(256), tile_size=256, zeroed_counters=torch.zeros(96, dtype=torch.int32)
    )
    with pytest.raises(AssertionError, match="FC1 K"):
        validate(output=out[:, :128])
    with pytest.raises(AssertionError, match="FC2 K"):
        validate(weights=replace(weights, w3_w1_weight=weights.w3_w1_weight[:, :128]))

    # A full 512-row permutation is legal for Rubin grouped GEMM, but not FC12.
    grouped = partial(kx.cute_dsl_grouped_gemm_nvfp4_experts.is_valid, x, sf, num_experts=1)
    wide = _tables(512)
    grouped(weights, layer.fc2_input_scale, wide, scales, out, tile_size=512, use_rubin=True)
    with pytest.raises(AssertionError):
        validate(sort_outputs=wide, tile_size=512)
    with pytest.raises(AssertionError):
        validate(tile_size=256)
    for name, table in zip(tables._fields, tables, strict=True):
        with pytest.raises(AssertionError):
            validate(sort_outputs=tables._replace(**{name: table[:0]}))
    for counters in (
        torch.zeros(96, dtype=torch.uint8),
        torch.zeros(192, dtype=torch.int32)[::2],
        torch.zeros((2, 48), dtype=torch.int32),
        torch.empty(96, dtype=torch.int32, device="meta"),
    ):
        with pytest.raises(AssertionError):
            validate(zeroed_counters=counters)

    blackwell = replace(
        weights,
        layout=build_cutedsl_nvfp4_weight_layout(
            _HIDDEN, 256, sm=103, impl_id=CUTEDSL_GROUPED_GEMM_NVFP4_ID
        ),
    )
    args = (blackwell, layer.fc2_input_scale, tables, scales, out)
    grouped(*args, tile_size=128, use_rubin=False)
    with pytest.raises(ValueError, match="layout fingerprint"):
        grouped(*args, tile_size=128, use_rubin=True)
    with pytest.raises(ValueError, match="layout fingerprint"):
        validate(weights=blackwell)


@pytest.fixture
def k3_tuner(monkeypatch: pytest.MonkeyPatch) -> AutoTuner:
    monkeypatch.setattr(nvfp4_runners, "get_sm_version", lambda: 107)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "SM107")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (10, 7))
    monkeypatch.setenv("TLLM_PROFILING_TIMER", "cuda_event")
    tuner = AutoTuner()
    monkeypatch.setattr(AutoTuner, "get", staticmethod(lambda: tuner))
    return tuner


def test_fc12_capture_keeps_each_outer_tile(
    monkeypatch: pytest.MonkeyPatch, k3_tuner: AutoTuner
) -> None:
    """Only the two routing tiles used by the forward may be paired at replay."""
    tiles = (128, 256)
    cached = iter(tiles)
    monkeypatch.setattr(
        k3_tuner.profiling_cache, "search_cache", lambda *a, **kw: (True, 0, next(cached), 0.0)
    )
    launch = Mock()
    monkeypatch.setattr(kx, "k3_fc12_experts", launch)
    layer = _routed(fc12=True)
    layer.post_load_weights()
    x = kx.Fp4QuantizedTensor(
        torch.zeros(1, _HIDDEN // 2, dtype=torch.uint8),
        torch.ones(1, _HIDDEN // 16, dtype=torch.uint8),
        is_sf_swizzled=False,
    )
    ids = torch.zeros(1, 1, dtype=torch.int32)
    with k3_tuner.capture() as capture:
        for tile in tiles:
            routing = kx.SortedRouting(ids, torch.ones(1, 1), kx.SortTables(tile, _tables(tile)))
            layer(x, ids.float(), route=Mock(), routing=routing)
    assert [call.kwargs["tile_size"] for call in launch.call_args_list] == list(tiles)
    assert [tuple(tactic for _, tactic in combination) for combination in capture] == [tiles]


def test_grouped_capture_keeps_an_independent_gather(
    monkeypatch: pytest.MonkeyPatch, k3_tuner: AutoTuner
) -> None:
    """A separate gather after K3's FC2 uses its own permutation, not K3's tile."""
    layer = _routed()
    layer.post_load_weights()
    ids = torch.zeros(1, 1, dtype=torch.int32)
    routing = kx.SortedRouting(ids, torch.ones(1, 1), kx.SortTables(128, _tables(128)))
    x = kx.Fp4QuantizedTensor(
        torch.zeros(1, _HIDDEN // 2, dtype=torch.uint8),
        torch.ones(1, _HIDDEN // 16, dtype=torch.uint8),
        is_sf_swizzled=False,
    )
    monkeypatch.setattr(nvfp4_runners, "_TILE_SIZE_CHECKED_RUNNERS", (Mock,))
    cached = iter([128, ((128, 128, 256),), ((128, 128, 256),), ((256, 128, 256),)])
    monkeypatch.setattr(
        k3_tuner.profiling_cache, "search_cache", lambda *a, **kw: (True, 0, next(cached), 0.0)
    )

    def gemm(name: str, tables: MoeSortOutputs) -> None:
        # Each inner runner offers only MMA tiles that fit its one-tile permutation.
        permutation = tables.permuted_idx_to_expanded_idx
        runner = Mock(spec=TunableRunner)
        runner.get_valid_tactics.return_value = [((permutation.numel(), 128, 256),)]
        _, tactic = k3_tuner.choose_one(name, [runner], TuningConfig(), [permutation])
        assert tactic[0][0] == permutation.numel()

    def grouped(*args: torch.Tensor, **kwargs: object) -> torch.Tensor:
        tables = args[4]
        assert tables is routing.sort_tables.outputs
        gemm("gather", tables)
        gemm("finalize", tables)
        return args[6]

    monkeypatch.setattr(kx, "cute_dsl_grouped_gemm_nvfp4_experts", grouped)

    def run() -> None:
        layer(x, ids.float(), route=Mock(), routing=routing)
        gemm("gather", _tables(256))

    with k3_tuner.capture() as capture:
        run()
    configs = list(capture)
    assert len(configs) == 1
    with k3_tuner.replay(configs[0]):
        run()


@pytest.mark.parametrize("failure", ["wait_and_bind", "bind_dwdp_weights", "forward"])
def test_dwdp_releases_only_acquired_layers(failure: str) -> None:
    routed = _routed()
    routed.enable_dwdp = True
    manager = routed.dwdp_manager = Mock()
    error = RuntimeError(failure)
    with (
        patch.object(routed.backend, "bind_dwdp_weights") as bind,
        patch.object(routed, "_forward_chunked") as forward,
    ):
        failing_call = {
            "wait_and_bind": manager.wait_and_bind,
            "bind_dwdp_weights": bind,
            "forward": forward,
        }[failure]
        failing_call.side_effect = error
        with pytest.raises(RuntimeError) as raised:
            routed(torch.empty(1, _HIDDEN), torch.empty(1, 1), route=Mock())
        assert raised.value is error
        manager.wait_and_bind.assert_called_once_with(routed.backend, routed.layer_idx)
        if failure == "wait_and_bind":
            manager.finish_layer.assert_not_called()
        else:
            manager.finish_layer.assert_called_once_with(routed.layer_idx)


def test_k3_binding_observes_dwdp_storage_and_alpha_replacement() -> None:
    full = _packed_state(_layer(num_experts=2))
    shard = _layer(ep=2, num_experts=2)
    shard.load_state_dict(_packed_state(shard))
    original = shard.bound_weights
    model = nn.Module()
    decoder = nn.Module()
    decoder.block_sparse_moe = nn.Module()
    decoder.block_sparse_moe.routed_experts = shard
    model.layers = nn.ModuleList([decoder])
    scalars = _LayerScalars({name: full[name] for name in ("fc31_alpha", "fc2_alpha")}, None, {})
    fixup_moe_backends(model, [0], 2, {0: scalars})
    # Model the storage update in wait_and_bind. The actual fixup replaced both alpha Parameters.
    for name in ("w3_w1_weight", "w3_w1_weight_scale", "w2_weight", "w2_weight_scale"):
        getattr(shard, name).data = full[name]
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
    assert torch.equal(bound.fc1_global_scale, full["fc31_alpha"])
    assert torch.equal(bound.fc2_global_scale, full["fc2_alpha"])
    for operand, name in (
        (bound.w3_w1_weight, "w3_w1_weight"),
        (bound.w2_weight, "w2_weight"),
        (bound.fc1_weight_scale, "w3_w1_weight_scale"),
        (bound.fc2_weight_scale, "w2_weight_scale"),
    ):
        parameter = getattr(shard, name)
        assert operand is parameter and operand.data_ptr() == full[name].data_ptr()
        replacement = parameter.clone()
        parameter.data = replacement
        assert operand.data_ptr() == replacement.data_ptr()
    shard.bind_dwdp_weights()
    assert shard.bound_weights is bound


@pytest.mark.parametrize(
    "assign,already_bound",
    [(False, False), (True, False), (True, True)],
    ids=["fresh-copy", "fresh-assign", "replace-bound"],
)
def test_k3_packed_state_dict_first_forward(
    assign: bool, already_bound: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    routed = _routed()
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
    monkeypatch.setattr(AutoTuner, "get", lambda: Mock(choose_one=Mock(return_value=(None, 128))))
    ids = torch.zeros(1, 1, dtype=torch.int32)
    routing = kx.SortedRouting(ids, torch.ones(1, 1), kx.SortTables(128, _tables(128)))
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
    layer = _layer()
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

    # The same partial update must not publish a view while DWDP owns the storage.
    layer.w2_weight.untyped_storage().resize_(0)
    parent.load_state_dict({"0.fc31_alpha": complete["0.fc31_alpha"]}, strict=False, assign=True)
    with pytest.raises(RuntimeError, match="finish loading"):
        _ = layer.bound_weights
    with pytest.raises(RuntimeError, match=r"0\.w2_weight with released storage"):
        parent.load_state_dict(complete)
    layer.w2_weight.data = complete["0.w2_weight"]
    layer.bind_dwdp_weights()
    assert layer.bound_weights.w2_weight.data_ptr() == complete["0.w2_weight"].data_ptr()
    assert layer.bound_weights.fc1_global_scale is layer.fc31_alpha


@pytest.mark.parametrize(
    "assign, reason",
    [(False, "shape"), (False, "dtype"), (True, "dtype")],
)
def test_k3_packed_state_dict_rejects_invalid_update(assign: bool, reason: str) -> None:
    layer = _layer()
    parent = nn.Sequential(layer)
    state = _packed_state(parent)
    parent.load_state_dict(state)
    weight = state["0.w2_weight"]
    if reason == "shape":
        state["0.w2_weight"] = weight.new_empty(3)
        message = r"size mismatch for 0\.w2_weight"
    else:
        state["0.w2_weight"] = weight.float()
        message = r"0\.w2_weight must have dtype"
    with pytest.raises(RuntimeError, match=message):
        parent.load_state_dict(state, assign=assign)
    with pytest.raises(RuntimeError, match="finish loading"):
        _ = layer.bound_weights


def test_k3_packed_alpha_must_be_contiguous() -> None:
    layer = _layer(num_experts=2)
    state = _packed_state(layer)
    state["fc2_alpha"] = torch.tensor([1.0, 99.0, 2.0, 99.0])[::2]
    with pytest.raises(RuntimeError, match="FC2 alpha must be contiguous"):
        layer.load_state_dict(state, assign=True)


def test_k3_packed_state_dict_waits_for_materialization() -> None:
    state = _packed_state(_layer())
    with torch.device("meta"):
        layer = _layer()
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

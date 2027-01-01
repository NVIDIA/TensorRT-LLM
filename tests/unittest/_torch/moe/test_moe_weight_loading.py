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
"""Shared MoE checkpoint formats, scale handling and weight refit."""

import weakref
from types import SimpleNamespace

import pytest
import torch
from _torch.moe.moe_test_utils import MXFP8RefitTestUtils as mxfp8
from _torch.moe.moe_test_utils import (
    finalize_moe_refit,
    make_nvfp4_alpha_module,
    nvfp4_expert_scales,
    refit_moe_in_buckets,
)

from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.moe.fused_moe import quantization
from tensorrt_llm._torch.moe.fused_moe.fused_moe_cute_dsl_b12x import (
    FlashinferCutedslNvfp4Impl,
    FlashinferCutedslW4a16Nvfp4Impl,
)
from tensorrt_llm._torch.moe.fused_moe.impl_contract import MoECommPlan, MoERunContext
from tensorrt_llm._torch.moe.fused_moe.interface import MoEWeightLoadingMode
from tensorrt_llm._torch.moe.fused_moe.quantization import (
    NVFP4CuteDslFusedMoEMethod,
    NVFP4CutlassFusedMoEMethod,
    NVFP4FusedMoEMethod,
    NVFP4PlusCuteDslFusedMoEMethod,
    NVFP4TRTLLMGenFusedMoEMethod,
)
from tensorrt_llm._torch.moe.fused_moe.routing import RenormalizeMoeRoutingMethod
from tensorrt_llm._utils import is_sm_120f
from tensorrt_llm.models.modeling_utils import QuantAlgo, QuantConfig

# The loader must swizzle MXFP8 block scales exactly once, even when a later
# bucket updates only w2. Compare each backend with its own full load.


def _fused(weights, leaves=("w1", "w3", "w2")):
    """The same weights in the FUSED_GATE_UP_PROJ checkpoint format.

    ``gate_up_proj`` is ``[E, H, 2I]`` with the gate (w1) first and
    ``down_proj`` is ``[E, I, H]``; their scales drop H (resp. I) by the block.
    """

    def stack(*parts_of, suffix):
        def expert(e):
            parts = [weights[f"{e}.{name}.{suffix}"].view(torch.uint8) for name in parts_of]
            return torch.cat(parts, dim=0).t()

        return torch.stack([expert(e) for e in range(mxfp8.NUM_EXPERTS)]).contiguous()

    fused = {}
    if "w1" in leaves:
        fused["gate_up_proj"] = stack("w1", "w3", suffix="weight").view(torch.float8_e4m3fn)
        fused["gate_up_proj_weight_scale"] = stack("w1", "w3", suffix="weight_scale_inv")
    if "w2" in leaves:
        fused["down_proj"] = stack("w2", suffix="weight").view(torch.float8_e4m3fn)
        fused["down_proj_weight_scale"] = stack("w2", suffix="weight_scale_inv")
    return fused


@mxfp8.requires_mxfp8_moe()
@pytest.mark.parametrize("backend", mxfp8.BACKENDS)
@pytest.mark.parametrize(
    "bucket_order",
    ["w3w1_then_w2", "w2_then_w3w1", "single_bucket", "per_leaf"],
)
def test_mxfp8_bucketed_refit_matches_single_shot(bucket_order, backend):
    """Every bucket order must land bitwise on the single-shot load result.

    ``w3w1_then_w2`` is the regression case: with an eagerly-applied swizzle the
    trailing w2-only bucket re-swizzles the already-converted w3_w1 scales.
    """
    torch.manual_seed(20260821)
    generator = torch.Generator(device="cuda").manual_seed(1234)
    weights = mxfp8.expert_weights(generator)

    expected = mxfp8.fresh_load(mxfp8.make_module(backend), weights)

    buckets = {
        "w3w1_then_w2": [mxfp8.split(weights, {"w1", "w3"}), mxfp8.split(weights, {"w2"})],
        "w2_then_w3w1": [mxfp8.split(weights, {"w2"}), mxfp8.split(weights, {"w1", "w3"})],
        "single_bucket": [weights],
        "per_leaf": [
            mxfp8.split(weights, {"w1"}),
            mxfp8.split(weights, {"w3"}),
            mxfp8.split(weights, {"w2"}),
        ],
    }[bucket_order]

    module = mxfp8.make_module(backend)
    refit_moe_in_buckets(module, buckets)
    mxfp8.assert_matches(module, expected, bucket_order)


@mxfp8.requires_mxfp8_moe()
@pytest.mark.parametrize("backend", mxfp8.BACKENDS)
def test_mxfp8_repeated_finalize_is_noop(backend):
    """The RLHF finalize walk calls process_weights_after_loading AND
    post_load_weights; draining the pending-slot sets must make the second
    application a no-op rather than a second swizzle."""
    torch.manual_seed(20260821)
    generator = torch.Generator(device="cuda").manual_seed(1234)
    weights = mxfp8.expert_weights(generator)

    expected = mxfp8.fresh_load(mxfp8.make_module(backend), weights)

    module = mxfp8.make_module(backend)
    refit_moe_in_buckets(module, [mxfp8.split(weights, {"w1", "w3"}), mxfp8.split(weights, {"w2"})])
    mxfp8.assert_matches(module, expected, "after first finalize")

    for _ in range(3):
        finalize_moe_refit(module)
        torch.cuda.synchronize()
    mxfp8.assert_matches(module, expected, "after repeated finalize")


@mxfp8.requires_mxfp8_moe()
@pytest.mark.parametrize("backend", mxfp8.BACKENDS)
def test_mxfp8_pending_slots_drained_after_finalize(backend: mxfp8.Backend) -> None:
    """White-box check on the mechanism itself: staging arms the pending sets,
    finalize drains them. A non-empty set after finalize means a later bucket
    would re-swizzle."""
    torch.manual_seed(20260821)
    generator = torch.Generator(device="cuda").manual_seed(1234)
    weights = mxfp8.expert_weights(generator)

    module = mxfp8.make_module(backend)
    impl = mxfp8.backend_of(module)
    module.load_weights([mxfp8.split(weights, {"w1", "w3"})], allow_partial_loading=True)
    assert impl._mxfp8_w3_w1_sf_pending_slots, "staging w3/w1 scales must arm the w3_w1 pending set"
    assert not impl._mxfp8_w2_sf_pending_slots, (
        "a w3/w1-only bucket must NOT arm the w2 pending set"
    )

    module.load_weights([mxfp8.split(weights, {"w2"})], allow_partial_loading=True)
    assert impl._mxfp8_w2_sf_pending_slots

    finalize_moe_refit(module)
    torch.cuda.synchronize()
    assert not impl._mxfp8_w3_w1_sf_pending_slots
    assert not impl._mxfp8_w2_sf_pending_slots


@mxfp8.requires_mxfp8_moe()
@pytest.mark.parametrize("backend", mxfp8.BACKENDS)
def test_mxfp8_two_sequential_refits_match_single_shot(backend):
    """A second full update_weights cycle must land on the same bytes as a
    fresh load of the same tensors -- i.e. refits do not accumulate state."""
    torch.manual_seed(20260821)
    gen_a = torch.Generator(device="cuda").manual_seed(1)
    gen_b = torch.Generator(device="cuda").manual_seed(2)
    weights_a = mxfp8.expert_weights(gen_a)
    weights_b = mxfp8.expert_weights(gen_b)

    expected_b = mxfp8.fresh_load(mxfp8.make_module(backend), weights_b)

    module = mxfp8.make_module(backend)
    refit_moe_in_buckets(
        module, [mxfp8.split(weights_a, {"w1", "w3"}), mxfp8.split(weights_a, {"w2"})]
    )
    refit_moe_in_buckets(
        module, [mxfp8.split(weights_b, {"w1", "w3"}), mxfp8.split(weights_b, {"w2"})]
    )
    mxfp8.assert_matches(module, expected_b, "second refit")


@mxfp8.requires_mxfp8_moe()
@pytest.mark.parametrize("backend", mxfp8.BACKENDS)
@pytest.mark.parametrize("leaf", ["w1", "w3"])
def test_mxfp8_single_projection_refit_after_finalize_matches_fresh_load(leaf, backend):
    """Refitting only w1 (or w3) of already-finalized slots must leave the
    other projection's swizzled scales untouched and match a fresh full load.

    On CUTEDSL the finalized FC1 slots are gate/up interleaved: the weight
    half lands in its interleaved rows directly, while the scales are returned
    to the plain layout before one half is written and interleaved again
    after."""
    torch.manual_seed(20260821)
    weights_a = mxfp8.expert_weights(torch.Generator(device="cuda").manual_seed(1))
    weights_b = mxfp8.expert_weights(torch.Generator(device="cuda").manual_seed(2))
    merged = dict(weights_a)
    merged.update(mxfp8.split(weights_b, {leaf}))

    expected = mxfp8.fresh_load(mxfp8.make_module(backend), merged)

    module = mxfp8.make_module(backend)
    refit_moe_in_buckets(module, [weights_a])
    refit_moe_in_buckets(module, [mxfp8.split(weights_b, {leaf})])
    mxfp8.assert_matches(module, expected, f"{leaf}-only refit after finalize")


@mxfp8.requires_mxfp8_moe()
@pytest.mark.parametrize("backend", mxfp8.BACKENDS)
def test_mxfp8_fused_gate_up_proj_refit_matches_vanilla_load(backend):
    """A bucketed FUSED_GATE_UP_PROJ refit must produce the same weights and
    scales as a full VANILLA load, bit for bit."""
    torch.manual_seed(20260821)
    weights_a = mxfp8.expert_weights(torch.Generator(device="cuda").manual_seed(1))
    weights_b = mxfp8.expert_weights(torch.Generator(device="cuda").manual_seed(2))
    expected_b = mxfp8.fresh_load(mxfp8.make_module(backend), weights_b)

    module = mxfp8.make_module(backend, MoEWeightLoadingMode.FUSED_GATE_UP_PROJ)
    refit_moe_in_buckets(module, [_fused(weights_a)])
    refit_moe_in_buckets(module, [_fused(weights_b, {"w1", "w3"}), _fused(weights_b, {"w2"})])
    mxfp8.assert_matches(module, expected_b, "FUSED_GATE_UP_PROJ refit")


# An NVFP4 method must check checkpoint compatibility before it writes an expert.

HIDDEN = 64
INTERMEDIATE = 32
_SHAPES = {"w1": (INTERMEDIATE, HIDDEN), "w3": (INTERMEDIATE, HIDDEN), "w2": (HIDDEN, INTERMEDIATE)}


class _RecordsLoads:
    """Records the projections whose weights and block scales a method is handed."""

    def __init__(self) -> None:
        super().__init__()
        self.loaded = []
        self.written = []

    def load_expert_w3_w1_weight(
        self, module, w1_weight, w3_weight, dst_w3_w1_weight, expert_idx=-1
    ):
        if w1_weight is not None or w3_weight is not None:
            self.written.append("w3_w1")
            dst_w3_w1_weight.fill_(1)

    def load_expert_w2_weight(self, module, w2_weight, dst_w2_weight):
        if w2_weight is not None:
            self.written.append("w2")
            dst_w2_weight.fill_(1)

    def load_expert_w3_w1_weight_scale_nvfp4(
        self, module, w1_weight_scale, w3_weight_scale, dst_w3_w1_weight_scale, expert_idx=-1
    ):
        self.loaded.append("w3_w1")

    def load_expert_w2_weight_scale_nvfp4(self, module, w2_weight_scale, dst_w2_weight_scale):
        self.loaded.append("w2")

    def process_weights_after_loading(self, module) -> None:
        pass


_RecordingMethod = type("_RecordingMethod", (_RecordsLoads, NVFP4CutlassFusedMoEMethod), {})
_MxBlockMethod = type("_MxBlockMethod", (_RecordsLoads, NVFP4PlusCuteDslFusedMoEMethod), {})
_TrtllmGenMethod = type("_TrtllmGenMethod", (_RecordsLoads, NVFP4TRTLLMGenFusedMoEMethod), {})


def _module(scaling_vector_size: int = 16, num_experts: int = 1) -> SimpleNamespace:
    """An MoE module with what FusedMoEMethodBase.load_weights reads; weights start zeroed."""
    return SimpleNamespace(
        layer_idx=61,
        hidden_size=HIDDEN,
        intermediate_size=INTERMEDIATE,
        scaling_vector_size=scaling_vector_size,
        is_gated_activation=True,
        weight_loading_mode=MoEWeightLoadingMode.VANILLA,
        _add_raw_shared_weights_for_unmap=lambda tensors: None,
        num_experts=num_experts,
        initial_local_expert_ids=list(range(num_experts)),
        bias=False,
        layer_load_balancer=None,
        w3_w1_weight=torch.zeros(num_experts, 2 * INTERMEDIATE, HIDDEN // 2, dtype=torch.uint8),
        w2_weight=torch.zeros(num_experts, HIDDEN, INTERMEDIATE // 2, dtype=torch.uint8),
        w3_w1_weight_scale=torch.empty(
            num_experts, 2 * INTERMEDIATE, HIDDEN // 16, dtype=torch.uint8
        ),
        w2_weight_scale=torch.empty(num_experts, HIDDEN, INTERMEDIATE // 16, dtype=torch.uint8),
    )


def _expert(expert_id=0, block=16, global_scales=True, drop=()) -> dict[str, torch.Tensor]:
    """One checkpoint expert: packed weights, block scales of `block` inputs."""
    weights = {}
    for proj, (rows, cols) in _SHAPES.items():
        prefix = f"{expert_id}.{proj}"
        weights[f"{prefix}.weight"] = torch.zeros(rows, cols // 2, dtype=torch.uint8)
        weights[f"{prefix}.weight_scale"] = torch.ones(rows, cols // block, dtype=torch.uint8)
        if global_scales:
            weights[f"{prefix}.weight_scale_2"] = torch.tensor(1.0)
            weights[f"{prefix}.input_scale"] = torch.tensor(1.0)
    for key in drop:
        del weights[key]
    return weights


def _narrow(expert: dict[str, torch.Tensor], *keys: str) -> dict[str, torch.Tensor]:
    """``expert`` with the block scales ``keys`` of a 32-input block (MXFP4's E8M0 width)."""
    return {**expert, **{k: _expert(int(k.split(".", 1)[0]), block=32)[k] for k in keys}}


def _load(method, module, weights, mode: str = "full") -> None:
    """``load_weights`` (whole experts, a partial-reload bucket, or with the EPLB shared copy of
    expert 1), or the streaming loader of expert 0."""
    if mode == "streamed":
        module.expert_size_per_partition = 1
        module._streamed_expert_slots = set()
        tensors = {
            f"{proj}_{kind}": weights.get(f"0.{proj}.{kind}")
            for proj in _SHAPES
            for kind in ("weight", "weight_scale", "weight_scale_2", "input_scale")
        }
        method.load_streaming_nvfp4_expert(module, global_expert_id=0, local_slot_id=0, **tensors)
        return
    if mode == "shared":
        module.num_experts = 2
        module.layer_load_balancer = SimpleNamespace(
            need_load_shared_weights=lambda: True, get_load_expert_ids=lambda: [1]
        )
    method.load_weights(
        module, weights, MoEWeightLoadingMode.VANILLA, allow_partial_loading=mode == "partial"
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "method_cls, block, mode",
    [
        (_RecordingMethod, 16, "full"),
        (_MxBlockMethod, 32, "full"),
        (_RecordingMethod, 16, "partial"),
        (_MxBlockMethod, 32, "partial"),
        (_TrtllmGenMethod, 16, "partial"),
    ],
    ids=["cutlass", "nvfp4_plus", "cutlass_partial", "nvfp4_plus_partial", "trtllm_gen_partial"],
)
def test_expert_in_the_method_format_loads(method_cls, block: int, mode: str) -> None:
    """No false refusal: a full load needs no input_scale (dynamic activations), and a partial
    reload may send every tensor in its own bucket, each weight without its scales."""
    method = method_cls()
    module = _module(scaling_vector_size=block)
    expert = _expert(block=block, global_scales=method.checkpoint_has_global_scales)
    if mode == "partial":
        for kind in ("weight", "weight_scale", "weight_scale_2"):
            for proj in ("w1", "w3", "w2"):
                bucket = {k: v for k, v in expert.items() if k == f"0.{proj}.{kind}"}
                _load(method, module, bucket, mode)
    else:
        _load(method, module, {k: v for k, v in expert.items() if "input_scale" not in k})
    assert set(method.written) == {"w3_w1", "w2"}
    assert set(method.loaded) == {"w3_w1", "w2"}
    if mode == "partial" and method.checkpoint_has_global_scales:
        assert sorted(module.tmp_weight_scale_2[0]) == ["w1", "w2", "w3"]


_NARROW_W1 = r"0\.w1\.weight_scale has shape \(32, 2\)"
_NARROW_SECOND = r"1\.w1\.weight_scale has shape \(32, 2\)"


def _second_expert_narrow() -> dict[str, torch.Tensor]:
    return {**_expert(0), **_narrow(_expert(1), "1.w1.weight_scale")}


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "method_cls, block, num_experts, weights, mode, refused",
    [
        # The MTP block of an NVFP4 DeepSeek-V4 export: 32-input E8M0 block scales and no
        # global scales, configured as an NVFP4 layer; the message names layer and format.
        (
            _RecordingMethod, 16, 1, _expert(block=32, global_scales=False), "full",
            r"MoE layer 61: " + _NARROW_W1 + r"; _RecordingMethod expects one scale per 16 "
            r"inputs, 4 columns for 64 inputs\. The checkpoint stores",
        ),
        (
            _RecordingMethod, 16, 1, _expert(drop=("0.w2.weight_scale",)), "full",
            "has no 0.w2.weight_scale; _RecordingMethod needs one block scale per 16 inputs",
        ),
        (
            _RecordingMethod, 16, 1, _expert(drop=("0.w1.weight_scale_2",)), "full",
            "has no 0.w1.weight_scale_2; _RecordingMethod needs the global",
        ),
        (_MxBlockMethod, 32, 1, _expert(block=32), "full", "NVFP4_PLUS loads MXFP4 checkpoints"),
        # Every expert is checked before the first is written, the EPLB shared copies too.
        (_RecordingMethod, 16, 2, _second_expert_narrow(), "full", _NARROW_SECOND),
        (_RecordingMethod, 16, 1, _second_expert_narrow(), "shared", _NARROW_SECOND),
        # A partial-reload bucket holding a narrow block scale alone.
        (
            _RecordingMethod, 16, 1, _narrow({}, "0.w2.weight_scale"), "partial",
            r"0\.w2\.weight_scale has shape \(64, 1\);",
        ),
        (_RecordingMethod, 16, 1, _narrow(_expert(), "0.w1.weight_scale"), "streamed", _NARROW_W1),
        (
            _RecordingMethod, 16, 1, _expert(drop=("0.w2.weight_scale_2",)), "streamed",
            r"has no 0\.w2\.weight_scale_2;",
        ),
    ],
    ids=["mxfp4_expert", "no_block_scale", "no_global_scale", "nvfp4_plus_with_global_scales",
         "second_expert_narrow", "shared_expert_narrow", "partial_bucket_narrow", "streamed_narrow",
         "streamed_no_global_scale"],
)  # fmt: skip
def test_refused_load_leaves_the_weights_unchanged(
    method_cls, block: int, num_experts: int, weights, mode: str, refused: str
) -> None:
    """Regression: an expert with narrow (MXFP4) or missing block or global scales loaded."""
    method = method_cls()
    module = _module(scaling_vector_size=block, num_experts=num_experts)
    with pytest.raises(ValueError, match=refused):
        _load(method, module, weights, mode)
    assert method.written == [] and method.loaded == []
    assert not module.w3_w1_weight.any() and not module.w2_weight.any()
    assert not getattr(module, "_streamed_expert_slots", None)
    assert not hasattr(module, "local_shared_w3_w1_tensors")


@pytest.mark.cpu_only
def test_nvfp4_moe_rejects_32_element_scale_blocks() -> None:
    """Only the dense W4A16_NVFP4 Linear path dequantizes 32-element blocks; the
    MoE methods must fail before allocating weights for such a checkpoint."""
    module = SimpleNamespace(
        quant_config=QuantConfig(quant_algo=QuantAlgo.W4A16_NVFP4, group_size=32)
    )

    with pytest.raises(NotImplementedError, match="group_size=32"):
        NVFP4CutlassFusedMoEMethod().create_weights(module)


# Gate and up projections can have different weight_scale_2 values.
# Some kernels accept both alphas. Others require a single reconciled value.


class _StubNVFP4Method(NVFP4FusedMoEMethod):
    """Concrete NVFP4 method with the block-scale loaders stubbed out.

    Only the alpha bookkeeping is under test, so these never run.
    """

    def load_expert_w3_w1_weight_scale_nvfp4(self, *args, **kwargs):
        raise NotImplementedError

    def load_expert_w2_weight_scale_nvfp4(self, *args, **kwargs):
        raise NotImplementedError


class _SingleAlphaMethod(_StubNVFP4Method):
    """Stand-in for a backend whose FC1 kernel takes one alpha (e.g. Cutlass)."""

    supports_split_gate_up_weight_scale_2 = False


class _SplitAlphaMethod(_StubNVFP4Method):
    """Stand-in for a backend whose FC1 kernel takes gate and up alphas."""

    supports_split_gate_up_weight_scale_2 = True


def _expected_alpha(weight_scale_2: float, input_scale: torch.Tensor):
    # Same formula as load_expert_fc31_alpha_nvfp4 / load_expert_fc2_alpha_nvfp4.
    return 1.0 / (input_scale * (1.0 / torch.tensor(weight_scale_2)))


@pytest.mark.cpu_only
def test_equal_gate_up_scales_unchanged():
    """Equal gate/up scales: both backends produce the same single alpha."""
    tmp = {0: nvfp4_expert_scales(0.25, 0.25, 0.5), 1: nvfp4_expert_scales(0.125, 0.125, 0.5)}

    alphas = []
    for cls in (_SingleAlphaMethod, _SplitAlphaMethod):
        module = make_nvfp4_alpha_module(2)
        up_alpha = torch.zeros(2)
        cls()._reconcile_and_compute_alphas(
            module, tmp, module.fc31_alpha.data, module.fc2_alpha.data, dst_fc31_up_alpha=up_alpha
        )
        # The up half agrees with the gate half, so fc31_scale_c is unaffected.
        torch.testing.assert_close(up_alpha, module.fc31_alpha.data)
        alphas.append(module.fc31_alpha.data.clone())

    torch.testing.assert_close(alphas[0], alphas[1])
    torch.testing.assert_close(
        alphas[0],
        torch.stack(
            [
                _expected_alpha(0.25, module.fc31_input_scale.data),
                _expected_alpha(0.125, module.fc31_input_scale.data),
            ]
        ),
    )


@pytest.mark.cpu_only
def test_split_backend_keeps_both_scales():
    """A split-scale backend keeps the gate scale in fc31_alpha and the up
    scale in the separate up alpha, with no reconciliation."""
    module = make_nvfp4_alpha_module(1)
    up_alpha = torch.zeros(1)
    tmp = {0: nvfp4_expert_scales(0.25, 0.5, 0.5)}

    _SplitAlphaMethod()._reconcile_and_compute_alphas(
        module, tmp, module.fc31_alpha.data, module.fc2_alpha.data, dst_fc31_up_alpha=up_alpha
    )

    torch.testing.assert_close(
        module.fc31_alpha.data[0], _expected_alpha(0.25, module.fc31_input_scale.data)
    )
    torch.testing.assert_close(up_alpha[0], _expected_alpha(0.5, module.fc31_input_scale.data))
    assert not torch.allclose(module.fc31_alpha.data[0], up_alpha[0])


@pytest.mark.cpu_only
def test_single_alpha_backend_reconciles_and_warns(monkeypatch):
    """A backend without split support falls back to the max() reconcile and
    says so."""
    module = make_nvfp4_alpha_module(1)
    tmp = {0: nvfp4_expert_scales(0.25, 0.5, 0.5)}

    warnings = []
    monkeypatch.setattr(quantization.logger, "warning", warnings.append)
    _SingleAlphaMethod()._reconcile_and_compute_alphas(
        module, tmp, module.fc31_alpha.data, module.fc2_alpha.data
    )

    torch.testing.assert_close(
        module.fc31_alpha.data[0], _expected_alpha(0.5, module.fc31_input_scale.data)
    )
    assert len(warnings) == 1
    assert "w1_weight_scale_2 != w3_weight_scale_2" in warnings[0]


@pytest.mark.cpu_only
def test_resolve_gate_up_weight_scale_2():
    """The resolve helper reconciles only for single-alpha backends."""
    gate = torch.tensor(0.25)
    up = torch.tensor(0.5)

    split = _SplitAlphaMethod()._resolve_gate_up_weight_scale_2(gate, up)
    assert split[0] is gate and split[1] is up

    single = _SingleAlphaMethod()._resolve_gate_up_weight_scale_2(gate, up)
    torch.testing.assert_close(single[0], up)
    torch.testing.assert_close(single[1], up)

    # Equal scales are returned untouched by both.
    for cls in (_SplitAlphaMethod, _SingleAlphaMethod):
        resolved = cls()._resolve_gate_up_weight_scale_2(gate, gate)
        torch.testing.assert_close(resolved[0], gate)
        torch.testing.assert_close(resolved[1], gate)


class _LayoutModule(torch.nn.Module):
    """Provide the attributes that the NVFP4 CUTLASS and CuteDSL loaders read."""

    NUM_EXPERTS = 3
    HIDDEN = 32
    INTERMEDIATE = 64

    def __init__(self) -> None:
        super().__init__()
        self.tp_size, self.tp_rank = 1, 0
        self.hidden_size = self.HIDDEN
        self.intermediate_size_per_partition = self.INTERMEDIATE
        self.scaling_vector_size = 16
        self.is_gated_activation = True

        def param(*shape: int) -> torch.nn.Parameter:
            return torch.nn.Parameter(
                torch.zeros(self.NUM_EXPERTS, *shape, dtype=torch.int64), requires_grad=False
            )

        self.w3_w1_weight = param(2 * self.INTERMEDIATE, 4)
        self.w3_w1_weight_scale = param(2 * self.INTERMEDIATE, 1)
        self.w2_weight_scale = param(self.HIDDEN, 1)


_LAYOUT_PARTS = {
    "fc1_weight": "w3_w1_weight",
    "fc1_scale": "w3_w1_weight_scale",
    "fc2_scale": "w2_weight_scale",
}


def _roll_rows(*args: torch.Tensor) -> None:
    dst = args[-1]
    dst.copy_(dst.roll(1, dims=0))


@pytest.fixture
def roll_as_layout_ops(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replace the layout ops, which need a GPU, with a row roll.

    A second roll changes the result, as a second layout conversion does.
    """
    for name in ("_interleave_w2_weight_scale", "_interleave_w3_w1_weight_scale"):
        monkeypatch.setattr(NVFP4CutlassFusedMoEMethod, name, _roll_rows)
    for name in ("_interleave_w3_w1_weight", "_interleave_w3_w1_weight_scale_cute_dsl"):
        monkeypatch.setattr(NVFP4CuteDslFusedMoEMethod, name, staticmethod(_roll_rows))
    monkeypatch.setattr(
        NVFP4FusedMoEMethod, "process_weights_after_loading", lambda self, module: None
    )


def _load_raw_layout_part(
    method: NVFP4CutlassFusedMoEMethod,
    module: _LayoutModule,
    part: str,
    dst: torch.Tensor,
    expert: int,
    seed: int,
) -> torch.Tensor | None:
    """Load random checkpoint data for one tensor of one expert into ``dst``.

    Returns:
        The raw data of an FC2 scale in the dtype of ``dst``. ``None`` for FC1.
    """
    gen = torch.Generator().manual_seed(seed)

    def raw(rows: int, cols: int) -> torch.Tensor:
        return torch.randint(0, 100, (rows, cols), dtype=torch.uint8, generator=gen)

    inter, hidden = module.INTERMEDIATE, module.HIDDEN
    if part == "fc1_weight":
        method.load_expert_w3_w1_weight(
            module, raw(inter, 32), raw(inter, 32), dst, expert_idx=expert
        )
    elif part == "fc1_scale":
        method.load_expert_w3_w1_weight_scale_nvfp4(
            module, raw(inter, 8), raw(inter, 8), dst, expert_idx=expert
        )
    else:
        scale = raw(hidden, 8)
        method.load_expert_w2_weight_scale_nvfp4(module, scale, dst)
        return scale.view(dst.dtype)
    return None


@pytest.mark.cpu_only
@pytest.mark.usefixtures("roll_as_layout_ops")
@pytest.mark.parametrize(
    "method_cls,target",
    [
        (NVFP4CutlassFusedMoEMethod, "fc2_scale"),
        (NVFP4CuteDslFusedMoEMethod, "fc1_weight"),
        (NVFP4CuteDslFusedMoEMethod, "fc1_scale"),
        (NVFP4CuteDslFusedMoEMethod, "fc2_scale"),
    ],
)
def test_nvfp4_partial_refit_leaves_other_tensors_unchanged(
    method_cls: type[NVFP4CutlassFusedMoEMethod], target: str
) -> None:
    """Finalize converts only the tensors that a refit sends."""
    method = method_cls()
    method.block_scales_vec_size = 8
    names = tuple(_LAYOUT_PARTS.values())

    def load(module: _LayoutModule, expert: int, part: str, seed: int) -> torch.Tensor | None:
        dst = getattr(module, _LAYOUT_PARTS[part]).data[expert]
        return _load_raw_layout_part(method, module, part, dst, expert, seed)

    def full_load(changed_seed: int) -> _LayoutModule:
        module = _LayoutModule()
        raw_fc2_scales = []
        for expert in range(module.NUM_EXPERTS):
            for i, part in enumerate(_LAYOUT_PARTS):
                changed = expert == 1 and part == target
                raw = load(module, expert, part, changed_seed if changed else 10 * expert + i)
                if raw is not None:
                    raw_fc2_scales.append(raw)
        method.process_weights_after_loading(module)
        # The load and the finalize convert the FC2 scale of each expert once.
        expected = torch.stack(raw_fc2_scales).roll(1, dims=1)
        assert torch.equal(module.w2_weight_scale, expected)
        return module

    refitted, fresh = full_load(changed_seed=100), full_load(changed_seed=200)
    before = {name: getattr(refitted, name).clone() for name in names}
    load(refitted, 1, target, 200)
    method.process_weights_after_loading(refitted)
    assert any(not torch.equal(before[name], getattr(refitted, name)) for name in names)
    for name in names:
        assert torch.equal(getattr(refitted, name), getattr(fresh, name)), name
    # A second finalize without new tensors must not change the result.
    method.process_weights_after_loading(refitted)
    for name in names:
        assert torch.equal(getattr(refitted, name), getattr(fresh, name)), name


@pytest.mark.cpu_only
@pytest.mark.usefixtures("roll_as_layout_ops")
def test_nvfp4_cutedsl_finalize_of_shared_experts() -> None:
    """A shared (EPLB) FC2 scale is converted once, and FC1 is left to the hooks.

    The resident slot gets the same raw data and is the reference. The
    ``_prepare_shared_*`` hooks do the last FC1 conversion of a shared expert.
    """
    method = NVFP4CuteDslFusedMoEMethod()
    method.block_scales_vec_size = 8
    module = _LayoutModule()
    shared_names = {
        "fc1_weight": "local_shared_w3_w1_tensors",
        "fc1_scale": "local_shared_w3_w1_scale_tensors",
        "fc2_scale": "local_shared_w2_scale_tensors",
    }
    shared = {}
    for seed, (part, name) in enumerate(_LAYOUT_PARTS.items()):
        resident = getattr(module, name).data[0]
        host = torch.zeros_like(resident).unsqueeze(0)
        setattr(module, shared_names[part], host)
        shared[part] = host[0]
        for dst in (resident, shared[part]):
            _load_raw_layout_part(method, module, part, dst, expert=0, seed=seed)

    # The second finalize has no new tensors and must not change the result.
    for _ in range(2):
        method.process_weights_after_loading(module)
        assert torch.equal(shared["fc2_scale"], module.w2_weight_scale[0])
        for part in ("fc1_weight", "fc1_scale"):
            resident = getattr(module, _LAYOUT_PARTS[part])[0]
            assert not torch.equal(shared[part], resident), part
            assert torch.equal(shared[part].roll(1, dims=0), resident), part


class _B12xRefitCase:
    """Build small B12x layers, checkpoints and inputs for the real kernels."""

    NUM_EXPERTS, HIDDEN, NUM_TOKENS = 4, 256, 8
    # The kernel adds the expert outputs in any order. Two terms give the same bits
    # in each order, so the test can compare the outputs exactly.
    TOP_K = 2

    def __init__(self, quant_algo: QuantAlgo, intermediate: int) -> None:
        self.quant_algo, self.intermediate = quant_algo, intermediate

    def checkpoint(self, seed: int) -> dict[str, torch.Tensor]:
        gen = torch.Generator(device="cuda").manual_seed(seed)

        def uniform(low: float, high: float, *shape: int) -> torch.Tensor:
            return low + (high - low) * torch.rand(shape, device="cuda", generator=gen)

        fc1_input_scale, fc2_input_scale = uniform(0.001, 0.002), uniform(0.02, 0.04)
        weights = {}
        for expert in range(self.NUM_EXPERTS):
            fc1_scale, fc2_scale = uniform(0.08, 0.12), uniform(0.08, 0.12)
            for name, rows, cols in (
                ("w1", self.intermediate, self.HIDDEN),
                ("w3", self.intermediate, self.HIDDEN),
                ("w2", self.HIDDEN, self.intermediate),
            ):
                key = f"{expert}.{name}"
                weights[f"{key}.weight"] = torch.randint(
                    0, 256, (rows, cols // 2), dtype=torch.uint8, device="cuda", generator=gen
                )
                block_scale = uniform(0.25, 1.25, rows, cols // 16)
                weights[f"{key}.weight_scale"] = block_scale.to(torch.float8_e4m3fn)
                weights[f"{key}.weight_scale_2"] = fc2_scale if name == "w2" else fc1_scale
                if self.quant_algo == QuantAlgo.NVFP4:
                    weights[f"{key}.input_scale"] = (
                        fc2_input_scale if name == "w2" else fc1_input_scale
                    )
        return weights

    def layer(
        self, weights: dict[str, torch.Tensor]
    ) -> FlashinferCutedslNvfp4Impl | FlashinferCutedslW4a16Nvfp4Impl:
        """Do a full load of ``weights`` into a new layer."""
        w4a16 = self.quant_algo == QuantAlgo.W4A16_NVFP4
        leaf_cls = FlashinferCutedslW4a16Nvfp4Impl if w4a16 else FlashinferCutedslNvfp4Impl
        layer = leaf_cls(
            routing_method=RenormalizeMoeRoutingMethod(top_k=self.TOP_K),
            num_experts=self.NUM_EXPERTS,
            hidden_size=self.HIDDEN,
            intermediate_size=self.intermediate,
            dtype=torch.bfloat16,
            model_config=ModelConfig(
                quant_config=QuantConfig(quant_algo=self.quant_algo),
                max_num_tokens=self.NUM_TOKENS,
                use_cuda_graph=True,
            ),
        ).cuda()
        layer.load_weights([dict(weights)])
        layer.post_load_weights()
        return layer

    def run_context(self) -> MoERunContext:
        gen = torch.Generator(device="cuda").manual_seed(7)
        shape = (self.NUM_TOKENS, self.TOP_K)
        experts = torch.arange(self.NUM_TOKENS * self.TOP_K, device="cuda", dtype=torch.int32)
        return MoERunContext(
            x=torch.randn(self.NUM_TOKENS, self.HIDDEN, device="cuda", generator=gen).bfloat16(),
            x_sf=None,
            token_selected_experts=(experts % self.NUM_EXPERTS).view(shape),
            token_final_scales=torch.full(shape, 0.5, device="cuda"),
            output_dtype=torch.bfloat16,
            comm_plan=MoECommPlan(
                input_sf_swizzled=True,
                enable_alltoall=False,
                moe_output=None,
                payload_in_workspace=False,
            ),
        )


@pytest.mark.skipif(
    not torch.cuda.is_available() or not is_sm_120f(), reason="The B12x kernels need SM120 or SM121"
)
@pytest.mark.parametrize(
    "quant_algo,intermediate,inference",
    [
        (QuantAlgo.W4A16_NVFP4, 256, True),
        # FlashInfer pads these sizes and keeps the padded copies. It makes the
        # copies for 192 only at the first run.
        (QuantAlgo.NVFP4, 128, True),
        (QuantAlgo.NVFP4, 192, True),
        (QuantAlgo.NVFP4, 128, False),
    ],
)
def test_b12x_refit_updates_captured_graph(
    quant_algo: QuantAlgo, intermediate: int, inference: bool
) -> None:
    """A graph that was captured before the refits gives the output of a new load.

    Two full refits use different weights. The last refit sends only the FC2
    weight and block scales of one expert.
    """
    with torch.inference_mode() if inference else torch.no_grad():
        case = _B12xRefitCase(quant_algo, intermediate)
        ctx = case.run_context()
        weights = case.checkpoint(seed=0)
        layer = case.layer(weights)
        old_output = layer.run_moe(ctx).clone()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            graph_output = layer.run_moe(ctx)
        wrapper, live = layer.b12x_wrapper, layer._b12x_weights
        folded = getattr(wrapper, "_folded_w1_alpha", None)
        views = wrapper._weight_views
        if intermediate == 192:
            assert views.legacy_materialized
            assert views._padded_w13_sf_storage is not None

        other = case.checkpoint(seed=3)
        one_expert = {key: other[key] for key in ("0.w2.weight", "0.w2.weight_scale")}
        hooks = []
        for update in (case.checkpoint(seed=1), case.checkpoint(seed=2), one_expert):
            weights = {**weights, **update}
            expected = case.layer(weights).run_moe(ctx).clone()
            assert torch.isfinite(expected).all() and not torch.equal(old_output, expected)

            refit_moe_in_buckets(layer, [update])
            graph.replay()
            assert torch.equal(graph_output, expected)
            assert torch.equal(layer.run_moe(ctx), expected)
            assert layer.b12x_wrapper is wrapper and layer._b12x_weights is live
            assert wrapper._weight_views is views
            if folded is not None:
                assert wrapper._folded_w1_alpha is folded
            old_output = expected
            # A leaked cache eviction hook is a weak reference to a live tensor.
            counts = {name: weakref.getweakrefcount(t) for name, t in live.items()}
            if folded is not None:
                counts["folded"] = weakref.getweakrefcount(folded)
            hooks.append(counts)
        assert hooks[0] == hooks[1] == hooks[2]

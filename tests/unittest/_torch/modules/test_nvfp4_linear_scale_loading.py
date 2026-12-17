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
"""CPU unit tests for NVFP4LinearMethod scale validation and partial refit."""

from __future__ import annotations

import pytest
import torch

import tensorrt_llm.quantization.utils.fp4_utils as fp4_utils
from tensorrt_llm._torch.modules.linear import (
    Linear,
    NVFP4ARCLinearMethod,
    WeightMode,
    WeightsLoadingConfig,
)
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.quantization.mode import QuantAlgo

pytestmark = pytest.mark.cpu_only

_SENTINEL = -999.0


@pytest.fixture
def cpu_nvfp4_ops(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep shards on CPU and use the native block scale operators."""
    orig_load_shard = Linear.load_shard

    def _cpu_load_shard(
        self: Linear,
        weights: torch.Tensor,
        label: str | None = None,
        device: torch.device = torch.device("cpu"),
        **kwargs: object,
    ) -> torch.Tensor:
        return orig_load_shard(self, weights, label=label, device=self.weight.device, **kwargs)

    monkeypatch.setattr(Linear, "load_shard", _cpu_load_shard)


def _make_nvfp4_linear(
    weight_mode: WeightMode = WeightMode.VANILLA,
    *,
    in_features: int = 32,
    out_features: int | None = None,
    bias: bool = False,
    quant_algo: QuantAlgo = QuantAlgo.NVFP4,
    force_dynamic_quantization: bool = False,
) -> Linear:
    if out_features is None:
        if weight_mode == WeightMode.FUSED_QKV_LINEAR:
            out_features = 96
        elif weight_mode == WeightMode.FUSED_GATE_UP_LINEAR:
            out_features = 128
        else:
            out_features = 32

    shard_mapping = None
    if weight_mode == WeightMode.FUSED_QKV_LINEAR:
        shard_size = out_features // 3
        shard_mapping = {
            "q": (0, shard_size),
            "k": (shard_size, shard_size),
            "v": (2 * shard_size, shard_size),
        }
    elif weight_mode == WeightMode.FUSED_GATE_UP_LINEAR:
        shard_size = out_features // 2
        shard_mapping = {
            "gate": (0, shard_size),
            "up": (shard_size, shard_size),
        }

    linear = Linear(
        in_features=in_features,
        out_features=out_features,
        bias=bias,
        dtype=torch.bfloat16,
        quant_config=QuantConfig(quant_algo=quant_algo),
        weights_loading_config=WeightsLoadingConfig(weight_mode=weight_mode),
        fused_weight_shard_indices_mapping=shard_mapping,
        force_dynamic_quantization=force_dynamic_quantization,
    )
    # Seed uninitialized Parameters with a sentinel to detect silent bypass.
    for name in ("input_scale", "inv_input_scale", "alpha", "weight_scale_2"):
        param = getattr(linear, name, None)
        if param is not None:
            param.data.fill_(_SENTINEL)
    return linear


def _make_weight_dicts(
    linear: Linear,
    *,
    include_weight: bool = True,
    include_weight_scale: bool = True,
    include_weight_scale_2: bool = True,
    include_input_scale: bool = True,
    include_bias: bool = False,
    input_scale_val: float = 0.25,
    weight_scale_2_val: float = 0.5,
    weight_fill: int = 3,
    ws_fill: float = 1.0,
    bias_fill: float = 1.5,
) -> list[dict[str, torch.Tensor]]:
    weight_mode = linear.weights_loading_config.weight_mode
    shard_keys = list(weight_mode.shard_keys) if weight_mode != WeightMode.VANILLA else [None]
    in_features = getattr(linear, "in_features_with_residual", linear.in_features)
    packed_k = in_features // 2
    sf_k = in_features // linear.scaling_vector_size

    dicts: list[dict[str, torch.Tensor]] = []
    for idx, key in enumerate(shard_keys):
        shard_rows = (
            linear.fused_weight_shard_indices_mapping[key][1]
            if key is not None
            else linear.out_features
        )
        entry: dict[str, torch.Tensor] = {}
        if include_weight:
            entry["weight"] = torch.full(
                (shard_rows, packed_k), weight_fill + idx, dtype=torch.uint8
            )
        if include_weight_scale:
            entry["weight_scale"] = torch.full(
                (shard_rows, sf_k), ws_fill + idx, dtype=torch.float8_e4m3fn
            )
        if include_weight_scale_2:
            entry["weight_scale_2"] = torch.tensor(weight_scale_2_val, dtype=torch.float32)
        if include_input_scale:
            entry["input_scale"] = torch.tensor(input_scale_val, dtype=torch.float32)
        if include_bias and linear.bias is not None:
            entry["bias"] = torch.full((shard_rows,), bias_fill + idx, dtype=linear.dtype)
        if isinstance(linear.quant_method, NVFP4ARCLinearMethod) and idx == 0:
            entry["reorder_index"] = torch.arange(linear.residual_dim, dtype=torch.int16)
        dicts.append(entry)
    return dicts


@pytest.mark.parametrize(
    "weight_mode",
    [
        WeightMode.VANILLA,
        WeightMode.FUSED_QKV_LINEAR,
        WeightMode.FUSED_GATE_UP_LINEAR,
    ],
)
@pytest.mark.parametrize("allow_partial_loading", [False, True])
def test_static_nvfp4_missing_input_scale_raises_and_stays_rejected(
    cpu_nvfp4_ops: None,
    weight_mode: WeightMode,
    allow_partial_loading: bool,
) -> None:
    linear = _make_nvfp4_linear(weight_mode)
    weights = _make_weight_dicts(linear, include_input_scale=False)

    if allow_partial_loading:
        linear.load_weights(weights, allow_partial_loading=True)
        with pytest.raises(ValueError, match="input_scale.*force_dynamic_quantization=True"):
            linear.process_weights_after_loading()
    else:
        with pytest.raises(ValueError, match="input_scale.*force_dynamic_quantization=True"):
            linear.load_weights(weights, allow_partial_loading=False)

    # Uninitialized sentinels remain untouched and a second finalize still fails.
    assert linear.input_scale.item() == _SENTINEL
    assert linear.alpha.item() == _SENTINEL
    assert linear.weight_scale_2.item() == _SENTINEL
    expected_second_match = (
        "input_scale.*force_dynamic_quantization=True"
        if allow_partial_loading
        else r"Missing NVFP4 'weight_scale'"
    )
    with pytest.raises(ValueError, match=expected_second_match):
        linear.process_weights_after_loading()

    # In partial mode, sending the missing input_scale recovers cleanly.
    if allow_partial_loading:
        patch_dicts = [{"input_scale": torch.tensor(0.25, dtype=torch.float32)}] + [
            {} for _ in weights[1:]
        ]
        linear.load_weights(patch_dicts, allow_partial_loading=True)
        linear.process_weights_after_loading()
        torch.testing.assert_close(linear.input_scale, torch.tensor([4.0]))
        torch.testing.assert_close(linear.inv_input_scale, torch.tensor([4.0 / 6.0]))
        torch.testing.assert_close(linear.alpha, torch.tensor([0.125]))
        assert linear.scalar_alpha == pytest.approx(0.125)
        torch.testing.assert_close(linear.weight_scale_2, torch.tensor([0.5]))


@pytest.mark.parametrize(
    "weight_mode",
    [
        WeightMode.VANILLA,
        WeightMode.FUSED_QKV_LINEAR,
        WeightMode.FUSED_GATE_UP_LINEAR,
    ],
)
def test_dynamic_nvfp4_allows_missing_input_scale_but_requires_weight_scale_2(
    cpu_nvfp4_ops: None, weight_mode: WeightMode
) -> None:
    linear = _make_nvfp4_linear(weight_mode, force_dynamic_quantization=True)
    weights = _make_weight_dicts(linear, include_input_scale=False, weight_scale_2_val=0.75)
    linear.load_weights(weights, allow_partial_loading=False)
    torch.testing.assert_close(linear.weight_scale_2, torch.tensor([0.75]))
    assert not hasattr(linear, "tmp_nvfp4_weight_scale_2_list")

    # Dynamic quantization still requires weight_scale_2.
    missing_ws2_linear = _make_nvfp4_linear(weight_mode, force_dynamic_quantization=True)
    with pytest.raises(ValueError, match="weight_scale_2"):
        missing_ws2_linear.load_weights(
            _make_weight_dicts(
                missing_ws2_linear,
                include_input_scale=False,
                include_weight_scale_2=False,
            ),
            allow_partial_loading=False,
        )

    # Reject input_scale without weight_scale_2 with ValueError.
    reverse_linear = _make_nvfp4_linear(weight_mode, force_dynamic_quantization=True)
    reverse_linear.load_weights(
        _make_weight_dicts(
            reverse_linear,
            include_input_scale=True,
            include_weight_scale_2=False,
        ),
        allow_partial_loading=True,
    )
    with pytest.raises(ValueError, match="input_scale.*weight_scale_2"):
        reverse_linear.process_weights_after_loading()


def test_w4a16_nvfp4_allows_missing_input_scale_and_requires_weight_scale_2(
    cpu_nvfp4_ops: None,
) -> None:
    linear = _make_nvfp4_linear(WeightMode.VANILLA, quant_algo=QuantAlgo.W4A16_NVFP4)
    weights = _make_weight_dicts(linear, include_input_scale=False, weight_scale_2_val=0.375)
    linear.load_weights(weights, allow_partial_loading=False)
    assert linear.input_scale is None
    assert linear.alpha is None
    torch.testing.assert_close(linear.weight_scale_2, torch.tensor([0.375]))

    missing_ws2 = _make_nvfp4_linear(WeightMode.VANILLA, quant_algo=QuantAlgo.W4A16_NVFP4)
    with pytest.raises(ValueError, match="weight_scale_2"):
        missing_ws2.load_weights(
            _make_weight_dicts(
                missing_ws2,
                include_input_scale=False,
                include_weight_scale_2=False,
            ),
            allow_partial_loading=False,
        )


@pytest.mark.parametrize("force_dynamic", [False, True])
def test_nvfp4_arc_rejects_missing_input_scale_with_arc_message(
    cpu_nvfp4_ops: None, force_dynamic: bool
) -> None:
    linear = _make_nvfp4_linear(
        WeightMode.VANILLA,
        quant_algo=QuantAlgo.NVFP4_ARC,
        force_dynamic_quantization=force_dynamic,
    )
    assert isinstance(linear.quant_method, NVFP4ARCLinearMethod)
    weights = _make_weight_dicts(linear, include_input_scale=False)

    with pytest.raises(
        ValueError,
        match="NVFP4ARCLinearMethod.*does not support force_dynamic_quantization=True",
    ):
        linear.load_weights(weights, allow_partial_loading=False)

    # Providing input_scale succeeds.
    good_weights = _make_weight_dicts(
        linear, include_input_scale=True, input_scale_val=0.5, weight_scale_2_val=0.25
    )
    linear.load_weights(good_weights, allow_partial_loading=False)
    torch.testing.assert_close(linear.input_scale, torch.tensor([2.0]))
    torch.testing.assert_close(linear.alpha, torch.tensor([0.125]))


@pytest.mark.parametrize(
    "weight_mode",
    [
        WeightMode.VANILLA,
        WeightMode.FUSED_QKV_LINEAR,
        WeightMode.FUSED_GATE_UP_LINEAR,
    ],
)
def test_calibrated_partial_refit_allows_bias_noop_and_block_scale_updates(
    cpu_nvfp4_ops: None, weight_mode: WeightMode
) -> None:
    linear = _make_nvfp4_linear(weight_mode, bias=True)
    linear.load_weights(
        _make_weight_dicts(
            linear,
            include_bias=True,
            input_scale_val=0.25,
            weight_scale_2_val=0.5,
            bias_fill=1.0,
        ),
        allow_partial_loading=False,
    )

    # Untouched calibrated module finalizes as a no-op.
    linear.process_weights_after_loading()
    torch.testing.assert_close(linear.input_scale, torch.tensor([4.0]))
    torch.testing.assert_close(linear.alpha, torch.tensor([0.125]))

    # Bias-only partial refit succeeds without resending scales.
    bias_only = _make_weight_dicts(
        linear,
        include_weight=False,
        include_weight_scale=False,
        include_weight_scale_2=False,
        include_input_scale=False,
        include_bias=True,
        bias_fill=7.0,
    )
    linear.load_weights(bias_only, allow_partial_loading=True)
    linear.process_weights_after_loading()
    assert linear.bias[0].item() == pytest.approx(7.0)
    torch.testing.assert_close(linear.alpha, torch.tensor([0.125]))

    # Per-block weight_scale-only partial refit succeeds when all shards arrive.
    ws_only = _make_weight_dicts(
        linear,
        include_weight=False,
        include_weight_scale=True,
        include_weight_scale_2=False,
        include_input_scale=False,
        ws_fill=2.0,
    )
    linear.load_weights(ws_only, allow_partial_loading=True)
    linear.process_weights_after_loading()
    expected_ws = torch.ops.trtllm.block_scale_interleave(
        torch.cat([d["weight_scale"] for d in ws_only], dim=0).view(fp4_utils.float4_sf_dtype)
    )
    assert torch.equal(linear.weight_scale.data, expected_ws)
    torch.testing.assert_close(linear.alpha, torch.tensor([0.125]))

    # Static module rejects weight_scale_2 without input_scale during partial refit
    # and preserves calibrated live scales.
    ws2_only = _make_weight_dicts(
        linear,
        include_weight=False,
        include_weight_scale=False,
        include_weight_scale_2=True,
        include_input_scale=False,
        weight_scale_2_val=9.0,
    )
    linear.load_weights(ws2_only, allow_partial_loading=True)
    with pytest.raises(ValueError, match="input_scale"):
        linear.process_weights_after_loading()
    torch.testing.assert_close(linear.weight_scale_2, torch.tensor([0.5]))
    torch.testing.assert_close(linear.alpha, torch.tensor([0.125]))


def test_calibrated_fused_qkv_kv_scale_only_partial_refit(
    cpu_nvfp4_ops: None,
) -> None:
    linear = _make_nvfp4_linear(WeightMode.FUSED_QKV_LINEAR)
    linear.load_weights(_make_weight_dicts(linear), allow_partial_loading=False)

    # k_scale + v_scale only refit updates kv_scales and inv_kv_scales.
    linear.load_weights(
        [
            {},
            {"k_scale": torch.tensor(2.0, dtype=torch.float32)},
            {"v_scale": torch.tensor(4.0, dtype=torch.float32)},
        ],
        allow_partial_loading=True,
    )
    linear.process_weights_after_loading()
    torch.testing.assert_close(linear.kv_scales, torch.tensor([1.0, 2.0, 4.0], dtype=torch.float32))
    torch.testing.assert_close(
        linear.inv_kv_scales,
        torch.tensor([1.0, 0.5, 0.25], dtype=torch.float32),
    )

    # Mismatched k_scale without v_scale raises ValueError before mutation.
    linear.load_weights(
        [{}, {"k_scale": torch.tensor(8.0, dtype=torch.float32)}, {}],
        allow_partial_loading=True,
    )
    with pytest.raises(ValueError, match="k_scale and v_scale"):
        linear.process_weights_after_loading()
    torch.testing.assert_close(linear.kv_scales, torch.tensor([1.0, 2.0, 4.0], dtype=torch.float32))


def test_calibrated_fused_incomplete_block_scales_rejected(
    cpu_nvfp4_ops: None,
) -> None:
    linear = _make_nvfp4_linear(WeightMode.FUSED_QKV_LINEAR)
    linear.load_weights(_make_weight_dicts(linear), allow_partial_loading=False)

    # Sending only q weight_scale without k/v must fail cleanly.
    full = _make_weight_dicts(
        linear,
        include_weight=False,
        include_weight_scale=True,
        include_weight_scale_2=False,
        include_input_scale=False,
    )
    linear.load_weights([full[0], {}, {}], allow_partial_loading=True)
    with pytest.raises(ValueError, match="missing \\['k', 'v'\\]"):
        linear.process_weights_after_loading()


def test_swiglu_interleave_does_not_reinterleave_weights_on_block_scale_only_refit(
    cpu_nvfp4_ops: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    linear = _make_nvfp4_linear(WeightMode.FUSED_GATE_UP_LINEAR, in_features=64, out_features=256)
    monkeypatch.setattr(linear, "can_use_cute_dsl_nvfp4_swiglu_blackwell", lambda: True)

    packed_k = linear.in_features // 2
    sf_k = linear.in_features // linear.scaling_vector_size
    gate_w0 = torch.full((64, packed_k), 11, dtype=torch.uint8)
    gate_w1 = torch.full((64, packed_k), 12, dtype=torch.uint8)
    up_w0 = torch.full((64, packed_k), 21, dtype=torch.uint8)
    up_w1 = torch.full((64, packed_k), 22, dtype=torch.uint8)
    gate_w = torch.cat([gate_w0, gate_w1], dim=0)
    up_w = torch.cat([up_w0, up_w1], dim=0)

    gate_ws0 = torch.full((64, sf_k), 1.0, dtype=torch.float8_e4m3fn)
    gate_ws1 = torch.full((64, sf_k), 1.5, dtype=torch.float8_e4m3fn)
    up_ws0 = torch.full((64, sf_k), 2.0, dtype=torch.float8_e4m3fn)
    up_ws1 = torch.full((64, sf_k), 2.5, dtype=torch.float8_e4m3fn)
    gate_ws = torch.cat([gate_ws0, gate_ws1], dim=0)
    up_ws = torch.cat([up_ws0, up_ws1], dim=0)
    linear.load_weights(
        [
            {
                "weight": gate_w,
                "weight_scale": gate_ws,
                "weight_scale_2": torch.tensor(0.5),
                "input_scale": torch.tensor(0.25),
            },
            {
                "weight": up_w,
                "weight_scale": up_ws,
                "weight_scale_2": torch.tensor(0.5),
                "input_scale": torch.tensor(0.25),
            },
        ],
        allow_partial_loading=False,
    )

    # Initial load interleaves 64-row blocks as [up_0 | gate_0 | up_1 | gate_1].
    expected_weight = torch.cat([up_w0, gate_w0, up_w1, gate_w1], dim=0)
    assert torch.equal(linear.weight.data, expected_weight)
    expected_ws_v1 = torch.ops.trtllm.block_scale_interleave(
        torch.cat([up_ws0, gate_ws0, up_ws1, gate_ws1], dim=0).view(fp4_utils.float4_sf_dtype)
    )
    assert torch.equal(linear.weight_scale.data, expected_ws_v1)

    # Repeated no-op finalize must not re-interleave either tensor.
    linear.process_weights_after_loading()
    assert torch.equal(linear.weight.data, expected_weight)
    assert torch.equal(linear.weight_scale.data, expected_ws_v1)

    # Block-scale-only partial refit interleaves weight_scale without touching weight.
    gate_ws_v2_0 = torch.full((64, sf_k), 3.0, dtype=torch.float8_e4m3fn)
    gate_ws_v2_1 = torch.full((64, sf_k), 3.5, dtype=torch.float8_e4m3fn)
    up_ws_v2_0 = torch.full((64, sf_k), 4.0, dtype=torch.float8_e4m3fn)
    up_ws_v2_1 = torch.full((64, sf_k), 4.5, dtype=torch.float8_e4m3fn)
    linear.load_weights(
        [
            {"weight_scale": torch.cat([gate_ws_v2_0, gate_ws_v2_1], dim=0)},
            {"weight_scale": torch.cat([up_ws_v2_0, up_ws_v2_1], dim=0)},
        ],
        allow_partial_loading=True,
    )
    linear.process_weights_after_loading()
    assert torch.equal(linear.weight.data, expected_weight)
    expected_ws_v2 = torch.ops.trtllm.block_scale_interleave(
        torch.cat([up_ws_v2_0, gate_ws_v2_0, up_ws_v2_1, gate_ws_v2_1], dim=0).view(
            fp4_utils.float4_sf_dtype
        )
    )
    assert torch.equal(linear.weight_scale.data, expected_ws_v2)

    # Reject incomplete gate-only partial refit until up arrives, and protect staged gate
    # against sender IPC buffer reuse before up arrives.
    gate_w_v2_0 = torch.full((64, packed_k), 31, dtype=torch.uint8)
    gate_w_v2_1 = torch.full((64, packed_k), 32, dtype=torch.uint8)
    up_w_v2_0 = torch.full((64, packed_k), 41, dtype=torch.uint8)
    up_w_v2_1 = torch.full((64, packed_k), 42, dtype=torch.uint8)
    gate_w_v2_buf = torch.cat([gate_w_v2_0, gate_w_v2_1], dim=0)
    up_w_v2_buf = torch.cat([up_w_v2_0, up_w_v2_1], dim=0)
    linear.load_weights([{"weight": gate_w_v2_buf}, {}], allow_partial_loading=True)
    gate_w_v2_buf.fill_(99)
    with pytest.raises(ValueError, match="missing \\['up'\\]"):
        linear.process_weights_after_loading()
    assert torch.equal(linear.weight.data, expected_weight)
    linear.load_weights([{}, {"weight": up_w_v2_buf}], allow_partial_loading=True)
    linear.process_weights_after_loading()
    expected_weight_v2 = torch.cat([up_w_v2_0, gate_w_v2_0, up_w_v2_1, gate_w_v2_1], dim=0)
    assert torch.equal(linear.weight.data, expected_weight_v2)

    # Abandon a gate-only update. The next refit skips this layer.
    linear.load_weights([{"weight": gate_w}, {}], allow_partial_loading=True)
    linear.pre_reload_weights()
    linear.process_weights_after_loading()
    assert torch.equal(linear.weight.data, expected_weight_v2)


def test_aborted_refit_staging_cleared_by_pre_reload_and_full_reload(
    cpu_nvfp4_ops: None,
) -> None:
    linear = _make_nvfp4_linear(WeightMode.VANILLA, bias=True)
    linear.load_weights(
        _make_weight_dicts(
            linear,
            include_bias=True,
            input_scale_val=0.25,
            weight_scale_2_val=0.5,
            bias_fill=2.0,
        ),
        allow_partial_loading=False,
    )

    # Aborted partial refit leaves stale input_scale staged.
    linear.load_weights(
        [{"input_scale": torch.tensor(0.125, dtype=torch.float32)}],
        allow_partial_loading=True,
    )
    assert hasattr(linear, "tmp_nvfp4_input_scales_list")

    # Full reload missing input_scale must reject without reading stale staging
    # and without mutating calibrated bias/weight.
    bad_full = _make_weight_dicts(
        linear, include_input_scale=False, include_bias=True, bias_fill=99.0
    )
    with pytest.raises(ValueError, match="input_scale"):
        linear.load_weights(bad_full, allow_partial_loading=False)
    assert linear.bias[0].item() == pytest.approx(2.0)

    # pre_reload_weights clears stale staging cleanly before the next refit.
    linear.pre_reload_weights()
    assert not hasattr(linear, "tmp_nvfp4_input_scales_list")
    linear.process_weights_after_loading()
    torch.testing.assert_close(linear.input_scale, torch.tensor([4.0]))

    # A valid full reload also clears conflicting stale partial staging.
    linear.load_weights(
        [{"input_scale": torch.tensor(0.99, dtype=torch.float32)}],
        allow_partial_loading=True,
    )
    linear.load_weights(
        _make_weight_dicts(
            linear,
            include_bias=True,
            input_scale_val=0.5,
            weight_scale_2_val=0.25,
            bias_fill=5.0,
        ),
        allow_partial_loading=False,
    )
    assert not hasattr(linear, "tmp_nvfp4_input_scales_list")
    torch.testing.assert_close(linear.input_scale, torch.tensor([2.0]))
    torch.testing.assert_close(linear.weight_scale_2, torch.tensor([0.25]))
    torch.testing.assert_close(linear.alpha, torch.tensor([0.125]))


def test_pre_reload_rebuilt_weight_scale_requires_reload(
    cpu_nvfp4_ops: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    linear = _make_nvfp4_linear(WeightMode.VANILLA)
    linear.load_weights(_make_weight_dicts(linear), allow_partial_loading=False)

    # Simulate LinearMethodBase.pre_reload_weights rebuilding weight_scale on CPU.
    def _cpu_rebuild_pre_reload(self, module: Linear) -> None:
        for name, meta in module.rebuild_tensor_metadata.items():
            module.register_parameter(
                name,
                torch.nn.Parameter(
                    torch.empty_like(meta["meta"], device="cpu"),
                    requires_grad=False,
                ),
            )

    monkeypatch.setattr(
        "tensorrt_llm._torch.modules.linear.LinearMethodBase.pre_reload_weights",
        _cpu_rebuild_pre_reload,
    )
    linear.rebuild_tensor_metadata = {
        "weight_scale": {"meta": torch.empty_like(linear.weight_scale, device="meta")}
    }
    linear.pre_reload_weights()
    with pytest.raises(ValueError, match=r"'weight_scale'"):
        linear.process_weights_after_loading()


def test_vanilla_failed_block_scale_copy_still_blocks_global_scale_finalize(
    cpu_nvfp4_ops: None,
) -> None:
    linear = _make_nvfp4_linear(WeightMode.VANILLA)
    # Wrong weight_scale shape (pads to 128x8 != 128x4) triggers copy failure.
    bad_ws = torch.ones((2, 5), dtype=torch.float8_e4m3fn)
    with pytest.raises(RuntimeError):
        linear.load_weights([{"weight_scale": bad_ws}], allow_partial_loading=True)

    # Sending global scales alone must not bypass the missing block scale.
    linear.load_weights(
        [
            {
                "input_scale": torch.tensor(0.25, dtype=torch.float32),
                "weight_scale_2": torch.tensor(0.5, dtype=torch.float32),
            }
        ],
        allow_partial_loading=True,
    )
    with pytest.raises(ValueError, match=r"'weight_scale'"):
        linear.process_weights_after_loading()


def test_fused_failed_bucket_preserves_prior_valid_partial_bucket(
    cpu_nvfp4_ops: None,
) -> None:
    linear = _make_nvfp4_linear(WeightMode.FUSED_QKV_LINEAR)
    full = _make_weight_dicts(linear)

    # Bucket 1: valid q shard.
    linear.load_weights([full[0], {}, {}], allow_partial_loading=True)

    # Bucket 2: malformed k weight_scale dtype fails without discarding q staging.
    bad_k = dict(full[1])
    bad_k["weight_scale"] = torch.ones_like(full[1]["weight_scale"], dtype=torch.float32)
    with pytest.raises(AssertionError):
        linear.load_weights([{}, bad_k, {}], allow_partial_loading=True)

    # Retrying with corrected k and v completes finalization using staged q.
    linear.load_weights([{}, full[1], full[2]], allow_partial_loading=True)
    linear.process_weights_after_loading()
    torch.testing.assert_close(linear.input_scale, torch.tensor([4.0]))
    torch.testing.assert_close(linear.weight_scale_2, torch.tensor([0.5]))


@pytest.mark.parametrize("allow_partial_loading", [False, True])
def test_mismatched_shard_scales_raise_value_error(
    cpu_nvfp4_ops: None, allow_partial_loading: bool
) -> None:
    linear = _make_nvfp4_linear(WeightMode.FUSED_QKV_LINEAR)
    weights = _make_weight_dicts(linear)
    weights[1]["input_scale"] = torch.tensor(0.99, dtype=torch.float32)

    if allow_partial_loading:
        linear.load_weights(weights, allow_partial_loading=True)
        with pytest.raises(ValueError, match="input_scale mismatch across shards"):
            linear.process_weights_after_loading()
    else:
        with pytest.raises(ValueError, match="input_scale mismatch across shards"):
            linear.load_weights(weights, allow_partial_loading=False)


@pytest.mark.parametrize(
    "weight_mode",
    [
        WeightMode.VANILLA,
        WeightMode.FUSED_GATE_UP_LINEAR,
    ],
)
def test_full_load_missing_weight_scale_rejects_before_mutation(
    cpu_nvfp4_ops: None, weight_mode: WeightMode
) -> None:
    linear = _make_nvfp4_linear(weight_mode)
    linear.weight.data.fill_(77)
    before = linear.weight.data.clone()

    weights = _make_weight_dicts(linear, include_weight_scale=False)
    with pytest.raises(ValueError, match=r"'weight_scale'"):
        linear.load_weights(weights, allow_partial_loading=False)
    assert torch.equal(linear.weight.data, before)


def test_fused_qkv_full_load_validation_edges(
    cpu_nvfp4_ops: None,
) -> None:
    linear = _make_nvfp4_linear(WeightMode.FUSED_QKV_LINEAR)
    linear.weight.data.fill_(55)
    before = linear.weight.data.clone()

    # Omitting weight_scale on only the k shard names ['k'].
    missing_k = _make_weight_dicts(linear)
    del missing_k[1]["weight_scale"]
    with pytest.raises(ValueError, match=r"Missing NVFP4 'weight_scale' for shards \['k'\]"):
        linear.load_weights(missing_k, allow_partial_loading=False)
    assert torch.equal(linear.weight.data, before)

    # Fewer than 3 shard dicts raises expected-count error.
    with pytest.raises(ValueError, match="Expected at least 3 weight dicts"):
        linear.load_weights(_make_weight_dicts(linear)[:2], allow_partial_loading=False)
    assert torch.equal(linear.weight.data, before)

    # Full load with k_scale without v_scale raises before mutating weight.
    unpaired_kv = _make_weight_dicts(linear)
    unpaired_kv[1]["k_scale"] = torch.tensor(2.0, dtype=torch.float32)
    with pytest.raises(ValueError, match="k_scale and v_scale"):
        linear.load_weights(unpaired_kv, allow_partial_loading=False)
    assert torch.equal(linear.weight.data, before)


def test_partial_refit_clones_staged_scales_against_buffer_reuse(
    cpu_nvfp4_ops: None,
) -> None:
    linear = _make_nvfp4_linear(WeightMode.FUSED_QKV_LINEAR)
    full = _make_weight_dicts(
        linear,
        input_scale_val=0.25,
        weight_scale_2_val=0.5,
        ws_fill=1.0,
    )
    orig_q_ws = full[0]["weight_scale"].clone()
    q_bucket = {
        "weight": full[0]["weight"],
        "weight_scale": full[0]["weight_scale"],
        "input_scale": full[0]["input_scale"],
        "weight_scale_2": full[0]["weight_scale_2"],
    }
    k_scale_buf = torch.tensor(2.0, dtype=torch.float32)

    # Bucket 1 delivers q shard + scalar scales + k_scale.
    linear.load_weights([q_bucket, {"k_scale": k_scale_buf}, {}], allow_partial_loading=True)

    # Simulate sender reusing IPC buffers before bucket 2 arrives.
    q_bucket["weight_scale"].fill_(4.0)
    q_bucket["input_scale"].fill_(9.0)
    q_bucket["weight_scale_2"].fill_(9.0)
    k_scale_buf.fill_(9.0)

    # Bucket 2 delivers k and v shards + v_scale, then mutates v_scale buffer before finalize.
    k_bucket = {"weight": full[1]["weight"], "weight_scale": full[1]["weight_scale"]}
    v_scale_buf = torch.tensor(4.0, dtype=torch.float32)
    v_bucket = {
        "weight": full[2]["weight"],
        "weight_scale": full[2]["weight_scale"],
        "v_scale": v_scale_buf,
    }
    linear.load_weights([{}, k_bucket, v_bucket], allow_partial_loading=True)
    v_scale_buf.fill_(9.0)
    linear.process_weights_after_loading()

    expected_ws = torch.ops.trtllm.block_scale_interleave(
        torch.cat([orig_q_ws, full[1]["weight_scale"], full[2]["weight_scale"]], dim=0).view(
            fp4_utils.float4_sf_dtype
        )
    )
    assert torch.equal(linear.weight_scale.data, expected_ws)
    torch.testing.assert_close(linear.input_scale, torch.tensor([4.0]))
    torch.testing.assert_close(linear.weight_scale_2, torch.tensor([0.5]))
    torch.testing.assert_close(linear.alpha, torch.tensor([0.125]))
    torch.testing.assert_close(linear.kv_scales, torch.tensor([1.0, 2.0, 4.0], dtype=torch.float32))

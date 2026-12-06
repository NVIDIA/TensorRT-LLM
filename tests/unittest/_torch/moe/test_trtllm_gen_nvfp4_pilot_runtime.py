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

"""Runtime parity for the V1 TRTLLM-Gen NVFP4 leaf."""

import inspect

import pytest
import torch
from _torch.moe.moe_test_utils import refit_moe_in_buckets
from torch.utils._python_dispatch import TorchDispatchMode
from transformers import PretrainedConfig

from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.models.checkpoints import model_hooks
from tensorrt_llm._torch.moe.core.trtllm_gen import launcher
from tensorrt_llm._torch.moe.fused_moe import (
    ConfigurableMoE,
    MoEActivation,
    RenormalizeMoeRoutingMethod,
    SiTuActivation,
    SwigluActivation,
    create_moe,
)
from tensorrt_llm._torch.moe.fused_moe.trtllm_gen import TrtllmTrtllmGenNvfp4Impl
from tensorrt_llm._torch.moe.fused_moe.weight_owner import is_moe_weight_owner
from tensorrt_llm._torch.utils import ActType_TrtllmGen, Fp4QuantizedTensor
from tensorrt_llm._utils import is_sm_100f
from tensorrt_llm.models.modeling_utils import QuantAlgo, QuantConfig

_LOGICAL = 2880
_PADDED = 3072
_REFIT_WIDTH = 512
_EXPERTS = 8
_GROUP_SIZE = 16
_INPUT_SCALE = 0.25
_WEIGHT_SCALE = 1.0 / 256
_SITU = SiTuActivation(gate_softcap=4.0, linear_softcap=25.0)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not is_sm_100f(),
    reason="the native TRTLLM-Gen NVFP4 cubins require the SM100 family",
)


def _weight_bank(seed: int, width: int = _LOGICAL) -> dict[str, torch.Tensor]:
    """Packed FP4 bytes and unswizzled block scales in checkpoint layout."""
    generator = torch.Generator().manual_seed(seed)
    weights = {}
    for expert in range(_EXPERTS):
        for projection in ("w1", "w3", "w2"):
            key = f"{expert}.{projection}"
            weights[f"{key}.weight"] = torch.randint(
                0, 256, (width, width // 2), dtype=torch.uint8, generator=generator
            )
            weights[f"{key}.weight_scale"] = torch.ones(
                (width, width // _GROUP_SIZE), dtype=torch.float8_e4m3fn
            )
            weights[f"{key}.weight_scale_2"] = torch.tensor(_WEIGHT_SCALE)
            weights[f"{key}.input_scale"] = torch.tensor(_INPUT_SCALE)
    return weights


def _make_moe(width: int, activation: MoEActivation, *, device: str = "cuda") -> ConfigurableMoE:
    config = ModelConfig(
        pretrained_config=PretrainedConfig(),
        moe_backend="TRTLLM",
        max_num_tokens=4,
    )
    moe = create_moe(
        routing_method=RenormalizeMoeRoutingMethod(top_k=2),
        model_config=config,
        override_quant_config=QuantConfig(quant_algo=QuantAlgo.NVFP4, group_size=_GROUP_SIZE),
        num_experts=_EXPERTS,
        hidden_size=width,
        intermediate_size=width,
        dtype=torch.bfloat16,
        allow_backend_degradation=False,
        activation=activation,
    )
    assert isinstance(moe, ConfigurableMoE)
    assert isinstance(moe.backend, TrtllmTrtllmGenNvfp4Impl)
    return moe.to(device=device)


def _load(
    weights: dict[str, torch.Tensor], width: int = _LOGICAL, activation: MoEActivation = _SITU
) -> ConfigurableMoE:
    moe = _make_moe(width, activation)
    moe.load_weights([dict(weights)])
    moe.post_load_weights()
    return moe


def _inputs(width: int = _LOGICAL, rows: int = 5) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator(device="cuda").manual_seed(13)
    return (
        torch.randn(rows, width, dtype=torch.bfloat16, device="cuda", generator=generator),
        torch.randn(rows, _EXPERTS, dtype=torch.float32, device="cuda", generator=generator),
    )


def _state_dict_signature(moe: ConfigurableMoE) -> dict[str, tuple[torch.Size, torch.dtype]]:
    return {name: (value.shape, value.dtype) for name, value in moe.state_dict().items()}


@torch.inference_mode()
def test_packed_v1_weights_follow_parameter_replacement():
    """Keep the native expert operands current after conversion and assignment."""
    width = _REFIT_WIDTH
    activation = SwigluActivation()
    weights = _weight_bank(seed=7, width=width)
    replacement = _load(_weight_bank(seed=11, width=width), width, activation)
    moe = _make_moe(width, activation, device="cpu")
    moe.load_weights([weights])
    moe.post_load_weights()
    source_weight = moe.backend.w3_w1_weight
    assert source_weight.device.type == "cpu"

    overwrite = torch.__future__.get_overwrite_module_params_on_conversion()
    swap = torch.__future__.get_swap_module_params_on_conversion()
    try:
        torch.__future__.set_overwrite_module_params_on_conversion(True)
        torch.__future__.set_swap_module_params_on_conversion(False)
        moe.cuda()
    finally:
        torch.__future__.set_overwrite_module_params_on_conversion(overwrite)
        torch.__future__.set_swap_module_params_on_conversion(swap)

    assert moe.backend.w3_w1_weight is not source_weight
    assert moe.backend._nvfp4_weights.fc1_weight is moe.backend.w3_w1_weight
    x, logits = _inputs(width=width, rows=2)
    expected_original = _load(weights, width, activation)(x, logits)
    torch.testing.assert_close(moe(x, logits), expected_original, rtol=0, atol=0)
    expected_replacement = replacement(x, logits)
    assert not torch.equal(expected_original, expected_replacement)

    moe.load_state_dict(replacement.state_dict(), assign=True)
    assert moe.backend._nvfp4_weights.fc1_weight is moe.backend.w3_w1_weight
    torch.testing.assert_close(moe(x, logits), expected_replacement, rtol=0, atol=0)


@torch.inference_mode()
def test_padded_situ_forward_and_prequantized_input_match_old_v1(monkeypatch):
    """Run the real cubin for both scheduler chunk paths and check the returned width."""
    weights = _weight_bank(seed=7)
    x, logits = _inputs()
    shared_launch = launcher.run_fp4_block_scale_moe
    signature = inspect.signature(shared_launch)
    calls = []

    def observe(*args, **kwargs):
        call = signature.bind(*args, **kwargs).arguments
        calls.append(
            (
                call["hidden_states"].shape,
                call["gemm1_weights"].shape[-1] * 2,
                call["intermediate_size"],
                call["act_type"],
            )
        )
        return shared_launch(*args, **kwargs)

    monkeypatch.setattr(launcher, "run_fp4_block_scale_moe", observe)
    with monkeypatch.context() as old:
        old.setattr(TrtllmTrtllmGenNvfp4Impl, "use_shared_nvfp4_core", False)
        baseline = _load(weights)
        expected = baseline(x, logits)
        expected_single = baseline(x[:2], logits[:2])
        expected_unfinalized = baseline(x[:2], logits[:2], do_finalize=False)
    assert not calls

    moe = _load(weights)
    assert is_moe_weight_owner(moe.backend)
    assert _state_dict_signature(moe) == _state_dict_signature(baseline)
    assert (
        moe.backend.rebuild_tensor_metadata.keys()
        == baseline.backend.rebuild_tensor_metadata.keys()
    )
    assert moe.backend._weights_transformed
    actual = moe(x, logits)
    assert calls == [
        ((3, _PADDED // 2), _PADDED, _PADDED, ActType_TrtllmGen.SiTu.value),
        ((2, _PADDED // 2), _PADDED, _PADDED, ActType_TrtllmGen.SiTu.value),
    ]
    assert actual.shape == (5, _LOGICAL)
    assert torch.isfinite(actual).all() and torch.count_nonzero(actual) > 0
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    bundle = moe.backend._nvfp4_weights
    assert bundle.fc1_quant_scale is moe.backend.fc31_input_scale
    assert bundle.fc1_gate_alpha is moe.backend.fc31_alpha
    assert bundle.fc1_scale_c is moe.backend.fc31_scale_c
    assert bundle.fc2_alpha is moe.backend.fc2_alpha
    assert bundle.fc1_quant_scale.item() == 1 / _INPUT_SCALE
    torch.testing.assert_close(
        bundle.fc1_gate_alpha, torch.full_like(bundle.fc1_gate_alpha, _INPUT_SCALE * _WEIGHT_SCALE)
    )
    packed, scales = moe.backend.quantize_input(x[:2])
    expected_packed, expected_scales = torch.ops.trtllm.fp4_quantize(
        torch.nn.functional.pad(x[:2], (0, _PADDED - _LOGICAL)),
        torch.tensor(1 / _INPUT_SCALE, device=x.device),
        _GROUP_SIZE,
        False,
        False,
    )
    assert torch.equal(packed, expected_packed)
    assert torch.equal(
        scales.flatten().view(torch.uint8), expected_scales.flatten().view(torch.uint8)
    )
    prequantized = Fp4QuantizedTensor(packed, scales, is_sf_swizzled=False)
    actual_single = moe(prequantized, logits[:2], output_dtype=torch.bfloat16)
    assert len(calls) == 3
    torch.testing.assert_close(actual_single, expected_single, rtol=0, atol=0)

    actual_unfinalized = moe(x[:2], logits[:2], do_finalize=False)
    assert len(calls) == 4
    assert isinstance(actual_unfinalized, list) and len(actual_unfinalized) == 3
    rows, weights, permutation = actual_unfinalized
    old_rows, old_weights, old_permutation = expected_unfinalized
    torch.testing.assert_close(weights, old_weights, rtol=0, atol=0)
    torch.testing.assert_close(
        rows[permutation.reshape(-1)], old_rows[old_permutation.reshape(-1)], rtol=0, atol=0
    )


@torch.inference_mode()
def test_situ_bucketed_refit_updates_captured_v1_forward_without_reallocating(monkeypatch):
    """Replay before and after delivering FC1 gate, FC1 up and FC2 separately."""
    # The TP=1 checkpoint loader pads the up half alongside the gate half.
    # Standalone up buckets therefore use an already aligned checkpoint width.
    weights = _weight_bank(seed=7, width=_REFIT_WIDTH)
    updated = _weight_bank(seed=11, width=_REFIT_WIDTH)
    x, logits = _inputs(width=_REFIT_WIDTH, rows=2)

    with monkeypatch.context() as old:
        old.setattr(TrtllmTrtllmGenNvfp4Impl, "use_shared_nvfp4_core", False)
        old_moe = _load(weights, width=_REFIT_WIDTH)
        before = old_moe(x, logits)
        old_moe = _load(updated, width=_REFIT_WIDTH)
        after = old_moe(x, logits)
    assert not torch.equal(before, after)

    moe = _load(weights, width=_REFIT_WIDTH)
    pointers = {name: parameter.data_ptr() for name, parameter in moe.named_parameters()}
    caps = (moe.backend.act_alpha.detach().clone(), moe.backend.act_beta.detach().clone())
    torch.testing.assert_close(moe(x, logits), before, rtol=0, atol=0)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        captured = moe(x, logits)
    graph.replay()
    torch.testing.assert_close(captured, before, rtol=0, atol=0)

    refit_moe_in_buckets(
        moe,
        [
            {key: value for key, value in updated.items() if key.split(".")[1] == projection}
            for projection in ("w1", "w3", "w2")
        ],
    )
    assert {name: parameter.data_ptr() for name, parameter in moe.named_parameters()} == pointers
    assert torch.equal(moe.backend.act_alpha, caps[0])
    assert torch.equal(moe.backend.act_beta, caps[1])
    assert moe.backend._nvfp4_weights.fc1_gate_alpha is moe.backend.fc31_alpha
    torch.testing.assert_close(moe(x, logits), after, rtol=0, atol=0)
    graph.replay()
    torch.testing.assert_close(captured, after, rtol=0, atol=0)


@torch.inference_mode()
def test_post_transform_receiver_rebinds_final_weights_without_tensor_writes():
    """Simulate GMS RO or MX with prepacked bytes and run their shared cache-only walk."""

    class RejectTensorWrites(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            writes = [
                arg.name
                for arg in func._schema.arguments
                if arg.alias_info and arg.alias_info.is_write
            ]
            assert not writes, f"Derived-state hook tried to write {writes} through {func}"
            return func(*args, **(kwargs or {}))

    activation = SwigluActivation()
    weights = _weight_bank(seed=7, width=_REFIT_WIDTH)
    original = _load(weights, width=_REFIT_WIDTH, activation=activation)
    receiver = _make_moe(_REFIT_WIDTH, activation)
    receiver.load_state_dict(original.state_dict())
    backend = receiver.backend
    assert backend._nvfp4_weights is None
    assert not backend._weights_transformed
    original_parameters = dict(backend.named_parameters())
    snapshot = {
        name: (parameter.data_ptr(), parameter.reshape(-1).view(torch.uint8).clone())
        for name, parameter in original_parameters.items()
    }

    with RejectTensorWrites():
        model_hooks.setup_aliases(receiver)
        model_hooks.mark_weights_transformed(receiver)
        model_hooks.walk_cache_state(receiver)

    assert backend._weights_transformed
    for name, parameter in backend.named_parameters():
        pointer, bytes_before = snapshot[name]
        assert parameter is original_parameters[name]
        assert parameter.data_ptr() == pointer
        assert torch.equal(parameter.reshape(-1).view(torch.uint8), bytes_before)
    bundle = backend._nvfp4_weights
    assert bundle.fc1_weight is backend.w3_w1_weight
    assert bundle.fc1_weight_scale is backend.w3_w1_weight_scale
    assert bundle.fc2_weight is backend.w2_weight
    assert bundle.fc2_weight_scale is backend.w2_weight_scale
    assert bundle.fc1_quant_scale is backend.fc31_input_scale
    assert bundle.fc1_gate_alpha is backend.fc31_alpha
    assert bundle.fc1_scale_c is backend.fc31_scale_c
    assert bundle.fc2_alpha is backend.fc2_alpha
    x, logits = _inputs(width=_REFIT_WIDTH, rows=2)
    expected = original(x, logits)
    assert torch.isfinite(expected).all() and torch.count_nonzero(expected) > 0
    torch.testing.assert_close(receiver(x, logits), expected, rtol=0, atol=0)

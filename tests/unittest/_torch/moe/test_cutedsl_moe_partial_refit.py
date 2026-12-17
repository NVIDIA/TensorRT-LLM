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
"""Compare V1 CuTe DSL refits with a fresh load of the same logical checkpoint."""

import pytest
import torch

from tensorrt_llm._torch.moe.fused_moe import quantization
from tensorrt_llm._torch.moe.fused_moe.cutedsl.dense_gemm import (
    TrtllmCutedslDenseGemmNvfp4Impl as Dense,
)
from tensorrt_llm._torch.moe.fused_moe.cutedsl.grouped_gemm.bf16 import (
    TrtllmCutedslGroupedGemmBf16Impl as Bf16,
)
from tensorrt_llm._torch.moe.fused_moe.cutedsl.grouped_gemm.nvfp4 import (
    TrtllmCutedslGroupedGemmNvfp4Impl as Grouped,
)
from tensorrt_llm._torch.moe.fused_moe.interface import MoEWeightLoadingMode
from tensorrt_llm._torch.utils import swizzle_sf
from tensorrt_llm.models.modeling_utils import QuantAlgo, QuantConfig

pytestmark = pytest.mark.cpu_only
HIDDEN, INNER = 256, 256  # Two FC2 scale row tiles and at least two FC1 interleave groups.
Weights = dict[str, torch.Tensor]


def _backend(cls: type[Dense | Grouped | Bf16]) -> Dense | Grouped | Bf16:
    # Skip CUDA stream construction and the BF16 kernel availability check.
    layer = cls.__new__(cls)
    torch.nn.Module.__init__(layer)
    layer.dtype = torch.bfloat16
    layer.tp_size, layer.tp_rank = 1, 0
    layer.hidden_size = HIDDEN
    layer.intermediate_size = layer.intermediate_size_per_partition = INNER
    layer.is_gated_activation, layer.intermediate_size_expand_ratio = True, 2
    layer.num_experts = layer.expert_size_per_partition = 2
    layer.initial_local_expert_ids = [1, 0]
    layer.layer_idx, layer.layer_load_balancer = 0, None
    layer.bias = False
    layer.weight_loading_mode = MoEWeightLoadingMode.VANILLA
    layer.quant_config = None if cls is Bf16 else QuantConfig(quant_algo=QuantAlgo.NVFP4)
    if cls is Dense:
        layer.register_buffer("fc2_alpha_max", torch.zeros(1))
    else:
        layer._locality_domain_weight_shards = None
    layer.quant_method = (
        quantization.BF16CuteDslFusedMoEMethod() if cls is Bf16 else layer._get_quant_method()
    )
    layer.quant_method.create_weights(layer)
    layer._weights_created = True
    return layer


def _checkpoint(seed: int, *, bf16: bool = False) -> Weights:
    g = torch.Generator().manual_seed(seed)
    weights = {}
    for expert in range(2):
        for proj in ("w1", "w2", "w3"):
            prefix = f"{expert}.{proj}"
            rows, cols = (HIDDEN, INNER) if proj == "w2" else (INNER, HIDDEN)
            if bf16:
                weights[f"{prefix}.weight"] = torch.randn(
                    rows, cols, dtype=torch.bfloat16, generator=g
                )
                continue
            for name, width in (("weight", cols // 2), ("weight_scale", cols // 16)):
                weights[f"{prefix}.{name}"] = torch.randint(
                    256, (rows, width), dtype=torch.uint8, generator=g
                )
            weights[f"{prefix}.input_scale"] = torch.tensor(2.0)
            weights[f"{prefix}.weight_scale_2"] = torch.tensor(float(seed * (expert + 1)))
    return weights


def _check_refit(layer: Dense | Grouped | Bf16, checkpoint: Weights, *buckets: Weights) -> None:
    pointers = {k: t.data_ptr() for k, t in layer.state_dict().items()}
    layer.pre_reload_weights()
    for bucket in buckets:
        layer.load_weights([bucket], allow_partial_loading=True)
    layer.process_weights_after_loading()
    fresh = _backend(type(layer))
    fresh.load_weights([checkpoint])
    for name, expected in fresh.state_dict().items():
        actual = getattr(layer, name)
        assert actual.data_ptr() == pointers[name], name
        assert torch.equal(actual, expected), name
    if isinstance(layer, Dense):
        assert torch.equal(layer.fc2_alpha_max, layer.fc2_alpha.max().reshape(1))


@pytest.mark.parametrize("cls,sm", [(Dense, 103), (Grouped, 100), (Grouped, 107), (Bf16, 107)])
@pytest.mark.parametrize("down_first", [True, False])
def test_bucket_order(monkeypatch, cls, sm, down_first):
    monkeypatch.setattr(quantization, "get_sm_version", lambda: sm)
    layer = _backend(cls)
    layer.load_weights([_checkpoint(1, bf16=cls is Bf16)])
    new = _checkpoint(2, bf16=cls is Bf16)
    down = {k: v for k, v in new.items() if ".w2." in k}
    fc1 = {k: v for k, v in new.items() if k not in down}
    if down_first:
        _check_refit(layer, new, down, fc1)
    else:
        _check_refit(layer, new, fc1, down)

    # A fresh load and a refit could agree on the wrong row order. Decode
    # the first slot independently using the group size the kernel reads.
    group = 32 if cls is Bf16 else (16 if sm == 107 else 64)
    order = ("w1", "w3") if group == 16 else ("w3", "w1")
    suffixes = ("weight",) if cls is Bf16 else ("weight", "weight_scale")
    for suffix in suffixes:
        halves = [new[f"1.{p}.{suffix}"].split(group) for p in order]
        expected = torch.cat([part for pair in zip(*halves) for part in pair])
        if suffix == "weight_scale":
            expected = swizzle_sf(expected, 2 * INNER, HIDDEN)
        actual = getattr(layer, f"w3_w1_{suffix}")[0]
        assert torch.equal(actual.view(expected.dtype).flatten(), expected.flatten())


@pytest.mark.parametrize("cls,sm", [(Dense, 103), (Grouped, 107), (Bf16, 107)])
def test_sparse_refits(monkeypatch, cls, sm):
    monkeypatch.setattr(quantization, "get_sm_version", lambda: sm)
    layer = _backend(cls)
    current = _checkpoint(1, bf16=cls is Bf16)
    layer.load_weights([current])
    new = _checkpoint(2, bf16=cls is Bf16)
    # A different subset each round: never rewrite an untouched expert or projection.
    keys = ["1.w2.weight", "0.w1.weight", "1.w3.weight"]
    if cls is not Bf16:
        keys.extend(
            ["1.w2.weight_scale", "0.w3.weight_scale", "1.w1.weight_scale", "1.w2.weight_scale_2"]
        )
    for key in keys:
        current[key] = new[key]
        _check_refit(layer, current, {key: new[key]})
    if cls is not Bf16:
        assert layer.fc2_alpha.tolist() == [8.0, 2.0]

    # Deliver each projection and scale separately, then finalize just once.
    next_weights = _checkpoint(3, bf16=cls is Bf16)
    _check_refit(layer, next_weights, *({k: v} for k, v in next_weights.items()))


def test_dense_rejected_bucket_preserves_packed_fc2(monkeypatch):
    monkeypatch.setattr(quantization, "get_sm_version", lambda: 103)
    layer = _backend(Dense)
    weights = _checkpoint(1)
    layer.load_weights([weights])
    bad = {"1.w2.weight_scale": torch.zeros(HIDDEN, INNER // 32, dtype=torch.uint8)}
    with pytest.raises(ValueError, match="one scale per 16 inputs"):
        layer.load_weights([bad], allow_partial_loading=True)
    for name, dst in (("weight", layer.w2_weight), ("weight_scale", layer.w2_weight_scale)):
        expected = torch.cat([weights[f"{e}.w2.{name}"] for e in (1, 0)], dim=1)
        if name == "weight_scale":
            expected = swizzle_sf(expected, HIDDEN, 2 * INNER)
        assert torch.equal(dst.view(torch.uint8).flatten(), expected.flatten())


def test_dense_partial_scale_updates(monkeypatch):
    monkeypatch.setattr(quantization, "get_sm_version", lambda: 103)
    layer = _backend(Dense)
    weights = _checkpoint(1)
    layer.load_weights([weights])
    # The FC2 input scale is shared. Moving the maximum to another expert
    # must also refresh the alpha of the expert absent from the bucket.
    for key, value in (
        ("0.w2.input_scale", 4.0),
        ("0.w2.input_scale", 1.0),
        ("1.w1.weight_scale_2", 4.0),
        ("1.w1.weight_scale_2", 1.0),
    ):
        weights[key] = torch.tensor(value)
        _check_refit(layer, weights, {key: weights[key]})


@pytest.mark.parametrize("sm", [100, 107])
def test_streamed_fc1_then_down_refit(monkeypatch, sm):
    monkeypatch.setattr(quantization, "get_sm_version", lambda: sm)
    layer = _backend(Grouped)
    weights = _checkpoint(1)
    method = layer.quant_method
    method.prepare_streaming_expert_load(layer)
    for slot, expert in enumerate(layer.initial_local_expert_ids):
        tensors = {
            k[2:].replace(".", "_"): v for k, v in weights.items() if k.startswith(f"{expert}.")
        }
        method.load_streaming_nvfp4_expert(
            layer, global_expert_id=expert, local_slot_id=slot, **tensors
        )
        assert not layer.tmp_cutlass_w3_w1_weights
        assert not layer.tmp_cutlass_w3_w1_weight_scales
    layer.process_weights_after_loading()
    down = {k: v for k, v in _checkpoint(2).items() if ".w2." in k}
    _check_refit(layer, weights | down, down)

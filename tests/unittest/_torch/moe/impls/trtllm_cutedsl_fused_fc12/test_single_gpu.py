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
"""CuTe DSL fused FC12 MXFP8 interleaving and NVFP4 autotuner warmup."""

import pytest
import torch
from _torch.moe import mxfp8_refit_test_utils as mxfp8
from _torch.moe.moe_test_utils import finalize_moe_refit, refit_moe_in_buckets
from _torch.moe.situ_test_utils import (
    _TP_EXPERTS,
    _TP_HIDDEN,
    _TP_INTERMEDIATE,
    _make_nvfp4_moe,
    _make_test_gate,
    _quantize_expert_to_nvfp4,
    _stream_nvfp4_bank,
    nvfp4_moe_supported,
)

from tensorrt_llm._torch.moe.fused_moe.quantization import (
    MXFP8CuteDslFusedMoEMethod,
    interleave_linear_and_gate,
)
from tensorrt_llm._torch.utils import unswizzle_sf
from tensorrt_llm._utils import get_sm_version


@mxfp8.requires_mxfp8_moe
def test_mxfp8_cutedsl_whole_fc1_refit_skips_layout_round_trips(monkeypatch):
    """When w1 and w3 arrive together they overwrite the whole slot, so the
    scale interleave must ride on the raw bytes ahead of the single swizzle
    rather than unswizzle and swizzle each slot again. The result still has to
    match a fresh load."""
    torch.manual_seed(20260821)
    weights_a = mxfp8.expert_weights(torch.Generator(device="cuda").manual_seed(1))
    weights_b = mxfp8.expert_weights(torch.Generator(device="cuda").manual_seed(2))
    expected = mxfp8.fresh_load(mxfp8.make_module("CUTEDSL"), weights_b)

    module = mxfp8.make_module("CUTEDSL")
    refit_moe_in_buckets(module, [weights_a])

    quant_method = mxfp8.backend_of(module).quant_method
    assert isinstance(quant_method, MXFP8CuteDslFusedMoEMethod)
    calls = []
    # Bound on the instance, so the shadowing wrapper takes no self.
    original = quant_method._permute_w3_w1_weight_scale_rows

    def counted(*args, **kwargs):
        calls.append(args)
        return original(*args, **kwargs)

    monkeypatch.setattr(quant_method, "_permute_w3_w1_weight_scale_rows", counted)
    refit_moe_in_buckets(
        module, [mxfp8.split(weights_b, {"w1", "w3"}), mxfp8.split(weights_b, {"w2"})]
    )
    assert not calls, f"whole-FC1 refit ran {len(calls)} scale layout round trips"
    mxfp8.assert_matches(module, expected, "whole-FC1 refit after finalize")


@mxfp8.requires_mxfp8_moe
def test_mxfp8_cutedsl_layout_is_single_interleave_of_cutlass_layout():
    """The CuTe DSL storage must be exactly one gate/up interleave (granularity
    64 along the expanded intermediate dim) of the Cutlass storage, for the
    FC1 weight and its block scales alike; w2 is untouched. A double
    interleave or a missing one would break the fused FC12 kernel silently."""
    torch.manual_seed(20260907)
    generator = torch.Generator(device="cuda").manual_seed(4321)
    weights = mxfp8.expert_weights(generator)

    cutlass = mxfp8.backend_of(mxfp8.make_module("CUTLASS"))
    cutedsl = mxfp8.backend_of(mxfp8.make_module("CUTEDSL"))
    for module in (cutlass, cutedsl):
        module.load_weights([dict(weights)])
        module.post_load_weights()
    torch.cuda.synchronize()

    rows = cutedsl.expand_intermediate_size_per_partition
    k = mxfp8.HIDDEN_SIZE
    group = MXFP8CuteDslFusedMoEMethod.INTERLEAVE_GROUP_SIZE
    for slot in range(cutedsl.w3_w1_weight.shape[0]):
        ref_w = interleave_linear_and_gate(
            cutlass.w3_w1_weight.data[slot].view(torch.uint8), group_size=group, dim=0
        )
        assert torch.equal(cutedsl.w3_w1_weight.data[slot].view(torch.uint8), ref_w), (
            f"slot {slot}: CuTe DSL FC1 weight is not the interleave of the Cutlass layout"
        )

        ref_sf = interleave_linear_and_gate(
            unswizzle_sf(
                cutlass.w3_w1_weight_scale.data[slot].view(torch.uint8), rows, k, mxfp8.BLOCK_SIZE
            ).view(rows, k // mxfp8.BLOCK_SIZE),
            group_size=group,
            dim=0,
        )
        got_sf = unswizzle_sf(
            cutedsl.w3_w1_weight_scale.data[slot].view(torch.uint8), rows, k, mxfp8.BLOCK_SIZE
        ).view(rows, k // mxfp8.BLOCK_SIZE)
        assert torch.equal(got_sf, ref_sf), (
            f"slot {slot}: CuTe DSL FC1 block scales are not the interleave of the Cutlass layout"
        )

    assert torch.equal(mxfp8.bits(cutedsl.w2_weight.data), mxfp8.bits(cutlass.w2_weight.data))
    assert torch.equal(
        mxfp8.bits(cutedsl.w2_weight_scale.data), mxfp8.bits(cutlass.w2_weight_scale.data)
    )


@mxfp8.requires_mxfp8_moe
def test_mxfp8_cutedsl_fc1_weight_is_in_kernel_layout_at_load():
    """White-box: the CuTe DSL FC1 weight is written straight into the gate/up
    interleaved rows while loading, so it already equals the interleave of the
    Cutlass layout before any finalize, and neither a w2-only bucket nor the
    finalize walk touches it again."""
    torch.manual_seed(20260907)
    weights = mxfp8.expert_weights(torch.Generator(device="cuda").manual_seed(4321))

    cutlass = mxfp8.backend_of(mxfp8.make_module("CUTLASS"))
    cutlass.load_weights([dict(weights)])
    group = MXFP8CuteDslFusedMoEMethod.INTERLEAVE_GROUP_SIZE
    expected = interleave_linear_and_gate(
        mxfp8.bits(cutlass.w3_w1_weight.data), group_size=group, dim=1
    )

    module = mxfp8.make_module("CUTEDSL")
    backend = mxfp8.backend_of(module)
    module.load_weights([mxfp8.split(weights, {"w1", "w3"})], allow_partial_loading=True)
    torch.cuda.synchronize()
    assert torch.equal(mxfp8.bits(backend.w3_w1_weight.data), expected), (
        "FC1 weight is not in the kernel layout right after loading"
    )
    module.load_weights([mxfp8.split(weights, {"w2"})], allow_partial_loading=True)
    finalize_moe_refit(module)
    torch.cuda.synchronize()
    assert torch.equal(mxfp8.bits(backend.w3_w1_weight.data), expected), (
        "a w2-only bucket or the finalize walk rewrote the FC1 weight"
    )
    assert not backend._mxfp8_w3_w1_sf_pending_slots


@nvfp4_moe_supported
def test_cutedsl_fc12_survives_autotune_warmup():
    """Drive FC12 through a cold AutoTuner warmup.

    ``do_preparation`` only runs from inside ``AutoTuner.choose_one``'s
    profiling path. Other FC12 tests call ``moe.forward`` outside any
    ``autotune()`` context, so that branch never runs there. ``clear_cache()``
    is load-bearing: in tuning mode a cache hit also returns early.
    """
    from tensorrt_llm._torch.autotuner import AutoTuner, AutoTunerStatistics, autotune
    from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_RUBIN_AVAILABLE

    if get_sm_version() != 107 or not IS_CUTLASS_DSL_RUBIN_AVAILABLE:
        pytest.skip("CUTEDSL_FC12 needs SM107 and CuTe DSL Rubin support")

    custom_op = "CuteDslFc12FusedMoE::run_moe_nvfp4"
    num_experts, hidden, inter = _TP_EXPERTS, _TP_HIDDEN, _TP_INTERMEDIATE
    gate = _make_test_gate(num_experts=num_experts)

    torch.manual_seed(91)
    x = torch.randn(8, hidden, dtype=torch.bfloat16, device="cuda") * 0.5
    act_scale = float(x.abs().max().float() / (448 * 6))
    w1 = [
        torch.randn(inter, hidden, dtype=torch.bfloat16, device="cuda") * 0.05
        for _ in range(num_experts)
    ]
    w3 = [
        torch.randn(inter, hidden, dtype=torch.bfloat16, device="cuda") * 0.05
        for _ in range(num_experts)
    ]
    w2 = [
        torch.randn(hidden, inter, dtype=torch.bfloat16, device="cuda") * 0.05
        for _ in range(num_experts)
    ]
    bank = [_quantize_expert_to_nvfp4(w1[e], w2[e], w3[e], act_scale) for e in range(num_experts)]

    moe = _make_nvfp4_moe(gate, num_experts=num_experts, moe_backend="CUTEDSL_FC12")
    _stream_nvfp4_bank(moe, bank)
    moe.backend._weights_transformed = False
    moe.post_load_weights()

    router_logits = gate.compute_logits(x)

    autotuner = AutoTuner.get()
    saved = (autotuner.warmup, autotuner.repeat, autotuner.stream_delay_micro_secs)
    autotuner.clear_cache()
    # The singleton outlives the test; fresh statistics keep the positive
    # control below from being satisfied by an earlier test.
    autotuner.stats = AutoTunerStatistics()
    # Tune the inner FC12 kernel before the outer runner captures its CUDA graph.
    autotuner.warmup, autotuner.repeat, autotuner.stream_delay_micro_secs = 1, 1, 10
    try:
        # No cache_path: a shared on-disk cache would turn a cold miss into a
        # hit and skip the branch under test.
        with torch.inference_mode(), autotune():
            tuned = moe.forward(x, router_logits, all_rank_num_tokens=None)
    finally:
        autotuner.warmup, autotuner.repeat, autotuner.stream_delay_micro_secs = saved

    assert tuned.shape == x.shape
    assert torch.isfinite(tuned.float()).all()
    # Positive control: without it the test passes when nothing is profiled.
    profiled = autotuner.stats.tuned_op_profiled_configs.get(custom_op, 0)
    assert profiled > 0, f"{custom_op} was never profiled; the warmup branch did not run"
    assert not autotuner.stats.failed_profiling_count.get(custom_op, set())

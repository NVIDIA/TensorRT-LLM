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
"""CPU contract tests for TRTLLM-Gen MXFP4 weight bundles, packers, and launch layouts."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog.weight_layout import transform as wt
from tensorrt_llm._torch.modeling_v2.catalog.weight_layout.moe.registry import (
    build_moe_weight_layout,
)
from tensorrt_llm._torch.modeling_v2.catalog.weight_layout.moe.trtllm_gen import (
    assert_trtllm_gen_mxfp4_weights_match_layout,
    build_trtllm_gen_mxfp4_launch_layout,
)
from tensorrt_llm._torch.moe.core.trtllm_gen.mxfp4 import (
    TrtllmGenMxfp4Weights,
    pack_trtllm_gen_mxfp4_fc1_bias,
    pack_trtllm_gen_mxfp4_fc1_scale,
    pack_trtllm_gen_mxfp4_fc1_weight,
    pack_trtllm_gen_mxfp4_fc2_bias,
    pack_trtllm_gen_mxfp4_fc2_scale,
    pack_trtllm_gen_mxfp4_fc2_weight,
)

pytestmark = pytest.mark.cpu_only


def _pack_mxfp4_bundle(
    layout,
    *,
    num_experts: int,
    hidden: int,
    inter_pad: int,
    valid_inter: int | None = None,
    attach_layout: bool = True,
) -> tuple[TrtllmGenMxfp4Weights, tuple[torch.Tensor, ...]]:
    g = torch.Generator().manual_seed(42)
    fc1_k_pad = wt.round_up(hidden, layout.alignments.fc1_k)
    fc2_rows_pad = wt.round_up(hidden, layout.alignments.fc2_n)
    raw_fc1_w = torch.randint(
        0, 256, (num_experts, 2 * inter_pad, fc1_k_pad // 2), generator=g, dtype=torch.int32
    ).to(torch.uint8)
    raw_fc1_s = torch.randint(
        0, 256, (num_experts, 2 * inter_pad, fc1_k_pad // 32), generator=g, dtype=torch.int32
    ).to(torch.uint8)
    raw_fc2_w = torch.randint(
        0, 256, (num_experts, fc2_rows_pad, inter_pad // 2), generator=g, dtype=torch.int32
    ).to(torch.uint8)
    raw_fc2_s = torch.randint(
        0, 256, (num_experts, fc2_rows_pad, inter_pad // 32), generator=g, dtype=torch.int32
    ).to(torch.uint8)
    raw_fc1_b = torch.randn(num_experts, 2 * inter_pad, generator=g, dtype=torch.float32)
    raw_fc2_b = torch.randn(num_experts, fc2_rows_pad, generator=g, dtype=torch.float32)

    bundle = TrtllmGenMxfp4Weights(
        fc1_weight=pack_trtllm_gen_mxfp4_fc1_weight(raw_fc1_w),
        fc1_weight_scale=pack_trtllm_gen_mxfp4_fc1_scale(raw_fc1_s),
        fc2_weight=pack_trtllm_gen_mxfp4_fc2_weight(raw_fc2_w),
        fc2_weight_scale=pack_trtllm_gen_mxfp4_fc2_scale(raw_fc2_s),
        fc1_bias=pack_trtllm_gen_mxfp4_fc1_bias(raw_fc1_b) if layout.fc1_bias is not None else None,
        fc2_bias=pack_trtllm_gen_mxfp4_fc2_bias(raw_fc2_b) if layout.fc2_bias is not None else None,
        fc1_alpha=torch.full((num_experts,), 1.702, dtype=torch.float32),
        fc1_beta=torch.ones(num_experts, dtype=torch.float32),
        fc1_clamp_limit=torch.full((num_experts,), 7.0, dtype=torch.float32),
        hidden_size=hidden,
        intermediate_size_per_partition=inter_pad,
        valid_intermediate_size_per_partition=valid_inter,
        layout=layout if attach_layout else None,
    )
    return bundle, (raw_fc1_w, raw_fc1_s, raw_fc1_b, raw_fc2_w, raw_fc2_s, raw_fc2_b)


def test_mxfp4_core_packers_match_weight_layout_and_launch_contract() -> None:
    hidden, inter_pad, valid_inter = 2880, 768, 576
    layout = build_trtllm_gen_mxfp4_launch_layout(hidden, inter_pad)
    bundle, raw = _pack_mxfp4_bundle(
        layout, num_experts=2, hidden=hidden, inter_pad=inter_pad, valid_inter=valid_inter
    )
    raw_fc1_w, raw_fc1_s, raw_fc1_b, raw_fc2_w, raw_fc2_s, raw_fc2_b = raw

    ref_fc1_w, ref_fc1_s, ref_fc1_b = layout.apply_fc1(raw_fc1_w, raw_fc1_s, raw_fc1_b)
    ref_fc2_w, ref_fc2_s, ref_fc2_b = layout.apply_fc2(raw_fc2_w, raw_fc2_s, raw_fc2_b)

    assert torch.equal(bundle.fc1_weight, ref_fc1_w)
    assert torch.equal(bundle.fc1_weight_scale, ref_fc1_s)
    assert bundle.fc1_bias is not None and ref_fc1_b is not None
    assert torch.equal(bundle.fc1_bias, ref_fc1_b)
    assert torch.equal(bundle.fc2_weight, ref_fc2_w)
    assert torch.equal(bundle.fc2_weight_scale, ref_fc2_s)
    assert bundle.fc2_bias is not None and ref_fc2_b is not None
    assert torch.equal(bundle.fc2_bias, ref_fc2_b)

    assert_trtllm_gen_mxfp4_weights_match_layout(bundle, layout)
    assert_trtllm_gen_mxfp4_weights_match_layout(replace(bundle, layout=None), layout)


def test_mxfp4_layout_fingerprint_and_mismatch_diagnostics() -> None:
    gpt_oss_layout = build_trtllm_gen_mxfp4_launch_layout(2880, 768)
    other_hidden = build_trtllm_gen_mxfp4_launch_layout(512, 768)
    no_bias = build_trtllm_gen_mxfp4_launch_layout(
        2880, 768, with_fc1_bias=False, with_fc2_bias=False
    )

    assert gpt_oss_layout.fingerprint() != other_hidden.fingerprint()
    assert gpt_oss_layout.fingerprint() != no_bias.fingerprint()
    assert "launch_shape" in gpt_oss_layout.diff_summary(other_hidden)

    bundle, _ = _pack_mxfp4_bundle(gpt_oss_layout, num_experts=2, hidden=2880, inter_pad=768)
    with pytest.raises(AssertionError, match="weight layout mismatch"):
        assert_trtllm_gen_mxfp4_weights_match_layout(bundle, other_hidden)

    # A load-time layout (tp_size=4) intentionally differs from the post-TP launch layout.
    load_layout = build_moe_weight_layout(
        "trtllm_gen_mxfp4", hidden_size=2880, inter_part=720, tp_size=4, intermediate_size=2880
    )
    assert load_layout.fingerprint() != gpt_oss_layout.fingerprint()
    with pytest.raises(AssertionError, match="weight layout mismatch"):
        assert_trtllm_gen_mxfp4_weights_match_layout(
            replace(bundle, layout=load_layout), gpt_oss_layout
        )


def test_mxfp4_launch_layout_rejects_bad_geometry() -> None:
    with pytest.raises(ValueError, match="hidden_size"):
        build_trtllm_gen_mxfp4_launch_layout(0, 128)
    with pytest.raises(ValueError, match="multiple of 128"):
        build_trtllm_gen_mxfp4_launch_layout(2880, 192)

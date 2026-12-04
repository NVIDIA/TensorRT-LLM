# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Qwen4-35B-A3B BF16 weight table, on CPU against the checkpoint's tensors as their headers
declare them (`_qwen4_35b_a3b_checkpoint.stored`).

Per layout: each rank reads its window of every stacked expert tensor and everything else at its
share, with each source filling its parameter exactly (on meta tensors); the windows tile the 256
experts and nothing is left unread. The kernel layout the experts are stored in round-trips the
checkpoint, a window's slice converting like the whole.
"""

import pytest
import torch

from tensorrt_llm._torch.configs import Qwen4ExpTextConfig, Qwen4ExpVisionConfig
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.qwen4_35b_a3b_bf16__sm_103__default import (  # noqa: E501
    weights as WT,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.qwen4_35b_a3b_bf16__sm_103__default.ops.moe import (  # noqa: E501
    bf16_moe_runner as runner,
)

__extra_import_path__ = ["../qwen4_35b_a3b"]
from _qwen4_35b_a3b_checkpoint import (  # noqa: E402 — path above
    CONFIG,
    MEMBERS,
    NUM_EXPERTS,
    check_sources_fill_their_parameters,
    claimed_keys,
    mapping,
    rank_manifest,
    stored,
    world,
)

pytestmark = pytest.mark.cpu_only

STORED = stored(fp8=False)
TEXT = Qwen4ExpTextConfig(**CONFIG["text_config"])
VISION = Qwen4ExpVisionConfig(**CONFIG["vision_config"])


def _dims(member: str, rank: int, mtp: bool = True):
    return WT.rank_dims(TEXT, VISION, mapping(member, rank), mtp_enabled=mtp, dtype=torch.bfloat16)


@pytest.mark.parametrize("member", MEMBERS)
def test_the_ranks_cover_the_checkpoint(member):
    """Every rank reads every tensor, the stacked experts through its window's cut, and leaves
    nothing unread; the windows tile the 256 experts in rank order."""
    everything = set(STORED)
    for rank in range(world(member)):
        d = _dims(member, rank)
        manifest = rank_manifest(WT.MODEL_WEIGHTS, d, member)
        assert claimed_keys(manifest) == everything
        assert not WT.MODEL_WEIGHTS.expected_unconsumed(d, everything)
        count = NUM_EXPERTS // world(member)
        assert (d.expert_offset, d.local_experts) == (rank * count, count)
        for layer, prefix in ((0, "model.language_model.layers.0"), (d.num_layers, "mtp.layers.0")):
            tag = "l0_" if layer == 0 else f"l{layer}_mtp_"
            for name, stacked in (("fc1_w", "gate_up_proj"), ("fc2_w", "down_proj")):
                ((key, index, cut, _),) = manifest[f"{tag}{name}"]
                assert key == f"{prefix}.mlp.experts.{stacked}" and index is None
                assert cut == (slice(rank * count, (rank + 1) * count),)


def test_without_mtp_the_draft_module_is_left_unread():
    d = _dims("dep4", 1, mtp=False)
    claimed = claimed_keys(rank_manifest(WT.MODEL_WEIGHTS, d, "dep4"))
    mtp = {k for k in STORED if k.startswith("mtp.")}
    assert not claimed & mtp
    assert WT.MODEL_WEIGHTS.expected_unconsumed(d, set(STORED)) == mtp


@pytest.mark.parametrize(
    "member, rank", [("tp1", 0), ("tp2", 1), ("tep2", 0), ("tp4", 2), ("dep4", 3)]
)
def test_each_source_fills_its_parameter_at_the_ranks_share(member, rank):
    """The experts land in the runner's kernel layout `[window, K / 64, M, 64]`."""
    d = _dims(member, rank)
    check_sources_fill_their_parameters(WT.MODEL_WEIGHTS, d, member, STORED)
    with torch.device("meta"):
        window = WT.expert_window(WT.MODEL_WEIGHTS.declare(d), d, 0)
    count = NUM_EXPERTS // world(member)
    assert (window.offset, window.count) == (rank * count, count)
    assert tuple(window.fc1_w.shape) == (count, 2048 // 64, 2 * 512, 64)
    assert tuple(window.fc2_w.shape) == (count, 512 // 64, 2048, 64)


def test_the_kernel_layout_round_trips_the_checkpoint():
    """And a window's slice of the stack converts like the whole: each expert's layout is its
    own. At reduced sizes (8 experts, H 256, I 128); the conversion depends on neither."""
    g = torch.Generator().manual_seed(0)
    gate_up = torch.randn(8, 2 * 128, 256, generator=g).to(torch.bfloat16)
    down = torch.randn(8, 256, 128, generator=g).to(torch.bfloat16)
    w1 = runner.gemm1_weights_from_checkpoint(gate_up)
    w2 = runner.gemm2_weights_from_checkpoint(down)
    assert w1.shape == (8, 256 // 64, 2 * 128, 64) and w1.is_contiguous()
    assert w2.shape == (8, 128 // 64, 256, 64) and w2.is_contiguous()
    assert torch.equal(runner.gate_up_from_gemm1_weights(w1), gate_up)
    assert torch.equal(runner.down_from_gemm2_weights(w2), down)
    assert torch.equal(runner.gemm1_weights_from_checkpoint(gate_up[2:6]), w1[2:6])
    assert torch.equal(runner.gemm2_weights_from_checkpoint(down[2:6]), w2[2:6])

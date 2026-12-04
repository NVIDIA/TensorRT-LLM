# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Qwen4-35B-A3B FP8 weight table, on CPU against the checkpoint's tensors as their headers
declare them (`_qwen4_35b_a3b_checkpoint.stored`).

Per layout: each rank reads every tensor it claims at its share, with each source filling its
parameter exactly (on meta tensors), and predicts the rest unread; the ranks together read the
whole checkpoint, the routed experts by one rank each, or with the block-major decode copy one
128-row block of every expert on every rank in the kernel's order.
"""

import collections
import re

import pytest
import torch

from tensorrt_llm._torch.configs import Qwen4ExpTextConfig, Qwen4ExpVisionConfig
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.moe.moe_tpb_decode__decode import (
    QWEN4_A3B,
    block_ids,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.qwen4_35b_a3b_fp8__sm_103__default import (  # noqa: E501
    weights as WT,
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

STORED = stored(fp8=True)
TEXT = Qwen4ExpTextConfig(**CONFIG["text_config"])
VISION = Qwen4ExpVisionConfig(**CONFIG["vision_config"])

#: A routed expert's tensor, trunk or draft.
_EXPERT_TENSOR = re.compile(r"\.mlp\.experts\.\d+\.(gate|up|down)_proj\.(weight|weight_scale_inv)$")

#: (layout, block-major copy): every layout routing admits, and the copy where it is built.
CASES = [(m, False) for m in MEMBERS] + [("tp4", True), ("tep4", True)]


def _dims(member: str, rank: int, moe_tpb: bool, mtp: bool = True):
    return WT.rank_dims(
        TEXT, VISION, mapping(member, rank), mtp_enabled=mtp, dtype=torch.bfloat16, moe_tpb=moe_tpb
    )


@pytest.mark.parametrize("member, moe_tpb", CASES, ids=[f"{m}{'-tpb' * t}" for m, t in CASES])
def test_the_ranks_cover_the_checkpoint(member, moe_tpb):
    """Each tensor is read or predicted unread by a rank, never both; the windows tile the 256
    experts; every tensor is read by every rank but a routed expert's, which one rank reads, or
    every rank with the block-major copy."""
    everything = set(STORED)
    read_by = collections.Counter()
    seen = []
    for rank in range(world(member)):
        d = _dims(member, rank, moe_tpb)
        claimed = claimed_keys(rank_manifest(WT.MODEL_WEIGHTS, d, member))
        unread = WT.MODEL_WEIGHTS.expected_unconsumed(d, everything)
        assert claimed <= everything, (
            f"rank {rank} reads unknown {sorted(claimed - everything)[:8]}"
        )
        assert not claimed & unread, f"rank {rank}: read and unread {sorted(claimed & unread)[:8]}"
        assert claimed | unread == everything, (
            f"rank {rank}: neither read nor unread {sorted(everything - claimed - unread)[:8]}"
        )
        read_by.update(claimed)
        seen.extend(range(d.expert_offset, d.expert_offset + d.local_experts))
    assert seen == list(range(NUM_EXPERTS))
    expert_readers = world(member) if moe_tpb else 1
    wrong = sorted(
        k
        for k in everything
        if read_by[k] != (expert_readers if _EXPERT_TENSOR.search(k) else world(member))
    )
    assert not wrong, f"tensors not read by their expected rank count: {wrong[:8]}"


def test_without_mtp_the_draft_module_is_left_unread():
    d = _dims("tep4", 3, moe_tpb=True, mtp=False)
    claimed = claimed_keys(rank_manifest(WT.MODEL_WEIGHTS, d, "tep4"))
    mtp = {k for k in STORED if k.startswith("mtp.")}
    assert not claimed & mtp
    assert mtp <= WT.MODEL_WEIGHTS.expected_unconsumed(d, set(STORED))


@pytest.mark.parametrize(
    "member, rank, moe_tpb",
    [("tp1", 0, False), ("tp2", 1, False), ("tp4", 2, True), ("dep4", 3, False)],
)
def test_each_source_fills_its_parameter_at_the_ranks_share(member, rank, moe_tpb):
    """With the block-major copy the MoE tensors are read twice (window and blocks), so only the
    rest is held to one read at the share there."""
    d = _dims(member, rank, moe_tpb)
    skip = (".mlp.",) if moe_tpb else ()
    check_sources_fill_their_parameters(WT.MODEL_WEIGHTS, d, member, STORED, skip)


@pytest.mark.parametrize("rank", range(4))
def test_the_block_major_copy_holds_the_kernels_blocks(rank):
    """With the copy each rank holds block (rank - e) % 4 of every expert e, in the order the
    kernel indexes them (`moe_tpb_decode.block_ids`), read from those 128 intermediate rows."""
    d = _dims("tp4", rank, moe_tpb=True)
    experts, blocks = block_ids(rank, QWEN4_A3B)
    assert WT.tpb_blocks(d) == list(zip(experts, blocks))
    up_gate = rank_manifest(WT.MODEL_WEIGHTS, d, "tp4")["l0_tpb_w1"]
    assert len(up_gate) == NUM_EXPERTS
    for j, ((keys, index, cuts, _), e, b) in enumerate(zip(up_gate, experts, blocks)):
        prefix = f"model.language_model.layers.0.mlp.experts.{e}"
        assert keys == (f"{prefix}.up_proj.weight", f"{prefix}.gate_proj.weight")
        assert index == (j,)
        assert all(c == (slice(128 * b, 128 * (b + 1)),) for c in cuts)
    without = rank_manifest(WT.MODEL_WEIGHTS, _dims("tp4", rank, moe_tpb=False), "tp4")
    assert not {k for k in without if "tpb_" in k}

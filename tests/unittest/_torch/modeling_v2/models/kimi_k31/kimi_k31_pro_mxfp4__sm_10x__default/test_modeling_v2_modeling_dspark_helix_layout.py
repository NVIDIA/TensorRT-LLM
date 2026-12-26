# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The DSpark drafter's layout on a Helix TP x CP deployment: its context pages follow the target's CP groups and
its query and KV heads split over the TP ranks, so every rank's share of the heads is the one ``o_proj`` takes on the
flattened TP x CP group. CPU only: the attention holders are built without their sharded projections."""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_mxfp4__sm_10x__default.modeling import (
    dspark_helix_mapping,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec.dspark_drafter import DSparkAttention
from tensorrt_llm.mapping import Mapping

# The L0 CPU stages run `pytest -m cpu_only` and collect only files that carry this marker.
pytestmark = pytest.mark.cpu_only

# The drafter's head counts (96 query heads over 16 KV heads) at a small width.
_HEADS, _KV_HEADS, _HEAD_DIM = 96, 16, 2
_DRAFTER = SimpleNamespace(
    hidden_size=8,
    num_attention_heads=_HEADS,
    num_key_value_heads=_KV_HEADS,
    head_dim=_HEAD_DIM,
    torch_dtype=torch.bfloat16,
    rms_norm_eps=1e-6,
)


def _target_mapping(tp: int, cp: int, rank: int, **kwargs) -> Mapping:
    return Mapping(
        world_size=tp * cp,
        rank=rank,
        tp_size=tp,
        cp_size=cp,
        cp_config={"cp_type": "HELIX"},
        **kwargs,
    )


@pytest.mark.parametrize(
    "tp, cp",
    [(1, 8), (2, 4), (4, 2), (2, 8), (8, 2)],
    ids=["tp1xcp8", "tp2xcp4", "tp4xcp2", "tp2xcp8", "tp8xcp2"],
)
def test_dspark_helix_layout_covers_every_head_once(tp, cp):
    covered = []
    for rank in range(tp * cp):
        target = _target_mapping(tp, cp, rank)
        # The causal LM builds the drafter's config on the repurposed mapping (CP ranks become TP ranks).
        draft_config = SimpleNamespace(mapping=target.repurpose_helix_cp_to_tp(), _frozen=True)
        helix = dspark_helix_mapping(draft_config)
        assert draft_config.mapping is helix and draft_config._frozen
        assert helix.has_cp_helix()
        assert (helix.tp_size, helix.cp_size) == (tp, cp)
        assert (helix.tp_rank, helix.cp_rank) == (rank // cp, rank % cp)
        # The drafter's partials are merged over the ranks that hold the target's pages of the same requests.
        assert helix.cp_group == target.cp_group

        repurposed = helix.repurpose_helix_cp_to_tp()
        model_config = SimpleNamespace(pretrained_config=_DRAFTER, mapping=repurposed)
        attn = DSparkAttention(model_config, context_kv_only=True, mapping_with_cp=helix)
        # q_proj is column-sharded over this mapping: the TP ranks alone, the same on a CP group's ranks.
        assert (attn.mapping.tp_size, attn.mapping.tp_rank) == (tp, rank // cp)
        assert attn.num_heads_tp == _HEADS // tp
        assert attn.num_kv_heads_tp == _KV_HEADS // tp
        assert attn.kv_head_start == (rank // cp) * (_KV_HEADS // tp)
        assert attn.num_heads_tp_cp == _HEADS // (tp * cp)
        # This rank's heads: the cp_rank-th share of its TP rank's, which is its share on the flattened group.
        first = attn.mapping.tp_rank * attn.num_heads_tp + helix.cp_rank * attn.num_heads_tp_cp
        assert first == repurposed.tp_rank * attn.num_heads_tp_cp
        # Its query heads read its own KV heads.
        group = _HEADS // _KV_HEADS
        assert first // group in range(
            attn.kv_head_start, attn.kv_head_start + attn.num_kv_heads_tp
        )
        covered.extend(range(first, first + attn.num_heads_tp_cp))
    assert covered == list(range(_HEADS))


def test_dspark_helix_mapping_keeps_the_moe_split():
    target = _target_mapping(2, 4, 5, moe_tp_size=2, moe_ep_size=4)
    helix = dspark_helix_mapping(SimpleNamespace(mapping=target, _frozen=False))
    assert (helix.tp_size, helix.cp_size, helix.moe_tp_size, helix.moe_ep_size) == (2, 4, 2, 4)


def test_dspark_has_no_helix_mapping_without_helix():
    draft_config = SimpleNamespace(mapping=Mapping(world_size=8, rank=3, tp_size=8), _frozen=True)
    mapping = draft_config.mapping
    assert dspark_helix_mapping(draft_config) is None
    assert draft_config.mapping is mapping


def test_dspark_attention_refuses_kv_heads_that_do_not_split_over_tp():
    helix = _target_mapping(32, 2, 0)
    model_config = SimpleNamespace(
        pretrained_config=_DRAFTER, mapping=helix.repurpose_helix_cp_to_tp()
    )
    with pytest.raises(ValueError, match="16 KV heads do not split over 32 attention TP ranks"):
        DSparkAttention(model_config, context_kv_only=True, mapping_with_cp=helix)

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The sm_103 tp16 ModelCore's 16-rank layout (``hybrid.py``), CPU only.

Rank ``r`` of the 16-rank decode worker runs the TP8 code on slice ``r // 2`` of the interleaved replica group
``{r % 2, r % 2 + 2, ...}``, holds the KV head the 16-rank engine gives it, and computes group ``r % 2``'s share of each
decode step's routed experts; the engine's own mapping stays the 16-rank one.
"""

import types

import pytest

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_103__tp16 import (
    hybrid,
)
from tensorrt_llm.mapping import Mapping

pytestmark = pytest.mark.cpu_only

_KV_HEADS = 4


def _tp16(rank: int) -> Mapping:
    return Mapping(
        world_size=16, rank=rank, gpus_per_node=4, tp_size=16, moe_tp_size=16, moe_ep_size=1
    )


@pytest.mark.parametrize("rank", range(16))
def test_attention_mapping_is_the_interleaved_tp8_replica_group(rank):
    m = hybrid.attention_mapping(_tp16(rank))
    assert (m.world_size, m.tp_size, m.cp_size, m.moe_tp_size, m.moe_ep_size) == (16, 8, 2, 8, 1)
    assert m.is_replica_group
    assert list(m.tp_group) == [rank % 2 + 2 * i for i in range(8)]
    assert m.tp_rank == rank // 2


@pytest.mark.parametrize("rank", range(16))
def test_a_rank_holds_the_kv_head_the_16_rank_engine_gives_it(rank):
    """TP8 slice ``r // 2`` owns KV head ``(r // 2) // 2``; a 16-rank engine with 4 KV heads gives rank r head
    ``r // 4``, so the cache transfer from a context worker needs no remapping."""
    slice_ = hybrid.attention_mapping(_tp16(rank)).tp_rank
    assert slice_ // (8 // _KV_HEADS) == rank // (16 // _KV_HEADS)


@pytest.mark.parametrize("rank", range(16))
def test_each_group_takes_its_share_of_the_experts_at_the_decode_step(rank):
    facts = hybrid.Tp16Layout(_tp16(rank), hybrid.attention_mapping(_tp16(rank)))
    assert facts.group == rank % 2
    assert facts.expert_split == rank % 2 + 1
    # The shared expert is computed by one group only, so the 16-rank boundary sum counts it once.
    assert facts.shared == (rank % 2 == 0)
    assert facts.takes(hybrid.EXPERT_SPLIT_TOKENS)
    assert not any(facts.takes(n) for n in range(1, hybrid.EXPERT_SPLIT_TOKENS))


@pytest.mark.parametrize(
    "mapping_kwargs",
    [
        dict(world_size=8, tp_size=8, moe_tp_size=8, moe_ep_size=1),
        dict(world_size=16, tp_size=16, moe_tp_size=1, moe_ep_size=16),
        dict(world_size=16, tp_size=8, pp_size=2, moe_tp_size=8, moe_ep_size=1),
    ],
    ids=["tp8", "tp16_ep16", "tp8_pp2"],
)
def test_another_topology_is_refused(mapping_kwargs):
    config = types.SimpleNamespace(mapping=Mapping(**mapping_kwargs))
    assert not hybrid.is_tp16_topology(config.mapping)
    with pytest.raises(ValueError, match="TP16 / MoE TP16 / EP1"):
        hybrid.split_model_config(config)


def test_the_engine_mapping_is_kept():
    """The model config the ModelCore builds from carries the replica-group mapping; the engine's (the KV cache, the
    cache transceiver, the executor) keeps the 16-rank one."""
    engine_config = types.SimpleNamespace(mapping=_tp16(5), _frozen=False)
    config, facts = hybrid.split_model_config(engine_config)
    assert engine_config.mapping.tp_size == 16
    assert config.mapping.tp_size == 8 and config.mapping.is_replica_group
    assert facts.moe_mapping is engine_config.mapping
    assert facts.attn_mapping is config.mapping
    assert facts.rank == 5

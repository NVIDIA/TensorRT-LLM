# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The 16-rank layout of this ModelCore: two TP8 replica groups with the routed experts split between them.

The decode worker is launched with ``tensor_parallel_size: 16``, ``moe_tensor_parallel_size: 16``,
``moe_expert_parallel_size: 1`` and attention DP off. Rank ``r`` of 16:

* Attention group ``r % 2``, local rank ``r // 2``: every attention, dense-MLP, embedding, head, drafter and sampler
  path runs the TP8 code of this ModelCore on TP8 slice ``r // 2`` over the group's 8 ranks (a ``Mapping`` with
  ``tp_size=8, cp_size=2``, whose TP groups are the interleaved ranks ``{g, g + 2, ..., g + 14}``). Both groups hold
  the same weights and the same KV and compute the same bits. Slice ``r // 2`` owns KV head ``r // 4``, which is the
  head the 16-rank engine's cache transceiver gives rank r (KV-head duplication), so the transfer from a prefill worker
  needs no remapping.
* The routed experts of a decode step of ``EXPERT_SPLIT_TOKENS`` rows (one request with its 7 drafts): every rank keeps
  its TP8 slice of every expert, and group ``r % 2`` computes its share of each call's distinct routed experts
  (``M3MoeState(expert_split=r % 2 + 1)``: group 0 the first ceil(D / 2) in the engine's slot order, with the shared
  expert; group 1 the rest). The MoE boundary all-reduce (residual + next input norm) then runs over all 16 ranks.
* Every other MoE call (other row counts, context steps, the generic layers) runs the TP8 engine (or the generic MoE)
  within the group with the group's 8-rank boundary: exactly the TP8 function.

The 16-rank boundary sums 16 partials in rank order instead of 8: outputs differ from TP8 in the last bits.
"""

from __future__ import annotations

import copy

from tensorrt_llm.logger import logger
from tensorrt_llm.mapping import Mapping

# The decode-engine row count the expert split serves (the engine's owned-expert mask covers 8 rows).
EXPERT_SPLIT_TOKENS = 8
WORLD = 16
GROUPS = 2
_LOGGED = []


def is_tp16_topology(mapping) -> bool:
    """The 16-rank decode topology this layout serves: TP16 attention, MoE TP16, no EP, no attention DP / PP / CP."""
    return (
        int(mapping.world_size) == WORLD
        and int(mapping.tp_size) == WORLD
        and int(mapping.pp_size) == 1
        and int(mapping.cp_size) == 1
        and int(mapping.moe_tp_size) == WORLD
        and int(mapping.moe_ep_size) == 1
        and not mapping.enable_attention_dp
    )


def attention_mapping(mapping: Mapping) -> Mapping:
    """The TP8 view of rank ``mapping.rank``'s attention group: ``tp_size`` 8, ``tp_rank`` r // 2, ``tp_group`` the
    interleaved ranks r % 2, r % 2 + 2, ..., expressed as a context-parallel size of 2 so that every TP-group
    collective (the MPI splits keyed on ``cp_rank``, ``tp_group`` lists, ``tp_rank``) addresses the group. Marked
    ``is_replica_group``: the CP coordinate is a replica index, never a sequence split (no helix / ulysses config)."""
    m = Mapping(
        world_size=WORLD,
        rank=int(mapping.rank),
        gpus_per_node=int(mapping.gpus_per_node),
        tp_size=WORLD // GROUPS,
        cp_size=GROUPS,
        pp_size=1,
        moe_tp_size=WORLD // GROUPS,
        moe_ep_size=1,
        enable_attention_dp=False,
    )
    m.is_replica_group = True
    want = [int(mapping.rank) % GROUPS + GROUPS * i for i in range(WORLD // GROUPS)]
    if list(m.tp_group) != want or int(m.tp_rank) != int(mapping.rank) // GROUPS:
        raise RuntimeError(
            f"TP16 replica groups: the attention mapping of rank {mapping.rank} has TP group {list(m.tp_group)} / "
            f"rank {m.tp_rank}, expected {want} / {int(mapping.rank) // GROUPS}"
        )
    return m


class Tp16Layout:
    """Rank-local facts of the layout: the 16-rank MoE mapping, the attention mapping, the group and its expert
    share."""

    def __init__(self, moe_mapping: Mapping, attn_mapping: Mapping) -> None:
        self.moe_mapping = moe_mapping
        self.attn_mapping = attn_mapping
        self.rank = int(moe_mapping.rank)
        self.group = self.rank % GROUPS
        self.slice = self.rank // GROUPS
        self.shared = self.group == 0
        # This group's share of the distinct routed experts: 1 the first half, 2 the rest.
        self.expert_split = self.group + 1

    def takes(self, num_tokens: int) -> bool:
        """Whether a decode step of ``num_tokens`` rows runs the 16-rank engine (else the TP8 MoE within the group)."""
        return num_tokens == EXPERT_SPLIT_TOKENS

    def describe(self) -> str:
        return (
            f"rank {self.rank}/{WORLD}: attention group {self.group} (TP8 slice {self.slice}, "
            f"group ranks {list(self.attn_mapping.tp_group)}), at {EXPERT_SPLIT_TOKENS} rows "
            f"{'the first' if self.expert_split == 1 else 'the second'} half of each call's distinct routed "
            f"experts on the TP8 slice, shared expert {'here' if self.shared else 'on group 0'}"
        )


def split_model_config(model_config):
    """(the model config with the attention mapping, the layout's facts). The engine's own config (the KV cache, the
    cache transceiver, the executor) keeps the 16-rank mapping. Raises ``ValueError`` on another topology: ``route``
    admits only this one."""
    mapping = model_config.mapping
    if not is_tp16_topology(mapping):
        raise ValueError(
            "this ModelCore runs a TP16 / MoE TP16 / EP1 decode worker without attention DP; got "
            f"world {mapping.world_size}, tp {mapping.tp_size}, moe_tp {mapping.moe_tp_size}, "
            f"moe_ep {mapping.moe_ep_size}, attention DP {mapping.enable_attention_dp}"
        )
    attn = attention_mapping(mapping)
    cfg = copy.copy(model_config)
    frozen = getattr(cfg, "_frozen", False)
    cfg._frozen = False
    cfg.mapping = attn
    cfg._frozen = frozen
    facts = Tp16Layout(mapping, attn)
    if not _LOGGED:
        _LOGGED.append(True)
        logger.info(
            f"[M3 dispatch] TP16 replica groups with the routed experts split: {facts.describe()}"
        )
    return cfg, facts


__all__ = [
    "EXPERT_SPLIT_TOKENS",
    "Tp16Layout",
    "attention_mapping",
    "is_tp16_topology",
    "split_model_config",
]

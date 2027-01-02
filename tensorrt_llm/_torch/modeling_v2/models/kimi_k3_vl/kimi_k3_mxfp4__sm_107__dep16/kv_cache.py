# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The KV cache manager, the KDA step metadata and the admission planner this ModelCore declares.

* :class:`K3Dep16HybridCacheManager` (``RuntimeHooks.kv_cache_manager_cls``): the engine's
  ``KimiK3HybridCacheManager`` on KV cache manager V2 (KDA conv and FP32 recurrent-state pools, the BF16 MLA latent
  pages) with a gate on disaggregated gen-init admission. Without speculative decoding it keeps no replay state, and
  it takes no appended draft layers.
* :class:`KdaMetadata` (``mamba_metadata_cls``): the engine's ``Mamba2Metadata`` plus the packed-prefill schedule
  that every KDA layer of a step shares (``kda_max_seqlen``, ``kda_seq_order``, ``kda_cu_chunks``).
* :class:`CountFirstAdmission` (``RuntimeHooks.kv_balanced_admission_planner``): with
  ``attention_dp_config.enable_kv_balanced_admission`` each request goes to the rank with the fewest requests.
"""

from __future__ import annotations

import sys
from collections import defaultdict
from itertools import accumulate
from typing import Optional

if sys.version_info[:2] >= (3, 12):
    from typing import override
else:
    from typing_extensions import override

import torch

from tensorrt_llm._torch.attention.backends.interface import AttentionMetadata
from tensorrt_llm._torch.modules.kimi_kda.cache_manager import (
    KimiK3HybridCacheManager as _EngineKimiK3HybridCacheManager,
)
from tensorrt_llm._torch.modules.mamba.mamba2_metadata import Mamba2Metadata
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequestState, get_draft_token_length
from tensorrt_llm._utils import prefer_pinned
from tensorrt_llm.runtime.kv_cache_manager_v2 import GPU_LEVEL

#: Tokens of decode growth per resident generation request that a gen-init admission leaves free.
GEN_INIT_DECODE_HEADROOM_TOKENS = 1024
_DISAGG_GENERATION_INIT = LlmRequestState.DISAGG_GENERATION_INIT.value
#: The engine's admission window (requests at the head of the queue to choose among), at least.
ADMISSION_WINDOW = 32
#: Count-first KV slack: a rank may take a request while its KV stays within this factor of the mean KV per rank.
COUNT_FIRST_KV_SLACK = 1.1


class KdaMetadata(Mamba2Metadata):
    """Stable int32 slots / starts and int64 offsets of the engine's metadata, plus the packed-prefill schedule.

    The KDA layers read ``state_indices``, ``has_initial_states``, ``query_start_loc``, ``query_start_loc_long``,
    ``kda_seq_order``, ``kda_cu_chunks`` and ``kda_max_seqlen``. ``prepare`` fills them once per step.
    """

    prefill_chunk_alignment = 16

    def __init__(self, max_batch_size: int, chunk_size: int, max_num_tokens: int) -> None:
        super().__init__(max_batch_size, chunk_size, max_num_tokens)
        self.kda_max_seqlen = 0
        # Both rows start 16-byte aligned. One copy refreshes the schedule of all layers; the device storage stays
        # fixed for CUDA graph replay.
        width = ((max_batch_size + 1 + 3) // 4) * 4
        self._kda_schedule = torch.zeros((2, width), dtype=torch.int32, device="cuda")
        self.kda_seq_order = self._kda_schedule[0, :0]
        self.kda_cu_chunks = self._kda_schedule[1, :1]

    def prepare(self, attn_metadata: AttentionMetadata) -> None:
        context_lengths = attn_metadata.seq_lens[: attn_metadata.num_contexts].tolist()
        assert all(length > 0 for length in context_lengths), (
            f"Expected positive context lengths, got {context_lengths}"
        )
        super().prepare(attn_metadata)
        self.kda_max_seqlen = max(context_lengths, default=0)
        n = len(context_lengths)
        self.kda_seq_order = self._kda_schedule[0, :n]
        self.kda_cu_chunks = self._kda_schedule[1, : n + 1]
        if not n:
            return
        order = sorted(range(n), key=lambda i: (-context_lengths[i], i))
        chunks = list(accumulate(((length + 15) // 16 for length in context_lengths), initial=0))
        width = self._kda_schedule.shape[1]
        # A fresh pinned source: a later prepare cannot overwrite a copy still in flight.
        host_schedule = torch.tensor(
            [order + [0] * (width - n), chunks + [0] * (width - n - 1)],
            dtype=torch.int32,
            device="cpu",
            pin_memory=prefer_pinned(),
        )
        self._kda_schedule.copy_(host_schedule, non_blocking=True)


class _DecodeHeadroomPass:
    """One scheduling pass of the gen-init admission gate.

    A disaggregated gen-init request takes its whole prompt's KV in one allocation, while a decoding request grows one
    block at a time. Once admissions have filled the pool, a decoding request whose last block is full cannot grow,
    and its failed allocation stops the scheduling pass. A gen-init request is therefore admitted only if, after its
    prompt blocks, each pool group still holds the next ``lookahead_tokens`` (capped by the tokens each request may
    still generate) of every resident generation request, its own included. Everything is read on this rank.
    """

    _RESIDENT_STATE_VALUES = frozenset(
        state.value
        for state in (
            LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS,
            LlmRequestState.DISAGG_GENERATION_TRANS_COMPLETE,
            LlmRequestState.GENERATION_IN_PROGRESS,
        )
    )

    def __init__(self, kv_cache_manager, requests, lookahead_tokens: int) -> None:
        self._kv = kv_cache_manager
        self._tokens_per_block = kv_cache_manager.tokens_per_block
        self._lookahead_tokens = lookahead_tokens
        self._slots_per_block = kv_cache_manager.token_growth_slots_per_block()
        self._available = list(kv_cache_manager.get_available_primary_slots())
        self.reserved_blocks = 0
        for req in requests:
            if req.state_value not in self._RESIDENT_STATE_VALUES:
                continue
            if not kv_cache_manager.is_request_active(req.py_request_id):
                continue
            cache = kv_cache_manager.kv_cache_map.get(req.py_request_id)
            if cache is not None:
                self.reserved_blocks += self._growth_blocks(req, cache.capacity)

    def _blocks(self, tokens: int) -> int:
        return -(-tokens // self._tokens_per_block)

    def _growth_blocks(self, req, capacity: int) -> int:
        max_new_tokens = getattr(req, "py_max_new_tokens", None)
        lookahead = self._lookahead_tokens
        if max_new_tokens is not None:
            generated = max(0, req.get_num_tokens(0) - req.prompt_len)
            lookahead = min(lookahead, max(0, max_new_tokens - generated))
        tokens = lookahead + get_draft_token_length(req)
        return self._blocks(capacity + tokens) - self._blocks(capacity)

    def _admission_blocks(self, req) -> tuple[int, int]:
        """(prompt blocks still to allocate, growth blocks after them) for ``req``."""
        cache = self._kv.kv_cache_map.get(req.py_request_id)
        held = cache.capacity if cache is not None else 0
        target = max(
            held,
            req.prompt_len + get_draft_token_length(req) + self._kv._kv_alloc_extra_tokens,
        )
        return self._blocks(target) - self._blocks(held), self._growth_blocks(req, target)

    def admits(self, req) -> Optional[tuple[int, int]]:
        """The blocks ``req`` would take, or None when the pool cannot spare them."""
        prompt_blocks, growth_blocks = self._admission_blocks(req)
        need = prompt_blocks + growth_blocks + self.reserved_blocks
        if all(
            self._available[pool_group] >= slots * need
            for pool_group, slots in self._slots_per_block.items()
        ):
            return prompt_blocks, growth_blocks
        return None

    def commit(self, blocks: tuple[int, int]) -> None:
        """Account for an admitted request: its prompt blocks are taken, its growth reserved."""
        prompt_blocks, growth_blocks = blocks
        for pool_group, slots in self._slots_per_block.items():
            self._available[pool_group] -= slots * prompt_blocks
        self.reserved_blocks += growth_blocks


class K3Dep16HybridCacheManager(_EngineKimiK3HybridCacheManager):
    """The engine's Kimi K3 hybrid KDA / MLA manager with the gen-init admission gate."""

    # The gate's state for the current scheduling pass (``prepare_expect_snapshot_points``); None admits as usual.
    _gen_init_pass: Optional[_DecodeHeadroomPass] = None

    @override
    def __init__(self, **pool_args) -> None:
        # Stochastic rounding applies to an FP16 recurrent state only; this state is FP32 (routing).
        pool_args.pop("mamba_ssm_stochastic_rounding", None)
        super().__init__(**pool_args)

    @classmethod
    @override
    def accepts_appended_draft_layers(cls) -> bool:
        """The ModelCore runs no drafter."""
        return False

    @override
    def prepare_expect_snapshot_points(self, requests) -> None:
        """Also starts the scheduling pass's gen-init admission gate.

        The executor calls this with its active requests before each scheduling pass, so the gate reads the free
        slots and the resident requests' growth before any allocation of the pass.
        """
        super().prepare_expect_snapshot_points(requests)
        self._gen_init_pass = (
            _DecodeHeadroomPass(self, requests, GEN_INIT_DECODE_HEADROOM_TOKENS)
            if any(req.state_value == _DISAGG_GENERATION_INIT for req in requests)
            else None
        )

    @override
    def prepare_disagg_gen_init(self, req) -> bool:
        """The engine's preparation, once this pass's gate admits ``req``; a request it holds back is retried in a
        later pass."""
        gate = self._gen_init_pass
        blocks = None
        if gate is not None:
            blocks = gate.admits(req)
            if blocks is None:
                return False
        if not super().prepare_disagg_gen_init(req):
            return False
        if blocks is not None:
            gate.commit(blocks)
        return True

    def token_growth_slots_per_block(self) -> dict[int, int]:
        """GPU pool group -> slots it gives a request for each block of tokens the request grows.

        Every full-attention layer group of a pool group takes one slot per ``tokens_per_block`` tokens of capacity;
        the KDA state does not grow with tokens. The layout is fixed at construction.
        """
        growth = getattr(self, "_token_growth_slots_per_block", None)
        if growth is None:
            growth = defaultdict(int)
            for pool_group_id, window_size, kind in self._stats_life_cycle_metadata().values():
                if (
                    kind == "attention"
                    and window_size is not None
                    and window_size >= self.max_seq_len
                ):
                    growth[pool_group_id] += 1
            growth = dict(growth)
            self._token_growth_slots_per_block = growth
        return growth

    def get_available_primary_slots(self) -> list[int]:
        """Available slots of each GPU pool group, indexed by pool group."""
        return [pool.available for pool in self._get_storage_statistics(GPU_LEVEL)]


class CountFirstAdmission:
    """Attention-DP KV-balanced admission that places each request on the rank with the fewest requests.

    An attention-DP decode step follows the busiest rank's request count more than its KV. Each admitted request goes
    to the rank with the fewest requests, then the least KV, among the ranks whose KV after it stays within
    ``COUNT_FIRST_KV_SLACK`` of the mean KV per rank (else to the least-KV rank). When every candidate fits, the
    planner places the largest first; otherwise it admits groups in priority order with forced candidates first. Every
    rank computes the same plan from the same all-gathered inputs.
    """

    def window(self, max_new_requests: int, free_slots: int) -> int:
        return max(ADMISSION_WINDOW, min(max_new_requests, free_slots))

    def plan(
        self,
        *,
        candidate_tokens: list[int],
        candidate_forced: list[bool],
        rank_tokens: list[int],
        rank_num_requests: list[int],
        max_requests_per_rank: int,
        max_new_requests: int,
        candidate_groups: list[int],
    ) -> list[tuple[int, int]]:
        loads = list(rank_tokens)
        counts = list(rank_num_requests)
        num_ranks = len(counts)
        free = [max(0, max_requests_per_rank - count) for count in counts]
        candidates = list(range(len(candidate_tokens)))
        budget = min(max_new_requests, sum(free), len(candidates))
        if budget <= 0:
            return []
        if budget >= len(candidates):
            order = sorted(candidates, key=lambda i: (-candidate_tokens[i], i))
        else:
            order = sorted(
                candidates, key=lambda i: (candidate_groups[i], not candidate_forced[i], i)
            )[:budget]
        plan = []
        for idx in order:
            tokens = candidate_tokens[idx]
            ranks = [r for r in range(num_ranks) if free[r] > 0]
            ceiling = COUNT_FIRST_KV_SLACK * (sum(loads) + tokens) / num_ranks
            fit = [r for r in ranks if loads[r] + tokens <= ceiling]
            if fit:
                rank = min(fit, key=lambda r: (counts[r], loads[r], r))
            else:
                rank = min(ranks, key=lambda r: (loads[r], counts[r], r))
            plan.append((idx, rank))
            loads[rank] += tokens
            counts[rank] += 1
            free[rank] -= 1
        return plan


__all__ = ["CountFirstAdmission", "K3Dep16HybridCacheManager", "KdaMetadata"]

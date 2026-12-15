# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GDN replay of the cached history (MTP verify steps), with the 32-wide value tile.

The replay kernel advances a request's recurrent-state checkpoint by the tokens the last step accepted (from the
cached ``u``/``k``/``G`` history) and then computes the outputs of this step's ``T`` tokens. Its launch splits the
128-wide value dimension into tiles. For few-request decode steps (``N * HV <= 64`` head tiles, K = V = 128, the
TP4 Qwen3.5-27B shape with 12 value heads per rank) the stock launch takes one 128-wide tile per (request, head),
a grid too small to fill the GPU. This op takes a 32-wide tile instead (4x the CTAs, same arithmetic per output
element): outputs and committed states equal the 128-wide launch bitwise.

The kernel and its launch heuristics live in ``_cached_replay`` (a self-contained copy; the history/commit layout is
the one ``Qwen35HybridCacheManager`` serves).
"""

from __future__ import annotations

from typing import Optional

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ._cached_replay import fused_recurrent_gated_delta_rule_cached_replay_update

REPLAY_VALUE_TILE = 32


def _cell(why: str, n: int, t: int) -> Cell:
    return Cell(why=why, spec=dict(n=n, t=t, h=4, hv=12, k=128, v=128, hist=16))


class CachedReplay(OpWrapper):
    """GDN cached replay update: ``q``/``k`` ``[N, T, H, 128]``, ``v`` ``[N, T, HV, 128]``, gates ``g``/``beta``
    ``[N, T, HV]``; returns the output ``[N, T, HV, 128]`` and commits the checkpoint in ``ssm_states``.
    ``replay_value_tile`` is 32 (the tuned tile for few-request steps) or ``None`` (the stock launch)."""

    ARCHS = frozenset({Arch.SM_120})

    CELLS: tuple[Cell, ...] = (
        _cell("one request, MTP-3 verify (T=4)", 1, 4),
        _cell("four requests, MTP-3 verify", 4, 4),
        _cell("five requests, last few-request row (60 head tiles)", 5, 4),
        _cell("one request, T=2", 1, 2),
    )

    note = """
    Metadata consumed: the replay history (`old_u`, `old_k`, `old_G`), `cache_buf_idx`, `prev_num_accepted_tokens`,
    `state_indices` from the cache manager.

    Preconditions: K = V = 128, T <= 8, history_size >= T. The 32-wide tile applies when `N * HV <= 64` and the
    state is not the tuned bf16 4:1 mapping; otherwise the launch is the stock one and the argument has no effect.

    Numerics: the tile only changes how work is split; every output element and committed state is bitwise equal to
    the stock launch's.
    """

    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        ssm_states: torch.Tensor,
        state_indices: torch.Tensor,
        old_u: torch.Tensor,
        old_k: torch.Tensor,
        old_G: torch.Tensor,
        cache_buf_idx: torch.Tensor,
        prev_num_accepted_tokens: torch.Tensor,
        history_size: int,
        replay_value_tile: Optional[int] = None,
        **launch_kwargs,
    ) -> torch.Tensor:
        return fused_recurrent_gated_delta_rule_cached_replay_update(
            q,
            k,
            v,
            g,
            beta,
            ssm_states,
            state_indices,
            old_u,
            old_k,
            old_G,
            None,
            cache_buf_idx,
            prev_num_accepted_tokens,
            history_size,
            replay_value_tile=replay_value_tile,
            **launch_kwargs,
        )

    def reference(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        ssm_states: torch.Tensor,
        state_indices: torch.Tensor,
        old_u: torch.Tensor,
        old_k: torch.Tensor,
        old_G: torch.Tensor,
        cache_buf_idx: torch.Tensor,
        prev_num_accepted_tokens: torch.Tensor,
        history_size: int,
        replay_value_tile: Optional[int] = None,
        **launch_kwargs,
    ) -> torch.Tensor:
        """The stock launch with the widest value tile (``block_v=128``); ``replay_value_tile`` is ignored. The caller
        passes the same ``ssm_states`` copy it gave `__call__`, since the call commits into it."""
        return fused_recurrent_gated_delta_rule_cached_replay_update(
            q,
            k,
            v,
            g,
            beta,
            ssm_states,
            state_indices,
            old_u,
            old_k,
            old_G,
            None,
            cache_buf_idx,
            prev_num_accepted_tokens,
            history_size,
            replay_value_tile=None,
            **{**launch_kwargs, "block_v": 128},
        )

    def is_valid(self, q, k, v, g, beta, ssm_states, *args, replay_value_tile=None, **kw) -> None:
        assert q.shape[-1] == 128 and v.shape[-1] == 128, (
            "the value tile is certified for K = V = 128"
        )
        assert replay_value_tile in (None, REPLAY_VALUE_TILE), (
            "replay_value_tile must be 32 or None"
        )


cached_replay = CachedReplay()

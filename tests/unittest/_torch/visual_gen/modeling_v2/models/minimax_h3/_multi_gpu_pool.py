# SPDX-FileCopyrightText: Copyright (c) 2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared persistent rank-pool launcher and reference helper for MiniMax-H3 SM100 multi-GPU tests."""

from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn.functional as F

from tensorrt_llm._utils import get_sm_version

__extra_import_path__ = ["../../.."]

_PARENTS = Path(__file__).resolve().parents
for _root in (_PARENTS[3], _PARENTS[1], _PARENTS[5]):
    _root_str = str(_root)
    if _root_str not in sys.path:
        sys.path.insert(0, _root_str)


def is_sm100_multi_gpu(world_size: int) -> bool:
    return (
        torch.cuda.is_available()
        and torch.cuda.device_count() >= world_size
        and get_sm_version() == 100
    )


def run_sm100_ranks(
    world_size: int,
    fn: Callable[..., None],
    *args: Any,
    timeout: float = 300.0,
    **kwargs: Any,
) -> None:
    if not is_sm100_multi_gpu(world_size):
        pytest.skip(f"Requires {world_size} SM100 CUDA GPUs")
    from multi_gpu._worker_pool import run_distributed

    run_distributed(
        world_size,
        fn,
        *args,
        dist_backend="nccl",
        timeout=timeout,
        preload=("tensorrt_llm",),
        **kwargs,
    )


def collective_qkv_sdpa_reference(
    per_rank_inputs: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    weight: torch.Tensor,
    norm_q: torch.Tensor,
    norm_k: torch.Tensor,
    *,
    rank: int,
    valid_seq_len: int,
    scale: float,
    rank_rows: tuple[int, ...],
) -> torch.Tensor:
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.ops.rope import (
        apply_minimax_h3_rotary_emb,
    )

    num_heads, head_dim = 56, 128
    hd = num_heads * head_dim

    def _rms(t: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        tf = t.float()
        return (tf * torch.rsqrt(tf.pow(2).mean(-1, keepdim=True) + 1e-6) * w.float()).to(
            torch.bfloat16
        )

    qs, ks, vs = [], [], []
    for x_r, cos_r, sin_r in per_rank_inputs:
        qkv = F.linear(x_r.float(), weight.float()).to(torch.bfloat16)
        s_r = x_r.shape[0]
        q = apply_minimax_h3_rotary_emb(
            _rms(qkv[:, :hd].view(1, s_r, num_heads, head_dim), norm_q), cos_r, sin_r
        )
        k = apply_minimax_h3_rotary_emb(
            _rms(qkv[:, hd : 2 * hd].view(1, s_r, num_heads, head_dim), norm_k), cos_r, sin_r
        )
        v = qkv[:, 2 * hd :].view(1, s_r, num_heads, head_dim)
        qs.append(q)
        ks.append(k)
        vs.append(v)
    q_all = torch.cat(qs, dim=1)
    k_all = torch.cat(ks, dim=1)
    v_all = torch.cat(vs, dim=1)
    s_total = q_all.shape[1]
    s_run = min(valid_seq_len, s_total)
    out = (
        F.scaled_dot_product_attention(
            q_all[:, :s_run].transpose(1, 2).float(),
            k_all[:, :s_run].transpose(1, 2).float(),
            v_all[:, :s_run].transpose(1, 2).float(),
            scale=scale,
        )
        .transpose(1, 2)
        .to(torch.bfloat16)
    )
    if s_run < s_total:
        out = F.pad(out, (0, 0, 0, 0, 0, s_total - s_run))
    row_start = sum(rank_rows[:rank])
    row_end = row_start + rank_rows[rank]
    return out[:, row_start:row_end, :, :].contiguous()

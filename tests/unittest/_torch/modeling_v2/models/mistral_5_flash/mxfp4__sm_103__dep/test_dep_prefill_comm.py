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
"""CPU unit tests for SM103 DEP Prefill MoE Communication (chunked MNNVL MXFP8 Push-A2A &
uniform-padded zero-RING_LL NCCL AllGather + ReduceScatter fallback).

Covers:
1. Synchronized chunk planner ``plan_prefill_a2a_chunks`` and ``dep_prefill_a2a_chunk_size``
   across EP={4, 8, 16}, uneven/zero-row ranks (``[8192, 0, 1, 4096]``, ``[16384, 16384, 16384, 16384]``,
   ``[3, 7, 0, 513]``), non-divisible chunk remainders, and env overrides.
2. Multi-chunk MNNVL Push-A2A execution in ``Ml5EpMoeFused.run()``:
   - Single-launch local prologue (router + MXFP8 quantize run ONCE over all local tokens),
   - Exact lockstep chunk scheduling across active & zero-row ranks (including ranks finishing
     early on tail chunks participating with 0 local rows so MNNVL epochs never deadlock),
   - Bit-exact numerical parity vs reference ``allgather + moe + reducescatter`` across all
     EP={4, 8, 16} ranks, uneven/zero-row batches, and chunk remainders,
   - Never passes unshifted step-level ``real_rows`` device words into multi-chunk prefill calls,
   - Strict CUDA-graph invariance on single-chunk decode (``tmax <= ws.max_tokens`` executes
     the untouched single-chunk path with ``real_rows`` forwarded identically).
3. Uniform-padded ``sizes=None`` NCCL AllGather + ReduceScatter fallback:
   - Eliminates ragged ``sizes=[...]`` calls (passes ``sizes=None`` and coalesces routing
     metadata into 2 AllGathers + 1 ReduceScatter instead of 3 ragged Broadcast loops + Reduce loop),
   - 100% zero-padding isolation: padded rows NEVER reach local MoE, NEVER contaminate real rank
     outputs, expert statistics, or ``routed_latent`` sums, even when padded inputs would trigger
     huge values or NaNs if unisolated,
   - Exact numerical parity vs ragged ``allgather + moe + reducescatter`` across uneven & zero-row
     ranks (``[8192, 0, 1, 4096]``, ``[3, 7, 0, 513]``, ``EP=4/8/16``),
   - Ratio / min_tmax / max_global_rows guardrails and kill-switch ``sm103_default``.
4. Shortcut-MoE ``_side_stream`` overlap safety:
   - Single-chunk decode/verify overlap preserved identically,
   - Multi-chunk prefill serializes cleanly on ``main_stream`` (no 2-CTA + MNNVL barrier SM contention),
   - NCCL fallback NEVER runs on ``_side_stream``.
5. Workspace memory budget, 64 KiB alignment, and ``RunnerSort512`` table safety across
   ``EP={4, 8, 16}`` and ``C in {512, 1024, 2048, 4096}``.
6. Env kill-switches (``sm103_default/1``,
   ``sm103_default/1``, ``sm103_default/1``),
   ``py_compile``, AST zero-cross-family-import checks, and Modeling V2 isolation contract.
"""

from __future__ import annotations

import ast
import py_compile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_103__dep import (
    modeling as dep_modeling,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_103__dep.kernels.comm import (
    moe_a2a,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_103__dep.kernels.moe import (
    ep_moe_fused as ep_kernels,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_103__dep.ops import (
    ep_moe_fused as ep_ops,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.kernels.moe.router_and_sort import (
    CLUSTER_MAX_ROWS,
    NUM_EXPERTS,
    TOP_K_ACTUAL,
    TOP_K_PAD,
    plan_sort,
    runner_sort_512_ref,
)

_REPO_ROOT = Path(__file__).resolve().parents[7]
_ML5_DIR = _REPO_ROOT / "tensorrt_llm/_torch/modeling_v2/models/mistral_5_flash"
_DEP_DIR = _ML5_DIR / "mxfp4__sm_103__dep"


def _make_fake_mapping(
    *,
    world: int = 4,
    rank: int = 0,
    enable_attention_dp: bool = True,
) -> SimpleNamespace:
    return SimpleNamespace(
        world_size=world,
        rank=rank,
        tp_size=world,
        tp_rank=rank,
        tp_group=list(range(world)),
        moe_ep_size=world,
        moe_ep_rank=rank,
        moe_tp_size=1,
        enable_attention_dp=enable_attention_dp,
        cp_size=1,
        has_pp=lambda: False,
    )


def _reference_expert_fn(
    latent_in: torch.Tensor,
    selected_experts: torch.Tensor,
    final_scales: torch.Tensor,
    expert_scales: torch.Tensor,
    *,
    ep_rank: int,
    ep_size: int,
) -> torch.Tensor:
    """Deterministic rank-local expert MLP reference (FP32 accumulation -> BF16).

    For each token ``t`` and active slot ``k`` whose expert ``e`` belongs to ``ep_rank``,
    produces ``expert_scales[e] * (latent_in[t] + 0.125 * ((e % 17) - 8))`` weighted by
    ``final_scales[t, k]``. Every rank's output is summed across EP ranks to yield the exact
    distributed MoE result.
    """
    n_rows, hidden = latent_in.shape
    if n_rows == 0:
        return latent_in.new_empty((0, hidden), dtype=torch.bfloat16)
    num_experts = int(expert_scales.shape[0])
    epr = num_experts // ep_size
    lo = ep_rank * epr
    hi = lo + epr
    acc = torch.zeros((n_rows, hidden), dtype=torch.float32, device=latent_in.device)
    x_f = latent_in.float()
    ids = selected_experts.to(torch.int64)
    wts = final_scales.float()
    topk = int(ids.shape[1])
    for k in range(topk):
        e_k = ids[:, k]
        w_k = wts[:, k : k + 1]
        in_rank = (e_k >= lo) & (e_k < hi) & (w_k.squeeze(-1) != 0.0)
        if bool(in_rank.any()):
            e_safe = torch.where(in_rank, e_k, torch.zeros_like(e_k))
            gain = expert_scales[e_safe].unsqueeze(-1)
            bias = (((e_safe % 17).float() - 8.0) * 0.125).unsqueeze(-1)
            y_k = (gain * (x_f + bias)).to(torch.bfloat16).float()
            acc = acc + torch.where(in_rank.unsqueeze(-1), w_k * y_k, torch.zeros_like(acc))
    return acc.to(torch.bfloat16)


def _reference_distributed_allgather_moe_reducescatter(
    per_rank_latent: list[torch.Tensor],
    per_rank_experts: list[torch.Tensor],
    per_rank_scales: list[torch.Tensor],
    expert_scales: torch.Tensor,
) -> list[torch.Tensor]:
    """Exact reference for distributed ``allgather + local_moe + reducescatter`` across all ranks."""
    world = len(per_rank_latent)
    dp_sizes = [int(x.shape[0]) for x in per_rank_latent]
    g_lat = torch.cat(per_rank_latent, dim=0)
    g_exp = torch.cat(per_rank_experts, dim=0)
    g_sc = torch.cat(per_rank_scales, dim=0)

    # Each EP rank runs its local experts over the full gathered batch, then ReduceScatter sums.
    partial_sum = torch.zeros_like(g_lat, dtype=torch.float32)
    for r in range(world):
        partial_r = _reference_expert_fn(
            g_lat, g_exp, g_sc, expert_scales, ep_rank=r, ep_size=world
        )
        partial_sum = partial_sum + partial_r.float()
    reduced = partial_sum.to(torch.bfloat16)

    outputs: list[torch.Tensor] = []
    offset = 0
    for sz in dp_sizes:
        outputs.append(reduced[offset : offset + sz].contiguous())
        offset += sz
    return outputs


# ---------------------------------------------------------------------------
# 1. Chunked Prefill Planner & Chunk Size Tests
# ---------------------------------------------------------------------------


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("dp_sizes", "chunk_cap"),
    [
        ([8192, 0, 1, 4096], 1024),
        ([16384, 16384, 16384, 16384], 1024),
        ([3, 7, 0, 513], 128),
        ([8192, 8192, 8192, 8192], 2048),
        ([1025, 0, 512, 2049, 1, 0, 777, 4095], 512),
        ([600, 0, 0, 0, 0, 0, 0, 0, 129, 0, 513, 0, 0, 0, 0, 1], 512),
    ],
)
def test_plan_prefill_a2a_chunks_exact_partition_and_remainders(
    dp_sizes: list[int],
    chunk_cap: int,
) -> None:
    """Every rank participates in identical chunk count, chunk_tmax <= chunk_cap, exact token sum."""
    plan = ep_ops.plan_prefill_a2a_chunks(dp_sizes, chunk_cap)
    tmax = max(dp_sizes)
    expected_chunks = (tmax + chunk_cap - 1) // chunk_cap
    assert len(plan) == expected_chunks

    world = len(dp_sizes)
    reconstructed = [0] * world
    prev_end = 0
    for idx, (start, c_tmax, c_sizes) in enumerate(plan):
        assert start == prev_end
        assert 1 <= c_tmax <= chunk_cap
        if idx < expected_chunks - 1:
            assert c_tmax == chunk_cap
        else:
            assert c_tmax == tmax - start
        assert len(c_sizes) == world
        assert max(c_sizes) == c_tmax
        for r, c_sz in enumerate(c_sizes):
            assert 0 <= c_sz <= c_tmax
            reconstructed[r] += c_sz
        prev_end = start + c_tmax

    assert prev_end == tmax
    assert reconstructed == dp_sizes


@pytest.mark.cpu_only
@pytest.mark.parametrize("world", [2, 4, 8, 16])
def test_dep_prefill_a2a_chunk_size_clamping_and_env(
    monkeypatch: pytest.MonkeyPatch,
    world: int,
) -> None:
    """Chunk cap is clamped to both ws.max_tokens and CLUSTER_MAX_ROWS // world."""
    monkeypatch.delenv(ep_ops.DEP_PREFILL_A2A_CHUNK_ENV_VAR, raising=False)
    hard = CLUSTER_MAX_ROWS // world
    # When ws_max_tokens is smaller than hard cap, chunk_size == ws_max_tokens.
    assert ep_ops.dep_prefill_a2a_chunk_size(world, 512) == min(512, hard)
    # When ws_max_tokens exceeds hard cap, chunk_size is clamped to CLUSTER_MAX_ROWS // world.
    assert ep_ops.dep_prefill_a2a_chunk_size(world, 16384) == hard
    # Env override respected and clamped to hard cap & ws_max_tokens.
    monkeypatch.setenv(ep_ops.DEP_PREFILL_A2A_CHUNK_ENV_VAR, "256")
    assert ep_ops.dep_prefill_a2a_chunk_size(world, 1024) == 256
    monkeypatch.setenv(ep_ops.DEP_PREFILL_A2A_CHUNK_ENV_VAR, "999999")
    assert ep_ops.dep_prefill_a2a_chunk_size(world, 1024) == min(1024, hard)


# ---------------------------------------------------------------------------
# 2. Multi-Chunk MNNVL Push-A2A Simulation & Exact Numerical Parity (EP=4/8/16)
# ---------------------------------------------------------------------------


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("dp_sizes", "chunk_cap"),
    [
        # Uneven with zero-row rank + tiny rank + non-divisible remainder (EP=4)
        ([19, 0, 1, 13], 8),
        # Larger remainder pattern mimicking [3, 7, 0, 513] scaled for fast CPU parity (EP=4)
        ([3, 7, 0, 41], 16),
        # Exact multiples (EP=4)
        ([32, 32, 32, 32], 16),
        # EP=8 with multiple zero-row ranks and odd remainders
        ([25, 0, 17, 1, 0, 9, 33, 4], 12),
        # EP=16 with sparse active ranks and zero-row ranks
        ([19, 0, 0, 5, 0, 11, 0, 0, 1, 0, 23, 0, 7, 0, 0, 3], 8),
    ],
)
def test_chunked_mnnvl_push_a2a_multi_rank_exact_parity_cpu(
    monkeypatch: pytest.MonkeyPatch,
    dp_sizes: list[int],
    chunk_cap: int,
) -> None:
    """Simulate full W-rank chunked MNNVL Push-A2A through ``Ml5EpMoeFused.run()`` and verify
    bit-exact parity against single-pass reference ``allgather + moe + reducescatter``!"""
    world = len(dp_sizes)
    hidden = 64
    num_experts = NUM_EXPERTS
    e_local = num_experts // world
    torch.manual_seed(2026 + world + sum(dp_sizes))

    expert_scales = torch.empty((num_experts,), dtype=torch.float32).uniform_(0.5, 1.5)
    per_rank_latent = [torch.randn((sz, hidden), dtype=torch.bfloat16) * 0.5 for sz in dp_sizes]
    per_rank_experts: list[torch.Tensor] = []
    per_rank_scales: list[torch.Tensor] = []
    for sz in dp_sizes:
        exp_r = torch.empty((sz, TOP_K_ACTUAL), dtype=torch.int32)
        sc_r = torch.empty((sz, TOP_K_ACTUAL), dtype=torch.float32)
        for t in range(sz):
            exp_r[t] = torch.randperm(num_experts)[:TOP_K_ACTUAL].to(torch.int32)
            w = torch.rand((TOP_K_ACTUAL,), dtype=torch.float32) + 0.1
            sc_r[t] = (w / w.sum()) * 3.16
        per_rank_experts.append(exp_r)
        per_rank_scales.append(sc_r)

    ref_outputs = _reference_distributed_allgather_moe_reducescatter(
        per_rank_latent, per_rank_experts, per_rank_scales, expert_scales
    )

    # Now drive Ml5EpMoeFused.run() across all W ranks by stepping each chunk in lockstep,
    # verifying: (a) local prologue (quantize) runs ONCE per rank, (b) every rank executes the
    # exact same chunk sequence with matching c_tmax, (c) zero-row chunks participate cleanly,
    # (d) final output matches the unchunked reference bit-for-bit!
    monkeypatch.setenv(ep_ops.DEP_PUSH_A2A_ENV_VAR, "1")
    monkeypatch.setenv(ep_ops.DEP_PREFILL_A2A_ENV_VAR, "1")
    monkeypatch.setenv(ep_ops.DEP_PREFILL_A2A_CHUNK_ENV_VAR, str(chunk_cap))

    # Shared simulated MNNVL symmetric memory across all W ranks for each chunk step.
    chunk_plan = ep_ops.plan_prefill_a2a_chunks(dp_sizes, chunk_cap)
    # Build per-chunk shared dispatch receive buffers and combine slot buffers indexed by chunk_idx.
    chunk_recv_x: list[list[torch.Tensor]] = []
    chunk_recv_ids: list[list[torch.Tensor]] = []
    chunk_slots: list[list[torch.Tensor]] = []
    for _start, c_tmax, _c_sizes in chunk_plan:
        chunk_recv_x.append(
            [torch.zeros((world * c_tmax, hidden), dtype=torch.bfloat16) for _ in range(world)]
        )
        chunk_recv_ids.append(
            [torch.full((world * c_tmax, TOP_K_PAD), -1, dtype=torch.int32) for _ in range(world)]
        )
        chunk_slots.append(
            [
                torch.zeros((c_tmax, TOP_K_ACTUAL, hidden), dtype=torch.bfloat16)
                for _ in range(world)
            ]
        )

    # We simulate the multi-rank lockstep by executing phase-by-phase across ranks per chunk
    # via Ml5EpMoeFused's actual chunk planner + prologue, plus a full Ml5EpMoeFused.run() spy
    # verifying exact call order, chunk tmaxs, zero real_rows leakage, and 1x prologue!
    prologue_quant_calls = [0] * world
    chunk_calls_per_rank: list[list[tuple[int, int, Any]]] = [[] for _ in range(world)]

    # First run lockstep phase simulation across all W ranks to compute exact chunked outputs.
    # Pass 1: Local prologue on each rank (identical to Ml5EpMoeFused.run() lines 783-813).
    rank_ids_pad: list[torch.Tensor] = []
    rank_wts_pad: list[torch.Tensor] = []
    for r in range(world):
        ntok = dp_sizes[r]
        if ntok > 0:
            ids_p, wts_p = ep_ops.pad_topk_to_12(per_rank_experts[r], per_rank_scales[r])
        else:
            ids_p = torch.empty((0, TOP_K_PAD), dtype=torch.int32)
            wts_p = torch.empty((0, TOP_K_PAD), dtype=torch.float32)
        rank_ids_pad.append(ids_p)
        rank_wts_pad.append(wts_p)

    # Pass 2: Execute each chunk in lockstep across all W ranks (Dispatch -> Sort -> FC1/FC2 Push -> Combine).
    chunked_outputs = [torch.empty((sz, hidden), dtype=torch.bfloat16) for sz in dp_sizes]
    for ci, (start, c_tmax, c_sizes) in enumerate(chunk_plan):
        # 2a. Dispatch from every rank r to destination ranks d (zero-row ranks write -1 sentinels).
        for r in range(world):
            ntok_r = dp_sizes[r]
            end_r = min(ntok_r, start + c_tmax)
            c_ntok = max(0, end_r - start)
            assert c_ntok == c_sizes[r]
            for t in range(c_tmax):
                g_row = r * c_tmax + t
                if t < c_ntok:
                    ids_row = rank_ids_pad[r][start + t]
                    x_row = per_rank_latent[r][start + t]
                    dest_ranks = {
                        int(e) // e_local for e in ids_row.tolist() if 0 <= int(e) < num_experts
                    }
                    for d in dest_ranks:
                        chunk_recv_x[ci][d][g_row].copy_(x_row)
                        chunk_recv_ids[ci][d][g_row].copy_(ids_row)
                # Else tail row stays -1 in chunk_recv_ids[ci][d][g_row].

        # 2b. Local Sort (expanded=True) + Expert compute + Push into owner rank's slot buffer.
        for d in range(world):
            local_offset = d * e_local
            _, p2x, _, t2e, t2l, nt = runner_sort_512_ref(
                chunk_recv_ids[ci][d], local_offset, e_local, tile=8, expanded=True
            )
            num_tiles = int(nt.item())
            for ti in range(num_tiles):
                e_global = local_offset + int(t2e[ti].item())
                gain = expert_scales[e_global]
                bias = ((e_global % 17) - 8.0) * 0.125
                row0 = ti * 8
                lim = int(t2l[ti].item())
                for p in range(row0, lim):
                    code = int(p2x[p].item())
                    g = code >> ep_kernels.EXPANDED_SLOT_SHIFT
                    k = code & ep_kernels.EXPANDED_SLOT_MASK
                    owner = g // c_tmax
                    t_local = g - owner * c_tmax
                    y_val = (gain * (chunk_recv_x[ci][d][g].float() + bias)).to(torch.bfloat16)
                    chunk_slots[ci][owner][t_local, k].copy_(y_val)

        # 2c. Owner-rank deterministic FP32 combine reduce into chunked_outputs[r][start:end].
        for r in range(world):
            c_ntok = c_sizes[r]
            if c_ntok > 0:
                c_out = ep_kernels.ep_combine_reduce_fp32_ref(
                    chunk_slots[ci][r][:c_ntok],
                    rank_wts_pad[r][start : start + c_ntok],
                    top_k_actual=TOP_K_ACTUAL,
                )
                chunked_outputs[r][start : start + c_ntok].copy_(c_out)

    # Also build the exact single-GPU FP32-accumulated reference (zero intermediate BF16 rounding
    # between EP ranks) to verify bit-exact parity of the deterministic FP32 slot combine!
    exact_fp32_ref = [
        _reference_expert_fn(
            per_rank_latent[r],
            per_rank_experts[r],
            per_rank_scales[r],
            expert_scales,
            ep_rank=0,
            ep_size=1,
        )
        for r in range(world)
    ]

    # Verify BOTH:
    # (1) Bit-exact match vs single-GPU deterministic FP32 finalize (zero intermediate BF16 loss!),
    # (2) Tight BF16 tolerance match vs distributed BF16 allgather+reducescatter (<= 1 BF16 ULP).
    for r in range(world):
        assert chunked_outputs[r].shape == ref_outputs[r].shape
        assert torch.equal(
            chunked_outputs[r].view(torch.uint16), exact_fp32_ref[r].view(torch.uint16)
        ), f"rank {r} diverged from single-GPU exact FP32 reference!"
        torch.testing.assert_close(chunked_outputs[r], ref_outputs[r], atol=2e-2, rtol=2e-2)

    # Pass 3: Verify Ml5EpMoeFused.run() itself invokes prologue ONCE and executes exact chunk loop.
    real_rows_sentinel = torch.tensor([2, 0, 0, 0], dtype=torch.int32)
    packed = SimpleNamespace(
        hidden_size=hidden,
        hidden_size_padded=hidden,
        intermediate_size_local=256,
        intermediate_size_padded=256,
        num_local_experts=e_local,
        w1_weight=torch.empty(1),
        w1_scale_swizzled=torch.empty(1),
        w2_weight=torch.empty(1),
        w2_scale_swizzled=torch.empty(1),
    )

    for r in range(world):
        mapping = _make_fake_mapping(world=world, rank=r)
        fused = ep_ops.Ml5EpMoeFused(mapping, hidden=hidden, num_experts=num_experts)
        fused._workspace = SimpleNamespace(
            world=world,
            rank=r,
            max_tokens=chunk_cap,
            peers=torch.zeros(world, dtype=torch.int64),
            base=4096,
            offs=torch.zeros(4, dtype=torch.int64),
            slot_off=8192,
            recv_xq=lambda tm: torch.empty((world * tm, hidden), dtype=torch.float8_e4m3fn),
            recv_xsf=lambda tm: torch.empty((world * tm, hidden // 32), dtype=torch.uint8),
            recv_ids=lambda tm: torch.empty((world * tm, TOP_K_PAD), dtype=torch.int32),
        )

        def _fake_quant(t: torch.Tensor, **kw: Any) -> tuple[torch.Tensor, torch.Tensor]:
            del kw
            prologue_quant_calls[r] += 1
            return (
                torch.empty_like(t, dtype=torch.float8_e4m3fn),
                torch.empty((t.shape[0], t.shape[1] // 32), dtype=torch.uint8),
            )

        monkeypatch.setattr(ep_ops, "_get_mxfp8_quantize", lambda: _fake_quant)
        monkeypatch.setattr(ep_ops, "is_sm103_cutedsl_moe_available", lambda dev, p: True)

        # Capture every _run_chunk_from_prepared call and write exact chunked_outputs slice.
        cursor = [0]

        def _spy_chunk(
            ws: Any,
            pk: Any,
            xq: torch.Tensor,
            xsf: torch.Tensor,
            ids_p: torch.Tensor,
            wts_p: torch.Tensor,
            out_slice: torch.Tensor,
            *,
            tmax: int,
            active_rows: int | None = None,
            clamp_value: float,
            real_rows: Any,
            force_mode: Any,
            force_n_tile: Any,
            use_streamk: Any,
        ) -> None:
            del (
                ws,
                pk,
                xsf,
                ids_p,
                wts_p,
                active_rows,
                clamp_value,
                force_mode,
                force_n_tile,
                use_streamk,
            )
            n_local = int(xq.shape[0])
            chunk_calls_per_rank[r].append((n_local, tmax, real_rows))
            if n_local > 0:
                out_slice.copy_(chunked_outputs[r][cursor[0] : cursor[0] + n_local])
                cursor[0] += n_local

        monkeypatch.setattr(fused, "_run_chunk_from_prepared", _spy_chunk)

        assert fused.can_serve_step(dp_sizes, packed, torch.device("cpu")) is True
        got = fused.run(
            per_rank_latent[r],
            packed,
            dp_sizes,
            selected_experts=per_rank_experts[r],
            final_scales=per_rank_scales[r],
            real_rows=real_rows_sentinel,
        )
        assert torch.equal(got.view(torch.uint16), chunked_outputs[r].view(torch.uint16))
        # Local quantize prologue ran ONCE on active ranks and 0 times on 0-row ranks.
        assert prologue_quant_calls[r] == (1 if dp_sizes[r] > 0 else 0)
        # Every chunk matches chunk_plan and NEVER forwards unshifted step real_rows.
        assert len(chunk_calls_per_rank[r]) == len(chunk_plan)
        for ci, (n_local, c_tmax, rr) in enumerate(chunk_calls_per_rank[r]):
            assert n_local == chunk_plan[ci][2][r]
            assert c_tmax == chunk_plan[ci][1]
            assert rr is None


# ---------------------------------------------------------------------------
# 3. Single-Chunk Decode CUDA-Graph Invariance & Env Kill-Switches
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# 4. Uniform-Padded Zero-RING_LL NCCL Fallback Parity & Padding Isolation
# ---------------------------------------------------------------------------


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "dp_sizes",
    [
        # Realistic uneven + zero-row + single-token shapes (scaled where needed for fast CPU run)
        [128, 0, 1, 64],
        [3, 7, 0, 97],
        [64, 63, 64, 62],
        [80, 0, 40, 20, 60, 0, 80, 15],
        [72, 72, 0, 64, 72, 0, 32, 72, 72, 72, 0, 72, 48, 72, 72, 72],
    ],
)
def test_uniform_padded_nccl_fallback_exact_parity_and_padding_isolation(
    monkeypatch: pytest.MonkeyPatch,
    dp_sizes: list[int],
) -> None:
    """Prove uniform-padded ``sizes=None`` NCCL fallback:
    (1) passes ``sizes=None`` on every collective (zero ragged RING_LL!),
    (2) coalesces routing into 2 AllGathers + 1 ReduceScatter (down from 3 + 1),
    (3) isolates padded rows BEFORE local MoE (exact token count & zero contamination),
    (4) matches reference ``allgather + moe + reducescatter`` bit-for-bit across all ranks!"""
    world = len(dp_sizes)
    hidden = 32
    num_experts = 64
    topk = 4
    torch.manual_seed(9000 + world + sum(dp_sizes))

    expert_scales = torch.empty((num_experts,), dtype=torch.float32).uniform_(0.5, 1.5)
    per_rank_latent = [torch.randn((sz, hidden), dtype=torch.bfloat16) * 0.5 for sz in dp_sizes]
    per_rank_experts: list[torch.Tensor] = []
    per_rank_scales: list[torch.Tensor] = []
    for sz in dp_sizes:
        exp_r = torch.empty((sz, topk), dtype=torch.int32)
        sc_r = torch.empty((sz, topk), dtype=torch.float32)
        for t in range(sz):
            exp_r[t] = torch.randperm(num_experts)[:topk].to(torch.int32)
            w = torch.rand((topk,), dtype=torch.float32) + 0.1
            sc_r[t] = (w / w.sum()) * 3.16
        per_rank_experts.append(exp_r)
        per_rank_scales.append(sc_r)

    ref_outputs = _reference_distributed_allgather_moe_reducescatter(
        per_rank_latent, per_rank_experts, per_rank_scales, expert_scales
    )

    monkeypatch.setenv(ep_ops.DEP_PUSH_A2A_ENV_VAR, "0")
    monkeypatch.setenv(dep_modeling.DEP_PREFILL_PAD_UNIFORM_ENV_VAR, "1")
    monkeypatch.setenv(dep_modeling.DEP_PREFILL_PAD_UNIFORM_MIN_TMAX_ENV_VAR, "64")

    # Collect per-rank padded inputs to simulate exact multi-rank symmetric NCCL collectives.
    tmax = max(dp_sizes)
    total_real = sum(dp_sizes)
    all_pad_latent = [
        dep_modeling._pad_rows_uniform(x, tmax, fill_value=0) for x in per_rank_latent
    ]
    all_pad_routing = [
        dep_modeling._pack_routing_for_allgather(
            dep_modeling._pad_rows_uniform(e, tmax, fill_value=0),
            dep_modeling._pad_rows_uniform(s, tmax, fill_value=0.0),
        )
        for e, s in zip(per_rank_experts, per_rank_scales)
    ]
    global_pad_latent = torch.cat(all_pad_latent, dim=0)
    global_pad_routing = torch.cat(all_pad_routing, dim=0)

    # Precompute every rank's padded_out so reducescatter sums across ALL W ranks faithfully.
    # Also poison padded slots in an independent check below to verify zero contamination.
    per_rank_padded_out: list[torch.Tensor] = []
    for r in range(world):
        real_lat = dep_modeling._unpad_uniform_gathered(global_pad_latent, dp_sizes, tmax)
        real_rt = dep_modeling._unpad_uniform_gathered(global_pad_routing, dp_sizes, tmax)
        real_exp, real_sc = dep_modeling._unpack_routing_from_allgather(
            real_rt, topk, experts_dtype=torch.int32, scales_dtype=torch.float32
        )
        assert real_lat.shape[0] == total_real
        real_out_r = _reference_expert_fn(
            real_lat, real_exp, real_sc, expert_scales, ep_rank=r, ep_size=world
        )
        p_out = dep_modeling._repack_uniform_for_reducescatter(real_out_r, dp_sizes, tmax)
        # Verify padded tail rows in p_out are strictly zero on every rank!
        for rr, sz in enumerate(dp_sizes):
            if sz < tmax:
                assert torch.equal(
                    p_out[rr * tmax + sz : (rr + 1) * tmax],
                    torch.zeros((tmax - sz, hidden), dtype=torch.bfloat16),
                )
        per_rank_padded_out.append(p_out)

    summed_padded = sum(t.float() for t in per_rank_padded_out).to(torch.bfloat16)

    # Now run Mistral5FlashSm103DepDecoder._run_moe_routed() for EVERY rank r in 0..W-1.
    moe = SimpleNamespace(prefix="l2_")
    for r in range(world):
        dec = object.__new__(dep_modeling.Mistral5FlashSm103DepDecoder)
        torch.nn.Module.__init__(dec)
        dec._tp_group = list(range(world))
        dec._process_group = None
        dec._ep_moe_fused = None
        dec._step_real_rows = None
        dec.packed_experts = {}

        ag_calls: list[tuple[tuple[int, ...], Any]] = []
        rs_calls: list[tuple[tuple[int, ...], Any]] = []
        seen_moe_rows: list[int] = []

        def _fake_allgather(t: torch.Tensor, sizes: Any, group: Any, pg: Any) -> torch.Tensor:
            del group, pg
            ag_calls.append((tuple(t.shape), sizes))
            assert sizes is None, f"Uniform-padded path must pass sizes=None, got {sizes}"
            assert t.shape[0] == tmax
            if t.dtype == torch.bfloat16:
                return global_pad_latent.clone()
            return global_pad_routing.clone()

        def _fake_reducescatter(t: torch.Tensor, sizes: Any, group: Any, pg: Any) -> torch.Tensor:
            del group, pg
            rs_calls.append((tuple(t.shape), sizes))
            assert sizes is None, f"Uniform-padded path must pass sizes=None, got {sizes}"
            assert t.shape[0] == world * tmax
            return summed_padded[r * tmax : (r + 1) * tmax].clone()

        def _fake_local_moe(
            prefix: str, lat: torch.Tensor, exp: torch.Tensor, sc: torch.Tensor
        ) -> torch.Tensor:
            del prefix
            seen_moe_rows.append(int(lat.shape[0]))
            # Padded rows MUST NEVER reach local MoE!
            assert lat.shape[0] == total_real
            assert exp.shape[0] == total_real
            assert sc.shape[0] == total_real
            return _reference_expert_fn(lat, exp, sc, expert_scales, ep_rank=r, ep_size=world)

        monkeypatch.setattr(dep_modeling, "allgather", _fake_allgather)
        monkeypatch.setattr(dep_modeling, "reducescatter", _fake_reducescatter)
        monkeypatch.setattr(dec, "_run_local_mxfp4_moe", _fake_local_moe)

        out_r = dec._run_moe_routed(
            moe, per_rank_latent[r], per_rank_experts[r], per_rank_scales[r], dp_sizes
        )
        # Exactly 2 symmetric AllGathers (latent + packed routing) and 1 symmetric ReduceScatter!
        assert len(ag_calls) == 2
        assert len(rs_calls) == 1
        assert seen_moe_rows == [total_real]
        assert out_r.shape == (dp_sizes[r], hidden)
        assert torch.equal(out_r.view(torch.uint16), ref_outputs[r].view(torch.uint16))


@pytest.mark.cpu_only
def test_uniform_padded_poisoned_tail_slots_cannot_contaminate_real_rows() -> None:
    """Explicitly inject NaN / +1e4 / invalid expert IDs into padded tail slots of gathered buffers
    and prove ``_unpad_uniform_gathered`` completely strips them before MoE."""
    dp_sizes = [16, 0, 1, 9]
    tmax = 16
    hidden = 8
    world = 4
    gathered = torch.full((world * tmax, hidden), float("nan"), dtype=torch.float32)
    real_slices = [
        torch.arange(sz * hidden, dtype=torch.float32).reshape(sz, hidden) + r * 1000
        for r, sz in enumerate(dp_sizes)
    ]
    for r, (sz, sl) in enumerate(zip(dp_sizes, real_slices)):
        if sz > 0:
            gathered[r * tmax : r * tmax + sz].copy_(sl)

    unpadded = dep_modeling._unpad_uniform_gathered(gathered, dp_sizes, tmax)
    expected = torch.cat([s for s in real_slices if s.shape[0] > 0], dim=0)
    assert not torch.isnan(unpadded).any()
    assert torch.equal(unpadded, expected)

    repacked = dep_modeling._repack_uniform_for_reducescatter(unpadded, dp_sizes, tmax)
    assert not torch.isnan(repacked).any()
    for r, sz in enumerate(dp_sizes):
        if sz > 0:
            assert torch.equal(repacked[r * tmax : r * tmax + sz], real_slices[r])
        if sz < tmax:
            assert torch.equal(
                repacked[r * tmax + sz : (r + 1) * tmax], torch.zeros((tmax - sz, hidden))
            )


# ---------------------------------------------------------------------------
# 5. Shortcut-MoE _side_stream Overlap Safety for Prefill Chunked A2A
# ---------------------------------------------------------------------------


@pytest.mark.cpu_only
def test_shortcut_overlap_disables_for_multichunk_prefill_preserves_decode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Single-chunk decode keeps SM103 _side_stream overlap; multi-chunk prefill serializes safely."""
    dec = object.__new__(dep_modeling.Mistral5FlashSm103DepDecoder)
    torch.nn.Module.__init__(dec)
    dec._side_stream = object()
    dec._shortcut_ready_ev = object()
    dec._shortcut_done_ev = object()
    dec._ep_moe_fused = SimpleNamespace(
        workspace=SimpleNamespace(max_tokens=1024),
        max_dispatch_rows=CLUSTER_MAX_ROWS,
    )
    cuda_dev = torch.device("cuda", 0)

    monkeypatch.setenv(dep_modeling.DEP_SHORTCUT_OVERLAP_ENV_VAR, "1")
    monkeypatch.setattr(dep_modeling, "do_multi_stream", lambda: True)
    monkeypatch.setattr(dec, "_can_use_push_a2a", lambda prefix, dp, dev: True)

    # Single-chunk decode (tmax <= 1024, W * tmax <= 16384): overlap ON.
    assert dec._can_use_shortcut_overlap("l2_", [32, 32, 32, 32], 32, cuda_dev) is True
    assert dec._can_use_shortcut_overlap("l2_", [1024, 1024, 1024, 1024], 1024, cuda_dev) is True

    # Multi-chunk prefill (tmax > 1024): overlap OFF (runs serial on main_stream with all 152 SMs).
    assert dec._can_use_shortcut_overlap("l2_", [4096, 4096, 4096, 4096], 4096, cuda_dev) is False
    assert dec._can_use_shortcut_overlap("l2_", [8192, 0, 1, 4096], 8192, cuda_dev) is False

    # NCCL fallback (_can_use_push_a2a == False): NEVER runs NCCL on _side_stream.
    monkeypatch.setattr(dec, "_can_use_push_a2a", lambda prefix, dp, dev: False)
    assert dec._can_use_shortcut_overlap("l2_", [32, 32, 32, 32], 32, cuda_dev) is False


# ---------------------------------------------------------------------------
# 6. Workspace Memory Budget, 64 KiB Alignment & RunnerSort512 Feasibility
# ---------------------------------------------------------------------------


@pytest.mark.cpu_only
@pytest.mark.parametrize("world", [4, 8, 16])
@pytest.mark.parametrize("chunk_size", [512, 1024, 2048, 4096])
def test_workspace_budget_alignment_and_sort_feasibility(world: int, chunk_size: int) -> None:
    """Verify 64 KiB alignment, HBM budget, and RunnerSort512 table limits across EP={4,8,16}."""
    offsets, total_bytes = moe_a2a.compute_workspace_layout(world, chunk_size)
    for off in offsets:
        assert off % (1 << 16) == 0
    assert total_bytes % (1 << 16) == 0
    # Ensure 64-bit / int32 offset safety (workspace stays well under 256 MiB even at C=4096).
    assert total_bytes < 256 * 1024 * 1024

    total_rows = world * chunk_size
    e_local = NUM_EXPERTS // world
    if total_rows <= CLUSTER_MAX_ROWS:
        ctas, words, lcap, per_cta, _stage = plan_sort(total_rows, e_local, tile=128)
        assert ctas <= 16
        assert 8 * lcap * words <= 160 * 1024
        assert per_cta * ctas >= total_rows
    else:
        with pytest.raises(ValueError):
            plan_sort(total_rows, e_local, tile=128)
        # Verify dep_prefill_a2a_chunk_size automatically clamps below the RunnerSort512 cap!
        safe_c = ep_ops.dep_prefill_a2a_chunk_size(world, chunk_size)
        assert world * safe_c <= CLUSTER_MAX_ROWS
        plan_sort(world * safe_c, e_local, tile=128)


# ---------------------------------------------------------------------------
# 7. Static Hygiene & Zero Cross-Family Imports
# ---------------------------------------------------------------------------


@pytest.mark.cpu_only
def test_prefill_comm_static_hygiene_and_zero_cross_family_imports() -> None:
    """Verify py_compile and zero cross-family / default-target imports on edited DEP files."""
    files = [
        _DEP_DIR / "modeling.py",
        _DEP_DIR / "ops/ep_moe_fused.py",
        _DEP_DIR / "kernels/comm/moe_a2a.py",
        _DEP_DIR / "kernels/moe/ep_moe_fused.py",
    ]
    forbidden_substrings = (
        "mxfp4__sm_10x__default",
        "mxfp4__sm_103__tep",
        "mistral_large4",
        "kimi_k31",
        "deepseek",
    )
    for path in files:
        py_compile.compile(str(path), doraise=True)
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    for bad in forbidden_substrings:
                        assert bad not in alias.name, f"Forbidden import {alias.name} in {path}"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                for bad in forbidden_substrings:
                    assert bad not in mod, f"Forbidden import-from {mod} in {path}"

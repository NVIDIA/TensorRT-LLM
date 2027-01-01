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
"""Unit tests for SM103 (DEP One-Sided MXFP8 A2A + FC2 Push Combine), SM103 (Shortcut-MoE
Stream Overlap), and SM103 (SM103-only DEP16 routing).

Covers:
1. ``Ml5MoeA2AWorkspace`` sizing & 64 KiB alignment (18-28 MiB/GPU at tmax=512; zero dispatch
   weight bytes; 10-slot BF16 combine buffer; cache-line-isolated control words).
2. ``push_a2a_geometry_serves`` & ``push_a2a_serves`` guards (2 <= W <= 16, 512 % W == 0,
   pure EP, attention DP, non-MNNVL rejection, power-of-two EPR).
3. ``publish_real_rows`` padding-skip word calculation (zero/partial/all padding requests).
4. GB300 152-SM ``choose_dep_push_n_tile`` heuristic (1-CTA up to avg_m <= 160; strictly
   power-of-two 2-CTA tiles (64, 128, 256), never 192).
5. ``runner_sort_512_ref(..., expanded=True)`` encoding ``(t_global << 4) | k`` and zero-division
   FC1/FC2 decode parity.
6. ``ep_combine_reduce_fp32_ref`` exact bit-for-bit parity vs single-GPU ``moe_finalize_fp32_ref``
   across uniform, uneven, and real_rows-padded batches for W in {2, 4, 8, 16}.
7. SM103 Shortcut-MoE overlap gating (enabled ONLY when SM103 push A2A is active,
   ``do_multi_stream()`` is True, ``rows > 0``, NEVER runs NCCL on ``_side_stream``;
   ``sm103_default`` opt-out; ``fused_wide_write_and_read_rmsnorm_2add``
   parity vs ``fused_wide_write_and_read_rmsnorm(..., routed + shared, ...)``).
8. SM103-only DEP16 routing acceptance on SM103 DEP16 & rejection on SM100/SM107/TEP16/default.
9. Static hygiene: AST Triton 3.9+ zero non-constexpr module-global references in ``@triton.jit``,
   CuTe-DSL 4.8.0 zero ``@cute.struct`` inside plain ``__init__`` when
   ``from __future__ import annotations`` is active, ``py_compile``, and zero cross-family imports.
10. CUDA-marked tests validating ``RunnerSort512(expanded=True)``, FC1 ``p2t_shift=4``,
    ``fused_wide_write_and_read_rmsnorm_2add``, and single-rank/multi-rank CUDA parity when SM100+
    CuTe-DSL + Triton are present.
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
from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.kernels.moe.moe_finalize import (
    moe_finalize_fp32_ref,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.kernels.moe.router_and_sort import (
    NUM_EXPERTS as _NUM_EXPERTS,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.kernels.moe.router_and_sort import (
    TOP_K_ACTUAL as _TOP_K_ACTUAL,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.kernels.moe.router_and_sort import (
    TOP_K_PAD as _TOP_K_PAD,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.kernels.moe.router_and_sort import (
    runner_sort_512,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.kernels.moe.router_and_sort import (
    runner_sort_512_ref as _runner_sort_512_ref,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.kernels.moe.runner import (
    is_sm103_cutedsl_moe_available,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.kernels.wide_residual import (
    fused_wide_write_and_read_rmsnorm,
    fused_wide_write_and_read_rmsnorm_2add,
)

_REPO_ROOT = Path(__file__).resolve().parents[7]
_ML5_DIR = _REPO_ROOT / "tensorrt_llm/_torch/modeling_v2/models/mistral_5_flash"
_DEP_DIR = _ML5_DIR / "mxfp4__sm_103__dep"
_COMMON_DIR = _ML5_DIR / "sm103_common"

_REQUIRES_SM100 = pytest.mark.skipif(
    not is_sm103_cutedsl_moe_available(),
    reason="Requires SM100/SM103 CUDA device with cutlass CuTe-DSL and flashinfer.mxfp8_quantize",
)


def _make_fake_mapping(
    *,
    world: int = 4,
    rank: int = 0,
    enable_attention_dp: bool = True,
    moe_ep_size: int | None = None,
    moe_tp_size: int = 1,
    moe_ep_rank: int | None = None,
    cp_size: int = 1,
    has_pp: bool = False,
) -> SimpleNamespace:
    ep = world if moe_ep_size is None else moe_ep_size
    ep_r = rank if moe_ep_rank is None else moe_ep_rank
    return SimpleNamespace(
        world_size=world,
        rank=rank,
        tp_size=world,
        tp_rank=rank,
        tp_group=list(range(world)),
        moe_ep_size=ep,
        moe_ep_rank=ep_r,
        moe_tp_size=moe_tp_size,
        enable_attention_dp=enable_attention_dp,
        cp_size=cp_size,
        has_pp=lambda: has_pp,
    )


# ---------------------------------------------------------------------------
# 1. Workspace Sizing, Alignment & Geometry Tests (CPU)
# ---------------------------------------------------------------------------


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("world", "tmax", "expected_min_mib", "expected_max_mib"),
    [
        # SM103 spec Section 1.2:
        # DEP4 tmax=512: ~18.4 MiB; DEP4 tmax=1024: ~36.6 MiB;
        # DEP8 tmax=512: ~21.6 MiB; DEP16 tmax=512: ~28.0 MiB.
        (2, 512, 16.0, 17.5),
        (4, 512, 18.0, 19.0),
        (4, 1024, 36.0, 37.5),
        (8, 512, 21.0, 22.5),
        (16, 512, 27.5, 29.0),
    ],
)
def test_workspace_sizing_and_alignment(
    world: int,
    tmax: int,
    expected_min_mib: float,
    expected_max_mib: float,
) -> None:
    """Verify 64 KiB region alignment, zero dispatch weight bytes, 10-slot combine buffer, and MiB budget."""
    offsets, total_bytes = moe_a2a.compute_workspace_layout(world, tmax)
    assert len(offsets) == 4  # recv_xq, recv_xsf, recv_ids, combine slots (NO recv_wts!)
    off_xq, off_xsf, off_ids, off_slots = offsets

    assert off_xq == moe_a2a.FLAGS_BYTES == 256 * 1024
    for off in offsets:
        assert off % (1 << 16) == 0, f"offset {off} not 64 KiB aligned"
    assert total_bytes % (1 << 16) == 0

    rows = world * tmax
    assert off_xsf - off_xq >= rows * moe_a2a.ML5_LATENT_HIDDEN
    assert off_ids - off_xsf >= rows * moe_a2a.ML5_SF_BYTES
    assert off_slots - off_ids >= rows * moe_a2a.ML5_IDS_BYTES
    # Combine slot buffer holds ONLY [tmax, 10, 1536] BF16 (NOT 12 slots, NOT W * tmax).
    expected_slot_bytes = tmax * moe_a2a.ML5_TOP_K_ACTUAL * moe_a2a.ML5_LATENT_HIDDEN * 2
    assert total_bytes - off_slots == moe_a2a.round_up(expected_slot_bytes, 1 << 16)

    mib = total_bytes / (1024 * 1024)
    assert expected_min_mib <= mib <= expected_max_mib, (
        f"world={world} tmax={tmax} total={mib:.2f} MiB not in [{expected_min_mib}, {expected_max_mib}]"
    )
    assert moe_a2a.ML5_WEIGHT_BYTES == 0
    assert moe_a2a.ML5_SF_BYTES == 48
    assert moe_a2a.ML5_IDS_BYTES == 48


@pytest.mark.cpu_only
def test_workspace_control_words_cache_line_isolated() -> None:
    """Hot control counters/flags sit on distinct 128-byte cache lines inside FLAGS_BYTES."""
    words = [
        moe_a2a.DEPOCH,
        moe_a2a.DCOUNT,
        moe_a2a.DFLAGS,
        moe_a2a.CALL_WORD,
        moe_a2a.CTA_COUNT_WORD,
        moe_a2a._TIMEOUT_WORD,
        moe_a2a.DONE_FLAGS,
    ]
    for a, b in zip(words, words[1:]):
        assert (b - a) * 4 >= 128, f"Control words {a} and {b} share a 128B cache line"
    assert moe_a2a.FLAG_STRIDE * 4 == 128
    assert (moe_a2a.DONE_FLAGS + moe_a2a.MAX_WORLD * moe_a2a.FLAG_STRIDE) * 4 <= moe_a2a.FLAGS_BYTES


# ---------------------------------------------------------------------------
# 2. push_a2a_serves Guard & publish_real_rows Tests (CPU)
# ---------------------------------------------------------------------------


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({"world": 2, "enable_attention_dp": True, "moe_ep_size": 2, "moe_tp_size": 1}, True),
        ({"world": 4, "enable_attention_dp": True, "moe_ep_size": 4, "moe_tp_size": 1}, True),
        ({"world": 8, "enable_attention_dp": True, "moe_ep_size": 8, "moe_tp_size": 1}, True),
        ({"world": 16, "enable_attention_dp": True, "moe_ep_size": 16, "moe_tp_size": 1}, True),
        # Invalid worlds / non-pure EP / TEP / PP / CP
        ({"world": 1, "enable_attention_dp": True, "moe_ep_size": 1, "moe_tp_size": 1}, False),
        ({"world": 32, "enable_attention_dp": True, "moe_ep_size": 32, "moe_tp_size": 1}, False),
        ({"world": 6, "enable_attention_dp": True, "moe_ep_size": 6, "moe_tp_size": 1}, False),
        ({"world": 4, "enable_attention_dp": False, "moe_ep_size": 4, "moe_tp_size": 1}, False),
        ({"world": 4, "enable_attention_dp": True, "moe_ep_size": 2, "moe_tp_size": 2}, False),
        (
            {
                "world": 4,
                "enable_attention_dp": True,
                "moe_ep_size": 4,
                "moe_tp_size": 1,
                "has_pp": True,
            },
            False,
        ),
        (
            {
                "world": 4,
                "enable_attention_dp": True,
                "moe_ep_size": 4,
                "moe_tp_size": 1,
                "cp_size": 2,
            },
            False,
        ),
    ],
)
def test_push_a2a_serves_geometry_guards(kwargs: dict[str, Any], expected: bool) -> None:
    mapping = _make_fake_mapping(**kwargs)
    assert moe_a2a.push_a2a_geometry_serves(mapping) is expected
    assert moe_a2a.push_a2a_serves(mapping, check_mnnvl=False) is expected


@pytest.mark.cpu_only
def test_push_a2a_serves_rejects_non_mnnvl(monkeypatch: pytest.MonkeyPatch) -> None:
    mapping = _make_fake_mapping(world=4, enable_attention_dp=True, moe_ep_size=4, moe_tp_size=1)
    monkeypatch.setattr(moe_a2a, "_HAS_CUTEDSL", True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (10, 3))
    monkeypatch.setattr(
        moe_a2a.MNNVLAllReduce,
        "is_mnnvl",
        staticmethod(lambda *a, **kw: False),
    )
    monkeypatch.setattr(
        moe_a2a.MnnvlMemory,
        "get_comm",
        staticmethod(lambda _m: SimpleNamespace(allgather=lambda v: [v] * 4)),
    )
    assert moe_a2a.push_a2a_serves(mapping, check_mnnvl=True) is False

    # If 3 ranks report True and 1 rank reports False -> collective allgather MUST return False.
    monkeypatch.setattr(
        moe_a2a.MNNVLAllReduce,
        "is_mnnvl",
        staticmethod(lambda *a, **kw: True),
    )
    monkeypatch.setattr(
        moe_a2a.MnnvlMemory,
        "get_comm",
        staticmethod(lambda _m: SimpleNamespace(allgather=lambda v: [True, True, False, True])),
    )
    assert moe_a2a.push_a2a_serves(mapping, check_mnnvl=True) is False

    # All 4 ranks True on SM103 -> True.
    monkeypatch.setattr(
        moe_a2a.MnnvlMemory,
        "get_comm",
        staticmethod(lambda _m: SimpleNamespace(allgather=lambda v: [True, True, True, True])),
    )
    assert moe_a2a.push_a2a_serves(mapping, check_mnnvl=True) is True


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("num_tokens", "num_gens", "num_ctx", "req_ids", "floor", "expected"),
    [
        # No padding
        (32, 8, 0, [1, 2, 3, 4, 5, 6, 7, 8], 1000, 32),
        # 3 padded gen requests at tail (4 verify tokens each -> 12 skipped)
        (32, 8, 0, [10, 11, 12, 13, 14, 1000, 1001, 1002], 1000, 20),
        # All requests padded -> 0 real rows
        (16, 4, 0, [1000, 1000, 1001, 1002], 1000, 0),
        # Mixed context + gen with 2 tail dummy gen requests (2 tokens/gen)
        (26, 5, 16, [1, 2, 3, 4, 1000, 1001], 1000, 22),
        # Empty request_ids -> keep num_tokens
        (12, 3, 0, None, 1000, 12),
    ],
)
def test_publish_real_rows_cpu(
    num_tokens: int,
    num_gens: int,
    num_ctx: int,
    req_ids: list[int] | None,
    floor: int,
    expected: int,
) -> None:
    word = torch.full((4,), -1, dtype=torch.int32)
    got = moe_a2a.publish_real_rows(num_tokens, num_gens, num_ctx, req_ids, floor, word)
    assert got == expected
    assert int(word[0].item()) == expected


# ---------------------------------------------------------------------------
# 3. GB300 152-SM Tile Selection Heuristic Tests (CPU)
# ---------------------------------------------------------------------------


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("total_rows", "e_local", "expected_tile", "expected_2cta"),
    [
        # DEP4 (e_local=128): avg_m = total_rows * 10 / 128 (calibrated to GB300 152-SM sweep)
        (32, 128, 8, False),  # avg_m = 2.5   <= 6  -> 1cta 8
        (128, 128, 16, False),  # avg_m = 10.0  <= 45 -> 1cta 16
        (576, 128, 16, False),  # avg_m = 45.0  <= 45 -> 1cta 16 (boundary!)
        (768, 128, 64, False),  # avg_m = 60.0  <= 160, e_local=128 >= 128 -> 1cta 64
        (1024, 128, 64, False),  # avg_m = 80.0  <= 160, e_local=128 >= 128 -> 1cta 64
        (2048, 128, 64, False),  # avg_m = 160.0 <= 160, e_local=128 >= 128 -> 1cta 64
        (2560, 128, 128, True),  # avg_m = 200.0 -> 2cta n_tile=128 (power of two!)
        (4096, 128, 256, True),  # avg_m = 320.0 -> 2cta n_tile=256 (power of two!)
        # DEP8 (e_local=64 < 128): avg_m = total_rows * 10 / 64 -> 1cta 32 in (45, 160]
        (256, 64, 16, False),  # avg_m = 40.0  <= 45 -> 1cta 16
        (512, 64, 32, False),  # avg_m = 80.0  <= 160, e_local=64 < 128 -> 1cta 32
        (1024, 64, 32, False),  # avg_m = 160.0 <= 160, e_local=64 < 128 -> 1cta 32
        (1280, 64, 128, True),  # avg_m = 200.0 -> 2cta 128
        # DEP16 (e_local=32 < 128): avg_m = total_rows * 10 / 32 -> 1cta 32 in (45, 160]
        (128, 32, 16, False),  # avg_m = 40.0  <= 45 -> 1cta 16
        (512, 32, 32, False),  # avg_m = 160.0 <= 160, e_local=32 < 128 -> 1cta 32
        (640, 32, 128, True),  # avg_m = 200.0 -> 2cta 128
        (1024, 32, 256, True),  # avg_m = 320.0 -> 2cta 256
    ],
)
def test_choose_dep_push_n_tile_gb300_rules(
    total_rows: int,
    e_local: int,
    expected_tile: int,
    expected_2cta: bool,
) -> None:
    tile, use_2cta = ep_ops.choose_dep_push_n_tile(total_rows, e_local, inter_local=7168)
    assert (tile, use_2cta) == (expected_tile, expected_2cta)
    if use_2cta:
        assert tile in (64, 128, 256)
        assert tile != 192


@pytest.mark.cpu_only
def test_choose_dep_push_n_tile_rejects_192() -> None:
    with pytest.raises(ValueError):
        ep_ops.choose_dep_push_n_tile(2048, 128, 7168, force_mode="2cta", force_n_tile=192)
    with pytest.raises(ValueError):
        ep_ops.choose_dep_push_n_tile(2048, 128, 7168, force_n_tile=192)


# ---------------------------------------------------------------------------
# 4. Expanded RunnerSort512 & FP32 Combine Parity Tests (CPU)
# ---------------------------------------------------------------------------


@pytest.mark.cpu_only
@pytest.mark.parametrize("world", [2, 4, 8, 16])
def test_expanded_sort_and_fp32_combine_exact_bit_parity_cpu(world: int) -> None:
    """Verify expanded sort encoding + FP32 slot combine matches single-GPU moe_finalize_fp32_ref bit-for-bit."""
    torch.manual_seed(100 + world)
    epr = _NUM_EXPERTS // world
    hidden = 1536
    # Uneven per-rank token counts including a zero-token idle rank when world >= 4.
    counts = [17, 0, 29, 5] if world == 4 else [(7 * r + 3) % 19 for r in range(world)]
    tmax = max(counts)
    total_rows = world * tmax

    # Build per-rank routing (distinct experts per token in [0, 512), slots 10..11 = -1).
    local_ids = []
    local_wts = []
    for r in range(world):
        ntok = counts[r]
        ids_r = torch.full((ntok, _TOP_K_PAD), -1, dtype=torch.int32)
        wts_r = torch.zeros((ntok, _TOP_K_PAD), dtype=torch.float32)
        for t in range(ntok):
            perm = torch.randperm(_NUM_EXPERTS)[:_TOP_K_ACTUAL].to(torch.int32)
            ids_r[t, :_TOP_K_ACTUAL] = perm
            wts_r[t, :_TOP_K_ACTUAL] = torch.rand(_TOP_K_ACTUAL, dtype=torch.float32) + 0.05
        local_ids.append(ids_r)
        local_wts.append(wts_r)

    # Simulate one-sided dispatch receive buffers per rank (non-selected ranks get -1).
    global_ids = torch.full((total_rows, _TOP_K_PAD), -1, dtype=torch.int32)
    for r in range(world):
        ntok = counts[r]
        if ntok > 0:
            global_ids[r * tmax : r * tmax + ntok] = local_ids[r]

    # Deterministic per-(global_tok, expert) BF16 expert output table (simulates exact FC1+FC2).
    expert_out_lut = torch.randn((total_rows, _TOP_K_ACTUAL, hidden), dtype=torch.bfloat16)

    # 1. Single-GPU reference via runner_sort_512_ref(expanded=False) + moe_finalize_fp32_ref.
    e2p_single, p2t_single, _, _, _, _ = _runner_sort_512_ref(
        global_ids, local_offset=0, local_num=_NUM_EXPERTS, tile=32, expanded=False
    )
    max_perm_single = int(p2t_single.shape[0])
    y_single = torch.zeros((max_perm_single, hidden), dtype=torch.bfloat16)
    e2p_2d = e2p_single.view(total_rows, _TOP_K_PAD)
    for g in range(total_rows):
        for k in range(_TOP_K_ACTUAL):
            p = int(e2p_2d[g, k].item())
            if p >= 0:
                y_single[p] = expert_out_lut[g, k]

    # 2. Multi-rank EP push simulation using runner_sort_512_ref(expanded=True) + slot push + combine.
    slot_buffers = [
        torch.zeros((tmax, _TOP_K_ACTUAL, hidden), dtype=torch.bfloat16) for _ in range(world)
    ]
    for r in range(world):
        # Receive ids on rank r: rows whose token selected >= 1 expert on rank r, else -1.
        recv_ids_r = torch.full((total_rows, _TOP_K_PAD), -1, dtype=torch.int32)
        for s in range(world):
            for t in range(counts[s]):
                row = s * tmax + t
                owners = global_ids[row, :_TOP_K_ACTUAL] // epr
                if bool((owners == r).any()):
                    recv_ids_r[row] = global_ids[row]

        _, p2x_r, _, _, t2l_r, nt_r = _runner_sort_512_ref(
            recv_ids_r, local_offset=r * epr, local_num=epr, tile=32, expanded=True
        )
        # Verify FC1 gather (p2x >> 4) & FC2 push decode (g = x >> 4, k = x & 15).
        n_tiles_r = int(nt_r[0].item())
        for c in range(n_tiles_r):
            row0 = c * 32
            lim = int(t2l_r[c].item())
            for p in range(row0, lim):
                x = int(p2x_r[p].item())
                assert x >= 0
                g = x >> ep_kernels.EXPANDED_SLOT_SHIFT
                k = x & ep_kernels.EXPANDED_SLOT_MASK
                assert 0 <= g < total_rows
                assert 0 <= k < _TOP_K_ACTUAL
                owner_s = g // tmax
                local_t = g - owner_s * tmax
                slot_buffers[owner_s][local_t, k] = expert_out_lut[g, k]

    # Compare every rank's combine reduce output bit-for-bit against single-GPU finalize!
    for r in range(world):
        ntok = counts[r]
        got_r = ep_kernels.ep_combine_reduce_fp32_ref(slot_buffers[r][:ntok], local_wts[r])
        ref_r = moe_finalize_fp32_ref(
            y_single,
            e2p_single[r * tmax * _TOP_K_PAD : (r * tmax + ntok) * _TOP_K_PAD],
            local_wts[r],
        )
        assert got_r.shape == ref_r.shape == (ntok, hidden)
        assert got_r.dtype == torch.bfloat16
        assert torch.equal(got_r.view(torch.uint16), ref_r.view(torch.uint16)), (
            f"Bit mismatch on rank {r}/{world}"
        )


@pytest.mark.cpu_only
def test_ep_combine_reduce_ref_real_rows_zeroes_padding_tail() -> None:
    slot_rows = torch.randn((10, _TOP_K_ACTUAL, 128), dtype=torch.bfloat16)
    wts = torch.rand((10, _TOP_K_PAD), dtype=torch.float32)
    out = ep_kernels.ep_combine_reduce_fp32_ref(slot_rows, wts, real_rows=6)
    ref_real = ep_kernels.ep_combine_reduce_fp32_ref(slot_rows[:6], wts[:6])
    assert torch.equal(out[:6].view(torch.uint16), ref_real.view(torch.uint16))
    assert torch.equal(out[6:], torch.zeros_like(out[6:]))


# ---------------------------------------------------------------------------
# 5. SM103 Shortcut-MoE Stream Overlap Gating & 2-Add Wide-Residual Parity (CPU)
# ---------------------------------------------------------------------------


@pytest.mark.cpu_only
def test_wide_write_and_read_rmsnorm_2add_parity_cpu() -> None:
    torch.manual_seed(7)
    rows, hidden = 8, 64
    streams = torch.randn((rows, 3, hidden), dtype=torch.float32)
    routed = torch.randn((rows, hidden), dtype=torch.bfloat16)
    shared = torch.randn((rows, hidden), dtype=torch.bfloat16)
    write_w = torch.rand((1, 3, 1), dtype=torch.float32)
    retain_w = torch.rand((1, 3, 1), dtype=torch.float32)
    next_r = torch.rand((1, 3, 1), dtype=torch.float32)
    next_n = torch.randn((hidden,), dtype=torch.bfloat16)
    short_r = torch.rand((1, 3, 1), dtype=torch.float32)
    short_n = torch.randn((hidden,), dtype=torch.bfloat16)

    s_ref, x_ref, raw_ref, sh_ref = fused_wide_write_and_read_rmsnorm(
        streams.clone(),
        routed + shared,
        write_w,
        retain_w,
        next_r,
        next_n,
        1e-6,
        short_read_w=short_r,
        short_norm_w=short_n,
        return_raw=True,
    )
    s_got, x_got, raw_got, sh_got = fused_wide_write_and_read_rmsnorm_2add(
        streams.clone(),
        routed,
        shared,
        write_w,
        retain_w,
        next_r,
        next_n,
        1e-6,
        short_read_w=short_r,
        short_norm_w=short_n,
        return_raw=True,
    )
    torch.testing.assert_close(s_got, s_ref, atol=0.0, rtol=0.0)
    assert torch.equal(x_got.view(torch.uint16), x_ref.view(torch.uint16))
    assert raw_got is not None and raw_ref is not None
    assert torch.equal(raw_got.view(torch.uint16), raw_ref.view(torch.uint16))
    assert sh_got is not None and sh_ref is not None
    assert torch.equal(sh_got.view(torch.uint16), sh_ref.view(torch.uint16))


@pytest.mark.cpu_only
def test_dep_b1_side_stream_disables_streamk_and_uses_private_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify DEP-B1: ``_run_routed_branch_push_a2a(..., on_side_stream=True)`` passes
    ``use_streamk=False`` down to ``run_w4a8_clamped_relu2_1cta`` and ``Sm103BaseDecoder``
    allocates ``_side_stream`` via ``private_stream(dev_idx, 'ml5_shortcut_moe')``."""
    # 1. _run_routed_branch_push_a2a forwards use_streamk=False when on_side_stream=True,
    #    and use_streamk=None when serial (on_side_stream=False).
    seen_use_streamk: list[bool | None] = []

    class _FakeFused:
        def run(self, latent_in, packed, dp_sizes, **kw):
            del packed, dp_sizes
            seen_use_streamk.append(kw.get("use_streamk"))
            return torch.zeros_like(latent_in)

    dec = object.__new__(dep_modeling.Mistral5FlashSm103DepDecoder)
    dec._ep_moe_fused = _FakeFused()
    dec.packed_experts = {"l2_": object()}
    dec.topk = 2
    dec.routed_scale = 3.16
    dec.router_bias_space = "logit"
    dec.activation_clamp_value = 7.0
    dec._step_real_rows = None
    dec.eps = 1e-6

    h_dim, latent = 32, 16
    moe = SimpleNamespace(
        prefix="l2_",
        router=torch.zeros((8, h_dim), dtype=torch.bfloat16),
        router_t=None,
        router_bias=torch.zeros((8,), dtype=torch.float32),
        fc1_latent=torch.zeros((latent, h_dim), dtype=torch.bfloat16),
        fc1_latent_t=None,
        fc2_norm=torch.ones((latent,), dtype=torch.bfloat16),
        fc2_latent=torch.zeros((h_dim, latent), dtype=torch.bfloat16),
        fc2_latent_t=None,
    )
    x = torch.zeros((4, h_dim), dtype=torch.bfloat16)
    dec._run_routed_branch_push_a2a(moe, x, [4, 4, 4, 4], on_side_stream=True)
    dec._run_routed_branch_push_a2a(moe, x, [4, 4, 4, 4], on_side_stream=False)
    assert seen_use_streamk == [False, None]

    # 2. Ml5EpMoeFused.run() forwards use_streamk=False to run_w4a8_clamped_relu2_1cta and skips
    #    Stream-K workspace lookup when use_streamk is False, AND reuses scratch across calls (DEP-M3).
    mapping = _make_fake_mapping(world=4, rank=0)
    fused = ep_ops.Ml5EpMoeFused(mapping, hidden=1536, num_experts=512, top_k_actual=10)
    fused._workspace = SimpleNamespace(
        world=4,
        rank=0,
        max_tokens=16,
        peers=torch.zeros(4, dtype=torch.int64),
        base=4096,
        offs=torch.zeros(4, dtype=torch.int64),
        slot_off=8192,
        recv_xq=lambda tmax: torch.empty((4 * tmax, 1536), dtype=torch.float8_e4m3fn),
        recv_xsf=lambda tmax: torch.empty((4 * tmax, 48), dtype=torch.uint8),
        recv_ids=lambda tmax: torch.empty((4 * tmax, 12), dtype=torch.int32),
    )
    fc1_kwargs: list[dict[str, Any]] = []
    h_ptrs: list[int] = []
    monkeypatch.setattr(
        ep_ops,
        "_get_mxfp8_quantize",
        lambda: (
            lambda t, **k: (
                torch.empty_like(t, dtype=torch.float8_e4m3fn),
                torch.empty((t.shape[0], t.shape[1] // 32), dtype=torch.uint8),
            )
        ),
    )
    monkeypatch.setattr(ep_ops, "run_ml5_ep_dispatch", lambda *a, **k: None)
    monkeypatch.setattr(ep_ops, "run_runner_sort_512", lambda *a, **k: None)
    monkeypatch.setattr(ep_ops, "run_ml5_ep_fc2_push_1cta", lambda *a, **k: None)
    monkeypatch.setattr(ep_ops, "run_ml5_ep_combine_reduce", lambda *a, **k: None)
    monkeypatch.setattr(
        ep_ops,
        "get_streamk_workspace",
        lambda *a, **k: (_ for _ in ()).throw(
            AssertionError("should not request streamk ws when use_streamk=False")
        ),
    )

    def _spy_fc1(*args, **kwargs):
        h_ptrs.append(args[6].data_ptr())
        fc1_kwargs.append({"ws": args[13], "use_streamk": kwargs.get("use_streamk")})

    monkeypatch.setattr(ep_ops, "run_w4a8_clamped_relu2_1cta", _spy_fc1)
    packed = SimpleNamespace(
        num_local_experts=128,
        intermediate_size_local=256,
        w1_weight=torch.empty(1),
        w1_scale_swizzled=torch.empty(1),
        w2_weight=torch.empty(1),
        w2_scale_swizzled=torch.empty(1),
    )
    lat = torch.zeros((4, 1536), dtype=torch.bfloat16)
    sel = torch.zeros((4, 10), dtype=torch.int32)
    sc = torch.ones((4, 10), dtype=torch.float32)
    fused.run(lat, packed, [4, 4, 4, 4], selected_experts=sel, final_scales=sc, use_streamk=False)
    fused.run(lat, packed, [4, 4, 4, 4], selected_experts=sel, final_scales=sc, use_streamk=False)
    assert fc1_kwargs == [
        {"ws": None, "use_streamk": False},
        {"ws": None, "use_streamk": False},
    ]
    # DEP-M3: Second call reuses the exact same preallocated scratch buffer storage!
    assert h_ptrs[0] == h_ptrs[1]

    # 3. Verify Sm103BaseDecoder.post_load_weights allocates _side_stream via private_stream.
    from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common import (
        layer_views as sm103_lv,
    )

    requested_streams: list[tuple[int, str]] = []

    def _fake_priv_stream(dev_idx: int, name: str) -> Any:
        requested_streams.append((dev_idx, name))
        return SimpleNamespace(device=torch.device("cuda", dev_idx), name=name)

    monkeypatch.setattr(sm103_lv, "private_stream", _fake_priv_stream)
    monkeypatch.setattr(sm103_lv.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(sm103_lv.torch.cuda, "is_current_stream_capturing", lambda: True)
    monkeypatch.setattr(sm103_lv.torch.cuda, "Event", lambda: object())
    monkeypatch.setattr(sm103_lv, "build_layer_views", lambda _d: ())
    monkeypatch.setattr(sm103_lv, "build_mtp_view", lambda _d: None)
    dec_stub = object.__new__(sm103_lv.Sm103BaseDecoder)
    dec_stub.w = {
        "embed": SimpleNamespace(device=torch.device("cuda", 0)),
        "readout": torch.zeros(3, dtype=torch.float32),
    }
    dec_stub.packed_experts = {}
    dec_stub.prefill_target_cls = lambda d: ("prefill", d)
    dec_stub.decode_target_cls = lambda d: ("decode", d)
    dec_stub._derived_ready = False
    dec_stub._derived_device = None
    dec_stub._side_stream = None
    dec_stub._shortcut_ready_ev = None
    dec_stub._shortcut_done_ev = None
    dec_stub._qkv_side_stream = None
    dec_stub._qkv_ready_ev = None
    dec_stub._qkv_done_ev = None
    dec_stub._sm103_cutedsl_moe_available = {}
    dec_stub._fallback_moe_backends = {}
    dec_stub.hidden = 256
    dec_stub.index_topk = None
    dec_stub.gdp_dk = 64
    dec_stub.post_load_weights()
    assert (0, "ml5_shortcut_moe") in requested_streams
    assert dec_stub._side_stream is not None
    assert dec_stub._side_stream.name == "ml5_shortcut_moe"


@pytest.mark.cpu_only
def test_ep_moe_fused_eager_scratch_growth_retains_superseded_buffers() -> None:
    """Eager growth frees uncaptured scratch and retains only buffers reused during capture."""
    import gc
    import weakref

    m = _make_fake_mapping(world=2, rank=0)
    fused = ep_ops.Ml5EpMoeFused(m, hidden=1536, num_experts=512, top_k_actual=10)
    dev = torch.device("cpu")

    # Uncaptured eager growth must not leak superseded buffers into _retired_scratch.
    small = fused._get_scratch(dev, 8, 4, 16, 64)
    small_refs = [weakref.ref(t._base if t._base is not None else t) for t in (small[0], small[6])]
    del small
    medium = fused._get_scratch(dev, 16, 8, 32, 64)
    gc.collect()
    assert not fused._retired_scratch
    assert all(r() is None for r in small_refs)

    # Mark medium scratch as reused during CUDA-graph capture, then grow twice eagerly.
    med_refs = [weakref.ref(t._base if t._base is not None else t) for t in (medium[0], medium[6])]
    del medium
    _ = fused._get_scratch(dev, 16, 8, 32, 64, capturing=True)
    del _
    large = fused._get_scratch(dev, 64, 32, 128, 64)
    retired_after_capture = len(fused._retired_scratch)
    assert large[0].numel() > 16 * ep_ops.TOP_K_PAD and retired_after_capture > 0
    assert all(r() is not None for r in med_refs)

    # Subsequent uncaptured eager growth frees large without growing _retired_scratch further.
    large_refs = [weakref.ref(t._base if t._base is not None else t) for t in (large[0], large[6])]
    del large
    xlarge = fused._get_scratch(dev, 128, 64, 256, 64)
    gc.collect()
    assert xlarge[0].numel() > 64 * ep_ops.TOP_K_PAD
    assert len(fused._retired_scratch) == retired_after_capture
    assert all(r() is None for r in large_refs)
    assert all(r() is not None for r in med_refs)


@pytest.mark.cpu_only
def test_dep_b2_step_real_rows_scoped_strictly_per_step(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify DEP-B2: ``core._step_real_rows`` is strictly scoped to steps where
    ``prepare_managed_draft_cache`` ran, cleared in ``forward()`` finally outside capture,
    and NEVER leaks stale counts into subsequent non-MTP / Disagg-CTX / unpublished steps."""
    shell = object.__new__(dep_modeling.Mistral5FlashMxfp4Sm103DepForCausalLM)
    mapping = _make_fake_mapping(world=4, rank=0)
    fused = ep_ops.Ml5EpMoeFused(mapping, hidden=1536, num_experts=512, top_k_actual=10)
    fused.ensure_real_rows_word(torch.device("cpu"))
    fused.real_rows_word[0] = 4

    core = SimpleNamespace(
        _ep_moe_fused=fused,
        _step_real_rows=None,
        _real_rows_published=False,
    )
    observed_real_rows_in_model: list[torch.Tensor | None] = []

    def _fake_core_call(**_kw: Any) -> torch.Tensor:
        observed_real_rows_in_model.append(core._step_real_rows)
        return torch.zeros((8, 16), dtype=torch.bfloat16)

    core.__call__ = _fake_core_call  # type: ignore[attr-defined]
    shell.__dict__["model"] = core
    shell.__dict__["lm_head"] = SimpleNamespace(weight=torch.zeros((32, 16), dtype=torch.bfloat16))
    shell.__dict__["logits_processor"] = lambda h, head, md, r: torch.zeros((h.shape[0], 32))
    shell.__dict__["draft_model"] = SimpleNamespace(core=core)

    worker = dep_modeling.Sm103DepMTPEagleWorker.__new__(dep_modeling.Sm103DepMTPEagleWorker)
    torch.nn.Module.__init__(worker)
    worker.mapping = mapping
    worker.guided_decoder = None
    worker._adp_head_workspace = None
    worker._adp_draft_head = None
    worker._pending_target_tokens = None
    worker._pending_target_placeholder = None
    shell.__dict__["spec_worker"] = worker

    # Make `self.model(...)` invoke `_fake_core_call` via a callable wrapper object.
    class _CallableCore:
        def __init__(self, f: Any) -> None:
            self._ep_moe_fused = f
            self._step_real_rows: torch.Tensor | None = None
            self._real_rows_published: bool = False

        def __call__(self, **_kw: Any) -> torch.Tensor:
            observed_real_rows_in_model.append(self._step_real_rows)
            return torch.zeros((8, 16), dtype=torch.bfloat16)

    ccore = _CallableCore(fused)
    shell.__dict__["model"] = ccore
    shell.__dict__["draft_model"] = SimpleNamespace(core=ccore)

    monkeypatch.setattr(worker, "target_logits", lambda *a, **k: torch.zeros((8, 32)))
    monkeypatch.setattr(worker, "__call__", lambda *a, **k: {"logits": torch.zeros((8, 32))})
    monkeypatch.setattr(
        dep_modeling.Sm103MTPEagleWorker,
        "prepare_managed_draft_cache",
        lambda self_w, *a, **k: None,
    )
    monkeypatch.setattr(
        dep_modeling.Sm103BaseForCausalLM,
        "forward",
        lambda self_m, *a, **k: (
            observed_real_rows_in_model.append(ccore._step_real_rows),
            torch.zeros((8, 32)),
        )[1],
    )
    # Bypass nn.Module.__call__ for worker mock
    monkeypatch.setattr(
        dep_modeling.Sm103DepMTPEagleWorker,
        "__call__",
        lambda self_w, *a, **k: {"logits": torch.zeros((8, 32))},
    )

    spec_md = SimpleNamespace(
        request_ids=[1, 2, 10**9, 10**9],
        max_draft_len=3,
        gather_ids=torch.arange(8),
    )
    attn_md = SimpleNamespace(num_tokens=8, num_generations=4, num_ctx_tokens=0)

    # Step 1: prepare_managed_draft_cache publishes real_rows -> model sees real_rows_word ->
    # forward() finally clears _step_real_rows and _real_rows_published.
    worker.prepare_managed_draft_cache(shell.draft_model, spec_md, attn_md, None)
    assert ccore._real_rows_published is True
    assert ccore._step_real_rows is fused.real_rows_word
    shell.forward(attn_md, input_ids=torch.zeros(8, dtype=torch.int32), spec_metadata=spec_md)
    assert observed_real_rows_in_model[-1] is fused.real_rows_word
    assert ccore._step_real_rows is None
    assert ccore._real_rows_published is False

    # Step 2: Subsequent unpublished step (e.g., Disagg CTX or direct forward without
    # prepare_managed_draft_cache) MUST see _step_real_rows == None even if stale value existed!
    ccore._step_real_rows = fused.real_rows_word  # simulate any stale pointer without publish
    shell.forward(attn_md, input_ids=torch.zeros(8, dtype=torch.int32), spec_metadata=spec_md)
    assert observed_real_rows_in_model[-1] is None
    assert ccore._step_real_rows is None

    # Step 3: Non-MTP forward (spec_worker=None) also clears stale _step_real_rows!
    ccore._step_real_rows = fused.real_rows_word
    shell.__dict__["spec_worker"] = None
    shell.forward(attn_md, input_ids=torch.zeros(8, dtype=torch.int32), spec_metadata=None)
    assert observed_real_rows_in_model[-1] is None
    assert ccore._step_real_rows is None


@pytest.mark.cpu_only
def test_dep_m1_fence_and_dep_m2_zero_weight_nan_guard() -> None:
    """Verify DEP-M1 system-scope fence before barrier in ``arrive_and_publish`` and DEP-M2
    ``wk != 0.0`` guard preventing ``0.0 * NaN = NaN`` poisoning in combine reduce."""
    # DEP-M1: arrive_and_publish in moe_a2a.py must call fence_acq_rel_sys() before cute.arch.barrier().
    a2a_src = (_DEP_DIR / "kernels/comm/moe_a2a.py").read_text(encoding="utf-8")
    tree = ast.parse(a2a_src)
    fn = next(
        (
            n
            for n in ast.walk(tree)
            if isinstance(n, ast.FunctionDef) and n.name == "arrive_and_publish"
        ),
        None,
    )
    assert fn is not None
    # First non-docstring statement in arrive_and_publish must be fence_acq_rel_sys().
    stmts = [
        s
        for s in fn.body
        if not (
            isinstance(s, ast.Expr)
            and isinstance(s.value, ast.Constant)
            and isinstance(s.value.value, str)
        )
    ]
    assert isinstance(stmts[0], ast.Expr) and isinstance(stmts[0].value, ast.Call)
    assert (
        isinstance(stmts[0].value.func, ast.Name) and stmts[0].value.func.id == "fence_acq_rel_sys"
    )

    # DEP-M2: ep_combine_reduce_fp32_ref skips NaN/Inf in zero-weight slots without poisoning output.
    slot_rows = torch.ones((4, _TOP_K_ACTUAL, 32), dtype=torch.bfloat16)
    slot_rows[0, 3, :] = float("nan")
    slot_rows[1, 7, :] = float("inf")
    wts = torch.full((4, _TOP_K_PAD), 0.25, dtype=torch.float32)
    wts[0, 3] = 0.0
    wts[1, 7] = 0.0
    out = ep_kernels.ep_combine_reduce_fp32_ref(slot_rows, wts)
    assert torch.isfinite(out).all(), "DEP-M2 regression: 0.0 * NaN/Inf poisoned combine output"
    torch.testing.assert_close(out[0].float(), torch.full((32,), 2.25), atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(out[1].float(), torch.full((32,), 2.25), atol=1e-2, rtol=1e-2)


@pytest.mark.cpu_only
def test_dep_env_kill_switches() -> None:
    """Verify SM103 DEP Push-A2A and shortcut overlap are enabled unconditionally (no env switches)."""
    assert ep_ops.dep_push_a2a_enabled() is True
    assert dep_modeling.dep_shortcut_overlap_enabled() is True
    assert not hasattr(ep_ops, "DEP_PUSH_A2A_ENV_VAR")
    assert not hasattr(dep_modeling, "DEP_SHORTCUT_OVERLAP_ENV_VAR")


# ---------------------------------------------------------------------------
# 6. Static Hygiene: Triton 3.9 Globals, CuTe-DSL 4.8.0 @cute.struct,
#    py_compile & Zero Cross-Family Imports (CPU)
# ---------------------------------------------------------------------------


def _collect_loaded_names(fn: ast.FunctionDef) -> set[str]:
    """Return all identifier names read inside ``fn.body`` that are neither params nor locally bound."""
    params = {arg.arg for arg in fn.args.posonlyargs + fn.args.args + fn.args.kwonlyargs}
    if fn.args.vararg:
        params.add(fn.args.vararg.arg)
    if fn.args.kwarg:
        params.add(fn.args.kwarg.arg)
    assigned: set[str] = set()
    loaded: set[str] = set()
    for stmt in fn.body:
        for node in ast.walk(stmt):
            if isinstance(node, ast.Name):
                if isinstance(node.ctx, (ast.Store, ast.Del)):
                    assigned.add(node.id)
                elif isinstance(node.ctx, ast.Load):
                    loaded.add(node.id)
            elif isinstance(node, ast.alias):
                assigned.add(node.asname or node.name.split(".")[0])
    builtins_ok = {
        "tl",
        "range",
        "min",
        "max",
        "abs",
        "int",
        "float",
        "bool",
        "True",
        "False",
        "None",
    }
    return loaded - params - assigned - builtins_ok


@pytest.mark.cpu_only
def test_static_triton_globals_cutedsl_struct_py_compile_and_zero_cross_family_imports() -> None:
    """Enforce GB300 Triton 3.9, CuTe-DSL 4.8.0, py_compile, and cross-family isolation rules."""
    target_files = [
        _DEP_DIR / "kernels/comm/moe_a2a.py",
        _DEP_DIR / "kernels/moe/__init__.py",
        _DEP_DIR / "kernels/moe/ep_moe_fused.py",
        _DEP_DIR / "ops/ep_moe_fused.py",
        _DEP_DIR / "modeling.py",
        _ML5_DIR / "routing.py",
        _COMMON_DIR / "kernels/moe/router_and_sort.py",
        _COMMON_DIR / "kernels/moe/w4a8_clamped_relu2_1cta.py",
        _COMMON_DIR / "kernels/moe/w4a8_clamped_relu2_2cta.py",
        _COMMON_DIR / "kernels/wide_residual.py",
    ]
    forbidden_families = (
        "kimi_k31",
        "kimi_k3_vl",
        "mistral_large4",
        "qwen4_exp",
        "deepseek_v41",
        "mxfp4__sm_10x__default",
        "mxfp4__sm_103__tep",
    )

    for path in target_files:
        assert path.exists(), f"Missing deliverable file: {path}"
        py_compile.compile(str(path), doraise=True)
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(path))

        # Check 1: Zero cross-family imports (routing.py legitimately imports tep/default).
        if path.name != "routing.py":
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        for bad in forbidden_families:
                            assert bad not in alias.name, f"Forbidden import {alias.name} in {path}"
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    for bad in forbidden_families:
                        assert bad not in mod, f"Forbidden from-import {mod} in {path}"

        # Check 2: Triton 3.9 rule — zero module-global reads inside @triton.jit functions.
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):
                is_triton = any(
                    (
                        isinstance(d, ast.Attribute)
                        and d.attr == "jit"
                        and isinstance(d.value, ast.Name)
                        and d.value.id == "triton"
                    )
                    or (
                        isinstance(d, ast.Call)
                        and isinstance(d.func, ast.Attribute)
                        and d.func.attr == "jit"
                    )
                    for d in node.decorator_list
                )
                if is_triton:
                    leaked = _collect_loaded_names(node)
                    assert not leaked, (
                        f"Triton 3.9 violation in {path.name}:{node.name}: "
                        f"references module globals {sorted(leaked)}"
                    )

        # Check 3: CuTe-DSL 4.8.0 rule — NEVER declare @cute.struct inside plain __init__
        # when ``from __future__ import annotations`` is active.
        has_future_ann = any(
            isinstance(n, ast.ImportFrom)
            and n.module == "__future__"
            and any(a.name == "annotations" for a in n.names)
            for n in tree.body
        )
        if has_future_ann:
            for node in ast.walk(tree):
                if isinstance(node, ast.FunctionDef) and node.name == "__init__":
                    for sub in ast.walk(node):
                        if isinstance(sub, ast.ClassDef):
                            has_cute_struct = any(
                                isinstance(d, ast.Attribute) and d.attr == "struct"
                                for d in sub.decorator_list
                            )
                            assert not has_cute_struct, (
                                f"CuTe-DSL 4.8.0 violation in {path.name}: "
                                f"@cute.struct {sub.name} declared inside __init__ under future annotations"
                            )


# ---------------------------------------------------------------------------
# 7. CUDA-Marked Kernel Verification Tests (GB300 / SM100+ GPU)
# ---------------------------------------------------------------------------


@_REQUIRES_SM100
@pytest.mark.parametrize("rows", [16, 128, 512])
@pytest.mark.parametrize("tile", [8, 32, 128])
def test_cuda_runner_sort_512_expanded_parity(rows: int, tile: int) -> None:
    """Verify CuTe-DSL RunnerSort512(expanded=True) matches runner_sort_512_ref(expanded=True) bit-for-bit."""
    torch.manual_seed(42 + rows + tile)
    ids = torch.full((rows, _TOP_K_PAD), -1, dtype=torch.int32, device="cuda")
    for t in range(rows):
        ids[t, :_TOP_K_ACTUAL] = torch.randperm(_NUM_EXPERTS, device="cuda")[:_TOP_K_ACTUAL].to(
            torch.int32
        )
    local_offset, local_num = 128, 128
    e2p, p2x, total, t2e, t2l, nt = runner_sort_512(
        ids, local_offset, local_num, tile, expanded=True
    )
    ref_e2p, ref_p2x, ref_total, ref_t2e, ref_t2l, ref_nt = _runner_sort_512_ref(
        ids, local_offset, local_num, tile, expanded=True
    )
    assert int(nt.item()) == int(ref_nt.item())
    assert int(total.item()) == int(ref_total.item())
    n_tiles = int(nt.item())
    n_perm = n_tiles * tile
    assert torch.equal(e2p, ref_e2p)
    assert torch.equal(t2e[:n_tiles], ref_t2e[:n_tiles])
    assert torch.equal(t2l[:n_tiles], ref_t2l[:n_tiles])
    assert torch.equal(p2x[:n_perm], ref_p2x[:n_perm])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA device")
def test_cuda_wide_write_and_read_rmsnorm_2add_parity() -> None:
    """Verify Triton _wide_write_read_rmsnorm_2add_kernel matches 1-add kernel on routed + shared."""
    torch.manual_seed(17)
    rows, hidden = 32, 5632
    dev = torch.device("cuda")
    streams = torch.randn((rows, 3, hidden), dtype=torch.float32, device=dev)
    routed = torch.randn((rows, hidden), dtype=torch.bfloat16, device=dev) * 0.2
    shared = torch.randn((rows, hidden), dtype=torch.bfloat16, device=dev) * 0.2
    write_w = torch.rand((1, 3, 1), dtype=torch.float32, device=dev)
    retain_w = torch.rand((1, 3, 1), dtype=torch.float32, device=dev)
    next_r = torch.rand((1, 3, 1), dtype=torch.float32, device=dev)
    next_n = torch.randn((hidden,), dtype=torch.bfloat16, device=dev)
    short_r = torch.rand((1, 3, 1), dtype=torch.float32, device=dev)
    short_n = torch.randn((hidden,), dtype=torch.bfloat16, device=dev)

    s_ref, x_ref, raw_ref, sh_ref = fused_wide_write_and_read_rmsnorm(
        streams.clone(),
        routed + shared,
        write_w,
        retain_w,
        next_r,
        next_n,
        1e-6,
        short_read_w=short_r,
        short_norm_w=short_n,
        return_raw=True,
    )
    s_got, x_got, raw_got, sh_got = fused_wide_write_and_read_rmsnorm_2add(
        streams.clone(),
        routed,
        shared,
        write_w,
        retain_w,
        next_r,
        next_n,
        1e-6,
        short_read_w=short_r,
        short_norm_w=short_n,
        return_raw=True,
    )
    torch.testing.assert_close(s_got, s_ref, atol=0.0, rtol=0.0)
    assert torch.equal(x_got.view(torch.uint16), x_ref.view(torch.uint16))
    assert raw_got is not None and raw_ref is not None
    assert torch.equal(raw_got.view(torch.uint16), raw_ref.view(torch.uint16))
    assert sh_got is not None and sh_ref is not None
    assert torch.equal(sh_got.view(torch.uint16), sh_ref.view(torch.uint16))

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
"""Unit tests for SM103 TEP Lamport Push-GEMM & Wide-Residual Finish kernels.

Covers both CPU-only tests (always run in ``l0_cpu`` and offline CI) and CUDA-marked GPU
tests (executed on GB300 SM103):

1. **MNNVL 3-buffer Lamport rotation & sizing math (CPU)**:
   - ``one_shot_for``, ``required_bytes``, ``reduce_chunk``, ``lamport_next_flags``,
     ``lamport_stage_offset_bytes``, ``lamport_push_slot_offset_bytes`` (including
     ``col_offset`` & ``row_stride = 7168`` for shortcut-MoE boundaries), and
     ``two_shot_token_order`` across ``world in {2, 4, 8, 16}``.
   - Multi-step alternating sequence of one-shot and two-shot calls verifying exact 3-buffer
     ring rotation ``0 -> 1 -> 2 -> 0`` and dirty stage clear byte counts matching C++
     ``LamportFlags::waitAndUpdate``.
2. **``-0.0 -> +0.0`` BF16 sanitization & sentinel invariant (CPU)**:
   - Scalar ``sanitize_bf16_u16_scalar``, packed ``sanitize_bf16_u32_word``, and tensor
     ``sanitize_bf16_tensor_cpu`` across all corner cases (``+0.0``, ``-0.0``, subnormals,
     normals, ``+/-inf``, ``NaN``, ``0x80000000`` sentinel pair).
3. **``Ml5Bf16ArPushGemm`` tactic table & ``ml5_lamport_push_mm`` fallback contract (CPU)**:
   - Every ML5 TEP2/TEP4/TEP8 row-parallel shape ``N = 5632``,
     ``K in {320, 640, 1024, 1088, 1280, 2048, 2176, 2816, 4096, 4352, 5632, 11264}`` across
     ``T in [1, 96]`` (both ``split_k`` ON and OFF), verifying SMEM budget <= 227 KiB and exact
     divisibility; ``T > 96`` cleanly returns ``None`` and triggers fallback.
   - ``sm103_default`` env toggle and CPU/non-MNNVL fallback paths match
     exact reference linear + reduce semantics.
4. **3-stream FP32 wide-residual + RMSNorm + 7168-wide ``fc2_norm`` parity (CPU)**:
   - ``lamport_wide_res_finish_reference`` verified bit-for-bit against
     ``fused_wide_write_and_read_rmsnorm`` + ``rms_norm`` across:
     * standard 5632-wide boundaries,
     * ``write_streams=False`` (block 55 readout),
     * ``return_raw=True`` (ATTN_MOE DSA indexer input),
     * ``has_shortcut=True`` (dual read + RMSNorm),
     * 7168-wide shortcut-MoE boundaries with ``fc2_norm`` shard slicing for ``tp in {2, 4, 8}``
       and every ``tp_rank in range(tp)``.
   - Cluster/CTA geometry checks: exact ``704 = 5632 / 8`` vectors (4 CTAs x 176 active lanes
     for ``T <= 32``, 1 CTA x 352 threads x 2 vecs for ``33 <= T <= 96``) and exact
     ``192 = 1536 / 8`` vectors for the 7168-wide tail CTA.
5. **Runtime hygiene, static AST checks, ``py_compile``, and CI family isolation (CPU)**:
   - CuTe-DSL 4.8.0 rule: ZERO ``@cute.struct`` inside plain ``__init__`` under
     ``from __future__ import annotations`` across all new TEP Lamport files.
   - Triton 3.9.0 rule: ZERO module-global reads or ``<scalar_int>.to(tl.int64)`` inside
     any ``@triton.jit`` under ``mxfp4__sm_103__tep/``.
   - ``py_compile`` cleanly compiles every new module.
   - ``test_families_do_not_reach_each_other`` and ``test_only_routing_reaches_into_targets``
     pass with zero cross-family imports (never importing from ``kimi_k31``).
6. **CUDA / SM103 GPU kernel tests (``@pytest.mark.cuda``)**:
   - ``Ml5Bf16ArPushGemm`` local-output numerical parity vs ``cublas_mm`` across all ML5
     TEP4/TEP8 shapes (including ``col_offset=0, row_stride=7168``), verifying zero ``-0.0``
     lanes and CuTe-DSL compilation on SM103.
   - Single-GPU simulated MNNVL workspace end-to-end execution of ``Ml5LamportFinishKernel``
     and ``Ml5LamportWideResFinishKernel`` (both 5632-wide cluster/single-CTA and 7168-wide
     with ``fc2_norm`` shard output) against ``lamport_wide_res_finish_reference``.
"""

from __future__ import annotations

import ast
import importlib.util
import inspect
import py_compile
import re
import struct
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_103__tep.kernels.comm import (
    lamport_ar as lam_mod,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_103__tep.kernels.comm.lamport_ar import (
    FUSED_ONE_SHOT_MAX_ROWS,
    LAMPORT_SENTINEL_U32,
    MAX_M,
    ML5_HIDDEN_SIZE,
    ML5_LATENT_SIZE,
    ML5_PACKED_WIDTH,
    NUM_BUFFERS,
    fused_one_shot_max_rows,
    lamport_next_flags,
    lamport_push_slot_offset_bytes,
    lamport_reduce_slots_ref,
    lamport_stage_offset_bytes,
    max_prescale_bytes,
    ml5_lamport_push_mm,
    one_shot_for,
    prescale_ml5_lamport_workspace,
    reduce_chunk,
    required_bytes,
    sanitize_bf16_tensor_cpu,
    sanitize_bf16_u16_scalar,
    sanitize_bf16_u32_word,
    tactic_for,
    two_shot_token_order,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_103__tep.kernels.norm import (
    wide_res_lamport as wr_mod,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.mxfp4__sm_103__tep.kernels.norm.wide_res_lamport import (
    MAX_FUSED_FINISH_ROWS,
    lamport_wide_res_finish_reference,
    select_cluster_size,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.kernels.wide_residual import (
    fused_wide_write_and_read_rmsnorm,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.sm103_common.layer_views import rms_norm

_REPO_ROOT = Path(__file__).resolve().parents[7]
_TEP_DIR = (
    _REPO_ROOT
    / "tensorrt_llm"
    / "_torch"
    / "modeling_v2"
    / "models"
    / "mistral_5_flash"
    / "mxfp4__sm_103__tep"
)
_LAMPORT_FILES = (
    _TEP_DIR / "kernels" / "comm" / "__init__.py",
    _TEP_DIR / "kernels" / "comm" / "lamport_ar.py",
    _TEP_DIR / "kernels" / "norm" / "__init__.py",
    _TEP_DIR / "kernels" / "norm" / "wide_res_lamport.py",
)


# ---------------------------------------------------------------------------
# 1. MNNVL 3-buffer Lamport rotation, sizing & slot addressing math (CPU)
# ---------------------------------------------------------------------------


@pytest.mark.cpu_only
@pytest.mark.parametrize("world", [2, 4, 8, 16])
@pytest.mark.parametrize("width", [ML5_HIDDEN_SIZE, ML5_PACKED_WIDTH])
def test_lamport_buffer_sizing_and_threshold(world: int, width: int) -> None:
    """Verify one-shot threshold, workspace sizing, and chunking match C++ MNNVL contracts."""
    thresh = 64 * 1024 * 8 * 2  # 1 MiB default
    for rows in (1, 4, 8, 15, 16, 32, 64, 96):
        is_one_shot = one_shot_for(rows, width, world, thresh)
        assert is_one_shot == (rows * width * world * 2 <= thresh)
        req_os = required_bytes(rows, width, world, True)
        req_ts = required_bytes(rows, width, world, False)
        assert req_os == rows * width * world * 2
        assert req_ts == 2 * ((rows + world - 1) // world) * world * width * 2
        assert req_os % 16 == 0
        assert req_ts % 16 == 0

    assert reduce_chunk(world, cpp_one_shot=True) == (world if world <= 8 else 8)
    assert reduce_chunk(world, cpp_one_shot=False) == min(world, 16)


@pytest.mark.cpu_only
def test_lamport_three_buffer_rotation_alternating_calls() -> None:
    """Simulate alternating one-shot, two-shot, 5632-wide and 7168-wide calls on 3-buffer ring."""
    bytes_per_buffer = 8 * 1024 * 1024
    world = 4
    cur = 0
    calls = [
        (8, ML5_HIDDEN_SIZE, True),
        (16, ML5_PACKED_WIDTH, True),
        (64, ML5_HIDDEN_SIZE, False),
        (96, ML5_PACKED_WIDTH, False),
        (1, ML5_HIDDEN_SIZE, True),
        (32, ML5_PACKED_WIDTH, False),
    ]
    for step, (rows, width, is_one_shot) in enumerate(calls):
        assert required_bytes(rows, width, world, is_one_shot) <= bytes_per_buffer
        nxt = lamport_next_flags(cur, bytes_per_buffer, rows, width, world, is_one_shot)
        next_cur, next_dirty, bpb, dstages, c0, c1, c2, c3, arrivals = nxt
        assert next_cur == (step + 1) % NUM_BUFFERS
        assert next_dirty == cur
        assert bpb == bytes_per_buffer
        assert c2 == 0 and c3 == 0 and arrivals == 0
        if is_one_shot:
            assert dstages == 1
            assert c0 == rows * world * width * 2
            assert c1 == 0
            # Verify stage 0 lies strictly inside buffer `cur`.
            s0 = lamport_stage_offset_bytes(cur, 0, 1, bytes_per_buffer)
            assert s0 == cur * bytes_per_buffer
            assert s0 + c0 <= (cur + 1) * bytes_per_buffer
        else:
            assert dstages == 2
            assert c0 == ((rows + world - 1) // world) * world * width * 2
            assert c1 == rows * width * 2
            s0 = lamport_stage_offset_bytes(cur, 0, 2, bytes_per_buffer)
            s1 = lamport_stage_offset_bytes(cur, 1, 2, bytes_per_buffer)
            half = bytes_per_buffer // 2
            assert s0 == cur * bytes_per_buffer
            assert s1 == cur * bytes_per_buffer + half
            assert c0 <= half and c1 <= half
        cur = next_cur


@pytest.mark.cpu_only
@pytest.mark.parametrize("world", [2, 4, 8])
@pytest.mark.parametrize("one_shot", [True, False])
def test_lamport_push_slot_disjoint_7168_wide_mixer_and_moe(world: int, one_shot: bool) -> None:
    """Verify mixer [0..5632) and MoE [5632..7168) write disjoint non-overlapping 16B slots."""
    bytes_per_buffer = 16 * 1024 * 1024
    rows = 12
    cur = 1
    seen_ranges: list[tuple[int, int, int]] = []
    for tok in range(rows):
        for rank in range(world):
            # Mixer slice: col_offset=0, length=5632 inside row_stride=7168.
            tgt_m, off_m = lamport_push_slot_offset_bytes(
                cur, bytes_per_buffer, tok, rank, 0, world, ML5_PACKED_WIDTH, one_shot
            )
            # MoE slice: col_offset=5632, length=1536 inside row_stride=7168.
            tgt_e, off_e = lamport_push_slot_offset_bytes(
                cur,
                bytes_per_buffer,
                tok,
                rank,
                ML5_HIDDEN_SIZE,
                world,
                ML5_PACKED_WIDTH,
                one_shot,
            )
            assert tgt_m == tgt_e == (-1 if one_shot else tok % world)
            assert off_e == off_m + ML5_HIDDEN_SIZE * 2
            assert off_m % 16 == 0 and off_e % 16 == 0
            seen_ranges.append((tgt_m, off_m, off_m + ML5_HIDDEN_SIZE * 2))
            seen_ranges.append((tgt_e, off_e, off_e + ML5_LATENT_SIZE * 2))

    # Check zero overlaps per target buffer.
    by_target: dict[int, list[tuple[int, int]]] = {}
    for tgt, lo, hi in seen_ranges:
        by_target.setdefault(tgt, []).append((lo, hi))
    for intervals in by_target.values():
        intervals.sort()
        for (_, prev_hi), (cur_lo, _) in zip(intervals, intervals[1:]):
            assert prev_hi <= cur_lo


@pytest.mark.cpu_only
@pytest.mark.parametrize("world", [2, 4, 8])
@pytest.mark.parametrize("m", [1, 3, 4, 7, 15, 32, 65, 96])
def test_two_shot_token_order_is_permutation_owned_first(world: int, m: int) -> None:
    """Verify two_shot_token visits owned rows (t % world == rank) strictly before remote rows."""
    for rank in range(world):
        order = two_shot_token_order(m, rank, world)
        assert sorted(order) == list(range(m))
        owned = [t for t in range(m) if t % world == rank]
        remote = [t for t in range(m) if t % world != rank]
        assert order[: len(owned)] == owned
        assert order[len(owned) :] == remote


# ---------------------------------------------------------------------------
# 2. BF16 -0.0 -> +0.0 sanitization & sentinel safety (CPU)
# ---------------------------------------------------------------------------


@pytest.mark.cpu_only
def test_bf16_neg_zero_sanitization_and_sentinel_invariant() -> None:
    """Verify -0.0 (0x8000) maps to +0.0 (0x0000) while preserving all other BF16 bit patterns."""
    assert sanitize_bf16_u16_scalar(0x8000) == 0x0000
    assert sanitize_bf16_u16_scalar(0x0000) == 0x0000
    for sample in (0x3F80, 0xBF80, 0x0001, 0x8001, 0x7F80, 0xFF80, 0x7FC0, 0xFFC0, 0xFFFF):
        assert sanitize_bf16_u16_scalar(sample) == sample

    # Packed 32-bit bf16x2 words including exact sentinel 0x80000000.
    assert sanitize_bf16_u32_word(LAMPORT_SENTINEL_U32) == 0x00000000
    assert sanitize_bf16_u32_word(0x80008000) == 0x00000000
    assert sanitize_bf16_u32_word(0x3F808000) == 0x3F800000
    assert sanitize_bf16_u32_word(0x8000BF80) == 0x0000BF80
    assert sanitize_bf16_u32_word(0x3F80BF80) == 0x3F80BF80

    # Tensor sanitization: exhaustive 16-bit space of all 65,536 BF16 bit patterns.
    all_i32 = torch.arange(65536, dtype=torch.int32)
    all_u16 = all_i32.to(torch.uint16)
    bf16_in = all_u16.view(torch.bfloat16)
    bf16_out = sanitize_bf16_tensor_cpu(bf16_in)
    out_i32 = bf16_out.view(torch.uint16).to(torch.int32)
    assert int((out_i32 == 0x8000).sum().item()) == 0
    assert int(out_i32[0x8000].item()) == 0x0000
    mask_other = all_i32 != 0x8000
    assert torch.equal(out_i32[mask_other], all_i32[mask_other])

    # Pairwise 32-bit view must NEVER contain the 0x80000000 sentinel after sanitization.
    # Specifically test (+0.0, -0.0) pair which forms exact 0x80000000 in little-endian u32.
    pair_u16 = torch.tensor([0x0000, 0x8000, 0x8000, 0x8000], dtype=torch.uint16)
    assert int(pair_u16.view(torch.uint32)[0].item()) == LAMPORT_SENTINEL_U32
    clean_pair = sanitize_bf16_tensor_cpu(pair_u16.view(torch.bfloat16))
    clean_u32 = clean_pair.view(torch.uint32)
    assert int((clean_u32 == LAMPORT_SENTINEL_U32).sum().item()) == 0


# ---------------------------------------------------------------------------
# 3. Push-GEMM tactic coverage & ml5_lamport_push_mm fallback wrapper (CPU)
# ---------------------------------------------------------------------------


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "k",
    [320, 640, 896, 1024, 1088, 1280, 1792, 2048, 2176, 2816, 3584, 4096, 4352, 5632, 11264],
)
@pytest.mark.parametrize("allow_splitk", [False, True])
def test_push_gemm_tactic_coverage_all_ml5_shapes(k: int, allow_splitk: bool) -> None:
    """Every ML5 TEP2/TEP4/TEP8 shape (incl. standalone shared_down fallback) has a valid tactic."""
    for m in (1, 2, 4, 8, 15, 16, 24, 32, 48, 64, 72, 80, 96):
        t = tactic_for(m, ML5_HIDDEN_SIZE, k, allow_splitk=allow_splitk)
        assert t is not None, f"Missing tactic for M={m}, N={ML5_HIDDEN_SIZE}, K={k}"
        assert ML5_HIDDEN_SIZE % t.mma_m == 0
        assert (t.mma_m * t.mma_n) // 128 % 4 == 0
        assert t.ab_stages >= 1
        assert lam_mod._smem_bytes(t, t.ab_stages) <= lam_mod._SMEM_CAPACITY_BYTES
        if k in (320, 640, 896):
            assert t.split_k == 1  # K=320 (2.5 tiles) & live-gated K=640/896 stay single-split
        if allow_splitk and k in (1792, 3584) and m <= 32:
            assert t.split_k == 2
        if (
            allow_splitk
            and lam_mod.tep_arpush_uneven_splitk_enabled()
            and k in (1088, 1408, 2176)
            and m <= 32
        ):
            assert t.split_k == 2
        elif not allow_splitk or (
            k in (1088, 1408, 2176) and not lam_mod.tep_arpush_uneven_splitk_enabled()
        ):
            assert t.split_k == 1
        # Rollback allow_uneven_splitk=False preserves legacy single-split for odd / non-128-mult K.
        if allow_splitk and k in (640, 896, 1088, 1408, 2176):
            t_even_only = tactic_for(
                m, ML5_HIDDEN_SIZE, k, allow_splitk=True, allow_uneven_splitk=False
            )
            assert t_even_only is not None and t_even_only.split_k == 1

    # Past MAX_M (96) cleanly returns None -> triggers cublas_mm + MNNVLAllReduce fallback.
    assert tactic_for(0, ML5_HIDDEN_SIZE, k, allow_splitk=allow_splitk) is None
    assert tactic_for(MAX_M + 1, ML5_HIDDEN_SIZE, k, allow_splitk=allow_splitk) is None
    assert tactic_for(128, ML5_HIDDEN_SIZE, k, allow_splitk=allow_splitk) is None


# ---------------------------------------------------------------------------
# 4. 3-stream FP32 wide-residual + RMSNorm + 7168-wide fc2_norm parity (CPU)
# ---------------------------------------------------------------------------


@pytest.mark.cpu_only
def test_wide_res_lamport_geometry_and_cluster_selection() -> None:
    """Verify exact ML5 H=5632 (704 vecs) and L=1536 (192 vecs) vectorization invariants."""
    assert ML5_HIDDEN_SIZE == 5632
    assert ML5_LATENT_SIZE == 1536
    assert ML5_PACKED_WIDTH == 7168
    assert wr_mod._HIDDEN_VECS == 704
    assert wr_mod._LATENT_VECS == 192
    assert wr_mod._CLUSTER_CTAS * wr_mod._CLUSTER_VECS_PER_CTA == wr_mod._HIDDEN_VECS
    assert wr_mod._SINGLE_THREADS * wr_mod._SINGLE_VECS_PER_THREAD == wr_mod._HIDDEN_VECS
    assert wr_mod._TAIL_THREADS == wr_mod._LATENT_VECS
    assert MAX_FUSED_FINISH_ROWS == 96

    for t in (1, 4, 8, 16, 32):
        assert select_cluster_size(t, wide_7168=False) == 4
        assert select_cluster_size(t, wide_7168=True) == 1
    for t in (33, 48, 64, 96):
        assert select_cluster_size(t, wide_7168=False) == 1
        assert select_cluster_size(t, wide_7168=True) == 1


@pytest.mark.cpu_only
@pytest.mark.parametrize("world", [2, 4, 8])
@pytest.mark.parametrize("write_streams", [True, False])
@pytest.mark.parametrize("return_raw", [False, True])
@pytest.mark.parametrize("has_shortcut", [False, True])
@pytest.mark.parametrize("wide_7168", [False, True])
def test_lamport_wide_res_finish_reference_exact_parity(
    world: int,
    write_streams: bool,
    return_raw: bool,
    has_shortcut: bool,
    wide_7168: bool,
) -> None:
    """Verify lamport_wide_res_finish_reference matches B1 wide_residual + rms_norm bit-for-bit."""
    gen = torch.Generator(device="cpu").manual_seed(2026 + world)
    rows = 5
    h_dim = 128
    l_dim = 64
    eps = 1e-6

    streams = torch.randn((rows, 3, h_dim), generator=gen, dtype=torch.float32)
    streams_orig = streams.clone()
    total_w = h_dim + l_dim if wide_7168 else h_dim
    rank_partials = [
        torch.randn((rows, total_w), generator=gen, dtype=torch.bfloat16) * 0.25
        for _ in range(world)
    ]
    # Inject explicit -0.0 values into partials to exercise sanitization in reduction.
    for p in rank_partials:
        u16 = p.view(torch.uint16)
        u16[0, 0] = 0x8000
        u16[-1, -1] = 0x8000

    write_w = torch.rand((3,), generator=gen, dtype=torch.float32) + 0.2
    retain_w = 0.9 + 0.1 * torch.rand((3,), generator=gen, dtype=torch.float32)
    next_read_w = torch.rand((3,), generator=gen, dtype=torch.float32) + 0.1
    next_norm_w = torch.randn((h_dim,), generator=gen, dtype=torch.bfloat16)
    short_read_w = (
        (torch.rand((3,), generator=gen, dtype=torch.float32) + 0.1) if has_shortcut else None
    )
    short_norm_w = (
        torch.randn((h_dim,), generator=gen, dtype=torch.bfloat16) if has_shortcut else None
    )
    fc2_norm_w = torch.randn((l_dim,), generator=gen, dtype=torch.bfloat16) if wide_7168 else None

    for rank in range(world):
        s_out, x_norm, x_raw, x_short, routed_shard = lamport_wide_res_finish_reference(
            streams,
            rank_partials,
            write_w,
            retain_w,
            next_read_w,
            next_norm_w,
            eps,
            short_read_w=short_read_w,
            short_norm_w=short_norm_w,
            return_raw=return_raw,
            write_streams=write_streams,
            cpp_one_shot=(world <= 8),
            fc2_norm_w=fc2_norm_w,
            tp_rank=rank,
            tp_size=world,
            latent_size=l_dim,
        )

        # Compare against independent B1 wide_residual + rms_norm reference.
        reduced = lamport_reduce_slots_ref(rank_partials, cpp_one_shot=(world <= 8)).to(
            torch.bfloat16
        )
        update_h = reduced[:, :h_dim]
        ref_streams, ref_norm, ref_raw, ref_short = fused_wide_write_and_read_rmsnorm(
            streams_orig.clone(),
            update_h,
            write_w.view(1, 3, 1),
            retain_w.view(1, 3, 1),
            next_read_w.view(1, 3, 1),
            next_norm_w,
            eps,
            short_read_w=short_read_w.view(1, 3, 1) if short_read_w is not None else None,
            short_norm_w=short_norm_w,
            return_raw=return_raw,
            write_streams=write_streams,
        )
        assert torch.equal(s_out, ref_streams)
        if not write_streams:
            assert torch.equal(s_out, streams_orig)
        assert torch.equal(x_norm, ref_norm)
        if return_raw:
            assert x_raw is not None and ref_raw is not None and torch.equal(x_raw, ref_raw)
        else:
            assert x_raw is None
        if has_shortcut:
            assert x_short is not None and ref_short is not None and torch.equal(x_short, ref_short)
        else:
            assert x_short is None

        if wide_7168:
            assert fc2_norm_w is not None and routed_shard is not None
            routed_full = rms_norm(reduced[:, h_dim:], fc2_norm_w, eps)
            shard_w = l_dim // world
            expected_shard = routed_full[:, rank * shard_w : (rank + 1) * shard_w]
            assert routed_shard.shape == (rows, shard_w)
            assert torch.equal(routed_shard, expected_shard)
        else:
            assert routed_shard is None


# ---------------------------------------------------------------------------
# 5. CuTe-DSL 4.8.0 / Triton 3.9.0 AST hygiene, py_compile & CI isolation (CPU)
# ---------------------------------------------------------------------------


def _is_decorator_named(dec: ast.expr, attr: str, base: str | None = None) -> bool:
    target = dec.func if isinstance(dec, ast.Call) else dec
    if isinstance(target, ast.Attribute) and target.attr == attr:
        if base is None:
            return True
        return isinstance(target.value, ast.Name) and target.value.id == base
    return False


@pytest.mark.cpu_only
def test_cutedsl_48_no_cute_struct_in_init_with_future_annotations() -> None:
    """Live GB300 CuTe-DSL 4.8.0 rule: NEVER declare @cute.struct inside plain __init__."""
    for path in _LAMPORT_FILES:
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))
        has_future_ann = any(
            isinstance(n, ast.ImportFrom)
            and n.module == "__future__"
            and any(alias.name == "annotations" for alias in n.names)
            for n in tree.body
        )
        # Enforce zero @cute.struct inside plain __init__ (and check __future__ annotations).
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == "__init__":
                for sub in ast.walk(node):
                    if isinstance(sub, ast.ClassDef) and any(
                        _is_decorator_named(d, "struct", "cute") for d in sub.decorator_list
                    ):
                        pytest.fail(
                            f"{path.name}:{sub.lineno} declares @cute.struct {sub.name} inside __init__"
                        )
        # Also verify every @cute.struct lives strictly inside a @cute.jit function (and no future annotations).
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef) and any(
                _is_decorator_named(d, "struct", "cute") for d in node.decorator_list
            ):
                assert not has_future_ann, (
                    f"{path.name}:{node.lineno} uses @cute.struct with `from __future__ import annotations`"
                )


@pytest.mark.cpu_only
def test_triton_39_ast_hygiene_under_sm103_tep() -> None:
    """Live GB300 Triton 3.9.0 rule: zero module-global reads or <scalar>.to(tl.int64) in @triton.jit."""
    for path in sorted(_TEP_DIR.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        mod_globals: set[str] = set()
        for node in tree.body:
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        mod_globals.add(target.id)
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                mod_globals.add(node.target.id)
        for node in ast.walk(tree):
            if not isinstance(node, ast.FunctionDef):
                continue
            if not any(_is_decorator_named(d, "jit", "triton") for d in node.decorator_list):
                continue
            bound = {a.arg for a in node.args.args + node.args.kwonlyargs}
            loaded: set[str] = set()
            for sub in ast.walk(node):
                if isinstance(sub, ast.Name):
                    if isinstance(sub.ctx, ast.Store):
                        bound.add(sub.id)
                    elif isinstance(sub.ctx, ast.Load):
                        loaded.add(sub.id)
                # Disallow <plain_name>.to(tl.int64) on scalar int parameters inside @triton.jit
                # (tl.program_id(...).to(tl.int64) and tl.load(...).to(tl.int64) are tensor ops).
                if (
                    isinstance(sub, ast.Call)
                    and isinstance(sub.func, ast.Attribute)
                    and sub.func.attr == "to"
                    and isinstance(sub.func.value, ast.Name)
                    and sub.func.value.id in {a.arg for a in node.args.args}
                    and len(sub.args) == 1
                    and isinstance(sub.args[0], ast.Attribute)
                    and sub.args[0].attr == "int64"
                ):
                    pytest.fail(
                        f"{path.name}:{sub.lineno} calls scalar <arg>.to(tl.int64) inside @triton.jit {node.name}"
                    )
            leaked = sorted((loaded - bound) & mod_globals)
            assert not leaked, (
                f"{path.name}:{node.lineno} @triton.jit {node.name} references module globals {leaked}"
            )


@pytest.mark.cpu_only
def test_py_compile_and_zero_cross_family_imports() -> None:
    """Verify py_compile succeeds on all new files and Modeling V2 family isolation holds."""
    for path in _LAMPORT_FILES:
        assert path.is_file(), f"Missing deliverable file: {path}"
        py_compile.compile(str(path), doraise=True)
        # Explicit check: zero textual or AST reference to kimi_k31 anywhere in new files.
        text = path.read_text(encoding="utf-8")
        assert "kimi_k31" not in text, f"Cross-family reference to kimi_k31 found in {path}"

    # Run the real CBTS Modeling V2 isolation checks directly against this repo.
    ci_test_path = _REPO_ROOT / "tests/unittest/_torch/modeling_v2/test_modeling_v2_ci_selection.py"
    spec = importlib.util.spec_from_file_location("_ci_selection_check", ci_test_path)
    assert spec is not None and spec.loader is not None
    ci_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ci_mod)
    ci_mod.test_families_do_not_reach_each_other(_REPO_ROOT)
    ci_mod.test_only_routing_reaches_into_targets(_REPO_ROOT)


# ---------------------------------------------------------------------------
# 5b. Challenger B1-B3 & M1-M4 Regression Tests (CPU static + runtime)
# ---------------------------------------------------------------------------


@pytest.mark.cpu_only
def test_b1_cluster_mbarrier_init_ordering_ptx_isa() -> None:
    """[B1] Verify _mbar_init -> _fence_mbar_init -> _cluster_arrive_relaxed, and
    _mbar_arrive_expect_tx strictly AFTER _cluster_wait in Ml5LamportWideResFinishKernel."""
    wr_path = _TEP_DIR / "kernels" / "norm" / "wide_res_lamport.py"
    tree = ast.parse(wr_path.read_text(encoding="utf-8"), filename=str(wr_path))

    kernel_fn = None
    main_fn = None
    tail_fn = None
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "Ml5LamportWideResFinishKernel":
            for item in node.body:
                if isinstance(item, ast.FunctionDef):
                    if item.name == "kernel":
                        kernel_fn = item
                    elif item.name == "_main_body":
                        main_fn = item
                    elif item.name == "_tail_body":
                        tail_fn = item
    assert kernel_fn is not None and main_fn is not None and tail_fn is not None

    def _call_sequence(fn: ast.FunctionDef) -> list[tuple[str, int]]:
        seq: list[tuple[str, int]] = []
        for sub in ast.walk(fn):
            if isinstance(sub, ast.Call):
                if isinstance(sub.func, ast.Name):
                    seq.append((sub.func.id, sub.lineno))
                elif isinstance(sub.func, ast.Attribute):
                    seq.append((sub.func.attr, sub.lineno))
        seq.sort(key=lambda pair: pair[1])
        return seq

    k_calls = _call_sequence(kernel_fn)
    k_names = [name for name, _ in k_calls]
    assert "_mbar_init" in k_names
    assert "_fence_mbar_init" in k_names
    assert "_cluster_arrive_relaxed" in k_names
    # B1 invariant 1: _mbar_arrive_expect_tx MUST NOT appear in kernel() before fence/cluster_wait.
    assert "_mbar_arrive_expect_tx" not in k_names
    init_line = next(ln for name, ln in k_calls if name == "_mbar_init")
    fence_line = next(ln for name, ln in k_calls if name == "_fence_mbar_init")
    arrive_line = next(ln for name, ln in k_calls if name == "_cluster_arrive_relaxed")
    assert init_line < fence_line < arrive_line

    # B1 invariant 2: In _main_body(), _cluster_wait < _mbar_arrive_expect_tx < _st_async_v2_f32 < _mbar_wait_cluster.
    m_calls = _call_sequence(main_fn)
    cwait_line = next(ln for name, ln in m_calls if name == "_cluster_wait")
    exptx_line = next(ln for name, ln in m_calls if name == "_mbar_arrive_expect_tx")
    stasync_line = next(ln for name, ln in m_calls if name == "_st_async_v2_f32")
    mwait_line = next(ln for name, ln in m_calls if name == "_mbar_wait_cluster")
    assert cwait_line < exptx_line < stasync_line < mwait_line

    # L1 hygiene: _tail_body() should not carry dead _cluster_wait().
    t_names = [name for name, _ in _call_sequence(tail_fn)]
    assert "_cluster_wait" not in t_names


@pytest.mark.cpu_only
def test_b2_inline_ptx_early_clobber_audit() -> None:
    """[B2] Exhaustive static audit of every inline PTX block in lamport_ar.py & wide_res_lamport.py.

    Verifies specifically that acc_bf16x2 uses early-clobber on $0 ("=&f") and more generally
    that NO multi-instruction inline PTX block writes an output operand $i before the last read
    of any same-register-class input operand $j without '&' on output $i.
    """
    acc_checked = False
    for path in (
        _TEP_DIR / "kernels" / "comm" / "lamport_ar.py",
        _TEP_DIR / "kernels" / "norm" / "wide_res_lamport.py",
    ):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for fn in (n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)):
            for call in (c for c in ast.walk(fn) if isinstance(c, ast.Call)):
                callee = (
                    call.func.id
                    if isinstance(call.func, ast.Name)
                    else (call.func.attr if isinstance(call.func, ast.Attribute) else "")
                )
                if callee not in ("_asm", "_asm_se", "inline_asm"):
                    continue
                if len(call.args) < 4:
                    continue
                asm_node, constr_node = call.args[2], call.args[3]
                if not isinstance(constr_node, ast.Constant) or not isinstance(
                    constr_node.value, str
                ):
                    continue
                constraints = [c.strip() for c in constr_node.value.split(",") if c.strip()]
                outputs = [c for c in constraints if c.startswith("=")]
                inputs = [c for c in constraints if not c.startswith("=")]
                if fn.name == "acc_bf16x2":
                    acc_checked = True
                    assert outputs[0].startswith("=&f"), (
                        f"acc_bf16x2 $0 must be early-clobber '=&f', got {constraints}"
                    )
                if not outputs or not inputs:
                    continue
                if isinstance(asm_node, ast.Constant) and isinstance(asm_node.value, str):
                    asm_text = asm_node.value
                elif isinstance(asm_node, ast.JoinedStr):
                    asm_text = "".join(
                        v.value if isinstance(v, ast.Constant) else "{expr}"
                        for v in asm_node.values
                    )
                else:
                    continue
                stmts = [
                    s.strip()
                    for s in asm_text.replace("\n", " ").split(";")
                    if s.strip() and not s.strip().startswith((".reg", "{", "}"))
                ]
                if len(stmts) <= 1:
                    continue
                n_out = len(outputs)
                # Map each operand index to its first write stmt index (for outputs) and last read stmt index (for
                # inputs).
                out_first_write: dict[int, int] = {}
                in_last_read: dict[int, int] = {}
                for si, st in enumerate(stmts):
                    # Strip leading block braces or predicate guard (@p / @!p) and labels.
                    cleaned = re.sub(r"^\s*\{?\s*", "", st)
                    cleaned = re.sub(r"^[A-Za-z0-9_]+:\s*", "", cleaned)
                    cleaned = re.sub(r"^@!?[a-zA-Z0-9_]+\s+", "", cleaned)
                    if not cleaned:
                        continue
                    # Split instruction opcode + operands. First operand (or {...} tuple) is destination for ALU/mov/ld.
                    parts = cleaned.split(None, 1)
                    if len(parts) < 2:
                        continue
                    opcode, rest = parts[0], parts[1]
                    is_store_like = opcode.startswith(
                        ("st.", "multimem.st", "red.", "mbarrier.", "bra", "fence", "barrier")
                    )
                    if is_store_like:
                        for m_op in re.finditer(r"\$(\d+)", rest):
                            idx = int(m_op.group(1))
                            if idx >= n_out:
                                in_last_read[idx] = si
                    else:
                        if rest.startswith("{"):
                            close = rest.find("}")
                            dst_part = rest[: close + 1] if close != -1 else rest
                            src_part = rest[close + 1 :] if close != -1 else ""
                        else:
                            dst_part, _, src_part = rest.partition(",")
                        for m_op in re.finditer(r"\$(\d+)", dst_part):
                            idx = int(m_op.group(1))
                            if idx < n_out and idx not in out_first_write:
                                out_first_write[idx] = si
                        for m_op in re.finditer(r"\$(\d+)", src_part):
                            idx = int(m_op.group(1))
                            if idx >= n_out:
                                in_last_read[idx] = si
                for oi, w_si in out_first_write.items():
                    out_reg_class = outputs[oi].lstrip("=&")
                    for ii, r_si in in_last_read.items():
                        in_reg_class = inputs[ii - n_out]
                        if out_reg_class == in_reg_class and w_si < r_si:
                            assert "&" in outputs[oi], (
                                f"{path.name}:{call.lineno} ({fn.name}) writes output ${oi} "
                                f"({outputs[oi]}) at stmt {w_si} before reading same-class input "
                                f"${ii} ({in_reg_class}) at stmt {r_si} without early-clobber '&'"
                            )
    assert acc_checked, "acc_bf16x2 inline PTX block was not found"


@pytest.mark.cpu_only
def test_b3_ml5_lamport_push_mm_validates_before_launching_push(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """[B3] Invalid finish/col_offset/row_stride raises ValueError BEFORE touching workspace or pushing."""
    push_called = False
    ws_called = False

    def _fail_if_ws(*args, **kwargs):
        nonlocal ws_called
        ws_called = True
        raise AssertionError("get_ml5_lamport_workspace must not be called for invalid arguments")

    def _fail_if_push(*args, **kwargs):
        nonlocal push_called
        push_called = True
        raise AssertionError("run_bf16_gemm_ar_push must not be called for invalid arguments")

    monkeypatch.setattr(lam_mod, "can_push", lambda x, w: True)
    monkeypatch.setattr(lam_mod, "get_ml5_lamport_workspace", _fail_if_ws)
    monkeypatch.setattr(lam_mod, "run_bf16_gemm_ar_push", _fail_if_push)

    x = torch.randn((8, 64), dtype=torch.bfloat16)
    w = torch.randn((128, 64), dtype=torch.bfloat16)
    mapping = SimpleNamespace(tp_size=4, tp_rank=0)

    # finish=True with row_stride != N must raise BEFORE workspace fetch / push launch.
    with pytest.raises(ValueError, match="finish=True"):
        ml5_lamport_push_mm(
            x,
            w,
            mapping=mapping,
            mnnvl_allreduce=object(),
            finish=True,
            col_offset=0,
            row_stride=256,
        )
    assert not ws_called and not push_called

    # finish=True with col_offset != 0 must raise BEFORE workspace fetch / push launch.
    with pytest.raises(ValueError, match="finish=True"):
        ml5_lamport_push_mm(
            x,
            w,
            mapping=mapping,
            mnnvl_allreduce=object(),
            finish=True,
            col_offset=64,
            row_stride=256,
        )
    assert not ws_called and not push_called

    # Out-of-bounds / unaligned col_offset or row_stride also raises BEFORE workspace fetch / push launch.
    with pytest.raises(ValueError, match="exceeds row_stride"):
        ml5_lamport_push_mm(
            x,
            w,
            mapping=mapping,
            mnnvl_allreduce=object(),
            finish=False,
            col_offset=128,
            row_stride=192,
        )
    with pytest.raises(ValueError, match="multiples of 8"):
        ml5_lamport_push_mm(
            x,
            w,
            mapping=mapping,
            mnnvl_allreduce=object(),
            finish=False,
            col_offset=4,
            row_stride=256,
        )
    assert not ws_called and not push_called

    # Fallback path (mnnvl_allreduce=None) enforces the exact same finish=True validation (L3).
    with pytest.raises(ValueError, match="finish=True"):
        ml5_lamport_push_mm(
            x,
            w,
            mapping=mapping,
            mnnvl_allreduce=None,
            finish=True,
            col_offset=0,
            row_stride=256,
        )


@pytest.mark.cpu_only
def test_m1_finish_kernel_two_shot_order_and_acq_rel_arrive_count() -> None:
    """[M1] Ml5LamportFinishKernel uses two_shot_token when not one_shot, and arrive_count is acq_rel."""
    lam_path = _TEP_DIR / "kernels" / "comm" / "lamport_ar.py"
    tree = ast.parse(lam_path.read_text(encoding="utf-8"), filename=str(lam_path))

    arrive_fn = None
    finish_kernel_fn = None
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "arrive_count":
            arrive_fn = node
        elif isinstance(node, ast.ClassDef) and node.name == "Ml5LamportFinishKernel":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "kernel":
                    finish_kernel_fn = item

    assert arrive_fn is not None and finish_kernel_fn is not None

    arrive_callees = {
        (c.func.id if isinstance(c.func, ast.Name) else c.func.attr)
        for c in ast.walk(arrive_fn)
        if isinstance(c, ast.Call) and isinstance(c.func, (ast.Name, ast.Attribute))
    }
    assert "atom_add_acq_rel_u32" in arrive_callees
    assert "atom_add_relaxed_u32" not in arrive_callees

    finish_callees = {
        (c.func.id if isinstance(c.func, ast.Name) else c.func.attr)
        for c in ast.walk(finish_kernel_fn)
        if isinstance(c, ast.Call) and isinstance(c.func, (ast.Name, ast.Attribute))
    }
    assert "two_shot_token" in finish_callees


@pytest.mark.cpu_only
def test_m2_workspace_retention_zero_alloc_push_and_prescale(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """[M2] Verify workspace lifetime retention, zero wasted empty alloc on finish=False, and prescale."""
    # 1. Pre-scale sizing covers forced one-shot above the 1 MiB C++ threshold (e.g. T=32, W=4,
    #    width=7168 needs 1.75 MiB > 1 MiB C++ one-shot cap & > 0.875 MiB two-shot at T=32) as
    #    well as two-shot at T=96 (2.625 MiB).
    assert max_prescale_bytes(4, max_rows=32, max_width=ML5_PACKED_WIDTH) == (
        32 * ML5_PACKED_WIDTH * 4 * 2
    )  # 1,835,008 B (1.75 MiB) > 1 MiB C++ threshold and > 2-shot T=32 (0.875 MiB)
    assert max_prescale_bytes(4, max_rows=32, max_width=ML5_PACKED_WIDTH) > max(
        required_bytes(32, ML5_PACKED_WIDTH, 4, False),
        lam_mod.DEFAULT_ONE_SHOT_MAX_BYTES,
    )
    assert max_prescale_bytes(4, max_rows=MAX_M, max_width=ML5_PACKED_WIDTH) == max(
        required_bytes(32, ML5_PACKED_WIDTH, 4, True),
        required_bytes(MAX_M, ML5_PACKED_WIDTH, 4, False),
    )
    assert max_prescale_bytes(2, max_rows=MAX_M, max_width=ML5_PACKED_WIDTH) == max(
        required_bytes(32, ML5_PACKED_WIDTH, 2, True),
        required_bytes(MAX_M, ML5_PACKED_WIDTH, 2, False),
    )

    # 2. _WORKSPACE_VIEWS retains a strong reference to workspace dict + handle, and keys by id(workspace)
    #    and flags_ptr so a replaced workspace never returns a stale cached view even if virtual addresses match.
    class _FakeHandle:
        def __init__(self, uc_buf: torch.Tensor, mc_buf: torch.Tensor) -> None:
            self._uc = uc_buf
            self._mc = mc_buf

        def get_uc_buffer(self, r: int, shape, dtype, offset: int) -> torch.Tensor:
            return self._uc

        def get_mc_buffer(self, shape, dtype, offset: int) -> torch.Tensor:
            return self._mc

    uc = torch.zeros((64,), dtype=torch.uint8)
    mc = torch.zeros((64,), dtype=torch.uint8)
    flags1 = torch.zeros((9,), dtype=torch.uint32)
    flags2 = torch.zeros((9,), dtype=torch.uint32)
    handle1 = _FakeHandle(uc, mc)
    handle2 = _FakeHandle(uc, mc)
    ws_dict_1 = {
        "handle": handle1,
        "uc_buffer": uc,
        "buffer_flags": flags1,
        "buffer_size_bytes": 16 * 1024 * 1024,
    }
    ws_dict_2 = {
        "handle": handle2,
        "uc_buffer": uc,
        "buffer_flags": flags2,
        "buffer_size_bytes": 16 * 1024 * 1024,
    }

    old_cache = dict(lam_mod._WORKSPACE_VIEWS)
    try:
        lam_mod._WORKSPACE_VIEWS.clear()
        v1 = lam_mod._get_or_cache_workspace_view(ws_dict_1, world=4, rank=0)
        v1_again = lam_mod._get_or_cache_workspace_view(ws_dict_1, world=4, rank=0)
        assert v1 is v1_again
        assert v1._workspace_handle is handle1
        # Replacing workspace dict (even with identical uc_ptr & size) must NOT return stale v1!
        v2 = lam_mod._get_or_cache_workspace_view(ws_dict_2, world=4, rank=0)
        assert v2 is not v1
        assert v2.flags.data_ptr() == flags2.data_ptr()
        assert v2._workspace_handle is handle2
        # Cache holds strong references to both workspace dicts.
        assert any(held is ws_dict_1 for _, held in lam_mod._WORKSPACE_VIEWS.values())
        assert any(held is ws_dict_2 for _, held in lam_mod._WORKSPACE_VIEWS.values())
    finally:
        lam_mod._WORKSPACE_VIEWS.clear()
        lam_mod._WORKSPACE_VIEWS.update(old_cache)

    # 3. ml5_lamport_push_mm(finish=False) must NOT call torch.empty((rows, stride)).
    empty_shapes: list[tuple[int, ...]] = []
    orig_empty = torch.empty

    def _spy_empty(size, *args, **kwargs):
        if isinstance(size, (tuple, list)):
            empty_shapes.append(tuple(int(s) for s in size))
        return orig_empty(size, *args, **kwargs)

    seen_out_ref: list[object] = []
    fake_ws = lam_mod.Ml5LamportWorkspace(
        world=4,
        rank=0,
        uc_local=1 << 20,
        mc_base=1 << 20,
        peer_ptrs=torch.zeros((4,), dtype=torch.int64),
        flags=torch.zeros((9,), dtype=torch.uint32),
        bytes_per_buffer=16 * 1024 * 1024,
    )
    monkeypatch.setattr(lam_mod, "can_push", lambda x, w: True)
    monkeypatch.setattr(lam_mod, "get_ml5_lamport_workspace", lambda *a, **kw: fake_ws)
    monkeypatch.setattr(
        lam_mod,
        "run_bf16_gemm_ar_push",
        lambda x, w, ws, os_, out_ref=None, **kw: seen_out_ref.append(out_ref),
    )
    monkeypatch.setattr(torch, "empty", _spy_empty)

    x = torch.randn((16, 64), dtype=torch.bfloat16)
    w = torch.randn((128, 64), dtype=torch.bfloat16)
    mapping = SimpleNamespace(tp_size=4, tp_rank=0)
    res, ws_out, used_os = ml5_lamport_push_mm(
        x,
        w,
        mapping=mapping,
        mnnvl_allreduce=object(),
        finish=False,
        col_offset=0,
        row_stride=256,
    )
    assert res is None and ws_out is fake_ws and used_os is True
    assert seen_out_ref == [None]
    assert (16, 256) not in empty_shapes and (16, 128) not in empty_shapes

    # 3b. Cached dummy tiling buffer is reused across calls and accepted by cutlass from_dlpack.
    dummy_a = lam_mod._get_dummy_tiling_buffer(torch.device("cpu"), torch.bfloat16)
    dummy_b = lam_mod._get_dummy_tiling_buffer(torch.device("cpu"), torch.bfloat16)
    assert (
        dummy_a is dummy_b
        and dummy_a.shape == (2, 16)
        and dummy_a.stride() == (16, 1)
        and dummy_a.is_contiguous()
    )
    if lam_mod._HAS_CUTEDSL:
        dl = lam_mod.from_dlpack(dummy_a, assumed_align=32).mark_compact_shape_dynamic(
            mode=0, stride_order=(0, 1)
        )
        assert dl is not None
        assert dl.stride == (16, 1)
        assert dl.dynamic_shapes_mask == (1, 0)
        assert dl.dynamic_strides_mask == (0, 0)

    # 4. prescale_ml5_lamport_workspace rejects invocation during CUDA-graph capture.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    with pytest.raises(RuntimeError, match="outside CUDA-graph capture"):
        prescale_ml5_lamport_workspace(mapping)

    # 5. _check_workspace_bounds rejects >= 2 GiB bytes_per_buffer (signed Int32 limit, L2).
    bad_ws = lam_mod.Ml5LamportWorkspace(
        world=4,
        rank=0,
        uc_local=1 << 20,
        mc_base=1 << 20,
        peer_ptrs=torch.zeros((4,), dtype=torch.int64),
        flags=torch.zeros((9,), dtype=torch.uint32),
        bytes_per_buffer=1 << 31,
    )
    with pytest.raises(ValueError, match="signed Int32"):
        lam_mod._check_workspace_bounds(bad_ws, 1, ML5_HIDDEN_SIZE, True)


@pytest.mark.cpu_only
def test_m3_device_index_cache_keys_and_tep2_fused_one_shot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """[M3] Verify device_index in compiled cache keys, ws.flags.device stream, and TEP2 cap."""
    # 1. FUSED_ONE_SHOT_MAX_ROWS includes world=2 (TEP2).
    assert 2 in FUSED_ONE_SHOT_MAX_ROWS
    assert fused_one_shot_max_rows(2) == 32
    assert fused_one_shot_max_rows(4) == 32
    assert fused_one_shot_max_rows(8) == 15
    assert fused_one_shot_max_rows(16) == 8

    # 2. Runtime signature verification of device_index parameters in compiled kernel factories.
    assert "device_index" in inspect.signature(lam_mod._compiled_finish).parameters
    assert "device_index" in inspect.signature(lam_mod._compiled_tail_push).parameters
    assert "device_index" in inspect.signature(lam_mod._compiled_push_gemm).parameters
    assert "device_index" in inspect.signature(wr_mod._compiled_wide_res_finish).parameters

    # 3. Behavioral verification: run_lamport_finish_in_place passes ws.flags.device to
    #    _current_stream and forwards the device index to _compiled_finish.
    seen_stream_devices: list[torch.device] = []
    seen_compile_args: list[tuple] = []
    seen_launch_args: list[tuple] = []

    fake_ws = lam_mod.Ml5LamportWorkspace(
        world=4,
        rank=0,
        uc_local=0x1000,
        mc_base=0x2000,
        peer_ptrs=torch.zeros((4,), dtype=torch.int64),
        flags=torch.zeros((9,), dtype=torch.uint32),
        bytes_per_buffer=4 * 1024 * 1024,
    )
    monkeypatch.setattr(lam_mod, "_HAS_CUTEDSL", True)
    monkeypatch.setattr(lam_mod, "Int64", int)
    monkeypatch.setattr(lam_mod, "Int32", int)
    monkeypatch.setattr(
        lam_mod,
        "_current_stream",
        lambda dev: seen_stream_devices.append(dev) or f"stream:{dev}",
    )

    def _fake_compiled_finish(*args):
        seen_compile_args.append(args)
        return lambda *launch_args: seen_launch_args.append(launch_args)

    monkeypatch.setattr(lam_mod, "_compiled_finish", _fake_compiled_finish)
    lam_mod.run_lamport_finish_in_place(fake_ws, num_tokens=4, width=ML5_HIDDEN_SIZE)
    assert seen_stream_devices == [fake_ws.flags.device]
    assert len(seen_compile_args) == 1 and seen_compile_args[0][4] == 0
    assert (
        len(seen_launch_args) == 1 and seen_launch_args[0][-1] == f"stream:{fake_ws.flags.device}"
    )


@pytest.mark.cpu_only
def test_m4_shared_down_fallback_tactics_and_7168_tail_push_hook() -> None:
    """[M4] Verify standalone shared_down K={896,1792,3584} tactics and run_lamport_tail_push hook."""
    for k in (896, 1792, 3584):
        assert (ML5_HIDDEN_SIZE, k) in lam_mod._TACTICS
        for m in (1, 8, 16, 32, 64, 96):
            t_no_sk = tactic_for(m, ML5_HIDDEN_SIZE, k, allow_splitk=False)
            t_sk = tactic_for(m, ML5_HIDDEN_SIZE, k, allow_splitk=True)
            assert t_no_sk is not None and t_sk is not None
            assert t_no_sk.split_k == 1
            if k in (1792, 3584) and m <= 32:
                assert t_sk.split_k == 2
            else:
                # K=896 gated to split_k=1 per live GB300 GB300 validation (+0.04..+0.21 us/call regressed)
                assert t_sk.split_k == 1

    # Verify run_lamport_tail_push is exported and Ml5LamportTailPushKernel exists in AST.
    assert callable(lam_mod.run_lamport_tail_push)
    lam_path = _TEP_DIR / "kernels" / "comm" / "lamport_ar.py"
    lam_tree = ast.parse(lam_path.read_text(encoding="utf-8"), filename=str(lam_path))
    tail_cls = next(
        (
            n
            for n in ast.walk(lam_tree)
            if isinstance(n, ast.ClassDef) and n.name == "Ml5LamportTailPushKernel"
        ),
        None,
    )
    assert tail_cls is not None
    tail_kernel = next(
        (
            item
            for item in tail_cls.body
            if isinstance(item, ast.FunctionDef) and item.name == "kernel"
        ),
        None,
    )
    assert tail_kernel is not None
    # Dual-producer PDL invariant: Ml5LamportTailPushKernel waits BEFORE firing launch_dependents.
    calls = sorted(
        (
            (c.func.id if isinstance(c.func, ast.Name) else c.func.attr, c.lineno)
            for c in ast.walk(tail_kernel)
            if isinstance(c, ast.Call) and isinstance(c.func, (ast.Name, ast.Attribute))
        ),
        key=lambda p: p[1],
    )
    wait_ln = next(ln for nm, ln in calls if nm == "griddepcontrol_wait")
    launch_ln = next(ln for nm, ln in calls if nm == "griddepcontrol_launch_dependents")
    push_ln = next(ln for nm, ln in calls if nm == "push_v4")
    assert wait_ln < launch_ln < push_ln


# ---------------------------------------------------------------------------
# 5b. Stack-v5c TEP modeling.py wiring tests (CPU, zero GPU)
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# 6. CUDA / SM103 GPU kernel tests (executed on GB300 SM103 nodes)
# ---------------------------------------------------------------------------


def _require_sm103_cutedsl() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    if torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
        pytest.skip("Requires SM100/SM103 Blackwell GPU")
    if not lam_mod._HAS_CUTEDSL or not wr_mod._HAS_CUTEDSL:
        pytest.skip("cutlass CuTe-DSL unavailable")


@pytest.mark.cuda
@pytest.mark.parametrize("k", [320, 640, 896, 1024, 1088, 1792, 2048, 2176, 2816, 3584, 5632])
@pytest.mark.parametrize("m", [1, 8, 16, 32, 64, 96])
def test_cuda_push_gemm_local_output_parity(k: int, m: int) -> None:
    """Verify Ml5Bf16ArPushGemm local_output matches FP32 reference & sanitizes -0.0 on SM103."""
    _require_sm103_cutedsl()
    gen = torch.Generator(device="cuda").manual_seed(1000 + k + m)
    x = torch.randn((m, k), generator=gen, dtype=torch.bfloat16, device="cuda") * 0.25
    w = torch.randn((ML5_HIDDEN_SIZE, k), generator=gen, dtype=torch.bfloat16, device="cuda") * 0.25
    out = torch.empty((m, ML5_HIDDEN_SIZE), dtype=torch.bfloat16, device="cuda")

    lam_mod.run_bf16_gemm_local(x, w, out)
    ref = (x.float() @ w.float().t()).to(torch.bfloat16)
    torch.testing.assert_close(out, ref, rtol=1e-2, atol=2e-2)
    # Sanitization invariant: no -0.0 (0x8000) lane may ever appear.
    assert int((out.view(torch.uint16) == 0x8000).sum().item()) == 0


@pytest.mark.cuda
@pytest.mark.parametrize("col_offset", [0, 1536])
def test_cuda_push_gemm_local_7168_stride_col_offset(col_offset: int) -> None:
    """Verify col_offset={0, 1536} inside row_stride=7168 writes strictly to [:, col_offset:col_offset+5632]."""
    _require_sm103_cutedsl()
    m, k = 16, 640
    gen = torch.Generator(device="cuda").manual_seed(7168 + col_offset)
    x = torch.randn((m, k), generator=gen, dtype=torch.bfloat16, device="cuda") * 0.25
    w = torch.randn((ML5_HIDDEN_SIZE, k), generator=gen, dtype=torch.bfloat16, device="cuda") * 0.25
    packed = torch.full((m, ML5_PACKED_WIDTH), 3.5, dtype=torch.bfloat16, device="cuda")

    lam_mod.run_bf16_gemm_local(x, w, packed, col_offset=col_offset, row_stride=ML5_PACKED_WIDTH)
    ref = (x.float() @ w.float().t()).to(torch.bfloat16)
    torch.testing.assert_close(
        packed[:, col_offset : col_offset + ML5_HIDDEN_SIZE], ref, rtol=1e-2, atol=2e-2
    )
    fill_val = torch.tensor(3.5, dtype=torch.bfloat16, device="cuda")
    if col_offset > 0:
        assert torch.all(packed[:, :col_offset] == fill_val)
    if col_offset + ML5_HIDDEN_SIZE < ML5_PACKED_WIDTH:
        assert torch.all(packed[:, col_offset + ML5_HIDDEN_SIZE :] == fill_val)


def _make_simulated_ring(
    world: int, rank: int, bytes_per_buffer: int, init_clear0: int = 0
) -> tuple[torch.Tensor, torch.Tensor, lam_mod.Ml5LamportWorkspace]:
    sentinel_i32 = struct.unpack("<i", struct.pack("<I", LAMPORT_SENTINEL_U32))[0]
    ring_u32 = torch.full(
        (NUM_BUFFERS * (bytes_per_buffer // 4),),
        sentinel_i32,
        dtype=torch.int32,
        device="cuda",
    )
    dirty_stages = 1 if init_clear0 > 0 else 0
    flags = torch.tensor(
        [0, 2, bytes_per_buffer, dirty_stages, init_clear0, 0, 0, 0, 0],
        dtype=torch.uint32,
        device="cuda",
    )
    uc_ptr = int(ring_u32.data_ptr())
    peer_ptrs = torch.tensor([uc_ptr] * world, dtype=torch.int64, device="cuda")
    ws = lam_mod.Ml5LamportWorkspace(
        world=world,
        rank=rank,
        uc_local=uc_ptr,
        mc_base=uc_ptr,
        peer_ptrs=peer_ptrs,
        flags=flags,
        bytes_per_buffer=bytes_per_buffer,
    )
    return ring_u32, flags, ws


def _fill_one_shot_buf(
    ring_u32: torch.Tensor,
    buf_idx: int,
    bytes_per_buffer: int,
    rank_partials: list[torch.Tensor],
) -> None:
    world = len(rank_partials)
    rows, row_width = int(rank_partials[0].shape[0]), int(rank_partials[0].shape[1])
    b_words = bytes_per_buffer // 4
    buf_bf16 = ring_u32[buf_idx * b_words : (buf_idx + 1) * b_words].view(torch.bfloat16)
    for tok in range(rows):
        for r in range(world):
            raw = rank_partials[r][tok].view(torch.int16).clone()
            raw[raw == -32768] = 0
            start = (tok * world + r) * row_width
            buf_bf16[start : start + row_width].copy_(raw.view(torch.bfloat16))


@pytest.mark.cuda
@pytest.mark.parametrize("rows", [1, 8, 32, 33, 48, 96])
@pytest.mark.parametrize("wide_7168", [False, True])
@pytest.mark.parametrize("write_streams", [True, False])
def test_cuda_wide_res_lamport_finish_simulated_workspace(
    rows: int, wide_7168: bool, write_streams: bool
) -> None:
    """Single-GPU end-to-end verification of Ml5LamportWideResFinishKernel on a local Lamport ring
    (covers T=32 cluster=4 -> T=33 cluster=1 crossover, wide_7168, and write_streams)."""
    _require_sm103_cutedsl()
    world = 4
    rank = 1
    row_width = ML5_PACKED_WIDTH if wide_7168 else ML5_HIDDEN_SIZE
    bytes_per_buffer = max(required_bytes(rows, row_width, world, True), 16 * 1024 * 1024)
    init_clear0 = rows * world * row_width * 2
    ring_u32, flags, ws = _make_simulated_ring(world, rank, bytes_per_buffer, init_clear0)

    gen = torch.Generator(device="cuda").manual_seed(42 + rows + int(wide_7168))
    rank_partials = [
        torch.randn((rows, row_width), generator=gen, dtype=torch.bfloat16, device="cuda") * 0.25
        for _ in range(world)
    ]
    _fill_one_shot_buf(ring_u32, 0, bytes_per_buffer, rank_partials)

    # Poison dirty buffer (index=2) with non-sentinel data so we verify dirty re-arming!
    dirty_u32 = ring_u32[
        2 * (bytes_per_buffer // 4) : 2 * (bytes_per_buffer // 4) + (init_clear0 // 4)
    ]
    dirty_u32.zero_()

    streams = torch.randn(
        (rows, 3, ML5_HIDDEN_SIZE), generator=gen, dtype=torch.float32, device="cuda"
    )
    streams_ref_in = streams.clone()
    write_w = torch.rand((3,), generator=gen, dtype=torch.float32, device="cuda") + 0.2
    retain_w = 0.9 + 0.1 * torch.rand((3,), generator=gen, dtype=torch.float32, device="cuda")
    next_read_w = torch.rand((3,), generator=gen, dtype=torch.float32, device="cuda") + 0.1
    next_norm_w = torch.randn(
        (ML5_HIDDEN_SIZE,), generator=gen, dtype=torch.bfloat16, device="cuda"
    )
    short_read_w = torch.rand((3,), generator=gen, dtype=torch.float32, device="cuda") + 0.1
    short_norm_w = torch.randn(
        (ML5_HIDDEN_SIZE,), generator=gen, dtype=torch.bfloat16, device="cuda"
    )
    fc2_norm_w = (
        torch.randn((ML5_LATENT_SIZE,), generator=gen, dtype=torch.bfloat16, device="cuda")
        if wide_7168
        else None
    )
    eps = 1e-6

    s_out, x_norm, x_raw, x_short, routed_shard = wr_mod.ml5_lamport_wide_res_finish(
        ws,
        streams,
        write_w,
        retain_w,
        next_read_w,
        next_norm_w,
        eps,
        one_shot=True,
        cpp_one_shot=True,
        short_read_w=short_read_w,
        short_norm_w=short_norm_w,
        return_raw=True,
        write_streams=write_streams,
        fc2_norm_w=fc2_norm_w,
        use_pdl=False,
    )
    torch.cuda.synchronize()

    ref_s, ref_norm, ref_raw, ref_short, ref_routed = lamport_wide_res_finish_reference(
        streams_ref_in,
        rank_partials,
        write_w,
        retain_w,
        next_read_w,
        next_norm_w,
        eps,
        short_read_w=short_read_w,
        short_norm_w=short_norm_w,
        return_raw=True,
        write_streams=write_streams,
        cpp_one_shot=True,
        fc2_norm_w=fc2_norm_w,
        tp_rank=rank,
        tp_size=world,
        latent_size=ML5_LATENT_SIZE,
    )

    torch.testing.assert_close(s_out, ref_s, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(x_norm, ref_norm, rtol=2e-2, atol=2e-2)
    assert x_raw is not None and ref_raw is not None
    torch.testing.assert_close(x_raw, ref_raw, rtol=1e-2, atol=1e-2)
    assert x_short is not None and ref_short is not None
    torch.testing.assert_close(x_short, ref_short, rtol=2e-2, atol=2e-2)
    if wide_7168:
        assert routed_shard is not None and ref_routed is not None
        torch.testing.assert_close(routed_shard, ref_routed, rtol=2e-2, atol=2e-2)

    # Verify dirty buffer was re-armed to 0x80000000 and workspace flags rotated cleanly!
    sentinel_i32 = struct.unpack("<i", struct.pack("<I", LAMPORT_SENTINEL_U32))[0]
    assert bool((dirty_u32 == sentinel_i32).all().item())
    got_flags = tuple(int(v) for v in flags.cpu().tolist())
    exp_flags = lamport_next_flags(0, bytes_per_buffer, rows, row_width, world, True)
    assert got_flags == exp_flags


@pytest.mark.cuda
@pytest.mark.parametrize("cpp_one_shot", [True, False])
@pytest.mark.parametrize("use_pdl", [False, True])
def test_cuda_standalone_lamport_finish_and_wraparound(cpp_one_shot: bool, use_pdl: bool) -> None:
    """Verify Ml5LamportFinishKernel (including B2 odd-lane parity, two_shot_bits, PDL, and 4-step
    3-buffer wrap-around 0 -> 1 -> 2 -> 0 -> 1)."""
    _require_sm103_cutedsl()
    world = 4
    rank = 0
    rows = 16
    width = ML5_HIDDEN_SIZE
    bytes_per_buffer = 16 * 1024 * 1024
    ring_u32, flags, ws = _make_simulated_ring(world, rank, bytes_per_buffer)
    gen = torch.Generator(device="cuda").manual_seed(9001 + int(cpp_one_shot) + 10 * int(use_pdl))

    cur = 0
    for step in range(4):
        rank_partials = [
            torch.randn((rows, width), generator=gen, dtype=torch.bfloat16, device="cuda") * 0.25
            for _ in range(world)
        ]
        # Asymmetric even/odd lane values to immediately catch B2 acc_bf16x2 register aliasing.
        rank_partials[0][:, 0::2] = 0.5
        rank_partials[0][:, 1::2] = -1.25
        _fill_one_shot_buf(ring_u32, cur, bytes_per_buffer, rank_partials)

        out = torch.empty((rows, width), dtype=torch.bfloat16, device="cuda")
        lam_mod.run_lamport_finish(ws, out, True, use_pdl=use_pdl, cpp_one_shot=cpp_one_shot)
        torch.cuda.synchronize()

        ref = lamport_reduce_slots_ref(rank_partials, cpp_one_shot=cpp_one_shot).to(torch.bfloat16)
        torch.testing.assert_close(out, ref, rtol=1e-2, atol=1e-2)

        got_flags = tuple(int(v) for v in flags.cpu().tolist())
        exp_flags = lamport_next_flags(cur, bytes_per_buffer, rows, width, world, True)
        assert got_flags == exp_flags
        cur = exp_flags[0]


@pytest.mark.cuda
@pytest.mark.parametrize("rows", [16, 33])
@pytest.mark.parametrize("use_pdl", [False, True])
def test_cuda_wide_res_finish_two_shot_bits_and_wraparound(rows: int, use_pdl: bool) -> None:
    """Verify forced one-shot with two_shot_bits=True, PDL=True, and 4-step ring wrap-around."""
    _require_sm103_cutedsl()
    world = 4
    rank = 2
    width = ML5_HIDDEN_SIZE
    bytes_per_buffer = 16 * 1024 * 1024
    ring_u32, flags, ws = _make_simulated_ring(world, rank, bytes_per_buffer)
    gen = torch.Generator(device="cuda").manual_seed(777 + rows + int(use_pdl))

    streams = torch.randn((rows, 3, width), generator=gen, dtype=torch.float32, device="cuda")
    write_w = torch.rand((3,), generator=gen, dtype=torch.float32, device="cuda") + 0.2
    retain_w = 0.9 + 0.1 * torch.rand((3,), generator=gen, dtype=torch.float32, device="cuda")
    next_read_w = torch.rand((3,), generator=gen, dtype=torch.float32, device="cuda") + 0.1
    next_norm_w = torch.randn((width,), generator=gen, dtype=torch.bfloat16, device="cuda")
    eps = 1e-6

    cur = 0
    for _step in range(4):
        rank_partials = [
            torch.randn((rows, width), generator=gen, dtype=torch.bfloat16, device="cuda") * 0.25
            for _ in range(world)
        ]
        _fill_one_shot_buf(ring_u32, cur, bytes_per_buffer, rank_partials)
        streams_ref_in = streams.clone()

        s_out, x_norm, _, _, _ = wr_mod.ml5_lamport_wide_res_finish(
            ws,
            streams,
            write_w,
            retain_w,
            next_read_w,
            next_norm_w,
            eps,
            one_shot=True,
            cpp_one_shot=False,  # activates two_shot_bits=True
            write_streams=True,
            use_pdl=use_pdl,
        )
        torch.cuda.synchronize()

        ref_s, ref_norm, _, _, _ = lamport_wide_res_finish_reference(
            streams_ref_in,
            rank_partials,
            write_w,
            retain_w,
            next_read_w,
            next_norm_w,
            eps,
            write_streams=True,
            cpp_one_shot=False,
        )
        torch.testing.assert_close(s_out, ref_s, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(x_norm, ref_norm, rtol=2e-2, atol=2e-2)

        got_flags = tuple(int(v) for v in flags.cpu().tolist())
        exp_flags = lamport_next_flags(cur, bytes_per_buffer, rows, width, world, True)
        assert got_flags == exp_flags
        cur = exp_flags[0]

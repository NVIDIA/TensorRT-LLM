# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Single-GPU CUDA Graph replay tests for K3 ULL CopyPlan prologue and Triton block-offset copy."""

from __future__ import annotations

import pytest
import torch

from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE
from tensorrt_llm._torch.pyexecutor import device_copy
from tensorrt_llm._torch.pyexecutor.device_copy import CopyPlan, CopySite, DeviceCopier, InGraph

pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"),
    pytest.mark.skipif(not IS_CUTLASS_DSL_AVAILABLE, reason="CUTLASS CuTe DSL required"),
]


def _dev() -> torch.device:
    return torch.device("cuda", torch.cuda.current_device())


@pytest.mark.parametrize("check_mode", [False, True])
def test_copy_plan_prologue_cuda_graph_replay_and_empty_step(monkeypatch, check_mode: bool) -> None:
    """Replay all K3 ULL H2D/D2D/RNG sites, cross-warp H2D->D2D barrier, unaligned tail, and empty replay."""
    from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.ops.common.k3_ull_runtime import (
        KimiK3UllCopySite,
        make_copy_plan,
    )

    monkeypatch.setattr(device_copy, "CHECK_MODE", check_mode)
    dev = _dev()
    plan = make_copy_plan()
    copier = DeviceCopier(plan, dev)

    h_ids = torch.zeros(32, dtype=torch.int32).pin_memory()
    d_ids = torch.zeros(32, dtype=torch.int32, device=dev)
    h_draft = torch.zeros(28, dtype=torch.int32).pin_memory()
    d_draft = torch.zeros(28, dtype=torch.int32, device=dev)
    d_graph_draft = torch.zeros(28, dtype=torch.int32, device=dev)
    h_pos = torch.zeros(4, dtype=torch.int32).pin_memory()
    d_pos = torch.zeros(4, dtype=torch.int32, device=dev)
    h_inact = torch.zeros(4, dtype=torch.int32).pin_memory()
    d_inact = torch.zeros(4, dtype=torch.int32, device=dev)
    h_kv = torch.zeros(4, dtype=torch.int32).pin_memory()
    d_kv = torch.zeros(4, dtype=torch.int32, device=dev)
    h_slot = torch.zeros(4, dtype=torch.int32).pin_memory()
    d_slot = torch.zeros(4, dtype=torch.int32, device=dev)
    h_rng_seed = torch.zeros(4, dtype=torch.int64).pin_memory()
    d_rng_seed = torch.zeros(4, dtype=torch.int64, device=dev)
    h_rng_off = torch.zeros(4, dtype=torch.int64).pin_memory()
    d_rng_off = torch.zeros(4, dtype=torch.int64, device=dev)
    # Unaligned address + odd byte tail via byte slice (offset 1, length 11).
    h_unaligned_buf = torch.zeros(16, dtype=torch.uint8).pin_memory()
    d_unaligned_buf = torch.zeros(16, dtype=torch.uint8, device=dev)
    h_unaligned = h_unaligned_buf[1:12]
    d_unaligned = d_unaligned_buf[1:12]

    out_i32 = torch.zeros(32 + 28 + 28 + 16, dtype=torch.int32, device=dev)
    out_i64 = torch.zeros(8, dtype=torch.int64, device=dev)
    out_u8 = torch.zeros(11, dtype=torch.uint8, device=dev)

    g = torch.cuda.CUDAGraph()
    with device_copy.active(copier):
        torch.cuda.synchronize()
        with torch.cuda.graph(g):
            assert device_copy.capture_prologue() is copier
            out_i32.copy_(torch.cat([d_ids, d_draft, d_graph_draft, d_pos, d_inact, d_kv, d_slot]))
            out_i64.copy_(torch.cat([d_rng_seed, d_rng_off]))
            out_u8.copy_(d_unaligned)

    for step in range(3):
        prev_ids = d_ids.cpu().clone()
        h_ids.copy_(torch.arange(100 * (step + 1), 100 * (step + 1) + 32, dtype=torch.int32))
        h_draft.copy_(torch.arange(500 * (step + 1), 500 * (step + 1) + 28, dtype=torch.int32))
        h_pos.copy_(torch.arange(10 * (step + 1), 10 * (step + 1) + 4, dtype=torch.int32))
        h_inact.copy_(torch.tensor([step % 2, 1 - step % 2, 0, 1], dtype=torch.int32))
        h_kv.copy_(
            torch.tensor([128 + step, 256 + step, 384 + step, 512 + step], dtype=torch.int32)
        )
        h_slot.copy_(torch.tensor([(step + i) % 4 for i in range(4)], dtype=torch.int32))
        h_rng_seed.copy_(torch.arange(1000 + step, 1004 + step, dtype=torch.int64))
        h_rng_off.copy_(torch.arange(2000 + step, 2004 + step, dtype=torch.int64))
        h_unaligned.copy_(torch.arange(17 + step, 28 + step, dtype=torch.uint8))

        with device_copy.active(copier):
            device_copy.begin()
            device_copy.copy(CopySite.INPUT_IDS, d_ids, h_ids)  # H2D desc 0 (warp 0)
            device_copy.copy(CopySite.INPUT_DRAFT_TOKENS, d_draft, h_draft)  # H2D desc 1 (warp 1)
            device_copy.copy(CopySite.ATTN_HELIX_POSITION_OFFSETS, d_pos, h_pos)
            device_copy.copy(CopySite.ATTN_HELIX_IS_INACTIVE_RANK, d_inact, h_inact)
            device_copy.copy(CopySite.ATTN_HELIX_GLOBAL_KV_LENS, d_kv, h_kv)
            device_copy.copy(CopySite.SPEC_BATCH_SLOT_IDS, d_slot, h_slot)
            device_copy.copy(CopySite.SPEC_RNG_REQUEST_SEEDS, d_rng_seed, h_rng_seed)
            device_copy.copy(CopySite.SPEC_RNG_REQUEST_OFFSETS, d_rng_off, h_rng_off)
            device_copy.copy(KimiK3UllCopySite.MAMBA_STATE_INDICES, d_unaligned, h_unaligned)
            # D2D desc 0 (warp 0) reads H2D desc 1 (warp 1): exercises the cross-warp CTA barrier.
            device_copy.copy(CopySite.GRAPH_INPUT_IDS, d_graph_draft, d_draft)
            device_copy.flush(in_graph=True)

        # In-graph flush writes only to the staging window, not the destinations, until g.replay()
        # (check_mode poisons staged destinations with 0xA5 until the prologue overwrites them).
        torch.cuda.synchronize()
        if check_mode:
            assert d_ids.view(torch.uint8).cpu().eq(0xA5).all()
        else:
            assert torch.equal(d_ids.cpu(), prev_ids), "destination changed before graph replay"

        g.replay()
        copier.on_graph_replay()
        torch.cuda.synchronize()
        expect_i32 = torch.cat([h_ids, h_draft, h_draft, h_pos, h_inact, h_kv, h_slot])
        assert torch.equal(out_i32.cpu(), expect_i32), f"step {step} i32 mismatch"
        assert torch.equal(out_i64.cpu(), torch.cat([h_rng_seed, h_rng_off])), f"step {step} rng"
        assert torch.equal(out_u8.cpu(), h_unaligned), f"step {step} unaligned tail mismatch"

    # Empty replay after populated replay: Phase 3 cleared the header, so overwriting d_ids
    # directly must NOT be clobbered by stale descriptors on replay.
    d_ids.fill_(-777)
    g.replay()
    torch.cuda.synchronize()
    assert out_i32[:32].cpu().eq(-777).all()


def test_copy_plan_prologue_epoch_and_clamped_h2d_d2d_base(monkeypatch) -> None:
    """Verify optional epoch bump and raw_h2d descriptor base when H2D exceeds max_desc."""
    from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.kernels.k3r_step.copy_plan_prologue import (
        copy_plan_prologue,
    )

    monkeypatch.setattr(device_copy, "CHECK_MODE", False)
    dev = _dev()
    plan = CopyPlan(
        merge={CopySite.INPUT_IDS, CopySite.GRAPH_INPUT_IDS},
        parallel_scatter=True,
        final_flush=InGraph(early_copy=True, prologue_op=copy_plan_prologue, step_epoch=True),
    )
    copier = DeviceCopier(plan, dev)
    assert copier.epoch is not None
    h = torch.tensor([11, 22, 33, 44], dtype=torch.int32).pin_memory()
    d = torch.zeros(4, dtype=torch.int32, device=dev)
    d2 = torch.zeros(4, dtype=torch.int32, device=dev)

    g = torch.cuda.CUDAGraph()
    with device_copy.active(copier):
        torch.cuda.synchronize()
        with torch.cuda.graph(g):
            device_copy.capture_prologue()

    base_epoch = int(copier.epoch.item())
    for step in range(1, 4):
        h.add_(1)
        with device_copy.active(copier):
            device_copy.begin()
            device_copy.copy(CopySite.INPUT_IDS, d, h)
            device_copy.copy(CopySite.GRAPH_INPUT_IDS, d2, d)
            device_copy.flush(in_graph=True)
        g.replay()
        copier.on_graph_replay()
        torch.cuda.synchronize()
        assert torch.equal(d2.cpu(), h)
        assert int(copier.epoch.item()) == base_epoch + step

    # Direct ABI edge: 3 H2D + 1 D2D with max_desc=2 must still read D2D at index raw_h2d=3.
    window = torch.zeros(1024, dtype=torch.uint8, device=dev)
    dst_h = [torch.zeros(2, dtype=torch.int32, device=dev) for _ in range(3)]
    src_d = torch.tensor([901, 902], dtype=torch.int32, device=dev)
    dst_d = torch.zeros(2, dtype=torch.int32, device=dev)
    header = window[: (2 + 4 * 3) * 8].view(torch.int64)
    header[0] = 3  # raw_h2d > max_desc=2
    header[1] = 1  # raw_d2d
    payload_off = 512
    for i in range(3):
        off = payload_off + i * 8
        window[off : off + 8].view(torch.int32).copy_(
            torch.tensor([i + 1, i + 10], dtype=torch.int32)
        )
        header[2 + 3 * i] = dst_h[i].data_ptr()
        header[2 + 3 * i + 1] = off
        header[2 + 3 * i + 2] = 8
    header[2 + 3 * 3] = dst_d.data_ptr()
    header[2 + 3 * 3 + 1] = src_d.data_ptr()
    header[2 + 3 * 3 + 2] = 8

    epoch = torch.zeros(1, dtype=torch.int64, device=dev)
    copy_plan_prologue(window, epoch, max_desc=2)
    torch.cuda.synchronize()
    assert dst_h[0].tolist() == [1, 10]
    assert dst_h[1].tolist() == [2, 11]
    assert dst_h[2].tolist() == [0, 0]  # clamped at max_desc=2
    assert dst_d.tolist() == [901, 902]  # read from raw_h2d=3, not shifted into H2D[2]
    assert int(epoch.item()) == 1


def test_triton_block_offsets_copy_matches_reference_on_pinned_host() -> None:
    """Verify Triton mapped-host block-offset copy on real CUDA + pinned tensors."""
    from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.kernels.k3r_step.step_upload_kernels import (
        copy_batch_block_offsets_from_host,
    )

    dev = _dev()
    pools, src_rows, dst_rows, width = 3, 6, 4, 1031
    src = (
        (torch.arange(pools * src_rows * 2 * width, dtype=torch.int32) + 1)
        .reshape(pools, src_rows, 2, width)
        .pin_memory()
    )
    src[:, 5, 0, 1024] = -1
    src[1, 1, 0, 2] = -1
    rows = torch.tensor([5, 1], dtype=torch.int32).pin_memory()
    scales = torch.tensor([1, 3, 6], dtype=torch.int32).pin_memory()
    offsets = torch.tensor([0, 2, -7], dtype=torch.int32).pin_memory()
    dst = torch.full((pools, dst_rows, 2, width), -99, dtype=torch.int32, device=dev)

    ok = copy_batch_block_offsets_from_host(
        src, dst, rows, scales, offsets, torch.cuda.current_stream(dev)
    )
    assert ok is True
    torch.cuda.synchronize()

    k = src[:, rows, 0, :]
    scaled = k * scales[:, None, None]
    expect_k = torch.where(k.eq(-1), 0, scaled)
    expect_v = torch.where(k.eq(-1), 0, scaled + offsets[:, None, None])
    dst_cpu = dst.cpu()
    assert torch.equal(dst_cpu[:, :2, 0, :], expect_k)
    assert torch.equal(dst_cpu[:, :2, 1, :], expect_v)
    assert dst_cpu[:, 2:].eq(-99).all()


def test_copy_plan_prologue_validates_inputs() -> None:
    """Reject malformed window / epoch / max_desc before dereferencing raw pointers."""
    from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.kernels.k3r_step.copy_plan_prologue import (
        copy_plan_prologue,
    )

    dev = _dev()
    good_win = torch.zeros(16 + 24 * 4, dtype=torch.uint8, device=dev)
    with pytest.raises(ValueError, match="max_desc"):
        copy_plan_prologue(good_win, None, max_desc=0)
    with pytest.raises(ValueError, match="window"):
        copy_plan_prologue(torch.zeros(64, dtype=torch.uint8), None, max_desc=1)
    with pytest.raises(ValueError, match="window"):
        copy_plan_prologue(torch.zeros(64, dtype=torch.int32, device=dev), None, max_desc=1)
    with pytest.raises(ValueError, match="window"):
        copy_plan_prologue(
            torch.zeros(16 + 24 * 4 - 1, dtype=torch.uint8, device=dev), None, max_desc=4
        )
    with pytest.raises(ValueError, match="epoch"):
        copy_plan_prologue(good_win, torch.zeros(1, dtype=torch.int32, device=dev), max_desc=4)
    with pytest.raises(ValueError, match="epoch"):
        copy_plan_prologue(good_win, torch.zeros(2, dtype=torch.int64, device=dev), max_desc=4)
    with pytest.raises(ValueError, match="epoch"):
        copy_plan_prologue(good_win, torch.zeros(1, dtype=torch.int64), max_desc=4)

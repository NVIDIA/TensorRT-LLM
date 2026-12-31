# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.decode_page_copies import (
    DECODE_COPIES,
    DecodePage,
    forget_page_uploads,
    upload_page_prefix,
)
from tensorrt_llm._torch.pyexecutor import device_copy


@pytest.mark.cpu_only
def test_decode_copy_plan_bounds_sampler_uploads():
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.decode_page_copies import (
        decode_copy_plan,
    )

    assert decode_copy_plan(4, 5) is DECODE_COPIES
    assert decode_copy_plan(128, 7) is DECODE_COPIES
    for batch, drafts in ((129, 7), (None, 7), (4, None)):
        plan = decode_copy_plan(batch, drafts)
        assert DECODE_COPIES.merge - plan.merge == {
            device_copy.CopySite.SPEC_RNG_REQUEST_SEEDS,
            device_copy.CopySite.SPEC_RNG_REQUEST_OFFSETS,
            device_copy.CopySite.SPEC_RNG_SEEDS,
            device_copy.CopySite.SPEC_RNG_OFFSETS,
        }
        assert plan.final_flush is DECODE_COPIES.final_flush


@pytest.mark.cpu_only
def test_helix_decode_copy_plan_covers_the_helix_metadata_sites():
    """The Helix plan merges every site the Helix metadata stages, and stages changed spans of every site the
    metadata clamps and records, so no record is kept for a site that the plan copies whole."""
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.decode_page_copies import (
        HELIX_DECODE_COPIES,
        HelixRowCopy,
        helix_decode_copy_plan,
    )
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.helix import (
        K31HelixDSAMetadata,
    )
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec.unified_draft_cache_worker import (
        DraftCacheCopy,
    )

    plan = HELIX_DECODE_COPIES
    assert set(HelixRowCopy) <= plan.merge
    assert set(DraftCacheCopy) <= plan.merge
    assert device_copy.CopySite.SPEC_BATCH_SLOT_IDS in plan.merge
    assert K31HelixDSAMetadata._changed_span_clamped_sites <= plan.changed_span
    assert plan.changed_span <= plan.merge
    assert helix_decode_copy_plan(4, 5) is HELIX_DECODE_COPIES
    bounded = helix_decode_copy_plan(129, 7)
    assert HELIX_DECODE_COPIES.merge - bounded.merge == {
        device_copy.CopySite.SPEC_RNG_REQUEST_SEEDS,
        device_copy.CopySite.SPEC_RNG_REQUEST_OFFSETS,
        device_copy.CopySite.SPEC_RNG_SEEDS,
        device_copy.CopySite.SPEC_RNG_OFFSETS,
    }
    assert bounded.changed_span == plan.changed_span


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("remaining", [0, 48])
def test_long_page_prefix_graph_replay(remaining):
    md = SimpleNamespace(
        cuda_graph_buffers=SimpleNamespace(),
        is_cuda_graph=True,
        num_contexts=0,
        num_seqs=1,
        _k31_perf=True,
        _indexer_block_offsets_host_clamped=True,
    )
    tables = torch.full((2, 16_384), -1, device="cuda", dtype=torch.int32)
    expected = tables.cpu()
    observed = torch.empty_like(tables)
    copier = device_copy.DeviceCopier(DECODE_COPIES, tables.device)
    pack = copier._pack
    assert pack is not None and pack.early_copy
    # If staged, INDEX would leave this exact tail. LATENT would then force
    # a barrier with no room for the empty final segment's descriptor area.
    width = (pack.CAPACITY - pack.data_start - remaining) // tables.element_size()
    assert pack.data_start + width * tables.element_size() == pack.CAPACITY - remaining
    graph = torch.cuda.CUDAGraph()
    with device_copy.active(copier):
        torch.cuda.synchronize()
        with torch.cuda.graph(graph):
            assert device_copy.capture_prologue() is copier
            observed.copy_(tables)

        # Exercise both transitions across the staging limit, a full relocation,
        # an unchanged long row, and 750K through 1M tokens at 64 tokens per page.
        for cols, base in (
            (1024, 1),
            (width, 2),
            (width, 3),
            (width, 3),
            (11_719, 4),
            (15_625, 5),
            (16_384, 6),
            (1025, 7),
            (1024, 1),
        ):
            device_copy.begin()
            for row, site in enumerate((DecodePage.INDEX, DecodePage.LATENT)):
                host = torch.arange(cols, dtype=torch.int32, pin_memory=True).view(1, -1)
                host.add_(base + row * 100)
                expected[row, :cols].copy_(host[0])
                upload_page_prefix(md, site, tables[row : row + 1], host)
                host.fill_(-2)  # The metadata owner can immediately reuse its host storage.
            device_copy.flush(in_graph=True)
            graph.replay()
            copier.on_graph_replay()
            assert torch.equal(observed.cpu(), expected)
            assert pack.seg == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_physical_page_upload_relocation_and_graph_buffer_reuse(monkeypatch):
    owner = SimpleNamespace()
    md = SimpleNamespace(
        cuda_graph_buffers=owner,
        is_cuda_graph=True,
        num_contexts=0,
        num_seqs=1,
        _k31_perf=True,
        _indexer_block_offsets_host_clamped=True,
    )
    tensor = torch.zeros((1, 33), device="cuda", dtype=torch.int32)
    recorder = device_copy.DeviceCopier(DECODE_COPIES, torch.device("cuda"))
    monkeypatch.setattr(device_copy, "current", lambda: recorder)
    for values in ([9, 2, 4], [9, 2, 4], [9, 2, 4, 8], [4, 2, 7, 8], [3], [3, 0, 17]):
        host = torch.tensor([values], dtype=torch.int32, pin_memory=True)
        upload_page_prefix(md, DecodePage.INDEX, tensor, host)
        torch.cuda.synchronize()
        assert tensor[0, : len(values)].tolist() == values
    forget_page_uploads(md)
    tensor.fill_(-1)
    upload_page_prefix(md, DecodePage.INDEX, tensor, host)
    assert tensor[0, : len(values)].tolist() == values


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_k31_copy_prologue_host_before_device_and_epoch():
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.attention.decode_copy_prologue import (
        scatter_decode_window,
    )

    payload = torch.arange(64, device="cuda", dtype=torch.uint8)
    win = torch.zeros(1024, dtype=torch.uint8, device="cuda")
    mid = torch.full_like(payload, 77)
    end = torch.full_like(payload, 99)
    epoch = torch.zeros(1, device="cuda", dtype=torch.int64)
    for offset, width in ((0, 32), (1, 33), (5, 7), (7, 0)):
        mid.fill_(77)
        end.fill_(99)
        win[256:320] = payload
        desc = torch.tensor(
            [
                1,
                1,
                mid.data_ptr() + offset,
                256 + offset,
                width,
                end.data_ptr() + offset,
                mid.data_ptr() + offset,
                width,
            ],
            dtype=torch.int64,
            device="cuda",
        )
        win[:64].view(torch.int64).copy_(desc)
        before = int(epoch[0])
        scatter_decode_window(win, epoch, 8)
        assert int(epoch[0]) == before + 1 and win[:16].count_nonzero() == 0
        assert torch.equal(
            mid[offset : offset + width], payload[offset : offset + width]
        ) and torch.equal(end[offset : offset + width], payload[offset : offset + width])
        assert torch.all(end[:offset] == 99) and torch.all(end[offset + width :] == 99)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="requires SM103",
)
def test_verify_position_and_length_corrections():
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.attention.decode_offsets import (
        correct_decode_offsets,
    )

    # Adjacent slices of a single allocation are legal. The surrounding words are guards.
    buf = torch.full((20,), -993, device="cuda", dtype=torch.int32)
    pos, delta, length, shift = buf[1:9], buf[9:17], buf[17:18], buf[18:19]
    assert not correct_decode_offsets(pos, pos, length, shift)
    assert not correct_decode_offsets(pos, delta, length, length)
    assert not correct_decode_offsets(pos[:-1], delta, length, shift)
    assert not correct_decode_offsets(buf[1:17:2], delta, length, shift)
    assert not correct_decode_offsets(pos, delta.to(torch.int64), length, shift)
    assert not correct_decode_offsets(pos.cpu(), delta, length, shift)
    assert (buf == -993).all()
    assert correct_decode_offsets(pos, delta, length, shift)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        assert correct_decode_offsets(pos, delta, length, shift)
    for accepted in range(8):
        start = 64 * 8192 - accepted
        pos.copy_(torch.arange(start, start + 8, dtype=buf.dtype, device=buf.device))
        delta.copy_(torch.arange(8, dtype=buf.dtype, device=buf.device) - 7 + accepted)
        length.fill_(start + 8)
        shift.fill_(accepted - 7)
        expected = buf.clone()
        expected[1:9] += delta
        expected[17:18] += shift
        graph.replay()
        assert torch.equal(buf, expected)

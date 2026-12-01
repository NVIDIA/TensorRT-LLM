# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DSA page-table uploads (``DSAtrtllmAttentionMetadata._upload_sanitized_block_table``).

A device page table stores unallocated (negative) entries as 0, also in rows of graph padding that
may be stale. The first upload of a buffer copies its rows and clamps the whole buffer on the
device. Once a buffer has been clamped that way, an upload inside an open batched input commit
clamps its own rows on the host and stays staged, so the commit does not run early for it; every
other upload keeps the copy and the device clamp.
"""

import pytest
import torch

# The batched input commit is a Triton kernel.
pytest.importorskip("triton")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="uploads need CUDA")

from tensorrt_llm._torch.attention.backends.sparse.dsa import metadata as dsa_metadata  # noqa: E402
from tensorrt_llm._torch.pyexecutor.input_commit import (  # noqa: E402
    InputCommit,
    input_commit_scope,
)

ROWS, WIDTH = 8, 16


def _upload(dst, host, num_rows):
    dsa_metadata.DSAtrtllmAttentionMetadata._upload_sanitized_block_table(dst, host, num_rows)


def _host_table(seed):
    gen = torch.Generator().manual_seed(seed)
    host = torch.randint(-1, 50, (ROWS, WIDTH), generator=gen, dtype=torch.int32)
    host[0, 0] = -1
    return host


def _stale_device_table():
    return torch.full((ROWS, WIDTH), -5, dtype=torch.int32, device="cuda")


def _count_flushes(monkeypatch):
    flushes = []
    flush = dsa_metadata.flush_input_commit

    def counted():
        flushes.append(1)
        flush()

    monkeypatch.setattr(dsa_metadata, "flush_input_commit", counted)
    return flushes


def test_upload_without_a_commit_copies_and_clamps_the_whole_buffer():
    dst = _stale_device_table()
    for seed, num_rows in ((0, 3), (1, 5), (2, 2)):
        host = _host_table(seed)
        before = dst.clone()
        _upload(dst, host, num_rows)
        torch.cuda.synchronize()
        assert torch.equal(dst[:num_rows].cpu(), host[:num_rows].clamp(min=0))
        # The other rows: stale negative entries become 0, the rest keeps its value.
        assert torch.equal(dst[num_rows:], before[num_rows:].clamp(min=0))


def test_staged_upload_clamps_on_the_host_and_does_not_run_the_commit_early(monkeypatch):
    flushes = _count_flushes(monkeypatch)
    dst = _stale_device_table()
    first, second = _host_table(1), _host_table(2)
    commit = InputCommit(capacity=1 << 16)
    try:
        commit.begin()
        with input_commit_scope(commit):
            # The first upload of this buffer: written by an early commit, then clamped as a whole.
            _upload(dst, first, 3)
            assert len(flushes) == 1
            torch.cuda.synchronize()
            assert torch.equal(dst[:3].cpu(), first[:3].clamp(min=0))
            assert bool((dst[3:] == 0).all())
            # From then on: host-clamped rows staged in the commit, which stays open.
            _upload(dst, second, 5)
            assert len(flushes) == 1 and commit.is_open
            torch.cuda.synchronize()
            assert torch.equal(dst[:3].cpu(), first[:3].clamp(min=0)), "written before the commit"
        commit.commit()
        torch.cuda.synchronize()
        assert torch.equal(dst[:5].cpu(), second[:5].clamp(min=0))
        assert bool((dst[5:] == 0).all())
    finally:
        if commit.is_open:
            commit.abort()


def test_large_upload_keeps_the_copy_and_the_device_clamp(monkeypatch):
    flushes = _count_flushes(monkeypatch)
    # Smaller than one row: every upload is over the staging limit.
    monkeypatch.setattr(dsa_metadata, "_STAGED_BLOCK_TABLE_MAX_BYTES", WIDTH)
    dst = _stale_device_table()
    commit = InputCommit(capacity=1 << 16)
    try:
        commit.begin()
        with input_commit_scope(commit):
            for seed, num_rows in ((3, 4), (4, 6)):
                host = _host_table(seed)
                _upload(dst, host, num_rows)
                torch.cuda.synchronize()
                assert torch.equal(dst[:num_rows].cpu(), host[:num_rows].clamp(min=0))
                assert bool((dst >= 0).all())
            assert len(flushes) == 2
        commit.commit()
    finally:
        if commit.is_open:
            commit.abort()


def test_a_record_of_another_tensor_does_not_count(monkeypatch):
    """The record of clamped buffers holds the buffers themselves. A new buffer whose ``id`` equals
    that of an earlier one (which was freed) is not taken for it: its first upload clamps the whole
    buffer again."""
    flushes = _count_flushes(monkeypatch)
    dst = _stale_device_table()
    other = torch.zeros(1, dtype=torch.int32, device="cuda")
    # As if ``other`` had been clamped at the address ``dst`` has now.
    monkeypatch.setattr(dsa_metadata, "_SANITIZED_BLOCK_TABLES", {id(dst): other})
    host = _host_table(5)
    commit = InputCommit(capacity=1 << 16)
    try:
        commit.begin()
        with input_commit_scope(commit):
            _upload(dst, host, 2)
            assert len(flushes) == 1
            torch.cuda.synchronize()
            assert torch.equal(dst[:2].cpu(), host[:2].clamp(min=0))
            assert bool((dst[2:] == 0).all())
            assert dsa_metadata._SANITIZED_BLOCK_TABLES[id(dst)] is dst
        commit.commit()
    finally:
        if commit.is_open:
            commit.abort()

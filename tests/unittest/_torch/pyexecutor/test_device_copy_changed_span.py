# SPDX-FileCopyrightText: Copyright (c) 2026-2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DeviceCopyBuffer.update(..., changed_span=True) through a site in the plan's changed_span: a changed merged 2-D
upload stages only each row's changed span."""

import pytest
import torch

from tensorrt_llm._torch.pyexecutor import device_copy
from tensorrt_llm._torch.pyexecutor.device_copy import (
    CopyPlan,
    CopySiteEnum,
    DeviceCopier,
    DeviceCopyBuffer,
    Direction,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

ROWS, WIDTH = 4, 1024


class _Site(CopySiteEnum):
    TABLE = ("test_changed_span.table", Direction.H2D)


@pytest.fixture(autouse=True)
def _no_check_mode(monkeypatch):
    monkeypatch.setattr(device_copy, "CHECK_MODE", False)


def _copier(changed_span: bool = True) -> DeviceCopier:
    plan = CopyPlan(
        merge={_Site.TABLE},
        changed_span={_Site.TABLE} if changed_span else set(),
        parallel_scatter=True,
    )
    return DeviceCopier(plan, torch.device("cuda", torch.cuda.current_device()))


@pytest.fixture
def pack():
    return _copier()


def _record(buf: torch.Tensor) -> DeviceCopyBuffer:
    return DeviceCopyBuffer(buf, site=_Site.TABLE)


def _table(seed, rows=ROWS, width=WIDTH):
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(
        0, 1 << 20, (rows, width), generator=generator, dtype=torch.int32
    ).pin_memory()


def _upload(copier, record, dst, src):
    """One step: open the pack, upload through the record, issue the pack; returns the staged copies."""
    with device_copy.active(copier):
        device_copy.begin()
        copied = record.update(src, view=dst, changed_span=True)
        staged = list(copier._pack.h2d)
        device_copy.flush()
    torch.cuda.synchronize()
    return copied, staged


@pytest.mark.parametrize("changed_span", [False, True])
def test_device_rows_equal_the_source_after_every_step(changed_span):
    """Bitwise: whatever is staged, the device view holds the source after each step."""
    pack = _copier(changed_span)
    buf = torch.full((8, 2 * WIDTH), -7, dtype=torch.int32, device="cuda")
    cache = _record(buf)
    dst = buf[:ROWS, :WIDTH]
    src = _table(0)
    generator = torch.Generator().manual_seed(1)
    for step in range(40):
        src = src.clone().pin_memory()
        # A request crosses into a new page: one entry of one row changes (sometimes several, in several rows).
        for _ in range(1 + step % 3):
            row = int(torch.randint(0, ROWS, (1,), generator=generator))
            col = int(torch.randint(0, WIDTH, (1,), generator=generator))
            src[row, col] = step
        _upload(pack, cache, dst, src)
        assert torch.equal(dst.cpu(), src)
    # Rows and columns outside the view were never written.
    assert bool((buf[ROWS:] == -7).all()) and bool((buf[:, WIDTH:] == -7).all())


def test_one_changed_entry_stages_one_element(pack):
    dst = torch.zeros((ROWS, WIDTH), dtype=torch.int32, device="cuda")
    cache = _record(dst)
    src = _table(2)
    _upload(pack, cache, dst, src)

    src = src.clone().pin_memory()
    src[2, 517] += 1
    copied, staged = _upload(pack, cache, dst, src)

    assert copied is True
    assert staged == [(dst[2, 517].data_ptr(), staged[0][1], 4)]
    assert torch.equal(dst.cpu(), src)


def test_each_changed_row_stages_its_first_to_last_changed_column(pack):
    dst = torch.zeros((ROWS, WIDTH), dtype=torch.int32, device="cuda")
    cache = _record(dst)
    src = _table(3)
    _upload(pack, cache, dst, src)

    src = src.clone().pin_memory()
    src[0, 10] += 1
    src[0, 20] += 1
    src[3, 1000] += 1
    _, staged = _upload(pack, cache, dst, src)

    assert [(ptr, nbytes) for ptr, _, nbytes in staged] == [
        (dst[0, 10].data_ptr(), 11 * 4),
        (dst[3, 1000].data_ptr(), 4),
    ]
    assert torch.equal(dst.cpu(), src)


def test_wider_view_uploads_the_columns_the_shadow_does_not_cover(pack):
    buf = torch.full((ROWS, WIDTH), -1, dtype=torch.int32, device="cuda")
    cache = _record(buf)
    src = _table(4)
    _upload(pack, cache, buf[:, : WIDTH // 2], src[:, : WIDTH // 2].contiguous().pin_memory())

    _, staged = _upload(
        pack, cache, buf[:, : WIDTH // 2 + 3], src[:, : WIDTH // 2 + 3].contiguous().pin_memory()
    )

    assert [nbytes for _, _, nbytes in staged] == [3 * 4] * ROWS
    assert torch.equal(buf[:, : WIDTH // 2 + 3].cpu(), src[:, : WIDTH // 2 + 3])


def test_a_mostly_changed_table_is_staged_whole(pack):
    dst = torch.zeros((ROWS, WIDTH), dtype=torch.int32, device="cuda")
    cache = _record(dst)
    _upload(pack, cache, dst, _table(5))

    src = _table(6)
    _, staged = _upload(pack, cache, dst, src)

    assert [nbytes for _, _, nbytes in staged] == [ROWS * WIDTH * 4]
    assert torch.equal(dst.cpu(), src)


def test_a_site_outside_the_plans_changed_span_stages_the_whole_view():
    pack = _copier(changed_span=False)
    assert not CopyPlan().changed_span
    dst = torch.zeros((ROWS, WIDTH), dtype=torch.int32, device="cuda")
    cache = _record(dst)
    src = _table(7)
    _upload(pack, cache, dst, src)

    src = src.clone().pin_memory()
    src[1, 1] += 1
    _, staged = _upload(pack, cache, dst, src)

    assert [nbytes for _, _, nbytes in staged] == [ROWS * WIDTH * 4]


def test_an_unmerged_copy_copies_the_whole_view(pack, monkeypatch):
    """No open pack: one eager copy of the view, not one per row span."""
    dst = torch.zeros((ROWS, WIDTH), dtype=torch.int32, device="cuda")
    cache = _record(dst)
    src = _table(8)
    with device_copy.active(pack):
        cache.update(src, view=dst, changed_span=True)
        src = src.clone().pin_memory()
        src[1, 1] += 1
        copies = []
        real = device_copy.copy
        monkeypatch.setattr(
            device_copy, "copy", lambda *a, **k: copies.append(tuple(a[1].shape)) or real(*a, **k)
        )
        assert cache.update(src, view=dst, changed_span=True) is True
    torch.cuda.synchronize()
    assert copies == [(ROWS, WIDTH)]
    assert torch.equal(dst.cpu(), src)


def test_a_view_with_another_row_stride_is_staged_whole(pack):
    """The shadow describes other device bytes: nothing of it may be trusted."""
    buf = torch.zeros((2 * ROWS, WIDTH), dtype=torch.int32, device="cuda")
    cache = _record(buf)
    src = _table(9)
    _upload(pack, cache, buf[:ROWS], src)

    _, staged = _upload(pack, cache, buf[::2], src)

    assert [nbytes for _, _, nbytes in staged] == [WIDTH * 4] * ROWS
    assert torch.equal(buf[::2].cpu(), src)


def test_a_discarded_span_upload_drops_the_record(pack):
    """A merged span copy whose pack is discarded never lands: the record is dropped, so the next step sends all."""
    dst = torch.zeros((ROWS, WIDTH), dtype=torch.int32, device="cuda")
    cache = _record(dst)
    src = _table(10)
    _upload(pack, cache, dst, src)
    changed = src.clone().pin_memory()
    changed[0, 3] += 1
    with device_copy.active(pack):
        device_copy.begin()
        cache.update(changed, view=dst, changed_span=True)
        device_copy.discard()
    assert cache.host_values is None
    _, staged = _upload(pack, cache, dst, changed)
    assert [nbytes for _, _, nbytes in staged] == [ROWS * WIDTH * 4]
    assert torch.equal(dst.cpu(), changed)


def test_a_barrier_site_stages_the_whole_view_with_one_barrier():
    """Per-row spans through a flush_after site would each flush on their own: the whole view goes instead."""
    plan = CopyPlan(
        merge={_Site.TABLE},
        flush_after={_Site.TABLE},
        changed_span={_Site.TABLE},
        parallel_scatter=True,
    )
    copier = DeviceCopier(plan, torch.device("cuda", torch.cuda.current_device()))
    dst = torch.zeros((ROWS, WIDTH), dtype=torch.int32, device="cuda")
    cache = _record(dst)
    src = _table(11)
    with device_copy.active(copier):
        device_copy.begin()
        cache.update(src, view=dst, changed_span=True)
        changed = src.clone().pin_memory()
        changed[1, 7] += 1
        segments_before = copier._pack.seg
        cache.update(changed, view=dst, changed_span=True)
        # One more segment (the barrier after the whole view), not one per span.
        assert copier._pack.seg > segments_before
        assert not copier._pack.h2d
        device_copy.flush()
    torch.cuda.synchronize()
    assert torch.equal(dst.cpu(), changed)


def test_shrunk_width_with_matching_values_issues_nothing(pack, monkeypatch):
    """When dst narrows and every retained column matches the shadow, no copy is issued."""
    buf = torch.zeros((ROWS, WIDTH), dtype=torch.int32, device="cuda")
    cache = _record(buf)
    src = _table(12)
    _upload(pack, cache, buf, src)

    narrow_src = src[:, : WIDTH // 2].contiguous().pin_memory()
    monkeypatch.setattr(device_copy, "CHECK_MODE", True)
    issued, staged = _upload(pack, cache, buf[:, : WIDTH // 2], narrow_src)
    assert issued is False
    assert staged == []
    assert torch.equal(buf[:, : WIDTH // 2].cpu(), narrow_src)


def test_force_update_skips_changed_span_diff(pack):
    """``force=True`` issues a full view copy even when ``changed_span=True`` and values match."""
    buf = torch.zeros((ROWS, WIDTH), dtype=torch.int32, device="cuda")
    cache = _record(buf)
    src = _table(13)
    _upload(pack, cache, buf, src)

    # Mutate device out of band; force=True must rewrite the entire view in one copy.
    buf.fill_(-1)
    with device_copy.active(pack):
        device_copy.begin()
        issued = cache.update(src, force=True, view=buf, changed_span=True)
        staged = list(pack._pack.h2d)
        device_copy.flush()
    torch.cuda.synchronize()
    assert issued is True
    assert len(staged) == 1
    assert staged[0][2] == buf.numel() * buf.element_size()
    assert torch.equal(buf.cpu(), src)


def test_device_copy_buffer_releases_without_cyclic_gc():
    """``DeviceCopyBuffer`` has no reference cycle and frees its tensor by refcount alone."""
    import gc
    import weakref

    was_enabled = gc.isenabled()
    gc.disable()
    try:
        buf = torch.empty((4, 8), dtype=torch.int32, device="cuda")
        rec = DeviceCopyBuffer(buf, site=_Site.TABLE, snapshot=True)
        buf_ref = weakref.ref(buf)
        rec_ref = weakref.ref(rec)
        del buf, rec
        assert rec_ref() is None
        assert buf_ref() is None
    finally:
        if was_enabled:
            gc.enable()


def test_shared_storage_copy_cache_invalidates_overlapping_views_before_copy_failure(
    pack, monkeypatch
):
    """``SharedStorageCopyCache.update`` invalidates overlapping views before issuing a write."""
    from tensorrt_llm._torch.pyexecutor.device_copy import SharedStorageCopyCache

    backing = torch.zeros((4, WIDTH), dtype=torch.int32, device="cuda")
    cache = SharedStorageCopyCache()
    wide = backing
    narrow = backing[:2, :]
    src_wide = _table(14)[:4]
    with device_copy.active(pack):
        device_copy.begin()
        assert cache.update(wide, _Site.TABLE, src_wide, view=wide) is True
        device_copy.flush()
    torch.cuda.synchronize()
    assert cache.has_valid_record(wide, _Site.TABLE)

    def _boom(*args, **kwargs):
        raise RuntimeError("injected copy failure")

    monkeypatch.setattr(device_copy, "copy", _boom)
    with pytest.raises(RuntimeError, match="injected copy failure"):
        cache.update(narrow, _Site.TABLE, torch.full((2, WIDTH), 7, dtype=torch.int32), view=narrow)
    assert not cache.has_valid_record(wide, _Site.TABLE)


def test_device_copy_buffer_invalidates_own_shadow_when_post_write_record_fails(pack, monkeypatch):
    """If ``record()`` fails after a copy landed on device, retrying the prior values re-uploads."""
    dst = torch.zeros((4, WIDTH), dtype=torch.int32, device="cuda")
    buf = DeviceCopyBuffer(dst, site=_Site.TABLE)
    src_a = _table(21)[:4]
    src_b = _table(22)[:4]
    with device_copy.active(pack):
        device_copy.begin()
        assert buf.update(src_a, view=dst) is True
        device_copy.flush()
    torch.cuda.synchronize()
    assert torch.equal(dst.cpu(), src_a)

    # Simulate an eager/submitted write of src_b followed by a failure in record() (e.g. OOM
    # during host clone). The device now holds src_b, so the shadow must not keep claiming src_a.
    orig_record = buf.record

    def _fail_record(*args, **kwargs):
        raise RuntimeError("injected record failure")

    monkeypatch.setattr(buf, "record", _fail_record)
    with pytest.raises(RuntimeError, match="injected record failure"):
        buf.update(src_b, view=dst)
    torch.cuda.synchronize()
    assert torch.equal(dst.cpu(), src_b)
    assert buf.host_values is None

    monkeypatch.setattr(buf, "record", orig_record)
    with device_copy.active(pack):
        device_copy.begin()
        assert buf.update(src_a, view=dst) is True
        device_copy.flush()
    torch.cuda.synchronize()
    assert torch.equal(dst.cpu(), src_a)


def test_shared_storage_copy_cache_unchanged_hit_compares_once_and_preserves_aliases(
    pack, monkeypatch
):
    """Cache hits compare values once and skip invalidating overlapping alias records."""
    from tensorrt_llm._torch.pyexecutor.device_copy import SharedStorageCopyCache

    backing = torch.zeros((4, WIDTH), dtype=torch.int32, device="cuda")
    cache = SharedStorageCopyCache()
    wide = backing
    alias = backing[:2, :]
    src_wide = _table(23)[:4]
    with device_copy.active(pack):
        device_copy.begin()
        assert cache.update(wide, _Site.TABLE, src_wide, view=wide) is True
        device_copy.flush()
    torch.cuda.synchronize()
    # Seed an overlapping alias record pointing at the same bytes without overwriting device.
    cache._get(alias, _Site.TABLE).record(src_wide[:2], key=device_copy._view_key(alias))
    assert cache.has_valid_record(alias, _Site.TABLE)

    rec = cache._get(wide, _Site.TABLE)
    match_calls = [0]
    orig_matches = rec.matches

    def _count_matches(*args, **kwargs):
        match_calls[0] += 1
        return orig_matches(*args, **kwargs)

    monkeypatch.setattr(rec, "matches", _count_matches)
    capture_queries = []
    with device_copy.active(pack):
        device_copy.begin()
        with monkeypatch.context() as spy:
            spy.setattr(device_copy, "_capturing", lambda dst: capture_queries.append(dst) or False)
            assert cache.update(wide, _Site.TABLE, src_wide, view=wide, changed_span=True) is False
        device_copy.flush()
    assert len(capture_queries) == 1
    assert match_calls == [1]
    assert cache.has_valid_record(alias, _Site.TABLE)


def test_shared_storage_copy_cache_empty_span_shrink_preserves_aliases(pack, monkeypatch):
    """Shrinking ``view`` width with matching values issues no copy and keeps overlapping records."""
    from tensorrt_llm._torch.pyexecutor.device_copy import SharedStorageCopyCache

    backing = torch.zeros((4, WIDTH), dtype=torch.int32, device="cuda")
    cache = SharedStorageCopyCache()
    wide = backing
    alias = backing[:2, : WIDTH // 2]
    src_wide = _table(24)[:4]
    with device_copy.active(pack):
        device_copy.begin()
        assert cache.update(wide, _Site.TABLE, src_wide, view=wide, changed_span=True) is True
        device_copy.flush()
    torch.cuda.synchronize()
    cache._get(alias, _Site.TABLE).record(
        src_wide[:2, : WIDTH // 2].contiguous(), key=device_copy._view_key(alias)
    )
    assert cache.has_valid_record(alias, _Site.TABLE)

    monkeypatch.setattr(device_copy, "CHECK_MODE", True)
    narrow_src = src_wide[:, : WIDTH // 2].contiguous().pin_memory()
    with device_copy.active(pack):
        device_copy.begin()
        issued = cache.update(
            wide, _Site.TABLE, narrow_src, view=wide[:, : WIDTH // 2], changed_span=True
        )
        staged = list(pack._pack.h2d)
        device_copy.flush()
    assert issued is False
    assert staged == []
    assert cache.has_valid_record(alias, _Site.TABLE)

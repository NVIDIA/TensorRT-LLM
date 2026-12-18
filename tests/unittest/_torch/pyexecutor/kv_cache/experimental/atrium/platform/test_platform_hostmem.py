# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""atrium/platform/hostmem.py reclaim_numa: a want of less than one chunk touches nothing and returns (the want is
rounded down to whole chunks before it is checked: a want in (0, 1 GiB) once mapped zero bytes, EINVAL, and the host
daemon died at its sizing on a nearly full node)."""
import mmap
import platform

from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.platform import hostmem


def test_a_want_below_one_chunk_maps_nothing(monkeypatch):
    monkeypatch.setattr(platform, "machine", lambda: "x86_64")  # (a machine reclaim_numa runs on)
    maps = []
    real = mmap.mmap
    monkeypatch.setattr(mmap, "mmap", lambda *a, **kw: maps.append(a) or real(*a, **kw))
    for want in (1, 512 << 20, (1 << 30) - 1):
        out = hostmem.reclaim_numa(0, want)
        assert out["touched_gib"] == 0.0 and "error" not in out
    assert not maps, "nothing to touch: no mapping"

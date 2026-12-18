# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The export epoch word's native helper (atrium/mover/_epoch.c): it sets, bumps and reads a word in host memory the
caller owns, never wraps, and serialises concurrent bumps (every bump is counted once)."""
import shutil
import threading

import numpy as np
import pytest

from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.mover.epoch import EpochWord, ExportIdentity

pytestmark = pytest.mark.skipif(not shutil.which("cc"), reason="no C compiler")


def _word():
    mem = np.zeros(2, np.uint64)  # (numpy aligns to at least 8 bytes)
    return mem, EpochWord(mem.ctypes.data)


def test_start_bump_and_read_act_on_the_callers_memory():
    mem, w = _word()
    ident = ExportIdentity(bytes(range(16)), 41)
    w.start(ident)
    assert int(mem[0]) == w.value == 41
    assert w.bump() == 42 and int(mem[0]) == 42 and int(mem[1]) == 0


def test_the_word_never_wraps():
    mem, w = _word()
    mem[0] = np.uint64((1 << 64) - 2)
    assert w.bump() == (1 << 64) - 1
    with pytest.raises(OverflowError):
        w.bump()
    assert int(mem[0]) == (1 << 64) - 1


def test_concurrent_bumps_are_each_counted_once():
    mem, w = _word()
    w.start(ExportIdentity(first=0))
    seen = []

    def run():
        seen.extend(w.bump() for _ in range(2000))

    threads = [threading.Thread(target=run) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert w.value == 8000 and sorted(seen) == list(range(1, 8001))


def test_identities_are_random_and_start_below_two_to_the_63():
    a, b = ExportIdentity(), ExportIdentity()
    assert len(a.source_process) == 16 and a.source_process != b.source_process
    assert 0 <= a.first < 1 << 63
    with pytest.raises(ValueError):
        ExportIdentity(first=1 << 63)
    with pytest.raises(ValueError):
        EpochWord(8 * 1024 + 4)

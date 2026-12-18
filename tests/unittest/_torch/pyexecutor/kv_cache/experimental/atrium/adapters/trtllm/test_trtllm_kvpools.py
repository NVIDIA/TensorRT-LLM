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
"""CPU tests of the TensorRT-LLM adapter's layout helpers and the movers' slot stores: window blocks, slot runs, byte
extents (no GPU, no manager)."""

import numpy as np
import pytest

from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm.kvpools import GroupLayout, KvLayout, PoolSpan
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.mover.slots import SlotStore, extents, merge_runs

FA, WIN = 1, 0


def muse_layout(base_fa=1 << 40, base_w=(1 << 41, 1 << 42)):
    fa = GroupLayout(FA, None, 1, (PoolSpan(1, 0, base_fa, 1 << 20, 1000),), tuple(range(1, 62, 4)))
    win = GroupLayout(
        WIN,
        2048,
        0,
        (PoolSpan(0, 0, base_w[0], 3014656, 300), PoolSpan(0, 1, base_w[1], 655360, 300)),
        (),
    )
    return KvLayout(32, 0, (win, fa))


def test_window_blocks_match_kvcm_stale_range():
    lay = muse_layout()
    g = lay.group(WIN)
    for end_blocks in (64, 100, 4200):
        p = end_blocks * 32
        for rewind in (0, 1024, 700):
            hist = p - rewind
            first = max(0, (hist + 1 - 2048) // 32)  # AttnLifeCycle::getStaleRange
            assert min(end_blocks, g.window_blocks(32, rewind)) == end_blocks - first
    with pytest.raises(ValueError):
        lay.group(FA).window_blocks(32)


def test_page_bytes_and_fingerprint():
    a, b = muse_layout(), muse_layout(base_fa=5 << 40)
    assert a.group(FA).page_bytes == 1 << 20
    assert a.group(WIN).page_bytes == 3670016
    assert a.fingerprint() == b.fingerprint()
    assert a.fa_groups == (FA,) and a.window_groups == (WIN,)


def test_merge_runs_both_directions():
    d = [10, 11, 12, 30, 29, 28, 5]
    s = [100, 101, 102, 7, 6, 5, 9]
    d0, s0, n = merge_runs(d, s)
    assert d0.tolist() == [10, 28, 5]
    assert s0.tolist() == [100, 5, 9]
    assert n.tolist() == [3, 3, 1]
    # a turn inside a run splits it
    d0, s0, n = merge_runs([1, 2, 3, 2], [5, 6, 7, 6])
    assert n.sum() == 4 and n.tolist()[0] == 3


def test_extents_cover_every_byte_once():
    lay = muse_layout()
    rng = np.random.default_rng(0)
    src = lay.gpu_store()
    dst, _ = SlotStore.host_like(lay, 1 << 30, {FA: 1000, WIN: 300})
    for order in ("runs", "shuffled"):
        sd = np.arange(200, 0, -1)
        dd = np.arange(200)
        if order == "shuffled":
            p = rng.permutation(200)
            sd, dd = sd[p], dd[p]
        da, sa, nb = extents(dst, {FA: dd, WIN: dd[:96]}, src, {FA: sd, WIN: sd[:96]})
        assert int(nb.sum()) == 200 * (1 << 20) + 96 * 3670016
        # every destination byte range maps to the source block's matching range
        for d_addr, s_addr, n in zip(da.tolist(), sa.tolist(), nb.tolist()):
            for lg, pools in dst.groups.items():
                for (db, dsb), (sb, ssb) in zip(pools, src.groups[lg]):
                    if db <= d_addr < db + dsb * dst.num_slots[lg]:
                        k0, off = divmod(d_addr - db, dsb)
                        assert off == 0 and n % dsb == 0 and (s_addr - sb) % ssb == 0
    with pytest.raises(ValueError):
        extents(dst, {FA: [0, -1]}, src, {FA: [3, 4]})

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
"""Increment 2's ctx duplicate counter on the real CtxPool and directory
(ctx_fakes.World), the rank's reuse tree as the C++ image walks it (ctx_fakes.ReuseTree): the stats line's
tree_bytes / tree_win_bytes (the GPU pool groups' evictable pages), and every DUP_EVERY_S up to DUP_CHAINS chains handed
off just before walked in the tree -- one a gap after a launch, drop_committed_blocks with no range (nothing dropped;
probe_reuse without it) -- and their tree prefixes' host-owned prefixes asked of the directory (`host_prefix`, from the
directory thread): tree_host_dup_bytes = the share of their tree blocks the host holds too x tree_bytes, with the
sample behind it. A chain gone from the tree, or one the host does not hold (its generation rank still does), adds no
duplicate. A hand-off copies its key only while the coming window needs one (at most DUP_CHAINS a window, from about
DUP_CHAINS hand-offs before it at the last window's rate). The chain key is the chain as KVCacheManagerV2 committed
it, copied."""

__extra_import_path__ = ["."]

import collections
import sys

import numpy as np
import pytest

pytest.importorskip("xxhash")
from ctx_fakes import FA, WIN, ReuseTree, World, chain  # noqa: E402

pytestmark = pytest.mark.cpu_only

from tensorrt_llm._torch.pyexecutor.kv_pool import ctx_side as kc  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_pool import protocol as kp  # noqa: E402

H = kp.HASH_BYTES
MIB = 1 << 20


def head(sample):
    """The host split of a tree sample (the keys it had before the owner split)."""
    return {k: sample[k] for k in ("chains", "tree_blocks", "dup_blocks", "age_s")}


def keyed(hashes, n):
    keys = [bytes(h) for h in hashes[:n]]
    return lambda: ("scope", keys, n)


def host_prefix_answers(w, status="ok"):
    """The directory's host_prefix answered from its tables (leading blocks in rows the host owns, OWNED), until the
    directory carries the op; the lengths of every question asked."""
    real = w.directory.request
    asked = []

    def request(op, payload=b"", **fields):
        if op != "host_prefix":
            return real(op, payload, **fields)
        asked.append(list(fields["lengths"]))
        if status != "ok":
            return {"status": status}, b""
        assert len(payload) == sum(fields["lengths"]) * H
        host, off = [], 0
        for n in fields["lengths"]:
            got, k = payload[off : off + n * H], 0
            off += n * H
            for s, used in w.d._walk(got, n):
                if s.owner != kp.HOST or s.state != kp.OWNED:
                    break
                k += used
            host.append(k)
        return {"status": "ok", "host": host}, b""

    w.directory.request = request
    return asked


def stored(w, tree):
    """Three hand-offs with their keys: c (4 blocks, landed, then gone from the tree), a (6, landed: the host owns it),
    b (6, not landed: its generation rank holds it, no host copy); the tree as the manager committed them."""
    a, b, c = chain(6, 1), chain(6, 2), chain(4, 3)
    w.store(c, 4, seed=3, chain_key=keyed(c, 4))
    w.store(a, 6, seed=1, chain_key=keyed(a, 6))
    w.store(b, 6, seed=2, land=False, chain_key=keyed(b, 6))
    for hashes, n in ((c, 4), (a, 6), (b, 6)):
        tree.commit([bytes(h) for h in hashes[:n]])
    assert tree.evict(4) == 4 and len(tree.nodes) == 12  # c, the oldest, left the tree
    return a, b, c


def test_the_tree_sample_counts_the_tree_blocks_the_host_holds_too():
    t = [100.0]
    w = World(clock=lambda: t[0])
    try:
        tree = ReuseTree()
        asked = host_prefix_answers(w)
        stored(w, tree)
        w.pool.note_iteration(tree, tree.LEVEL, 1)
        line = w.pool.stats()
        assert (line["tree_bytes"], line["tree_win_bytes"]) == (
            12 * MIB,
            6 * MIB,
        )  # 12 evictable pages a group
        assert (
            line["tree_host_dup_bytes"] is None and line["tree_host_dup_sample"] is None
        )  # no sample yet
        w.pool.after_launch(tree, tree.LEVEL)
        assert tree.calls == []  # not before DUP_EVERY_S
        t[0] += kc.DUP_EVERY_S
        for _ in range(3):  # one chain walked a gap
            w.pool.after_launch(tree, tree.LEVEL)
        # each chain walked (nothing dropped), then probed for the point whose window the tree holds
        assert [c[0] for c in tree.calls] == ["walk", "probe"] * 3
        assert all(c[3] == [] for c in tree.calls if c[0] == "walk")
        assert len(tree.nodes) == 12  # a walk drops nothing
        assert asked == []  # queued for the directory thread, not asked on the executor thread
        w.pump()
        assert asked == [[6, 6]]  # a and b (c is gone from the tree: nothing of it is asked)
        line = w.pool.stats()
        assert head(line["tree_host_dup_sample"]) == {
            "chains": 2,
            "tree_blocks": 12,
            "dup_blocks": 6,
            "age_s": 0.0,
        }
        assert (
            line["tree_host_dup_bytes"] == 6 * MIB
        )  # half the tree's blocks: a's, whose host copy landed
        assert (
            line["tree_gen_dup_bytes"] is None
        )  # this stand-in directory answers the host split alone
        assert w.pool.counts["dup_samples"] == 1 and w.pool.hook_ms["dup"].quantiles()["n"] == 3
        w.pool.after_launch(tree, tree.LEVEL)
        assert len(tree.calls) == 6  # the next window starts DUP_EVERY_S later
    finally:
        w.close()


def test_the_real_directory_answers_the_tree_sample_s_question():
    """End to end, the directory's own host_prefix (no stand-in): the same three hand-offs -- c gone from the tree, a
    landed (the host owns it), b not landed (its generation rank holds it) -- give the same sample, asked once."""
    if "host_prefix" not in kp.MESSAGES:
        pytest.skip("this directory has no host_prefix")
    t = [100.0]
    w = World(clock=lambda: t[0])
    try:
        tree = ReuseTree()
        stored(w, tree)
        w.pool.note_iteration(tree, tree.LEVEL, 1)
        t[0] += kc.DUP_EVERY_S
        for _ in range(3):
            w.pool.after_launch(tree, tree.LEVEL)
        w.pump()
        line = w.pool.stats()
        assert head(line["tree_host_dup_sample"]) == {
            "chains": 2,
            "tree_blocks": 12,
            "dup_blocks": 6,
            "age_s": 0.0,
        }
        assert line["tree_host_dup_bytes"] == 6 * MIB and w.pool.counts["dup_query_failed"] == 0
        assert (w.d.counts["host_prefix_queries"], w.d.counts["host_prefix_chains"]) == (1, 2)
    finally:
        w.close()


@pytest.mark.parametrize("cap", [None, 8], ids=["one_query", "a_query_a_chain"])
def test_the_real_directory_splits_the_tree_by_who_else_holds_each_block(monkeypatch, cap):
    """The ledger's owner split, end to end: a landed (the host holds its blocks and its end's window), b not landed
    (its generation rank holds its blocks; its window the host owns), d whose pool rows went while the tree kept it
    (no one else holds it: the one real loss) -- tree_host / gen / private_only bytes each a third of the tree, the
    window tree's windows at a's and b's ends held by the host, d's by no one; nothing in flight."""
    if "host_prefix" not in kp.MESSAGES:
        pytest.skip("this directory has no host_prefix")
    if (
        cap is not None
    ):  # the context rank's queries hold at most `cap` blocks each (the directory's cap stays)
        monkeypatch.setattr(kc, "HOST_PREFIX_BLOCKS", cap)
    t = [100.0]
    w = World(clock=lambda: t[0])
    try:
        tree = ReuseTree()
        a, b = chain(6, 1), chain(6, 2)
        d = chain(6, 4)
        w.store(a, 6, seed=1, chain_key=keyed(a, 6))
        w.store(b, 6, seed=2, land=False, chain_key=keyed(b, 6))
        w.store(d, 6, seed=4, chain_key=keyed(d, 6))
        w.d._void(w.unit(d, 6), "evicted")  # the pool lost d; the tree still holds it
        for hashes in (a, b, d):
            tree.commit([bytes(h) for h in hashes[:6]])
        w.pool.note_iteration(tree, tree.LEVEL, 1)
        t[0] += kc.DUP_EVERY_S
        for _ in range(3):
            w.pool.after_launch(tree, tree.LEVEL)
        w.pump()
        line = w.pool.stats()
        sample = line["tree_host_dup_sample"]
        assert w.pool.counts["dup_queries"] == (
            1 if cap is None else 3
        )  # (8 blocks a query: one 6-block chain each)
        assert (
            sample["chains"],
            sample["tree_blocks"],
            sample["dup_blocks"],
            sample["gen_blocks"],
            sample["victim_blocks"],
            sample["inflight_blocks"],
            sample["none_blocks"],
        ) == (3, 18, 6, 6, 0, 0, 6)
        assert sample["gen_ranks"] == {"g/0": 6}
        third = line["tree_bytes"] // 3
        assert (
            line["tree_host_dup_bytes"]
            == line["tree_gen_dup_bytes"]
            == line["tree_private_only_bytes"]
            == third
        )
        assert sample["none_by"] == {
            "pool_eviction": 6
        }  # why: the pool evicted d's rows (a newer directory says)
        assert line["tree_private_only_by_reason"] == {"pool_eviction": third}
        assert (
            line["tree_inflight_bytes"]
            == line["tree_win_inflight_bytes"]
            == line["tree_victim_dup_bytes"]
            == 0
        )
        win = w.pool._win_reach
        assert (sample["win_chains"], sample["win_blocks"]) == (3, 3 * win)
        assert (
            sample["win_host_blocks"],
            sample["win_gen_blocks"],
            sample["win_inflight_blocks"],
            sample["win_none_blocks"],
        ) == (2 * win, 0, 0, win)
        assert line["tree_win_private_only_bytes"] == line["tree_win_bytes"] // 3
    finally:
        w.close()


def test_a_chain_partly_gone_from_the_tree_counts_its_remaining_prefix():
    t = [100.0]
    w = World(clock=lambda: t[0])
    try:
        tree = ReuseTree()
        host_prefix_answers(w)
        a = chain(6, 5)
        w.store(a, 6, seed=5, chain_key=keyed(a, 6))
        tree.commit([bytes(h) for h in a[:6]])
        assert tree.evict(2) == 2  # its last two blocks went
        w.pool.note_iteration(tree, tree.LEVEL, 1)
        t[0] += kc.DUP_EVERY_S
        w.pool.after_launch(tree, tree.LEVEL)
        w.pump()
        line = w.pool.stats()
        assert (
            line["tree_host_dup_sample"]["tree_blocks"] == 4
            and line["tree_host_dup_sample"]["dup_blocks"] == 4
        )
        assert line["tree_host_dup_bytes"] == line["tree_bytes"] == 4 * MIB
    finally:
        w.close()


def test_without_a_walk_the_probe_answers_and_without_either_nothing_is_sampled():
    t = [100.0]
    for has in ("probe", "none"):
        w = World(clock=lambda: t[0])
        try:
            tree = ReuseTree()
            tree.drop_committed_blocks = None  # an image before drop_committed_blocks
            if has == "none":
                tree.probe_reuse = None
            host_prefix_answers(w)
            a = chain(6, 6)
            w.store(a, 6, seed=6, chain_key=keyed(a, 6))
            tree.commit([bytes(h) for h in a[:6]])
            w.pool.note_iteration(tree, tree.LEVEL, 1)
            t[0] += kc.DUP_EVERY_S
            w.pool.after_launch(tree, tree.LEVEL)
            w.pump()
            sample = w.pool.stats()["tree_host_dup_sample"]
            if has == "probe":
                assert [c[0] for c in tree.calls] == ["probe"] and sample["dup_blocks"] == 6
            else:
                assert sample is None and w.pool.counts["dup_unsupported"] == 1
        finally:
            w.close()


def test_a_failed_question_or_key_leaves_no_sample_and_counts_it():
    t = [100.0]
    w = World(clock=lambda: t[0])
    try:
        tree = ReuseTree()
        host_prefix_answers(w, status="unknown")
        a = chain(6, 7)
        w.store(a, 6, seed=7, chain_key=keyed(a, 6))
        w.store(chain(6, 8), 6, seed=8, chain_key=lambda: 1 // 0)
        tree.commit([bytes(h) for h in a[:6]])
        t[0] += kc.DUP_EVERY_S
        w.pool.after_launch(tree, tree.LEVEL)
        w.pump()
        line = w.pool.stats()
        assert line["tree_host_dup_sample"] is None and line["tree_host_dup_bytes"] is None
        assert (w.pool.counts["dup_query_failed"], w.pool.counts["dup_key_errors"]) == (1, 1)
    finally:
        w.close()


def test_a_sample_of_chains_all_gone_from_the_tree_is_no_duplicate():
    t = [100.0]
    w = World(clock=lambda: t[0])
    try:
        tree = ReuseTree()
        asked = host_prefix_answers(w)
        w.store(chain(6, 9), 6, seed=9, chain_key=keyed(chain(6, 9), 6))
        t[0] += kc.DUP_EVERY_S
        w.pool.after_launch(tree, tree.LEVEL)
        w.pump()
        assert asked == [] and w.pool.stats()["tree_host_dup_sample"]["tree_blocks"] == 0
        assert (
            w.pool.stats()["tree_host_dup_bytes"] is None
        )  # no G1b readout yet: no tree bytes to scale
    finally:
        w.close()


def test_a_window_copies_at_most_its_keys_and_the_next_one_copies_only_just_before_it(monkeypatch):
    """At most DUP_CHAINS key copies a window: the first window (no rate yet) takes the first hand-offs; its start
    sets the next window's to about DUP_CHAINS hand-offs before it at this window's rate -- every hand-off before that
    copies nothing, and the window takes no more than DUP_CHAINS."""
    monkeypatch.setattr(kc, "DUP_CHAINS", 4)
    t = [100.0]
    w = World(clock=lambda: t[0])
    try:
        built = []

        def counted(hashes, n):
            build = keyed(hashes, n)
            return lambda: (built.append(n), build())[1]

        for i in range(10):  # ten hand-offs, one a second
            hashes = chain(4, 100 + i)
            w.store(hashes, 4, seed=100 + i, chain_key=counted(hashes, 4))
            t[0] += 1.0
        assert (
            len(built) == 4 and len(w.pool._dup_keys) == 4
        )  # four copies, six hand-offs copied nothing
        t[0] = 100.0 + kc.DUP_EVERY_S
        tree = ReuseTree()
        w.pool.after_launch(
            tree, tree.LEVEL
        )  # the window starts: 10 hand-offs in 60 s, 4 keys need 24 s of them
        assert (
            w.pool._dup_from == pytest.approx(t[0] + kc.DUP_EVERY_S - 24.0)
            and w.pool._dup_keys == []
        )
        built.clear()
        early = chain(4, 200)
        w.store(early, 4, seed=200, chain_key=counted(early, 4))
        assert built == []  # before the next window's keys start: no copy
        t[0] = w.pool._dup_from
        for i in range(6):
            hashes = chain(4, 300 + i)
            w.store(hashes, 4, seed=300 + i, chain_key=counted(hashes, 4))
        assert (
            len(built) == 4 and len(w.pool._dup_keys) == 4
        )  # the last ones before the window, four at most
    finally:
        w.close()


# ---------------------------------------------------------------------------------------------------------------
# the chain key: what KVCacheManagerV2's try_commit_blocks committed


class KeyManager:
    """KVCacheManagerV2's reuse helpers as try_commit_blocks calls them: the C++ backend's token view (a numpy int32
    array of the prompt and the first output token), the augmentation's slice, the salt of a cache_salt."""

    def __init__(self, reuse=True, publish=True, tokens_per_block=4):
        self.enable_block_reuse = reuse
        self._can_publish_block_reuse = publish
        self.tokens_per_block = tokens_per_block
        self.sources = []

    def _reuse_token_source(self, req):
        view = np.asarray(req.tokens, dtype=np.int32)
        view.flags.writeable = False
        self.sources.append(view)
        return view

    def _augment_tokens_for_block_reuse(self, tokens, req, start=0, end=None):
        end = len(tokens) if end is None else end
        return tokens[start:end] if (start, end) != (0, len(tokens)) else tokens

    @staticmethod
    def _derive_reuse_salt(cache_salt):
        return None if cache_salt is None else len(cache_salt)


def request(prompt, salt=None, lora=None, **kw):
    attrs = dict(
        tokens=list(range(1000, 1000 + prompt + 1)),
        prompt_len=prompt,
        cache_salt=salt,
        lora_task_id=lora,
        is_dummy_request=False,
    )
    attrs.update(kw)
    return type("Req", (), attrs)()


@pytest.fixture
def scope_type(monkeypatch):
    """The C++ binding's ReuseScope (the CPU harness stands in a tuple for it)."""
    scope = collections.namedtuple("ReuseScope", "lora_id salt")
    monkeypatch.setattr(
        sys.modules["tensorrt_llm.runtime.kv_cache_manager_v2"], "ReuseScope", scope, raising=False
    )
    return scope


def test_the_chain_key_is_the_chain_as_committed_its_tokens_copied(scope_type):
    kvm = KeyManager()
    scope, tokens, blocks = kc.chain_key(kvm, request(18, salt="abc", lora=7))
    assert scope == scope_type(lora_id=7, salt=3) and blocks == 4
    assert list(tokens) == list(
        range(1000, 1018)
    )  # the prompt only: [0, prompt_len), not the output token
    assert isinstance(tokens, np.ndarray) and not np.shares_memory(
        tokens, kvm.sources[-1]
    )  # copied: the view dies
    listed = KeyManager()
    listed._reuse_token_source = lambda req: list(req.tokens)  # the Python backend's list
    _scope, tokens, blocks = kc.chain_key(listed, request(9))
    assert tokens == list(range(1000, 1009)) and blocks == 2


@pytest.mark.parametrize(
    "case", ("reuse_off", "not_published", "dummy", "no_full_block", "no_helpers")
)
def test_the_chain_key_is_none_while_the_manager_commits_nothing(case, scope_type):
    kvm = KeyManager(reuse=case != "reuse_off", publish=case != "not_published")
    req = request(3 if case == "no_full_block" else 18, is_dummy_request=case == "dummy")
    if case == "no_helpers":
        kvm = type("Bare", (), {"enable_block_reuse": True, "tokens_per_block": 4})()
    assert kc.chain_key(kvm, req) is None


def test_the_readout_names_the_pool_groups_by_layer_group_even_when_both_carry_a_window():
    """Muse Spark's manager reports a window for both pool groups' life cycles (its full-attention one too): the
    readout names the pool group of the layout's full-attention layer group "fa" and the window one's "window" all
    the same -- by layer group, never by window size -- so tree_bytes and tree_win_bytes are there (the change named
    them pg0 / pg1, and the ctx line's tree fields were None every time)."""
    t = [100.0]
    w = World(clock=lambda: t[0])
    try:
        tree = ReuseTree()
        tree._stats_life_cycle_metadata = lambda: {
            FA: (tree.FA_PG, 262144, "attention"),
            WIN: (tree.WIN_PG, 2048, "attention"),
        }
        a = chain(6, 9)
        w.store(a, 6, seed=9, chain_key=keyed(a, 6))
        tree.commit([bytes(h) for h in a[:6]])
        w.pool.note_iteration(tree, tree.LEVEL, 1)
        # Muse Spark's shape: the layout's full-attention layer group (FA, window None) is pool group 0, the big pool
        # of 1 MiB pages; its window layer group (WIN) pool group 1. "fa" lands on pool group 0, whose bytes are its
        # pages x the FA page size -- never on the window pool (tree_bytes would measure the window tree then).
        assert w.layout.group(FA).window is None and w.layout.group(WIN).window is not None
        assert w.pool._kv_groups == {tree.FA_PG: "fa", tree.WIN_PG: "window"} and tree.FA_PG == 0
        line = w.pool.stats()
        assert w.pool._kv_now["fa"]["evictable_gib"] * (1 << 30) == 6 * tree.slot_bytes[tree.FA_PG]
        assert (line["tree_bytes"], line["tree_win_bytes"]) == (6 * MIB, 3 * MIB)
        t[0] += kc.DUP_EVERY_S
        w.pool.after_launch(tree, tree.LEVEL)
        w.pump()
        line = w.pool.stats()
        assert line["tree_host_dup_bytes"] == 6 * MIB and line["tree_private_only_bytes"] == 0
    finally:
        w.close()


def test_the_sample_goes_to_the_directory_in_bounded_queries():
    """host_prefix_batches: in order, at most HOST_PREFIX_CHAINS chains and HOST_PREFIX_BLOCKS blocks a query."""
    cap = kp.HOST_PREFIX_BLOCKS
    assert kc.host_prefix_batches([]) == []
    assert kc.host_prefix_batches([cap // 2, cap // 2, 1]) == [[0, 1], [2]]
    assert kc.host_prefix_batches([cap, 1, cap - 1]) == [[0], [1, 2]]
    assert kc.host_prefix_batches([1] * (kp.HOST_PREFIX_CHAINS + 1)) == [
        list(range(kp.HOST_PREFIX_CHAINS)),
        [kp.HOST_PREFIX_CHAINS],
    ]

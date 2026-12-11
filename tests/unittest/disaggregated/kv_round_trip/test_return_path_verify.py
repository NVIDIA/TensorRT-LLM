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
"""CPU tests of the return content check (``TRTLLM_KV_ROUND_TRIP_VERIFY``, ``kv_round_trip.return_path_verify``).

Host memory stands in for both sides' pages: the hash, the READY tail block, the CTX-side cut of the return
fragments at the GEN entries, the transport's handling of a mismatch (the return is reported FAILED with detail
``verify_content``), and the identity of the READY and the poll when VERIFY is off. The same check over the
host engines and on GPUs is in ``test_return_path.py`` / ``test_return_path_gpu.py`` /
``test_return_path_worker_gpu.py``.
"""

import collections
import importlib
import itertools
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
from return_path_fakes import (
    ROUND_TRIP_PKG,
    cfg,
    make_request,
    pp4_tep4_layout,
    records,
    transport_return_path,
)

return_path_verify = importlib.import_module(ROUND_TRIP_PKG.__name__ + ".return_path_verify")

pytestmark = pytest.mark.cpu_only

FRAG = 512
LPS = 2
N_STAGES = 4


def _gen_layout(base, gen_slot, frag=FRAG, n_entries=N_STAGES * LPS * 2):
    return [(base, gen_slot, gen_slot, [(i * frag, (i + 1) * frag) for i in range(n_entries)])]


class _Pair:
    """One GEN rank's pages and one CTX stage's pages in host memory, with the stage's return copied."""

    def __init__(self, n_blocks=12, gen_rank=1, stage=2, seed=0):
        rng = np.random.default_rng(seed)
        _s, _d, _z, _o, gen_slot, ctx_slot = pp4_tep4_layout(1, 0, 0, 0, 0, frag=FRAG)
        self.gen = rng.integers(0, 256, size=gen_slot * (n_blocks + 4), dtype=np.uint8)
        self.ctx = np.zeros(ctx_slot * (n_blocks + 4), np.uint8)
        self.gb, self.cb = int(self.gen.ctypes.data), int(self.ctx.ctypes.data)
        self.gp = rng.permutation(n_blocks + 4)[:n_blocks].astype(np.int64)
        cp = rng.permutation(n_blocks + 4)[:n_blocks]
        self.src, self.dst, self.sizes, self.ords, _gs, _cs = pp4_tep4_layout(
            n_blocks, gen_rank, stage, self.gb, self.cb, frag=FRAG, gen_perm=self.gp, ctx_perm=cp
        )
        self.layout = _gen_layout(self.gb, gen_slot)
        self.n_blocks = n_blocks
        self.gen_rank = gen_rank

    def copy(self, dst=None):
        for s, d, z in zip(self.src, self.dst if dst is None else dst, self.sizes):
            self.ctx[d - self.cb : d - self.cb + z] = self.gen[s - self.gb : s - self.gb + z]

    def tail(self, k=-1, include_last=False):
        return return_path_verify.gen_tail(
            self.layout, self.gp, self.n_blocks, k, None, include_last
        )

    def only(self, ordinals):
        """Keep the fragments of ``ordinals`` alone (a return that moved those blocks)."""
        keep = np.isin(self.ords, ordinals)
        self.src, self.dst, self.sizes, self.ords = (
            self.src[keep],
            self.dst[keep],
            self.sizes[keep],
            self.ords[keep],
        )

    def check(self, tail, counts=None):
        counts = collections.Counter() if counts is None else counts
        return return_path_verify.ctx_flow_check(
            tail,
            self.gen_rank,
            self.src,
            self.dst,
            self.sizes,
            lambda key, n: counts.update({key: n}),
        )


# ---- hash ----------------------------------------------------------------------------------------------


def test_hash_is_additive_over_pieces_and_keyed_by_position():
    rng = np.random.default_rng(1)
    buf = rng.integers(0, 256, size=1 << 14, dtype=np.uint8)
    base = int(buf.ctypes.data)
    whole = return_path_verify.hash_pieces([base], [base], [buf.size], [0], 1)
    cuts = np.sort(rng.choice(np.arange(1, buf.size // 8), size=9, replace=False)) * 8
    starts = np.concatenate([[0], cuts])
    sizes = np.diff(np.concatenate([starts, [buf.size]]))
    pieces = return_path_verify.hash_pieces(
        base + starts, base + starts, sizes, np.zeros(sizes.size), 1
    )
    assert pieces[0] == whole[0]
    # Two groups add up to the whole as well.
    two = return_path_verify.hash_pieces(
        base + starts, base + starts, sizes, np.arange(sizes.size) % 2, 2
    )
    assert two.sum(dtype=np.uint64) == whole[0]  # wrapping sum
    # The same words keyed at other positions hash differently.
    shifted = return_path_verify.hash_pieces([base], [base + 8], [buf.size], [0], 1)
    assert shifted[0] != whole[0]


def test_hash_splits_long_pieces_and_batches_the_same(monkeypatch):
    rng = np.random.default_rng(2)
    buf = rng.integers(0, 256, size=1 << 13, dtype=np.uint8)
    base = int(buf.ctypes.data)
    starts = np.arange(0, buf.size, 1024, dtype=np.int64)
    sizes = np.full(starts.size, 1024, np.int64)
    groups = np.arange(starts.size) % 3
    ref = return_path_verify.hash_pieces(base + starts, base + starts, sizes, groups, 3)
    monkeypatch.setattr(
        return_path_verify, "_CHUNK_WORDS", 16
    )  # 128-byte pieces, 16 words per batch
    assert np.array_equal(
        return_path_verify.hash_pieces(base + starts, base + starts, sizes, groups, 3), ref
    )


def test_hash_refuses_unaligned_pieces():
    buf = np.zeros(64, np.uint8)
    base = int(buf.ctypes.data)
    with pytest.raises(ValueError):
        return_path_verify.hash_pieces([base + 4], [base + 4], [8], [0], 1)
    with pytest.raises(ValueError):
        return_path_verify.hash_pieces([base], [base], [12], [0], 1)
    assert return_path_verify.hash_pieces([base], [base], [0], [0], 1)[0] == 0


# ---- sample, tail --------------------------------------------------------------------------------------


def test_sample_spreads_over_prompt_blocks_with_a_page_and_skips_the_last():
    pages = np.arange(20, dtype=np.int64)
    pages[[3, 7]] = -1
    assert return_path_verify.sample_ordinals(pages, 20, -1).tolist() == [
        o for o in range(19) if o not in (3, 7)
    ]
    four = return_path_verify.sample_ordinals(pages, 20, 4)
    assert four.size == 4 and four[0] == 0 and four[-1] == 18 and 19 not in four
    assert return_path_verify.sample_ordinals(pages, 20, 0).size == 0
    assert return_path_verify.sample_ordinals(pages, 1, -1).size == 0
    assert return_path_verify.sample_ordinals(None, 20, 4).size == 0
    # Only the prompt blocks: pages past n_prompt_blocks are decode blocks.
    assert return_path_verify.sample_ordinals(pages, 5, -1).tolist() == [0, 1, 2]
    # The last prompt block when no decode step writes it any more (a READY that is not early).
    assert return_path_verify.sample_ordinals(pages, 20, -1, include_last=True).tolist() == [
        o for o in range(20) if o not in (3, 7)
    ]
    assert return_path_verify.sample_ordinals(pages, 20, 4, include_last=True)[-1] == 19
    assert return_path_verify.sample_ordinals(pages, 1, -1, include_last=True).tolist() == [0]
    assert return_path_verify.sample_ordinals(pages, 5, -1, include_last=True).tolist() == [
        0,
        1,
        2,
        4,
    ]


def test_tail_roundtrip_and_malformed_block():
    tail = return_path_verify.pack_tail([1, 2], [0x1000, 0x2000], [64, 128], [5, 2**64 - 1])
    e = return_path_verify.unpack_tail(tail)
    assert e["ordinal"].tolist() == [1, 2] and e["hash"].tolist() == [5, 2**64 - 1]
    assert return_path_verify.unpack_tail(b"") is None
    assert return_path_verify.unpack_tail(b"\x00" * 16) is None
    with pytest.raises(ValueError):
        return_path_verify.unpack_tail(tail[1:])
    # Unhashed entries follow the hashed ones; the flags ride in the trailer.
    tail = return_path_verify.pack_tail(
        [1], [0x1000], [64], [5], ([3, 3], [0x3000, 0x3040], [64, 64]), return_path_verify.FLAG_ALL
    )
    hashed, unhashed, flags = return_path_verify.unpack_tail_parts(tail)
    assert hashed["ordinal"].tolist() == [1] and hashed["hash"].tolist() == [5]
    assert unhashed["ordinal"].tolist() == [3, 3] and unhashed["addr"].tolist() == [0x3000, 0x3040]
    assert flags == return_path_verify.FLAG_ALL
    assert return_path_verify.unpack_tail(tail)["ordinal"].tolist() == [1]


def test_tail_survives_the_ready_with_and_without_a_deadline():
    tail = return_path_verify.pack_tail([0], [0x1000], [64], [123])
    for ms in (0, 2500):
        r = records.unpack_ready(
            records.pack_ready(5, 1, 100, 4, 0, "gen", "", b"\x07" * 8 + tail, deadline_ms=ms)
        )
        assert r["deadline_ms"] == ms and r["tail"][8:] == tail


# ---- CTX check -----------------------------------------------------------------------------------------


def test_landed_return_matches_on_the_stage_entries():
    pair = _Pair()
    pair.copy()
    counts = collections.Counter()
    check = pair.check(pair.tail(), counts)
    assert check is not None
    # Each sampled block has one entry per (layer, kv) of every stage; this stage receives LPS * 2 of them.
    assert check.expect.size == (pair.n_blocks - 1) * LPS * 2
    assert counts["verify_content_partial"] == 0
    assert return_path_verify.ctx_mismatches(check, None).size == 0


@pytest.mark.parametrize("ordinal", [0, 5])
def test_a_corrupted_landed_byte_names_its_block(ordinal):
    pair = _Pair()
    pair.copy()
    check = pair.check(pair.tail())
    frag = int(np.flatnonzero(pair.ords == ordinal)[1])
    pair.ctx[pair.dst[frag] - pair.cb + 77] ^= 0x01
    assert return_path_verify.ctx_mismatches(check, None).tolist() == [ordinal]


def test_bytes_landed_at_the_wrong_place_mismatch():
    pair = _Pair()
    dst = pair.dst.copy()
    a, b = np.flatnonzero(pair.ords == 3)[:2]
    dst[a], dst[b] = dst[b], dst[a]  # the K and V fragments of one layer swapped
    pair.copy(dst)
    check = pair.check(pair.tail())
    assert return_path_verify.ctx_mismatches(check, None).tolist() == [3]


def test_words_moved_inside_one_entry_mismatch():
    pair = _Pair()
    pair.copy()
    check = pair.check(pair.tail())
    frag = int(np.flatnonzero(pair.ords == 6)[2])
    words = pair.ctx[pair.dst[frag] - pair.cb :][: pair.sizes[frag]].view(np.uint64)
    assert words[1] != words[4]
    before = int(words.sum(dtype=np.uint64))
    words[[1, 4]] = words[[4, 1]]  # the same words, two of them at each other's place
    assert int(words.sum(dtype=np.uint64)) == before  # a plain sum of the words would not see it
    assert return_path_verify.ctx_mismatches(check, None).tolist() == [6]


def test_an_unsampled_block_is_not_checked():
    pair = _Pair()
    pair.copy()
    tail = pair.tail(k=2)  # blocks 0 and n - 2
    check = pair.check(tail)
    assert sorted(set(check.ordinals.tolist())) == [0, pair.n_blocks - 2]
    frag = int(np.flatnonzero(pair.ords == 4)[0])
    pair.ctx[pair.dst[frag] - pair.cb] ^= 0xFF
    assert return_path_verify.ctx_mismatches(check, None).size == 0


def test_an_entry_received_in_part_is_counted_and_not_checked():
    pair = _Pair()
    # A CTX rank that receives the first half of every fragment only (heads split over two CTX ranks).
    pair.sizes = pair.sizes // 2
    pair.copy()
    counts = collections.Counter()
    assert pair.check(pair.tail(), counts) is None
    assert counts["verify_content_partial"] == (pair.n_blocks - 1) * LPS * 2
    assert counts["verify_content_uncovered"] == 1


def test_fragments_across_entries_are_cut_at_the_bounds():
    pair = _Pair()
    # The stage's LPS * 2 fragments of each block are one GEN run; give them as one fragment per block.
    n = LPS * 2
    src = pair.src.reshape(-1, n)
    dst = pair.dst.reshape(-1, n)
    assert np.all(np.diff(src, axis=1) == FRAG)
    # Contiguous on the GEN side only when the CTX side is contiguous too: land them as one run each.
    pair.dst = (dst[:, :1] + np.arange(n) * FRAG).reshape(-1)
    pair.copy()
    merged = SimpleNamespace(src=src[:, 0], dst=pair.dst.reshape(-1, n)[:, 0], sizes=FRAG * n)
    check = return_path_verify.ctx_flow_check(
        pair.tail(),
        pair.gen_rank,
        merged.src,
        merged.dst,
        np.full(merged.src.size, merged.sizes),
        lambda k, v: None,
    )
    assert check is not None and check.expect.size == (pair.n_blocks - 1) * n
    assert return_path_verify.ctx_mismatches(check, None).size == 0


def test_a_flow_without_a_tail_is_counted():
    pair = _Pair()
    counts = collections.Counter()
    assert pair.check(b"", counts) is None and counts["verify_content_no_tail"] == 1


# ---- transport -----------------------------------------------------------------------------------------


def _bare_ctx(verify, results):
    """A CTX ReturnPathTransport without engine threads: ``native_ctx.poll`` returns ``results`` once."""
    t = transport_return_path.ReturnPathTransport.__new__(transport_return_path.ReturnPathTransport)
    t.role, t.instance_rank, t.device_id, t._cuda = "ctx", 0, 0, False
    t._verify = verify
    t._content_blocks = -1 if verify else 0
    t._content_errors_logged = t._content_unexplained_logged = 0
    t._host_hash_noted = False
    t._lock = threading.Lock()
    t._dest, t._content, t._late = {}, {}, []
    t.counters = collections.defaultdict(int)
    t._clock = time.monotonic
    t._last_log = t._clock()
    t.cfg = cfg()
    pending = [list(results)]
    t.native_ctx = SimpleNamespace(
        poll=lambda: pending.pop() if pending else [], alive=lambda: True
    )
    return t


def _parked(pair, tail, flow=9):
    return transport_return_path._ParkedFlow(b"id", flow, pair.gen_rank, None, 0.0, tail)


def _meta(pair):
    return records.ReturnMeta(
        rid=7,
        gen_rank=pair.gen_rank,
        ordinals=np.arange(pair.n_blocks),
        src_ptrs=pair.src,
        dst_ptrs=pair.dst,
        sizes=pair.sizes,
        gen_device_id=0,
    )


@pytest.mark.parametrize("corrupt", [False, True])
def test_ctx_poll_fails_a_return_whose_content_differs(corrupt):
    pair = _Pair()
    pair.copy()
    t = _bare_ctx(True, [(7, 1, "")])
    dest = object()
    t._dest[7] = dest
    t._note_content(_parked(pair, pair.tail()), 7, _meta(pair))
    if corrupt:
        pair.ctx[pair.dst[0] - pair.cb] ^= 0x80
    out = t.ctx_poll()
    if corrupt:
        assert out == [(7, records.CtxStatus.FAILED, dest, "verify_content")]
        assert t.counters["verify_content_mismatch"] == 1
        assert t.counters["ctx_failed_verify_content"] == 1
    else:
        assert out == [(7, records.CtxStatus.DONE, dest, "")]
        assert t.counters["verify_content_mismatch"] == 0
        assert t.counters["verify_content_flows"] == 1
    assert not t._content


def test_ctx_poll_fails_a_return_whose_hash_cannot_be_computed(monkeypatch):
    pair = _Pair()
    pair.copy()
    t = _bare_ctx(True, [(7, 1, "")])
    t._dest[7] = dest = object()
    t._note_content(_parked(pair, pair.tail()), 7, _meta(pair))

    def boom(check, device):
        raise RuntimeError("no device")

    monkeypatch.setattr(transport_return_path, "ctx_mismatches", boom)
    assert t.ctx_poll() == [(7, records.CtxStatus.FAILED, dest, "verify_content_error")]
    assert t.counters["verify_content_errors"] == 1
    assert t.counters["verify_content_flows"] == 0
    assert t.counters["verify_content_mismatch"] == 0


def test_ctx_poll_of_a_failed_return_does_not_hash():
    pair = _Pair()
    t = _bare_ctx(True, [(7, 2, "copy_failed")])
    t._dest[7] = dest = object()
    t._note_content(_parked(pair, pair.tail()), 7, _meta(pair))
    assert t.ctx_poll() == [(7, records.CtxStatus.FAILED, dest, "copy_failed")]
    assert t.counters["verify_content_flows"] == 0 and not t._content


def test_ctx_abort_forgets_the_content_check():
    pair = _Pair()
    t = _bare_ctx(True, [])
    t._parked, t._busy, t._unready = {}, [], []
    t.native_ctx = SimpleNamespace(abort=lambda rid: None, alive=lambda: True)
    t._note_content(_parked(pair, pair.tail()), 7, _meta(pair))
    assert 7 in t._content
    t.ctx_abort(7)
    assert not t._content


def test_ctx_poll_with_verify_off_ignores_the_content():
    pair = _Pair()
    pair.copy()
    pair.ctx[pair.dst[0] - pair.cb] ^= 0x80
    t = _bare_ctx(False, [(7, 1, "")])
    t._dest[7] = dest = object()
    assert t.ctx_poll() == [(7, records.CtxStatus.DONE, dest, "")]
    assert not any(k.startswith("verify_content") for k in t.counters)


def _bare_gen(verify, blocks=-1, layout=None):
    t = transport_return_path.ReturnPathTransport.__new__(transport_return_path.ReturnPathTransport)
    t.role, t.instance_rank, t.device_id, t._cuda = "gen", 1, 0, False
    t._verify = verify
    t._content_blocks = blocks if verify else 0
    t._content_layout_fn = None
    t._content_layout = None
    t._content_errors_logged = 0
    t._host_hash_noted = False
    t._lock = threading.Lock()
    t.counters = collections.defaultdict(int)
    t._gen_core = None
    t._flow_ids = itertools.count(1)
    t._peers = {("ctx", 0): SimpleNamespace(peer_id=3, epoch=11)}
    sent = []
    t.native_gen = SimpleNamespace(
        submit=lambda rid, peer, flow, payload: sent.append(payload), alive=lambda: True
    )
    if layout is not None:
        t.set_content_layout(lambda: layout)
    return t, sent


def _request(pair):
    req = make_request(7, pair.gen_rank, pair.n_blocks, deadline_ms=900)
    req.fa_page_indices = pair.gp
    return req


def test_ready_with_verify_off_is_unchanged():
    pair = _Pair()
    req = _request(pair)
    t, sent = _bare_gen(False, layout=pair.layout)
    t.gen_submit(req)
    want = records.pack_ready(
        req.rid,
        req.gen_rank,
        req.n_prompt_tokens,
        req.last_block_valid,
        req.fa_digest,
        req.gen_instance,
        "",
        transport_return_path._FLOW_TAIL.pack(1, 11),
        deadline_ms=req.deadline_ms,
    )
    assert sent == [want]
    assert not any(k.startswith("verify_content") for k in t.counters)


def test_ready_with_verify_carries_the_hashes_the_ctx_checks():
    pair = _Pair()
    pair.copy()
    t, sent = _bare_gen(True, blocks=3, layout=pair.layout)
    t.gen_submit(_request(pair))
    assert t.counters["verify_content_sent"] == 1
    r = records.unpack_ready(sent[0])
    assert r["deadline_ms"] == 900
    tail = r["tail"][transport_return_path._FLOW_TAIL.size :]
    check = pair.check(tail)
    # Not an early READY: the last prompt block is sampled too.
    assert sorted(set(check.ordinals.tolist())) == [0, 6, pair.n_blocks - 1]
    assert return_path_verify.ctx_mismatches(check, None).size == 0
    frag = int(np.flatnonzero(pair.ords == pair.n_blocks - 1)[0])
    pair.ctx[pair.dst[frag] - pair.cb + 9] ^= 0x10
    assert return_path_verify.ctx_mismatches(check, None).tolist() == [pair.n_blocks - 1]


@pytest.mark.parametrize("early,stable", [(False, False), (True, False), (True, True)])
def test_a_one_block_prompt_is_checked_unless_a_decode_step_can_still_write_it(early, stable):
    pair = _Pair(n_blocks=1)
    pair.copy()
    t, sent = _bare_gen(True, blocks=4, layout=pair.layout)
    req = _request(pair)
    req.early, req.last_block_stable = early, stable
    t.gen_submit(req)
    tail = records.unpack_ready(sent[0])["tail"][transport_return_path._FLOW_TAIL.size :]
    assert t.counters["verify_content_sent"] == 1
    counts = collections.Counter()
    check = pair.check(tail, counts)
    if early and not stable:
        # Listed without a hash: the CTX counts the flow and its bytes, and why they are not checked.
        assert t.counters["verify_content_last_block_unhashed"] == 1
        assert check is None
        assert counts["verify_content_uncovered_last_block"] == 1
        assert counts["verify_content_last_block_flows"] == 1
        assert counts["verify_content_last_block_bytes"] == int(pair.sizes.sum())
        assert counts["verify_content_uncovered"] == 0
        return
    assert t.counters["verify_content_last_block_unhashed"] == 0
    assert check.ordinals.tolist() == [0] * (LPS * 2)
    assert return_path_verify.ctx_mismatches(check, None).size == 0
    pair.ctx[pair.dst[0] - pair.cb + 8] ^= 0x04
    assert return_path_verify.ctx_mismatches(check, None).tolist() == [0]


# ---- every landed byte is accounted for (``all``) -----------------------------------------------------


def _accounted(pair, tail):
    """(check, counts), asserting that every fragment byte of the flow is in exactly one class."""
    counts = collections.Counter()
    check = pair.check(tail, counts)
    checked = int(check.size.sum()) if check is not None else 0
    classes = (
        checked
        + counts["verify_content_partial_bytes"]
        + counts["verify_content_last_block_bytes"]
        + counts["verify_content_unentered_bytes"]
    )
    assert classes == int(pair.sizes.sum())
    return check, counts


def _add_stray_fragment(pair):
    """A fragment that reads a GEN slot no prompt block of the table uses (a defect of a plan or a layout)."""
    spare = int(np.setdiff1d(np.arange(pair.n_blocks + 4), pair.gp)[0])
    pair.src = np.append(pair.src, pair.gb + spare * pair.layout[0][1])
    pair.dst = np.append(pair.dst, pair.dst[-1])
    pair.sizes = np.append(pair.sizes, FRAG)


def test_an_early_ready_checks_every_block_but_an_unstable_last_one_and_counts_that_one():
    pair = _Pair()
    pair.copy()
    check, counts = _accounted(pair, pair.tail(include_last=False))
    assert sorted(set(check.ordinals.tolist())) == list(range(pair.n_blocks - 1))
    last = pair.ords == pair.n_blocks - 1
    assert counts["verify_content_last_block_flows"] == 1
    assert counts["verify_content_last_block_bytes"] == int(pair.sizes[last].sum())
    assert counts["verify_content_uncovered"] == counts["verify_content_unentered_flows"] == 0
    assert counts["verify_content_uncovered_last_block"] == 0
    # A decode write into the last block's slots is not compared (the context side never reads it) ...
    pair.ctx[pair.dst[np.flatnonzero(last)[0]] - pair.cb + 16] ^= 0x01
    assert return_path_verify.ctx_mismatches(check, None).size == 0
    # ... and every other block is.
    pair.ctx[pair.dst[np.flatnonzero(pair.ords == pair.n_blocks - 2)[0]] - pair.cb] ^= 0x01
    assert return_path_verify.ctx_mismatches(check, None).tolist() == [pair.n_blocks - 2]


def test_a_stable_last_block_is_checked_with_the_others():
    pair = _Pair()
    pair.copy()
    check, counts = _accounted(pair, pair.tail(include_last=True))
    assert sorted(set(check.ordinals.tolist())) == list(range(pair.n_blocks))
    assert counts["verify_content_last_block_flows"] == 0
    pair.ctx[pair.dst[np.flatnonzero(pair.ords == pair.n_blocks - 1)[0]] - pair.cb] ^= 0x01
    assert return_path_verify.ctx_mismatches(check, None).tolist() == [pair.n_blocks - 1]


def test_a_return_of_the_last_block_alone_is_uncovered_for_that_reason():
    # An early READY whose chain moved its last prompt block only: the flow is counted under its reason
    # (``verify_content_uncovered_last_block``), not as ``verify_content_uncovered``.
    pair = _Pair()
    pair.only([pair.n_blocks - 1])
    pair.copy()
    check, counts = _accounted(pair, pair.tail(include_last=False))
    assert check is None
    assert counts["verify_content_uncovered_last_block"] == 1
    assert counts["verify_content_uncovered"] == 0
    assert counts["verify_content_last_block_bytes"] == int(pair.sizes.sum())
    # With a stable last block the same return is checked whole.
    check, counts = _accounted(pair, pair.tail(include_last=True))
    assert check is not None and set(check.ordinals.tolist()) == {pair.n_blocks - 1}
    assert counts["verify_content_uncovered_last_block"] == counts["verify_content_uncovered"] == 0


def test_a_suffix_return_is_checked_on_every_moved_block():
    pair = _Pair()
    moved = list(range(5, pair.n_blocks))
    pair.only(moved)
    pair.copy()
    check, counts = _accounted(pair, pair.tail(include_last=False))
    assert sorted(set(check.ordinals.tolist())) == moved[:-1]
    assert counts["verify_content_last_block_flows"] == 1
    assert counts["verify_content_unentered_flows"] == 0


def test_bytes_in_no_entry_are_counted_under_all_only():
    pair = _Pair()
    pair.copy()
    _add_stray_fragment(pair)
    check, counts = _accounted(pair, pair.tail(k=-1, include_last=True))
    assert check is not None
    assert counts["verify_content_unentered_flows"] == 1
    assert counts["verify_content_unentered_bytes"] == FRAG
    # Under ``sample`` the unsampled blocks are in no entry by design: not counted.
    counts = collections.Counter()
    assert pair.check(pair.tail(k=2, include_last=True), counts) is not None
    assert counts["verify_content_unentered_flows"] == 0


def test_a_flow_with_unentered_bytes_and_no_checked_entry_is_uncovered_without_a_reason():
    pair = _Pair()
    pair.only([pair.n_blocks - 1])
    _add_stray_fragment(pair)
    _check, counts = _accounted(pair, pair.tail(include_last=False))
    assert counts["verify_content_uncovered"] == 1
    assert counts["verify_content_uncovered_last_block"] == 0


def test_ctx_logs_a_flow_left_unchecked_without_a_reason(monkeypatch):
    pair = _Pair()
    pair.only([pair.n_blocks - 1])
    logs = []
    monkeypatch.setattr(transport_return_path, "_log", logs.append)
    t = _bare_ctx(True, [])
    # The benign case is counted, not logged.
    t._note_content(_parked(pair, pair.tail(include_last=False)), 7, _meta(pair))
    assert t.counters["verify_content_uncovered_last_block"] == 1 and logs == []
    # An entry received in part leaves the flow unexplained: logged with the rid.
    pair.sizes = pair.sizes // 2
    t._note_content(_parked(pair, pair.tail(include_last=True), flow=10), 8, _meta(pair))
    assert t.counters["verify_content_uncovered"] == 1
    assert len(logs) == 1 and "rid 8" in logs[0] and "verify_content_uncovered" in logs[0]


def test_ready_without_a_layout_has_no_hashes():
    pair = _Pair()
    t, sent = _bare_gen(True)
    t.gen_submit(_request(pair))
    assert t.counters["verify_content_no_layout"] == 1
    assert records.unpack_ready(sent[0])["tail"] == transport_return_path._FLOW_TAIL.pack(1, 11)


@pytest.mark.parametrize("room", [True, False])
def test_a_device_without_room_for_the_hashes_is_counted_and_logged_once(monkeypatch, room):
    """A device without room for a hash batch sets ``verify_content_host_hash`` and logs one line.

    The batch's hashes are then computed on the host; nothing is counted or logged while the device has room.
    """
    logged = []
    monkeypatch.setattr(transport_return_path, "_log", logged.append)
    monkeypatch.setattr(transport_return_path, "device_has_room", lambda device: room)
    t = SimpleNamespace(
        _host_hash_noted=False,
        _cuda=True,
        device_id=3,
        role="gen",
        instance_rank=2,
        counters=collections.Counter(),
    )
    for _ in range(3):
        transport_return_path.ReturnPathTransport._note_host_hash(t)
    assert t.counters["verify_content_host_hash"] == (0 if room else 1)
    assert len(logged) == (0 if room else 1)
    if not room:
        assert "gen rank 2: no device memory for the content hashes" in logged[0]

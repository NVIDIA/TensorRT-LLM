#!/usr/bin/python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Isolated CPU checks. NumPy adapter, not a substitute for the actual GB300 kernels."""

import argparse
import hashlib
import inspect
import itertools
import json
import re
import subprocess
import textwrap
import typing
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np

MODULE = "tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_fp8__sm_10x__default/modeling.py"
BASE = "b6155672f2fe81d47a8e239121daf13e201f6465"
BASE_SHA = "2155a697b7a85f50791cdd1ebae94ae2856013799cf0856ddd8e856041849e60"
PATCHED_SHA = "a7958fc680bf5198aa34e193d6f0be7a1bdcb3142fcd4793be8f76eacfa27d7b"


class Array(np.ndarray):
    device = "cpu"

    def masked_fill_(self, mask, value):
        self[np.broadcast_to(mask, self.shape)] = value

    def to(self, dtype):
        return self.astype(dtype)

    def copy_(self, x):
        self[:] = x

    def long(self):
        return self.astype(np.int64)


def arr(x):
    return np.asarray(x).view(Array)


def load_function(source, name, env):
    lines = source.decode().splitlines(True)
    i = next(i for i, line in enumerate(lines) if re.match(r"\s*def " + name + r"\(", line))
    # These functions are read from a hash-checked checkout. No top-level model imports.
    exec(textwrap.dedent("".join(inspect.getblock(lines[i:]))), env)
    return env[name]


def load_pair(repo):
    head = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"])
    assert head.decode().strip() == BASE
    base = subprocess.check_output(["git", "-C", str(repo), "show", BASE + ":" + MODULE])
    cand = (repo / MODULE).read_bytes()
    assert hashlib.sha256(base).hexdigest() == BASE_SHA
    assert hashlib.sha256(cand).hexdigest() == PATCHED_SHA
    torch = NS(
        Tensor=Array,
        bool=np.bool_,
        int32=np.int32,
        int64=np.int64,
        long=np.int64,
        empty=lambda s, dtype, device: arr(np.empty(s, dtype=dtype)),
        reshape=np.reshape,
        eq=np.equal,
        minimum=np.minimum,
        clamp=lambda t, min: np.maximum(t, min),
        cumsum=lambda t, dim, dtype=None: arr(np.cumsum(t, axis=dim, dtype=dtype)),
        concat=lambda parts, dim: arr(np.concatenate(parts, axis=dim)),
        zeros=lambda s, dtype, device: arr(np.zeros(s, dtype)),
        index_select=lambda t, dim, rows: t.take(rows, axis=dim),
        cat=lambda parts, dim: arr(np.concatenate(parts, axis=dim)),
    )
    return base, cand, torch


def router(logits, topk, output_dtype):
    # A CPU reference, intentionally tie-heavy: renorm ranks lower expert IDs first.
    ids = np.argsort(-logits, axis=1, kind="mergesort")[:, :topk]
    weights = np.exp(logits[np.arange(len(ids))[:, None], ids].astype(np.float64))
    return arr(ids.astype(np.int32)), arr((weights / weights.sum(1)[:, None]).astype(output_dtype))


def packed_window(trace):
    def window(core, experts, x, sf, ids, weights):
        ranks = np.full_like(ids, -1)
        live = ids >= 0
        counts = np.bincount(np.asarray(ids[live]), minlength=core.num_experts)
        tiles = (counts + 127) // 128
        starts = 128 * (np.cumsum(tiles) - tiles)
        packed = np.zeros((128 * sum(tiles), x.shape[1]), dtype=np.float32)
        # Deliberately change atomic assignment order between A and B.
        for e, stop in enumerate(starts):
            ri, ki = np.where(ids == e)
            if not live.all():
                ri, ki = ri[::-1], ki[::-1]
            rank = stop + np.arange(len(ri))
            ranks[ri, ki] = rank
            packed[rank] = x[ri] * np.float32(e + 0.5) + np.float32(e)
        y = np.zeros_like(x)
        for k in range(core.topk):
            ok = live[:, k]
            y[ok] += packed[ranks[ok, k]] * weights[ok, k, None]
        trace.append((ids.copy(), weights.copy(), int(tiles.sum())))
        return y

    return window


def setup_router(source, torch):
    trace = []
    env = dict(
        torch=torch,
        _weights=NS(ExpertWindow=object),
        _MOE_MAX_ROWS=8192,
        _NO_EXPERT=-1,
        cublas_mm=np.matmul,
        renorm_moe_routing_op=router,
        _decode_projection=object(),
        _expert_rows=lambda core, x: (x, None),
        _window_runner=packed_window(trace),
    )
    return load_function(source, "_routed_experts", env), trace


def fake_core(draft):
    return NS(
        _bound=True,
        _draft_bound=draft,
        stream=1,
        q_width=1,
        dense_threshold=8,
        mtp_index_share=True,
        _draft_step_bind=lambda md: (draft, 40),
        _mtp=NS(experts=NS(count=256)),
        token_topk=8,
        compress_ratio=4,
        moe_max_rows=8192,
        prefill_grouped_geom=(2048, 512, 8),
        heads_q=16,
        heads_kv=2,
        head_dim=256,
        quant_mode=1,
        kv_scale_orig_quant=1,
        kv_scale_quant_orig=1,
        mtp_enabled=True,
    )


def forward_fixture(torch):
    # GPU ops are deterministic stand-ins: verify dispatch/gathers/stores, not GQA accuracy.
    def one(source, cut, ctx_lens=(7424,), ng=187, p=4, sparse=True, ready=True, opt=True):
        lens = list(ctx_lens) + [p] * ng
        ctx, rows, n = sum(ctx_lens), sum(lens), len(lens)
        req = arr(np.repeat(np.arange(n), lens))
        acc = arr([1] * len(ctx_lens) + [1 + j % p for j in range(ng)])
        md = NS(
            num_ctx_tokens=ctx,
            num_contexts=len(ctx_lens),
            num_tokens=rows,
            num_seqs=n,
            seq_lens_cuda=arr(lens),
            kv_lens_runtime=arr([4000 if sparse else 2] * n),
            qsa_in_mtp_draft_loop=True,
            qsa_indexer_skip_topk=False,
            qsa_mtp_num_accepted=acc,
            qsa_req_idx_per_token=req,
            qsa_logical_positions=arr(np.arange(rows)),
            qsa_visible_blocks=arr(np.arange(rows) // 4),
            qsa_sequence_lengths=arr(np.ones(rows)),
            qsa_topk_indices=arr(np.zeros((rows, 2), np.int32)),
            qsa_topk_row_starts=arr(np.zeros(rows)),
            qsa_block_table=object(),
            qsa_shared_topk_indices=arr(np.zeros((1, n, 2), np.int32)),
            qsa_shared_topk_visible_blocks=arr(np.zeros((1, n), np.int32)),
            qsa_shared_topk_captured_slots=set(),
            tokens_per_block=32,
        )
        buf = arr(np.arange(rows, dtype=np.float32)[:, None])
        events = []
        draft = NS(kv=object(), index_cache=object(), share_slot=0)
        core = fake_core(draft)

        def score(*args):
            lo, hi, is_ctx, out = args[-4:]
            out[:] = 0
            md.qsa_topk_indices[lo:hi] = buf[lo:hi]
            events.append(("score", lo, hi, is_ctx))

        def index(*args):
            events.append(("store_index", len(args[2])))
            return buf

        def tail(*args, **kwargs):
            m = kwargs.get("expert_mask")
            flags = np.zeros(rows, dtype=bool) if m is None else m[:, 0]
            events.append(("tail", flags.tobytes()))
            out = buf.copy()
            out[flags] = -999
            return out

        env = dict(
            torch=torch,
            tuple=typing.Tuple,
            TrtllmAttentionMetadata=NS,
            _weights=NS(),
            AttentionMetadata=object,
            _draft_positions=lambda pos: (pos, pos, pos),
            _draft_pad_rows=lambda *a: None,
            _mtp_front=lambda *a: (buf, buf, buf),
            _mtp_attention_in=lambda *a: (buf,) * 6,
            _mtp_index_branch=index,
            _store_kv=lambda *a: events.append(("store_kv", len(a[2]))),
            _score_and_select=score,
            _packed_q=lambda _, q: q,
            _sparse_gqa=lambda *a: a[2],
            _MOE_PREFILL_GROUPED_MIN_ROWS=2048,
            prefill_grouped_ready=lambda *a: ready,
            _CALL_CONSTANTS={},
            thop_attention=lambda **kw: kw["q"],
            fused_sigmoid_mul_inplace=lambda *a, **kw: None,
            _mtp_tail=tail,
        )
        env["_verify_rows"] = load_function(source, "_verify_rows", env)
        if cut:
            env["_draft_expert_mask"] = load_function(source, "_draft_expert_mask", env)
        target = NS(
            core=core, _step=NS(fp8_pages=123), step_args=lambda _: {}, _mask_draft_experts=opt
        )
        target._capture_selection = lambda *a: load_function(source, "_capture_selection", env)(
            target, *a
        )
        output = load_function(source, "mtp_forward", env)(target, None, None, buf, buf, buf, md)
        return output, events, md.qsa_shared_topk_indices, md.qsa_shared_topk_visible_blocks

    return one


def dispatch_cases(base, candidate, torch):
    one = forward_fixture(torch)
    cases = [
        {},
        dict(ctx_lens=(2010, 5378, 36)),
        dict(ng=0),
        dict(ctx_lens=(1,)),
        dict(p=3),
        dict(sparse=False),
        dict(ready=False),
        dict(opt=False),
        dict(ng=1, ctx_lens=(3,)),
    ]
    for i, opts in enumerate(cases):
        a, ea, sa, va = one(base, False, **opts)
        b, eb, sb, vb = one(candidate, True, **opts)
        assert ea[:-1] == eb[:-1] and ea[-1][0] == eb[-1][0] == "tail"
        assert (sa.tobytes(), va.tobytes()) == (sb.tobytes(), vb.tobytes())
        keep = np.where(~np.frombuffer(eb[-1][1], dtype=bool))[0]
        assert len(keep) == ((749 if i == 0 else 751) if i < 2 else len(a))
        assert a[keep].tobytes() == b[keep].tobytes()
    return len(cases)


def mask_cases(mask):
    n = 0
    for nc in range(4):
        for lens in itertools.product(range(1, 6), repeat=nc):
            for ng in (0, 1, 3):
                ctx = sum(lens)
                live = ctx + 4 * ng
                backing = arr(np.full(live + 17, -711, np.int32))
                backing[:live] = np.repeat(np.arange(nc + ng), lens + (4,) * ng)
                m = mask(backing[:live], ctx)
                assert m.shape == (live, 1) and m.dtype == np.bool_
                keep = np.r_[np.cumsum(lens, dtype=int) - 1, np.arange(ctx, live)]
                np.testing.assert_array_equal(np.where(~m[:, 0])[0], keep)
                assert np.all(backing[live:] == -711)
                n += 1
    return n


def check_arms(mask, route_a, route_b, trace_a, trace_b, lens, ng, accepted, reqbuf):
    nc, ctx, p = len(lens), sum(lens), 4
    rows = ctx + p * ng
    reqbuf[:rows] = np.repeat(np.arange(nc + ng), list(lens) + [p] * ng)
    req = reqbuf[:rows]
    m = mask(req, ctx)
    core = NS(dp_size=1, topk=8, num_experts=256, moe_max_rows=8192)
    rnd = np.random.RandomState(rows * 3 + nc)
    x = arr(rnd.randint(-3, 4, size=(rows, 5)).astype(np.float32))
    w = arr(rnd.randint(-2, 3, size=(5, 256)).astype(np.float32))
    a = route_a(core, x, w, object())
    b = route_b(core, x, w, object(), pad_mask=m)
    ids, weights, tiles_a = trace_a.pop()
    mids, mweights, tiles_b = trace_b.pop()
    keep = np.r_[np.cumsum(lens) - 1, np.arange(ctx, rows)]
    gather = np.r_[np.cumsum(lens) - 1, ctx + 4 * np.arange(ng) + accepted - 1]
    for left, right in (
        (a[keep], b[keep]),
        (a[gather], b[gather]),
        (ids[keep], mids[keep]),
        (weights, mweights),
    ):
        assert left.tobytes() == right.tobytes()
    assert np.all(mids[m[:, 0]] == -1) and np.all(b[m[:, 0]] == 0)
    removed = int(np.sum(ids >= 0) - np.sum(mids >= 0))
    assert removed == (ctx - nc) * core.topk
    assert tiles_b <= tiles_a
    return dict(
        rows=rows,
        kept=len(keep),
        worker=len(gather),
        assignments_removed=removed,
        a_model_tiles=tiles_a,
        b_model_tiles=tiles_b,
    )


def reuse(saved, then, now):
    k = len(saved)
    fresh = min(k, max(0, now - then))
    old = [i for i in saved if i >= 0]
    out = old[len(old) - min(len(old), k - fresh) :] + list(range(then, then + fresh))
    return out + [-1] * (k - len(out))


def state_replay(capture, worker_rows, mask):
    # Logical fixture: not a GPU KV encoder, compressor, graph or sampler. Two draft turns may
    # reuse logical history but use disjoint physical pools, slot permutations and batch order.
    core = NS(_draft_bound=NS(share_slot=1))
    slots = arr(np.full((2, 5, 3), -713, dtype=np.int32))
    vis = arr(np.full((2, 5), -713, dtype=np.int32))
    backing = arr(np.full(64, -713, dtype=np.int32))
    cache, sizes, last_pages = {}, {}, {}
    state, last_state_slots = {}, {}
    accepted_seen = set()
    for turn, (names, lens, nc, accepted) in enumerate(
        [
            (["X", "Y", "A", "B"], [9, 4, 4, 4], 2, [1, 1, 1, 4]),
            (["Y", "B", "X", "A"], [13, 4, 4, 4], 1, [1, 2, 3, 4]),
        ]
    ):
        n, ctx, total = len(names), sum(lens[:nc]), sum(lens)
        backing[:total] = np.repeat(np.arange(n), lens)
        req = backing[:total]
        m = mask(req, ctx)
        starts = np.cumsum([0] + lens[:-1])
        topk, visible, locations = [], [], []
        pages = {name: (1000 * (turn + 1) + 30 * (n - j)) for j, name in enumerate(names)}
        # The per-conversation checkpoint slots and paged storage remap independently.
        state_slots = {name: 11 + 3 * ((j - turn) % n) for j, name in enumerate(names)}
        if turn:
            previous = state
            state = {state_slots[name]: previous[last_state_slots[name]] for name in names}
            assert all(state[state_slots[name]] == (name, sizes[name]) for name in names)
            cache = {
                (pages[name] + t // 4, t % 4): cache[last_pages[name] + t // 4, t % 4]
                for name in names
                for t in range(sizes[name])
            }
        for i, name in enumerate(names):
            prefix = sizes.get(name, 0)
            for j in range(lens[i]):
                pos = prefix + j
                loc = (pages[name] + pos // 4, pos % 4)
                locations.append(loc)
                cache[loc] = (name, pos, "kv+raw-key+xyz")
                if pos % 4 == 3:
                    assert all(
                        cache[pages[name] + t // 4, t % 4][:2] == (name, t)
                        for t in range(pos - 3, pos + 1)
                    )
                v = (pos + 1) // 4
                # Equal scores take highest block IDs at the cutoff, in ascending block order.
                ids = list(range(max(0, v - 3), v))
                topk.append(ids + [-1] * (3 - len(ids)))
                visible.append(v)
            sizes[name] = prefix + (lens[i] if i < nc else accepted[i])
            state[state_slots[name]] = (name, sizes[name])
        assert len(set(locations)) == total
        md = NS(
            num_seqs=n,
            num_contexts=nc,
            seq_lens_cuda=arr(lens),
            qsa_mtp_num_accepted=arr(accepted),
            qsa_shared_topk_indices=slots,
            qsa_shared_topk_visible_blocks=vis,
            qsa_shared_topk_captured_slots=set(),
        )
        capture(NS(core=core), md, arr(topk), arr(visible))
        assert md.qsa_shared_topk_captured_slots == {1}
        gids = worker_rows(
            arr(lens), arr(accepted), NS(batch_indices_cuda=arr(np.arange(n))), nc, n - nc, 3, ctx
        )
        for i, name in enumerate(names):
            j = starts[i] + (lens[i] if i < nc else accepted[i]) - 1
            assert j == gids[i] and not m[j, 0] and req[j] == i
            assert topk[j] == slots[1, i].tolist() and visible[j] == vis[1, i]
            for step in (1, 2):
                now = (sizes[name] + step) // 4
                assert reuse(slots[1, i], vis[1, i], now) == reuse(topk[j], visible[j], now)
            if i >= nc:
                accepted_seen.add(accepted[i])
        assert np.all(slots[0] == -713) and np.all(slots[1, n:] == -713)
        last_pages, last_state_slots = pages, state_slots
    assert accepted_seen == {1, 2, 3, 4}
    # Counterexample to row-picking before the stores. Distinct A and B pages, same offsets;
    # the first 4-token compression needs all 4 own input rows, not just its anchor/end.
    dense = [2, 5, 7, 11]
    clipped = [0, 0, 0, dense[-1]]
    assert sum(dense) == 25 != sum(clipped) and dense[1] != clipped[1]
    # Same visible count, distinct ordered selections. A following capture cannot borrow B's.
    assert reuse([0, 2, 4], 5, 6) == [2, 4, 5] != reuse([1, 3, 4], 5, 6)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    args = parser.parse_args()
    base, cand, torch = load_pair(args.repo.resolve())
    mask = load_function(cand, "_draft_expert_mask", dict(torch=torch))
    capture = load_function(base, "_capture_selection", dict(torch=torch))
    ra, ta = setup_router(base, torch)
    rb, tb = setup_router(cand, torch)
    stale = arr(np.full(8192, -713, dtype=np.int32))
    cases = [
        ((7424,), 187),
        ((2010, 5378, 36), 187),
        ((7552,), 154),
        ((1, 2, 5, 9), 4),
        ((2, 9, 5, 1), 4),
        ((19,), 2),
    ]
    report = [
        check_arms(mask, ra, rb, ta, tb, lens, ng, 1 + np.arange(ng) % 4, stale)
        for lens, ng in cases
    ]
    eagle = subprocess.check_output(
        ["git", "-C", str(args.repo), "show", BASE + ":tensorrt_llm/_torch/speculative/eagle3.py"]
    )
    gather = load_function(
        eagle, "_step0_gather_ids", dict(torch=torch, Eagle3OneModelSpecMetadata=object)
    )
    state_replay(capture, gather, mask)
    print(
        json.dumps(
            dict(
                status="PASS",
                row_map_cases=mask_cases(mask),
                forward_dispatch_cases=dispatch_cases(base, cand, torch),
                routes=report,
                scope="actual source functions; CPU address/assignment differential; "
                "model tiles from fixture routes only; no GPU or acceptance run",
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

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
"""Rollback parity: the pool directory's lookup resumes where mainline's would, on synthetic session trees.

`synthetic_events` makes TREES session trees of TURNS requests each, in event order -- each request's query at its
start (its prompt's 64-token block ids) and its insert once its prompt is saved. A tree is a system prompt and the
conversations on it; a conversation's next prompt appends the turn's new blocks to its last one (a few or tens), rolls
back up to REWIND blocks of it -- never more than its request computed -- and appends, repeats it (a retry), cuts it
deeper than the rewind tail where no stored end lies within REWIND blocks past the cut and appends, or a sub-agent
starts from a stored prompt. Each query carries the resume a mainline-like lookup gives it over the prompts stored
before it (`mainline_lookup`): `resume_r10` (an end at most REWIND blocks of 64 tokens -- 640 tokens, mainline's
TRTLLM_MOONCAKE_STORE_WINDOW_REWIND_TAIL_TOKENS -- past the request's match point holds its window, so it resumes at
the match point; else the deepest end on its path, `end_on_path`).

The replay: one real Directory a tree (trees share nothing), each 64-token block two pool blocks of 32 tokens (chain
hashes over the block ids), each insert a whole turn through the directory's protocol (lookup, write bind,
signatures, window, hand-off, the generation rank's pre-copies landing), each query a lookup with the rank's rewind
tail (20 blocks = 640 tokens) and max_end = blocks - 1. Each end registers with its own tail, as its writer declares
it: the blocks its request computed past the resume point its query got, at most 20 (ctx_side.end_tail) -- so the
short turns' ends hold only their own tails. The pool's resume must be mainline's: min(2 x resume_r10, blocks - 1)
-- the share that differs is reported and must be at most 0.2 %; without the tail (the ablation) it is the deepest
end on the path, 2 x end_on_path, and the rewind requests differ."""

__extra_import_path__ = ["."]

import hashlib
import itertools
import json
import random

import pytest
from dataplane_fakes import load_kv_pool
from directory_fakes import Pool  # noqa: E402

load_kv_pool()
from tensorrt_llm._torch.pyexecutor.kv_pool.ctx_side import end_tail  # noqa: E402

pytestmark = pytest.mark.cpu_only

TAIL = 20  # pool blocks: 640 tokens of 32-token blocks (mainline's WINDOW_REWIND_TAIL_TOKENS=640)
SPLIT = 2  # pool blocks per 64-token dataset block
REWIND = TAIL // SPLIT  # ... in dataset blocks
TREES, TURNS = 6, 150  # the synthetic sample: session trees, requests a tree


def common(a: list, b: list) -> int:
    """The leading blocks `a` and `b` share."""
    lo, hi = 0, min(len(a), len(b))
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if a[:mid] == b[:mid]:
            lo = mid
        else:
            hi = mid - 1
    return lo


def mainline_lookup(prompt: list, stored: list):
    """(resume_r10, end_on_path) of `prompt` over the `stored` prompts, in dataset blocks: end_on_path, the deepest
    stored prompt that is a prefix of it; resume_r10, the match point -- the most blocks it shares with a stored
    prompt -- when a stored prompt that shares that much ends at most REWIND blocks past it, else end_on_path."""
    on_path = max(
        (len(s) for s in stored if len(s) <= len(prompt) and prompt[: len(s)] == s), default=0
    )
    shared = [(common(prompt, s), len(s)) for s in stored]
    match = max((c for c, _ in shared), default=0)
    near = any(c == match and n - match <= REWIND for c, n in shared)
    return (match if match and near else on_path), on_path


def synthetic_events(seed: int = 0, trees: int = TREES, turns: int = TURNS) -> list:
    """The sample's events (the module doc), the same for a seed: per request a `query` (tree, idx, blocks,
    resume_r10, end_on_path) and its `insert` (tree, idx) right after it."""
    rng = random.Random(seed)
    events, idx = [], itertools.count()
    for t in range(trees):
        tree, ids = f"t{t}", itertools.count(16)
        system = [next(ids) for _ in range(rng.randint(8, 40))]
        # threads: per conversation, its last prompt and the blocks its request computed
        stored, threads = [], []
        for _ in range(turns):
            k = rng.randint(1, 9) if rng.random() < 0.4 else rng.randint(10, 40)
            new = [next(ids) for _ in range(k)]
            r, thread, retry = rng.random(), None, False
            if not threads:
                prompt = system + new
            elif r < 0.08:  # a sub-agent: a stored prompt and its own blocks
                prompt = rng.choice(stored) + new
            else:
                thread = rng.choice(threads)
                last, computed = thread
                prompt = last + new  # the next turn
                if r < 0.11:  # a retry
                    prompt, retry = list(last), True
                elif r < 0.36:  # a rollback inside what the last turn computed
                    prompt = last[: len(last) - rng.randint(1, min(REWIND, computed))] + new
                elif r < 0.40:  # a cut deeper than the rewind tail: no stored end within it past it
                    for _ in range(3):
                        cut = len(last) - rng.randint(REWIND + 1, max(REWIND + 1, len(last) - 1))
                        if cut > 0 and not any(
                            cut < len(s) <= cut + REWIND and common(s, last) >= cut for s in stored
                        ):
                            prompt = last[:cut] + new
                            break
            resume, on_path = mainline_lookup(prompt, stored)
            i = next(idx)
            events.append(
                {
                    "ev": "query",
                    "tree": tree,
                    "idx": i,
                    "blocks": prompt,
                    "resume_r10": resume,
                    "end_on_path": on_path,
                }
            )
            events.append({"ev": "insert", "tree": tree, "idx": i})
            if retry:
                continue
            stored.append(prompt)
            if thread is None:
                threads.append([prompt, len(prompt) - resume])
            else:
                thread[:] = [prompt, len(prompt) - resume]
    return events


def pool_chain(tree: str, ids) -> bytes:
    """Chain hashes (16 B a block) of a request's prompt: SPLIT pool blocks per dataset block id, over its tree."""
    out, prev = bytearray(), hashlib.blake2b(tree.encode(), digest_size=16).digest()
    for i in ids:
        for half in range(SPLIT):
            prev = hashlib.blake2b(
                prev + int(i).to_bytes(8, "little", signed=True) + bytes([half]), digest_size=16
            ).digest()
            out += prev
    return bytes(out)


def register(pool: Pool, rid: str, c: bytes, tail=None) -> None:
    """A request's prompt saved: a turn that loads nothing (write bind), signs its blocks, writes its window, hands
    off, and the generation rank lands it: its end unit registered (rows that already exist stay), with its own tail
    (`win_tail`; None: the rank's)."""
    n = len(c) // 16
    pool.lookup(rid, c)
    answer, _ = pool.bind(rid, 0, 2, **({"win_tail": tail} if tail is not None else {}))
    pool.sign(rid, c, 0, n)
    if answer.get("write"):
        pool.win(rid, answer["write"])
    pool.handoff(rid, c, 0)
    pool.land_all(rid)
    pool.gen_end(rid)


def replay(events: list, tail: int):
    """Every tree of the sample through its own Directory; per query (pool resume, expected, no-tail expected), and
    per insert (with the tail) its own tail and whether its end registered whole."""
    rows, trees, tails = [], {}, []
    by_tree = {}
    for e in events:
        by_tree.setdefault(e["tree"], []).append(e)
    for tree, evs in by_tree.items():
        pool = Pool(
            debug=False, segments=64, gps=8192, fa_grains=1, win_grains=1, segment_blocks=32
        )
        chains, resumed = {}, {}
        for e in evs:
            rid = f"r{e['idx']}"
            if e["ev"] == "query":
                c = chains[rid] = pool_chain(tree, e["blocks"])
                n = len(c) // 16
                got = pool.ask(
                    {
                        "op": "lookup",
                        "peer": "ctx0",
                        "rid": rid,
                        "max_end": n - 1,
                        **({"tail": tail} if tail else {}),
                    },
                    c,
                )[0]
                want = min(SPLIT * int(e["resume_r10"]), n - 1)
                plain = min(SPLIT * int(e["end_on_path"]), n - 1)
                rows.append(
                    dict(
                        idx=e["idx"],
                        n=n,
                        got=int(got["resume"]),
                        want=want,
                        plain=plain,
                        tail_unit=got.get("unit"),
                    )
                )
                resumed[rid] = int(got["resume"])
            elif e["ev"] == "insert" and rid in chains:
                n = len(chains[rid]) // 16
                own = (
                    end_tail(TAIL, n, resumed[rid]) if tail else None
                )  # what its turn computed, at most 20
                register(pool, rid, chains[rid], own)
                if own is not None:
                    tails.append((own, pool.unit(chains[rid], n) is not None))
        trees[tree] = dict(pool.d.counts)
    return rows, trees, tails


POOL_BLOCK_TOKENS = 32


def report(rows):
    """The share of resumes that differ from mainline's, the rewind requests served, and what the differences cost:
    blocks (and tokens, 32 a pool block) the pool resumes short of mainline (recomputed) or past it."""
    diff = [r for r in rows if r["got"] != r["want"]]
    rolled = [r for r in rows if r["want"] != r["plain"]]
    short = sum(r["want"] - r["got"] for r in diff if r["got"] < r["want"])
    return {
        "queries": len(rows),
        "differ": len(diff),
        "differ_share": round(len(diff) / max(1, len(rows)), 5),
        "rollback_queries": len(rolled),
        "rollback_got": sum(1 for r in rolled if r["got"] == r["want"]),
        "tail_resumes": sum(1 for r in rows if r["tail_unit"] is not None),
        "short_blocks": short,
        "short_tokens": short * POOL_BLOCK_TOKENS,
        "past_blocks": sum(r["got"] - r["want"] for r in diff if r["got"] > r["want"]),
        "mainline_tokens": sum(r["want"] for r in rows) * POOL_BLOCK_TOKENS,
        "examples": [{k: r[k] for k in ("idx", "n", "got", "want", "plain")} for r in diff[:8]],
    }


def test_the_pool_lookup_resumes_where_mainline_does_on_the_synthetic_sequence():
    """With every end's own tail (the short turns' ends hold less than 20 blocks): the resumes still are mainline's."""
    rows, trees, ends = replay(synthetic_events(), TAIL)
    tails = [t for t, _ in ends]
    out = dict(
        report(rows),
        ends=len(tails),
        short_tail_ends=sum(1 for t in tails if t < TAIL),
        short_tail_share=round(sum(1 for t in tails if t < TAIL) / max(1, len(tails)), 5),
        short_tail_registered=sum(1 for t, whole in ends if t < TAIL and whole),
        short_tail_given_up=sum(c.get("short_tail_ends", 0) for c in trees.values()),
        short_tail_hist={
            f"le_{b}": sum(1 for t in tails if t < TAIL and t <= b and t > b - 4)
            for b in (3, 7, 11, 15, 19)
        },
    )
    print("\nROLLBACK PARITY", json.dumps(out))
    assert out["rollback_queries"] > 50  # the sample holds the rewind pattern
    assert out["short_tail_ends"] > 0  # ... and short turns
    assert out["differ_share"] <= 0.002, out


def test_without_the_tail_every_rewind_request_resumes_shallower():
    """The ablation (TRTLLM_KV_POOL_REWIND_TAIL=0: no tail on the lookup): exact ends only -- never deeper than
    mainline, and shallower on every rewind request (and on a prompt whose own end is stored already: capped at
    blocks - 1, it falls back to the end before)."""
    rows, _, _ = replay(synthetic_events(), 0)
    out = report(rows)
    print("\nROLLBACK PARITY (no tail)", json.dumps(out))
    assert out["tail_resumes"] == 0 and all(r["got"] <= r["want"] for r in rows)
    assert out["rollback_got"] == 0 and out["differ"] >= out["rollback_queries"]

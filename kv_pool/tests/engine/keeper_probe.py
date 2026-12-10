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
"""Keepers on the real KV page manager, on one GPU, without a model.

The pool keeps a block on a rank by holding its committed page with an extra request cache (a keeper) and lets it go
by closing that cache. This script checks, on the page manager that actually runs, that this works as read:

  drop      a closed request's blocks are dropped when the GPU fills (today's behaviour)
  keep      blocks under a keeper are never dropped, whatever the pressure
  full      what happens when keepers hold nearly everything: where resume and resize start to fail
  let_go    closing the keeper makes the blocks droppable again
  shorten   a shorter keeper keeps the front of a chain while its end is let go
  shared    a prefix shared by two chains stays while either keeper holds it
  slots     a second request that matches kept blocks gets the same slots, in place
  timing    cost of creating and closing a keeper over a 150,000-token chain, and of many small keepers

Run inside a TensorRT-LLM runtime on a GPU node:  python keeper_probe.py [out.json]
"""

import json
import sys
import time
import traceback

import torch

from tensorrt_llm.runtime.kv_cache_manager_v2 import (
    DEFAULT_BEAM_INDEX,
    AttentionLayerConfig,
    BufferConfig,
    DataRole,
    GpuCacheTierConfig,
    KVCacheManager,
    KVCacheManagerConfig,
    LayerGroupId,
    LayerId,
    ReuseScope,
    TokenId,
)

TPB = 64
BLOCK_BYTES = 2006016  # one 64-token block of GLM with NVFP4 KV
SCOPE = ReuseScope(lora_id=None)
_next_token = [0]


def tokens(n):
    a = _next_token[0]
    _next_token[0] += n
    return [TokenId(i) for i in range(a, a + n)]


def manager(slots, **kw):
    cfg = KVCacheManagerConfig(
        tokens_per_block=TPB,
        cache_tiers=[GpuCacheTierConfig(quota=slots * BLOCK_BYTES)],
        layers=[
            AttentionLayerConfig(
                layer_id=LayerId(0),
                buffers=[BufferConfig(role=DataRole("key"), size=BLOCK_BYTES)],
                sliding_window_size=None,
                num_sink_tokens=None,
            )
        ],
        enable_partial_reuse=False,
        reuse_match_backoff=0,
        **kw,
    )
    return KVCacheManager(cfg)


def slot_ids(kv, nblocks):
    return [
        int(x)
        for x in list(kv.get_base_page_indices(LayerGroupId(0), DEFAULT_BEAM_INDEX))[:nblocks]
    ]


def serve(mgr, toks, keep=False, close=True):
    """One request over `toks`: match, lock, allocate, commit the full blocks. Returns a dict, or None if refused."""
    full = (len(toks) // TPB) * TPB
    kv = mgr.create_kv_cache(SCOPE, toks)
    out = dict(reused=0, resumed=False, resized=False, slots=None, keeper=None)
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        out["resumed"] = bool(kv.resume(s.cuda_stream))
        if out["resumed"]:
            out["reused"] = int(kv.num_committed_tokens)
            out["resized"] = bool(kv.resize(len(toks)))
            if out["resized"] and full > out["reused"]:
                kv.commit(toks[out["reused"] : full])
            if out["resized"]:
                out["slots"] = slot_ids(kv, full // TPB)
    s.synchronize()
    if keep and out["resized"]:
        out["keeper"] = mgr.create_kv_cache(SCOPE, toks[:full])
    if close:
        kv.close()
    else:
        out["kv"] = kv
    return out


def pressure(mgr, blocks_total, chain_blocks=50):
    """Push this many new blocks through the GPU as short closed requests. Returns how many were served."""
    done = 0
    for _ in range(blocks_total // chain_blocks):
        r = serve(mgr, tokens(chain_blocks * TPB + 1))
        if r["resized"]:
            done += 1
    return done


def probe(mgr, toks):
    return int(mgr.probe_reuse(SCOPE, toks))


def case_drop():
    mgr = manager(600)
    a = tokens(100 * TPB + 1)
    serve(mgr, a)
    before = probe(mgr, a)
    served = pressure(mgr, 2000)
    after = probe(mgr, a)
    mgr.shutdown()
    return dict(before=before, after=after, served=served, ok=before == 6400 and after < 6400)


def case_keep_and_let_go():
    mgr = manager(600)
    a = tokens(100 * TPB + 1)
    r = serve(mgr, a, keep=True)
    k = r["keeper"]
    served = pressure(mgr, 3000)
    kept = probe(mgr, a)
    held = int(k.num_committed_tokens)
    k.close()
    served2 = pressure(mgr, 3000)
    gone = probe(mgr, a)
    mgr.shutdown()
    return dict(
        served_under_keeper=served,
        kept=kept,
        keeper_tokens=held,
        served_after=served2,
        after_let_go=gone,
        ok=kept == 6400 and held == 6400 and gone < 6400,
    )


def case_full(max_util=None):
    kw = {} if max_util is None else dict(max_util_for_resume=max_util)
    n = 600
    mgr = manager(n, **kw)
    keepers, first_resume_fail, first_resize_fail = [], None, None
    kept_blocks = 0
    for _ in range(40):
        r = serve(mgr, tokens(20 * TPB + 1), keep=True)
        if not r["resumed"] and first_resume_fail is None:
            first_resume_fail = kept_blocks
        if r["resumed"] and not r["resized"] and first_resize_fail is None:
            first_resize_fail = kept_blocks
        if r["keeper"] is not None:
            keepers.append(r["keeper"])
            kept_blocks += 20
    # a small request against the kept state
    small = serve(mgr, tokens(2 * TPB + 1))
    for k in keepers:
        k.close()
    after = serve(mgr, tokens(100 * TPB + 1))
    mgr.shutdown()
    return dict(
        slots=n,
        kept_blocks=kept_blocks,
        first_resume_fail_at=first_resume_fail,
        first_resize_fail_at=first_resize_fail,
        small_request=dict(resumed=small["resumed"], resized=small["resized"]),
        big_request_after_let_go=after["resized"],
    )


def case_shorten():
    mgr = manager(600)
    b = tokens(100 * TPB + 1)
    r = serve(mgr, b, keep=True)
    k100 = r["keeper"]
    k50 = mgr.create_kv_cache(SCOPE, b[: 50 * TPB])
    k100.close()
    pressure(mgr, 3000)
    kept = probe(mgr, b)
    k50.close()
    mgr.shutdown()
    return dict(kept=kept, ok=kept == 50 * TPB)


def case_shared():
    mgr = manager(600)
    p = tokens(20 * TPB)
    c1 = p + tokens(30 * TPB + 1)
    c2 = p + tokens(30 * TPB + 1)
    r1 = serve(mgr, c1, keep=True)
    r2 = serve(mgr, c2, keep=True)
    r1["keeper"].close()
    pressure(mgr, 3000)
    k1, k2 = probe(mgr, c1), probe(mgr, c2)
    r2["keeper"].close()
    mgr.shutdown()
    return dict(
        second_request_reused=r2["reused"],
        chain1_kept=k1,
        chain2_kept=k2,
        ok=r2["reused"] == 20 * TPB and k1 == 20 * TPB and k2 == 50 * TPB,
    )


def case_slots():
    mgr = manager(600)
    a = tokens(100 * TPB + 1)
    r = serve(mgr, a, keep=True)
    pressure(mgr, 1000)
    again = serve(mgr, a)
    r["keeper"].close()
    mgr.shutdown()
    same = (
        r["slots"] is not None
        and again["slots"] is not None
        and r["slots"] == again["slots"][: len(r["slots"])]
    )
    return dict(
        reused=again["reused"],
        same_slots=same,
        first_slots=r["slots"][:6] if r["slots"] else None,
        ok=same,
    )


def case_timing():
    blocks = 2344  # about 150,000 tokens
    mgr = manager(blocks + 2000)
    a = tokens(blocks * TPB + 1)
    t0 = time.perf_counter()
    r = serve(mgr, a, close=False)
    t1 = time.perf_counter()
    k = mgr.create_kv_cache(SCOPE, a[: blocks * TPB])
    t2 = time.perf_counter()
    r["kv"].close()
    t3 = time.perf_counter()
    p = probe(mgr, a)
    t4 = time.perf_counter()
    k.close()
    t5 = time.perf_counter()
    small = [tokens(4 * TPB + 1) for _ in range(400)]
    keepers = []
    t6 = time.perf_counter()
    for s in small:
        x = serve(mgr, s, keep=True)
        if x["keeper"] is not None:
            keepers.append(x["keeper"])
    t7 = time.perf_counter()
    for kk in keepers:
        kk.close()
    t8 = time.perf_counter()
    mgr.shutdown()
    ms = lambda a, b: round(1000 * (b - a), 3)  # noqa: E731
    return dict(
        blocks=blocks,
        request_ms=ms(t0, t1),
        keeper_create_ms=ms(t1, t2),
        request_close_ms=ms(t2, t3),
        probe_ms=ms(t3, t4),
        probe_tokens=p,
        keeper_close_ms=ms(t4, t5),
        small_keepers=len(keepers),
        small_request_with_keeper_ms=round(ms(t6, t7) / len(small), 3),
        small_keeper_close_ms=round(ms(t7, t8) / max(len(keepers), 1), 3),
    )


def main():
    torch.cuda.init()
    out = {}
    cases = [
        ("drop", case_drop),
        ("keep_and_let_go", case_keep_and_let_go),
        ("full_default", case_full),
        ("full_util_1.0", lambda: case_full(1.0)),
        ("shorten", case_shorten),
        ("shared", case_shared),
        ("slots", case_slots),
        ("timing", case_timing),
    ]
    for name, fn in cases:
        try:
            out[name] = fn()
        except Exception as e:  # noqa: BLE001 - every case is reported
            out[name] = dict(error=repr(e), trace=traceback.format_exc()[-1500:])
        print(name, json.dumps(out[name]), flush=True)
    if len(sys.argv) > 1:
        with open(sys.argv[1], "w") as fh:
            json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()

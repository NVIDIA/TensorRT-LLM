#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Bounded QSA operator diagnostic, not a model or score. Default: print the plan on CPU.

In an already allocated GB300 environment: python -u probe_gb300.py --run --repo /clean/patched/checkout
Uses one visible device; no model/tokenizer, networking, submission, or runtime registration changes.
The A/B/A' controls are separate CUDA graphs with immutable Python dispatch at capture time.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.util
import json
import math
import os
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace as NS

BASE = "b6155672f2fe81d47a8e239121daf13e201f6465"
MOD = "tensorrt_llm._torch.modeling_v2.models.qwen4_exp."
MODEL = MOD + "qwen3_8_flash_next_fp8__sm_10x__default.modeling"
INDEX = MOD + "ops.attention.qsa_paged_index_scores"
HASHES = {
    MODEL: "d313b5593f51ec8b519c248a7fa65f27a909ca9702c007b6c87838701073e8fd",
    INDEX: "e899c38f032a76813395b17fc42dabd246390e126e97ac4cb8cfffd9c6552bf1",
}
LENGTHS = (79760, 169255)
WIDTH = 8196
PAGES = 5504
COLUMNS = WIDTH * 8
REPEATS = 12
ROUNDS = 6
SCRUB_BYTES = 384 * 2**20
ORDERS = ((0, 1, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0), (0, 2, 1), (1, 0, 2))


def emit(kind, **data):
    print(json.dumps(dict(kind=kind, **data), sort_keys=True), flush=True)


def sources(repo):
    # Check an actual pinned checkout when available; also support a plain materialized overlay.
    env = dict(os.environ, GIT_OPTIONAL_LOCKS="0", GIT_NO_LAZY_FETCH="1", GIT_PAGER="cat")
    files = {str(Path(*name.split(".")).with_suffix(".py")) for name in HASHES}
    if (repo / ".git").exists():

        def git(*argv):
            return subprocess.check_output(
                ["git", "-C", str(repo), *argv], env=env, text=True
            ).strip()

        if (
            git("rev-parse", "HEAD") != BASE
            or set(git("diff", "--name-only", "HEAD", "--", "tensorrt_llm").splitlines()) != files
        ):
            raise ValueError(
                "wrong revision or extra tracked product changes in operator workspace"
            )
    # The hashes protect against a dirty MXFP8 model, an unpatched score module or an import mix-up.
    paths = {}
    for name, expected in HASHES.items():
        file = (repo / Path(*name.split("."))).with_suffix(".py")
        if hashlib.sha256(file.read_bytes()).hexdigest() != expected:
            raise ValueError(f"wrong source {file}")
        paths[name] = file.resolve()
    return paths


def modules(repo):
    paths = sources(repo)
    torch = importlib.import_module("torch")
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_capability() != (10, 3):
        raise ValueError("requires exactly one visible SM103 device (use an operator-owned GB300)")
    if (
        os.environ.get("TRTLLM_ENABLE_PDL", "1") != "1"
        or os.environ.get("TRITON_INTERPRET", "0") != "0"
    ):
        raise ValueError("use PDL=1 and native kernels, not the interpreter")
    if os.environ.get("TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS") is not None:
        raise ValueError(
            "remove the force-accept option; this diagnostic has no acceptance or score"
        )
    m, idx = (importlib.import_module(v) for v in (MODEL, INDEX))
    if (
        any(not v.__file__ or Path(v.__file__).resolve() != paths[v.__name__] for v in (m, idx))
        or not m._INDEX_SCORES_PDL
    ):
        raise RuntimeError("wrong import or PDL identity")
    path = repo / "tests/unittest/_torch/modeling_v2/_validating.py"
    spec = importlib.util.spec_from_file_location("qsa_probe_validation", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load repository ULP helper {path}")
    val = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(val)
    return torch, NS(
        m=m,
        idx=idx,
        ulp=val.assert_within_ulp,
        fp32=importlib.import_module(
            "tensorrt_llm._torch.modeling_v2.catalog._op"
        ).true_fp32_matmul,
    )


def fixture(t, layers):
    # One projected layer out of 10 BF16 trunk planes, or the draft's own plane.
    dt = t.bfloat16

    def empty(*shape, dtype=dt):
        return t.empty(shape, device="cuda", dtype=dtype)

    index = empty(PAGES, layers, 32, 1, 128)[:, -1]
    kv = empty(PAGES, layers, 2, 1, 32, 256)[:, -1]
    pos = empty(4, dtype=t.int64)
    req = empty(4, dtype=t.int32)
    lens = empty(4, dtype=t.int32)
    vis = empty(4, dtype=t.int32)
    packed = empty(4, 6, 256)
    proj = empty(4, 3328)
    ix = empty(4, 6, 128)[:, :4]
    gate = proj[:, 1536:2560]
    assert index.stride(0) == layers * 4096 and kv.stride(0) == layers * 16384
    assert ix.stride(0) == 768 and packed[:, :4].stride(0) == 1536 and gate.stride(0) == 3328
    return NS(
        ix=ix,
        index=index,
        qa=packed[:, :4],
        gate=gate,
        kv=NS(k=kv[:, 0], v=kv[:, 1], k_scale=None),
        pos=pos,
        req=req,
        lens=lens,
        vis=vis,
        start=t.zeros_like(req),
        tab=empty(4, WIDTH, dtype=t.int32),
        top=empty(4, 512, dtype=t.int32),
        layers=layers,
    )


def fill(t, f, n, epoch, *, ties=False, mixed=False):
    # All right-of-window table entries are unmapped. Consume only valid anchors, as stock requires.
    # Timing alternates distinct physical ranges as well as map permutations on *identical* operands A/B/A'.
    g = t.Generator(device="cuda").manual_seed(7331 + epoch + f.layers)
    slot = epoch % 4
    order = t.randperm(PAGES, device="cuda", generator=g, dtype=t.int32)
    used = (n + 31) // 32
    f.tab.fill_(-1)
    f.tab[slot, :used].copy_(order[:used])
    f.req.fill_(slot)
    f.pos.copy_(t.arange(n - 4, n, device="cuda"))
    f.lens.fill_(n)
    f.vis.copy_((f.pos + 1) // 4)
    if mixed:
        assert 4 * used <= PAGES
        f.req.copy_(t.arange(4, device="cuda"))
        f.lens.copy_(f.pos + 1)
        for row in range(4):
            f.tab[row, :used].copy_(order[row * used : (row + 1) * used])
    # Write new contents into the *captured* buffers. Only the selected layer's views are touched.
    for x in (f.index, f.ix, f.qa, f.kv.k, f.kv.v, f.gate):
        x.normal_(generator=g)
    if ties:
        f.ix.zero_()
    f.top.fill_(-77)


def core(one):
    # Tests the real model dispatch from here down, NOT model load / engine admission / four TP ranks.
    return NS(
        qsa_verify4_one_slot=one,
        compress_ratio=4,
        token_topk=2048,
        block_topk=512,
        softmax_scale=1 / 16,
    )


def select(mod, f, c, p=4):
    qsa = (f.req, f.pos, f.lens, f.vis, f.top, f.start, f.tab, 32)
    return mod.m._decode_index_selection(c, None, f.ix, qsa, 4, p, f.ix.device, f.index)


def readout(mod, f, c, sel, p=4):
    return mod.m._sparse_gqa(
        c, f.kv, f.qa, f.tab, sel, f.req, 32, None, output_gate=f.gate, rows_per_request=p
    )


def chain(mod, f, c, p=4):
    sel = select(mod, f, c, p)
    return sel, readout(mod, f, c, sel, p)


def scores(mod, f, one):
    args = dict(
        q=f.ix,
        index_cache=f.index,
        block_table=f.tab,
        query_positions=f.pos,
        request_indices=f.req,
        tokens_per_block=32,
        compress_ratio=4,
        use_pdl=True,
    )
    if one:
        return mod.idx._qsa_index_scores_visible_split(**args, single_request=True)
    return mod.idx.qsa_paged_index_scores(
        **args, only_visible_blocks=True, context_rows=False, wide_split=True
    )


def capture(t, fn):
    # Compile and populate any lazy launch caches outside capture.
    warm = t.cuda.Stream()
    warm.wait_stream(t.cuda.current_stream())
    with t.cuda.stream(warm):
        fn()
    t.cuda.current_stream().wait_stream(warm)
    t.cuda.synchronize()
    graph = t.cuda.CUDAGraph()
    with t.cuda.graph(graph):
        result = fn()
    graph.replay()
    t.cuda.synchronize()
    return graph, result


def profile(t, graph, expected, p, tmp):
    # Real CUDA events, not a predicate or a build message. Keep CUPTI out of the timed path.
    path = tmp / f"{expected}-{p}.json"
    with t.profiler.profile(
        activities=[t.profiler.ProfilerActivity.CPU, t.profiler.ProfilerActivity.CUDA]
    ) as prof:
        graph.replay()
        t.cuda.synchronize()
    prof.export_chrome_trace(str(path))
    data = json.loads(path.read_text())
    path.unlink()
    if not isinstance(data, dict) or not isinstance(data.get("traceEvents"), list):
        raise ValueError("bad trace")
    kernels = [e for e in data["traceEvents"] if e.get("cat") == "kernel"]
    found = {}
    for token in (
        "_qsa_index_scores_visible_split_kernel",
        "TopkExpandClusterKernel",
        "_qsa_splitk_stable_kernel",
        "_qsa_merge_stable_kernel",
        "_fused_sigmoid_mul_kernel",
    ):
        hits = [e for e in kernels if token in e.get("name", "")]
        assert len(hits) == 1, (token, [e.get("name") for e in kernels])
        found[token] = hits[0]["args"]["grid"]
        if token.startswith("_qsa_index_scores"):
            assert found[token] == [1, expected, 1025] and hits[0]["args"]["block"] == [64, 1, 1], (
                hits[0]
            )
    assert found["_qsa_splitk_stable_kernel"] == [4, 1, 64] and found[
        "_qsa_merge_stable_kernel"
    ] == [4, 4, 1]
    emit("dispatch", request_width=p, grid=found)


def replay_accepted_row(t, mod, f, accepted, captured, want_visibility):
    """Exercise the actual per-layer capture, then the stock reuse/expansion for two continuations."""
    m = mod.m
    bound = NS(core=NS(_capture_stream=None, _draft_bound=NS(share_slot=0)))
    md = NS(
        qsa_mtp_num_accepted=t.tensor([accepted], device="cuda", dtype=t.int32),
        qsa_shared_topk_indices=t.full((1, 1, 512), -77, device="cuda", dtype=t.int32),
        qsa_shared_topk_visible_blocks=t.full((1, 1), -77, device="cuda", dtype=t.int32),
        qsa_shared_topk_captured_slots=set(),
    )
    m.DecodeTarget._capture_selection(bound, md, f.top, f.vis, 1, 4)
    assert md.qsa_shared_topk_captured_slots == {0}
    shared = md.qsa_shared_topk_indices[0]
    visible = md.qsa_shared_topk_visible_blocks[0]
    assert t.equal(shared[0], captured) and t.equal(visible[0], want_visibility)
    for offset in (1, 2):
        pos = f.pos[accepted - 1 : accepted] + offset
        dest = t.empty_like(shared)
        kw = dict(
            shared_indices=shared,
            shared_visible_blocks=visible,
            request_indices=t.zeros(1, dtype=t.int32, device=pos.device),
            visible_blocks=((pos + 1) // 4).int(),
            output=dest,
        )
        want = m.qsa_mtp_reuse_topk.reference(**kw)
        m.qsa_mtp_reuse_topk(**kw)
        assert t.equal(dest, want)
        length = (pos + 1).int()
        kwargs = dict(compress_ratio=4, token_topk=2048)
        sel = m.qsa_expand_block_indices(dest, pos, length, **kwargs)
        assert t.equal(sel, m.qsa_expand_block_indices.reference(want, pos, length, **kwargs))
        assert t.equal(shared[0], captured), "a reuse step changed the saved selection"


def verify(t, mod, f, graphs, *, tie=False, p=4):
    valid = t.arange(COLUMNS, device="cuda")[None, :] < f.vis[:, None]
    sa = scores(mod, f, False)
    sb = scores(mod, f, p == 4)
    assert sa.dtype == sb.dtype == t.float32
    assert t.equal(sa[valid].view(t.int32), sb[valid].view(t.int32))
    with mod.fp32():
        # Check independently gathered anchor keys, including tile/cut boundaries and the last visible key.
        near = t.stack([f.vis - 1, f.vis - 2, f.vis - 3]).flatten()
        cols = (
            t.cat(
                (
                    t.arange(0, COLUMNS, 389, device="cuda"),
                    near,
                    t.tensor([0, 1, 63, 64, 511, 512], device="cuda"),
                )
            )
            .long()
            .clamp(0, COLUMNS - 1)
            .unique()
        )
        anchor = cols * 4 + 3
        pages = f.tab[f.req.long()[:, None], (anchor // 32)[None, :]].long().clamp_min(0)
        keys = f.index[pages, (anchor % 32)[None, :], 0].float()
        gold = t.einsum("rhd,rbd->rbh", f.ix.float(), keys).relu().sum(-1) * 128**-0.5
        checked = valid[:, cols]
        t.testing.assert_close(sa[:, cols][checked], gold[checked], rtol=1.3e-6, atol=1e-5)
        gold_top, gold_sel = mod.m.qsa_topk_expand_cluster.reference(
            sa, f.vis, f.pos, f.lens, f.top, 4, 2048
        )
        if not tie and int(f.vis.max()) > 520:
            assert any(not t.equal(gold_top[0], gold_top[i]) for i in (1, 2, 3)), (
                "the fixture did not separate verify rows"
            )
        ref = mod.m.qsa_paged_sparse_gqa.reference(
            q=f.qa,
            k_cache=f.kv.k,
            v_cache=f.kv.v,
            block_table=f.tab,
            selected_tokens=gold_sel,
            request_indices=f.req,
            tokens_per_block=32,
            softmax_scale=1 / 16,
            output_gate=f.gate,
        )
        first = None
        for graph, (sel, out) in graphs:
            f.top.fill_(-77)
            sel.fill_(-77)
            out.fill_(float("nan"))
            graph.replay()
            t.cuda.synchronize()
            assert t.equal(f.top, gold_top) and t.equal(sel, gold_sel) and t.isfinite(out).all()
            if first is None:
                first = out.clone()
            else:
                assert t.equal(out.view(t.int16), first.view(t.int16)), (
                    "A/B/A-prime BF16 bits changed"
                )
            mod.ulp(out, ref, element_ulp=4.0, rms_ulp=2.0)
        if f.layers == 1 and p == 4:
            for accepted in (1, 2, 3, 4):
                replay_accepted_row(
                    t, mod, f, accepted, gold_top[accepted - 1], f.vis[accepted - 1]
                )
    return hashlib.sha256(gold_sel.cpu().numpy().tobytes()).hexdigest()[:16]


def page_maps(t, f, n, seed):
    # Distinct, valid physical pages within each request. Change mapping on EVERY timed replay;
    # use the very same maps for A, B and A'. Owners, pointers and strides stay fixed per capture.
    g = t.Generator(device="cuda").manual_seed(seed)
    used = (n + 31) // 32
    slot = int(f.req[0])
    result = []
    for _ in range(REPEATS):
        tab = t.full_like(f.tab, -1)
        tab[slot, :used] = t.randperm(PAGES, device="cuda", dtype=t.int32, generator=g)[:used]
        result.append(tab)
    return result


def measure(t, graph, f, maps, scrub):
    # Time only replays. The stream orders table refill and an out-of-interval eviction pass
    # before BOTH event stamps. This is a synthetic cold-ish test, not a measured LLC hit rate.
    events = []
    for tab in maps:
        f.tab.copy_(tab)
        scrub.add_(1)
        begin = t.cuda.Event(enable_timing=True)
        end = t.cuda.Event(enable_timing=True)
        begin.record()
        graph.replay()
        end.record()
        events.append((begin, end))
    t.cuda.synchronize()
    return statistics.median(b.elapsed_time(e) * 1000 for b, e in events)


def run_role(t, mod, layers, tmp):
    f = fixture(t, layers)
    fill(t, f, LENGTHS[0], 0)
    cs = [core(False), core(True), core(False)]
    ab = [capture(t, lambda c=c: chain(mod, f, c)) for c in cs]
    sg = [capture(t, lambda c=c: select(mod, f, c)) for c in cs]
    # Warm both kernels/graphs and validate reachability before any timed lap.
    for j in range(3):
        profile(t, ab[j][0], 1 if j == 1 else 4, 4, tmp)
    # Same numeric capture addresses, refill q, K/V/index keys, per-row limits, owners and tables.
    digests = set()
    for i, n in enumerate((2048, 2051, LENGTHS[0], LENGTHS[1], LENGTHS[0], LENGTHS[1], LENGTHS[1])):
        tie = i in (1, 6)
        fill(t, f, n, 100 + i, ties=tie)
        dg = verify(t, mod, f, ab, tie=tie)
        if i >= 2 and not tie:
            assert dg not in digests
            digests.add(dg)
        emit("correctness", layers=layers, length=n, ties=tie, digest=dg)
    # Four rows do NOT imply one owner. Model routing with p=1 must use the stock 4-slot scorer.
    fill(t, f, 8192, 73, mixed=True)
    neg = [capture(t, lambda c=c: chain(mod, f, c, 1)) for c in cs[:2]]
    profile(t, neg[1][0], 4, 1, tmp)
    verify(t, mod, f, neg, p=1)
    del neg
    scrub = t.zeros(SCRUB_BYTES, dtype=t.uint8, device="cuda")
    decision = []
    for n in LENGTHS:
        sums = {}
        for label, series in [("selector", sg), ("selector_readout_gate", ab)]:
            rows = []
            for j in range(ROUNDS):
                fill(t, f, n, 211 + j)
                maps = page_maps(t, f, n, 377 + j)
                order = ORDERS[j]
                vals = [0.0] * 3
                for arm in order:
                    vals[arm] = measure(t, series[arm][0], f, maps, scrub)
                assert all(math.isfinite(value) and value > 0 for value in vals), vals
                rows.append(vals)
            gains = [(a + ar) / 2 - b for a, b, ar in rows]
            drifts = [abs(a - ar) for a, b, ar in rows]
            med = statistics.median(gains)
            noise = statistics.median(drifts)
            passes = sum(x > 0 for x in gains) >= 5 and med > noise
            sums[label] = passes
            emit(
                "timing",
                role="trunk" if layers == 10 else "draft_extend",
                length=n,
                region=label,
                repeats=REPEATS,
                rounds_us_A_B_Aprime=rows,
                median_improvement_us=med,
                median_A_Aprime_difference_us=noise,
                above_local_control_spread=passes,
            )
        decision.append(all(sums.values()))
    return all(decision)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, help="verify the materialized pair even without --run")
    p.add_argument("--run", action="store_true", help="GPU operator only, no allocation or model")
    a = p.parse_args()
    emit(
        "plan",
        base=BASE,
        lengths=LENGTHS,
        table_pages=WIDTH,
        physical_pages=PAGES,
        rows=4,
        kernel="_qsa_index_scores_visible_split_kernel",
        grid_A=[1, 4, 1025],
        grid_B=[1, 1, 1025],
        pdl=True,
        rounds=ROUNDS,
        replays=REPEATS,
        scope="single-device synthetic TP4 rank operators only; no score",
    )
    if not a.run:
        if a.repo is not None:
            paths = sources(a.repo.resolve(strict=True))
            emit(
                "sources_verified",
                files={name: str(path) for name, path in paths.items()},
                sha256=HASHES,
            )
        return
    if a.repo is None or sys.flags.optimize:
        raise ValueError("--run requires --repo and enabled assertions")
    t, mod = modules(a.repo.resolve(strict=True))
    emit("gpu", name=t.cuda.get_device_name(), torch=t.__version__)
    if t.cuda.mem_get_info()[0] < 6 * 2**30:
        raise RuntimeError("requires at least 6 GiB free for bounded fixture and JIT")
    with tempfile.TemporaryDirectory(prefix="qsa-grid-") as directory:
        passing = []
        for layers in (10, 1):
            passing.append(run_role(t, mod, layers, Path(directory)))
            t.cuda.empty_cache()
    emit(
        "operator_only_result", above_control_spread_in_all_cases=all(passing), official_score=None
    )
    if not all(passing):
        sys.exit(2)


if __name__ == "__main__":
    main()

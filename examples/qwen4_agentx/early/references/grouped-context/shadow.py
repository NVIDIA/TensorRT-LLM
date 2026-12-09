# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""First-layer grouped-context shadow comparison for an already-bound stock model.

Library only. The caller must supply the grouped planner for the frozen TP1 candidate, the
ordinary step and its exact precomputed selection, and a snapshot callable over its isolated
compiler caches. Do not pass live cache contents or tensor addresses to a logger.
"""

from __future__ import annotations

import math
import statistics
import time
from collections import Counter
from contextlib import contextmanager

CAP = 1 << 30
PAGE = 65536


def classification(md, sparse, pages, planner):
    n, gen = md.num_ctx_tokens, md.num_tokens - md.num_ctx_tokens
    if not gen:
        return "pure_context", None
    if not sparse:
        return "mixed_dense", None
    if n < 2048:
        return "mixed_sparse_short", None
    if type(pages) is not int or pages <= 0:
        raise ValueError("missing NVFP4 extent")
    if pages * PAGE <= CAP:
        return "mixed_rowtile", None
    groups = planner(md, pages, PAGE)
    return ("mixed_over_uncut", None) if groups is None else ("mixed_over_cut", groups)


def fixed_geometry(core, md, step):
    pools = core._bound.pools
    kv = pools.kv[core.attn_layers[0]]
    draft = core._draft_bound
    if not (
        core.mapping.world_size == 1
        and core.mapping.rank == 0
        and core.num_layers == 40
        and (core.heads_q, core.heads_kv, core.head_dim) == (16, 2, 256)
        and len(core.attn_layers) == 10
        and core.mtp_enabled
        and core.mtp_index_share
        and core.spec_config.max_draft_len == 3
        and md.kv_cache_manager is core._bound.cm
        and md.qsa_block_table is step.qsa[6]
        and md.tokens_per_block == 32
        and md.max_seq_len == 262144
        and md.effective_beam_width == 1
        and step.rowtile_groups is None
        and not core._prefill._rowtile_groups
        and kv.k_scale is not None
        and draft is not None
        and draft.share_slot is not None
        and draft.cm is not core._bound.cm
        and draft.kv.k_scale is not None
        and draft.cm is md.draft_kv_cache_manager
        and md.qsa_draft_block_table is not None
        and md.qsa_draft_block_table.data_ptr() != md.qsa_block_table.data_ptr()
    ):
        raise RuntimeError("unexpected final target/draft binding")
    return dict(
        bind=core._binds,
        target_pages=kv.k.shape[0],
        index_pages=pools.index_cache[core.attn_layers[0]].shape[0],
        state_slots=pools.conv[core.gdn_layers[0]].shape[0],
        ple_slots=pools.ple_state[0].shape[0],
        draft_pages=draft.kv.k.shape[0],
        draft_share_slot=draft.share_slot,
        manager=type(core._bound.cm).__name__,
        draft_manager=type(draft.cm).__name__,
        table=list(md.qsa_block_table.shape),
        layers=len(core.attn_layers),
        first_attention_layer=core.attn_layers[0],
        rank=core.mapping.rank,
        mtp=core.spec_config.max_draft_len,
    )


class GateError(RuntimeError):
    def __init__(self, code):
        self.code = code
        super().__init__(code)


def check(ok, code):
    if not ok:
        raise GateError(code)


def check_extents(torch, rec, groups, req, pos):
    # Small sample only, before executing B. No actual tokens, page IDs or tensors leave the worker.
    qr, kl = rec["q"], rec["kv"]
    rows = torch.tensor(qr, device=req.device)
    lens = torch.tensor(kl, device=req.device)
    ids = torch.repeat_interleave(
        torch.arange(len(qr), device=req.device), rows, output_size=len(req)
    )
    starts = rows.cumsum(0) - rows
    wanted = lens[ids] - rows[ids] + torch.arange(len(req), device=req.device) - starts[ids]
    check(
        torch.equal(req.long(), ids) and torch.equal(pos.long(), wanted),
        "logical_or_request_mismatch",
    )
    cur = first = 0
    out = []
    for lo, hi, listed in groups:
        check(lo == cur and hi - lo >= 2048 and 0 < listed * PAGE <= CAP, "group_bounds")
        end = cur
        last = first
        while last < len(qr) and end < hi:
            end += qr[last]
            last += 1
        check(
            end == hi and sum((k + 31) // 32 for k in kl[first:last]) == listed, "group_page_extent"
        )
        out.append(listed)
        cur, first = end, last
    check(cur == len(req) and first == len(qr) and sum(out) == rec["pages"], "total_extent")
    return out


def sentinel(torch, kv, index, position, table, req, pos, edges):
    # Only sampled immutable manager locations, including each cut side. Not a proof over the entire pool.
    r = req[edges].long()
    logical = pos[edges].long()
    check(
        bool(
            (
                (r >= 0) & (r < table.shape[0]) & (logical >= 0) & (logical // 32 < table.shape[1])
            ).all()
        ),
        "sample_table_bounds",
    )
    pg = table[r, logical // 32].long()
    limit = min(plane.shape[0] for plane in (kv.k, kv.v, kv.k_scale, kv.v_scale, index, position))
    check(bool(((pg >= 0) & (pg < limit)).all()), "live_row_has_no_page")
    out = [pg, table[r, 0].long()]
    tok = logical % 32
    for plane in (kv.k, kv.v, kv.k_scale, kv.v_scale):
        out.append(plane[pg, :, tok, :].clone())
    # QSA index/position layouts need not be token-dense. Fingerprint raw slices in memory only.
    for plane in (index, position):
        out.append(plane[pg, 0].clone())
    return out


def actual_routes(torch, call, plan):
    # Profiler is local to this separate, untimed, synchronous call. No hooks or exported trace.
    torch.cuda.synchronize()
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
        record_shapes=False,
        profile_memory=False,
        with_stack=False,
    ) as prof:
        call(plan)
        torch.cuda.synchronize()
    names = Counter(
        e.name
        for e in prof.events()
        if e.device_type == torch.autograd.DeviceType.CUDA and e.time_range.elapsed_us() > 0
    )
    count = Counter()
    for name, num in names.items():
        if name == "_nvfp4_sparse_gqa_prefill_kernel":
            count["direct"] += num
        elif name == "_nvfp4_pages_to_bf16_kernel":
            count["widen"] += num
        elif "qsa_rowtile_attention_cute_RowtileAttentionKernel" in name:
            count["rowtile"] += num
    return dict(count)


def time_calls(torch, call, paths, pairs=7):
    timings = []
    deltas = []
    drift = []
    for j in range(pairs):
        arms = "ABA" if j % 2 == 0 else "BAB"
        trip = []
        for arm in arms:
            start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            t = time.perf_counter_ns()
            call(paths[arm])
            host = (time.perf_counter_ns() - t) / 1e6
            stop.record()
            stop.synchronize()
            dt = start.elapsed_time(stop)
            check(
                math.isfinite(dt) and dt > 0 and math.isfinite(host) and host >= 0, "invalid_time"
            )
            trip.append(dt)
            timings.append(dict(triplet=j, arm=arm, event_ms=dt, host_ms=host))
        anchor = (trip[0] + trip[2]) / 2
        deltas.append(anchor - trip[1] if arms == "ABA" else trip[1] - anchor)
        drift.append(abs(trip[0] - trip[2]))
    return timings, deltas, drift


def numeric(torch, m, core, kv, qrows, table, selected, req, pos, groups, out_a, out_b):
    # Errors per group plus each side of the split; FP32 repo reference. ULP convention matches _validating.py.
    records = []
    ok = True
    for lo, hi, _ in groups:
        checked = [lo, lo + 1, (lo + hi) // 2, hi - 2, hi - 1]
        ix = torch.tensor(checked, dtype=torch.long, device=qrows.device)
        ref = (
            m.qsa_paged_sparse_gqa_nvfp4.reference(
                qrows[ix],
                kv.k,
                kv.v,
                kv.k_scale,
                kv.v_scale,
                core.kv_scale_quant_orig,
                table,
                selected[ix],
                req[ix],
                32,
                core.softmax_scale,
                pos[ix],
                core.compress_ratio,
            )
            .float()
            .flatten(0, -2)
        )
        stats = {}
        for arm, y in [("A", out_a), ("B", out_b)]:
            val = y[ix].float().flatten(0, -2)
            err = val - ref
            peak = float((err.abs() / ref.abs().amax(1, keepdim=True).clamp_min(1e-9)).max()) * 256
            rms = (
                float(err.square().mean().sqrt() / ref.square().mean().sqrt().clamp_min(1e-9)) * 256
            )
            finite = math.isfinite(peak) and math.isfinite(rms)
            ok &= finite and peak <= 4 and rms <= 2
            stats[arm] = dict(max_ulp=peak if finite else None, rms_ulp=rms if finite else None)
        records.append(
            dict(
                lo=lo,
                hi=hi,
                checked_rows=ix.numel(),
                checked_row_indices=checked,
                different_bf16_elements=int(
                    (out_a[lo:hi].view(torch.int16) != out_b[lo:hi].view(torch.int16)).sum()
                ),
                elements=out_a[lo:hi].numel(),
                reference=stats,
            )
        )
    return records, bool(ok)


@contextmanager
def cache_guard(torch, core, layer, rec, groups, step, stock_out, r):
    n = rec["n"]
    pools = core._bound.pools
    kv = pools.kv[layer]
    req, pos = step.qsa[0][:n], step.qsa[1][:n]
    table = step.qsa[6]
    check(
        step.rowtile_groups is None
        and rec["pages"] * PAGE > CAP
        and not torch.cuda.is_current_stream_capturing(),
        "not_eager_stock_overflow",
    )
    r["reached_pages"] = check_extents(torch, rec, groups, req, pos)
    edges = torch.tensor(
        sorted({x for lo, hi, _ in groups for x in (lo, hi - 1)}), device=req.device
    )

    def snapshot():
        return sentinel(
            torch, kv, pools.index_cache[layer], pools.position_cache, table, req, pos, edges
        )

    before = snapshot()
    original = stock_out.clone()
    try:
        yield
    finally:
        after = snapshot()
        r["cache_witness_equal"] = all(
            torch.equal(x.contiguous().view(torch.uint8), y.contiguous().view(torch.uint8))
            for x, y in zip(before, after)
        )
        r["stock_return_unchanged"] = torch.equal(
            original.view(torch.int16), stock_out.view(torch.int16)
        )
        check(r["cache_witness_equal"], "sampled_cache_changed")
        check(r["stock_return_unchanged"], "service_destination_changed")


def _run_shadow(
    m, target, layer, proj, qrows, qkv, selected, stock_out, rec, groups, r, cache_state
):
    torch = m.torch
    core = target.core
    step = target._step
    kv = core._bound.pools.kv[layer]
    n = rec["n"]
    req, pos = step.qsa[0][:n], step.qsa[1][:n]
    table = step.qsa[6]
    # Keep private QKV and output buffers. Neither arm below receives the service destination.
    work = torch.empty_like(qkv)
    dest = torch.empty_like(stock_out)
    paths = {"A": ((0, n, rec["pages"]),), "B": groups}

    def call(plan):
        for lo, hi, listed in plan:
            if m._rowtile_takes(kv, hi - lo, listed):
                q = qrows[lo:hi]
            else:
                work[lo:hi].copy_(proj[lo:hi, : core.qkv_width])
                q = m._packed_q(core, work)[lo:hi]
            ans = m._sparse_gqa(
                core, kv, q, table, selected[lo:hi], req[lo:hi], 32, pos[lo:hi], listed
            )
            dest[lo:hi].copy_(ans.reshape(hi - lo, core.q_width))
        return dest

    # One untimed fixed-input A/B for numerical checks; release the second full output before timing.
    a = call(paths["A"]).clone()
    b = call(paths["B"])
    check(torch.equal(a.view(torch.int16), stock_out.view(torch.int16)), "A_not_served_bits")
    check(bool(a.isfinite().all()) and bool(b.isfinite().all()), "nonfinite")
    r["numeric"], ok = numeric(
        torch,
        m,
        core,
        kv,
        qrows,
        table,
        selected,
        req,
        pos,
        groups,
        a.view(n, core.heads_q, core.head_dim),
        b.view(n, core.heads_q, core.head_dim),
    )
    del a, b
    check(ok, "reference_band")
    r["actual_routes"] = {arm: actual_routes(torch, call, path) for arm, path in paths.items()}
    check(
        r["actual_routes"] == {"A": {"direct": 1}, "B": {"widen": 2, "rowtile": 2}},
        "unexpected_GPU_route",
    )
    for _ in range(2):
        for plan in paths.values():
            call(plan)
    torch.cuda.synchronize()
    cache = cache_state()
    r["times"], r["paired_ms"], r["bracket_drift_ms"] = time_calls(torch, call, paths)
    after_cache = cache_state()
    r["cache_file_changes"] = sum(
        cache.get(k) != after_cache.get(k) for k in cache.keys() | after_cache.keys()
    )
    check(r["cache_file_changes"] == 0, "timed_compile")
    r["status"] = (
        "passed"
        if min(r["paired_ms"]) > 0
        and statistics.median(r["paired_ms"]) > statistics.median(r["bracket_drift_ms"])
        else "slow_or_inconclusive"
    )


def compare_context(
    m, target, md, layer, proj, qrows, qkv, selected, stock_out, planner, cache_state, *, sparse
):
    """Compare only the complete context prefix. Return metrics, never the alternate output."""
    step = target._step
    binding = fixed_geometry(target.core, md, step)
    check(layer == binding["first_attention_layer"], "not_first_trunk_layer")
    check(m.torch.cuda.mem_get_info(proj.device)[0] >= 3 * CAP, "insufficient_shadow_headroom")
    pages = step.fp8_pages
    kind, groups = classification(md, sparse, pages, planner)
    check(kind == "mixed_over_cut" and groups is not None, "not_eligible")
    n = md.num_ctx_tokens
    check(0 < n < step.num_tokens and stock_out.shape[0] >= n, "not_mixed_context_prefix")
    check(m.torch.cuda.current_device() == proj.device.index, "wrong_current_device")
    rec = dict(
        n=n,
        q=md.seq_lens[: md.num_contexts].tolist(),
        kv=md.kv_lens_runtime[: md.num_contexts].tolist(),
        pages=pages,
    )
    result = {}
    with cache_guard(m.torch, target.core, layer, rec, groups, step, stock_out[:n], result):
        _run_shadow(
            m,
            target,
            layer,
            proj[:n],
            qrows[:n],
            qkv[:n],
            selected[:n],
            stock_out[:n],
            rec,
            groups,
            result,
            cache_state,
        )
    return result

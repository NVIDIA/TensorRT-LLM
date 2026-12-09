#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Operator-only, on one GB300 in a matching editable build. No server or weights required.

Identical synthetic operands for ONE trunk GQA layer. A is the original full direct route;
B asks the actual candidate planner for two windows. Store/score/selection, graph breaks,
generation, MTP and engine scheduling are not timed. The serialized samples are a mechanism
diagnostic, never an AgentX result. No input archive or network access. --help is CPU-safe.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import statistics
import time
from pathlib import Path
from types import SimpleNamespace as NS

MODULE = "tensorrt_llm._torch.modeling_v2.models.qwen4_exp.qwen3_8_flash_next_fp8__sm_10x__default.modeling"
BASE = "2155a697b7a85f50791cdd1ebae94ae2856013799cf0856ddd8e856041849e60"
PATCHED = "a7cd9fbdde8c30b8444d2bb1f838c2fae4f40101199c04a086b81a6b5e31b6db"
DEFAULT_ROWS = [1537, 1536, 1536, 1536, 1273]
DEFAULT_PAGES = [4100, 4001, 4097, 2500, 1900]
TPB, D, HQ, HK, POOL_SLOTS, WIDTH, HIDDEN_TOPK, CR = 32, 256, 16, 2, 192, 8196, 2048, 4


def csv_ints(text):
    return [int(x) for x in text.split(",")]


def options():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--source",
        choices=("base", "candidate"),
        default="candidate",
        help="Pins the imported target SHA; candidate compares unchanged A path with B in one process.",
    )
    p.add_argument(
        "--rows",
        type=csv_ints,
        default=DEFAULT_ROWS,
        help="Current query lengths, five illustrative requests by default; not recovered from trace.",
    )
    p.add_argument(
        "--kv-lens",
        type=csv_ints,
        default=[p * 32 - i for i, p in enumerate(DEFAULT_PAGES)],
        help="Total logical KV lengths including current rows, same order.",
    )
    p.add_argument(
        "--gen-requests",
        type=int,
        default=186,
        help="Four generation rows/request for mixed shape validation; not timed.",
    )
    p.add_argument("--warm", type=int, default=3)
    p.add_argument("--repeats", type=int, default=7)
    a = p.parse_args()
    if not (
        0 < a.warm <= 20
        and 2 <= a.repeats <= 50
        and len(a.rows) == len(a.kv_lens)
        and a.rows
        and len(a.rows) + a.gen_requests <= POOL_SLOTS
        and a.gen_requests > 0
        and sum(a.rows) + 4 * a.gen_requests <= 8192
        and all(0 < r <= k <= 262144 for r, k in zip(a.rows, a.kv_lens))
    ):
        p.error("outside the bounded c192 mixed-step diagnostic contract")
    return a


def select_positions(pos, gen):
    # Canonical prefix-packed complete groups without repeats, plus the incomplete live group.
    # A shared score ranking per request is synthetic, not an attempt to replay checkpoint scores.
    block_topk = HIDDEN_TOPK // CR
    available = (pos + 1) // CR
    width = max(block_topk, int(available.max()))
    score = torch.rand(1, width, generator=gen, device="cuda")
    cols = torch.arange(width, device="cuda")[None, :]
    j = torch.arange(HIDDEN_TOPK + CR - 1, device="cuda")[None, :]
    out = []
    for a in range(0, len(pos), 64):
        g = available[a : a + 64, None]
        take = g.clamp(max=block_topk)
        end = pos[a : a + 64, None] + 1
        masked = score.expand(len(g), -1).masked_fill(cols >= g, float("-inf"))
        picks = masked.topk(block_topk).indices.sort(dim=1).values
        # Where g<block_topk, choose every visible group rather than a sentinel from topk.
        ordinary = cols[:, :block_topk].expand(len(g), -1)
        picks = torch.where(g < block_topk, ordinary, picks)
        body = picks[:, (j[0] // CR).clamp(max=block_topk - 1)] * CR + j % CR
        tail = g * CR + j - take * CR
        out.append(torch.where(j < take * CR, body, torch.where(tail < end, tail, -1)).int())
    return torch.cat(out)


def operands(args):
    gen = torch.Generator(device="cuda").manual_seed(32017)
    pages = [(k + TPB - 1) // TPB for k in args.kv_lens]
    pool_pages = sum(pages) + 8
    # Random resident physical pages out of a full-length table; bounded input pool rather than
    # a full server's multi-layer interleaved allocation. No page omitted from the logical list.
    table = torch.full((POOL_SLOTS, WIDTH), -1, dtype=torch.int32, device="cuda")
    unused = torch.randperm(pool_pages - 8, generator=gen, device="cuda").int() + 8
    start = 0
    rr = []
    pp = []
    ss = []
    edges = {0, sum(args.rows) - 1}
    row = 0
    for slot, (n, k, count) in enumerate(zip(args.rows, args.kv_lens, pages)):
        table[slot, :count].copy_(unused[start : start + count])
        start += count
        table[slot, 0] = 3
        if count > 10:
            table[slot, 5] = -1
            table[slot, 9] = pool_pages + 3
        pos = torch.arange(k - n, k, device="cuda")
        req = torch.full((n,), slot, dtype=torch.int32, device="cuda")
        pp.append(pos)
        rr.append(req)
        ss.append(select_positions(pos, gen))
        edges.update((row, row + n - 1))
        row += n

    def payload():
        return torch.randint(
            0, 256, (pool_pages, HK, TPB, D // 2), dtype=torch.uint8, device="cuda", generator=gen
        )

    def scales():
        return torch.randint(
            40, 60, (pool_pages, HK, TPB, D // 16), dtype=torch.uint8, device="cuda", generator=gen
        )

    kv = NS(k=payload(), v=payload(), k_scale=scales(), v_scale=scales())
    core = NS(
        head_dim=D,
        softmax_scale=D**-0.5,
        compress_ratio=CR,
        kv_scale_quant_orig=torch.ones(3, dtype=torch.float32, device="cuda"),
    )
    # A compacts the QKV row before direct attention; B's row-tile reads Q in-place from the
    # wider projection. The common Q values and both output copies are the same.
    # Qwen4 target attn_in = qkv + gate (HQ*D) + index_scratch. Query stride does not price the rest of projection.
    compact_width = (HQ + 2 * HK) * D
    proj = torch.randn(
        (sum(args.rows), compact_width + HQ * D + 6 * 128),
        dtype=torch.bfloat16,
        device="cuda",
        generator=gen,
    )
    common = NS(
        core=core,
        kv=kv,
        table=table,
        sel=torch.cat(ss),
        req=torch.cat(rr),
        pos=torch.cat(pp),
        proj=proj,
        compact=proj.new_empty((len(proj), compact_width)),
        out=proj.new_empty((len(proj), HQ, D)),
        edges=sorted(edges),
        pages=sum(pages),
        n=len(proj),
        copy_width=compact_width,
    )
    return common


def execute(m, c, groups):
    for lo, hi, num_pages in groups:
        takes = m._rowtile_takes(c.kv, hi - lo, num_pages)
        if takes:
            q = c.proj[lo:hi, : HQ * D].view(hi - lo, HQ, D)
        else:
            c.compact[lo:hi].copy_(c.proj[lo:hi, : c.copy_width])
            q = c.compact[lo:hi].view(hi - lo, HQ + 2 * HK, D)[:, :HQ]
        part = m._sparse_gqa(
            c.core, c.kv, q, c.table, c.sel[lo:hi], c.req[lo:hi], TPB, c.pos[lo:hi], num_pages
        )
        c.out[lo:hi].copy_(part)
    return c.out


def numerical_probe(m, c, outputs):
    if not all(o.isfinite().all().item() for o in outputs.values()):
        raise ValueError("non-finite output")
    sample = sorted(set(c.edges) | set(range(0, c.n, max(1, c.n // 24))))
    ix = torch.tensor(sample, device="cuda", dtype=torch.long)
    q = c.proj[:, : HQ * D].view(c.n, HQ, D).index_select(0, ix)
    ref = m.qsa_paged_sparse_gqa_nvfp4.reference(
        q,
        c.kv.k,
        c.kv.v,
        c.kv.k_scale,
        c.kv.v_scale,
        c.core.kv_scale_quant_orig,
        c.table,
        c.sel.index_select(0, ix),
        c.req.index_select(0, ix),
        TPB,
        c.core.softmax_scale,
        c.pos.index_select(0, ix),
        CR,
    )
    # tests/unittest/_torch/modeling_v2/_validating.py:27-66; family test _gqa_compare.
    for name, o in outputs.items():
        v = o.index_select(0, ix).float().flatten(0, -2)
        r = ref.float().flatten(0, -2)
        unit = 2**-8
        delta = v - r
        elem = (delta.abs() / r.abs().amax(1, keepdim=True).clamp_min(1e-9)).max().item() / unit
        rms = (
            delta.square().mean().sqrt() / r.square().mean().sqrt().clamp_min(1e-9)
        ).item() / unit
        print(
            json.dumps(
                dict(
                    arm=name, reference_rows=len(sample), max_scaled_ulp=elem, relative_rms_ulp=rms
                )
            )
        )
        if not (elem <= 4.0 and rms <= 2.0):
            raise ValueError("outside existing sparse-GQA reference band; stop")
    if "B" in outputs:
        a, b = outputs["A"], outputs["B"]
        print(
            json.dumps(
                dict(
                    different_bf16_elements=(a.view(torch.int16) != b.view(torch.int16))
                    .sum()
                    .item(),
                    elements=a.numel(),
                    max_abs=(a.float() - b.float()).abs().max().item(),
                )
            )
        )


def measure(m, c, paths, n, warm):
    for _ in range(warm):
        for groups in paths.values():
            execute(m, c, groups)
    torch.cuda.synchronize()
    stats = {arm: [] for arm in paths}
    names = list(paths)
    paired = []
    bracket_drift = []
    # Each block is ABA or BAB, measured serially. Only kernels for this one site participate.
    for i in range(n):
        order = (names + names[:1]) if i % 2 == 0 else (names[::-1] + names[-1:])
        order = order if len(names) > 1 else names
        triplet = []
        for arm in order:
            start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            t0 = time.perf_counter_ns()
            execute(m, c, paths[arm])
            launch = (time.perf_counter_ns() - t0) / 1e6
            stop.record()
            stop.synchronize()
            elapsed = start.elapsed_time(stop)
            stats[arm].append((elapsed, launch))
            triplet.append(elapsed)
        if len(triplet) == 3:
            anchor = (triplet[0] + triplet[2]) / 2
            paired.append(anchor - triplet[1] if order[0] == "A" else triplet[1] - anchor)
            bracket_drift.append(abs(triplet[0] - triplet[2]))
    if paired:
        print(json.dumps(dict(paired_A_minus_B_ms=paired, same_arm_bracket_drift_ms=bracket_drift)))
    for arm, times in stats.items():
        print(
            json.dumps(
                dict(
                    arm=arm,
                    event_span_ms=[x for x, _ in times],
                    host_launch_ms=[x for _, x in times],
                    median_event_ms=statistics.median(x for x, _ in times),
                )
            )
        )


def main():
    a = options()
    global torch
    torch = importlib.import_module("torch")
    m = importlib.import_module(MODULE)
    if not m.__file__:
        raise RuntimeError("loaded target has no source path")
    path = Path(m.__file__).resolve()
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != ({"base": BASE, "candidate": PATCHED}[a.source]):
        raise RuntimeError(f"wrong target source {path}: {digest}")
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_capability() != (10, 3):
        raise RuntimeError("select one GB300, sm103")
    md = NS(
        seq_lens=torch.tensor(a.rows + [4] * a.gen_requests, dtype=torch.int32),
        kv_lens_runtime=torch.tensor(a.kv_lens + [200000] * a.gen_requests, dtype=torch.int32),
        num_contexts=len(a.rows),
        tokens_per_block=TPB,
        num_ctx_tokens=sum(a.rows),
    )
    with torch.inference_mode():
        c = operands(a)
        groups = (
            m._mixed_nvfp4_rowtile_groups(md, c.pages, m._widened_page_bytes(c.kv))
            if a.source == "candidate"
            else None
        )
        control = ((0, c.n, c.pages),)
        paths = {"A": control}
        if a.source == "candidate":
            paths["B"] = groups or control
        print(
            json.dumps(
                dict(
                    source=digest,
                    module=str(path),
                    device=torch.cuda.get_device_name(),
                    step="synthetic mixed context portion only",
                    query=a.rows,
                    kv=a.kv_lens,
                    gen_rows=4 * a.gen_requests,
                    table=[POOL_SLOTS, WIDTH],
                    pages=c.pages,
                    grouped=groups,
                    paths=paths,
                )
            )
        )
        results = {arm: execute(m, c, plan).clone() for arm, plan in paths.items()}
        numerical_probe(m, c, results)
        if (
            a.source == "candidate"
            and groups is None
            and not torch.equal(results["A"].view(torch.int16), results["B"].view(torch.int16))
        ):
            raise ValueError("unchanged route differs")
        measure(m, c, paths, a.repeats, a.warm)
    print("Diagnostic only. No real model quality or end-to-end speedup measured.")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU proof of the source-level traversal and masks; FP32 software model with RNE BF16 rounding.

No GPU, model data, scoring cache or serving runtime. Optional --site is a local NumPy site for this Python.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

REL = (
    "tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/"
    "qwen3_8_flash_next_fp8__sm_10x__default/ops/attention/qsa_triton_kernels__stable_jit.py"
)
BASE = "b6155672f2fe81d47a8e239121daf13e201f6465"
os.environ.update(
    OPENBLAS_NUM_THREADS="1",
    OMP_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
    CUDA_VISIBLE_DEVICES="",
    TZ="UTC",
    LC_ALL="C",
)
p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--site", type=Path)
p.add_argument("repo", type=Path)
args = p.parse_args()
if args.site:
    sys.path.append(str(args.site.resolve(strict=True)))
import numpy as np  # noqa: E402 - Load after applying --site and the CPU thread limits.

WIDTH = 2051
BN = 16
SPLITS = 64
DIM = 256
F32 = np.float32


def kernel(raw):
    return next(
        n
        for n in ast.parse(raw).body
        if isinstance(n, ast.FunctionDef) and n.name == "_qsa_splitk_stable_kernel"
    )


def traversal(node, peeled):
    # Execute the actual source loop, replacing only its math body by an ordinal append.
    loop = next(n for n in node.body if isinstance(n, ast.For))
    bounds = [
        n
        for n in node.body
        if isinstance(n, ast.Assign)
        and isinstance(n.targets[0], ast.Name)
        and n.targets[0].id in ("split_tile_start", "split_tile_end")
    ]

    def require(cond):
        if not cond:
            raise AssertionError("loop AST does not match")

    if isinstance(loop.body[0], ast.If):
        cond = loop.body[0]
        require(len(loop.body) == 1 and not cond.orelse)
        require(ast.unparse(cond.body[0]) == "tile = 2 * split + i if PEEL_VERIFY else i")
        body = cond.body[1:]
        cond.body = cond.body[:1] + ast.parse("seen.append(tile)").body
    else:
        body = loop.body
        loop.body = ast.parse("seen.append(tile)").body
    body_id = hashlib.sha256(ast.dump(ast.Module(body=body, type_ignores=[])).encode()).hexdigest()
    test = compile(
        ast.fix_missing_locations(ast.Module(body=[*bounds, loop], type_ignores=[])),
        "<actual split bounds>",
        "exec",
    )

    def schedule(split, tiles=129, splits=64):
        ns = dict(
            split=split,
            NUM_TILES=tiles,
            NUM_SPLITS=splits,
            PEEL_VERIFY=peeled,
            tl=SimpleNamespace(static_range=range),
            seen=[],
        )
        exec(test, ns)
        return ns["seen"]

    return schedule, body_id


def check_schedules():
    raw = subprocess.check_output(["git", "-C", str(args.repo), "show", BASE + ":" + REL])
    assert (
        hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()
        == "0265172be74a2ded7fa5f0a18f48264328d8784e"
    )
    candidate = (args.repo / REL).read_bytes()
    assert (
        hashlib.sha256(candidate).hexdigest()
        == "2fcdd4aa3321b8f6cbaf798edd29b471b0ef90e6d6851f0dd2e47b4e510bef77"
    )
    old, b1 = traversal(kernel(raw), False)
    off, b2 = traversal(kernel(candidate), False)
    new, b3 = traversal(kernel(candidate), True)
    assert b1 == b2 == b3
    for nt, ns in ((129, 64), (1, 1), (64, 8), (33, 4), (128, 64), (17, 1), (14, 4)):
        for s in range(ns):
            assert old(s, nt, ns) == off(s, nt, ns) == list(range(s * nt // ns, (s + 1) * nt // ns))
    schedules = [[f(s) for s in range(SPLITS)] for f in (old, new)]
    assert schedules[0] == schedules[1] and schedules[0][-1] == [126, 127, 128]
    assert [t for group in schedules[0] for t in group] == list(range(129))
    assert [min(WIDTH - t * BN, BN) for t in range(129)] == [16] * 128 + [3]
    # All other functions / classes, incl. the merge + warm-up, are unchanged in the candidate replica.
    for mode in ["pinned", "candidate"]:
        root = ast.parse(raw if mode == "pinned" else candidate)
        root.body = [n for n in root.body if getattr(n, "name", "") != "_qsa_splitk_stable_kernel"]
        if mode == "pinned":
            before = ast.dump(root)
        else:
            assert ast.dump(root) == before
    print(
        "PASS actual loop AST: 63x2 + [126,127,128], stock/default fallback ranges, identical tile-body AST "
        + b1[:12]
    )
    return schedules


def bf(x):
    # Round FP32 to nearest BF16, ties to even, then widen back to an FP32 container.
    f = np.asarray(x, dtype=np.float32)
    u = f.view(np.uint32)
    rounded = (u + np.uint32(0x7FFF) + ((u >> 16) & 1)) & np.uint32(0xFFFF0000)
    return rounded.view(np.float32)


def bits_eq(a, b):
    return np.array_equal(np.ascontiguousarray(a).view("u4"), np.ascontiguousarray(b).view("u4"))


def make_inputs(role, tail, case, rotation):
    rows, layers = {"trunk4": (4, 10), "extend4": (4, 1), "late1": (1, 1)}[role]
    npage = 79
    rng = np.random.default_rng(125 + rotation)
    # Small physical CPU pool; the full logical table and the role-specific slot strides remain real.
    store = np.empty((npage, layers, 2, 1, 32, DIM), dtype=np.float32)
    kv = store[:, -1]
    for part in (kv[:, 0], kv[:, 1]):
        part[...] = bf(rng.normal(0, 0.5, part.shape))
    packed = np.empty((rows, 6, DIM), dtype=np.float32)
    q = packed[:, :4]
    q[...] = bf(rng.normal(size=q.shape))
    proj = np.empty((rows, 13, DIM), dtype=np.float32)
    gate = proj[:, 6:10, :]
    gate[...] = bf(rng.normal(size=gate.shape))
    table = rng.integers(0, npage, (4, 8196), dtype=np.int32)
    table = table[:, ::-1].copy()
    req = np.full(rows, rotation % 4, np.int32)
    end = 169252 if rotation else 79756
    selected = np.full((rows, WIDTH), -1, np.int32)
    tails = []
    for r in range(rows):
        visible = end + tail + r
        tails.append(visible % 4)
        k = visible // 4
        groups = np.sort(rng.choice(k, 512, replace=False))
        sel = (groups[:, None] * 4 + np.arange(4)).reshape(-1)
        selected[r, :2048] = sel
        selected[r, 2048 : 2048 + tails[-1]] = np.arange(4 * k, visible)
    if case == "holes_and_duplicates":
        table[:, ::13] = -1
        table[:, 5::19] = npage + 1
        selected[:, ::23] = -1
        selected[:, 6::32] = selected[:, 5::32]
        selected[:, 33] = 8196 * 32
        selected[:, 320:336] = -1  # entire leading tile of split 10, then data
    elif case == "invalid_rows":
        selected[:, :] = -1
        req[-1] = 99
    elif case == "empty_tail":
        selected[:, 2016:] = -1  # all three tiles of the last split are empty
    elif case == "tail_witness":
        # A three-column tail dominates only for an independent final page; dropping it is wrong.
        q.fill(0)
        kv[:, 0].fill(0)
        kv[:, 1].fill(0)
        table[:] = np.arange(8196) % npage
        selected[:, :2048] = 0
        selected[:, 2048:] = -1
        selected[:, 2048 : 2048 + tail] = np.arange(64, 64 + tail)
        kv[2, 1, 0, 0:3, :] = bf(np.array(128.0, dtype="f4"))
        gate.fill(0)
    assert (
        q.strides[1:] == (DIM * 4, 4)
        and gate.strides[0] == 3328 * 4
        and kv[:, 0].strides[0] == layers * 16384 * 4
    )
    return q, gate, kv[:, 0, 0], kv[:, 1, 0], table, req, selected


def model(fixture, schedule):
    q, g, k, v, table, req, sel = fixture
    rows = q.shape[0]
    part = np.empty((rows, 64, 4, DIM), "f4")
    lse = np.empty((rows, 64, 4), "f4")
    masks = hashlib.sha256()
    with np.errstate(invalid="ignore", over="ignore", divide="ignore"):
        for r in range(rows):
            for s, tiles in enumerate(schedule):
                m = np.full(4, -np.inf, "f4")
                z = np.zeros(4, "f4")
                acc = np.zeros((4, DIM), "f4")
                for tile in tiles:
                    col = BN * tile + np.arange(BN)
                    to = sel[r, np.minimum(col, WIDTH - 1)]
                    valid = (
                        (col < WIDTH)
                        & (to >= 0)
                        & (to < table.shape[1] * 32)
                        & (0 <= req[r] < table.shape[0])
                    )
                    pos = np.maximum(to, 0)
                    pg = table[
                        np.clip(req[r], 0, 3), np.minimum(pos // 32, table.shape[1] - 1)
                    ].astype(np.int64)
                    valid &= (pg >= 0) & (pg < k.shape[0])
                    pp = np.where(valid, pg, 0)
                    off = pos % 32
                    # Track logical column, validity and ordered physical ordinal, not addresses or payload.
                    masks.update(
                        np.stack((col, valid, np.where(valid, pg * 32 + off, -1)))
                        .astype("<i8")
                        .tobytes()
                    )
                    keys = np.where(valid[:, None], k[pp, off], F32(0))
                    vals = np.where(valid[:, None], v[pp, off], F32(0))
                    score = np.where(
                        valid[None, :],
                        (q[r] @ keys.T) * F32((1 / 16) * 1.4426950408889634),
                        F32(-np.inf),
                    )
                    nxt = np.maximum(m, score.max(axis=1))
                    corr = np.exp2(m - nxt)
                    p = np.where(valid[None, :], np.exp2(score - nxt[:, None]), F32(0))
                    # Deliberately do not repair -inf - -inf or skip empty tiles.
                    acc = (bf(p) @ vals) + acc * corr[:, None]
                    z = z * corr + p.sum(axis=1, dtype="f4")
                    m = nxt
                present = z > 0
                part[r, s] = np.where(
                    present[:, None], acc / np.maximum(z[:, None], F32(1e-20)), F32(0)
                )
                lse[r, s] = np.where(present, m + np.log2(np.maximum(z, F32(1e-20))), F32(-np.inf))
        mx = lse.max(axis=1, keepdims=True)
        weights = np.exp2(np.where(mx > -np.inf, lse - mx, F32(-np.inf)))
        den = weights.sum(axis=1, dtype="f4")
        merged = (part * weights[:, :, :, None]).sum(axis=1, dtype="f4")
        attn = bf(np.where(den[:, :, None] > 0, merged / den[:, :, None], F32(0)))
        gated = bf(attn * (F32(1) / (F32(1) + np.exp(-g))))
    return masks.hexdigest(), part, lse, attn, gated


def main():
    old, new = check_schedules()
    cases = 0
    wrong = 0
    seen = set()
    for role in ("trunk4", "extend4", "late1"):
        for case, tail in [("full", t) for t in range(4)] + [
            ("holes_and_duplicates", 1),
            ("invalid_rows", 2),
            ("empty_tail", 3),
            ("tail_witness", 3),
        ]:
            fixture = make_inputs(role, tail, case, tail % 2)
            a = model(fixture, old)
            b = model(fixture, new)
            assert a[0] == b[0] and all(bits_eq(x, y) for x, y in zip(a[1:], b[1:])), (
                role,
                case,
                tail,
            )
            assert np.isfinite(a[-1]).all()
            if case == "invalid_rows":
                assert (a[1] == 0).all() and np.isneginf(a[2]).all() and (a[-1] == 0).all()
            if case == "empty_tail":
                assert (a[1][:, -1] == 0).all() and np.isneginf(a[2][:, -1]).all()
            if case == "full":
                seen.update(int((row[2048:] >= 0).sum()) for row in fixture[-1])
            if case == "holes_and_duplicates":
                skipped = list(old)
                skipped[10] = [21]  # wrong: ignore empty leading tile 20
                bad = model(fixture, skipped)
                assert np.isneginf(a[2][:, 10]).all() and np.isfinite(bad[2][:, 10]).all()
                assert not bits_eq(a[-1], bad[-1])
            if case == "tail_witness":
                broken = old[:-1] + [old[-1][:-1]]
                bad = model(fixture, broken)
                assert not bits_eq(bad[-1], a[-1])
                wrong += 1
            cases += 1
    assert seen == {0, 1, 2, 3}
    print(
        f"PASS {cases} matched CPU cases (10-layer trunk4 / draft-extend4 / late draft1); "
        "ordered slot+mask traces, FP32 partial/LSE, BF16 merge and gate bits"
    )
    print(
        "PASS tail occupancies 0..3, duplicate selections, aliased/unmapped/out-of-pool pages, "
        f"invalid request, first empty tile and wholly empty row/split; dropping tile 128 failed in {wrong}/3 roles"
    )
    print(
        "LIMIT: software FP32 matmul/sum/exp2 and explicit BF16 RNE; "
        "no GPU tensor-core arithmetic, PDL, graph replay or timing tested."
    )


if __name__ == "__main__":
    main()

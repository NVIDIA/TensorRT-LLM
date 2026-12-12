#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU differential check on isolated A/B sources; never imports the engine or reads archives.

Uses exact function bodies; GPU operations at the attention boundary are witnesses, not a
numerical model of the GPU kernels. Run with Python 3.11 and CPU PyTorch.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib
import os
import random
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace as NS
from typing import NamedTuple
from unittest.mock import patch

REL = "tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_fp8__sm_10x__default/modeling.py"
BASE = "2155a697b7a85f50791cdd1ebae94ae2856013799cf0856ddd8e856041849e60"
CANDIDATE = "a7cd9fbdde8c30b8444d2bb1f838c2fae4f40101199c04a086b81a6b5e31b6db"
ENV = "TRTLLM_MODELING_V2_NVFP4_MIXED_ROWTILE_GROUPS"
OLD_ENV = "TRTLLM_MODELING_V2_ROWTILE_SCRATCH_GROUPS"
CAP, PAGE, TPB, MIN = 1 << 30, 65536, 32, 2048
ROWS = [1537, 1536, 1536, 1536, 1273]
PAGES = [4100, 4001, 4097, 2500, 1900]
LENS = [p * TPB - i for i, p in enumerate(PAGES)]


def pick(tree: ast.Module, name: str) -> ast.FunctionDef | ast.ClassDef:
    node: ast.Module | ast.FunctionDef | ast.ClassDef = tree
    for part in name.split("."):
        node = next(
            n
            for n in node.body
            if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == part
        )
    assert not isinstance(node, ast.Module)
    return node


def load(text, which):
    tree = ast.parse(text)
    names = [
        "_PrefillStep",
        "_widened_page_bytes",
        "_rowtile_takes",
        "_fp8_context_pages",
        "_rowtile_scratch_groups",
        "_verify_rows",
        "PrefillTarget.__init__",
        "PrefillTarget.prepare",
        "PrefillTarget._attention_core",
    ]
    if which == "B":
        names += ["_mixed_nvfp4_rowtile_groups"]
    body: list[ast.stmt] = [ast.ImportFrom("__future__", [ast.alias("annotations")], 0)]
    body.extend(pick(tree, n) for n in names)
    scope = dict(
        torch=torch,
        nn=torch.nn,
        NamedTuple=NamedTuple,
        _FP8_ROWTILE_MAX_SCRATCH=CAP,
        _ROWTILE_MIN_ROWS=MIN,
        _GRAPH_BREAKS_MAX_TOKENS=4096,
        _QSA_POSITION_AXES=3,
        _QWEN4_35B_A3B_SHAPE=(40, 2048, 256, 16, 32, 248320),
        QM_NVFP4_KV_CACHE=2,
        QM_FP8_KV_CACHE=1,
        _weights=NS(switch=lambda env: os.environ.get(env) == "1"),
        ROWTILE_SCRATCH_GROUPS_ENV=OLD_ENV,
        _NVFP4_MIXED_GROUPS_ENV=ENV,
        _prefill_split_enabled=lambda *a: False,
        _RowOrder=object,
        _KvRangeProbe=NS(for_target=lambda *a: None),
        step_contract_enabled=lambda: False,
        _layer_views=lambda c: c._bound.pools.kv,
        _stack_views=lambda c: None,
        _keyed_eager_on_graph=lambda fn, **kw: fn,
        _pool=NS(check_verify_width=lambda p: None, check_replay_width=lambda r, p: None),
        _verify_state=lambda *a: ("verify",),
        cu_seqlens_from_seq_lens=lambda x, dt: torch.nn.functional.pad(
            x.cumsum(0, dtype=dt), (1, 0)
        ),
    )
    exec(
        compile(
            ast.fix_missing_locations(ast.Module(body=body, type_ignores=[])), "<pr source>", "exec"
        ),
        scope,
    )
    return scope


def make_md(rows, lens, gen=744, pad=0):
    n = len(rows)
    gs = [4] * (gen // 4) if gen % 4 == 0 else [1] * gen
    qr = rows + gs
    kl = lens + [261111] * len(gs)
    q = torch.tensor(qr, dtype=torch.int32)
    k = torch.tensor(kl, dtype=torch.int32)
    cu = torch.nn.functional.pad(q.long().cumsum(0), (1, 0))
    ids = torch.repeat_interleave(torch.arange(len(q), dtype=torch.int32), q.long())
    pos = (k - q)[ids.long()].long() + torch.arange(len(ids)) - cu[ids.long()]

    def padded(x, v):
        return torch.nn.functional.pad(x, (0, pad), value=v)

    # Non-identity physical IDs, aliases, holes, out-of-pool; extra slots are garbage and not context.
    t = (torch.arange(192 * 8196, dtype=torch.int32).reshape(192, 8196) * 17) % 127
    t[:, 0] = 3
    t[:, 5::19] = -1
    t[:, 7::23] = 233
    return NS(
        seq_lens=q,
        seq_lens_cuda=q,
        kv_lens_runtime=k,
        num_contexts=n,
        num_seqs=len(q),
        num_tokens=len(ids),
        num_ctx_tokens=sum(rows),
        padded_num_tokens=len(ids) + pad,
        tokens_per_block=TPB,
        qsa_req_idx_per_token=padded(ids, 191),
        qsa_logical_positions=padded(pos, 10**9),
        qsa_sequence_lengths=padded(k[ids.long()], 0),
        qsa_visible_blocks=padded(((pos + 1) // 4).int(), 0),
        qsa_topk_indices=torch.zeros(len(ids) + pad, 1, dtype=torch.int32),
        qsa_topk_row_starts=torch.zeros(len(ids) + pad, dtype=torch.int32),
        qsa_block_table=t,
        mamba_metadata=NS(
            state_indices=torch.arange(len(q), dtype=torch.int32),
            has_initial_states=k[:n] > q[:n],
            query_start_loc=cu.int(),
            query_start_loc_long=cu,
        ),
    )


def target(scope, mode=2, on=False, world=1, layers=40):
    def empty(*args, **kw):
        return None

    ks = torch.zeros(
        1, 2, 32, 128 if mode == 2 else 256, dtype=torch.uint8 if mode == 2 else torch.float8_e4m3fn
    )
    kv = {i: NS(k=ks, k_scale=ks if mode == 2 else None) for i in (3, 7)}
    c = NS(
        mapping=NS(world_size=world),
        quant_mode=mode,
        num_layers=layers,
        heads_kv=2,
        head_dim=256,
        mtp_enabled=True,
        attn_layers=[3, 7],
        dp_size=1,
        attn_tp_size=world,
        tp_sum=empty,
        _dp_pad_rows=empty,
        dense_threshold=32,
        token_topk=8,
        compress_ratio=4,
        qkv_width=1,
        q_width=1,
        _bound=NS(
            pools=NS(kv=kv, index_cache={3: 3, 7: 7}, position_cache=None, ple_state=(None, None)),
            replay=None,
        ),
        spec_rollback=NS(begin=empty, discard=empty, stage_index=empty),
    )
    t = NS(
        _attention_core=empty,
        _attention_core_graph=empty,
        _attn_graph_key=empty,
        _gdn_core=empty,
        _gdn_core_graph=empty,
        _gdn_graph_key=empty,
        _check_step_contract=empty,
        _split_of=empty,
        _split_context_rows=lambda r: False,
        _qsa_padded_rows=empty,
        step_args=lambda m: {"num_ctx_tokens": m.num_ctx_tokens, "num_contexts": m.num_contexts},
    )
    with patch.dict(os.environ, {ENV: "1" if on else "0", OLD_ENV: "0"}):
        scope["__init__"](t, c)
    return t


def prepare(scope, t, m):
    z = torch.zeros(m.padded_num_tokens, dtype=torch.int32)
    ngen = m.num_seqs - m.num_contexts
    spec = NS(runtime_draft_len=3) if ngen and m.num_tokens - m.num_ctx_tokens == 4 * ngen else None
    scope["prepare"](t, m, z, z.expand(3, -1), None, spec)
    return t._step.rowtile_groups


def check_layer(scope, t, m, i):
    logs = []
    calls = []
    indices = m.qsa_req_idx_per_token[: m.num_tokens]
    logical = m.qsa_logical_positions[: m.num_tokens]
    bt = m.qsa_block_table

    def fixed_index(*a):
        calls.append("index")
        assert a[-1][2] is bt

    def fixed_store(*a):
        calls.append("KV")
        assert a[-2] is bt and torch.equal(a[4], indices) and torch.equal(a[5], logical)

    def score(
        core, layer, q, table, pos, req, tpb, vis, seq, ids, starts, lo, hi, context, out, order
    ):
        calls.append(("select", layer, lo, hi, context))
        assert table is bt and layer == i
        p = pos[lo:hi, None]
        offs = torch.arange(out.shape[1])
        out.copy_((p - offs - i).clamp(min=-1).int())
        out[:, 2] = -1
        out[:, 3] = 5 * TPB
        out[:, 4] = 7 * TPB
        out[:, 5] = 0

    def consume(core, kv, q, table, sel, req, tpb, pos, pages):
        assert table is bt and kv is t.core._bound.pools.kv[i]
        lo = q[0, 0, 0].long().item()
        hi = lo + q.shape[0]
        assert torch.equal(q[:, 0, 0], torch.arange(lo, hi).float()) and torch.equal(
            req, indices[lo:hi]
        )
        is_ctx = pos is not None
        taken = is_ctx and scope["_rowtile_takes"](kv, hi - lo, pages)
        if is_ctx:
            assert torch.equal(pos, logical[lo:hi]) and hi <= m.num_ctx_tokens
        else:
            assert lo == m.num_ctx_tokens and hi == m.num_tokens
        logs.append((lo, hi, "tile" if taken else "direct" if is_ctx else "gen", pages))
        # Baseline mask and row-local NVFP4 addressing. On a tiled slice build the same
        # remap as the unchanged widening op and check every selected address against direct.
        lp = sel.clamp(min=0).long() // TPB
        pg = table[req[:, None].long(), lp]
        valid = (sel >= 0) & (pg >= 0) & (pg < 127)
        if taken:
            assert pos is not None and pages * PAGE <= CAP
            last = torch.full((192,), -1, dtype=torch.long)
            last.scatter_reduce_(0, req.long(), pos.long(), reduce="amax")
            counts = (last + TPB) // TPB
            assert int(counts.sum()) == pages
            offsets = counts.cumsum(0) - counts
            cols = torch.arange(bt.shape[1])
            listed = cols[None, :] < counts[:, None]
            # The offset begins anew for each group, but request IDs and manager table do not.
            dst = offsets[:, None] + cols[None, :]
            remap = torch.where(listed & (bt >= 0) & (bt < 127), dst, -1)
            scratch = torch.full((pages,), -1, dtype=torch.int32)
            scratch[dst[listed]] = bt[listed]
            dp = remap[req[:, None].long(), lp]
            mask = (sel >= 0) & (dp >= 0) & (dp < pages)
            assert torch.equal(valid, mask) and torch.equal(pg[valid], scratch[dp[mask]])
        witness = torch.where(valid, pg * 31 + sel % TPB + i, 0).float().sum(dim=1) + q[:, 0, 0]
        return witness[:, None, None]

    scope.update(
        _index_plane=fixed_index,
        _store_kv=fixed_store,
        _index_query=lambda c, x: x,
        _attn_in_heads=lambda c, x: (x[:, :1].view(-1, 1, 1), None, None),
        _packed_q=lambda c, x: x.view(-1, 1, 1),
        _score_and_select=score,
        _sparse_gqa=consume,
    )
    proj = torch.zeros(m.padded_num_tokens, 3)
    proj[:, 0] = torch.arange(len(proj))
    z = torch.empty_like(proj[:, :1]).contiguous()
    out = torch.full_like(z, float("nan"))
    scope["_attention_core"](t, proj, z, proj, out, i)
    assert out[m.num_tokens :].eq(0).all() and out.isfinite().all()
    return out, calls, logs


def differential(scopes):
    arms = {v: target(s, on=True) for v, s in scopes.items()}
    cases = [
        ("eligible", ROWS, LENS, 744, 30, ((0, 3073, 8101), (3073, 7418, 8497))),
        ("remapped same shell: five requests fit", ROWS, [3100 * 32 - 3] * 5, 744, 30, None),
        ("3427 rows, over budget", [600, 700, 800, 650, 677], LENS, 744, 0, None),
        ("empty chunk declines", [0, 3073, 2000, 1000, 1345], LENS, 744, 5, None),
        ("pure context declines", ROWS, LENS, 0, 7, None),
    ]
    for name, rs, ks, gen, pad, want in cases:
        m = make_md(rs, ks, gen, pad)
        if name.startswith("remapped"):
            m.qsa_block_table[: len(rs), 4] = 83
        orig = m.qsa_block_table.clone()
        assert prepare(scopes["A"], arms["A"], m) is None
        assert prepare(scopes["B"], arms["B"], m) == want
        for i in (3, 7):
            ao, ac, al = check_layer(scopes["A"], arms["A"], m, i)
            bo, bc, bl = check_layer(scopes["B"], arms["B"], m, i)
            assert ac == bc and torch.equal(ao, bo) and torch.equal(orig, m.qsa_block_table)
            if want:
                assert (
                    al[0][2] == "direct"
                    and all(x[2] == "tile" for x in bl[:2])
                    and al[-1] == bl[-1]
                )
            else:
                assert al == bl
        print(f"PASS {name}: A={al} B={bl}")
    for t in (
        target(scopes["B"], on=False),
        target(scopes["B"], on=True, world=2),
        target(scopes["B"], on=True, mode=1),
        target(scopes["B"], on=True, layers=48),
    ):
        assert not t._mixed_nvfp4_token_bytes
        assert prepare(scopes["B"], t, make_md(ROWS, LENS)) is None
    print("PASS opt-out, non-TP1, FP8 and other target guards; no change to routing")


def planner_checks(s):
    fn = s["_mixed_nvfp4_rowtile_groups"]
    rng = random.Random(36519)
    cap = CAP // PAGE
    positive = 0

    def run(rows, ks, listed, n=None):
        m = NS(
            tokens_per_block=32,
            num_contexts=len(rows),
            num_ctx_tokens=sum(rows) if n is None else n,
            seq_lens=torch.tensor([*rows, 4, 4], dtype=torch.int32),
            kv_lens_runtime=torch.tensor([*ks, 261111, 255555], dtype=torch.int32),
        )
        return fn(m, listed, PAGE)

    # Exactly cap is not an overflow; cap+1, both row cutoffs inclusive, one short fails.
    assert run([2048, 2048], [8192 * 32, 8192 * 32], cap) is None
    assert run([2048, 1024, 1024], [8192 * 32, 4096 * 32, 4096 * 32 + 1], cap + 1) == (
        (0, 2048, 8192),
        (2048, 4096, 8193),
    )
    assert run([2047, 1024, 1025], [8192 * 32, 4096 * 32, 4096 * 32 + 1], cap + 1) is None
    assert run([2048, 2048, 2048, 2048], [8192 * 32] * 4, 2 * cap) == (
        (0, 4096, cap),
        (4096, 8192, cap),
    )
    assert run([1500] * 5, [8192 * 32] * 5, 5 * 8192) is None
    assert run(ROWS, LENS, sum(PAGES) + 1) is None and run(ROWS, LENS, sum(PAGES), n=7417) is None
    assert run(ROWS, [1, *LENS[1:]], sum(PAGES)) is None
    assert run([6000, 350, 350, 350, 368], LENS, sum(PAGES)) is None
    for _ in range(2500):
        c = rng.randint(1, 9)
        rs = [rng.randrange(0, 2500) for _ in range(c)]
        ks = [rng.randrange(max(r, 1), 262145) for r in rs]
        pg = [(k + 31) // 32 for k in ks]
        total = sum(pg)
        claimed = run(rs, ks, total)
        choices = []
        if total > cap and all(rs):
            for j in range(1, c):
                a, b = sum(rs[:j]), sum(rs[j:])
                p, q = sum(pg[:j]), sum(pg[j:])
                if min(a, b) >= MIN and max(p, q) <= cap:
                    choices.append((max(p, q), j, ((0, a, p), (a, a + b, q))))
        expect = min(choices)[2] if choices else None
        assert claimed == expect, (rs, ks, claimed, expect)
        positive += claimed is not None
    print(
        "PASS exact thresholds, independent page ceilings, no cut, length/budget mismatch; 2500 seeded partitions,",
        positive,
        "feasible",
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "repo", type=Path, help="patched checkout containing the frozen baseline object"
    )
    ap.add_argument("--cpu-torch-root", type=Path)
    args = ap.parse_args()
    os.environ.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    if args.cpu_torch_root:
        sys.path.insert(0, str(args.cpu_torch_root))
    global torch
    torch = importlib.import_module("torch")
    torch.set_num_threads(1)
    assert torch.empty(0).device.type == "cpu"
    source = {
        "A": subprocess.check_output(
            [
                "git",
                "-C",
                str(args.repo),
                "show",
                "b6155672f2fe81d47a8e239121daf13e201f6465:" + REL,
            ],
            text=True,
        ),
        "B": (args.repo / REL).read_text(),
    }
    assert [hashlib.sha256(s.encode()).hexdigest() for s in source.values()] == [BASE, CANDIDATE]
    # No draft, numerical op, store/select or generator method has changed, including AST constants.
    for n in (
        "PrefillTarget.mtp_forward",
        "PrefillTarget._attention_core",
        "PrefillTarget._draft_extend_query_rows",
        "_sparse_gqa",
        "_sparse_gqa_rowtile",
        "_rowtile_takes",
        "_sparse_gqa_ungated",
        "_rowtile_scratch_groups",
        "DecodeTarget",
    ):
        same = [ast.dump(pick(ast.parse(s), n)) for s in source.values()]
        assert same[0] == same[1], n
    print("source A/B:", BASE, CANDIDATE, "torch", torch.__version__)
    print(
        "PASS unchanged trunk consumer, draft/IndexShare, generation, FP8 planner and kernel dispatch ASTs"
    )
    scopes = {v: load(s, v) for v, s in source.items()}
    planner_checks(scopes["B"])
    differential(scopes)
    print("PASS CPU contracts only; CUDA numerics, model quality and timing not tested.")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU differential check. Run with Python 3.10+ and CPU PyTorch, passing the PR worktree.

Loads only the named, exact source definitions (not TRT-LLM, CUDA, Triton or CUTLASS).
Real PrefillTarget.prepare + _attention_core + sparse dispatch; GPU widening is replaced by
its own repo CPU reference and the row-tile consumer by a table/readout witness. This is a
metadata and invocation test, not a GPU attention, model-quality or performance test.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace as NS
from typing import Any, NamedTuple

BASE = "b6155672f2fe81d47a8e239121daf13e201f6465"
DIR = Path(
    "tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_fp8__sm_10x__default"
)
TPB, HEADS, DIM, POOL = 32, 1, 16, 23
CAP = 1 << 30


def definition(text: str, name: str) -> ast.FunctionDef | ast.ClassDef:
    node: ast.Module | ast.ClassDef | ast.FunctionDef = ast.parse(text)
    for part in name.split("."):
        node = next(
            n
            for n in node.body
            if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name == part
        )
    assert not isinstance(node, ast.Module)
    return node


def load(text: str, names: list[str], scope: dict[str, Any]) -> None:
    body: list[ast.stmt] = [ast.ImportFrom("__future__", [ast.alias("annotations")], 0)]
    body.extend(definition(text, name) for name in names)
    tree = ast.Module(body=body, type_ignores=[])
    exec(compile(ast.fix_missing_locations(tree), "<extracted repo definitions>", "exec"), scope)


def git_text(repo: Path, rel: Path) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), "show", f"{BASE}:{rel}"],
        check=True,
        stdout=subprocess.PIPE,
        text=True,
    ).stdout


def identical(a, b, label):
    assert a.dtype == b.dtype and a.shape == b.shape, (label, a.shape, b.shape, a.dtype, b.dtype)
    assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)), label


def make_pool(mode, seed):
    g = torch.Generator().manual_seed(seed)

    def data(w):
        return torch.randint(0, 256, (POOL, HEADS, TPB, w), generator=g, dtype=torch.uint8)

    if mode == "nvfp4":

        def scale():
            # Positive, finite e4m3 block scales, nonuniform between layers and between K/V.
            return torch.randint(
                35, 90, (POOL, HEADS, TPB, DIM // 16), generator=g, dtype=torch.uint8
            )

        return NS(k=data(DIM // 2), v=data(DIM // 2), k_scale=scale(), v_scale=scale())
    dtype = torch.float8_e4m3fn if mode == "fp8" else torch.bfloat16
    return NS(
        k=data(DIM).float().sub(127).to(dtype),
        v=data(DIM).float().sub(127).to(dtype),
        k_scale=None,
        v_scale=None,
    )


def setup(scope, table, references):
    log = NS(layout_widths=[], grids=[], rosters=[], widened=[], fallback=[], selection_calls=[])
    if "_widening_layout" in scope:
        original = scope["_widening_layout"]

        def counted(bt, req, pos, tpb):
            log.layout_widths.append((bt.shape[0], req.numel()))
            return original(bt, req, pos, tpb)

        scope["_widening_layout"] = counted

    def widen(*args):
        bt, slots, counts, offsets, fresh, kout, vout = args[-7:]
        assert slots.dtype == torch.int32 and counts.dtype == offsets.dtype == torch.int64
        assert bt.shape == fresh.shape and fresh.eq(-1).all()
        if slots.numel() > 0:
            assert counts.min() >= 0 and counts.max() <= bt.shape[1]
            assert (counts.sum() <= kout.shape[0]).item()
        # An empty request with a carried prefix can give the host allocation spare pages.
        # Poison them identically to check that the remap never makes them reachable.
        kout.fill_(-199)
        vout.fill_(197)
        log.grids.append((slots.numel(), min(bt.shape[1], 1024)))
        log.rosters.append((slots.clone(), counts.clone(), offsets.clone()))
        kr, vr, tr = references[len(args)](None, *args)
        kout.copy_(kr)
        vout.copy_(vr)
        fresh.copy_(tr)
        log.widened.append((kr, vr, tr))
        return kout, vout, fresh

    def sparse_readout(**kw):
        # Witness the exact selected ids, row order, holes and remapped addresses. Not softmax.
        k, v, bt = kw["k_cache"], kw["v_cache"], kw["block_table"]
        assert torch.equal(bt, log.widened[-1][2])
        ids, req = kw["selected_tokens"].long(), kw["request_indices"].long()[:, None]
        lp, off = ids.clamp(min=0) // TPB, ids.clamp(min=0) % TPB
        pg = bt[req, lp.clamp(max=bt.shape[1] - 1)].long()
        mask = (ids >= 0) & (lp < bt.shape[1]) & (pg >= 0) & (pg < k.shape[0])
        rows = k[pg.clamp(min=0), 0, off].float() + v[pg.clamp(min=0), 0, off].float()
        return torch.where(mask[:, :, None], rows, 0).sum(dim=1).to(torch.bfloat16)[:, None, :]

    def fallback(*args, **kw):
        q = args[0] if args else kw["q"]
        call_table = args[6] if args else kw["block_table"]
        if call_table is not None:
            assert call_table.shape == table.shape, "per-row and generation callers keep full table"
        log.fallback.append(q.shape[0])
        return torch.zeros_like(q)

    scope.update(
        qsa_fp8_pages_to_bf16=widen,
        qsa_nvfp4_pages_to_bf16=widen,
        qsa_sparse_gqa_rowtile=sparse_readout,
        qsa_paged_sparse_gqa=fallback,
        qsa_paged_sparse_gqa_nvfp4=fallback,
        qsa_paged_sparse_gqa_nvfp4_decode=fallback,
        qsa_sparse_gqa_splitk_cute=NS(serves=lambda *args: False),
        qsa_sparse_gqa_grouped_cute=NS(serves=lambda *args: False),
    )
    return log


def runtime(text, candidate, table, refs, pools):
    n = "PrefillTarget."
    names = [
        "_widened_page_bytes",
        "_fp8_context_pages",
        "_rowtile_takes",
        "_rowtile_scratch_groups",
        "_verify_rows",
        "_PrefillStep",
        "_sparse_gqa_rowtile",
        "_sparse_gqa",
        "_sparse_gqa_ungated",
        n + "prepare",
        n + "_split_of",
        n + "_qsa_padded_rows",
        n + "_attention_core",
    ]
    if candidate:
        names += ["_WideningLayout", "_widening_layout"]
    s: dict[str, Any] = dict(
        torch=torch,
        NamedTuple=NamedTuple,
        nn=torch.nn,
        _ROWTILE_MIN_ROWS=2048,
        _GRAPH_BREAKS_MAX_TOKENS=4096,
        _FP8_ROWTILE_MAX_SCRATCH=CAP,
        _GROUPED_DECODE_MIN_REQUESTS=32,
        _QSA_POSITION_AXES=3,
        _RowOrder=object,
        QM_FP8_KV_CACHE="fp8",
        QM_NVFP4_KV_CACHE="nvfp4",
        cu_seqlens_from_seq_lens=lambda x, dtype: torch.nn.functional.pad(
            x.cumsum(0, dtype=dtype), (1, 0)
        ),
        _pool=NS(check_verify_width=lambda p: None, check_replay_width=lambda replay, p: None),
        _verify_state=lambda *args: ("verify",),
    )
    load(text, names, s)
    log = setup(s, table, refs)
    # Model arithmetic is deliberately not mocked as a quality oracle: only its call order,
    # layer-specific selection and K/V inputs to the changed dispatch are under test.
    idx = {i: i for i in pools}
    p = NS(kv=pools, index_cache=idx, ple_state=[None, None], position_cache=table)
    rollback = NS(discard=lambda: None, begin=lambda **kw: None, stage_index=lambda x: None)
    c = NS(
        attn_layers=list(pools),
        _bound=NS(pools=p, replay=None),
        max_num_tokens=8192,
        dense_threshold=128,
        mtp_enabled=True,
        spec_rollback=rollback,
        _dp_pad_rows=lambda *args: None,
        head_dim=DIM,
        softmax_scale=DIM**-0.5,
        compress_ratio=4,
        token_topk=8,
        q_width=DIM,
        qkv_width=DIM,
        kv_scale_quant_orig=torch.tensor([1.0, 0.5, 2.0]),
    )
    t = NS(
        core=c,
        _live_rows=None,
        _coords_buf=None,
        _layers=pools,
        _kv_probe=None,
        _rowtile_groups=False,
        _reuse_widening_layout=candidate,
        _split_context_rows=lambda r: False,
        _check_step_contract=lambda md: None,
        step_args=lambda md: {"num_ctx_tokens": md.num_ctx_tokens, "num_contexts": md.num_contexts},
    )
    t._split_of = lambda *a: s["_split_of"](t, *a)
    t._qsa_padded_rows = lambda *a: s["_qsa_padded_rows"](t, *a)
    s.update(
        _attn_in_heads=lambda core, proj: (proj[:, None, :DIM], None, None),
        _packed_q=lambda core, qkv: qkv[:, None, :DIM],
        _index_query=lambda core, x: x,
        _index_plane=lambda *args: None,
        _store_kv=lambda *args: None,
    )

    def select(
        core, idx, qidx, bt, logical, req, tpb, vis, seq, indices, starts, lo, hi, ctx, out, order
    ):
        assert bt is table and tpb == TPB
        log.selection_calls.append((idx, lo, hi, ctx))
        out.copy_(
            (logical[lo:hi, None].clamp(min=0) - torch.arange(out.shape[1]) - idx).clamp(min=-1)
        )

    s["_score_and_select"] = select
    return NS(s=s, t=t, log=log)


def metadata(table, segments, gens, pad=0):
    # Same request numbering and absolute logical-position formula as QSA metadata.py:275-296.
    parts = segments + gens
    lens = torch.tensor([n for prefix, n in parts], dtype=torch.int32)
    total = int(lens.sum())
    contexts = len(segments)
    nctx = sum(n for _, n in segments)
    req = torch.repeat_interleave(torch.arange(len(parts), dtype=torch.int32), lens.long())
    cu = torch.nn.functional.pad(lens.cumsum(0), (1, 0))
    prefix = torch.tensor([p for p, _ in parts])
    pos = prefix[req.long()] + torch.arange(total) - cu[req.long()]
    kv_lens = prefix + lens
    initial = prefix[:contexts] > 0
    rows = total + pad

    def padded(a, v):
        return torch.nn.functional.pad(a, (0, pad), value=v)

    return NS(
        num_tokens=total,
        padded_num_tokens=rows,
        num_seqs=len(parts),
        num_contexts=contexts,
        num_ctx_tokens=nctx,
        tokens_per_block=TPB,
        kv_lens_runtime=kv_lens,
        seq_lens=lens,
        seq_lens_cuda=lens,
        qsa_req_idx_per_token=padded(req, table.shape[0] - 1),
        qsa_logical_positions=padded(pos, 10**8),
        qsa_sequence_lengths=padded(kv_lens[req.long()], 1),
        qsa_visible_blocks=padded(((pos + 1) // 4).int(), 0),
        qsa_block_table=table,
        qsa_topk_indices=torch.zeros(rows, 2, dtype=torch.int32),
        qsa_topk_row_starts=torch.zeros(rows, dtype=torch.int32),
        mamba_metadata=NS(
            state_indices=torch.arange(len(parts), dtype=torch.int32),
            has_initial_states=initial,
            query_start_loc=cu.int(),
            query_start_loc_long=cu,
        ),
    )


def prepare(rt, md, mode):
    rt.t.core.quant_mode = mode
    ids = torch.zeros(md.padded_num_tokens, dtype=torch.int32)
    spec = (
        NS(runtime_draft_len=3)
        if md.num_tokens - md.num_ctx_tokens == 4 * (md.num_seqs - md.num_contexts) > 0
        else None
    )
    rt.s["prepare"](rt.t, md, ids, torch.zeros(3, len(ids), dtype=torch.int32), None, spec)
    return rt.t._step


def run_layers(rt, md):
    rows = md.padded_num_tokens
    proj = torch.zeros(rows, DIM, dtype=torch.bfloat16)
    results = []
    for i in rt.t._layers:
        out = torch.full_like(proj, float("nan"))
        rt.s["_attention_core"](rt.t, proj, torch.empty_like(proj), proj, out, i)
        assert not torch.isnan(out).any() and out[md.num_tokens :].eq(0).all()
        results.append(out)
    return results


def compare(name, arms, table, mode, contexts, gens, pad=0, shrink=True, cap=CAP, grouped=False):
    md = metadata(table, contexts, gens, pad)
    runs = []
    for rt in arms:
        rt.t._rowtile_groups = grouped
        rt.s["_FP8_ROWTILE_MAX_SCRATCH"] = cap
        for collection in vars(rt.log).values():
            collection.clear()
        step = prepare(rt, md, mode)
        assert bool(step.rowtile_groups) == grouped
        runs.append(run_layers(rt, md))
    a, b = arms
    n = md.num_contexts
    assert a.log.selection_calls == b.log.selection_calls and a.log.fallback == b.log.fallback
    assert len(a.log.widened) == len(b.log.widened)
    for j, ((ak, av, at), (bk, bv, bt)) in enumerate(zip(a.log.widened, b.log.widened)):
        identical(ak, bk, "K bits")
        identical(av, bv, "V bits")
        identical(at[: bt.shape[0]], bt, "table prefix")
        assert at[bt.shape[0] :].eq(-1).all() and bt.shape[0] == (n if shrink else table.shape[0])
        for left, right in zip(a.log.rosters[j], b.log.rosters[j]):
            identical(left[: len(right)], right, "roster")
    for lhs, rhs in zip(*runs):
        identical(lhs, rhs, "selected-row readout / mixed suffix / padding")
    if shrink:
        assert len(b.log.grids) == len(b.t._layers) > 1
        assert b.log.layout_widths == [(n, md.num_ctx_tokens)], b.log.layout_widths
        assert all(x[0] == table.shape[0] for x in a.log.grids) and all(
            x[0] == n for x in b.log.grids
        )
        assert not torch.equal(b.log.widened[0][0], b.log.widened[1][0]), (
            "must widen each layer separately"
        )
        assert not torch.equal(runs[1][0], runs[1][1]), "layer-specific states must matter"
    else:
        assert b.t._step.widening_layout is None and a.log.grids == b.log.grids
    print(
        f"PASS {name}: contexts={n} ctx_rows={md.num_ctx_tokens} gen_rows={md.num_tokens - md.num_ctx_tokens}"
        f" prepared={shrink} widen_calls={len(b.log.grids)} grid_A={a.log.grids[:1]} grid_B={b.log.grids[:1]}"
    )


def random_rosters(arms, table):
    import random

    rng = random.Random(923)
    for _ in range(100):
        n = rng.randint(1, 6)
        tpb = rng.choice((8, 16, 32, 64))
        count = rng.randint(1, 100)
        req = torch.tensor([rng.randrange(n) for _ in range(count)], dtype=torch.int32)
        pos = torch.tensor(
            [rng.choice([-1, 0, tpb - 1, tpb, *range(1, 500)]) for _ in range(count)],
            dtype=rng.choice((torch.int32, torch.int64)),
        )
        got = arms[1].s["_widening_layout"](table[:n], req, pos, tpb)
        counts = []
        offsets = []
        for i in range(n):
            offsets.append(sum(counts))
            counts.append((max(pos[req == i].tolist() or [-1]) + tpb) // tpb)
        assert (
            got.slots.tolist() == list(range(n))
            and got.counts.tolist() == counts
            and got.offsets.tolist() == offsets
        )
    print(
        "PASS 100 seeded rosters (holes in request IDs, nonmonotone positions, absent slots, int32/64, page edges)"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument(
        "--cpu-torch-root", type=Path, help="Optional already installed CPU Torch root"
    )
    args = parser.parse_args()
    repo = args.repo.resolve(strict=True)
    os.environ.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    if args.cpu_torch_root:
        sys.path.insert(0, str(args.cpu_torch_root.resolve(strict=True)))
    global torch
    torch = importlib.import_module("torch")
    torch.set_num_threads(1)
    torch.manual_seed(42)
    assert torch.empty(0).device.type == "cpu"
    rel = DIR / "modeling.py"
    base = git_text(repo, rel)
    edit = (repo / rel).read_text()
    print(
        f"base={BASE} file_A={hashlib.sha256(base.encode()).hexdigest()} "
        f"file_B={hashlib.sha256(edit.encode()).hexdigest()} torch={torch.__version__} cpu"
    )
    refs = {}
    for nargs, typ, cls in [(9, "fp8", "QsaFp8PagesToBf16"), (12, "nvfp4", "QsaNvfp4PagesToBf16")]:
        rc = dict(
            torch=torch,
            _E2M1_VALUES=(0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0),
            _PER_BYTE=2,
            _SF_VEC=16,
            _V_SF_QUAD=4,
        )
        txt = git_text(repo, DIR / "ops/attention" / f"qsa_{typ}_pages_to_bf16__prefill.py")
        load(txt, [cls + ".reference"], rc)
        refs[nargs] = rc["reference"]
    # Filled aliases (as in prefix sharing), -1 holes and past-pool entries across full width.
    table = torch.arange(160 * 1024, dtype=torch.int32).reshape(160, 1024) % POOL
    table[:, ::17] = -1
    table[:, 9::19] = POOL + 7
    saved = table.clone()
    pools = {i: make_pool("nvfp4", i + 10) for i in range(2)}
    arms = [runtime(txt, cand, table, refs, pools) for cand, txt in [(False, base), (True, edit)]]
    arms[1].t._reuse_widening_layout = False
    compare(
        "disabled: full table at every layer",
        arms,
        table,
        "nvfp4",
        [(8192, 8192)],
        [],
        shrink=False,
    )
    arms[1].t._reuse_widening_layout = True
    compare("nvfp4 8k carried", arms, table, "nvfp4", [(8192, 8192)], [])
    table[:2] = table[:2].flip(0)
    table[0, 0] = 3
    changed = table.clone()
    compare(
        "nvfp4 same engine and bucket, remap + fresh chunk", arms, table, "nvfp4", [(0, 8192)], []
    )
    compare(
        "nvfp4 mixed MTP3 + padding",
        arms,
        table,
        "nvfp4",
        [(65, 993), (1024, 1055), (1000, 0)],
        [(80, 4), (91, 4)],
        19,
    )
    compare("nvfp4 below row threshold", arms, table, "nvfp4", [(64, 2047)], [], 1, shrink=False)
    # Lower the cap to exercise the exact product byte test on the small CPU geometry.
    cap = ((8192 + 2048) // TPB) * HEADS * TPB * DIM * 4
    compare("exact scratch limit", arms, table, "nvfp4", [(8192, 2048)], [], cap=cap)
    compare(
        "one byte below required scratch",
        arms,
        table,
        "nvfp4",
        [(8192, 2048)],
        [],
        shrink=False,
        cap=cap - 1,
    )
    for i in pools:
        pools[i] = make_pool("fp8", i + 30)
    compare(
        "fp8 non-aligned carried + mixed", arms, table, "fp8", [(31, 31), (63, 2018)], [(599, 1)], 4
    )
    per_group = (2048 // TPB) * HEADS * TPB * DIM * 4
    compare(
        "fp8 opt-in 2 groups retain own layouts",
        arms,
        table,
        "fp8",
        [(0, 2048), (0, 2048)],
        [],
        shrink=False,
        cap=per_group,
        grouped=True,
    )
    # Dense, bf16 and no-context paths must not build this step layout; decode uses a different target.
    for i in pools:
        pools[i] = make_pool("bf16", i + 50)
    md = metadata(table, [(0, 4096)], [])
    assert prepare(arms[1], md, "bf16").widening_layout is None
    md = metadata(table, [(0, 32)], [])
    assert prepare(arms[1], md, "nvfp4").widening_layout is None
    identical(table, changed, "manager table is read-only")
    assert not torch.equal(table, saved)
    print("PASS bf16 and dense bypass; full manager table unchanged after runs")
    random_rosters(arms, table)
    print(
        "PASS all CPU checks. CUDA kernels, TP communication, GPU time and end-to-end output not tested."
    )


if __name__ == "__main__":
    main()

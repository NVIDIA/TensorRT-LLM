#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run under python -IB on CPU. --site optionally names a version-matched local torch/triton site.

Tests selected definitions verbatim from the source replicas, not a model or CUDA execution.
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import hashlib
import importlib
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace as NS
from typing import Any

_temp = tempfile.TemporaryDirectory()
D = Path(_temp.name)
os.environ.update(
    TZ="UTC",
    LC_ALL="C",
    CUDA_VISIBLE_DEVICES="",
    TRITON_INTERPRET="1",
    TRITON_CACHE_DIR=str(D / "tmp" / "triton"),
    OMP_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
    OPENBLAS_NUM_THREADS="1",
    PYTHONDONTWRITEBYTECODE="1",
)
opt = argparse.ArgumentParser(description=__doc__)
opt.add_argument("--site", type=Path)
opt.add_argument(
    "--repo",
    type=Path,
    required=True,
    help="pinned checkout supplying the unmodified operator references",
)
args = opt.parse_args()
if args.site:
    sys.path.append(str(args.site.resolve(strict=True)))
torch = importlib.import_module("torch")
triton = importlib.import_module("triton")
tl = importlib.import_module("triton.language")
FAM = Path("tensorrt_llm/_torch/modeling_v2/models/qwen4_exp")
S = FAM / "ops/attention/qsa_paged_index_scores.py"
M = FAM / "qwen3_8_flash_next_fp8__sm_10x__default/modeling.py"
B, C = D / "base", args.repo.resolve(strict=True)
for rel in (S, M):
    path = B / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(
        subprocess.check_output(
            ["git", "-C", str(C), "show", "b6155672f2fe81d47a8e239121daf13e201f6465:" + str(rel)]
        )
    )
KERNEL = "_qsa_index_scores_visible_split_kernel"
LAUNCH = "_qsa_index_scores_visible_split"


def defs(path, names, ns: dict[str, Any], cls=None) -> dict[str, Any]:
    t = ast.parse(path.read_text(), str(path))
    scope = t if cls is None else next(n for n in t.body if getattr(n, "name", None) == cls)
    t.body = [n for n in scope.body if getattr(n, "name", None) in names]
    assert len(t.body) == len(names), names
    exec(compile(t, str(path), "exec", dont_inherit=True), ns)
    return ns


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def functions(path):
    return {
        n.name: ast.dump(n)
        for n in ast.walk(ast.parse(path.read_text()))
        if isinstance(n, ast.FunctionDef)
    }


def check_blobs():
    assert digest(B / M) == "2155a697b7a85f50791cdd1ebae94ae2856013799cf0856ddd8e856041849e60"
    assert digest(B / S) == "ebd7a6551bd49c331160cf5e6aab708aec6df50772e6a9dccff9106fb328b277"
    a, b = functions(B / S), functions(C / S)
    assert a.keys() == b.keys() and {k for k in a if a[k] != b[k]} == {LAUNCH}
    assert a[KERNEL] == b[KERNEL]

    # Only the launch grid changed inside the private launcher; this signature/kwargs and the
    # computation of split include every stride, tile, PDL setting, scale, and reduction shape.
    def launch_call(path):
        body = ast.parse(path.read_text())
        return next(
            n
            for n in ast.walk(body)
            if isinstance(n, ast.Call)
            and isinstance(n.func, ast.Subscript)
            and getattr(n.func.value, "id", "") == KERNEL
        )

    a, b = launch_call(B / S), launch_call(C / S)
    assert [ast.dump(n) for n in a.args + a.keywords] == [ast.dump(n) for n in b.args + b.keywords]
    for path in (B / M, C / M, B / S, C / S):
        compile(path.read_bytes(), str(path), "exec")
    print(
        "PASS pristine blob identities; exact Triton body and launch arguments; both modules compile"
    )


def build_flag(**change):
    tree = ast.parse((C / M).read_text())
    expr = next(
        n.value
        for n in ast.walk(tree)
        if isinstance(n, ast.Assign)
        and any(
            isinstance(t, ast.Attribute) and t.attr == "qsa_verify4_one_slot" for t in n.targets
        )
    )
    core = NS(
        hidden=2048,
        attn_tp_size=4,
        dp_size=1,
        bf16_experts=False,
        kv_cache_quant_algo=None,
        heads_q=4,
        heads_kv=1,
        head_dim=256,
        index_heads=4,
        index_kv_heads=1,
        index_head_dim=128,
        compress_ratio=4,
        token_topk=2048,
        mtp_index_share=True,
    )
    for key in vars(core):
        setattr(core, key, change.get(key, getattr(core, key)))
    ns = dict(
        self=core,
        torch=NS(cuda=NS(get_device_capability=lambda: change.get("sm", (10, 3)))),
        archs=NS(SM_103=(10, 3)),
        _QWEN4_35B_A3B_SHAPE=(40, 2048, 256, 16, 32, 248320),
        _weights=NS(
            switch=lambda key: key == "TRTLLM_MODELING_V2_Q4_QSA_ONE_SLOT"
            and change.get("flag", True)
        ),
        mapping=NS(moe_tp_size=change.get("moe_tp", 4)),
        spec_config=NS(max_draft_len=change.get("depth", 3)),
        _INDEX_SCORES_PDL=change.get("pdl", True),
    )
    return eval(compile(ast.Expression(expr), str(C / M), "eval"), ns)


class Grid:
    grid: tuple[int, ...] | None
    args: tuple[Any, ...] | None
    kw: dict[str, Any] | None

    def __init__(self):
        self.grid = None
        self.args = None
        self.kw = None

    def __getitem__(self, grid):
        self.grid = grid

        def run(*a, **k):
            self.args = a
            self.kw = k

        return run


def index_module(tree, execute=False):
    rec = Grid()
    ns: dict[str, Any] = dict(
        __name__="__main__",
        torch=torch,
        triton=triton,
        tl=tl,
        _INTEGER_DTYPES=(torch.int32, torch.int64),
        _SPLIT_DOT_WIDTH=16,
        _SPLIT_BLOCK_N=64,
        _SPLIT_NUM_WARPS=2,
        _SPLIT_WIDE_MIN_ROWS=32,
        _SPLIT_PROGRAMS_PER_SM_ONE_TILE=32,
        _SPLIT_PROGRAMS_PER_SM_WIDE=64,
        _SPLIT_PROGRAMS_PER_SM=16,
        _sm_count=lambda _: 152,
        **{KERNEL: rec},
    )
    defs(tree / S, ["_rows_per_tile", LAUNCH] + ([KERNEL] if execute else []), ns)
    return ns, rec


def grid_for(tree, rows, p, tokens_per_block, enabled, split=None):
    ns, rec = index_module(tree)
    core = NS(qsa_verify4_one_slot=enabled, compress_ratio=4, token_topk=2048)
    q = torch.empty(rows, 6, 128, dtype=torch.bfloat16)[:, :4]
    pos = torch.arange(rows) + 170000
    req = torch.arange(rows, dtype=torch.int32) // p
    table = torch.empty(4, 8196, dtype=torch.int32)
    idx = torch.empty(16, 32, 1, 128, dtype=q.dtype)
    groups = torch.empty(rows, 512, dtype=torch.int32)
    selection = (
        req,
        pos,
        pos.int() + 1,
        ((pos + 1) // 4).int(),
        groups,
        req * 0,
        table,
        tokens_per_block,
    )

    def general(
        q,
        index_cache,
        block_table,
        query_positions,
        request_indices,
        tokens_per_block,
        compress_ratio,
        **kw,
    ):
        return ns[LAUNCH](
            q,
            index_cache,
            block_table,
            query_positions,
            request_indices,
            tokens_per_block,
            compress_ratio,
            kw["use_pdl"],
            wide=kw["wide_split"],
        )

    ns.update(
        qsa_paged_index_scores=general,
        _INDEX_SCORES_PDL=True,
        _INDEX_GROUP_MIN_ROWS=17,
        _INDEX_SCORES_CUTE_MIN_GROUPS=8,
        _INDEX_SPLIT_MIN_REQUESTS=32,
        _selection=lambda *_, **__: None,
    )
    defs(tree / M, ["_decode_index_selection", "_index_split_rows", "_index_rows_per_request"], ns)
    ns["_decode_index_selection"](core, split, q, selection, rows, p, "cpu", idx)
    # Exclude tensor addresses but keep shape/dtype/strides of every launch operand.
    assert rec.args is not None and rec.kw is not None and rec.grid is not None
    meta = [
        (tuple(a.shape), a.dtype, a.stride()) if isinstance(a, torch.Tensor) else a
        for a in rec.args
    ]
    return rec.grid, meta, rec.kw


def dispatch():
    assert build_flag()
    bad = dict(
        sm=(10, 0),
        hidden=2560,
        attn_tp_size=2,
        moe_tp=1,
        dp_size=4,
        bf16_experts=True,
        kv_cache_quant_algo="FP8",
        heads_q=6,
        heads_kv=2,
        head_dim=128,
        index_heads=8,
        index_kv_heads=2,
        index_head_dim=64,
        token_topk=4096,
        compress_ratio=2,
        mtp_index_share=False,
        depth=2,
        pdl=False,
        flag=False,
    )
    for key, val in bad.items():
        assert not build_flag(**{key: val}), key
    for rows, p, tpb, on in [
        (4, 4, 32, True),
        (4, 4, 32, False),
        (4, 1, 32, True),
        (4, 2, 32, True),
        (8, 4, 32, True),
        (1, 1, 32, True),
        (3, 3, 32, True),
        (4, 4, 16, True),
    ]:
        old = grid_for(B, rows, p, tpb, on)
        new = grid_for(C, rows, p, tpb, on)
        hit = (rows, p, tpb, on) == (4, 4, 32, True)
        assert new[1:] == old[1:]
        assert (old[0], new[0]) == ((1, 4, 1025), (1, 1, 1025)) if hit else new[0] == old[0]
    # With the rank group bound but no split at c1, the selected branch is still one owner.
    assert grid_for(C, 4, 4, 32, True, ([0, 1, 2, 3], None, 0))[0] == (1, 1, 1025)
    print(
        "PASS actual model dispatch and launcher: A (1,4,1025) -> B (1,1,1025); "
        f"{len(bad)} static and 7 call-site negatives"
    )


def cpu_kernel_and_oracle():
    # Triton's CPU interpreter does not implement native BF16 MMA or PDL. Use FP32 operands
    # with BF16-exact small integer values to exercise the unmodified *kernel* under both grids.
    nn, _ = index_module(C, True)
    fn = nn[LAUNCH]
    cols = 520
    pages = cols // 8
    out = {}
    g = torch.Generator().manual_seed(673)
    k = torch.randint(-3, 4, (pages, 32, 1, 128), generator=g).float()
    q = torch.zeros(4, 6, 128)[:, :4]
    q[:, 0, :4] = torch.eye(4)
    q[:, 1:, :] = torch.randint(-2, 3, (4, 3, 128), generator=g)
    tab = torch.stack(
        (torch.randperm(pages, generator=g), torch.randperm(pages, generator=g))
    ).int()
    b = torch.arange(cols)
    ix = (4 * b + 3) // 32
    tok = (4 * b + 3) % 32
    for rotation, positions in enumerate(
        (
            [-1, 0, 2, 3],
            [251, 252, 255, 256],
            [2046, 2047, 2048, 2049],
            [2076, 2077, 2078, 2079],
            [1200, 256, 3, 991],
        )
    ):
        pos = torch.tensor(positions)
        table = tab.roll(rotation * 11, 1)
        req = torch.full((4,), rotation % 2, dtype=torch.int32)
        vis = (pos + 1) // 4
        mask = b[None, :] < vis[:, None]
        q.copy_(q.roll(1, 0))
        k.copy_(k.roll(1, 2) if rotation == 0 else k.roll(3, 0))
        ref = (
            torch.einsum("rhd,rbd->rbh", q, k[table[req.long()][:, ix].long(), tok, 0])
            .relu()
            .sum(-1)
            / 128**0.5
        )
        kwargs = dict(
            q=q,
            index_cache=k,
            block_table=table,
            query_positions=pos,
            request_indices=req,
            tokens_per_block=32,
            compress_ratio=4,
            use_pdl=False,
        )
        # Fill undefined score tails before each launch to catch any out-of-mask write.
        old = torch.empty

        def poison(*a, **kw):
            return old(*a, **kw).fill_(-99999)

        try:
            nn["torch"] = NS(empty=poison, float32=torch.float32, int32=torch.int32)
            a = fn(**kwargs)
            v = fn(**kwargs, single_request=True)
            assert torch.equal(a.view(torch.int32), v.view(torch.int32))
            assert torch.equal(v[~mask], torch.full_like(v[~mask], -99999))
            torch.testing.assert_close(v[mask], ref[mask], rtol=1e-6, atol=2e-6)
            if rotation == 3:
                # Four independent row score vectors, not row-zero broadcasting.
                assert len({tuple(v[i, :510].tolist()) for i in range(4)}) == 4
                out["control_scores"] = a
                out["selection_input"] = v
                out["positions"] = pos
                # Deliberately violate the helper contract to falsify a shape-only dispatch.
                owners = torch.tensor([0, 1, 0, 1], dtype=torch.int32)
                kwargs["request_indices"] = owners
                a = fn(**kwargs)
                wrong = fn(**kwargs, single_request=True)
                assert torch.all(wrong[1, : int(vis[1])] == -99999) and torch.all(
                    a[1, : int(vis[1])] != -99999
                )
        finally:
            nn["torch"] = torch
    print(
        "PASS production score kernel under CPU Triton interpreter: slot equivalence, FP32 oracle, "
        "tail canaries, rotating page maps, mixed-owner counterexample"
    )
    return out


def capture_reuse_cases(repo, a, b, visible, pos):
    capture = defs(
        C / M, ["_capture_selection"], dict(torch=torch, contextlib=contextlib), cls="DecodeTarget"
    )["_capture_selection"]
    target = NS(core=NS(_capture_stream=None, _draft_bound=NS(share_slot=1)))

    def pinned_ref(file, cls):
        rel = FAM / "ops/attention" / file
        src = subprocess.check_output(
            ["git", "-C", str(repo), "show", f"b6155672:{rel}"], text=True
        )
        tree = ast.parse(src)
        tree.body = [
            n
            for cls_node in tree.body
            if isinstance(cls_node, ast.ClassDef) and cls_node.name == cls
            for n in cls_node.body
            if getattr(n, "name", "") == "reference"
        ]
        assert len(tree.body) == 1
        ns: dict[str, Any] = dict(torch=torch)
        exec(compile(tree, str(rel), "exec"), ns)
        return ns["reference"]

    reuse = pinned_ref("qsa_mtp_reuse_topk.py", "QsaMtpReuseTopk")
    for accepted in (1, 2, 3, 4):
        md = NS(
            qsa_mtp_num_accepted=torch.tensor([accepted]),
            qsa_shared_topk_captured_slots=set(),
            qsa_shared_topk_indices=torch.full((2, 1, 512), -99, dtype=torch.int32),
            qsa_shared_topk_visible_blocks=torch.full((2, 1), -99, dtype=torch.int32),
        )
        assert capture(target, md, b, visible, 1, 4) is None
        v = int(visible[accepted - 1])
        row = a[accepted - 1].tolist()
        assert md.qsa_shared_topk_captured_slots == {1} and torch.all(
            md.qsa_shared_topk_indices[0] == -99
        )
        assert (
            md.qsa_shared_topk_indices[1, 0].tolist() == row
            and int(md.qsa_shared_topk_visible_blocks[1, 0]) == v
        )
        for delta in (1, 2):
            end = (int(pos[accepted - 1]) + delta + 1) // 4
            result = reuse(
                None,
                shared_indices=md.qsa_shared_topk_indices[1],
                shared_visible_blocks=md.qsa_shared_topk_visible_blocks[1],
                request_indices=torch.tensor([0]),
                visible_blocks=torch.tensor([end]),
                output=torch.empty((1, 512), dtype=torch.int32),
            )
            assert result[0].tolist() == (row + list(range(v, end)))[-512:]
            assert md.qsa_shared_topk_indices[1, 0].tolist() == row
    print(
        "PASS production draft capture for accepted counts 1..4; other layer slot unchanged, "
        "two stock reuse reference continuations"
    )


def selection_cases(data, repo):
    # Reuse the actual target selector's CPU reference. No external code or private scoring model.
    topfile = (
        repo
        / "tensorrt_llm/_torch/modeling_v2/models/qwen4_exp"
        / "qwen3_8_flash_next_fp8__sm_10x__default/ops/attention/qsa_topk_expand_cluster__decode.py"
    )
    ref = defs(topfile, ["reference"], dict(torch=torch), cls="QsaTopkExpandClusterDecode")[
        "reference"
    ]
    pos = data["positions"]
    visible = ((pos + 1) // 4).int()
    lengths = pos.int() + 1
    idx = torch.empty(4, 512, dtype=torch.int32)
    a, b = ref(None, data["selection_input"], visible, pos, lengths, idx, 4, 2048)
    ca, cb = ref(None, data["control_scores"], visible, pos, lengths, idx, 4, 2048)
    assert torch.equal(ca, a) and torch.equal(cb, b)
    assert len({tuple(row.tolist()) for row in a}) > 1
    capture_reuse_cases(repo, ca, a, visible, pos)
    # All scores tie: higher block wins; different row windows choose different *sets*, sorted by block id.
    pos = torch.tensor([2046, 2047, 2051, 2055])
    visible = ((pos + 1) // 4).int()
    seq = pos.int() + 1
    a, b = ref(None, torch.zeros(4, 520), visible, pos, seq, idx, 4, 2048)
    for i in range(4):
        v = int(visible[i])
        kept = list(range(max(0, v - 512), v))
        block = kept + [-1] * (512 - len(kept))
        toks = [4 * j + t for j in kept for t in range(4)] + list(range(4 * v, int(pos[i]) + 1))
        assert a[i].tolist() == block and b[i].tolist() == toks + [-1] * (2051 - len(toks))
    assert not torch.equal(a[1], a[3])
    assert b[0, :].shape == (2051,)
    print(
        "PASS stock canonical reference: distinct verify selections, window crossing 512 blocks, "
        "high-index tie order, causal tail, -1 padding"
    )


if __name__ == "__main__":
    assert not sys.flags.optimize and not torch.cuda.is_initialized()
    torch.set_num_threads(1)
    print(
        sys.version.split()[0], "torch", torch.__version__, "triton", triton.__version__, "no GPU"
    )
    check_blobs()
    dispatch()
    data = cpu_kernel_and_oracle()
    selection_cases(data, args.repo.resolve(strict=True))
    assert not torch.cuda.is_initialized()

#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GB300 single-rank HC differential. No weights/server/collective required."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import statistics
from pathlib import Path
from types import SimpleNamespace

PARENT = "tensorrt_llm._torch.modeling_v2.models.qwen4_exp.qwen3_8_flash_next_fp8__sm_10x__default"
H, C, K, W = 2048, 4, 256, 8192
EPS = 1e-6


def emit(**info):
    print(json.dumps(info, sort_keys=True), flush=True)


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--source-root",
        type=Path,
        required=True,
        help="Refuse to time an installed module outside this TensorRT-LLM root.",
    )
    p.add_argument("--rows", type=int, nargs="+", choices=(1, 4), default=[4, 1])
    p.add_argument(
        "--tp4",
        action="store_true",
        help="Optional: run all four local MPI ranks. Time real MNNVL sum -> HC -> projection.",
    )
    p.add_argument(
        "--pdl",
        choices=(0, 1),
        type=int,
        default=1,
        help="1: production, 0: serialized diagnostic; set before importing ops.",
    )
    p.add_argument("--seed", type=int, default=23349)
    p.add_argument("--seed-count", type=int, default=2)
    p.add_argument(
        "--banks",
        type=int,
        default=24,
        help="Distinct weight sets per graph. Also try 1 (all-hot diagnostic).",
    )
    p.add_argument("--replays", type=int, default=25)
    p.add_argument("--rounds", type=int, default=7)
    p.add_argument("--check-only", action="store_true")
    p.add_argument("--bench-only", action="store_true", help="Only after check-only has passed.")
    p.add_argument(
        "--modes",
        nargs="+",
        choices=["first", "mix", "pair", "chain"],
        default=None,
        help="pair and chain by default; --tp4 allows only chain with a real TP sum per site.",
    )
    args = p.parse_args()
    if min(args.seed_count, args.banks, args.replays, args.rounds) < 1 or (
        args.check_only and args.bench_only
    ):
        p.error("positive counts required; choose at most one of --check-only and --bench-only")
    if args.modes is None:
        args.modes = ["chain"] if args.tp4 else ["pair", "chain"]
    if args.tp4 and args.modes != ["chain"]:
        p.error("--tp4 times the collective-dependent chain only")
    return args


class LocalTp4:
    """The same MNNVL NONE op/workspace as _tp_sum_op; no custom flags or communication."""

    def __init__(self):
        from mpi4py import MPI

        from tensorrt_llm.mapping import Mapping

        self.comm = MPI.COMM_WORLD
        self.rank = self.comm.Get_rank()
        assert self.comm.Get_size() == 4 and torch.cuda.device_count() == 4
        assert len(set(self.comm.allgather(MPI.Get_processor_name()))) == 1, "one node only"
        torch.cuda.set_device(self.rank)
        mapping = Mapping(world_size=4, rank=self.rank, gpus_per_node=4, tp_size=4)
        op = importlib.import_module(PARENT + ".ops.comm.mnnvl_allreduce__tp_sum")
        self.comm.Barrier()
        self.workspace = op.mnnvl_workspace_args(mapping, 32, H, torch.bfloat16)
        self.op = op.mnnvl_tp_sum
        # Cancellation makes rank order observable: ((2^60+1)-2^60)+1 differs from
        # (2^60-2^60)+(1+1). Also exercise a final BF16 tie and multiple workspace rotations.
        for rows in (1, 4):
            cases = ((2**60, 1 / 256), (1, 1), (-(2**60), 0), (1, 0))
            for turn in range(3):

                def partial(r):
                    vals = cases[(r + turn) % 4]
                    return torch.tensor(vals, device="cuda", dtype=torch.bfloat16).repeat(
                        rows, H // 2
                    )

                parts = [partial(r) for r in range(4)]
                expected = self.op.reference(parts)
                bits(f"tp4 rank-order r{rows} turn{turn}", self.sum(parts[self.rank]), expected)

    def sum(self, x):
        assert x.is_contiguous() and x.shape[1] == H
        return self.op(x, **self.workspace)

    def same_on_ranks(self, x):
        digest = hashlib.sha256(
            x.contiguous().view(torch.uint8).cpu().numpy().tobytes()
        ).hexdigest()
        assert len(set(self.comm.allgather(digest))) == 1, "replicated HC output differs by rank"


def load(args):
    global torch, ops, reg, model
    os.environ["TRTLLM_ENABLE_PDL"] = str(args.pdl)
    import torch

    args.tp = LocalTp4() if args.tp4 else None
    ops = importlib.import_module(PARENT + ".ops.hc.qwen4_exp_hc_decode_rows_tc__decode")
    reg = importlib.import_module(PARENT + ".ops.hc.register_mix__decode")
    model = importlib.import_module(PARENT + ".modeling")
    paths = []
    for module in (ops, reg, model):
        assert module.__file__ is not None
        paths.append(Path(module.__file__).resolve())
    assert all(p.is_relative_to(args.source_root.resolve()) for p in paths), paths
    assert torch.cuda.get_device_capability() == (10, 3), "This screen is for SM103 only."
    emit(
        device=torch.cuda.get_device_name(),
        torch=torch.__version__,
        torch_cuda=torch.version.cuda,
        pdl=args.pdl,
        seed=args.seed,
        files={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
    )


def operands(rows, seed, *, row_pad=False):
    g = torch.Generator(device="cuda").manual_seed(seed)
    bf = torch.bfloat16

    def rnd(shape, scale=1.0):
        return (torch.randn(shape, dtype=torch.float32, generator=g, device="cuda") * scale).to(bf)

    w = rnd((384, W), 0.0296)
    w[K : K + C] *= 0.0107 / 0.0296
    w[K + C :] = 0
    up = rnd((W, K), 0.05).t()
    pad = 16 if row_pad else 0
    return SimpleNamespace(
        first=w.t(),
        up=up,
        packed=reg.pack_up(up),
        norm=rnd((W,), 0.477),
        hc=rnd((rows, W + pad), 2)[:, :W],
        block=rnd((rows, H + pad), 0.5)[:, :H],
        inj=(2 * torch.sigmoid(rnd((rows, C)).float())).to(bf),
        shared=rnd((rows, H), 0.5),
        gate=rnd((rows, 1032))[:, 1024:1025],
    )


def arguments(o, site, with_inject, block=None, hc=None, inj=None):
    return (
        o.hc if hc is None else hc,
        None if site == "norm" else (o.block if block is None else block),
        None if site == "norm" else (o.inj if inj is None else inj),
        o.norm,
        o.first,
        C,
        K + C if with_inject else K,
        EPS,
        o.shared if site == "combine" else None,
        o.gate if site == "combine" else None,
    )


def first(args, candidate):
    if candidate:
        return ops.first_rows(*args, register_low=True)
    return ops.qwen4_exp_hc_decode_rows_first(*args)


def mix(o, f, candidate, pdl):
    hc, low, _, rs = f
    if candidate:
        return reg.mix_registers(low, rs, o.packed, hc, o.norm, bool(pdl))
    return ops.qwen4_exp_hc_decode_rows_mix(low, rs, o.up, hc, o.norm, C)


def logical_low(x):
    return x.view(-1, 4, 16, 2, 2).permute(0, 2, 3, 1, 4).reshape(-1, K)


def bits(name, a, b):
    assert (a is None) == (b is None), name
    if a is None:
        return
    assert a.dtype == b.dtype and a.shape == b.shape and a.stride() == b.stride(), name
    # Integer views catch signed zero too. Inputs and live outputs are finite in these cases.
    word = torch.int16 if a.dtype == torch.bfloat16 else torch.int32
    neq = a.view(word) != b.view(word)
    if torch.any(neq).item():
        ix = tuple(neq.nonzero()[0].tolist())
        raise AssertionError(
            f"{name}{ix}: {a[ix].item()} vs {b[ix].item()}; {neq.sum().item()} words differ"
        )


def compare(a, b, unpack_candidate_low=True):
    for name, x, y in zip(("hc", "low", "inject", "rstd", "mixed"), a, b, strict=True):
        if name == "low" and unpack_candidate_low:
            y = logical_low(y)
        bits(name, x, y)
    assert a[-1].is_contiguous() and b[-1].is_contiguous()


def whole(o, site, with_inject, candidate, pdl):
    f = first(arguments(o, site, with_inject), candidate)
    return (*f, mix(o, f, candidate, pdl))


def ref_check(o, site, with_inject, a):
    args = arguments(o, site, with_inject)
    ref = ops.qwen4_exp_hc_decode_rows_first.reference(*args)
    want_mix = ops.qwen4_exp_hc_decode_rows_mix.reference(a[1], a[3], o.up, a[0], o.norm, C)
    for name, x, y in zip(
        ("hc", "low", "inject", "rstd", "mixed"), a, (*ref, want_mix), strict=True
    ):
        if name == "rstd":
            assert ((x - y).abs() / y).max().item() <= 1e-6
        elif x is not None:
            # Stock test_hc_ops._ratio, not a substitute for the bitwise differential.
            y = y.double()
            eps = torch.finfo(torch.bfloat16).eps
            ratio = (
                ((x.double() - y).abs() / (eps * y.abs() + (eps / 16) * y.abs().max())).max().item()
            )
            assert ratio <= 1, (name, ratio)


def random_step(o, variant):
    # All dynamic inputs change, including rows used only for graph padding. Step zero also
    # plants cancellation, exactly zero norm scale, power-of-two and saturated gate cases.
    for i, t in enumerate((o.hc, o.block, o.inj, o.shared, o.gate)):
        if variant == 0:
            t.neg_()
        elif variant == 1:
            t.mul_(-0.5).add_(0.0625 * (i + 1))
        else:
            t.add_(0.25 * (i + 1))
    if o.hc.shape[0] > 1:
        o.hc[-1, :8] = torch.tensor([0.0, -0.0, 0.5, -0.5, 1.0, -1.0, 2.0, -2.0], device="cuda")
        o.gate[1::2] = 32.0 if variant % 2 else -32.0


def check_case(o, kind, out_inj, pdl, do_ref):
    def call(which):
        return whole(o, kind, out_inj, which, pdl)

    base, cand = call(False), call(True)
    compare(base, cand)
    assert (cand[0] is o.hc) == (kind == "norm") and (cand[2] is not None) == out_inj
    if do_ref:
        ref_check(o, kind, out_inj, base)
    # Capture behind a changing in-graph producer. Never mutate a static weight before a
    # kernel that prefetches it. Norm-only returns this exact input object, even when strided.
    src = o.hc.clone()
    graph = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        torch.neg(src, out=o.hc)
        recorded = call(True)
        observed = tuple(None if v is None else v.clone() for v in recorded)
    for replay in range(3):
        random_step(o, replay)
        src.copy_(o.hc)
        # Independent input with the very same strides. Do not form the oracle from the
        # capture buffer: that would also accept a graph which missed the producer update.
        expected_o = SimpleNamespace(**vars(o))
        expected_o.hc = torch.empty_strided(
            o.hc.shape, o.hc.stride(), device=o.hc.device, dtype=o.hc.dtype
        )
        torch.neg(src, out=expected_o.hc)
        graph.replay()
        bits("graph producer", o.hc, expected_o.hc)
        cur = whole(expected_o, kind, out_inj, False, pdl)
        # Snapshots are dense by construction, including a row-padded aliased input.
        compare(tuple(None if v is None else v.clone() for v in cur), observed)
        assert (recorded[0] is o.hc) == (kind == "norm")


def check_model_dispatch(o, rows, pdl):
    core = SimpleNamespace(
        eps=EPS,
        hc_count=C,
        hc_lowrank=K,
        hc_rows_tc=True,
        _hc_register_up={o.up.data_ptr(): o.packed},
    )
    for kind, wi in [("inject", True), ("combine", True), ("combine", False), ("norm", False)]:
        args = arguments(o, kind, wi)
        hc, mixed, inj = model._hc_site(core, *args[:3], o.norm, o.first, o.up, wi, *args[-2:])
        ref = whole(o, kind, wi, False, pdl)
        for n, x, y in [("hc", hc, ref[0]), ("mixed", mixed, ref[4]), ("inj", inj, ref[2])]:
            bits(f"model:r{rows}:{n}", x, y)
        assert (hc is o.hc) == (kind == "norm")


def checks(args, rows):
    for seed in range(args.seed, args.seed + args.seed_count):
        for pad in (False, True):
            o = operands(rows, seed, row_pad=pad)
            o.norm[::H] = -1.0
            for kind in ("norm", "inject", "combine"):
                for wi in (False, True):
                    check_case(o, kind, wi, args.pdl, do_ref=(seed == args.seed))
            check_model_dispatch(o, rows, args.pdl)
    emit(bitwise="pass", rows=rows, cases=args.seed_count * 2 * 3 * 2, changed_replays_per_case=3)


def capture(bank, fixed, proj, mode, candidate, pdl, tp=None):
    def run():
        dep, hc, inj, last = None, None, None, None
        for i, o in enumerate(bank):
            if mode == "mix":
                last = mix(o, fixed[i][int(candidate)], candidate, pdl)
                continue
            if tp is not None:
                dep = tp.sum(o.block if dep is None else dep)
            a = arguments(o, "inject", True, dep, hc, inj)
            f = first(a, candidate)
            last = f[1]
            if mode != "first":
                last = mix(o, f, candidate, pdl)
            if mode == "chain":
                # The stock 2048 x 2048 draft projection provides a real PDL consumer and
                # a [rows,H] producer for the next site. This is not a full TP decoder layer.
                dep = model.low_m_bf16_mm(last, proj, pdl=bool(pdl))
                hc, inj = f[0], f[2]
                # The mixed row is replicated after TP; the projection output is per-rank.
                # Kernels still execute in the graph even when their last result is not read.
        assert last is not None
        return last

    run()  # compile/warm outside capture
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
        last = run()
    return g, last


def time_graph(graph, count, banks, tp=None):
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    if tp is not None:
        tp.comm.Barrier()
    start.record()
    for _ in range(count):
        graph.replay()
    end.record()
    end.synchronize()
    us = start.elapsed_time(end) * 1000 / (count * banks)
    return max(tp.comm.allgather(us)) if tp is not None else us


def timing(args, rows):
    bank = [operands(rows, args.seed + i) for i in range(args.banks)]
    tp = args.tp
    rank = tp.rank if tp is not None else 0
    if tp is not None:
        for o in bank:
            o.block.mul_(1.0 + 0.25 * rank)
    # Mix-only feeds real First outputs in the two respective layouts, never a dummy/no-op.
    fixed = [[first(arguments(o, "inject", True), c) for c in (False, True)] for o in bank]
    g = torch.Generator(device="cuda").manual_seed(args.seed + 999 + rank)
    scale = H**-0.5 / (2 if tp is not None else 1)
    proj = (torch.randn((H, H), device="cuda", generator=g) * scale).bfloat16().t()
    for mode in args.modes:
        graphs = [capture(bank, fixed, proj, mode, c, args.pdl, tp) for c in (False, True)]
        for changed in range(3 if tp is not None else 1):
            if tp is not None:
                bank[0].block.add_((rank + 1) * 0.015625)
            graphs[0][0].replay()
            graphs[1][0].replay()
            out_b = logical_low(graphs[1][1]) if mode == "first" else graphs[1][1]
            bits(f"{mode}:snapshot:{changed}", graphs[0][1], out_b)
            if tp is not None:
                tp.same_on_ranks(out_b)
        for graph, _ in graphs:
            for _ in range(8):
                graph.replay()
        torch.cuda.synchronize()
        abba = []
        for j in range(args.rounds):
            order = (0, 1, 1, 0) if j % 2 == 0 else (1, 0, 0, 1)
            times = [time_graph(graphs[k][0], args.replays, args.banks, tp) for k in order]
            a = [u for u, k in zip(times, order) if k == 0]
            b = [u for u, k in zip(times, order) if k == 1]
            abba.append([statistics.mean(a), statistics.mean(b), abs(a[0] - a[1])])
        delta = [a - b for a, b, _ in abba]
        if tp is not None and tp.rank != 0:
            continue
        emit(
            mode=mode,
            rows=rows,
            banks=args.banks,
            replays=args.replays,
            unit="us/site",
            world=4 if tp is not None else 1,
            samples_A_B_AA_abs=abba,
            median_A=statistics.median(a for a, _, _ in abba),
            median_B=statistics.median(b for _, b, _ in abba),
            median_paired_gain=statistics.median(delta),
            median_AA_abs=statistics.median(n for _, _, n in abba),
            wins=sum(v > 0 for v in delta),
        )


def main():
    args = cli()
    try:
        load(args)
        # Match the loaded model's high-priority decode worker. The graph helper can
        # capture on its own side stream; use this priority for capture and replay.
        work = torch.cuda.Stream(device=torch.cuda.current_device(), priority=-100)
        work.wait_stream(torch.cuda.current_stream())
        with torch.inference_mode(), torch.cuda.stream(work):
            for r in args.rows:
                if not args.bench_only:
                    checks(args, r)
                if not args.check_only:
                    timing(args, r)
    except Exception:
        if args.tp4:
            import traceback

            from mpi4py import MPI

            traceback.print_exc()
            MPI.COMM_WORLD.Abort(1)  # A rank that fails locally must not strand the other three.
        raise


if __name__ == "__main__":
    main()

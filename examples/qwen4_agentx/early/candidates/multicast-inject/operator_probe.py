#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A/B on four physical GB300 ranks. Run in a pinned, rebuilt runtime; never substitutes an IPC or local sum."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import statistics
import subprocess
import sys
import traceback
from pathlib import Path
from types import SimpleNamespace

PARENT = "tensorrt_llm._torch.modeling_v2.models.qwen4_exp.qwen3_8_flash_next_fp8__sm_10x__default"
H, C, K, WIDTH = 2048, 4, 256, 8192
EPS = 1e-6
FLAG = "TRTLLM_QWEN4_MNNVL_INJECT"


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-root", type=Path, required=True)
    p.add_argument(
        "--native-sha256",
        required=True,
        help="SHA of the family library from the candidate build output, not the installed copy",
    )
    p.add_argument("--pdl", choices=(0, 1), type=int, default=1)
    p.add_argument("--banks", type=int, default=24)
    p.add_argument("--rounds", type=int, default=7)
    p.add_argument("--replays", type=int, default=24)
    p.add_argument("--stress-replays", type=int, default=43)
    p.add_argument("--check-only", action="store_true")
    a = p.parse_args()
    if min(a.banks, a.replays, a.rounds) < 1 or a.stress_replays < 13:
        p.error("positive counts; at least 13 stress replays")
    return a


def digest(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for part in iter(lambda: f.read(1024**2), b""):
            h.update(part)
    return h.hexdigest()


def emit(**record):
    if rank == 0:
        print(json.dumps(record, sort_keys=True), flush=True)


def identity(a):
    root = a.source_root.resolve()
    manifest = Path(__file__).with_name("fingerprints.json")
    fp = json.loads(manifest.read_text())
    head = subprocess.check_output(["git", "-C", root, "rev-parse", "HEAD"], text=True).strip()
    assert head == fp["base"] and digest(manifest.with_name("change.patch")) == fp["patch_sha256"]
    for path, sha in fp["protocol_and_build_sources"].items():
        assert digest(root / path) == sha, path
    for path, ids in fp["patch_files"].items():
        assert digest(root / path) == ids["candidate_sha256"], path
    for path, sha in fp["stock_consumer_files"].items():
        assert digest(root / path) == sha, path
    for module in (model, ops, commop, sys.modules[PARENT + ".fake_ops"]):
        assert module.__file__ is not None and Path(module.__file__).resolve().is_relative_to(
            root
        ), module.__file__
    soname = "libth_modeling_v2_qwen4_exp.so"
    mapped = {
        Path(s.split()[-1]).resolve()
        for s in Path("/proc/self/maps").read_text().splitlines()
        if s.endswith("/" + soname)
    }
    assert mapped == {(root / "tensorrt_llm/libs" / soname).resolve()}, mapped
    actual = digest(next(iter(mapped)))
    assert len(a.native_sha256) == 64 and a.native_sha256 == actual, (actual, a.native_sha256)
    assert hasattr(model.native_ops, "hc_mnnvl_inject")
    assert len(set(comm.allgather(actual))) == 1 and model.get_env_enable_pdl() == bool(a.pdl)
    emit(
        patch=fp["patch_sha256"],
        mapped_family_sha=actual,
        torch=torch.__version__,
        cuda=torch.version.cuda,
        pdl=a.pdl,
        distinct_devices=len(set(devices)),
        seed=23349,
    )


def setup(a):
    global torch, rank, devices, ops, model, commop, core_a, core_b, ws
    os.environ["TRTLLM_ENABLE_PDL"] = str(a.pdl)
    assert os.environ.get("TLLM_DISABLE_MPI", "0") != "1"
    assert not os.environ.get("TLLM_MNNVL_ONESHOT_THRESHOLD_BYTES")
    assert os.environ.get("TLLM_TEST_MNNVL", "0") != "1", "no testing bypass"
    import torch

    rank = comm.Get_rank()
    assert comm.Get_size() == 4 and torch.cuda.device_count() == 4
    assert len(set(comm.allgather(MPI.Get_processor_name()))) == 1, (
        "single node, four visible GB300s"
    )
    torch.cuda.set_device(rank)
    prop = torch.cuda.get_device_properties(rank)
    assert (prop.major, prop.minor) == (10, 3) and "GB300" in prop.name
    uuid = str(prop.uuid)
    devices = comm.allgather(uuid)
    assert len(set(devices)) == 4 and uuid not in ("", "None"), devices
    from tensorrt_llm.mapping import Mapping

    model = importlib.import_module(PARENT + ".modeling")
    ops = importlib.import_module(PARENT + ".ops.hc.qwen4_exp_hc_decode_rows_tc__decode")
    commop = importlib.import_module(PARENT + ".ops.comm.mnnvl_allreduce__tp_sum")
    identity(a)
    mapping = Mapping(world_size=4, rank=rank, gpus_per_node=4, tp_size=4)

    def core(enabled):
        os.environ[FLAG] = str(int(enabled))
        c = SimpleNamespace(
            mapping=mapping,
            attn_tp_size=4,
            dp_size=1,
            hidden=H,
            hc_count=C,
            hc_lowrank=K,
            hc_rows_tc=True,
            mtp_enabled=True,
            spec_config=SimpleNamespace(max_draft_len=3),
            eps=EPS,
            allreduce_strategy=int(model.AllReduceStrategy.AUTO),
            hc_ar_inject=None,
            _decode_graph_step=True,
        )
        c.tp_sum = model.Qwen4ExpDefaultModelingV2._tp_sum_op(c)
        return c

    core_a, core_b = core(False), core(True)
    assert core_a.hc_mnnvl_workspace is None and core_b.hc_mnnvl_workspace is not None
    ws = commop.mnnvl_workspace_args(mapping, 32, H, torch.bfloat16)
    assert all(
        x.data_ptr() == ws[k].data_ptr()
        for x, k in zip(core_b.hc_mnnvl_workspace, ("comm_buffer", "buffer_flags"))
    )


def rand(shape, seed, scale=1.0):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    return (
        torch.randn(shape, device="cuda", dtype=torch.float32, generator=gen) * scale
    ).bfloat16()


def partials(rows, seed, *, stress):
    # Same seeds on all ranks; only this rank's partial is submitted to the collective.
    xs = [rand((rows, H), seed * 11 + r, 0.3) for r in range(4)]
    if stress:
        for r, x in enumerate(xs):
            s = (r + seed) % 4
            x[:, 0] = (2**30, 1.0, -(2**30), 1.0)[s]  # Rank order is observable after cancellation.
            x[:, 1] = (1.0, 1 / 256, 0.0, 0.0)[s]  # Tie before injecting into a -1 residual.
            x[:, 2] = -0.0 if s == 0 else 0.0
            x[:, 3] = -0.0 if s == 0 else 0.0
            x[:, 4] = 0.0
            x[:, 5] = -0.0  # Raw uint32 sentinel before sanitization.
            x[:, 6] = (0.5, 0.25, 0.125, 0.0625)[s]
            x[:, 7] = (2**-127, 2**-127, 0.0, 0.0)[s]
    return xs


def weights(seed, up_offset=0):
    return (
        rand((WIDTH,), seed, 0.25),
        rand((384, WIDTH), seed + 1, 0.012).t(),
        rand((WIDTH, K), seed + 2 + up_offset, 0.035).t(),
    )


def dynamic(rows, seed, padded=False, stress=True):
    hc = rand((rows, WIDTH + (16 if padded else 0)), seed + 50, 0.7)[:, :WIDTH]
    inj = rand((rows, C), seed + 67, 0.4)
    if stress:
        inj[:, 0] = 1.0
        hc[:, 1] = -1.0
    return SimpleNamespace(hc=hc, inj=inj, ps=partials(rows, seed, stress=stress))


def sum_reference(parts):
    out = torch.zeros_like(parts[0], dtype=torch.float32)
    for x in parts:
        out.add_(x.float())
    return out.bfloat16()


def compare(label, a, b):
    if a is None or b is None:
        assert a is b is None, label
        return
    assert (a.dtype, a.shape, a.stride()) == (b.dtype, b.shape, b.stride()), label
    words = torch.int32 if a.dtype == torch.float32 else torch.int16
    av, bv = a.view(words), b.view(words)
    if not torch.equal(av, bv):
        i = (av != bv).nonzero()[0].tolist()
        raise AssertionError(
            f"rank {rank}: {label} index={i} bits got={int(av[tuple(i)])} expected={int(bv[tuple(i)])}"
        )


def detail(join, d, w, with_inj, block=None):
    norm, first, up = w
    if join:
        hc = model.native_ops.hc_mnnvl_inject(d.ps[rank], d.hc, d.inj, *core_b.hc_mnnvl_workspace)
        h, low, act, rs = ops.qwen4_exp_hc_decode_rows_first(
            hc, None, None, norm, first, C, K + C * with_inj, EPS
        )
        assert h is hc
    else:
        if block is None:
            block = commop.mnnvl_tp_sum(d.ps[rank], **ws)
        h, low, act, rs = ops.qwen4_exp_hc_decode_rows_first(
            d.hc, block, d.inj, norm, first, C, K + C * with_inj, EPS
        )
    mixed = ops.qwen4_exp_hc_decode_rows_mix(low, rs, up, h, norm, C)
    assert h.data_ptr() != d.hc.data_ptr()
    return h, low, act, rs, mixed


def site(c, hc, part, inj, w, with_inj=True):
    return model._hc_site(c, hc, model._tp_partial(c, part), inj, *w, with_inj)


def eager_checks():
    for rows in (4, 1):
        w = weights(23349)
        for turn in range(4):
            d = dynamic(rows, 223 + turn, padded=turn % 2 == 1)
            saved = tuple(t.clone() for t in (d.ps[rank], d.hc, d.inj))
            # Cloning a strided input packs it; the mutation check below compares words, not clone stride.
            out_a = detail(False, d, w, turn % 2)
            out_b = detail(True, d, w, turn % 2)
            oracle = detail(False, d, w, turn % 2, sum_reference(d.ps))
            mixed_arms = detail((rank + turn) % 2 == 1, d, w, turn % 2)
            for i, (a, b, ref) in enumerate(zip(out_a, out_b, oracle)):
                compare(f"mixed stock/joined ranks {rows}/{turn}/{i}", mixed_arms[i], a)
                compare(f"detailed {rows}/{turn}/{i} A-ref", a, ref)
                compare(f"detailed {rows}/{turn}/{i} B-A", b, a)
            # Check the production Python dispatcher, including fresh output and the optional final-site None.
            for c, name in ((core_a, "A"), (core_b, "B")):
                tp_sum = c.tp_sum
                calls = []

                def counted(x):
                    calls.append(x.shape)
                    return tp_sum(x)

                c.tp_sum = counted
                try:
                    out = site(c, d.hc, d.ps[rank], d.inj, w, bool(turn % 2))
                finally:
                    c.tp_sum = tp_sum
                assert len(calls) == (name == "A"), f"{name} unexpected plain-AR call count {calls}"
                for i, j in ((0, 0), (1, 4), (2, 2)):
                    compare(f"production {name}/{i}", out[i], out_a[j])
            for x, y in zip((d.ps[rank], d.hc, d.inj), saved):
                assert torch.equal(x.view(torch.int16), y.view(torch.int16))
            same = hashlib.sha256(out_b[4].view(torch.uint8).cpu().numpy().tobytes()).hexdigest()
            assert len(set(comm.allgather(same))) == 1
    emit(
        check=(
            "rank-ordered real AR, signed-zero payload, BF16 tie, "
            "intermediates, strides, production routing, aliasing"
        ),
        passed=True,
    )


def graph_of(fn):
    st = torch.cuda.Stream()
    st.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(st):
        fn()  # lazy compilation occurs outside capture and all timing intervals
    st.synchronize()
    comm.Barrier()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=st):
        out = fn()
    comm.Barrier()
    return graph, out


def stress(replays):
    # Seven participations per launch, not divisible by three. Alternate shape, stock and candidate on *one* workspace.
    ds = {r: dynamic(r, 330 + r, padded=True) for r in (1, 4, 32)}
    w = weights(330)

    def segment():
        z = commop.mnnvl_tp_sum(ds[32].ps[rank], **ws)
        b1 = detail(True, ds[1], w, True)
        a4 = detail(False, ds[4], w, False)
        b4 = detail(True, ds[4], w, False)
        a1 = detail(False, ds[1], w, True)
        s1 = commop.mnnvl_tp_sum(ds[1].ps[rank], **ws)
        s4 = commop.mnnvl_tp_sum(ds[4].ps[rank], **ws)
        return z, b1, a4, b4, a1, s1, s4

    graph, (z, b1, a4, b4, a1, s1, s4) = graph_of(segment)
    initial_cur = int(ws["buffer_flags"][0].item())
    snap = []
    for turn in range(replays):
        # No MPI barrier or host read until all replays and snapshots are enqueued. The _sleep is ONLY a skew
        # injector for correctness. Neither arm of the paired timed race contains it.
        fresh = {r: dynamic(r, 909 + 7 * turn + r, padded=True) for r in ds}
        ref = {r: sum_reference(d.ps) for r, d in fresh.items()}
        h1 = detail(False, fresh[1], w, True, ref[1])[0]
        h4 = detail(False, fresh[4], w, False, ref[4])[0]
        for r, d in ds.items():
            d.ps[rank].copy_(fresh[r].ps[rank])
            d.hc.copy_(fresh[r].hc)
            d.inj.copy_(fresh[r].inj)
        if rank == turn % 4:
            torch.cuda._sleep(180000)
        graph.replay()
        pairs = [(z, ref[32]), (s1, ref[1]), (s4, ref[4]), (b1[0], h1), (b4[0], h4)]
        for b, a in ((b1, a1), (b4, a4)):
            for x, y in zip(b, a):
                if x is None:
                    assert y is None
                else:
                    pairs.append((x, y))
        snap.append([(x.clone(), y.clone()) for x, y in pairs])
    torch.cuda.synchronize()
    for turn, record in enumerate(snap):
        for i, (x, y) in enumerate(record):
            compare(f"replay={turn}, operand={i}", x, y)
    # The final collective is stock 4r. Entry 0/1 are indices, 3..7 stage/extent metadata; word 8 must be reset.
    flags = ws["buffer_flags"].cpu().tolist()
    assert flags[0] == (initial_cur + 7 * replays) % 3 and flags[1] == (flags[0] + 2) % 3, flags
    assert flags[2] == ws["comm_buffer"].shape[1] * 2 and flags[3:] == [
        1,
        4 * H * 4 * 2,
        0,
        0,
        0,
        0,
    ], flags
    assert len({tuple(v) for v in comm.allgather(flags)}) == 1
    emit(
        check="different inputs, seven mixed-size collectives/replay, four rotating late ranks; every replay checked",
        passed=True,
        replays=replays,
        state=flags,
    )


def back_to_back():
    """Only graph.replay() between device-generated generations. Keep every output, not just the last one."""
    n = 37
    d, w = dynamic(4, 571), weights(570)
    part = d.ps[rank]
    initial, step = rank + 1, (1.0, -1.0, 0.5, 1.5)[rank]
    part.fill_(initial)
    idx = torch.zeros((1,), dtype=torch.int64, device="cuda")
    shapes = detail(False, d, w, True, torch.zeros_like(part))
    histories = [tuple(x.new_empty((n, *x.shape)) for x in shapes) for _ in range(2)]

    def generation():
        part.add_(step)
        if rank == 3:
            torch.cuda._sleep(45000)  # correctness only, outside every measured graph
        for join, history in zip((False, True), histories):
            for dst, x in zip(history, detail(join, d, w, True)):
                dst.index_copy_(0, idx, x.unsqueeze(0))
        idx.add_(1).remainder_(n)

    graph, _ = graph_of(generation)
    # Undo the uncaptured warmup's local input/index updates, never reset communication state.
    part.fill_(initial)
    idx.zero_()
    torch.cuda.synchronize()
    comm.Barrier()
    for _ in range(n):
        graph.replay()
    torch.cuda.synchronize()
    assert int(idx.item()) == 0
    for i, (b, a) in enumerate(zip(histories[1], histories[0])):
        compare(f"continuous history {i} B/A", b, a)
    assert not torch.equal(histories[0][0][0], histories[0][0][-1])
    for k in range(n):
        # Through k=37 every local recurrence and the sum are exactly representable in BF16.
        block = torch.full_like(part, 10 + 2 * (k + 1))
        for i, x in enumerate(detail(False, d, w, True, block)):
            compare(f"continuous generation {k}, operand {i}", histories[0][i][k], x)
    emit(
        check="back-to-back replays, device-varying rank partials, every generation retained",
        replays=n,
        passed=True,
    )


def elapsed(graph, replays, banks):
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    torch.cuda.synchronize()
    comm.Barrier()
    start.record()
    for _ in range(replays):
        graph.replay()
    end.record()
    end.synchronize()
    return comm.allgather(1000 * start.elapsed_time(end) / (replays * banks))


def race(a, rows, scope):
    # No unrelated delay, copies, MPI calls or per-site events in capture. The through-first cut carries HC and
    # injection weights; the through-mix cut additionally feeds the mixed output to the next real collective.
    d = dynamic(rows, 23349 + rows, stress=False)
    # Synthetic, rank-specific up weights keep mixed (the next site's partial) different across ranks;
    # this is not a transformer layer. Both arms use the exact same bank on each rank.
    banks = [weights(4000 + 30 * i, up_offset=1000 * rank) for i in range(a.banks)]

    def chain(c):
        h, part, inj = d.hc, d.ps[rank], d.inj
        if scope == "through-first":
            low = rs = None
            for norm, first, _up in banks:
                if c is core_a:
                    block, gates = c.tp_sum(part), inj
                else:
                    h = model.native_ops.hc_mnnvl_inject(part, h, inj, *c.hc_mnnvl_workspace)
                    block = gates = None
                h, low, inj, rs = ops.qwen4_exp_hc_decode_rows_first(
                    h, block, gates, norm, first, C, K + C, EPS
                )
            assert low is not None and rs is not None
            return h, low, inj, rs
        for w in banks:
            h, part, inj = site(c, h, part, inj, w)
        return h, part, inj

    graphs, outs = {}, {}
    for arm, c in [("A", core_a), ("B", core_b)]:
        graphs[arm], outs[arm] = graph_of(lambda: chain(c))
    for arm in "ABAB":
        graphs[arm].replay()
    torch.cuda.synchronize()
    for i, (x, y) in enumerate(zip(outs["B"], outs["A"])):
        compare(f"timed chain R={rows} final output {i}", x, y)
    gains, noises = [], []
    for j in range(a.rounds):
        order = "ABBA" if j % 2 == 0 else "BAAB"
        readings = [(arm, elapsed(graphs[arm], a.replays, a.banks)) for arm in order]
        aa = [max(v) for arm, v in readings if arm == "A"]
        bb = [max(v) for arm, v in readings if arm == "B"]
        gains.append(statistics.mean(aa) - statistics.mean(bb))
        noises.append(abs(aa[0] - aa[1]))
        emit(
            scope=scope,
            rows=rows,
            round=j,
            order=order,
            per_rank_us_per_site=readings,
            gain_us=gains[-1],
            aa_abs_us=noises[-1],
        )
    report = dict(
        scope=scope,
        rows=rows,
        banks=a.banks,
        replays=a.replays,
        rounds=a.rounds,
        median_gain_us=statistics.median(gains),
        median_aa_abs_us=statistics.median(noises),
        winning_rounds=sum(g > 0 for g in gains),
    )
    emit(operator_summary=report)
    return report


def run(a):
    setup(a)
    eager_checks()
    stress(a.stress_replays)
    back_to_back()
    if not a.check_only:
        first4 = race(a, 4, "through-first")
        r4, r1 = race(a, 4, "through-mix"), race(a, 1, "through-mix")
        gate = (
            a.pdl == 1
            and a.banks >= 24
            and a.rounds >= 7
            and r4["winning_rounds"] * 7 >= 6 * a.rounds
            and first4["median_gain_us"] > 2 * first4["median_aa_abs_us"]
            and r4["median_gain_us"] > max(0.25, 2 * r4["median_aa_abs_us"])
            and r1["median_gain_us"] >= -max(0.05, 2 * r1["median_aa_abs_us"])
        )
        emit(
            operator_gate="advance to serving A/B/A2" if gate else "do not promote from this run",
            conditional_weighted_us=80 * r4["median_gain_us"] + 2 * r1["median_gain_us"],
            online_score=None,
        )


if __name__ == "__main__":
    args = cli()
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    try:
        run(args)
    except Exception:
        traceback.print_exc(file=sys.stderr)
        comm.Abort(
            1
        )  # this benchmark's MPI group only; prevents a hung peer after a failed bit check
        raise

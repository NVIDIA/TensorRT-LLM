#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Synthetic TP4-rank operator screen. Without --run, print the plan only.

With --run, supply a pristine checkout, candidate source and local build digest.
The test requires one visible GB300 and fresh private compiler caches. It never loads a model,
changes an installed module, accesses a score cache or submits a job.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.util
import json
import math
import os
import re
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace as NS

BASE = "b6155672f2fe81d47a8e239121daf13e201f6465"
FAM = "tensorrt_llm._torch.modeling_v2.models.qwen4_exp."
MOD = FAM + "qwen3_8_flash_next_fp8__sm_10x__default.ops.attention.qsa_triton_kernels__stable_jit"
HASH = (
    "e72d3459d354998d5d0981212c7429040b6b09adf1d388b0a9d85a3f96744776",
    "2fcdd4aa3321b8f6cbaf798edd29b471b0ef90e6d6851f0dd2e47b4e510bef77",
)
N = (79760, 169255)
PAGES = 5512
WIDTH = 8196
REPEATS = 10
ORDERS = ((0, 1, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0), (0, 2, 1), (1, 0, 2))


def emit(kind, **data):
    print(json.dumps({"kind": kind, **data}, sort_keys=True, allow_nan=False), flush=True)


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def setup(repo, candidate, native_expected):
    env = dict(os.environ, GIT_NO_LAZY_FETCH="1", GIT_OPTIONAL_LOCKS="0", GIT_PAGER="cat")

    def git(*av):
        return subprocess.check_output(["git", "-C", str(repo), *av], env=env, text=True).strip()

    assert git("rev-parse", "HEAD") == BASE and not git(
        "diff", "--name-only", "HEAD", "--", "tensorrt_llm"
    ), "need unmodified checkpoint source"
    assert os.environ.get("TRTLLM_ENABLE_PDL", "1") == "1" and not os.environ.get(
        "TRITON_INTERPRET"
    )
    assert "TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS" not in os.environ
    for k in (
        "TRITON_CACHE_DIR",
        "CUTE_DSL_CACHE_DIR",
        "CUDA_CACHE_PATH",
        "TORCHINDUCTOR_CACHE_DIR",
    ):
        path = Path(os.environ[k]).resolve()
        assert (
            path.is_relative_to(Path(os.environ["LOOP_PRIVATE"]).resolve())
            and path.is_dir()
            and not any(path.iterdir())
        ), "private empty caches required"
    assert not any(
        os.getenv(k)
        for k in (
            "TRITON_KERNEL_OVERRIDE",
            "TRITON_OVERRIDE_DIR",
            "TRITON_DUMP_DIR",
            "TRITON_PTXAS_PATH",
            "TRITON_PTXAS_BLACKWELL_PATH",
            "TRITON_OVERRIDE_ARCH",
        )
    )
    t = importlib.import_module("torch")
    tri = importlib.import_module("triton")
    assert (
        t.cuda.device_count() == 1
        and t.cuda.get_device_capability() == (10, 3)
        and "GB300" in t.cuda.get_device_name()
    )
    stock = importlib.import_module(MOD)
    assert stock.__file__ is not None
    src = Path(stock.__file__).resolve()
    assert (
        src == (repo / Path(*MOD.split("."))).with_suffix(".py")
        and hashlib.sha256(src.read_bytes()).hexdigest() == HASH[0]
    )
    cand = load("bf16_split_loop_operator", candidate)
    g = importlib.import_module(
        FAM + "ops.activation.fused_sigmoid_mul_inplace"
    ).fused_sigmoid_mul_inplace
    ref = importlib.import_module(
        MOD.rsplit(".", 1)[0] + ".qsa_paged_sparse_gqa"
    ).qsa_paged_sparse_gqa
    ulp = load(
        "bf16_split_ulp", repo / "tests/unittest/_torch/modeling_v2/_validating.py"
    ).assert_within_ulp
    fp32 = importlib.import_module("tensorrt_llm._torch.modeling_v2.catalog._op").true_fp32_matmul
    # Load and inspect this process's actual family binary, never infer it from the build log.
    lib = repo / "tensorrt_llm/libs/libth_modeling_v2_qwen4_exp.so"
    assert lib == lib.resolve(strict=True)
    t.ops.load_library(str(lib))
    st = lib.stat()
    maps = [
        s.split(None, 5) for s in Path("/proc/self/maps").read_text().splitlines() if lib.name in s
    ]
    assert maps and all(
        len(a) == 6
        and a[5] == str(lib)
        and int(a[4]) == st.st_ino
        and tuple(int(i, 16) for i in a[3].split(":")) == (os.major(st.st_dev), os.minor(st.st_dev))
        for a in maps
    )
    with lib.open("rb") as f:
        native = hashlib.file_digest(f, "sha256").hexdigest()
    assert native == native_expected and tri.__version__ == "3.8.0"
    emit(
        "runtime",
        torch=t.__version__,
        triton=tri.__version__,
        sm=103,
        source_hash=HASH,
        native_sha256=native,
        mapped_inode_verified=True,
        score=None,
    )
    return t, NS(a=stock, b=cand, g=g, ref=ref, ulp=ulp, fp32=fp32)


def fixtures(t):
    dt = t.bfloat16

    def e(*s, dtype=dt):
        return t.empty(s, device="cuda", dtype=dtype)

    # Different trunk layers share a slot stride, not K/V contents. All three draft passes use that module's own pool.
    trunk = e(PAGES, 10, 2, 1, 32, 256)
    draft = e(PAGES, 1, 2, 1, 32, 256)
    tables = [e(4, WIDTH, dtype=t.int32) for _ in range(2)]
    items = []
    for i in range(13):
        layer = trunk[:, i] if i < 10 else draft[:, 0]
        rows = 4 if i <= 10 else 1
        proj = e(rows, 3328)
        packed = e(rows, 1536) if rows == 4 else proj[:, :1536]
        q = packed.reshape(rows, 6, 256)[:, :4]
        gate = proj[:, 1536:2560]
        k, v = layer[:, 0], layer[:, 1]
        f = NS(
            i=i,
            role="trunk4" if i < 10 else "extend4" if i == 10 else "late1",
            rows=rows,
            q=q,
            k=k,
            v=v,
            gate=gate,
            tab=tables[int(i >= 10)],
            sel=e(rows, 2051, dtype=t.int32),
            req=e(rows, dtype=t.int32),
        )
        assert tuple(q.stride()) == (1536, 256, 1) and tuple(gate.stride()) == (3328, 1)
        assert (
            tuple(k.stride()) == tuple(v.stride()) == ((163840 if i < 10 else 16384), 8192, 256, 1)
        )
        assert tuple(f.sel.stride()) == (2051, 1) and tuple(f.tab.stride()) == (WIDTH, 1)
        assert all(
            z.data_ptr() % 16 == 0 for z in (q, gate, k, v, f.sel, f.req, f.tab)
        )  # class only, never export a pointer
        items.append(f)
    return NS(items=items, tables=tables, trunk=trunk, draft=draft)


def maps(t, n, epoch):
    # Populate only this request's mapped prefix. Every physical index used in the timed region is valid.
    g = t.Generator(device="cuda").manual_seed(70001 + epoch)
    used = (n + 7 + 31) // 32
    slot = epoch % 4
    tabs = []
    for _ in range(2):
        tab = t.full((4, WIDTH), -1, dtype=t.int32, device="cuda")
        tab[slot, :used] = t.randperm(PAGES, device="cuda", dtype=t.int32, generator=g)[:used]
        tabs.append(tab)
    return slot, tabs


def remap(f, slot, tabs):
    for dest, src in zip(f.tables, tabs):
        dest.copy_(src)
    for x in f.items:
        x.req.fill_(slot)


def refill(t, f, n, epoch, kind="typical"):
    g = t.Generator(device="cuda").manual_seed(3109 + epoch)
    slot, tabs = maps(t, n, epoch)
    remap(f, slot, tabs)
    for pool in (f.trunk, f.draft):
        pool.normal_(mean=0, std=0.5, generator=g)
    selected = None
    capture = None
    prev = 0
    accepted = (epoch % 4) + 1
    for x in f.items:
        x.q.normal_(generator=g)
        x.gate.normal_(generator=g)
        x.sel.fill_(-1)
        for r in range(x.rows):
            visible = n + r if x.i <= 10 else n + accepted - 1 + x.i - 10
            nb = visible // 4
            if x.i <= 10:
                selected = (
                    t.randperm(nb, device="cuda", generator=g, dtype=t.int32)[:512].sort().values
                )
                if x.i == 10 and r == accepted - 1:
                    capture = selected.clone()
                    prev = nb
            else:
                assert capture is not None and 0 <= nb - prev <= 1
                selected = t.cat(
                    [capture[(nb - prev) :], t.arange(prev, nb, device="cuda", dtype=t.int32)]
                )
            x.sel[r, :2048] = (4 * selected[:, None] + t.arange(4, device="cuda")).reshape(-1)
            x.sel[r, 2048 : 2048 + visible % 4] = t.arange(
                4 * nb, visible, device="cuda", dtype=t.int32
            )
        if kind == "all_invalid":
            x.sel.fill_(-1)
        if kind == "holes":
            x.sel[:, 320:336] = -1
            x.sel[:, 43] = WIDTH * 32
            x.sel[:, 35] = x.sel[:, 36]
            x.sel[:, 1] = 0
            x.sel[:, 2] = 32
        if kind == "holes" and x.rows == 4:
            x.req[-1] = -1
    if kind == "holes":
        for table in f.tables:
            table[slot, 0] = -1
            table[slot, 1] = PAGES
            table[slot, 2::13] = 0
    if kind == "typical":
        assert not t.equal(f.items[0].sel[0], f.items[0].sel[1])


def work(t, f):
    r = f.rows
    kwargs = dict(dtype=t.float32, device="cuda")
    o = t.empty((r, 4, 256), dtype=t.bfloat16, device="cuda")
    p = t.empty((r, 64, 4, 256), **kwargs)
    lse = t.empty((r, 64, 4), **kwargs)
    assert all(z.data_ptr() % 16 == 0 for z in (p, lse, o))
    return NS(p=p, l=lse, o=o)


def call(mod, f, w, peeled):
    # Operator-only opt-in. All engine/public entry points keep the default. No per-call candidate lookup in serving.
    a = mod.a
    r = f.rows
    assert (
        r in (1, 4)
        and f.q.shape == (r, 4, 256)
        and f.k.shape[1:] == (1, 32, 256)
        and f.sel.shape == (r, 2051)
    )
    bn, ns, nw = a.splitk_launch_config(r, 1, 2051)
    assert (bn, ns, nw) == (16, 64, 4) and a._pdl_enabled(r)
    args = a._splitk_args(f.q, f.k, f.v, f.tab, f.sel, f.req, w.p, w.l, w.o, 1 / 16, r)
    kw = a._splitk_constexprs(f.q, f.sel, 4, 16, 32, bn, ns, nw, True, True)
    if peeled:
        kw["PEEL_VERIFY"] = True
    kn = (mod.b if peeled else a)._qsa_splitk_stable_kernel
    binary = kn[(r, 1, 64)](*args, **kw)
    a._qsa_merge_stable_kernel[(r, 4)](
        *a._merge_args(w.p, w.l, w.o, w.o, None, r, 256),
        **a._merge_constexprs(4, 256, 64, True, True, None),
    )
    mod.g(w.o.view(r, 1024), f.gate, direct_launch=True)
    return binary


def compiled_witness(ck, peeled):
    ptx = ck.asm["ptx"]
    lines = ptx.splitlines()
    labels = {m[1]: i for i, line in enumerate(lines) if (m := re.match(r"^\s*([\w.$]+):", line))}
    edges = [
        (i, labels[m[1]])
        for i, line in enumerate(lines)
        if (m := re.search(r"\bbra(?:\.uni)?\s+([\w.$]+);", line))
    ]
    back = sum(dest < i for i, dest in edges)
    assert back == (0 if peeled else 1), "fresh native JIT did not reproduce the tested loop shape"
    assert ptx.count("griddepcontrol.wait;") == ptx.count("griddepcontrol.launch_dependents;") == 1
    return {
        "binary_sha": hashlib.sha256(ck.kernel).hexdigest(),
        "ptx_backedges": back,
        "regs": ck.n_regs,
        "spills": ck.n_spills,
        "shared_bytes": ck.metadata.shared,
    }


def graph(t, mod, f, peeled):
    ws = [work(t, x) for x in f.items]
    bins = {}

    def run():
        for x, w in zip(f.items, ws):
            ck = call(mod, x, w, peeled)
            if x.role not in bins:
                bins[x.role] = compiled_witness(ck, peeled)

    # Resolve JIT, driver and graph paths BEFORE audit, never use an existing serving cache.
    stream = t.cuda.Stream()
    stream.wait_stream(t.cuda.current_stream())
    with t.cuda.stream(stream):
        run()
    t.cuda.current_stream().wait_stream(stream)
    t.cuda.synchronize()
    cg = t.cuda.CUDAGraph()
    with t.cuda.graph(cg):
        run()
    cg.replay()
    t.cuda.synchronize()
    return NS(graph=cg, ws=ws, bins=bins)


def route(t, arm, tmp):
    # CUPTI is only used OUTSIDE timing. No tensor/argument/trace leaves private storage.
    with t.profiler.profile(
        activities=[t.profiler.ProfilerActivity.CPU, t.profiler.ProfilerActivity.CUDA]
    ) as p:
        arm.graph.replay()
        t.cuda.synchronize()
    path = tmp / "trace.json"
    p.export_chrome_trace(str(path))
    doc = json.loads(path.read_bytes())
    path.unlink()
    assert isinstance(doc, dict)
    events = sorted(
        (e for e in doc["traceEvents"] if e.get("cat") == "kernel"), key=lambda e: e["ts"]
    )
    counts = {}
    for name, key in [
        ("_qsa_splitk_stable_kernel", "split"),
        ("_qsa_merge_stable_kernel", "merge"),
        ("_fused_sigmoid_mul_kernel", "gate"),
    ]:
        xs = [e for e in events if name == e["name"]]
        assert len(xs) == 13, (name, len(xs))
        for n, e in zip([4] * 11 + [1] * 2, xs):
            want = {"split": [n, 1, 64], "merge": [n, 4, 1], "gate": [n, 1, 1]}[key]
            assert (
                e["args"]["grid"] == want
                and e["args"]["block"][0] == {"split": 128, "merge": 64, "gate": 128}[key]
            )
        counts[key] = len(xs)
    assert len(events) == 39, "unexpected additional kernel in the measured region"
    return counts


def eq(t, a, b, ty):
    return t.equal(a.view(ty), b.view(ty))


def numerical(t, mod, f, arms, kind):
    for arm in arms:
        for w in arm.ws:
            w.p.fill_(float("nan"))
            w.l.fill_(float("nan"))
            w.o.fill_(float("nan"))
        arm.graph.replay()
        t.cuda.synchronize()
    for i, x in enumerate(f.items):
        a = arms[0].ws[i]
        assert t.isfinite(a.p).all() and not t.isnan(a.l).any() and t.isfinite(a.o).all()
        for arm in arms[1:]:
            w = arm.ws[i]
            assert (
                eq(t, a.p, w.p, t.int32) and eq(t, a.l, w.l, t.int32) and eq(t, a.o, w.o, t.int16)
            ), ("bits", kind, x.i, x.role)
        if kind == "all_invalid":
            assert not a.p.count_nonzero() and t.isneginf(a.l).all() and not a.o.count_nonzero()
        if kind == "typical" and i in (0, 10, 12):
            with mod.fp32():
                ref = mod.ref.reference(
                    q=x.q,
                    k_cache=x.k,
                    v_cache=x.v,
                    block_table=x.tab,
                    selected_tokens=x.sel,
                    request_indices=x.req,
                    tokens_per_block=32,
                    softmax_scale=1 / 16,
                    output_gate=x.gate,
                )
            mod.ulp(a.o, ref, element_ulp=4.0, rms_ulp=2.0)


def lap(t, arm, f, seq, scrub, warm):
    events = []
    for slot, tabs in seq:
        remap(f, slot, tabs)
        if warm:
            arm.graph.replay()  # same-map predecessor, excluded
        else:
            scrub.add_(1)  # eviction pressure, not an asserted L2 hit rate
        b = t.cuda.Event(enable_timing=True)
        e = t.cuda.Event(enable_timing=True)
        b.record()
        arm.graph.replay()
        e.record()
        events.append((b, e))
    t.cuda.synchronize()
    return statistics.median(b.elapsed_time(e) * 1e3 for b, e in events)


def compiler_files():
    # A changed entry invalidates the timed region; never export any file, path or compiler cache.
    private = Path(os.environ["LOOP_PRIVATE"]).resolve(strict=True)
    found = {}
    for key in (
        "TRITON_CACHE_DIR",
        "CUTE_DSL_CACHE_DIR",
        "CUDA_CACHE_PATH",
        "TORCHINDUCTOR_CACHE_DIR",
    ):
        root = Path(os.environ[key])
        assert root == root.resolve(strict=True) and root.parent == private
        for p in root.rglob("*"):
            assert not p.is_symlink()
            if not p.is_file() or p.name.endswith(".lock"):
                continue
            st = p.stat()
            found[(key, p.relative_to(root).as_posix())] = (st.st_ino, st.st_size, st.st_mtime_ns)
            assert len(found) <= 40000
    assert any(name.endswith(".cubin") for _, name in found), "no compiled cubin in private cache"
    return found


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", action="store_true")
    p.add_argument("--repo", type=Path)
    p.add_argument("--candidate", type=Path)
    p.add_argument("--native-sha256")
    args = p.parse_args()
    assert not sys.flags.optimize
    emit(
        "plan",
        operator_only=True,
        lengths=N,
        grid=["11 x (4,1,64)", "2 x (1,1,64)"],
        timed_region="13 split + 13 stock merge + 13 separate gates",
        score=None,
    )
    if not args.run:
        return
    if not (args.repo and args.candidate and args.native_sha256):
        raise ValueError("supply pristine checkout, patched operator file and local build SHA-256")
    assert hashlib.sha256(args.candidate.read_bytes()).hexdigest() == HASH[1]
    t, mod = setup(
        args.repo.resolve(strict=True), args.candidate.resolve(strict=True), args.native_sha256
    )
    assert t.cuda.mem_get_info()[0] >= 6 * 2**30
    f = fixtures(t)
    refill(t, f, N[0], 0)
    arms = [graph(t, mod, f, x) for x in (False, True, False)]
    assert arms[0].bins == arms[2].bins and all(
        arms[0].bins[k] != arms[1].bins[k] for k in arms[0].bins
    )
    with tempfile.TemporaryDirectory(dir=Path(os.environ["LOOP_PRIVATE"])) as tmp:
        for a in arms:
            emit("dispatch", counts=route(t, a, Path(tmp)), fresh_binary_sha=a.bins)
    for j, (n, kind) in enumerate(
        [(N[0], "typical"), (N[1], "typical"), (N[0], "holes"), (N[1], "all_invalid")]
    ):
        refill(t, f, n, j, kind)
        numerical(t, mod, f, arms, kind)
    emit("numerics", partial_fp32_bits=True, lse_fp32_bits=True, final_gated_bf16_bits=True)
    scrub = t.zeros(384 * 2**20, dtype=t.uint8, device="cuda")
    passed = True
    before = compiler_files()
    for n in N:
        for warm in (False, True):
            rounds = []
            for j, order in enumerate(ORDERS):
                refill(t, f, n, j + 50)
                seq = [maps(t, n, 41 + 17 * j + i) for i in range(REPEATS)]
                row = [0.0] * 3
                for arm in order:
                    row[arm] = lap(t, arms[arm], f, seq, scrub, warm)
                assert all(math.isfinite(v) and v > 0 for v in row)
                rounds.append(row)
            gain = [(a + c) / 2 - b for a, b, c in rounds]
            drift = statistics.median(abs(a - c) for a, b, c in rounds)
            floor = max(drift, 0.01 * statistics.median((a + c) / 2 for a, b, c in rounds))
            ok = sum(v > 0 for v in gain) >= 5 and statistics.median(gain) > floor
            passed &= ok
            emit(
                "timing",
                logical_length=n,
                cache="same-map-warm" if warm else "rotated-plus-scrub",
                rounds_us_A_B_Aprime=rounds,
                median_delta_us=statistics.median(gain),
                noise_gate_us=floor,
                passes=ok,
            )
    after = compiler_files()
    changed = sum(before.get(k) != after.get(k) for k in before.keys() | after.keys())
    emit("cache_audit", compiler_files_before=len(before), changed_compiler_files=changed)
    if changed:
        raise SystemExit(3)
    emit("result", operator_pass=passed, official_score=None)
    raise SystemExit(0 if passed else 2)


if __name__ == "__main__":
    main()

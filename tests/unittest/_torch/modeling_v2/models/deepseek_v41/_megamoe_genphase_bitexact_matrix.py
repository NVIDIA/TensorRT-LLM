# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Bit equalities of the SM107 generation-phase MegaMoE kernel at DeepSeek-V4.1-Flash's dep shape, on four GPUs
(EP4)."""

import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import torch

_WORKER_FLAG = "--rank-worker"
DEADLINE_S = 2100
_FAMILY = "tensorrt_llm._torch.modeling_v2.models.deepseek_v41"
HIDDEN, INTER, TOP_K, CLAMP = 5120, 2304, 6, 10.0
WORLD = 4
PER_RANK = 24
EXPERTS = PER_RANK * WORLD
MAX_T = 2048
CAP_RUNG = 320
SKEWED = (1, 17, 65, 252, 300, 450, 700, 1000)
BALANCED = (32, 128, 252, 320, 384, 512, 768, 1008, 1024, 1500)
WIRE_REL_RMS = 0.12  # the NVFP4 combine wire's own rounding on DeepSeek-V4.1-Flash layers
CASE_DEADLINE_S = 120
DEV = "cuda"
RANK = 0
M = {}
SLOTS_OF = {}
_WATCH = {"what": None, "until": None}


def _say(msg):
    if RANK == 0:
        print(f"[genphase-matrix] {msg}", flush=True)


def _watchdog():
    while True:
        time.sleep(2.0)
        if _WATCH["until"] is not None and time.time() > _WATCH["until"]:
            print(f"[rank {RANK}] HANG {_WATCH['what']}", flush=True)
            os._exit(3)


def _arm(what, seconds=CASE_DEADLINE_S):
    _WATCH["what"], _WATCH["until"] = what, time.time() + seconds


def _nvfp4(gen, n, k, pair_equal):
    codes = torch.randint(0, 16, (n, k), dtype=torch.uint8, generator=gen)
    exps = torch.randint(
        -3, 2, (n, k // 32 if pair_equal else k // 16), dtype=torch.int64, generator=gen
    )
    if pair_equal:
        exps = exps.repeat_interleave(2, dim=1)
    return (codes[:, 0::2] | (codes[:, 1::2] << 4)).contiguous(), torch.exp2(exps.float()).to(
        torch.float8_e4m3fn
    )


def _expert(e):
    gen = torch.Generator().manual_seed(7000 + e)
    w1, s1 = _nvfp4(gen, INTER, HIDDEN, True)
    w3, s3 = _nvfp4(gen, INTER, HIDDEN, True)
    w2, s2 = _nvfp4(gen, HIDDEN, INTER, True)
    u = torch.rand(4, generator=torch.Generator().manual_seed(9000 + e)).tolist()
    ws1 = 0.05 * (0.8 + 0.4 * u[0])
    return dict(
        w1=w1,
        s1=s1,
        w3=w3,
        s3=s3,
        w2=w2,
        s2=s2,
        ws1=ws1,
        ws3=ws1 * (2.0 if e % 5 == 0 else 1.0),
        ws2=0.01 * (0.8 + 0.4 * u[1]),
        isc2=0.04 * (0.8 + 0.4 * u[2]),
    )


def _assignments(slots):
    if slots == EXPERTS:
        return list(range(EXPERTS))
    return [
        e
        for r in range(WORLD)
        for e in [r * PER_RANK + i for i in range(PER_RANK)] + [((r + 1) % WORLD) * PER_RANK]
    ]


_COPIES_SHIFT, _HASH = 16, 0x9E3779B1


def _slots(table, ids):
    if table.numel() == EXPERTS:
        return table[ids.long()]
    rows = torch.arange(ids.shape[0], device=ids.device, dtype=torch.int64)[:, None]
    meta = table[ids.long()].long()
    copy = (((rows * _HASH) & 0xFFFFFFFF) >> _COPIES_SHIFT) % (meta >> _COPIES_SHIFT)
    return table[EXPERTS + (meta & 0xFFFF) + copy].to(torch.int32)


class Layer:
    def __init__(self, slots, group, wire_bucket=None, two_epilogue_bucket=None):
        assign = _assignments(slots)
        local = slots // WORLD
        ex = [_expert(e) for e in assign[RANK * local : (RANK + 1) * local]]
        t = lambda key: torch.stack([x[key] for x in ex]).to(DEV)  # noqa: E731
        f = lambda key: torch.tensor([x[key] for x in ex], dtype=torch.float32, device=DEV)  # noqa: E731
        pack = M["pack"]
        self.scalars = pack.megamoe_expert_scalars(
            torch.tensor(0.0017, device=DEV), f("isc2"), f("ws1"), f("ws3"), f("ws2")
        )
        self.fc1, self.fc1_sf, self.fc2, self.fc2_sf = pack.megamoe_pack_experts(
            t("w1"),
            t("s1"),
            t("w3"),
            t("s3"),
            t("w2"),
            t("s2"),
            w3_scale_fold=self.scalars["w3_scale_fold"],
            w1_scale_fold=self.scalars["w1_scale_fold"],
        )
        self.table = M["slots"].megamoe_slot_table(assign, EXPERTS, RANK, DEV)
        SLOTS_OF[id(self)] = slots
        self.buckets = sorted(set(M["ws"].megamoe_token_buckets(MAX_T, 107)) | {CAP_RUNG})
        self.wire_bucket = wire_bucket
        self.two_epilogue_bucket = two_epilogue_bucket
        self.regions, self.idx = {}, {}
        # A wire (two-epilogue-warpgroup) layer launches at that bucket only, as the target binds it there.
        only = wire_bucket or two_epilogue_bucket
        for b in self.buckets if only is None else [only]:
            wire = b == wire_bucket
            shared_bytes, _ = M["ws"].megamoe_shared_workspace_bytes(
                world_size=WORLD,
                num_topk=TOP_K,
                num_experts_per_rank=local,
                hidden_size=HIDDEN,
                intermediate_size=INTER,
                max_tokens_per_rank=b,
                gate_up_clamp=CLAMP,
                fc2_wire_nvfp4=wire,
            )
            self.regions[b] = M["ws"].megamoe_symm_regions(
                process_group=group,
                world_size=WORLD,
                rank=RANK,
                hidden_size=HIDDEN,
                max_tokens_per_rank=b,
                num_topk=TOP_K,
                combine_format="bf16",
                shared_workspace_bytes=shared_bytes,
            )
            self.idx[b] = M["ws"].megamoe_topk_idx_buffer(b, TOP_K, DEV)
        codes = M["codes"]
        fc1 = codes.encode(codes.unblock_scales(self.fc1_sf, 2 * INTER, HIDDEN // 16))
        fc2 = codes.encode(codes.unblock_scales(self.fc2_sf, HIDDEN, INTER // 16))
        assert fc1 is not None and fc2 is not None, "the matrix weights' scales encode"
        self.codes = dict(fc1_scale_codes=fc1[0].contiguous(), fc2_scale_codes=fc2[0].contiguous())
        self.code_alphas = (
            codes.fold_base(self.scalars["fc1_alpha"], fc1[1]).contiguous(),
            codes.fold_base(self.scalars["fc2_alpha"], fc2[1]).contiguous(),
        )

    def stage(self, bucket, act, sf, ids, w, poison):
        n = act.shape[0]
        r = self.regions[bucket]
        slots = (
            _slots(self.table, ids) if n else torch.empty((0, TOP_K), dtype=torch.int32, device=DEV)
        )
        M["stage"].megamoe_stage_inputs(
            slots, w, self.idx[bucket], r.topk_weights, act, sf, r.activation, r.activation_sf
        )
        if n < bucket:
            r.activation[n:].fill_(0xFF if poison else 0)
            r.activation_sf[n:].fill_(0x7F if poison else 0)

    def run(self, bucket, n, codes=False, polled=False):
        r = self.regions[bucket]
        alphas = (
            self.code_alphas if codes else (self.scalars["fc1_alpha"], self.scalars["fc2_alpha"])
        )
        extra = dict(self.codes) if codes else {}
        out = M["op"].cute_dsl_megamoe_nvfp4(
            r.activation,
            r.activation_sf,
            self.idx[bucket],
            r.topk_weights,
            self.fc1,
            self.fc1_sf,
            self.fc2,
            self.fc2_sf,
            alphas[0],
            alphas[1],
            self.scalars["fc1_norm_const"],
            r.shared_workspace,
            r.peer_offsets,
            world_size=WORLD,
            local_rank=RANK,
            max_tokens_per_rank=bucket,
            num_tokens=n,
            gate_up_clamp=CLAMP,
            fc2_wire_nvfp4=bucket == self.wire_bucket,
            topk_reduce=not polled,
            epilogue_warpgroups=2 if bucket == self.two_epilogue_bucket else 1,
            **extra,
        )
        if not polled:
            return out
        cells, _ = M["custom"].megamoe_unreduced_views(r.shared_workspace)
        return M["polled"].MegaMoePolledRows(
            cells[:n], self.idx[bucket][:n], SLOTS_OF[id(self)], out
        )


def _inputs(case, n):
    gen = torch.Generator().manual_seed(1000003 * (case + 1) + 7919 * RANK)
    act, sf = _nvfp4(gen, n, HIDDEN, False)
    logits = torch.randn(n, EXPERTS, generator=gen)
    logits[:, [r * PER_RANK for r in range(WORLD)]] += 2.0
    w, ids = torch.topk(logits, TOP_K, dim=-1)
    w = torch.softmax(w, dim=-1) * 1.5
    return (
        act.to(DEV),
        sf.view(torch.uint8).view(n, HIDDEN // 16).to(DEV),
        ids.to(torch.int32).to(DEV),
        w.float().contiguous().to(DEV),
    )


def _eq(a, b):
    return bool(torch.equal(a.view(torch.int16), b.view(torch.int16)))


def _tensors(x):
    if isinstance(x, torch.Tensor):
        return [x]
    return [t for item in x for t in _tensors(item)]


def _boundary_inputs(case, n):
    """The attention-entry boundary's other operands: residual copies, post / comb / pre mixes, norm weight, shared."""
    gen = torch.Generator().manual_seed(2000003 * (case + 1) + 104729 * RANK)
    residual = torch.randn(n, 4, HIDDEN, generator=gen).to(torch.bfloat16)
    post = 2.0 * torch.rand(n, 4, generator=gen)
    comb = torch.softmax(torch.randn(n, 4, 4, generator=gen), dim=-1)
    pre = torch.softmax(torch.randn(n, 4, generator=gen), dim=-1)
    norm = (1.0 + 0.1 * torch.randn(HIDDEN, generator=gen)).to(torch.bfloat16)
    shared = torch.randn(n, HIDDEN, generator=gen).to(torch.bfloat16)
    return [t.to(DEV).contiguous() for t in (residual, post, comb, pre, norm, shared)]


def _reduce_consumer(layer, bucket, n, operands, sync):
    """The launch (scale codes), then the split attention-entry boundary over its (routed, shared) pair."""
    routed = layer.run(bucket, n, codes=True)
    if sync:
        torch.cuda.synchronize()
    if not n:
        return []
    residual, post, comb, pre, norm, shared = operands
    boundary = M["boundary"]
    pair = boundary.shared_add_pair(routed, shared)
    return _tensors(
        boundary.hc_post_collapse_norm(pair, residual, post, comb, pre, norm, 1e-6, mxfp8=True)
    )


def _launch(layer, bucket, inputs, poison=True, codes=False):
    layer.stage(bucket, *inputs, poison)
    out = layer.run(bucket, inputs[0].shape[0], codes).clone()
    torch.cuda.synchronize()
    return out


def _prime_case(layers, case, rows, comm):
    n = rows[RANK]
    plain = layers["plain"]
    bucket = M["ws"].megamoe_pick_bucket(plain.buckets, max(rows))
    inputs = _inputs(case, n)
    for layer, codes in ((plain, False), (plain, True), (layers["repl"], False)):
        _launch(layer, bucket, inputs, codes=codes)
    plain.stage(bucket, *inputs, True)
    rows_left = plain.run(bucket, n, polled=n > 0)
    torch.cuda.synchronize()
    comm.Barrier()  # the peers' combine stores land before the polled plane is reduced (and cleared)
    if n:
        rows_left.finalize()
        torch.cuda.synchronize()
    if bucket == 1024:
        _launch(layers["wire"], bucket, inputs)
        for codes in (False, True):
            _launch(layers["two_epilogue"], bucket, inputs, codes=codes)
    comm.Barrier()


def _check_case(layers, case, name, rows, comm, failures):
    n = rows[RANK]
    plain, repl = layers["plain"], layers["repl"]
    bucket = M["ws"].megamoe_pick_bucket(plain.buckets, max(rows))
    inputs = _inputs(case, n)
    _arm(f"{name} eager")
    out = _launch(plain, bucket, inputs)
    checks = {
        "repeat": _eq(out, _launch(plain, bucket, inputs)),
        "unpoisoned": _eq(out, _launch(plain, bucket, inputs, poison=False)),
        "codes": _eq(out, _launch(plain, bucket, inputs, codes=True)),
        "replicated": _eq(out, _launch(repl, bucket, inputs)),
        "finite": bool(torch.isfinite(out.float()).all()),
    }
    # The launch without its reduce, reduced by the polled-reduce op: its own reduce and the op's reference, bit
    # for bit. The launch is collective: an idle rank (0 rows) makes the plain launch.
    plain.stage(bucket, *inputs, True)
    rows_left = plain.run(bucket, n, polled=n > 0)
    torch.cuda.synchronize()
    comm.Barrier()  # every peer's combine stores have landed before the plain-torch reference reads the plane
    if n:
        reference = M["polled"].megamoe_polled_reduce.reference(
            rows_left.cells.clone(), rows_left.topk_ids, rows_left.num_experts
        )
        reduced = rows_left.finalize().clone()
        torch.cuda.synchronize()
        checks["polled"] = _eq(out, reduced) and _eq(reduced, reference)
    comm.Barrier()
    if bucket == 1024:
        _arm(f"{name} wire")
        wired = _launch(layers["wire"], bucket, inputs)
        again = _launch(layers["wire"], bucket, inputs)
        rel = (
            float((wired.float() - out.float()).norm() / out.float().norm().clamp_min(1e-30))
            if n
            else 0.0
        )
        checks["wire_repeat"] = _eq(wired, again)
        checks["wire_rms"] = rel <= WIRE_REL_RMS and bool(torch.isfinite(wired.float()).all())
        _say(f"{name}: NVFP4 wire relative RMS {rel:.4f} on rank 0")
        comm.Barrier()
        _arm(f"{name} two epilogue warpgroups")
        two = layers["two_epilogue"]
        checks["two_epilogue"] = _eq(out, _launch(two, bucket, inputs, codes=True))
        checks["two_epilogue_repeat"] = _eq(out, _launch(two, bucket, inputs, codes=True))
        checks["two_epilogue_plain_scales"] = _eq(out, _launch(two, bucket, inputs))
        comm.Barrier()
    captures = [("graph", plain, False)]
    if bucket == 1024:
        captures.append(("two_epilogue_graph", layers["two_epilogue"], True))
    for key, layer, codes in captures:
        _arm(f"{name} {key}")
        layer.stage(bucket, *inputs, True)
        graph, stream = torch.cuda.CUDAGraph(), torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream), torch.cuda.graph(graph, stream=stream):
            captured = layer.run(bucket, n, codes)
        torch.cuda.current_stream().wait_stream(stream)
        comm.Barrier()
        layer.stage(bucket, *inputs, True)
        graph.replay()
        torch.cuda.synchronize()
        checks[key] = _eq(out, captured)
        comm.Barrier()
    if bucket == 1024:
        _arm(f"{name} reduce consumer")
        two = layers["two_epilogue"]
        operands = _boundary_inputs(case, n)
        two.stage(bucket, *inputs, True)
        want = [t.clone() for t in _reduce_consumer(two, bucket, n, operands, sync=True)]
        torch.cuda.synchronize()
        comm.Barrier()
        two.stage(bucket, *inputs, True)
        graph, stream = torch.cuda.CUDAGraph(), torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream), torch.cuda.graph(graph, stream=stream):
            got = _reduce_consumer(two, bucket, n, operands, sync=False)
        torch.cuda.current_stream().wait_stream(stream)
        comm.Barrier()
        two.stage(bucket, *inputs, True)
        graph.replay()
        torch.cuda.synchronize()
        checks["reduce_consumer_graph"] = len(want) == len(got) and all(
            torch.equal(a.view(torch.uint8), b.view(torch.uint8)) for a, b in zip(want, got)
        )
        comm.Barrier()
    _WATCH["until"] = None
    bad = [k for k, v in checks.items() if not v]
    if bad:
        failures.append(f"{name} bucket {bucket} rank {RANK}: {bad}")
    print(
        f"[rank {RANK}] {name} bucket {bucket} rows {rows}: {'OK' if not bad else 'FAIL ' + str(bad)}",
        flush=True,
    )


def _run_one_rank():
    global RANK
    import importlib

    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    RANK = comm.Get_rank()
    assert comm.Get_size() == WORLD
    torch.cuda.set_device(RANK)
    threading.Thread(target=_watchdog, daemon=True).start()
    for key, mod in (
        ("op", "cute_dsl_megamoe_nvfp4"),
        ("ws", "megamoe_workspace"),
        ("stage", "megamoe_stage_inputs"),
        ("pack", "megamoe_pack_experts"),
        ("slots", "megamoe_expert_slots"),
        ("codes", "megamoe_scale_codes"),
        ("polled", "megamoe_polled_reduce"),
    ):
        M[key] = importlib.import_module(f"{_FAMILY}.ops.moe.{mod}")
    M["boundary"] = importlib.import_module(f"{_FAMILY}.ops.residual.hc_post_collapse_norm")
    from tensorrt_llm._torch.moe.custom_ops import cute_dsl_megamoe_custom_op as custom
    from tensorrt_llm.mapping import Mapping

    M["custom"] = custom

    # Test-side alias: the EP4 keys of this shape take the EP16 rows (the per-rank shape is DEP16's).
    lookup = custom._sm107_genphase_shape_tactic

    def aliased(key):
        if key[0] == 107 and key[1] == WORLD and (key[4], key[5], key[2]) == (HIDDEN, INTER, TOP_K):
            key = (key[0], 16) + tuple(key[2:])
        return lookup(key)

    custom._sm107_genphase_shape_tactic = aliased
    mapping = Mapping(
        world_size=WORLD,
        rank=RANK,
        gpus_per_node=WORLD,
        tp_size=WORLD,
        moe_ep_size=WORLD,
        enable_attention_dp=True,
    )
    _arm("build", 1320)
    group = M["ws"].megamoe_ep_process_group(mapping)
    # The wire and two-epilogue-warpgroup layers get their own symmetric buffers: a captured side cannot re-fence.
    import torch.distributed as dist

    # collective: every rank, same order
    wire_group = dist.new_group(list(range(WORLD)))
    two_epilogue_group = dist.new_group(list(range(WORLD)))
    layers = {
        "plain": Layer(EXPERTS, group),
        "repl": Layer(EXPERTS + WORLD, group),
        "wire": Layer(EXPERTS, wire_group, wire_bucket=1024),
        "two_epilogue": Layer(EXPERTS, two_epilogue_group, two_epilogue_bucket=1024),
    }
    sides = [x.regions[b].shared_workspace.data_ptr() for x in layers.values() for b in x.regions]
    assert len(sides) == len(set(sides)), (
        "every (layer, bucket) launches over its own shared workspace"
    )
    empty = (
        torch.empty((0, HIDDEN // 2), dtype=torch.uint8, device=DEV),
        torch.empty((0, HIDDEN // 16), dtype=torch.uint8, device=DEV),
        torch.empty((0, TOP_K), dtype=torch.int32, device=DEV),
        torch.empty((0, TOP_K), device=DEV),
    )
    # Every kernel the cases launch runs once eagerly before any capture: a captured pairing of workspaces refuses a
    # later first eager launch.
    primes = [
        (layers["plain"], b, codes) for b in layers["plain"].buckets for codes in (False, True)
    ]
    primes += [(layers["repl"], b, False) for b in layers["repl"].buckets] + [
        (layers["wire"], 1024, False)
    ]
    primes += [(layers["two_epilogue"], 1024, codes) for codes in (False, True)]
    for layer, b, codes in primes:
        layer.stage(b, *empty, False)
        layer.run(b, 0, codes)
    torch.cuda.synchronize()
    comm.Barrier()
    _WATCH["until"] = None
    failures = []
    cases = [(f"skew{r}", [r, r // 3, 0, 1]) for r in SKEWED] + [
        (f"bal{r}", [r] * WORLD) for r in BALANCED
    ]
    cases.append(("idle", [0] * WORLD))
    # Each case's eager launches also run once before the first capture: a launch's barrier-reset fence pairing is
    # fixed only by its real rows, and a pairing first used after a capture of its shared workspace cannot re-fence.
    _arm("prime", 600)
    for i, (name, rows) in enumerate(cases):
        _prime_case(layers, i, rows, comm)
    _WATCH["until"] = None
    for i, (name, rows) in enumerate(cases):
        _check_case(layers, i, name, rows, comm, failures)
    torch.cuda.synchronize()
    total = comm.allgather(failures)
    if RANK == 0:
        flat = [f for per in total for f in per]
        print(
            "\n".join(flat)
            if flat
            else f"[genphase-matrix] {len(cases)} cases passed on {WORLD} ranks",
            flush=True,
        )
    return 0 if not any(total) else 1


def _spawn_ranks():
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    assert len([d for d in visible.split(",") if d.strip()]) == WORLD, (
        "set CUDA_VISIBLE_DEVICES to four devices"
    )
    cmd = [
        "mpirun",
        "--oversubscribe",
        "--allow-run-as-root",
        "-n",
        str(WORLD),
        sys.executable,
        str(Path(__file__).resolve()),
        _WORKER_FLAG,
    ]
    print(f"[launcher] {' '.join(cmd)}", flush=True)
    process = subprocess.Popen(cmd, start_new_session=True)
    try:
        code = process.wait(timeout=DEADLINE_S)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()
        raise AssertionError(
            f"the {WORLD}-rank run did not finish in {DEADLINE_S}s (wedged)"
        ) from None
    assert code == 0, f"the {WORLD}-rank run exited {code}"


if __name__ == "__main__":
    assert torch.cuda.is_available(), "the MegaMoE kernel requires CUDA devices"
    if _WORKER_FLAG in sys.argv:
        sys.exit(_run_one_rank())
    _spawn_ranks()
    print("OK")

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Certify a boundary collective (`ops/comm/m3_boundary_allreduce_norm` and the ModelCore entries built on it): every
cell certified at this run's world size, on both sides of the multicast / built-in boundary, against the entry's
`reference` (every rank's partial summed in fp32 in rank order, the residual added, RMSNorm in fp32), inside
`validating`; `is_valid` refuses a strided norm weight; `build` refuses a plan wider than the workspace.

The entry is ``M3_BOUNDARY_ENTRY`` (``<module>:<instance>``), by default the family's sm_103 entry; the family test
(``test_modeling_v2_m3_boundary_allreduce_norm.py``) names every entry in turn: the family's
``ops/comm/m3_boundary_allreduce_norm`` (sm_103), the M3 sm_107 tp2 and tp8 ``ops/comm/m3_boundary_allreduce_norm``,
the M3.1 tp2 ``ops/comm/m31_boundary_allreduce_norm``, tp4 ``ops/comm/m31_tp4_boundary_allreduce_norm`` and tp8
``ops/comm/m3_boundary_allreduce_norm``. Each rank builds the multicast
workspaces (8 / 16 / 48 tokens) the ModelCore builds at load with the entry's own multicast adapter (the
``m3_mc_allreduce`` module the entry calls), over the torch.distributed group (the non-MPI path of
``_make_mnnvl_mcast_buffer``), the built-in ``AllReduce`` at the AUTO strategy and, for cells with ``mnnvl_rows``, at
the MNNVL strategy, as the ModelCore does. Every rank regenerates every rank's inputs from one seed.

A cell's spec names the plan (``mc_rows``, ``mc_folded_rows``, ``mnnvl_rows``, ``cluster_rows``) and the call's
options: ``x2`` (a second addend), ``quant`` (the multicast path also publishes the normed rows' MXFP8 copy to
``kernels/m3_prequant.SLOT``: checked against the MXFP8 recipe applied to the op's own normed rows, the scales exactly
and the codes within one E4M3 code),
``prepushed`` (the rank's rows are first stored into the bucket's exchange set A through the multicast mapping at the
call parity, as a producing kernel does), ``declined`` (no workspace: the multicast kernel declines, the plan's miss
policy is told once per call and the built-in all-reduce answers).

Bands (the built-in all-reduce entry's, `_m3_allreduce_op_matrix.py`): the updated residual within 2.5 bf16 ulps at
its operands' magnitude (a kernel may round the cross-rank sum before the residual add: half an ulp, plus half an
output ulp for each of the two final roundings), the normed rows within 2 ulps of the norm of the op's own residual.

One node, spawned from one process:

    CUDA_VISIBLE_DEVICES=0,1,2,3 python _m3_boundary_allreduce_norm_op_matrix.py

World 8 spans two trays and runs as one srun task per rank, like `comm/_mnnvl_allreduce_op_matrix.py`:

    MASTER_ADDR=<first node> MASTER_PORT=<port> python _m3_boundary_allreduce_norm_op_matrix.py --srun

under ``srun --ntasks=8 --ntasks-per-node=4 --kill-on-bad-exit=1``.
"""

import importlib
import importlib.util
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Optional

import torch
import torch.distributed as dist

assert torch.cuda.is_available(), "the boundary collective requires CUDA devices"

_WORKER_FLAG = "--rank-worker"
DEADLINE_S = 900
GPUS_PER_NODE = 4
"""A GB300 or VR200 tray. The mapping needs it to see a world-8 group span two nodes."""
DEFAULT_ENTRY = (
    "tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.comm.m3_boundary_allreduce_norm"
    ":m3_boundary_allreduce_norm_sm103"
)
HIDDEN = 6144
EPS = 1e-6
SEEDS = 2
CLUSTER = 8  # the 8-CTA cluster whose call flags a producer's push reads
MNNVL_MAX_ROWS = 8192  # the MNNVL workspace's rows: every cell's mnnvl_rows fits

RANK = 0
WORLD = 1
# Bound inside the rank body.
entry: Any = None  # the entry's module
op: Any = None  # its instance: __call__, reference, is_valid, CELLS, build
validating: Any = None
WORKSPACE: Any = None  # the McBuckets every plan points at
ALLREDUCE: Any = None
MNNVL: Any = None  # the MNNVL-strategy AllReduce (cells with mnnvl_rows)
SLOT: Any = (
    None  # kernels/m3_prequant.SLOT, where a multicast call with quant publishes its MXFP8 copy
)


# ---------------------------------------------------------------- inputs (every rank builds every rank's rows)


def _inputs(seed: int, m: int, with_x2: bool):
    g = torch.Generator(device="cuda").manual_seed(seed)
    xs = [(torch.randn(m, HIDDEN, generator=g, device="cuda")).bfloat16() for _ in range(WORLD)]
    x2s = None
    if with_x2:
        x2s = [
            (torch.randn(m, HIDDEN, generator=g, device="cuda") * 0.5).bfloat16()
            for _ in range(WORLD)
        ]
    residual = (torch.randn(m, HIDDEN, generator=g, device="cuda") * 4.0).bfloat16()
    norm_w = (1.0 + 0.25 * torch.randn(HIDDEN, generator=g, device="cuda")).bfloat16()
    return xs, x2s, residual, norm_w


def _ulp_at(v: torch.Tensor) -> torch.Tensor:
    """BF16's ulp at |v| (fp64): 2^(e - 8) for |v| in [2^(e-1), 2^e), floored at the smallest normal's."""
    _, e = torch.frexp(v.abs().double())
    return torch.ldexp(torch.ones_like(v, dtype=torch.float64), torch.clamp(e - 8, min=-133))


def _ulps(out: torch.Tensor, ref: torch.Tensor) -> float:
    o, r = out.double(), ref.double()
    return ((o - r).abs() / _ulp_at(torch.maximum(o.abs(), r.abs()))).max().item()


def _ulps_at(out: torch.Tensor, ref: torch.Tensor, scale: torch.Tensor) -> float:
    return ((out.double() - ref.double()).abs() / _ulp_at(scale.abs())).max().item()


def _plan(spec, on_decline=None):
    if spec.get("declined"):
        # No workspace: every multicast call declines. Built directly: ``build`` refuses multicast rows without one.
        from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.comm.m3_boundary_allreduce_norm import (
            BoundaryPlan,
        )

        return BoundaryPlan(
            mc_rows=spec["mc_rows"],
            mc_folded_rows=spec["mc_folded_rows"],
            workspace=None,
            allreduce=ALLREDUCE,
            eps=EPS,
            traced_builtin=False,
            on_decline=on_decline,
        )
    mnnvl_rows = spec.get("mnnvl_rows", 0)
    return op.build(
        mc_rows=spec["mc_rows"],
        mc_folded_rows=spec["mc_folded_rows"],
        workspace=WORKSPACE,
        allreduce=ALLREDUCE,
        eps=EPS,
        mnnvl_allreduce=MNNVL if mnnvl_rows else None,
        mnnvl_rows=mnnvl_rows,
        cluster_rows=spec.get("cluster_rows", 0),
        on_decline=on_decline,
    )


def _push(ws, rows: torch.Tensor, exchange_set: int) -> None:
    """Store this rank's rows into every rank's exchange, as a producer kernel does before a prepushed call.

    Slot of (token t, cluster CTA c): set * 2 * half + parity(t, c) * half + (t * world + rank) * H / 2 + c * H / 16
    words, parity read from the CTA's flag; -0.0 halves are stored as +0.0 (0x80000000 is the empty word).
    """
    m = rows.shape[0]
    torch.cuda.synchronize()
    parity = (ws.flags_for(CLUSTER).view(ws.max_tokens, CLUSTER)[:m] & 1).long()
    half = ws.max_tokens * WORLD * (HIDDEN // 2)
    chunk = HIDDEN // 2 // CLUSTER
    h16 = rows.contiguous().view(torch.int16)
    h16 = torch.where(h16 == -32768, torch.zeros_like(h16), h16)
    words = h16.view(torch.int32).view(m, CLUSTER, chunk)
    t = torch.arange(m, device="cuda").view(m, 1, 1)
    c = torch.arange(CLUSTER, device="cuda").view(1, CLUSTER, 1)
    w = torch.arange(chunk, device="cuda").view(1, 1, chunk)
    index = (
        exchange_set * 2 * half
        + parity.view(m, CLUSTER, 1) * half
        + (t * WORLD + RANK) * (HIDDEN // 2)
        + c * chunk
        + w
    )
    ws.mc[index.reshape(-1)] = words.reshape(-1)
    torch.cuda.synchronize()
    dist.barrier()


def _assert_bitwise(out: torch.Tensor, ref: torch.Tensor, where: str) -> None:
    assert out.dtype == ref.dtype and out.shape == ref.shape, (where, out.dtype, ref.dtype)
    a, b = out.contiguous().view(torch.uint8), ref.contiguous().view(torch.uint8)
    bad = (a != b).sum().item()
    assert bad == 0, f"{where}: {bad} of {a.numel()} bytes differ"


# ---------------------------------------------------------------- checks


def check_certified_cells() -> None:
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.comm.m3_boundary_allreduce_norm import (
        takes_multicast,
    )
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.comm.reference import (
        mxfp8_rows,
        sf_written,
    )

    cells = [c for c in op.CELLS if c.spec["world"] == WORLD]
    assert cells, f"no cell of {type(op).__name__} is certified at world size {WORLD}"
    for i, cell in enumerate(cells):
        spec = cell.spec
        m, with_x2 = spec["m"], bool(spec.get("x2", False))
        quant, prepushed = bool(spec.get("quant", False)), int(spec.get("prepushed", 0))
        options = {}
        if quant:
            options["quant"] = True
        if prepushed:
            options["prepushed"] = prepushed
        declines = []
        plan = _plan(spec, on_decline=lambda rows, reason: declines.append((rows, reason)))
        multicast = not spec.get("declined") and (prepushed or takes_multicast(m, with_x2, plan))
        for s in range(SEEDS):
            xs, x2s, residual, norm_w = _inputs(1000 + 37 * i + s, m, with_x2)
            ref = op.reference(xs, x2s, residual, norm_w, plan, False)
            # The built-in path adds x2 into x and may write the updated residual into its residual operand.
            x = xs[RANK].clone()
            x2 = None if x2s is None else x2s[RANK].clone()
            SLOT.clear()
            declines.clear()
            if prepushed:
                # The producer's store into exchange set A, before the call that reduces it.
                _push(WORKSPACE.for_tokens(m), xs[RANK], 0)
            with validating(op):
                out = op(x, x2, residual.clone(), norm_w, plan, False, **options)
            torch.cuda.synchronize()
            normed, updated = out[0], out[1]
            if spec.get("declined"):
                assert len(declines) == 1, f"{cell.why}: the miss policy was told {declines}"
            else:
                assert not declines, f"{cell.why}: the multicast kernel declined: {declines}"
            if quant and multicast:
                pre = SLOT.take(normed)
                assert pre is not None, f"{cell.why}: no MXFP8 copy published for the normed rows"
                own_q, own_sf = mxfp8_rows(normed)
                written = sf_written(m, HIDDEN // 32, normed.device)
                # Tolerance: the UE8M0 scales exact (each is the power of two at or above the exact amax of a block
                # of the op's own normed rows over 448: the same max of the same values on both sides); the E4M3
                # codes within one code (2**-3 relative, or the subnormal step 2**-9): under that exact scale each
                # code is one rounding of the block value, which the kernel may take from its fp32 normed value
                # where the recipe takes the BF16-rounded row (half a BF16 ulp apart: one E4M3 code at most).
                _assert_bitwise(pre[1][written], own_sf[written], f"{cell.why}: UE8M0 scales")
                gq = pre[0].view(torch.float8_e4m3fn).float()
                wq = own_q.view(torch.float8_e4m3fn).float()
                far = int(((gq - wq).abs() > wq.abs() * 2.0**-3 + 2.0**-9).sum().item())
                assert far == 0, f"{cell.why}: {far} e4m3 codes more than one code from the recipe"
            total = torch.zeros_like(xs[0], dtype=torch.float64)
            for r in range(WORLD):
                total = (
                    total
                    + (
                        xs[r] if x2s is None else (xs[r].float() + x2s[r].float()).bfloat16()
                    ).double()
                )
            # Tolerance: the bands of the module docstring (derived there): the updated residual within 2.5 bf16
            # ulps at its operands' magnitude, the normed rows within 2 ulps of the norm of the op's own residual.
            scale = torch.maximum(total.abs(), residual.double().abs())
            err = _ulps_at(updated, ref[1], scale)
            assert err <= 2.5, f"{cell.why}: updated residual {err:.3f} ulps from the reference"
            h = updated.double()
            own = h * torch.rsqrt(h.square().mean(-1, keepdim=True) + EPS) * norm_w.double()
            err_n = _ulps(normed, own)
            assert err_n <= 2.0, (
                f"{cell.why}: normed {err_n:.3f} ulps from the norm of its own residual"
            )
            dist.barrier()
        if RANK == 0:
            print(f"[cell] {cell.why}: passed", flush=True)


def check_guard_refuses_strided_norm_weight() -> None:
    """A strided norm weight is read as packed memory by both kernels: silently wrong. The guard raises before the
    kernel on every rank alike, so no rank is left polling."""
    spec = [c for c in op.CELLS if c.spec["world"] == WORLD][0].spec
    plan = _plan(spec)
    xs, x2s, residual, norm_w = _inputs(5000, spec["m"], bool(spec.get("x2", False)))
    strided = torch.empty(2 * HIDDEN, dtype=torch.bfloat16, device="cuda")[::2]
    strided.copy_(norm_w)
    try:
        with validating(op):
            op(
                xs[RANK].clone(),
                None if x2s is None else x2s[RANK].clone(),
                residual,
                strided,
                plan,
                False,
            )
    except AssertionError as exc:
        assert "contiguous" in str(exc), exc
    else:
        raise AssertionError("the guard admitted a strided norm weight")
    dist.barrier()


def check_build_refuses_a_plan_past_the_workspace() -> None:
    widest = max(ws.max_tokens for ws in WORKSPACE.workspaces)
    try:
        op.build(
            mc_rows=widest + 1,
            mc_folded_rows=widest,
            workspace=WORKSPACE,
            allreduce=ALLREDUCE,
            eps=EPS,
        )
    except ValueError as exc:
        assert "workspace" in str(exc), exc
    else:
        raise AssertionError("build admitted more multicast rows than the workspace holds")


CHECKS = (
    check_certified_cells,
    check_guard_refuses_strided_norm_weight,
    check_build_refuses_a_plan_past_the_workspace,
)


# ---------------------------------------------------------------- rank setup


def _cluster_info(device: int) -> None:
    """``TorchDist`` (the communicator under ``TLLM_DISABLE_MPI``) asks Ray for each rank's node and GPU to build its
    node-local group. These ranks run without Ray: gather (host, device) over the process group."""
    from tensorrt_llm._torch.distributed.communicator import TorchDist

    info = [None] * dist.get_world_size()
    dist.all_gather_object(info, (socket.gethostname(), device))

    def cluster_info(self):
        if self.cluster_info is None:
            self.cluster_info = list(info)
        return self.cluster_info

    TorchDist._get_cluster_info = cluster_info


def _workspaces(mapping, adapter):
    """One multicast workspace per bucket, as ``get_workspace`` builds them at load (with the entry's own adapter),
    over the torch.distributed group."""
    from tensorrt_llm._torch.distributed.ops import _make_mnnvl_mcast_buffer

    group = dist.group.WORLD
    built = []
    for maxt in adapter.BUCKETS:
        words = 4 * maxt * WORLD * (HIDDEN // 2)
        handle = _make_mnnvl_mcast_buffer(group, words * 4, mapping, mapping.is_multi_node())
        uc = handle.get_uc_buffer(RANK, (words,), torch.int32, 0)
        mc = handle.get_mc_buffer((words,), torch.int32, 0)
        uc.fill_(adapter.EMPTY_WORD)
        torch.cuda.synchronize()
        dist.barrier()
        ws = adapter.McAllReduceWorkspace(
            uc=uc,
            mc=mc,
            flags={},
            rank=RANK,
            world_size=WORLD,
            hidden=HIDDEN,
            handle=handle,
            comm=group,
            max_tokens=maxt,
        )
        ws.flags_for(CLUSTER)
        built.append(ws)
    return adapter.McBuckets(built)


def _mnnvl(mapping):
    """The MNNVL-strategy ``AllReduce`` with its workspace sized for ``MNNVL_MAX_ROWS`` rows, as the M3.1 tp4
    ModelCore builds it at construction (the AUTO module tries MNNVL first and shares the workspace)."""
    from tensorrt_llm._torch.distributed import AllReduce
    from tensorrt_llm._torch.distributed.ops import (
        MNNVLAllReduce,
        get_or_scale_allreduce_mnnvl_workspace,
    )
    from tensorrt_llm.functional import AllReduceStrategy

    mnnvl = AllReduce(mapping=mapping, strategy=AllReduceStrategy.MNNVL, dtype=torch.bfloat16)
    if mnnvl.mnnvl_allreduce is not None:
        get_or_scale_allreduce_mnnvl_workspace(
            mapping,
            torch.bfloat16,
            buffer_size_bytes=MNNVLAllReduce.get_required_workspace_size(
                MNNVL_MAX_ROWS, HIDDEN, WORLD, torch.bfloat16
            ),
        )
    return mnnvl


def _run_one_rank(device: int) -> int:
    global RANK, WORLD, entry, op, validating, WORKSPACE, ALLREDUCE, MNNVL, SLOT
    os.environ.setdefault("TLLM_DISABLE_MPI", "1")
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(device)
    dist.init_process_group(
        "cuda:nccl,cpu:gloo", init_method="env://", device_id=torch.device("cuda", device)
    )
    RANK, WORLD = rank, world

    from tensorrt_llm._torch.distributed import AllReduce
    from tensorrt_llm.functional import AllReduceStrategy
    from tensorrt_llm.mapping import Mapping

    module_name, instance = os.environ.get("M3_BOUNDARY_ENTRY", DEFAULT_ENTRY).split(":")
    entry = importlib.import_module(module_name)
    op = getattr(entry, instance)
    mapping = Mapping(world_size=world, rank=rank, gpus_per_node=GPUS_PER_NODE, tp_size=world)
    _cluster_info(device)
    WORKSPACE = _workspaces(mapping, entry.m3_mc_allreduce)
    ALLREDUCE = AllReduce(mapping=mapping, strategy=AllReduceStrategy.AUTO, dtype=torch.bfloat16)
    if any(c.spec.get("mnnvl_rows") for c in op.CELLS if c.spec["world"] == world):
        MNNVL = _mnnvl(mapping)
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.kernels.m3_prequant import SLOT as _slot

    SLOT = _slot

    # tests/unittest/_torch/modeling_v2, where _validating.py lives.
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
    from _validating import validating as _validating_cm

    validating = _validating_cm
    if RANK == 0:
        print(f"[entry] {module_name}:{instance} at world {WORLD}", flush=True)
    for check in CHECKS:
        try:
            check()
        except BaseException:
            import traceback

            print(f"[rank {RANK}] FAILED {check.__name__}", flush=True)
            traceback.print_exc()
            sys.stdout.flush()
            sys.stderr.flush()
            # A rank that leaves early wedges its peers' polls; the launcher (or srun) kills them on this exit.
            os._exit(13)
        print(f"[rank {RANK}] {check.__name__} passed", flush=True)
    dist.barrier()
    torch.cuda.synchronize()
    sys.stdout.flush()
    os._exit(0)


def _spawn_ranks() -> None:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    assert visible, "set CUDA_VISIBLE_DEVICES to the devices this run owns"
    world_size = len([d for d in visible.split(",") if d.strip()])
    # The launcher hosts the rendezvous store, so the port stays bound until
    # the ranks are reaped. TORCHELASTIC_USE_AGENT_STORE makes every rank,
    # rank 0 included, join it as a client (the switch torchrun sets).
    store = dist.TCPStore("127.0.0.1", 0, is_master=True, wait_for_workers=False)
    port = store.port
    env = dict(os.environ, MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), WORLD_SIZE=str(world_size),
               TLLM_DISABLE_MPI="1", TORCHELASTIC_USE_AGENT_STORE="True")  # fmt: skip
    # Drop a launching srun step's PMIx / MPI namespace: children registered in it get the whole step killed when
    # the first one exits hard. These ranks rendezvous through torch.distributed's env://.
    env = {k: v for k, v in env.items() if not k.startswith(("PMIX_", "PMI_", "OMPI_", "SLURM_"))}
    children = []

    def _kill_all() -> None:
        for p in children:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        for p in children:
            p.wait()

    failure: Optional[str] = None
    finished = False
    try:
        for r in range(world_size):
            children.append(
                subprocess.Popen(
                    [sys.executable, str(Path(__file__).resolve()), _WORKER_FLAG],
                    env=dict(env, RANK=str(r), LOCAL_RANK=str(r)),
                    start_new_session=True,
                )  # fmt: skip
            )
        deadline = time.monotonic() + DEADLINE_S
        live = set(range(world_size))
        while live and failure is None:
            if time.monotonic() > deadline:
                failure = f"did not finish in {DEADLINE_S}s (wedged)"
                break
            for r in sorted(live):
                code = children[r].poll()
                if code is None:
                    continue
                live.discard(r)
                if code != 0:
                    failure = f"rank {r} exited {code}"
                    break
            time.sleep(0.5)
        finished = True
    finally:
        if not finished or failure is not None:
            _kill_all()
    if failure is not None:
        raise AssertionError(f"the {world_size}-rank run failed: {failure}")


def _rank_job():
    """`_rank_job.py` beside this file, by path (a sibling directory ships its own module of that name)."""
    path = Path(__file__).resolve().with_name("_rank_job.py")
    spec = importlib.util.spec_from_file_location("_minimax_m3_comm_rank_job", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


if __name__ == "__main__":
    if "--srun" in sys.argv:
        sys.exit(_run_one_rank(device=_rank_job().adopt_srun_env()))
    if _WORKER_FLAG in sys.argv:
        sys.exit(_run_one_rank(device=int(os.environ["RANK"])))
    _spawn_ranks()
    print("OK")

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Certify the tp2ctx target's `ops/comm/m31_tp2ctx_boundary_norm` at world 2: every cell against the entry's
reference, under the target's AUTO strategy with the AllReduce autotune off (AR-DET), inside `validating`.

The (normed, updated) bands are the family M3.1 all-reduce matrix's (``ops/comm/_m31_allreduce_op_matrix.py``):
rank-order fp32 sums with one BF16 rounding of the sum and one of the norm; the updated residual within 2.5 ulps at its
operands' magnitude (a strategy may round the cross-rank sum before adding the residual), the normed rows within 2
ulps of the norm of the op's own updated rows. From 1024 rows (the NORMQ form) the copies are checked against plain
torch quantizations of the op's own normed rows: the MXFP8 pair's UE8M0 scales exactly and its E4M3 codes within one
code, the FP32 rows exactly (``normed.float()``, a widening), the NVFP4 pair dequantized within the E2M1 bound under
its block scale. Below 1024 rows the op writes no copies.

    CUDA_VISIBLE_DEVICES=0,1 python _m31_tp2ctx_boundary_norm_op_matrix.py
"""

import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

import torch
import torch.distributed as dist

assert torch.cuda.is_available(), "m31_tp2ctx_boundary_norm requires CUDA devices"

_WORKER_FLAG = "--rank-worker"
DEADLINE_S = 900
EPS = 1e-6
FP4_SCALE = 448.0 * 6.0 / 8.0

RANK = 0
WORLD = 1


def _ulps_at(out: torch.Tensor, ref: torch.Tensor, scale: torch.Tensor) -> float:
    """Max |out - ref| in BF16 ulps at the magnitude ``scale``: 2^(e - 8) for |v| in [2^(e-1), 2^e)."""
    _, e = torch.frexp(scale.abs().double())
    ulp = torch.ldexp(torch.ones_like(scale, dtype=torch.float64), torch.clamp(e - 8, min=-133))
    return ((out.double() - ref.double()).abs() / ulp).max().item()


def _check_mxfp8(xq: torch.Tensor, xsf: torch.Tensor, normed: torch.Tensor, why: str) -> None:
    """The MXFP8 copy against the plain torch recipe applied to the op's own BF16 normed rows."""
    rows, hidden = normed.shape
    kb = hidden // 32
    padded = (kb + 3) // 4 * 4
    r = torch.arange(rows, device=normed.device).view(-1, 1)
    c = torch.arange(kb, device=normed.device).view(1, -1)
    index = (
        (r // 128) * (128 * padded) + (c // 4) * 512 + (r % 32) * 16 + ((r % 128) // 32) * 4 + c % 4
    )
    e_got = xsf.contiguous().view(torch.uint8).reshape(-1)[index].long()
    x = normed.float().view(rows, kb, 32)
    amax = x.abs().amax(-1)
    bits = (amax * torch.tensor(1.0 / 448.0, device=normed.device)).view(torch.int32)
    e = (((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(torch.int32)).clamp(max=254).long()
    # Tolerance: exact for the scales: the UE8M0 exponent comes from the exact amax of the op's own BF16 block (the
    # exponent of amax / 448, rounded up), so it is the same power of two.
    assert torch.equal(e_got, e), (why, "MXFP8 scales")
    scale = torch.where(amax != 0, torch.exp2(127.0 - e.float()), torch.zeros_like(amax))
    want = (x * scale[..., None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
    got = xq.contiguous().view(torch.float8_e4m3fn).float().view(rows, kb, 32)
    # Tolerance: one E4M3 code (2^-3 relative, or the subnormal step 2^-9) in code units: under the same exact scale
    # each code is one rounding of an exactly scaled BF16 value.
    assert bool(((got - want).abs() <= want.abs() * 2.0**-3 + 2.0**-9).all()), (why, "MXFP8 codes")


_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _check_nvfp4(
    fp4: torch.Tensor, fp4_sf: torch.Tensor, normed: torch.Tensor, scale, why: str
) -> None:
    """The NVFP4 copy (E2M1 nibbles, low first; linear E4M3 scales per 16 under the global scale), dequantized."""
    rows, hidden = normed.shape
    data = fp4.contiguous().view(torch.uint8).reshape(rows, hidden // 2)
    nib = torch.stack([data & 0xF, data >> 4], dim=-1).reshape(rows, hidden).long()
    table = torch.tensor(_E2M1, device=normed.device)
    vals = table[nib & 7] * torch.where(nib >= 8, -1.0, 1.0)
    unit = fp4_sf.contiguous().view(torch.float8_e4m3fn).float().reshape(
        rows, hidden // 16
    ) / float(scale[0])
    got = (vals.view(rows, hidden // 16, 16) * unit[..., None]).view(rows, hidden)
    ref = normed.float()
    amax = ref.view(rows, hidden // 16, 16).abs().amax(-1)
    # Tolerance: round to nearest E2M1 under the block's E4M3-rounded scale (value units ``unit``): half the widest E2M1
    # step (one unit), 15% more for the scale's E4M3 rounding and approximate reciprocals, plus the clip at 6 units when
    # the scale rounded down; a block whose scale underflows E4M3 is zero (error amax).
    bound = torch.where(unit > 0, 1.15 * unit + (amax - 6.0 * unit).clamp_min(0.0), amax)
    bound = bound.repeat_interleave(16, dim=1) + 1e-30
    assert bool(((got - ref).abs() <= bound).all()), (why, "NVFP4 copy")


def _inputs(seed: int, m: int, hidden: int):
    """Every rank's [m, H] BF16 partial rows, the residual and the norm weight (the same on every rank)."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    xs = [torch.randn(m, hidden, generator=g, device="cuda").bfloat16() for _ in range(WORLD)]
    residual = (torch.randn(m, hidden, generator=g, device="cuda") * 4.0).bfloat16()
    w = (1.0 + 0.25 * torch.randn(hidden, generator=g, device="cuda")).bfloat16()
    return xs, residual, w


def check_certified_cells() -> None:
    from tensorrt_llm._torch.distributed import AllReduce
    from tensorrt_llm._torch.distributed.communicator import TorchDist
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__tp2ctx.ops.comm.m31_tp2ctx_boundary_norm import (  # noqa: E501
        NORMQ_MIN_ROWS,
    )
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__tp2ctx.ops.comm.m31_tp2ctx_boundary_norm import (  # noqa: E501
        m31_tp2ctx_boundary_norm as op,
    )
    from tensorrt_llm.functional import AllReduceStrategy
    from tensorrt_llm.mapping import Mapping

    # tests/unittest/_torch/modeling_v2, where _validating.py lives.
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
    from _validating import validating

    # TorchDist (the communicator under TLLM_DISABLE_MPI) asks Ray for each rank's node; these ranks run without Ray
    # on one node, so every rank reports the same node and its own device.
    def cluster_info(self):
        if self.cluster_info is None:
            self.cluster_info = [("127.0.0.1", r) for r in range(dist.get_world_size())]
        return self.cluster_info

    TorchDist._get_cluster_info = cluster_info
    mapping = Mapping(world_size=WORLD, tp_size=WORLD, rank=RANK, gpus_per_node=WORLD)
    ar = AllReduce(mapping=mapping, strategy=AllReduceStrategy.AUTO, dtype=torch.bfloat16)
    cells = [c for c in op.CELLS if c.spec.get("world", WORLD) == WORLD]
    assert cells, f"no cell is certified at world size {WORLD}"
    for i, cell in enumerate(cells):
        spec = cell.spec
        xs, residual, w = _inputs(300 + i, spec["m"], spec["hidden"])
        scale = (
            torch.tensor([FP4_SCALE], dtype=torch.float32, device="cuda") if spec["fp4"] else None
        )
        ref_normed, ref_updated = op.reference(xs, residual, w, EPS, ar, spec["router_f32"], scale)
        with validating(op):
            normed, updated, copies = op(
                xs[RANK], residual.clone(), w, EPS, ar, spec["router_f32"], scale
            )
        torch.cuda.synchronize()
        total = sum(x.double() for x in xs)
        err = _ulps_at(updated, ref_updated, torch.maximum(total.abs(), residual.double().abs()))
        assert err <= 2.5, (cell.why, "residual", err)
        h = updated.double()
        own = h * torch.rsqrt(h.square().mean(-1, keepdim=True) + EPS) * w.double()
        err = _ulps_at(normed, own, torch.maximum(normed.double().abs(), own.abs()))
        assert err <= 2.0, (cell.why, "normed", err)
        del ref_normed
        if spec["m"] < NORMQ_MIN_ROWS:
            assert copies is None, (cell.why, "the fused form writes no copies")
        else:
            assert copies is not None, (cell.why, "the NORMQ form writes the copies")
            _check_mxfp8(copies.xq, copies.xsf, normed, cell.why)
            if spec["router_f32"]:
                # Tolerance: exact; the FP32 rows are the normed rows widened (no floating point arithmetic).
                assert torch.equal(
                    copies.router_f32.view(torch.int32), normed.float().view(torch.int32)
                ), (
                    cell.why,
                    "FP32 rows",
                )
            else:
                assert copies.router_f32 is None, (cell.why, "no FP32 rows")
            if scale is not None:
                _check_nvfp4(copies.fp4, copies.fp4_sf, normed, scale, cell.why)
            else:
                assert copies.fp4 is None, (cell.why, "no NVFP4 copy")
        dist.barrier()
        if RANK == 0:
            print(f"[cell] world={WORLD} {cell.why}: passed", flush=True)


def _run_one_rank(device: int) -> int:
    global RANK, WORLD
    os.environ.setdefault("TLLM_DISABLE_MPI", "1")
    # AR-DET: the target runs the all-reduce with AUTO's heuristic (autotune off).
    os.environ.setdefault("TLLM_DISABLE_ALLREDUCE_AUTOTUNE", "1")
    RANK, WORLD = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(device)
    dist.init_process_group(
        "cpu:gloo,cuda:nccl", init_method="env://", device_id=torch.device("cuda", device)
    )
    import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*

    try:
        check_certified_cells()
    except BaseException:
        import traceback  # only the rank subprocess's failure path needs it

        print(f"[rank {RANK}] FAILED", flush=True)
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(13)
    dist.barrier()
    torch.cuda.synchronize()
    print(f"[rank {RANK}] passed", flush=True)
    sys.stdout.flush()
    os._exit(0)


def _spawn_ranks() -> None:
    """One worker per claimed device, each in its own session; on the first nonzero exit or the deadline every
    session is killed."""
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
    env = {k: v for k, v in env.items() if not k.startswith(("PMIX_", "PMI_", "OMPI_", "SLURM_"))}
    children = []
    try:
        for r in range(world_size):
            children.append(
                subprocess.Popen(
                    [sys.executable, str(Path(__file__).resolve()), _WORKER_FLAG],
                    env=dict(env, RANK=str(r), LOCAL_RANK=str(r)),
                    start_new_session=True,
                )
            )
        deadline = time.monotonic() + DEADLINE_S
        live = set(range(world_size))
        failure: Optional[str] = None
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
        if failure is not None:
            raise AssertionError(f"the {world_size}-rank run failed: {failure}")
    finally:
        for p in children:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        for p in children:
            p.wait()


if __name__ == "__main__":
    if _WORKER_FLAG in sys.argv:
        sys.exit(_run_one_rank(device=int(os.environ["RANK"])))
    _spawn_ranks()
    print("OK")

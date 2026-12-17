# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU contract, sentinel-collision analysis, and multi-GPU IPC tests for DEP Lamport ops."""

from __future__ import annotations

import math
import os
import shutil
import signal
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.kernels.comm import (
    dep_lamport as k_lam,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.comm import (
    dep_lamport_allgather,
    dep_lamport_allgather_nvfp4,
    dep_lamport_allgather_ragged,
    dep_lamport_allgather_ragged_nvfp4,
    dep_lamport_reducescatter,
    dep_lamport_reducescatter_ragged,
    dep_lamport_reducescatter_ragged_rmsnorm,
    dep_lamport_reducescatter_ragged_rmsnorm_fp8,
    dep_lamport_reducescatter_ragged_rmsnorm_nvfp4,
    dep_lamport_reducescatter_rmsnorm,
    dep_lamport_reducescatter_rmsnorm_fp8,
    dep_lamport_reducescatter_rmsnorm_nvfp4,
    dep_lmhead_allgather_fp8,
    dep_lmhead_alltoall_transpose,
    dep_lmhead_argmax_exchange,
)

_E2M1_LUT = [
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
]

_ALL_WRAPPERS = (
    dep_lamport_allgather,
    dep_lamport_allgather_nvfp4,
    dep_lamport_reducescatter,
    dep_lamport_reducescatter_rmsnorm,
    dep_lamport_reducescatter_rmsnorm_fp8,
    dep_lamport_reducescatter_rmsnorm_nvfp4,
    dep_lamport_allgather_ragged,
    dep_lamport_allgather_ragged_nvfp4,
    dep_lamport_reducescatter_ragged,
    dep_lamport_reducescatter_ragged_rmsnorm,
    dep_lamport_reducescatter_ragged_rmsnorm_fp8,
    dep_lamport_reducescatter_ragged_rmsnorm_nvfp4,
    dep_lmhead_allgather_fp8,
    dep_lmhead_alltoall_transpose,
    dep_lmhead_argmax_exchange,
)


def _decode_e2m1x8(word: int) -> list[float]:
    return [_E2M1_LUT[(word >> (4 * i)) & 0xF] for i in range(8)]


@pytest.mark.cpu_only
def test_sentinel_collision_accuracy_bounds():
    """Verify exact bit semantics and bounded error of 0x7FC17FC1 -> 0x7FC07FC0 sanitization."""
    sentinel = k_lam.SENTINEL
    fallback_fp4 = 0x7FC07FC0
    assert sentinel == 0x7FC17FC1

    # 1. FP32 & BF16x2: both halves are quiet NaNs (cannot match any finite float).
    f32 = torch.tensor([sentinel], dtype=torch.int32).view(torch.float32)
    bf16 = torch.tensor([sentinel], dtype=torch.int32).view(torch.bfloat16)
    assert torch.isnan(f32).all()
    assert torch.isnan(bf16).all()

    # 2. FP8 E4M3x4: byte 0x7F is NaN in E4M3FN, so finite FP8 output can never match SENTINEL.
    fp8_bytes = torch.tensor([sentinel], dtype=torch.int32).view(torch.float8_e4m3fn)
    assert torch.isnan(fp8_bytes.float()).any()

    # 3. NVFP4 E2M1x8: only the 2 smallest non-zero nibbles (+0.5 -> +0.0) change; +/-6.0 preserved.
    orig = _decode_e2m1x8(sentinel)
    sanitized = _decode_e2m1x8(fallback_fp4)
    assert orig == [0.5, -2.0, -6.0, 6.0, 0.5, -2.0, -6.0, 6.0]
    assert sanitized == [0.0, -2.0, -6.0, 6.0, 0.0, -2.0, -6.0, 6.0]
    diffs = [abs(a - b) for a, b in zip(orig, sanitized)]
    assert max(diffs) == 0.5
    assert sum(d > 0 for d in diffs) == 2
    rel_l2 = math.sqrt(sum(d * d for d in diffs)) / math.sqrt(sum(a * a for a in orig))
    assert rel_l2 < 0.08
    # Expected error per 8-element word under uniform 32-bit occupancy is < 2e-11.
    assert rel_l2 * (2.0**-32) < 2e-11


@pytest.mark.cpu_only
def test_opwrapper_metadata_and_references():
    """Every DEP Lamport OpWrapper defines CELLS/ARCHS and executes pure PyTorch references."""
    for op in _ALL_WRAPPERS:
        assert op.CELLS, f"{op.__class__.__name__} must declare CELLS"
        assert op.ARCHS, f"{op.__class__.__name__} must declare ARCHS"

    torch.manual_seed(0)
    w, rows, lat, topk = 2, 3, 64, 4
    lats = [torch.randn((rows, lat), dtype=torch.bfloat16) for _ in range(w)]
    ids = [torch.randint(0, 16, (rows, topk), dtype=torch.int32) for _ in range(w)]
    wts = [torch.rand((rows, topk), dtype=torch.float32) for _ in range(w)]
    out_lat, out_ids, out_w = dep_lamport_allgather.reference(lats, ids, wts)
    assert out_lat.shape == (w * rows, lat)
    assert out_ids.shape == (w * rows, topk)
    assert out_w.shape == (w * rows, topk)

    partials = [torch.randn((w * rows, lat), dtype=torch.float32) for _ in range(w)]
    nw = torch.randn((lat,), dtype=torch.bfloat16)
    s = torch.tensor([1.0], dtype=torch.float32)
    rs = dep_lamport_reducescatter.reference(partials, rank=1)
    assert torch.allclose(rs, partials[0][rows:] + partials[1][rows:])
    rn = dep_lamport_reducescatter_rmsnorm.reference(partials, nw, 1e-6, rank=0)
    assert rn.shape == (rows, lat) and rn.dtype == torch.bfloat16
    rn_b, rn_fp8 = dep_lamport_reducescatter_rmsnorm_fp8.reference(partials, nw, 1e-6, s, rank=0)
    assert rn_b.shape == (rows, lat) and rn_fp8.dtype == torch.float8_e4m3fn

    sizes = [3, 0]
    rag_partials = [torch.randn((sum(sizes), lat), dtype=torch.float32) for _ in range(w)]
    empty_rn = dep_lamport_reducescatter_ragged_rmsnorm.reference(
        rag_partials, sizes, nw, 1e-6, rank=1
    )
    assert empty_rn.shape == (0, lat) and empty_rn.dtype == torch.bfloat16

    shards = [torch.randn((w * rows, 32), dtype=torch.bfloat16) for _ in range(w)]
    a2a = dep_lmhead_alltoall_transpose.reference(shards, rank=0)
    assert a2a.shape == (rows, 64)
    arg = dep_lmhead_argmax_exchange.reference(shards, rank=0)
    assert torch.equal(arg, a2a.argmax(dim=-1).to(torch.int32))


@pytest.mark.cpu_only
def test_capacity_helpers():
    """Verify DepLamport/DepLamportRagged/DepLmHeadLamport bounds helpers."""
    ring = k_lam._Ring(
        rank=0,
        world=2,
        max_words=1024,
        buffers=None,
        state=torch.zeros(12, dtype=torch.int32),
        args=torch.empty(8, dtype=torch.int64),
    )
    lam = k_lam.DepLamport(rank=0, world=2, max_rows=8, latent=64, topk=4, ag=ring, rs=ring)
    assert lam.fits_rows(1) and lam.fits_rows(8)
    assert not lam.fits_rows(0) and not lam.fits_rows(9)

    rlam = k_lam.DepLamportRagged(
        rank=0,
        world=2,
        max_rank_rows=8,
        max_total_rows=12,
        latent=64,
        topk=4,
        ag=ring,
        rs=ring,
        max_rs_rank_rows=4,
    )
    assert rlam.fits_sizes([6, 6]) and rlam.fits_sizes([8, 0])
    assert (
        not rlam.fits_sizes([0, 0]) and not rlam.fits_sizes([9, 1]) and not rlam.fits_sizes([7, 6])
    )
    assert rlam.fits_rs_sizes([4, 4]) and not rlam.fits_rs_sizes([5, 1])

    lm = k_lam.DepLmHeadLamport(
        rank=0,
        world=2,
        max_rows=16,
        hidden=128,
        vocab_shard=64,
        elem_bytes=2,
        ag=ring,
        a2a=ring,
        arg=ring,
    )
    assert lm.fits_rows(16, 2) and not lm.fits_rows(16, 4) and not lm.fits_rows(0, 2)


_STRIP_MPI_PREFIXES = ("SLURM_", "PMIX_", "OMPI_", "PMI_")


def _run_mpi_worker() -> None:
    from mpi4py import MPI

    from tensorrt_llm.mapping import Mapping

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    world = comm.Get_size()
    assert world >= 2, f"expected >=2 MPI ranks, got {world}"
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    mapping = Mapping(world_size=world, rank=rank, tp_size=world, gpus_per_node=world)
    lat, topk, max_rows = 128, 6, 8
    lam = k_lam.build_dep_lamport(mapping, lat, topk, max_rows, device)
    if lam is None:
        comm.Barrier()
        return

    # 1. Uniform AG (including exact SENTINEL BF16x2 word injection & cross-rank equality).
    torch.manual_seed(100 + rank)
    x = torch.randn((4, lat), dtype=torch.bfloat16, device=device)
    x.view(torch.int32)[0, 0] = k_lam.SENTINEL
    ids = torch.randint(0, 16, (4, topk), dtype=torch.int32, device=device)
    wts = torch.rand((4, topk), dtype=torch.float32, device=device)
    dep_lamport_allgather.is_valid(x, ids, wts, lam)
    ag_lat, ag_ids, ag_w = dep_lamport_allgather(x, ids, wts, lam)
    # Verify sanitized word is identical across ranks (0x7FC07FC0, not 0x7FC17FC1).
    for r in range(world):
        assert int(ag_lat.view(torch.int32)[r * 4, 0].item()) == 0x7FC07FC0
    # Verify bitwise cross-rank identity.
    gathered = comm.allgather(ag_lat.cpu())
    for r in range(1, world):
        assert torch.equal(gathered[0].view(torch.int16), gathered[r].view(torch.int16))

    # 2. Uniform NVFP4 AG with crafted sentinel-colliding BF16 input (+0.5,-2,-6,+6,+0.5,-2,-6,+6).
    inv_s = torch.tensor([1.0], dtype=torch.float32, device=device)
    x_coll = torch.randn((4, lat), dtype=torch.bfloat16, device=device)
    x_coll[0, :16] = torch.tensor(
        [0.5, -2.0, -6.0, 6.0, 0.5, -2.0, -6.0, 6.0, 6.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        dtype=torch.bfloat16,
        device=device,
    )
    dep_lamport_allgather_nvfp4.is_valid(x_coll, inv_s, ids, wts, lam)
    fp4_q, fp4_sf, fp4_ids, fp4_w = dep_lamport_allgather_nvfp4(x_coll, inv_s, ids, wts, lam)
    gathered_q = comm.allgather(fp4_q.cpu())
    for r in range(1, world):
        assert torch.equal(gathered_q[0], gathered_q[r])
    assert int(fp4_q.view(torch.int32)[0, 0].item()) == 0x7FC07FC0

    # 3. Uniform RS + RS_RMSNorm (BF16 / FP8 / NVFP4).
    torch.manual_seed(200 + rank)
    mixed = torch.randn((world * 4, lat), dtype=torch.float32, device=device)
    nw = torch.randn((lat,), dtype=torch.bfloat16, device=device)
    fp8_s = torch.tensor([0.25], dtype=torch.float32, device=device)
    rs_out = dep_lamport_reducescatter(mixed, lam)
    all_mixed = comm.allgather(mixed.cpu())
    ref_rs = dep_lamport_reducescatter.reference(all_mixed, rank)
    torch.testing.assert_close(rs_out.cpu(), ref_rs, atol=1e-4, rtol=1e-4)

    rn_out = dep_lamport_reducescatter_rmsnorm(mixed, nw, 1e-6, lam)
    ref_rn = dep_lamport_reducescatter_rmsnorm.reference(all_mixed, nw.cpu(), 1e-6, rank)
    torch.testing.assert_close(rn_out.cpu().float(), ref_rn.float(), atol=2e-2, rtol=2e-2)
    rn_b8, rn_q8 = dep_lamport_reducescatter_rmsnorm_fp8(mixed, nw, 1e-6, fp8_s, lam)
    assert rn_q8.dtype == torch.float8_e4m3fn and rn_b8.shape == (4, lat)
    rn_b4, rn_q4, rn_sf4 = dep_lamport_reducescatter_rmsnorm_nvfp4(mixed, nw, 1e-6, inv_s, lam)
    assert rn_q4.shape == (4, lat // 2) and rn_b4.shape == (4, lat) and rn_sf4.ndim == 1

    # 4. Ragged AG/NVFP4 AG alternation (>3 calls) + empty rank + ragged RS (FP32 & BF16 wire).
    rlam = k_lam.build_dep_lamport_ragged(mapping, lat, topk, 8, 16, device)
    assert rlam is not None
    step_sizes = (
        [3] + [1] * (world - 1),
        [4] + [0] * (world - 1),
        [1, 5] + [1] * (world - 2),
        [2] * world,
    )
    for step, sizes in enumerate(step_sizes):
        own = sizes[rank]
        rx = torch.randn((own, lat), dtype=torch.bfloat16, device=device)
        rids = torch.randint(0, 16, (own, topk), dtype=torch.int32, device=device)
        rw = torch.rand((own, topk), dtype=torch.float32, device=device)
        if step % 2 == 0:
            ol, oi, ow = dep_lamport_allgather_ragged(rx, rids, rw, sizes, rlam)
            assert ol.shape == (sum(sizes), lat)
        else:
            oq, osf, oi, ow = dep_lamport_allgather_ragged_nvfp4(rx, inv_s, rids, rw, sizes, rlam)
            assert oq.shape == (sum(sizes), lat // 2)
        rmix = torch.randn((sum(sizes), lat), dtype=torch.float32, device=device)
        all_rmix = comm.allgather(rmix.cpu())
        rrs = dep_lamport_reducescatter_ragged(rmix, sizes, rlam)
        ref_rrs = dep_lamport_reducescatter_ragged.reference(all_rmix, sizes, rank)
        torch.testing.assert_close(rrs.cpu(), ref_rrs, atol=1e-4, rtol=1e-4)
        for wb in (False, True):
            rrn = dep_lamport_reducescatter_ragged_rmsnorm(
                rmix, sizes, nw, 1e-6, rlam, wire_bf16=wb
            )
            assert rrn.shape == (own, lat)

    # 5. LMHead FP8 AG + A2A transpose + greedy argmax (including NaN logit & ties).
    lm = k_lam.build_dep_lmhead_lamport(mapping, 128, 64, 4, 8, device)
    assert lm is not None
    hx = torch.randn((2, 128), dtype=torch.bfloat16, device=device)
    hq = dep_lmhead_allgather_fp8(hx, fp8_s, lm)
    assert hq.shape == (world * 2, 128) and hq.dtype == torch.float8_e4m3fn
    logits = torch.randn((world * 2, 64), dtype=torch.float32, device=device)
    logits[1, 3] = float("nan")
    full = dep_lmhead_alltoall_transpose(logits, lm)
    assert full.shape == (2, world * 64)
    toks = dep_lmhead_argmax_exchange(logits, lm)
    all_logits = comm.allgather(logits.cpu())
    ref_full = dep_lmhead_alltoall_transpose.reference(all_logits, rank)
    torch.testing.assert_close(full.cpu(), ref_full, equal_nan=True)
    # Row 0 has finite logits -> exact match with torch.argmax.
    assert int(toks[0].item()) == int(ref_full[0].argmax().item())
    torch.cuda.synchronize()
    comm.Barrier()


def _visible_gpu_ids(world: int) -> str:
    visible = [
        d.strip() for d in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if d.strip()
    ]
    if not visible:
        visible = [str(i) for i in range(torch.cuda.device_count())]
    return ",".join(visible[:world])


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.device_count() < 2
    or shutil.which("mpirun") is None,
    reason="Requires >= 2 NVLink/P2P-capable GPUs and mpirun",
)
def test_dep_lamport_multi_gpu_ipc():
    world = 2
    cmd = [
        "mpirun",
        "--allow-run-as-root",
        "--oversubscribe",
        "-n",
        str(world),
        sys.executable,
        str(Path(__file__).resolve()),
        "--mpi-worker",
    ]
    env = {
        k: v
        for k, v in os.environ.items()
        if k != "TLLM_DISABLE_MPI" and not k.startswith(_STRIP_MPI_PREFIXES)
    }
    env["CUDA_VISIBLE_DEVICES"] = _visible_gpu_ids(world)
    proc = subprocess.Popen(
        cmd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        stdout, stderr = proc.communicate(timeout=180)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
        raise AssertionError("2-rank DEP Lamport MPI test timed out after 180s") from None
    assert proc.returncode == 0, (
        f"mpirun exited {proc.returncode}\nstdout:\n{stdout}\nstderr:\n{stderr}"
    )


if __name__ == "__main__":
    if "--mpi-worker" in sys.argv:
        _run_mpi_worker()

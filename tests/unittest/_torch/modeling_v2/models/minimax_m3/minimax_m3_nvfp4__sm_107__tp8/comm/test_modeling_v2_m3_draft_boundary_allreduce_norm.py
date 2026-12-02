# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Two, four or eight MPI ranks (the TP8 group over two trays under the m3 runner's ``mpi:`` mode): the Eagle3
drafter's boundary collective (ops/comm/m3_draft_boundary_allreduce_norm) over its ``CELLS`` against its reference,
on the multicast workspace built as the target builds it (``m3_mc_allreduce.get_workspace`` over the TP group).

The updated residual within two bf16 steps (derived at ``_check``); the norm of the unrounded sum within one bf16 step
on at most 0.2% of the elements (the multicast matrix's gate, ``ops/comm/_m3_mc_allreduce_norm_op_matrix.py``: the
kernel's RMS statistic is an fp32 tree and its ``rsqrtf`` approximate, the reference's float64)."""

import os

import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip("the drafter boundary all-reduce requires CUDA", allow_module_level=True)
# Select the MPI-local device before TensorRT-LLM initializes its CUDA libraries.
torch.cuda.set_device(
    int(os.environ.get("SLURM_LOCALID", os.environ.get("OMPI_COMM_WORLD_LOCAL_RANK", "0")))
)

from tensorrt_llm._utils import mpi_comm, mpi_rank, mpi_world_size  # noqa: E402

_WORLD = mpi_world_size()
_COMM = mpi_comm()
if _WORLD not in (2, 4, 8):
    pytest.skip("run with two, four or eight MPI ranks", allow_module_level=True)
if any(c != (10, 7) for c in _COMM.allgather(torch.cuda.get_device_capability())):
    pytest.skip("SM 10.7 required on every rank", allow_module_level=True)

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp8.ops import (  # noqa: E402,E501
    m3_mc_allreduce,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp8.ops.comm.m3_draft_boundary_allreduce_norm import (  # noqa: E402,E501
    m3_draft_boundary_allreduce_norm as op,
)
from tensorrt_llm.mapping import Mapping  # noqa: E402

EPS = 1e-5
NORMED_STEP_FRACTION = 0.002


def _collective_check(ok: bool, reason: str) -> None:
    failures = _COMM.allgather(None if ok else reason)
    assert not any(failures), f"a rank failed: {failures}"


def _rows(seed: int, m: int, h: int, scale: float, device) -> torch.Tensor:
    g = torch.Generator(device=device).manual_seed(seed)
    return (torch.randn(m, h, generator=g, device=device) * scale).to(torch.bfloat16)


def _check(normed, updated, ref, xs, residual) -> str:
    """'' when the rank's outputs are within the band, else why not."""
    ref_normed, ref_updated = ref
    # Tolerance (updated residual): two bf16 steps at the largest of sum_r |x_r|, |residual| and the result. Kernel and
    # reference round the fp32 rank sum to BF16 (the kernel's fp32 sum may take another order: a few fp32 ulps, which
    # moves that rounding by at most one step at the sum's magnitude, bounded by sum_r |x_r|) and then round the fp32
    # residual add once (at most one more step at the result). A missing or doubled rank is ~|x| off: many steps.
    mag = torch.stack(
        [
            sum(x.float().abs() for x in xs),
            residual.float().abs(),
            ref_updated.float().abs(),
            updated.float().abs(),
        ]
    ).amax(0)
    _, e = torch.frexp(mag)
    step = torch.ldexp(torch.ones_like(mag), e - 8)
    if not bool(((updated.float() - ref_updated.float()).abs() <= 2 * step).all()):
        return "the updated residual is more than two bf16 steps from the reference"
    # Tolerance (normed): one bf16 step on at most NORMED_STEP_FRACTION of the elements (the multicast matrix's gate:
    # the kernel's RMS statistic is an fp32 tree and its rsqrtf approximate, the reference's float64).
    o, r = normed.float(), ref_normed.float()
    _, exponent = torch.frexp(torch.maximum(o.abs(), r.abs()))
    diff = (o - r).abs()
    if not bool((diff <= torch.ldexp(torch.ones_like(o), exponent - 8)).all()):
        return f"normed beyond one bf16 step ({diff.max().item()})"
    frac = (diff != 0).float().mean().item()
    if frac > NORMED_STEP_FRACTION:
        return f"{frac:.4f} of the normed elements one step off"
    return ""


@pytest.fixture(scope="module")
def workspace():
    mapping = Mapping(
        world_size=_WORLD, rank=mpi_rank(), gpus_per_node=torch.cuda.device_count(), tp_size=_WORLD
    )
    return m3_mc_allreduce.get_workspace(mapping, 6144)


# MV2-EXCEPTION(unit-test): multi-rank behavior (a collective): its reference takes every rank's input, so the cells
# run on the TP group itself; CI has no multi-GPU sm_107 stage for it (_NO_CI_STAGE, this target's comm/)
@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:48] for c in op.CELLS])
def test_certified_cells(cell, workspace) -> None:
    rank = mpi_rank()
    device = torch.device("cuda", torch.cuda.current_device())
    spec = cell.spec
    m, h = spec["m"], spec["hidden"]
    plan = op.build(workspace=workspace, eps=EPS)
    xs = [_rows(1000 * m + r, m, h, 1.0, device) for r in range(_WORLD)]
    residual = _rows(7 * m + 3, m, h, 4.0, device)
    norm_w = (1.0 + 0.25 * _rows(11 * m + 5, 1, h, 1.0, device).float()).to(torch.bfloat16)[0]
    args = (
        xs[rank].clone(),
        residual.clone(),
        norm_w,
        plan,
        True,
        spec["carveout"],
        spec["pushed"],
    )
    op.is_valid(*args)
    normed, updated = op(*args)
    torch.cuda.synchronize()
    reason = _check(
        normed,
        updated,
        op.reference(xs, residual, norm_w, plan, True, spec["carveout"], False),
        xs,
        residual,
    )
    _collective_check(not reason, f"rank {rank}, {cell.why}: {reason}")

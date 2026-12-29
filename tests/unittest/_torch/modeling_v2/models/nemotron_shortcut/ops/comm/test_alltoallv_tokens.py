# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Reference test of `alltoallv_tokens` on its CELLS: bitwise each member's own token rows.

Each cell runs on as many GPUs as it has members, one MPI rank per GPU (`mpirun`). A cell with
more members than visible GPUs skips. Every value is a function of its member, global row and
column. Each rank therefore builds only its own input, and the reference builds only the rows
that the rank receives. The collective leaves its input as it was.
"""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.comm.alltoallv_tokens import (
    alltoallv_tokens,
)

_STRIP_MPI_PREFIXES = ("SLURM_", "PMIX_", "OMPI_", "PMI_")
_INTEGERS = {1: torch.int8, 2: torch.int16, 4: torch.int32, 8: torch.int64}


def _bits(t: torch.Tensor) -> torch.Tensor:
    """The bits of `t` as integers of its element size: signed zeros and NaN payloads differ."""
    return t.contiguous().view(_INTEGERS[t.element_size()])


#: Rows of an input that one step of `_rows` computes.
_ROW_BLOCK = 1024


def _values(member: int, rows: torch.Tensor, width: int, dtype: torch.dtype) -> torch.Tensor:
    """The 16-bit values of member `member`'s input at the global rows `rows`: bits that a hash
    of the member, the row and the column gives. The sign and the top exponent bit are clear,
    so every value is finite, and two rows of one or two members differ in most columns."""
    assert torch.empty(0, dtype=dtype).element_size() == 2, dtype
    columns = torch.arange(width, device=rows.device, dtype=torch.int64)
    key = member * 0x9E3779B1 + rows.long()[:, None] * 0x85EBCA77 + columns[None, :] * 0xC2B2AE3D
    key = (key ^ (key >> 13)) & 0xFFFFFFFF
    key = (key * 0x5BD1E995) & 0xFFFFFFFF
    key = key ^ (key >> 15)
    return (key & 0x3FFF).to(torch.int16).view(dtype)


def _rows(member: int, first: int, count: int, width: int, dtype: torch.dtype) -> torch.Tensor:
    """Rows `first` to `first + count` of member `member`'s input, on the current GPU."""
    out = torch.empty(count, width, dtype=dtype, device="cuda")
    for start in range(0, count, _ROW_BLOCK):
        rows = torch.arange(first + start, first + min(start + _ROW_BLOCK, count), device="cuda")
        out[start : start + rows.numel()] = _values(member, rows, width, dtype)
    return out


class _MemberRows:
    """Member `member`'s input as the reference reads it: one slice of rows, built on demand."""

    def __init__(self, member: int, width: int, dtype: torch.dtype) -> None:
        self.member, self.width, self.dtype = member, width, dtype

    def __getitem__(self, rows: slice) -> torch.Tensor:
        return _rows(self.member, rows.start, rows.stop - rows.start, self.width, self.dtype)


def _holds_its_values(x: torch.Tensor, member: int) -> bool:
    """Whether `x` holds member `member`'s input, compared block by block."""
    for start in range(0, x.shape[0], _ROW_BLOCK):
        part = x[start : start + _ROW_BLOCK]
        expected = _rows(member, start, part.shape[0], x.shape[1], x.dtype)
        if not torch.equal(_bits(part), _bits(expected)):
            return False
    return True


def _run_mpi_worker(expected_world: int) -> None:
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    rank, world = comm.Get_rank(), comm.Get_size()
    assert world == expected_world, f"mpirun started {world} ranks, not {expected_world}"
    torch.cuda.set_device(rank)
    group = list(range(world))
    ran = 0
    for cell in alltoallv_tokens.CELLS:
        counts = list(cell.spec["counts"])
        if len(counts) != world:
            continue
        width, dtype = cell.spec["width"], cell.spec["dtype"]
        # Every member holds the rows of all the group's tokens.
        x = _rows(rank, 0, sum(counts), width, dtype)
        got = alltoallv_tokens(x, counts, group, rank)
        contract = ((world, counts[rank], width), dtype, x.device)
        assert (got.shape, got.dtype, got.device) == contract, (cell.why, got.shape, got.dtype)
        assert _holds_its_values(x, rank), f"the collective changed its input: {cell.why}"
        x.reference_inputs = [_MemberRows(m, width, dtype) for m in range(world)]
        expected = alltoallv_tokens.reference(x, counts, group, rank)
        assert torch.equal(_bits(got), _bits(expected)), cell.why
        del x, got, expected
        ran += 1
    assert ran > 0, f"no cell has {world} members"
    torch.cuda.synchronize()
    comm.Barrier()


def _require_gpus(world: int) -> None:
    if not torch.cuda.is_available() or torch.cuda.device_count() < world:
        pytest.skip(f"Requires {world} CUDA GPUs")
    if shutil.which("mpirun") is None:
        pytest.skip("Requires mpirun")
    from tensorrt_llm.bindings import BuildInfo

    if not BuildInfo.ENABLE_MULTI_DEVICE:
        pytest.skip("Requires an ENABLE_MULTI_DEVICE build")
    if any(torch.cuda.get_device_capability(d) != (9, 0) for d in range(world)):
        pytest.skip("The cells are certified on SM90")


def _run_cells(world: int) -> None:
    _require_gpus(world)
    visible = [d for d in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if d.strip()]
    visible = visible or [str(i) for i in range(torch.cuda.device_count())]
    env = {
        k: v
        for k, v in os.environ.items()
        if k != "TLLM_DISABLE_MPI" and not k.startswith(_STRIP_MPI_PREFIXES)
    }
    env["CUDA_VISIBLE_DEVICES"] = ",".join(visible[:world])
    cmd = ["mpirun", "--allow-run-as-root", "--oversubscribe", "-n", str(world)]
    cmd += [sys.executable, str(Path(__file__).resolve()), "--mpi-worker", str(world)]
    proc = subprocess.Popen(
        cmd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        stdout, stderr = proc.communicate(timeout=300)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        stdout, stderr = proc.communicate()
        raise AssertionError(f"{world}-rank alltoallv_tokens test timed out\n{stdout}\n{stderr}")
    assert proc.returncode == 0, f"mpirun exited {proc.returncode}\n{stdout}\n{stderr}"


@pytest.mark.gpu4
def test_certified_cells_on_four_ranks() -> None:
    """The 4-member cells of `alltoallv_tokens.CELLS`."""
    assert any(len(c.spec["counts"]) == 4 for c in alltoallv_tokens.CELLS)
    _run_cells(4)


@pytest.mark.gpu8
def test_certified_cells_on_eight_ranks() -> None:
    """The 8-member cells of `alltoallv_tokens.CELLS`."""
    assert any(len(c.spec["counts"]) == 8 for c in alltoallv_tokens.CELLS)
    _run_cells(8)


if __name__ == "__main__":
    if "--mpi-worker" in sys.argv:
        try:
            _run_mpi_worker(int(sys.argv[sys.argv.index("--mpi-worker") + 1]))
        except BaseException:
            import traceback

            from mpi4py import MPI

            traceback.print_exc()
            sys.stderr.flush()
            MPI.COMM_WORLD.Abort(1)

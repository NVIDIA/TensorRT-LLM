# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""CPU/Gloo fallback scalar allreduce regression tests for TorchDist.

When the CUDA object-collective fast path is unavailable (e.g.
``TLLM_CUDA_OBJECT_COLLECTIVES=0``, CUDA graph capture, or CPU-only runs),
``TorchDist.allreduce`` and ``TorchDist.tp_allreduce`` fall back to CPU Gloo.
Mixed ``int``/``float`` scalars across ranks used to produce ``int64`` (8 B) vs
``float32`` (4 B) tensors, crashing Gloo with ``gloo::EnforceNotMet``.
"""

import datetime
import types
from pathlib import Path
from unittest import mock

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from tensorrt_llm._torch.distributed.communicator import ReduceOp, TorchDist

pytestmark = pytest.mark.cpu_only


def _make_cpu_fallback_torchdist(tp_pg) -> TorchDist:
    td = object.__new__(TorchDist)
    td._cuda_obj_pgs = {}
    td.mapping = types.SimpleNamespace(tp_group_pg=tp_pg)
    return td


def _mixed_scalar_worker(rank: int, world_size: int, store_path: str, method: str) -> None:
    dist.init_process_group(
        backend="gloo",
        store=dist.FileStore(store_path, world_size),
        rank=rank,
        world_size=world_size,
        timeout=datetime.timedelta(seconds=30),
    )
    try:
        tp_pg = dist.new_group(ranks=list(range(world_size)), backend="gloo")
        td = _make_cpu_fallback_torchdist(tp_pg)
        fn = getattr(td, method)

        # Mixed int + float across ranks for all arithmetic ReduceOps.
        val = 1024 if rank == 0 else 512.0
        expected_type = int if rank == 0 else float

        cases = [
            (ReduceOp.MIN, 512),
            (ReduceOp.MAX, 1024),
            (ReduceOp.SUM, 1536),
            (ReduceOp.PRODUCT, 524288),
        ]
        for op, expected in cases:
            out = fn(val, op=op)
            assert type(out) is expected_type, f"{method}({op.name}): got {type(out)}"
            assert out == expected_type(expected), f"{method}({op.name}): {out} != {expected}"

        # Non-integer float mixed with int matches _cuda_allreduce_scalar semantics.
        mixed_frac = 10 if rank == 0 else 2.5
        out_min = fn(mixed_frac, op=ReduceOp.MIN)
        if rank == 0:
            assert type(out_min) is int and out_min == 2
        else:
            assert type(out_min) is float and out_min == pytest.approx(2.5)
    finally:
        dist.destroy_process_group()


def _homogeneous_and_tensor_worker(
    rank: int, world_size: int, store_path: str, method: str
) -> None:
    dist.init_process_group(
        backend="gloo",
        store=dist.FileStore(store_path, world_size),
        rank=rank,
        world_size=world_size,
        timeout=datetime.timedelta(seconds=30),
    )
    try:
        tp_pg = dist.new_group(ranks=list(range(world_size)), backend="gloo")
        td = _make_cpu_fallback_torchdist(tp_pg)
        fn = getattr(td, method)

        # Homogeneous int scalars preserve int return type.
        int_out = fn(10 if rank == 0 else 32, op=ReduceOp.SUM)
        assert type(int_out) is int and int_out == 42

        # Homogeneous float scalars preserve float return type and float64 precision.
        float_out = fn(1.5 if rank == 0 else 2.25, op=ReduceOp.SUM)
        assert type(float_out) is float and float_out == pytest.approx(3.75)

        # Mixed bool + int scalars do not trigger a 1-byte vs 8-byte Gloo mismatch.
        bool_mix_out = fn(True if rank == 0 else 2, op=ReduceOp.SUM)
        assert type(bool_mix_out) is int and bool_mix_out == 3

        # Bitwise ops stay on integer tensors (Gloo rejects float64 for BAND/BOR/BXOR).
        bits = 0b1100 if rank == 0 else 0b1010
        band_out = fn(bits, op=ReduceOp.BAND)
        bor_out = fn(bits, op=ReduceOp.BOR)
        bxor_out = fn(bits, op=ReduceOp.BXOR)
        assert type(band_out) is int and band_out == 0b1000
        assert type(bor_out) is int and bor_out == 0b1110
        assert type(bxor_out) is int and bxor_out == 0b0110

        # Tensor passthrough reduces in-place without changing dtype or object identity.
        tensor = torch.tensor([rank + 1, rank + 3], dtype=torch.int32)
        tensor_out = fn(tensor, op=ReduceOp.SUM)
        assert tensor_out is tensor
        assert tensor_out.dtype == torch.int32
        assert torch.equal(tensor_out, torch.tensor([3, 7], dtype=torch.int32))
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("method", ["allreduce", "tp_allreduce"])
def test_cpu_fallback_mixed_int_float_scalar_allreduce(tmp_path: Path, method: str) -> None:
    store_path = str(tmp_path / f"gloo_mixed_{method}")
    mp.spawn(_mixed_scalar_worker, args=(2, store_path, method), nprocs=2, join=True)


@pytest.mark.parametrize("method", ["allreduce", "tp_allreduce"])
def test_cpu_fallback_homogeneous_bitwise_and_tensor_allreduce(tmp_path: Path, method: str) -> None:
    store_path = str(tmp_path / f"gloo_homog_{method}")
    mp.spawn(_homogeneous_and_tensor_worker, args=(2, store_path, method), nprocs=2, join=True)


@pytest.mark.parametrize(
    ("method", "dim"),
    [("allreduce", "world"), ("tp_allreduce", "tp")],
)
def test_scalar_allreduce_preserves_cuda_fast_path_and_bitwise_fallback(
    method: str, dim: str
) -> None:
    fake_vote_pg = object()
    fake_tp_pg = object()
    td = _make_cpu_fallback_torchdist(fake_tp_pg)
    fn = getattr(td, method)

    with (
        mock.patch.object(td, "_cuda_obj_pg", return_value=fake_vote_pg) as mock_pg,
        mock.patch.object(td, "_cuda_allreduce_scalar", return_value=42) as mock_cuda,
    ):
        assert fn(42, op=ReduceOp.MIN) == 42
        mock_pg.assert_called_once_with(dim)
        mock_cuda.assert_called_once_with(42, ReduceOp.MIN, fake_vote_pg)

    seen = []

    def fake_all_reduce(tensor, op=None, group=None):
        seen.append((tensor.dtype, op, group))

    with (
        mock.patch.object(td, "_cuda_obj_pg", return_value=fake_vote_pg),
        mock.patch.object(td, "_cuda_allreduce_scalar") as mock_cuda,
        mock.patch.object(dist, "all_reduce", side_effect=fake_all_reduce),
    ):
        assert fn(0b1010, op=ReduceOp.BAND) == 0b1010
        mock_cuda.assert_not_called()
        assert seen == [
            (
                torch.int64,
                dist.ReduceOp.BAND,
                fake_tp_pg if method == "tp_allreduce" else None,
            )
        ]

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
"""CPU-only Gloo regressions for TorchDist scalar all-reduce.

``allreduce`` and ``tp_allreduce`` used to build a rank-local
``torch.tensor(obj)`` on the CPU fallback. A Python int became int64 and a
float became float32, so Gloo aborted when ranks disagreed. These tests pin
the rank-uniform dtype contract: all-integral votes stay exact in int64,
mixed votes reduce in float64 and return float on every rank, bitwise ops
reject floats uniformly, and the tensor-input path is untouched.

Run with:

    TLLM_DISABLE_MPI=1 python -m pytest -q \\
        tests/unittest/_torch/distributed/test_torchdist_scalar_allreduce.py
"""

import datetime
import math
import os
import socket
import types
from typing import Any

import pytest
import torch.distributed as dist
import torch.multiprocessing as mp

pytestmark = pytest.mark.cpu_only


def _values(case: str, rank: int) -> tuple[str, Any, Any]:
    """Return (method, scalar, ReduceOp) for the given rank."""
    from tensorrt_llm._torch.distributed.communicator import ReduceOp

    arithmetic = {
        "sum_int_float": (10, 10.5, ReduceOp.SUM, "allreduce", 20.5, float),
        "sum_float_int": (10.5, 10, ReduceOp.SUM, "allreduce", 20.5, float),
        "sum_int_int": (10, 10, ReduceOp.SUM, "allreduce", 20, int),
        "sum_float_float": (10.5, 10.5, ReduceOp.SUM, "allreduce", 21.0, float),
        "product_int_float": (3, 2.0, ReduceOp.PRODUCT, "allreduce", 6.0, float),
        "min_int_float": (10, 10.5, ReduceOp.MIN, "allreduce", 10.0, float),
        "max_int_float": (10.5, 10, ReduceOp.MAX, "allreduce", 10.5, float),
        "sum_large_int": (2**53 + 1, 2**53 + 2, ReduceOp.SUM, "allreduce", 2**54 + 3, int),
        "sum_negative_mixed": (-10, 10.5, ReduceOp.SUM, "allreduce", 0.5, float),
        "band_int_int": (12, 10, ReduceOp.BAND, "allreduce", 8, int),
        "bor_int_int": (8, 1, ReduceOp.BOR, "allreduce", 9, int),
        "bxor_int_int": (12, 10, ReduceOp.BXOR, "allreduce", 6, int),
        "bor_bool_int": (True, 2, ReduceOp.BOR, "allreduce", 3, int),
        "sum_bool_bool": (True, False, ReduceOp.SUM, "allreduce", 1, int),
        "product_bool_int": (True, 3, ReduceOp.PRODUCT, "allreduce", 3, int),
        "sum_nan": (float("nan"), 1.0, ReduceOp.SUM, "allreduce", float("nan"), float),
        "sum_inf": (float("inf"), 1.0, ReduceOp.SUM, "allreduce", float("inf"), float),
        # 2**-30 is below float32's ULP at 1.0: this fails on a float32 wire.
        "sum_float64_precision": (1.0, 2**-30, ReduceOp.SUM, "allreduce", 1.0 + 2**-30, float),
        "sum_int64_max": (2**63 - 1, -1, ReduceOp.SUM, "allreduce", 2**63 - 2, int),
        "sum_int64_min": (-(2**63), 1, ReduceOp.SUM, "allreduce", -(2**63) + 1, int),
        "huge_int_mixed_float": (2**63, 1.0, ReduceOp.SUM, "allreduce", float(2**63) + 1.0, float),
        "tp_sum_int_float": (10, 10.5, ReduceOp.SUM, "tp_allreduce", 20.5, float),
    }
    if case in arithmetic:
        a, b, op, method, _, _ = arithmetic[case]
        return method, a if rank == 0 else b, op
    if case == "band_float_rejected":
        return "allreduce", 12 if rank == 0 else 10.5, ReduceOp.BAND
    if case == "overflow_int_rejected":
        return "allreduce", 2**63 if rank == 0 else 1, ReduceOp.SUM
    if case == "huge_int_float64_overflow_rejected":
        return "allreduce", (10**400 if rank == 0 else 1.0), ReduceOp.SUM
    raise ValueError(case)


def _expected(case: str):
    arithmetic = {
        "sum_int_float": (20.5, float),
        "sum_float_int": (20.5, float),
        "sum_int_int": (20, int),
        "sum_float_float": (21.0, float),
        "product_int_float": (6.0, float),
        "min_int_float": (10.0, float),
        "max_int_float": (10.5, float),
        "sum_large_int": (2**54 + 3, int),
        "sum_negative_mixed": (0.5, float),
        "band_int_int": (8, int),
        "bor_int_int": (9, int),
        "bxor_int_int": (6, int),
        "bor_bool_int": (3, int),
        "sum_bool_bool": (1, int),
        "product_bool_int": (3, int),
        "sum_nan": (float("nan"), float),
        "sum_inf": (float("inf"), float),
        "sum_float64_precision": (1.0 + 2**-30, float),
        "sum_int64_max": (2**63 - 2, int),
        "sum_int64_min": (-(2**63) + 1, int),
        "huge_int_mixed_float": (float(2**63) + 1.0, float),
        "tp_sum_int_float": (20.5, float),
    }
    return arithmetic.get(case)


def _worker(rank: int, port: int, case: str) -> None:
    os.environ["TLLM_DISABLE_MPI"] = "1"
    dist.init_process_group(
        "gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=2,
        timeout=datetime.timedelta(seconds=30),
    )

    from tensorrt_llm._torch.distributed.communicator import TorchDist

    # The CPU fallback needs only the process group; skip the CUDA/Ray init.
    td = TorchDist.__new__(TorchDist)
    td.mapping = types.SimpleNamespace(tp_group_pg=dist.group.WORLD)
    td._cuda_obj_pgs = {}

    method, value, op = _values(case, rank)
    if case == "band_float_rejected":
        with pytest.raises(ValueError, match="integer scalars on every rank"):
            getattr(td, method)(value, op=op)
    elif case in ("overflow_int_rejected", "huge_int_float64_overflow_rejected"):
        with pytest.raises(ValueError, match="not representable"):
            getattr(td, method)(value, op=op)
    else:
        expected, expected_type = _expected(case)
        result = getattr(td, method)(value, op=op)
        if isinstance(expected, float) and math.isnan(expected):
            assert math.isnan(result), (rank, case, result)
        else:
            assert result == expected, (rank, case, result, expected)
        assert type(result) is expected_type, (rank, case, type(result))

    dist.destroy_process_group()


def _run_case(case: str) -> None:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    mp.spawn(_worker, nprocs=2, args=(port, case), join=True)


@pytest.mark.parametrize(
    "case",
    [
        "sum_int_float",
        "sum_float_int",
        "sum_int_int",
        "sum_float_float",
        "product_int_float",
        "min_int_float",
        "max_int_float",
        "sum_large_int",
        "sum_negative_mixed",
        "band_int_int",
        "bor_int_int",
        "bxor_int_int",
        "bor_bool_int",
        "sum_bool_bool",
        "product_bool_int",
        "sum_nan",
        "sum_inf",
        "sum_float64_precision",
        "sum_int64_max",
        "sum_int64_min",
        "huge_int_mixed_float",
        "tp_sum_int_float",
        "band_float_rejected",
        "overflow_int_rejected",
        "huge_int_float64_overflow_rejected",
    ],
)
def test_scalar_allreduce_cpu_contract(case: str) -> None:
    _run_case(case)


def _tp_group_worker(rank: int, port: int) -> None:
    """Two TP sub-groups inside WORLD must not leak collectives across groups."""
    os.environ["TLLM_DISABLE_MPI"] = "1"
    dist.init_process_group(
        "gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=4,
        timeout=datetime.timedelta(seconds=30),
    )
    try:
        # Both new_group calls are collective over WORLD; every rank joins in
        # the same order, then keeps only the group it belongs to.
        tp_01 = dist.new_group(ranks=[0, 1], backend="gloo")
        tp_23 = dist.new_group(ranks=[2, 3], backend="gloo")

        from tensorrt_llm._torch.distributed.communicator import ReduceOp, TorchDist

        td = TorchDist.__new__(TorchDist)
        td.mapping = types.SimpleNamespace(tp_group_pg=tp_01 if rank < 2 else tp_23)
        td._cuda_obj_pgs = {}

        if rank < 2:
            # WORLD reduction would give 33, not 30.
            result = td.tp_allreduce(10 + 10 * rank, op=ReduceOp.SUM)
            assert type(result) is int and result == 30, (rank, result)
        else:
            # Only this TP group has an unrepresentable scalar. If the
            # metadata collective used WORLD, ranks 0/1 would also raise.
            with pytest.raises(ValueError, match="not representable"):
                td.tp_allreduce(2**63 if rank == 2 else 1, op=ReduceOp.SUM)
    finally:
        dist.destroy_process_group()


def test_tp_allreduce_uses_distinct_tp_group_on_cpu_fallback() -> None:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    mp.spawn(_tp_group_worker, args=(port,), nprocs=4, join=True)

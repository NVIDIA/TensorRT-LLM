# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Reference checks on four MPI ranks sharing an SM103 NVLink tray."""

from functools import cache

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog.comm.mnnvl_allreduce import mnnvl_workspace_args
from tensorrt_llm._torch.modeling_v2.models.step5.step5_preview_nvfp4__sm_103__unified.kernels import (
    nvlink5_collectives,
    step5_mnnvl_ar_cute,
    step5_nvls_prefill_ar_cute,
    step5_oproj_push,
    step5_prefill_ipc_cute,
)
from tensorrt_llm._torch.modeling_v2.models.step5.step5_preview_nvfp4__sm_103__unified.ops.comm import (
    collectives,
)

pytestmark = pytest.mark.gpu4
_EPS = 1e-5


@pytest.fixture(scope="module")
def group():
    from mpi4py import MPI

    from tensorrt_llm._torch.distributed.mnnvl_memory import MnnvlMemory
    from tensorrt_llm.mapping import Mapping

    comm = MPI.COMM_WORLD
    if comm.Get_size() != 4 or not torch.cuda.is_available():
        pytest.skip("Requires four MPI ranks on one GB300 tray")
    rank = comm.Get_rank()
    torch.cuda.set_device(rank)
    if not all(comm.allgather(torch.cuda.get_device_capability() == (10, 3))):
        pytest.skip("Requires SM103")
    MnnvlMemory.initialize()
    return comm, Mapping(world_size=4, rank=rank, tp_size=4, gpus_per_node=4)


@pytest.fixture(scope="module")
def runtime(group):
    """Compile only the backends under test and keep their peer buffers alive."""
    comm, mapping = group

    @cache
    def build(backend, mode="tp4"):
        if backend == "mnnvl":
            result = step5_mnnvl_ar_cute.Step5MnnvlArRuntime(mapping, max_rows=12)
        elif backend == "nvlink":
            result = nvlink5_collectives.build_step5_nvlink5_collectives(mapping, mode)
        elif backend == "nvls":
            result = step5_nvls_prefill_ar_cute.Step5NvlsPrefillRuntime.from_mapping(
                mapping, zc_max_rows=16
            )
        else:
            assert backend == "ipc"
            result = step5_prefill_ipc_cute.build_step5_prefill_ipc_runtime(mapping, mode)
        assert all(comm.allgather(result is not None)), (backend, mode)
        return result

    yield build
    torch.cuda.synchronize()
    comm.Barrier()
    build.cache_clear()


def _sign(rows):
    # Exact binary fractions keep FP4 values away from e2m1 rounding ties.
    i = torch.arange(rows, device="cuda")[:, None]
    j = torch.arange(4096, device="cuda")
    return ((i + j) % 3 == 0).float() * 2 - 1


def _parts(rows):
    signs = _sign(rows)
    return [(signs * ((r + 1) / 8)).bfloat16() for r in range(4)]


def _norm_inputs(rows):
    # Nonzero norm weights also exercise the zero-centred affine transform.
    weight = torch.full((4096,), 0.5, device="cuda")
    return _sign(rows) * 0.25, weight


def _compare(comm, cell, actual, expected):
    """All ranks agree on failure before the next collective can start."""
    failures = []
    for i, (a, b) in enumerate(zip(actual, expected, strict=True)):
        if a is None or b is None:
            if a is not b:
                failures.append((i, "missing output"))
        elif a.shape != b.shape or a.dtype != b.dtype:
            failures.append((i, a.shape, a.dtype, b.shape, b.dtype))
        elif not torch.equal(a, b):
            failures.append((i, (a != b).sum().item()))
    errors = comm.allgather(failures)
    assert not any(errors), (cell, errors)


def test_step5_mnnvl_sum(group):
    comm, mapping = group
    op = collectives.mnnvl_sum
    for cell in op.CELLS:
        rows = cell.spec["rows"]
        limit = cell.spec["max_rows"]
        workspace = mnnvl_workspace_args(mapping, limit, 4096, torch.bfloat16)
        parts = _parts(rows)
        args = (parts[comm.rank], limit)
        op.is_valid(*args, **workspace)
        _compare(comm, cell, (op(*args, **workspace),), (op.reference(parts),))


def test_step5_tp_norm(group, runtime):
    comm, _ = group
    op = collectives.tp_norm
    for cell in op.CELLS:
        spec = cell.spec
        rows = spec["rows"]
        backend = spec["backend"]
        device_runtime = runtime(backend)
        parts = _parts(rows)
        x = parts[comm.rank]
        if backend == "nvls" and not spec.get("shared"):
            x = device_runtime.get_input_buffer(rows).copy_(x)
        shared = [part * 0.5 for part in parts] if spec.get("shared") else None
        scale = torch.full((), 8.0, device="cuda") if spec.get("quant") else None
        fp32_wire = spec.get("fp32_wire", False)
        swizzled = spec.get("swizzled", False)
        out = torch.empty_like(x) if backend == "ipc" else None
        residual, weight = _norm_inputs(rows)
        ref_residual = residual.clone()
        args = (device_runtime, x, residual, weight, _EPS)
        kwargs = dict(
            shared=shared[comm.rank] if shared is not None else None,
            scale=scale,
            fp32_wire=fp32_wire,
            swizzled=swizzled,
            lamport=spec.get("lamport", False),
            out=out,
        )
        op.is_valid(*args, **kwargs)
        got = op(*args, **kwargs)
        ref = op.reference(
            parts,
            ref_residual,
            weight,
            _EPS,
            shared=shared,
            scale=scale,
            fp32_wire=fp32_wire,
            swizzled=swizzled,
            matrix_scales=backend == "nvls",
        )
        _compare(comm, cell, (residual, *got), (ref_residual, *ref))
        if out is not None:
            _compare(comm, cell, (out,), (ref[0],))


def test_step5_tp_add(group, runtime):
    comm, _ = group
    op = collectives.tp_add
    for cell in op.CELLS:
        rows = cell.spec["rows"]
        parts = _parts(rows)
        residual = _sign(rows) / 1024
        ref_residual = residual.clone()
        args = (runtime(cell.spec["backend"]), parts[comm.rank], residual)
        op.is_valid(*args)
        _compare(
            comm, cell, (op(*args), residual), (op.reference(parts, ref_residual), ref_residual)
        )


def test_step5_oproj_push(group):
    comm, mapping = group
    op = collectives.oproj_push
    rt = step5_oproj_push.Step5OprojPushRuntime(mapping, max_rows=12)
    rt.warmup()
    # One signed feature per row gives exactly representable dot products.
    weights = []
    for part in _parts(1):
        w = torch.zeros((4096, rt.k), dtype=torch.bfloat16, device="cuda")
        w[:, 0] = part[0]
        weights.append(w.t())
    scale = torch.full((), 8.0, device="cuda")
    for cell in op.CELLS:
        rows = cell.spec["rows"]
        signs = 1 - (torch.arange(rows, device="cuda") % 2) * 2
        x = torch.zeros((rows, rt.k), dtype=torch.bfloat16, device="cuda")
        x[:, 0] = signs
        residual = signs[:, None] * _sign(1) * 0.25
        weight = torch.full((4096,), 0.5, device="cuda")
        ref_residual = residual.clone()
        args = (rt, x, weights[comm.rank], residual, weight, _EPS, scale)
        op.is_valid(*args)
        got = op(*args)
        ref = op.reference([x] * 4, weights, ref_residual, weight, _EPS, scale)
        _compare(comm, cell, (residual, *got), (ref_residual, *ref))


def test_step5_dep_norm(group, runtime):
    comm, _ = group
    op = collectives.dep_norm
    for cell in op.CELLS:
        local = cell.spec["rows"]
        valid = local - comm.rank
        parts = _parts(local * 4)
        shared = parts[comm.rank][comm.rank * local : comm.rank * local + valid]
        residual = shared.float() * 0.5
        ref_residual = residual.clone()
        weight = torch.full((4096,), 0.5, device="cuda")
        rt = runtime(cell.spec["backend"], "dep4")
        args = (rt, parts[comm.rank], shared, residual, weight, _EPS)
        kwargs = dict(local_rows=local, valid_rows=valid)
        op.is_valid(*args, **kwargs)
        got = op(*args, **kwargs)
        ref = op.reference(parts, shared, ref_residual, weight, _EPS, rank=comm.rank, **kwargs)
        _compare(comm, cell, (got, residual), (ref, ref_residual))


def test_step5_dep_gather(group, runtime):
    comm, _ = group
    op = collectives.dep_gather
    rt = runtime("nvlink", "dep4")
    for cell in op.CELLS:
        rows = cell.spec["rows"]
        parts = _parts(rows)
        ids = torch.arange(4 * rows * 8, device="cuda", dtype=torch.int32).reshape(-1, 8)
        scale = torch.full((), 6.0, device="cuda")
        weights = (ids.float() + 1) / 128
        rank_ids = ids.chunk(4)
        rank_weights = weights.chunk(4)
        args = (rt, parts[comm.rank], scale, rank_ids[comm.rank], rank_weights[comm.rank])
        op.is_valid(*args)
        _compare(comm, cell, op(*args), op.reference(parts, scale, rank_ids, rank_weights))

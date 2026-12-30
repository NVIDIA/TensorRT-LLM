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
"""Check the projection dispatch and the Step-5 residual and NVFP4 outputs."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.step5.step5_preview_nvfp4__sm_103__unified import (
    modeling,
)


@pytest.mark.cpu_only
def test_step5_oproj_push_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    """Select only the supported row counts and the linear NVFP4 epilogue."""
    rows, k = 32, 3072
    x = torch.empty((rows + 1, k), device="meta", dtype=torch.bfloat16)
    residual = torch.empty((rows + 1, 4096), device="meta")
    w = torch.empty((4096, k), device="meta", dtype=x.dtype).t()
    norm = torch.empty(4096, device="meta")
    scale = torch.empty((), device="meta")
    layer = SimpleNamespace(o=w, router=object(), gs_in=scale, norm2=norm, tg_meta=())
    outputs = (object(), object(), object())
    push = SimpleNamespace(k=k, compiled={rows: object()}, run=Mock(return_value=outputs))
    core = SimpleNamespace(
        _oproj_push=push,
        _mnnvl_ar=SimpleNamespace(max_rows=512),
        _nvlink=None,
        _nvls_prefill=None,
        dims=SimpleNamespace(hidden=4096),
        eps=1e-5,
        dp_size=1,
    )

    class Fallback(Exception):
        """Stop before the first GPU operation."""

    monkeypatch.setattr(modeling, "step5_bf16_mm", Mock(side_effect=Fallback()))
    inp, res = x[:rows], residual[:rows]
    y, q = modeling._post_attn_norm(core, layer, inp, res)
    assert y is outputs[0] and q == outputs[1:]
    push.run.assert_called_once_with(inp, w, res, norm, core.eps, scale)
    with pytest.raises(Fallback):
        modeling._post_attn_norm(core, layer, x, residual)
    layer.tg_meta = None
    with pytest.raises(Fallback):
        modeling._post_attn_norm(core, layer, inp, res)
    assert push.run.call_count == 1


@pytest.mark.gpu4
@torch.inference_mode()
def test_step5_oproj_push_multicast(monkeypatch: pytest.MonkeyPatch) -> None:
    """Run four MPI ranks on one GB300 tray. Exercise both GEMMs and the slot wrap."""
    from mpi4py import MPI

    from tensorrt_llm._torch.distributed.mnnvl_memory import MnnvlMemory
    from tensorrt_llm._torch.modeling_v2.models.step5.step5_preview_nvfp4__sm_103__unified.kernels import (
        step5_oproj_push as op,
    )
    from tensorrt_llm._torch.modeling_v2.models.step5.step5_preview_nvfp4__sm_103__unified.ops.comm import (
        collectives,
    )
    from tensorrt_llm.mapping import Mapping

    comm = MPI.COMM_WORLD
    if comm.Get_size() != 4 or not torch.cuda.is_available():
        pytest.skip("Requires four MPI ranks on one GB300 tray")
    rank = comm.Get_rank()
    torch.cuda.set_device(rank)
    if not all(comm.allgather(torch.cuda.get_device_capability() == (10, 3))):
        pytest.skip("Requires SM103")
    monkeypatch.delenv("TRTLLM_STEP5_OPROJ_PUSH_LOG", raising=False)
    MnnvlMemory.initialize()
    mapping = Mapping(world_size=4, rank=rank, tp_size=4, gpus_per_node=4)
    runtime = op.Step5OprojPushRuntime(mapping, max_rows=44)
    runtime.warmup()
    baseline = op.Step5MnnvlArRuntime(mapping, max_rows=44)
    scale = torch.full((), 256.0, device="cuda")
    gen = torch.Generator(device="cuda").manual_seed(22)
    residual = torch.randn((44, 4096), generator=gen, device="cuda")
    norm = torch.randn((4096,), generator=gen, device="cuda") * 0.1
    gen.manual_seed(18 + rank)
    x = torch.randn((44, 3072), generator=gen, device="cuda", dtype=torch.bfloat16)
    w = torch.empty((4096, 3072), device="cuda", dtype=x.dtype).normal_(std=0.01, generator=gen).t()
    errors = []
    for rows in (4, 44, 4, 2, 3, *range(8, 44, 4)):
        a = residual[:rows].clone()
        b = a.clone()
        y = collectives.oproj_push(runtime, x[:rows], w, a, norm, 1e-5, scale)
        ref = baseline.ar_rmsnorm_fp4(
            modeling.step5_bf16_mm(x[:rows], w),
            b,
            norm,
            1e-5,
            global_scale=scale,
            write_fp4=True,
        )
        for actual, expected in zip((a, *y), (b, *ref)):
            assert expected is not None
            errors.append((actual.view(torch.uint8) != expected.view(torch.uint8)).sum())
        x.normal_(generator=gen)
    diffs = comm.allgather(torch.stack(errors).tolist())
    assert not any(any(values) for values in diffs), diffs

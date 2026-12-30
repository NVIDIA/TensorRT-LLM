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
"""DSpark draft prep: the forked back-fill projection equals the inline one, under TP on its own all-reduce
workspace and under attention DP (no collective) beside the verify head."""

import os
import pickle
import sys
import traceback
from types import SimpleNamespace
from unittest.mock import patch

import cloudpickle
import pytest
import torch
from mpi4py import MPI
from torch import nn

import tensorrt_llm
from tensorrt_llm._torch.distributed import (
    AllReduce,
    AllReduceFusionOp,
    AllReduceParams,
    AllReduceStrategy,
)
from tensorrt_llm._torch.models.modeling_dspark import (
    DSv4DSparkDraftModel,
    _mxfp8_weight,
    _private_allreduce,
)
from tensorrt_llm._torch.modules.low_m_gemm import mxfp8_lowm_linear
from tensorrt_llm._torch.modules.rms_norm import RMSNorm
from tensorrt_llm._torch.nccl_window_graph import nccl_window_graph_capture
from tensorrt_llm._torch.nccl_window_tensor_scope import discard_nccl_window_tensor_outputs
from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.mapping import Mapping

cloudpickle.register_pickle_by_value(sys.modules[__name__])
MPI.pickle.__init__(cloudpickle.dumps, cloudpickle.loads, pickle.HIGHEST_PROTOCOL)

pytestmark = pytest.mark.threadleak(enabled=False)

HIDDEN, CAPTURES, KV = 1024, 3, 3 * 512


def _fp8(gen, n, k):
    """E4M3 weights with power-of-two 32x32 UE8M0 scales, as the checkpoint stores them."""
    w = torch.randn(n, k, generator=gen, device="cuda") * 0.02
    tiles = w.view(n // 32, 32, k // 32, 32).abs().amax(dim=(1, 3))
    exponent = torch.ceil(torch.log2(tiles / 448.0))
    scale = torch.exp2(exponent).repeat_interleave(32, 0).repeat_interleave(32, 1)
    return (w / scale).to(torch.float8_e4m3fn), torch.exp2(exponent).to(torch.float8_e8m0fnu)


# Pool workers run later tests: restore the environment.
@patch.dict(os.environ)
@torch.inference_mode()
def _check(rank: int, tp_size: int, strategy: str) -> None:
    if strategy == "MNNVL":
        # The MNNVL protocol on one node (fabric memory replaced by POSIX handles).
        os.environ["TLLM_TEST_MNNVL"] = "1"
    mapping = Mapping(
        world_size=tp_size,
        tp_size=tp_size,
        rank=rank,
        gpus_per_node=torch.cuda.device_count(),
    )
    gen = torch.Generator(device="cuda").manual_seed(7)
    main_proj, main_scale = _fp8(gen, HIDDEN, CAPTURES * HIDDEN)
    wkv, wkv_scale = _fp8(gen, KV, HIDDEN)

    model = DSv4DSparkDraftModel.__new__(DSv4DSparkDraftModel)
    nn.Module.__init__(model)
    model.model_config = SimpleNamespace(mapping=mapping)
    stage0 = nn.Module()
    stage0.main_norm = RMSNorm(hidden_size=HIDDEN, eps=1e-6, dtype=torch.bfloat16)
    stage0.main_norm.weight.copy_(
        1 + 0.1 * torch.randn(HIDDEN, generator=gen, device="cuda").bfloat16()
    )
    stage0.self_attn = nn.Module()
    stage0.self_attn.o_b_proj = nn.Module()
    shared = AllReduce(mapping=mapping, strategy=AllReduceStrategy[strategy], dtype=torch.bfloat16)
    stage0.self_attn.o_b_proj.all_reduce = shared
    model.mtp_layers = nn.ModuleList([stage0]).cuda()
    model._cache_main_proj_shard(
        {"mtp.0.main_proj.weight": main_proj.cpu(), "mtp.0.main_proj.scale": main_scale.cpu()},
        32,
        torch.device("cuda"),
    )
    assert model._main_proj_shard is not None
    rows_scale = wkv_scale.view(torch.uint8).repeat_interleave(32, 0)
    model._backfill_wkv_fp8 = (wkv, rows_scale.contiguous())
    model.prep_fork_allreduce = _private_allreduce(shared, 64, HIDDEN)
    assert model.prep_fork_allreduce is not None

    def error(a, b):
        return ((a.float() - b.float()).norm() / b.float().norm()).item()

    captured = torch.randn(40, CAPTURES * HIDDEN, generator=gen, device="cuda").bfloat16()
    rows = torch.arange(12, device="cuda").view(2, 6)
    # one request: its back-fill rows take two tiles on SM107
    one = torch.arange(6, device="cuda").view(1, 6)
    same_kernel = shared.mnnvl_allreduce is not None

    def inline(all_rows=False, req_rows=rows):
        main_x = model.project_captured_rows(captured, req_rows)
        gens, width = req_rows.shape[0], 6 if all_rows else 5
        kv = mxfp8_lowm_linear(
            main_x[:, :width].reshape(gens * width, -1), *model._backfill_wkv_fp8
        )
        assert isinstance(kv, torch.Tensor)
        return main_x, kv.view(gens, width, -1)

    def matches_inline(forked, all_rows=False, req_rows=rows):
        want = inline(all_rows, req_rows)
        if same_kernel:
            return all(torch.equal(a, b) for a, b in zip(forked, want))
        return all(error(a, b) < 1e-2 for a, b in zip(forked, want))

    # The fork on its own workspace, eager and replayed from one graph next to the shared
    # all-reduce on another stream; neither all-reduce disturbs the other. As in the CUDA-graph
    # runner, eager calls release their window outputs, which the owned capture then reuses.
    with discard_nccl_window_tensor_outputs(captured):
        results = [
            matches_inline(model.project_backfill_rows(captured, rows, all_rows=all_rows), all_rows)
            for all_rows in (False, True)
        ]
        results.append(matches_inline(model.project_backfill_rows(captured, one), req_rows=one))
    side = torch.cuda.Stream()
    other = torch.randn(6, HIDDEN, generator=gen, device="cuda").bfloat16()
    params = AllReduceParams(
        fusion_op=AllReduceFusionOp.RESIDUAL_RMS_NORM,
        residual=torch.zeros_like(other),
        norm_weight=stage0.main_norm.weight,
        eps=1e-6,
    )

    def concurrent():
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            forked = model.project_backfill_rows(captured, rows)
        # Whole outputs: the residual may be an NCCL window tensor too.
        reduced = [shared(other, all_reduce_params=params) for _ in range(3)]
        torch.cuda.current_stream().wait_stream(side)
        return forked, reduced

    with discard_nccl_window_tensor_outputs((captured, other)):
        concurrent()
    graph = torch.cuda.CUDAGraph()
    with nccl_window_graph_capture(graph, torch.cuda.graph_pool_handle()):
        forked, reduced = concurrent()
    for _ in range(5):
        captured.copy_(torch.randn(captured.shape, generator=gen, device="cuda").bfloat16())
        other.copy_(torch.randn(other.shape, generator=gen, device="cuda").bfloat16())
        graph.replay()
        with discard_nccl_window_tensor_outputs((captured, other, forked, reduced)):
            eager = model.project_backfill_rows(captured, rows)
            results.append(all(torch.equal(a, b) for a, b in zip(forked, eager)))
            results.append(matches_inline(forked))
            want = shared(other, all_reduce_params=params)[0]
            results.append(all(torch.equal(r[0], want) for r in reduced))
    torch.cuda.synchronize()
    assert all(results), results


@torch.inference_mode()
def _run(tp_size: int, strategy: str) -> bool:
    rank = tensorrt_llm.mpi_rank()
    torch.cuda.set_device(rank)
    try:
        # The default all-reduce may return NCCL-window tensors, whose leases must end in a tensor
        # scope (the model engine provides one); the scope is active only with a CUDA input.
        with discard_nccl_window_tensor_outputs(torch.empty(1, device="cuda")):
            _check(rank, tp_size, strategy)
    except Exception:
        traceback.print_exc()
        raise
    return True


@pytest.mark.skipif(
    torch.cuda.device_count() < 4 or get_sm_version() not in (100, 103, 107),
    reason="needs 4 SM100, SM103 or SM107 GPUs",
)
@pytest.mark.parametrize("strategy", ["AUTO", "MNNVL"])
@pytest.mark.parametrize("mpi_pool_executor", [4], indirect=True)
def test_forked_backfill_projection_matches_inline(mpi_pool_executor, strategy):
    tp_size = mpi_pool_executor.num_workers
    results = mpi_pool_executor.map(_run, *zip(*[(tp_size, strategy)] * tp_size))
    for result in results:
        assert result is True


@pytest.mark.skipif(
    not torch.cuda.is_available() or get_sm_version() not in (100, 103, 107),
    reason="needs an SM100, SM103 or SM107 GPU",
)
@pytest.mark.parametrize("gens, width", [(51, 5), (255, 4)])
@torch.inference_mode()
def test_attention_dp_forked_backfill_matches_the_draft_step(gens, width):
    """Attention DP: the back-fill projection forked on a side stream (eager and CUDA-graph replay on
    new captures) is the draft step's own bonus row and intermediate-row KV, bit for bit."""
    gen = torch.Generator(device="cuda").manual_seed(gens)
    main_proj, main_scale = _fp8(gen, HIDDEN, CAPTURES * HIDDEN)
    model = DSv4DSparkDraftModel.__new__(DSv4DSparkDraftModel)
    nn.Module.__init__(model)
    stage0 = nn.Module()
    stage0.main_norm = RMSNorm(hidden_size=HIDDEN, eps=1e-6, dtype=torch.bfloat16)
    stage0.main_norm.weight.copy_(
        1 + 0.1 * torch.randn(HIDDEN, generator=gen, device="cuda").bfloat16()
    )
    model.mtp_layers = nn.ModuleList([stage0]).cuda()
    model._main_proj_mxfp8 = _mxfp8_weight(main_proj, main_scale, 32)
    assert model._main_proj_mxfp8 is not None and model._main_proj_shard is None
    model._backfill_wkv_weight = (
        torch.randn(KV, HIDDEN, generator=gen, device="cuda") * 0.02
    ).bfloat16()

    captured = torch.empty(gens * width, CAPTURES * HIDDEN, device="cuda", dtype=torch.bfloat16)
    rows = torch.arange(gens * width, device="cuda").view(gens, width)
    accepted = torch.randint(0, width, (gens,), generator=gen, device="cuda")
    main_rows = torch.arange(gens, device="cuda") * width + accepted
    row_index = torch.cat((rows[:, : width - 1], main_rows.unsqueeze(1)), dim=1)

    def draft_step():
        projected = model.project_captured_rows(captured, row_index)
        return projected[:, width - 1], model._project_backfill_kv(projected[:, : width - 1])

    side = torch.cuda.Stream()

    def forked():
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            main_x, kv = model.project_backfill_rows(captured, rows)
        torch.cuda.current_stream().wait_stream(side)
        return main_x.flatten(0, 1).index_select(0, main_rows), kv

    def new_captures():
        captured.copy_(torch.randn(captured.shape, generator=gen, device="cuda").bfloat16())

    new_captures()
    eager = forked()
    assert all(torch.equal(a, b) for a, b in zip(eager, draft_step()))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replayed = forked()
    for _ in range(2):
        new_captures()
        graph.replay()
        want = draft_step()
        torch.cuda.synchronize()
        assert all(torch.equal(a, b) for a, b in zip(replayed, want))

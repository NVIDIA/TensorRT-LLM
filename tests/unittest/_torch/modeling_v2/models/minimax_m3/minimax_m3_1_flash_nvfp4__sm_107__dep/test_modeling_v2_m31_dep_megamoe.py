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
"""MiniMax M3.1 DEP on four Rubin ranks, including eager relaunch and CUDA graph replay."""

import dataclasses
import sys
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2"]
MV2_TESTS = str(Path(__file__).resolve().parents[3])
FAMILY = "tensorrt_llm._torch.modeling_v2.models.minimax_m3"
TARGET = f"{FAMILY}.minimax_m3_1_flash_nvfp4__sm_107__dep"
HIDDEN, INTERMEDIATE, EXPERTS = 6144, 3072, 128
PICKS = (0, 32, 64, 96)
FACTOR = 1.5


def _checkpoint():
    """Activate only column zero. A distinct FC2 multiplier identifies each peer."""
    data = {}
    for proj, n, k, scale in (
        ("w1", INTERMEDIATE, HIDDEN, 2.0),
        ("w3", INTERMEDIATE, HIDDEN, 1.0),
        ("w2", HIDDEN, INTERMEDIATE, 1.0),
    ):
        weight = torch.zeros(n, k // 2, dtype=torch.uint8, device="cuda")
        weight[:, 0] = 0x02  # E2M1 pair (1, 0)
        sf = torch.full((n, k // 16), scale, device="cuda").to(torch.float8_e4m3fn)
        for slot in range(EXPERTS):
            prefix = f"{slot}.{proj}"
            down = proj == "w2"
            data[f"{prefix}.weight"] = weight
            data[f"{prefix}.weight_scale"] = sf
            data[f"{prefix}.weight_scale_2"] = torch.tensor(2.0 ** (slot // 32) if down else 1.0)
            data[f"{prefix}.input_scale"] = torch.tensor(0.5 if down else 1.0)
    return data


def _reference(op, x, padding):
    def expert(slot):
        # One nonzero input column, one repeated quantization block and one
        # output row suffice to compute every element of the full projection.
        up = torch.ones(16, 1, device=x.device)
        down = torch.zeros(1, 16, device=x.device)
        down[0, 0] = 2.0 ** (slot // 32)
        return up * 2, up, down, 2.0

    ids = torch.tensor(PICKS, device=x.device).expand(len(x), -1)
    if padding is not None:
        ids = ids.masked_fill(padding[:, None], -1)
    routed = op.reference(
        x[:, :1],
        ids,
        torch.full(ids.shape, FACTOR / len(PICKS), device=x.device),
        expert,
        clamp=7.0,
        gate_sigmoid_scale=1.702,
        linear_offset=1.0,
        apply_topk_in_fc1=False,
    )
    return (x[:, :1] + routed.bfloat16()).expand_as(x)


def _layer(rank, world):
    from tensorrt_llm.mapping import Mapping

    class Gate(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.e_score_correction_bias = torch.zeros(EXPERTS, dtype=torch.float32)
            self.e_score_correction_bias[list(PICKS)] = torch.arange(4, 0, -1, dtype=torch.float32)

        def forward(self, x):
            # Equal sigmoid scores. The selection bias must not affect their weights.
            return x.new_zeros((len(x), EXPERTS), dtype=torch.float32)

    class Shared(torch.nn.Module):
        def forward(self, x, lora_params=None):
            return x.clone()

    config = SimpleNamespace(
        mapping=Mapping(
            world_size=world,
            rank=rank,
            tp_size=world,
            moe_ep_size=world,
            moe_tp_size=1,
            enable_attention_dp=True,
        ),
        pretrained_config=SimpleNamespace(
            hidden_size=HIDDEN,
            torch_dtype=torch.bfloat16,
            intermediate_size=INTERMEDIATE,
            num_local_experts=EXPERTS,
            num_experts_per_tok=len(PICKS),
            routed_scaling_factor=FACTOR,
            swiglu_limit=7.0,
            swiglu_alpha=1.702,
        ),
        max_num_tokens=128,
        moe_max_num_tokens=64,
    )
    moe = import_module(f"{TARGET}.moe")
    with torch.device(f"cuda:{rank}"):
        layer = moe.DepMoE(config, 3, torch.cuda.Stream(), Gate(), Shared())
        weights = import_module(f"{TARGET}.weights")
        w = weights.ExpertWeights(
            weights.MoEWeightsSpec(HIDDEN, INTERMEDIATE, EXPERTS // world), rank, world, (3,)
        )
    w.load_weights([{f"3.{key}": value for key, value in _checkpoint().items()}])
    layer.padding = import_module(f"{TARGET}.pad_mask").PadMask(rank)
    layer.padding.moe_max_num_tokens = config.moe_max_num_tokens
    return layer, w


def _run_rank(world):
    from tensorrt_llm._torch.moe.custom_ops import cute_dsl_megamoe_custom_op as megamoe_op
    from tensorrt_llm._utils import mpi_allgather, mpi_rank

    with patch.object(sys, "path", [MV2_TESTS, *sys.path]):
        from _validating import validating

    rank = mpi_rank()
    torch.cuda.set_device(rank)
    moe = import_module(f"{TARGET}.moe")
    runner = import_module(f"{FAMILY}.ops.moe.megamoe_local.local_runner")
    op, take_recorded = moe.megamoe_cutedsl_nvfp4, runner.take_recorded_launch
    launches, relaunches, results = [], [], []

    def observe(**kwargs):
        launches.append((kwargs["num_tokens"], kwargs.get("fused_stage") is not None))
        return op(**kwargs)

    def track_recording():
        recorded = take_recorded()
        if recorded is None:
            return None

        def relaunch(**kwargs):
            relaunches.append(True)
            return recorded.compiled(**kwargs)

        return dataclasses.replace(recorded, compiled=relaunch)

    def step(x, counts, slots=None):
        metadata = SimpleNamespace(all_rank_num_tokens=counts, num_contexts=0, num_seqs=len(x))
        spec = None if slots is None else SimpleNamespace(dummy_slot_row=128, batch_slot_ids=slots)
        layer.padding.begin(metadata, spec, len(x))
        try:
            return layer(x, metadata)
        finally:
            layer.padding.end()

    owns_group = not torch.distributed.is_initialized()
    layer, weights = _layer(rank, world)
    graph = prefill_graph = None
    try:
        # A pooled worker may already own providers for a different process group.
        # Keep only this layer's references once the workspace has been bound.
        with patch.object(megamoe_op, "_MEGAMOE_SYMM_PROVIDER_CACHE", {}):
            layer.bind(weights)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with (
            torch.inference_mode(),
            torch.cuda.stream(stream),
            validating(op, moe.route_quant, moe.noaux_tc_op),
            patch.object(moe, "megamoe_cutedsl_nvfp4", observe),
            patch.object(runner, "take_recorded_launch", track_recording),
        ):
            # Change the output extent within a recorded 64-row launch. Idle
            # sources still serve expert requests from the other three ranks.
            for counts in ([37, 0, 9, 25], [61, 0, 2, 7], [71, 0, 1, 7]):
                n = counts[rank]
                x = torch.full((n, HIDDEN), 6.0, device="cuda", dtype=torch.bfloat16)
                # All four row values have exact NVFP4 reconstructions.
                x[rank::5].fill_(0.75)
                x[(rank + 1) % 5 :: 5].fill_(1.5)
                x[(rank + 2) % 5 :: 5].fill_(3.0)
                results.append((x, None, step(x, counts).clone()))
            fastlaunch = len(relaunches)
            # Capture the mask computation too. Replays change both the inputs
            # and which rows may dispatch, without replacing either allocation.
            counts = [37] * world
            x = torch.full((37, HIDDEN), 1.5, device="cuda", dtype=torch.bfloat16)
            slots = torch.arange(37, device="cuda", dtype=torch.int32)
            step(x, counts, slots)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                out = step(x, counts, slots)
            for offset, value in enumerate((0.75, 6.0)):
                x.fill_(value)
                slots.zero_()
                slots[(rank + offset) % 5 :: 5].fill_(128)
                graph.replay()
                results.append((x.clone(), slots == 128, out.clone()))
        with torch.inference_mode(), torch.cuda.stream(stream):
            # Both prefill chunks must use the same symmetric addresses as decode.
            # Different values in each half expose a late read of the first result.
            metadata = SimpleNamespace(
                all_rank_num_tokens=[128] * world, num_contexts=1, num_seqs=1
            )
            x = torch.full((128, HIDDEN), 1.5, device="cuda", dtype=torch.bfloat16)
            x[64:].fill_(3.0)
            bufs = layer.workspace.select_bucket(64).bufs
            base = megamoe_op.Sm100MegaMoENvfp4Runner
            forward = base.forward
            captured = []

            def check_dispatch(
                impl: megamoe_op.Sm100MegaMoENvfp4Runner,
                inputs: list[torch.Tensor],
                *,
                shared_workspace: torch.Tensor,
                **kwargs,
            ) -> None:
                valid = (
                    type(impl) is runner.local_runner_class()
                    and inputs[0].data_ptr() == bufs.activation.data_ptr()
                    and inputs[11].data_ptr() == bufs.combine_output.data_ptr()
                    and shared_workspace.data_ptr() == bufs.shared_workspace.data_ptr()
                )
                # Stop every rank before any peer accesses an invalid region.
                assert all(mpi_allgather(valid))
                if torch.cuda.is_current_stream_capturing():
                    captured.append(True)
                forward(impl, inputs, shared_workspace=shared_workspace, **kwargs)

            compiled = torch.compile(layer, backend="aot_eager", fullgraph=True)
            with patch.object(base, "forward", check_dispatch):
                results.append((x.clone(), None, compiled(x, metadata).clone()))
                prefill_graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(prefill_graph, stream=stream):
                    out = compiled(x, metadata)
            x[:64].fill_(6.0)
            x[64:].fill_(0.75)
            prefill_graph.replay()
            results.append((x, None, out.clone()))
        torch.cuda.synchronize()
    finally:
        if prefill_graph is not None:
            prefill_graph.reset()
        if graph is not None:
            graph.reset()
        if layer.workspace is not None:
            layer.workspace.close()
            layer.workspace = None
        if owns_group and torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()

    # Wait until every collective has finished before checking any rank.
    assert captured == [True, True]
    assert fastlaunch > 0
    n = [71, 0, 1, 7][rank]
    sizes = [[37, 0, 9, 25][rank], [61, 0, 2, 7][rank], (n + 1) // 2, n // 2, 37, 37]
    assert launches == [(rows, rows > 0) for rows in sizes]
    for x, padding, actual in results:
        torch.testing.assert_close(actual, _reference(op, x, padding), rtol=0, atol=0)
    return rank


@pytest.mark.skipif(
    torch.cuda.device_count() < 4 or torch.cuda.get_device_capability() != (10, 7),
    reason="requires 4 GPUs with SM107 peer access",
)
@pytest.mark.threadleak(enabled=False)
@pytest.mark.parametrize("mpi_pool_executor", [4], indirect=True)
def test_m31_moe_across_ranks(mpi_pool_executor):
    import pickle

    import cloudpickle
    from mpi4py import MPI

    cloudpickle.register_pickle_by_value(sys.modules[__name__])
    MPI.pickle.__init__(cloudpickle.dumps, cloudpickle.loads, pickle.HIGHEST_PROTOCOL)
    assert sorted(mpi_pool_executor.map(_run_rank, [4] * 4)) == list(range(4))

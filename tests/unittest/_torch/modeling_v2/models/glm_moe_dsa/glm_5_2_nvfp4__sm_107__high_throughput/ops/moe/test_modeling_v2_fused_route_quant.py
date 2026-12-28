# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GLM's fused routing and quantization, and deferred top-k reduction with RMSNorm."""

from unittest.mock import Mock

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import OpWrapper
from tensorrt_llm._torch.modeling_v2.catalog.moe import megamoe_cutedsl_nvfp4 as catalog
from tensorrt_llm._torch.moe.core.mega_moe.cutedsl import (
    MegaMoeBuffers,
    MegaMoECuteDslWeightView,
    MegaMoeKernel,
    MegaMoeLaunchBucket,
    MegaMoeProblem,
    run_cutedsl_megamoe_nvfp4,
)
from tensorrt_llm._torch.moe.custom_ops import cute_dsl_megamoe_custom_op as op

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2"]
from _validating import validating  # noqa: E402

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7),
    reason="The high-throughput GLM target requires SM107",
)


@pytest.fixture(scope="module")
def route_quant() -> OpWrapper:
    from tensorrt_llm._torch.modeling_v2.models.glm_moe_dsa.glm_5_2_nvfp4__sm_107__high_throughput.ops.moe.route_quant_nvfp4 import (  # noqa: E501
        glm_route_quant_nvfp4,
    )

    return glm_route_quant_nvfp4


def test_route_quant_reference_and_masked_tail(
    route_quant: OpWrapper, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tensorrt_llm._torch.modeling_v2.models.glm_moe_dsa.glm_5_2_nvfp4__sm_107__high_throughput import (  # noqa: E501
        _experts,
    )

    def run(*, bucket: MegaMoeLaunchBucket, **kwargs) -> torch.Tensor:
        # The producer must not touch the symmetric input planes before the shared core owns them.
        assert kwargs["fused_stage"] is not None
        assert not bucket.bufs.activation.any() and not bucket.bufs.activation_sf.any()
        return run_cutedsl_megamoe_nvfp4(bucket=bucket, **kwargs)

    launched = []

    def launch(
        kernel: MegaMoeKernel,
        inputs: MegaMoeBuffers,
        weights: MegaMoECuteDslWeightView,
        n: int,
        deferred: bool,
    ) -> None:
        planes = inputs.topk_weights, inputs.topk_idx_local, inputs.activation, inputs.activation_sf
        launched.append([plane.clone() for plane in planes])

    monkeypatch.setattr(_experts, "_DIRECT_STAGE_TOPK_SLOTS", {})
    monkeypatch.setattr(catalog, "run_cutedsl_megamoe_nvfp4", run)
    for name in ("set_active_megamoe_cute_weight_cache", "set_active_megamoe_cute_buffer_cache"):
        monkeypatch.setattr(op, name, Mock(), raising=False)
    layer = _experts.Glm52MegaMoENvfp4Experts.__new__(_experts.Glm52MegaMoENvfp4Experts)
    torch.nn.Module.__init__(layer)
    layer.fc31_act_scale = layer.dummy_all_reduce = None
    layer.weight_view = Mock()
    layer.fc31_input_scale = torch.nn.Parameter(torch.ones((), device="cuda"), requires_grad=False)
    for cell in route_quant.CELLS:
        rows, k = cell.spec["rows"], cell.spec["topk"]
        cap = 32 if rows <= 32 else 128
        layer.routing = _experts.Glm52Routing(3, 256, k, 1, 1, 2.5)
        problem = MegaMoeProblem(
            world_size=4,
            local_rank=0,
            top_k=k,
            hidden=6144,
            intermediate=2048,
            local_experts=64,
            apply_topk_in_fc1=True,
        )
        kernel = MegaMoeKernel(
            problem, cap, False, op.MegaMoeKernelProperties(0, True, False), launch
        )
        bufs = MegaMoeBuffers(
            activation=torch.zeros(cap, 3072, dtype=torch.uint8, device="cuda"),
            activation_sf=torch.zeros(cap, 384, dtype=torch.uint8, device="cuda"),
            topk_idx_local=torch.zeros(cap, k, dtype=torch.int32, device="cuda"),
            topk_weights=torch.ones(cap, k, device="cuda"),
            combine_output=torch.empty(cap, 1, 6144, dtype=torch.bfloat16, device="cuda"),
            shared_workspace=torch.empty(0, dtype=torch.uint8, device="cuda"),
            peer_offsets=(0, 1, 2, 3),
        )
        bucket = MegaMoeLaunchBucket(kernel, bufs, {}, {})
        # Exact E2M1 values under a unit scale avoid ambiguous midpoint rounding.
        x = torch.tensor([6.0, -3.0, 1.0, 0.5], device="cuda", dtype=torch.bfloat16).repeat(
            rows, 1536
        )
        args = (
            torch.zeros(rows, 256, device="cuda"),
            torch.arange(256, dtype=torch.float32, device="cuda") / 256,
            x,
            torch.ones((), device="cuda"),
            2.5,
        )
        expected = [
            torch.zeros_like(bufs.topk_weights),
            torch.full_like(bufs.topk_idx_local, -1),
            torch.zeros_like(bufs.activation),
            torch.zeros_like(bufs.activation_sf),
        ]
        route_quant.reference(*args, *(t[:rows] for t in expected))
        with validating(route_quant):
            layer._chunk(x, args[0], args[1], bucket, False)
            (outputs,) = launched
            launched.clear()
            if rows == 1:
                # A single truncated row is still contiguous, isolating the scale width check.
                with pytest.raises(AssertionError):
                    route_quant(*args, *(t[:rows] for t in outputs[:-1]), outputs[-1][:rows, :-1])
        for actual, ref in zip(outputs, expected, strict=True):
            torch.testing.assert_close(actual, ref, rtol=0, atol=0)
        other = _experts._direct_routes(bucket, rows + 1)
        assert other is not None
        assert (other[0] == -1).all() and (other[1] == 0).all()


@pytest.mark.parametrize("rows", [1, 7, 20, 56, 60, 120])
@pytest.mark.parametrize("topk", [8, 16])
def test_fused_route_quant_matches_separate_ops(
    route_quant: OpWrapper, rows: int, topk: int
) -> None:
    torch.manual_seed(123)
    scores = torch.randn(rows, 256, dtype=torch.float32, device="cuda")
    bias = torch.randn(256, dtype=torch.float32, device="cuda")
    hidden = torch.randn(rows, 6144, dtype=torch.bfloat16, device="cuda")
    scale = torch.tensor([448.0 * 6.0 / 8.0], dtype=torch.float32, device="cuda")
    values = torch.empty(rows, topk, dtype=torch.float32, device="cuda")
    indices = torch.empty(rows, topk, dtype=torch.int32, device="cuda")
    packed = torch.empty(rows, 6144 // 2, dtype=torch.uint8, device="cuda")
    scales = torch.empty(rows, 6144 // 16, dtype=torch.uint8, device="cuda")

    def fused():
        route_quant(scores, bias, hidden, scale, 2.5, values, indices, packed, scales)

    with validating(route_quant):
        fused()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fused()
    # Replay with new inputs; zeros also exercise routing tie handling.
    for tied in (False, True):
        scores.copy_(torch.zeros_like(scores) if tied else torch.randn_like(scores))
        bias.copy_(torch.zeros_like(bias) if tied else torch.randn_like(bias))
        hidden.copy_(torch.randn_like(hidden))
        graph.replay()
        expected_values, expected_indices = torch.ops.trtllm.noaux_tc_op(
            scores, bias, 1, 1, topk, 2.5
        )
        expected_packed, expected_scales = torch.ops.trtllm.fp4_quantize(
            hidden, scale, 16, False, False
        )
        torch.testing.assert_close(indices, expected_indices, rtol=0, atol=0)
        torch.testing.assert_close(values, expected_values, rtol=0, atol=0)
        torch.testing.assert_close(packed, expected_packed.view(torch.uint8), rtol=0, atol=0)
        torch.testing.assert_close(
            scales.reshape(-1), expected_scales.view(torch.uint8).reshape(-1), rtol=0, atol=0
        )


def test_deferred_topk_add_and_norm() -> None:
    from tensorrt_llm._torch.modeling_v2.models.glm_moe_dsa.glm_5_2_nvfp4__sm_107__high_throughput.ops.moe.topk_reduce_add_rmsnorm import (  # noqa: E501
        glm_topk_reduce_add_rmsnorm as op,
    )

    for cell in op.CELLS:
        rows, k, h = (cell.spec[key] for key in ("rows", "topk", "hidden"))
        rng = torch.Generator(device="cuda").manual_seed(cell.seed_base())

        def rand(*shape):
            return torch.randn(*shape, device="cuda", dtype=torch.bfloat16, generator=rng)

        plane, shared, residual, weight = rand(rows, k, h), rand(rows, h), rand(rows, h), rand(h)
        ref_shared, ref_residual = shared.clone(), residual.clone()
        op.reference(plane, ref_shared, ref_residual, weight, 1e-6, enable_pdl=True)
        with validating(op):
            with pytest.raises(AssertionError, match="alias"):
                op(plane, shared, shared, weight, 1e-6, enable_pdl=True)
            op(plane, shared, residual, weight, 1e-6, enable_pdl=True)
        torch.testing.assert_close(residual, ref_residual, rtol=0, atol=0)
        torch.testing.assert_close(shared, ref_shared)

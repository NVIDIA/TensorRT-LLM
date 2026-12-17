# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check the exact-dtype SM103 draft expert pair on one GPU."""

import pytest
import torch

from tensorrt_llm._torch.custom_ops.trtllm_gen_custom_ops import MxE4m3MxE2m1BlockScaleMoERunner

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="SM103 only",
)


def _draft_inputs(rows: int) -> list[torch.Tensor | None]:
    torch.manual_seed(31)

    def scales(*shape: int) -> torch.Tensor:
        return torch.randint(121, 125, shape, dtype=torch.uint8, device="cuda")

    def packed(*shape: int) -> torch.Tensor:
        return torch.randint(256, shape, dtype=torch.uint8, device="cuda")

    ids = torch.tensor([[4, 5, 7], [6, 5, 8]], device="cuda", dtype=torch.int32)
    return [
        None,
        None,
        torch.randn(rows, 5120, device="cuda").to(torch.float8_e4m3fn),
        scales(rows * 160),
        packed(4, 1280, 2560),
        scales(4, 1280, 160),
        None,
        None,
        None,
        torch.full((4,), 1.5, device="cuda"),
        packed(4, 5120, 320),
        scales(4, 5120, 20),
        None,
        torch.randn(rows, 3, dtype=torch.bfloat16, device="cuda"),
        ids.repeat((rows + 1) // 2, 1)[:rows],
    ]


@pytest.mark.parametrize("rows", [5, 9, 40])
@torch.inference_mode()
def test_draft_moe(monkeypatch: pytest.MonkeyPatch, rows: int) -> None:
    args = _draft_inputs(rows)
    runner = MxE4m3MxE2m1BlockScaleMoERunner(
        128, 3, None, None, 640, 5120, 576, 4, 4, None, 0, 0, do_finalize=False
    )
    tactic = runner.get_runner().get_valid_configs(3, 5120, 640, 4, rows, 5120, 576)[0]
    op = torch.ops.trtllm.dsv4_draft_moe_sm103
    tables = None
    if rows == 5:
        from tensorrt_llm._torch.attention.kernels.blackwell.dspark.draft_routing import (
            dspark_draft_route_mxfp8,
        )

        logits = torch.randn(rows, 128, device="cuda")
        logits[:, 4:9] += 12
        bias = torch.zeros(128, device="cuda")
        x = torch.randn(rows, 5120, device="cuda", dtype=torch.bfloat16)

        args[-1], args[-2], args[2], sf, tables = dspark_draft_route_mxfp8(
            logits, bias, x, 3, 1.5, torch.bfloat16, (4, 4), (8,)
        )
        args[3] = sf.flatten()

    inputs = (
        args[2],
        args[3],
        args[4],
        args[5],
        args[10],
        args[11],
        args[9],
        args[-1],
        args[-2],
        4,
        4,
        None if tables is None else tables[0],
    )
    assert args[3] is not None
    with pytest.raises(NotImplementedError, match="layout"):
        op(args[2], args[3].view(rows, 160), *inputs[2:])

    def run() -> list[torch.Tensor]:
        result = runner.forward(args, routing_tables=tables, routing_tiles=(8,))
        assert isinstance(result, list)
        return result

    def reference() -> list[torch.Tensor]:
        with monkeypatch.context() as patch:
            patch.setattr(torch.ops.trtllm, "dsv4_draft_moe_sm103", None)
            out = runner.forward(args, tactic)
            assert isinstance(out, list)
            return out

    def check(got: list[torch.Tensor]) -> None:
        want = reference()
        ids = args[-1]
        assert ids is not None
        local = (ids >= 4) & (ids < 8)
        perm = got[2]
        if tables is not None:
            assert got[1].shape == (0, 3)
            assert perm.shape == (0, 8)
            perm = tables[0, 0, : rows * 3].view(rows, 3)
        else:
            assert args[-2] is not None
            torch.testing.assert_close(got[1], args[-2])
        assert torch.equal(perm >= 0, local)
        # Expert blocks can permute rows. Compare only live rows in route order.
        actual = got[0][perm[local].long()]
        expected = want[0][want[2][local].long()]
        torch.testing.assert_close(actual, expected)

    with monkeypatch.context() as patch:
        calls = []

        def traced(*inputs: object) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            out = op(*inputs)
            calls.append(bool(out))
            return out

        patch.setattr(torch.ops.trtllm, "dsv4_draft_moe_sm103", traced)
        eager = run()
        assert calls == [True]
        runner.forward(args, tactic)
        assert calls == [True]
    check(eager)
    # Check the metadata for all three outputs with and without a routing table.
    torch.library.opcheck(op.default, inputs, test_utils=("test_faketensor",))
    compiled = torch.compile(op.default, backend="eager", fullgraph=True)
    check(list(compiled(*inputs)))

    # Capture the native kernel even for shapes that use the original runner in graphs.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replay = list(op(*inputs))
    ids = args[-1]
    assert ids is not None
    if tables is None:
        ids[0, 0] = 9
    else:
        assert args[2] is not None
        args[2].zero_()
    graph.replay()
    check(replay)


@pytest.mark.parametrize("weight_index", [4, 10])
@torch.inference_mode()
def test_draft_alignment_fallback(weight_index: int) -> None:
    args = _draft_inputs(9)
    runner = MxE4m3MxE2m1BlockScaleMoERunner(
        128, 3, None, None, 640, 5120, 576, 4, 4, None, 0, 0, do_finalize=False
    )
    expected = runner.forward(args)
    weight = args[weight_index]
    assert weight is not None
    view = weight.new_empty(weight.numel() + 16)[16:].view_as(weight)
    assert view.data_ptr() % 32 == 16
    args[weight_index] = view.copy_(weight)
    with pytest.raises(NotImplementedError, match="alignment"):
        torch.ops.trtllm.dsv4_draft_moe_sm103(
            args[2],
            args[3],
            args[4],
            args[5],
            args[10],
            args[11],
            args[9],
            args[-1],
            args[-2],
            4,
            4,
            None,
        )

    actual = runner.forward(args)
    assert isinstance(actual, list) and isinstance(expected, list)
    live = expected[2] >= 0
    assert torch.equal(actual[2] >= 0, live)
    torch.testing.assert_close(
        actual[0][actual[2][live].long()], expected[0][expected[2][live].long()]
    )


@torch.inference_mode()
def test_draft_tile8_boundaries() -> None:
    # Fill all four warps. Expert 5 crosses both warp and tile boundaries.
    args = _draft_inputs(40)
    ids = args[-1]
    assert ids is not None
    op = torch.ops.trtllm.dsv4_draft_moe_sm103
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _, _, permutation = op(
            args[2],
            args[3],
            args[4],
            args[5],
            args[10],
            args[11],
            args[9],
            ids,
            args[-2],
            4,
            4,
            None,
        )
    for local in (True, False):
        if not local:
            ids.fill_(8)
        graph.replay()
        expected = torch.full_like(ids, -1)
        offset = 0
        for expert in range(4, 8):
            mask = ids == expert
            count = int(mask.sum().item())
            expected[mask] = offset + torch.arange(count, device=ids.device, dtype=ids.dtype)
            offset += (count + 7) // 8 * 8
        assert torch.equal(permutation, expected)


@torch.inference_mode()
def test_draft_minimum_scale() -> None:
    # A single unit input and unit FP4 weights make both FC1 outputs 2^-60.
    # SwiGLU rounds to 2^-121, encoded as E4M3 64 with UE8M0 scale byte 0.
    x = torch.zeros((1, 5120), device="cuda", dtype=torch.float32)
    x[0, 0] = 1
    ids = torch.tensor([[0, 1, 2]], device="cuda", dtype=torch.int32)
    output, _, perm = torch.ops.trtllm.dsv4_draft_moe_sm103(
        x.to(torch.float8_e4m3fn),
        torch.full((160,), 127, device="cuda", dtype=torch.uint8),
        torch.full((1, 1280, 2560), 0x22, device="cuda", dtype=torch.uint8),
        torch.full((1, 1280, 160), 127 - 60, device="cuda", dtype=torch.uint8),
        torch.full((1, 5120, 320), 0x22, device="cuda", dtype=torch.uint8),
        torch.full((1, 5120, 20), 127 + 120, device="cuda", dtype=torch.uint8),
        None,
        ids,
        torch.ones((1, 3), device="cuda", dtype=torch.bfloat16),
        0,
        1,
        None,
    )
    # FC2 sums 576 live products of 2^-121 and 2^120.
    assert perm[0, 0].item() == 0
    torch.testing.assert_close(output[0], torch.full_like(output[0], 288))


@torch.inference_mode()
def test_draft_graph_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    from unittest.mock import Mock

    calls = []

    def projection(name: str):
        def run(*args: object) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            calls.append(name)
            return x.clone(), weights, ids

        return run

    # Only dispatch is under test. The stubs keep the capture independent of expert weights.
    fallback = Mock()
    fallback.run_moe_ext = projection("fallback")
    monkeypatch.setattr(torch.ops.trtllm, "dsv4_draft_moe_sm103", projection("native"))
    for local, rows, captured in ((4, 8, "fallback"), (128, 7, "fallback"), (128, 8, "native")):
        runner = MxE4m3MxE2m1BlockScaleMoERunner(
            128, 3, None, None, 640, 5120, 576, 0, local, None, 0, 0, do_finalize=False
        )
        monkeypatch.setattr(runner, "get_runner", lambda: fallback)
        x = torch.empty((rows, 5120), device="cuda", dtype=torch.float8_e4m3fn)
        ids = torch.empty((rows, 3), device="cuda", dtype=torch.int32)
        weights = torch.empty((rows, 3), device="cuda", dtype=torch.bfloat16)
        inputs: list[torch.Tensor | None] = [None] * 15
        inputs[2], inputs[-1], inputs[-2] = x, ids, weights
        calls.clear()
        runner.forward(inputs)
        with torch.cuda.graph(torch.cuda.CUDAGraph()):
            runner.forward(inputs)
        assert calls == ["native", captured]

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
    op = torch.ops.trtllm.try_dsv4_draft_moe_sm103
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

    # A rejected view must leave the caller's route buffers intact.
    assert args[3] is not None
    assert not op(
        args[2],
        args[3].view(rows, 160),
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

    def run() -> list[torch.Tensor]:
        result = runner.forward(args, routing_tables=tables, routing_tiles=(8,))
        assert isinstance(result, list)
        return result

    def reference() -> list[torch.Tensor]:
        with monkeypatch.context() as patch:
            patch.setattr(torch.ops.trtllm, "try_dsv4_draft_moe_sm103", None)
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
            assert perm.shape == (0, 8)
            perm = tables[0, 0, : rows * 3].view(rows, 3)
        else:
            assert args[-2] is not None
            assert torch.equal(got[1].view(torch.int16), args[-2].view(torch.int16))
        assert torch.equal(perm >= 0, local)
        # Expert blocks can permute rows. Compare every live BF16 word in route order.
        actual = got[0][perm[local].long()]
        expected = want[0][want[2][local].long()]
        assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))

    with monkeypatch.context() as patch:
        calls = []

        def traced(*inputs: object) -> list[torch.Tensor]:
            out = op(*inputs)
            calls.append(bool(out))
            return out

        patch.setattr(torch.ops.trtllm, "try_dsv4_draft_moe_sm103", traced)
        eager = run()
        assert calls == [True]
        runner.forward(args, tactic)
        assert calls == [True]
    check(eager)
    # Exercise the native graph even when the dispatch policy favors a different
    # implementation for this small local expert count.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replay = op(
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
    ids = args[-1]
    assert ids is not None
    if tables is None:
        ids[0, 0] = 9
    else:
        assert args[2] is not None
        args[2].zero_()
    graph.replay()
    check(replay)


@torch.inference_mode()
def test_draft_tile8_boundaries() -> None:
    # Fill all four warps. Expert 5 crosses both warp and tile boundaries.
    rows = 40
    args = _draft_inputs(rows)
    ids = args[-1]
    w1 = args[4]
    assert ids is not None and w1 is not None
    op = torch.ops.trtllm.try_dsv4_draft_moe_sm103

    def run(first: torch.Tensor) -> list[torch.Tensor]:
        return op(
            args[2], args[3], first, args[5], args[10], args[11], args[9], ids, args[-2], 4, 4, None
        )

    unaligned = w1.new_empty(w1.numel() + 16)[16:].view_as(w1)
    assert unaligned.data_ptr() % 32 == 16
    assert not run(unaligned)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _, _, permutation = run(w1)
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

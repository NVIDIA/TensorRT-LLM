# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check the exact-dtype SM103 draft expert pair on one GPU."""

from collections.abc import Callable

import pytest
import torch

from tensorrt_llm._torch.custom_ops.trtllm_gen_custom_ops import MxE4m3MxE2m1BlockScaleMoERunner

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="SM103 only",
)


def _draft_inputs(rows: int, experts: int = 4) -> list[torch.Tensor | None]:
    torch.manual_seed(31)

    def scales(*shape: int) -> torch.Tensor:
        return torch.randint(121, 125, shape, dtype=torch.uint8, device="cuda")

    def packed(*shape: int) -> torch.Tensor:
        return torch.randint(256, shape, dtype=torch.uint8, device="cuda")

    ids = torch.tensor([[4, 5, 7], [6, 5, 8]], device="cuda", dtype=torch.int32)
    ids = ids.repeat((rows + 1) // 2, 1)[:rows]
    if experts == 128:
        # Spread 120 routes over all four warp groups and force accumulator reuse.
        ids = torch.randperm(experts, device="cuda", dtype=torch.int32)[: rows * 3].view(rows, 3)
    return [
        None,
        None,
        torch.randn(rows, 5120, device="cuda").to(torch.float8_e4m3fn),
        scales(rows * 160),
        packed(experts, 1280, 2560),
        scales(experts, 1280, 160),
        None,
        None,
        None,
        torch.full((experts,), 1.5, device="cuda"),
        packed(experts, 5120, 320),
        scales(experts, 5120, 20),
        None,
        torch.randn(rows, 3, dtype=torch.bfloat16, device="cuda"),
        ids,
    ]


def _stable_permutation(ids: torch.Tensor, offset: int, experts: int) -> torch.Tensor:
    expected = torch.full_like(ids, -1)
    start = 0
    for expert in range(offset, offset + experts):
        mask = ids == expert
        count = int(mask.sum().item())
        expected[mask] = start + torch.arange(count, device=ids.device, dtype=ids.dtype)
        start += (count + 7) // 8 * 8
    return expected


@pytest.mark.parametrize("rows", [8, 9, 40])
@torch.inference_mode()
def test_draft_moe(monkeypatch: pytest.MonkeyPatch, rows: int) -> None:
    args = _draft_inputs(rows, 128)
    runner = MxE4m3MxE2m1BlockScaleMoERunner(
        128,
        3,
        None,
        None,
        640,
        5120,
        576,
        0,
        128,
        None,
        0,
        0,
        do_finalize=False,
        sm103_draft_moe=True,
    )
    tactic = runner.get_runner().get_valid_configs(3, 5120, 640, 128, rows, 5120, 576)[0]
    op = torch.ops.trtllm.dsv4_draft_moe_sm103
    tables = None
    next_route = None
    if rows == 8:
        from tensorrt_llm._torch.attention.kernels.blackwell.dspark.draft_routing import (
            dspark_draft_route_mxfp8,
        )

        logits = torch.randn(rows, 128, device="cuda")
        bias = torch.zeros(128, device="cuda")
        x = torch.randn(rows, 5120, device="cuda", dtype=torch.bfloat16)

        args[-1], args[-2], args[2], sf, tables = dspark_draft_route_mxfp8(
            logits, bias, x, 3, 1.5, torch.bfloat16, (0, 128), (8,)
        )
        args[3] = sf.flatten()
        assert tables is not None
        next_route = dspark_draft_route_mxfp8(
            logits.roll(17, 1), bias, x, 3, 1.5, torch.bfloat16, (0, 128), (8,)
        )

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
        0,
        128,
        None if tables is None else tables[0],
    )
    assert args[3] is not None
    with pytest.raises(NotImplementedError, match="layout"):
        op(args[2], args[3].view(rows, 160), *inputs[2:])

    def run() -> list[torch.Tensor]:
        return torch.ops.trtllm.mxe4m3_mxe2m1_block_scale_moe_runner_ext(
            *args[:13],
            128,
            3,
            None,
            None,
            640,
            5120,
            576,
            0,
            128,
            None,
            0,
            0,
            False,
            topk_weights=args[-2],
            topk_ids=args[-1],
            routing_tables=tables,
            routing_tiles=[8],
            cute_fc2_rows=16,
            sm103_draft_moe=True,
        )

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
        assert got[1].shape == (0, 3)
        perm = got[2]
        if tables is not None:
            assert perm.shape == (0, 8)
            perm = tables[0, 0, : rows * 3].view(rows, 3)
        else:
            assert torch.equal(perm, _stable_permutation(ids, 0, 128))
        assert (perm >= 0).all()
        # Expert blocks can permute rows. Compare only live rows in route order.
        actual = got[0][perm.long()]
        expected = want[0][want[2].long()]
        torch.testing.assert_close(actual, expected)

    with monkeypatch.context() as patch:
        calls = []

        def traced(*inputs: object) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            out = op(*inputs)
            calls.append(out[0].shape)
            return out

        patch.setattr(torch.ops.trtllm, "dsv4_draft_moe_sm103", traced)
        eager = run()
        assert calls == [eager[0].shape]
        runner.forward(args, tactic)
        assert calls == [eager[0].shape]
    check(eager)
    # Check the metadata for all three outputs with and without a routing table.
    torch.library.opcheck(op.default, inputs, test_utils=("test_faketensor",))
    compiled = torch.compile(op.default, backend="eager", fullgraph=True)
    check(list(compiled(*inputs)))

    # Replay the same storage with a different routing decision.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replay = list(op(*inputs))
    ids = args[-1]
    assert ids is not None
    if tables is None:
        ids.copy_(ids.roll(1, 0))
    else:
        assert next_route is not None
        changed, weights, _, _, new_tables = next_route
        assert not torch.equal(ids, changed)
        ids.copy_(changed)
        assert args[-2] is not None and new_tables is not None
        args[-2].copy_(weights)
        tables.copy_(new_tables)
    graph.replay()
    check(replay)


def _misaligned_weight(weight: torch.Tensor) -> torch.Tensor:
    view = weight.new_empty(weight.numel() + 16)[16:].view_as(weight)
    assert view.data_ptr() % 32 == 16
    return view.copy_(weight)


@torch.inference_mode()
def test_draft_autotune(monkeypatch: pytest.MonkeyPatch) -> None:
    """Finalized warmup must time both unfinalized candidates and isolate their winner."""
    from tensorrt_llm._torch.autotuner import AutoTuner, autotune

    tuner = AutoTuner()
    monkeypatch.setattr(AutoTuner, "_instance", tuner)
    args = _draft_inputs(10, 128)
    native = torch.ops.trtllm.dsv4_draft_moe_sm103
    calls = []

    def trace(*inputs: object) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        calls.append(tuner.is_tuning_mode)
        return native(*inputs)

    monkeypatch.setattr(torch.ops.trtllm, "dsv4_draft_moe_sm103", trace)

    def run(finalize: bool, opt_in: bool = True) -> list[torch.Tensor]:
        return torch.ops.trtllm.mxe4m3_mxe2m1_block_scale_moe_runner_ext(
            *args[:13],
            128,
            3,
            1,
            1,
            640,
            5120,
            576,
            0,
            128,
            2.5,
            2,
            0,
            finalize,
            topk_weights=args[-2],
            topk_ids=args[-1],
            sm103_draft_moe=opt_in,
        )

    # Use real enumeration, cache lookup and execution. Control only the timing
    # so both possible winners are tested independently of GPU noise.
    def profile(
        *,
        runner: MxE4m3MxE2m1BlockScaleMoERunner,
        inputs: list[torch.Tensor],
        tactic: list[int],
        **kwargs: object,
    ) -> float:
        if tactic == runner.DRAFT_TACTIC:
            assert not runner.do_finalize
            assert kwargs.get("is_profiling") is True
            runner.forward(inputs, tactic, is_profiling=True)
            return 0.5 if prefer_native else 2.0
        return 1.0

    # A cache miss can also launch the native op. Check the actual lookup result.
    choose_one: Callable[..., tuple] = tuner.choose_one
    choices = []

    def record_choice(*inputs: object, **kwargs: object) -> tuple:
        runner, tactic = choose_one(*inputs, **kwargs)
        if isinstance(runner, MxE4m3MxE2m1BlockScaleMoERunner) and not runner.do_finalize:
            choices.append(tactic)
        return runner, tactic

    monkeypatch.setattr(tuner, "choose_one", record_choice)
    monkeypatch.setattr(tuner, "_profile_single_kernel", profile)
    for prefer_native in (True, False):
        tuner.clear_cache()
        calls.clear()
        with autotune(skip_dynamic_tuning_buckets=True):
            run(True)
        assert calls == [True]
        calls.clear()
        run(True)
        ref = run(False, opt_in=False)
        assert not calls
        choices.clear()
        result = run(False)
        assert calls == ([False] if prefer_native else [])
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            replay = run(False)
        assert calls == ([False, False] if prefer_native else [])
        eager_tactic, capture_tactic = choices
        assert eager_tactic == capture_tactic
        if prefer_native:
            assert eager_tactic == MxE4m3MxE2m1BlockScaleMoERunner.DRAFT_TACTIC

            # Alignment can change without changing the cache key.
            weight = args[10]
            assert weight is not None
            args[10] = _misaligned_weight(weight)
            calls.clear()
            choices.clear()
            with autotune(skip_dynamic_tuning_buckets=True):
                repaired = run(False)
            args[10] = weight
            assert choices == [eager_tactic]
            assert calls == [True]
            torch.testing.assert_close(repaired[0][repaired[2].long()], ref[0][ref[2].long()])
        else:
            assert isinstance(eager_tactic, list) and eager_tactic[1] >= 0
        graph.replay()
        for out in (result, replay):
            torch.testing.assert_close(out[0][out[2].long()], ref[0][ref[2].long()])


@pytest.mark.parametrize("weight_index", [4, 10])
@torch.inference_mode()
def test_draft_alignment_fallback(weight_index: int) -> None:
    args = _draft_inputs(9, 128)
    runner = MxE4m3MxE2m1BlockScaleMoERunner(
        128,
        3,
        None,
        None,
        640,
        5120,
        576,
        0,
        128,
        None,
        0,
        0,
        do_finalize=False,
        sm103_draft_moe=True,
    )
    expected = runner.forward(args)
    weight = args[weight_index]
    assert weight is not None
    args[weight_index] = _misaligned_weight(weight)
    with pytest.raises(NotImplementedError, match="alignment"):
        runner.forward(args, runner.DRAFT_TACTIC, is_profiling=True)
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
            0,
            128,
            None,
        )

    assert isinstance(expected, list)
    live = expected[2] >= 0
    stock = runner.get_runner().get_valid_configs(3, 5120, 640, 128, 9, 5120, 576)[0]
    for tactic in ([-1, -1], runner.DRAFT_TACTIC, stock):
        actual = runner.forward(args, tactic)
        assert isinstance(actual, list)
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
        output, _, permutation = op(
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
    graph.replay()
    assert torch.equal(permutation, _stable_permutation(ids, 4, 4))
    runner = MxE4m3MxE2m1BlockScaleMoERunner(
        128, 3, None, None, 640, 5120, 576, 4, 4, None, 0, 0, do_finalize=False
    )
    reference = runner.forward(args)
    assert isinstance(reference, list)
    live = permutation >= 0
    assert torch.equal(live, reference[2] >= 0)
    torch.testing.assert_close(
        output[permutation[live].long()], reference[0][reference[2][live].long()]
    )

    ids.fill_(8)
    graph.replay()
    assert torch.equal(permutation, _stable_permutation(ids, 4, 4))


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

    def projection(name: str) -> Callable[..., tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        def run(*args: object) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            calls.append(name)
            return x.clone(), weights, ids

        return run

    # Only dispatch is under test. The stubs keep the capture independent of expert weights.
    fallback = Mock()
    fallback.run_moe_ext = projection("fallback")
    monkeypatch.setattr(torch.ops.trtllm, "dsv4_draft_moe_sm103", projection("native"))
    for local, rows, captured in (
        (4, 8, "fallback"),
        (128, 7, "fallback"),
        (128, 8, "native"),
        (128, 40, "native"),
        (128, 41, "fallback"),
    ):
        runner = MxE4m3MxE2m1BlockScaleMoERunner(
            128, 3, None, None, 640, 5120, 576, 0, local, None, 0, 0, do_finalize=False
        )
        monkeypatch.setattr(runner, "get_runner", lambda: fallback)
        x = torch.empty((rows, 5120), device="cuda", dtype=torch.float8_e4m3fn)
        ids = torch.empty((rows, 3), device="cuda", dtype=torch.int32)
        weights = torch.empty((rows, 3), device="cuda", dtype=torch.bfloat16)
        inputs: list[torch.Tensor | None] = [None] * 15
        inputs[2], inputs[-1], inputs[-2] = x, ids, weights
        inputs[4] = inputs[10] = torch.empty(32, dtype=torch.uint8, device="cuda")
        calls.clear()
        runner.forward(inputs)
        assert calls == ["fallback"]
        runner.sm103_draft_moe = True
        calls.clear()
        runner.forward(inputs)
        with torch.cuda.graph(torch.cuda.CUDAGraph()):
            runner.forward(inputs)
        assert calls == [captured, captured]

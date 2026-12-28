# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check SM103 CSA2 scheduling against the original 32-head DeepGEMM scorer."""

from unittest.mock import patch as spy

import pytest
import torch

from tensorrt_llm import deep_gemm
from tensorrt_llm._torch.autotuner import AutoTuner, autotune


def _inputs(next_n: int, batch: int, width: int) -> list[torch.Tensor]:
    gen = torch.Generator(device="cuda").manual_seed(361 + next_n)

    def codes(shape: tuple[int, ...], low: int = 0, high: int = 256) -> torch.Tensor:
        return torch.randint(low, high, shape, dtype=torch.uint8, device="cuda", generator=gen)

    pages = batch * (width // 64)
    kv = torch.cat([codes((pages, 4096)), codes((pages, 256), 118, 137)], 1)
    table = torch.randperm(pages, generator=gen, device="cuda", dtype=torch.int32)
    table = table.view(batch, -1).repeat_interleave(next_n, dim=0)[::next_n]
    heads = 32 if next_n == 3 else 64
    rows = next_n * 32 // heads
    q = codes((batch, rows, heads, 64))
    scales = codes((batch, rows, heads, 4), 118, 137).view(torch.int32).squeeze(-1)
    weights = torch.randn(batch * rows, heads, generator=gen, device="cuda")
    lengths = torch.randint(
        width // 2 + next_n, width, (batch,), dtype=torch.int32, device="cuda", generator=gen
    )
    if width % 128:
        # Exercise a final half-tile at the end of a compact table.
        table = table.contiguous()
        lengths[-1] = width
    visible = lengths[:, None] - torch.arange(next_n - 1, -1, -1, dtype=torch.int32, device="cuda")
    sms = torch.cuda.get_device_properties(q.device).multi_processor_count
    schedule = deep_gemm.get_paged_mqa_logits_metadata(lengths[:, None], 64, sms)
    maxima = torch.empty(batch * next_n, ((width + 255) // 256) * 8, device="cuda")
    kv = kv.view(pages, 64, 1, 68)
    return [q, scales, kv, weights, lengths, table, schedule, maxima, visible.flatten()]


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="SM103 FP4 paged MQA tactics",
)
@pytest.mark.parametrize("next_n", [2, 3, 4, 6])
def test_fp4_paged_mqa_tactics(next_n: int, monkeypatch: pytest.MonkeyPatch) -> None:
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import fp4_mqa
    from tensorrt_llm._torch.attention.backends.sparse.csa2.metadata import split_row_logits_heads
    from tensorrt_llm._torch.attention.backends.sparse.csa2.sm103_support import (
        DISABLE_SM103_INDEXER_ENV,
    )

    monkeypatch.setattr(AutoTuner, "_instance", AutoTuner())
    batch, width = 40, 4160 if next_n == 3 else 4096
    inputs = _inputs(next_n, batch, width)
    q, scales, kv, weights, lengths, table, _, maxima, visible = inputs
    # A dot product of 128 ones with two 2**60 scales gives 2**127.
    # Doubling overflows on head 23 but must stay finite on head 24.
    q[0].fill_(0x22)
    sf = scales[0].view(torch.uint8).view(next_n, 32, 4)
    sf.fill_(127)
    sf[1:, 24] = 187
    weights.view(batch, next_n, 32)[0].fill_(0.5)
    pages = kv.view(-1, 4352)
    pages[table[0, :1], :4096] = 0x22
    pages[table[0, :1], 4096:] = 187
    sms = torch.cuda.get_device_properties(q.device).multi_processor_count
    runner = fp4_mqa.Fp4PagedMqaLogitsRunner(q, width)
    causal = visible.view(batch, next_n)
    ref = deep_gemm.fp8_fp4_paged_mqa_logits(
        (q.view(torch.int8).view(batch, next_n, 32, 64), scales.view(batch, next_n, 32)),
        kv,
        weights.view(-1, 32),
        causal,
        table.contiguous(),
        deep_gemm.get_paged_mqa_logits_metadata(causal, 64, sms),
        width,
    ).clone()
    assert ref[1, 0] == 2.0**126
    columns = torch.arange(width, device=q.device)

    def check(logits: torch.Tensor) -> None:
        assert logits.dtype == torch.float32
        live = columns[None, :] < visible[:, None]
        expected = ref.masked_fill(~live, -torch.inf)
        blocks = expected.view(batch * next_n, -1, 32).amax(-1)
        valid_blocks = live.view(batch * next_n, -1, 32).any(-1)
        got = logits.masked_fill(~live, -torch.inf)
        assert torch.equal(got.view(torch.int32), expected.view(torch.int32))
        assert torch.equal(got.topk(2048).indices, expected.topk(2048).indices)
        assert torch.equal(maxima[:, : blocks.size(1)][valid_blocks], blocks[valid_blocks])
        # The next tactic reuses this arena. Poison both outputs to catch missing tiles.
        logits.fill_(torch.nan)
        maxima.fill_(torch.nan)

    valid = runner.get_valid_tactics(inputs, None)
    assert len(valid) == {2: 3, 3: 5, 4: 4, 6: 4}[next_n]
    if next_n in (2, 3):
        floor = -(-256 // next_n)
        args = next_n, 32, floor, width, 512, 0
        assert (
            split_row_logits_heads(next_n, 32, floor - 1, width, 512, 0, q.device, native_rows=True)
            == 0
        )
        assert (
            split_row_logits_heads(next_n, 32, floor, width, 512, 2048, q.device, native_rows=True)
            == 0
        )
        expected = 32 if next_n == 2 else 0
        assert (
            split_row_logits_heads(next_n, 32, floor, 16384, 512, 2048, q.device, native_rows=True)
            == expected
        )
        assert split_row_logits_heads(*args, q.device, native_rows=True) == 32
        assert split_row_logits_heads(*args, q.device) == 0
        assert split_row_logits_heads(*args, torch.device("cpu"), native_rows=True) == 0
        with monkeypatch.context() as patch:
            patch.setenv(DISABLE_SM103_INDEXER_ENV, "1")
            assert runner.get_valid_tactics(inputs, None) == []
            assert split_row_logits_heads(*args, q.device, native_rows=True) == 0
    if next_n == 3:
        from tensorrt_llm._torch.custom_ops import cute_dsl_custom_ops as ops

        small = _inputs(3, 1025, 256)[:7]
        limit = fp4_mqa.Fp4PagedMqaLogitsRunner(small[0], 256)
        assert limit.get_valid_tactics(_inputs(3, 1024, 256)[:7], None) == valid
        assert limit.get_valid_tactics(small, None) == [0, 1, 2]
        with pytest.raises(ValueError, match="schedule capacity"):
            ops.CuteDSLFP4PagedMQALogitsRunner.forward(
                *small, 256, row_heads=32, tactic=limit.configs[3]
            )
    for tactic in valid:
        check(runner(inputs, tactic=tactic))
        if runner.configs[tactic].taper:
            # Grow the last request by one split after capture. Each replay must reset the ticket.
            lengths[-1] -= 256
            causal[-1] -= 256
            dynamic = torch.cuda.CUDAGraph()
            with torch.cuda.graph(dynamic):
                replayed = runner(inputs, tactic=tactic)
            dynamic.replay()
            check(replayed)
            lengths[-1] += 256
            causal[-1] += 256
            dynamic.replay()
            check(replayed)

    lower = fp4_mqa.CuteDSLFP4PagedMQALogitsRunner
    with spy.object(lower, "forward", wraps=lower.forward) as launch:
        check(runner.run(inputs))
        default = runner.configs[{2: 2, 3: 1, 4: 0, 6: 0}[next_n]]
        assert launch.call_args.kwargs["tactic"] == default
    if next_n == 6:
        with spy.object(lower, "forward") as launch:
            fp4_mqa.Fp4PagedMqaLogitsRunner(q, width + 1).run(inputs)
            assert launch.call_args.kwargs["tactic"] == default
    with autotune():
        check(runner.run(inputs))
    tuner = AutoTuner.get()
    assert not tuner.stats.failed_profiling_count.get(runner.op)
    _, selected = tuner.choose_one(runner.op, [runner], runner.tuning_config, inputs)
    assert selected in valid
    for tuning in (False, True):
        graph = torch.cuda.CUDAGraph()
        with spy.object(lower, "forward", wraps=lower.forward) as launch:
            with autotune(tune_mode=tuning), torch.cuda.graph(graph):
                captured = runner.run(inputs)
            assert (
                launch.call_count == 1
                and launch.call_args.kwargs["tactic"] == runner.configs[selected]
            )
        for _ in range(2):
            graph.replay()
            check(captured)
    # Older DeepGEMM wheels lack the first-24-head ReLU patch. Check the
    # overflow side of the boundary directly on a replay with updated scales.
    sf[0, 23] = 187
    graph.replay()
    assert torch.isposinf(captured[0, 0])
    assert captured[1, 0] == 2.0**126

    if next_n == 2:
        # The second row's head 23 is the last doubled head in a packed pair.
        sf[1, 23], sf[1, 24] = 187, 127
        assert torch.isposinf(runner(inputs, tactic=0)[1, 0])
        sf[1, 23], sf[1, 24] = 127, 187
        assert runner(inputs, tactic=0)[1, 0] == 2.0**126


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="SM103 FP4 paged MQA tactics",
)
@pytest.mark.parametrize("width", [64, 192])
def test_partial_tile_page_lookup(width: int) -> None:
    """A read past row zero would fetch row one's zero page into the unmasked half-tile."""
    from tensorrt_llm._torch.attention.backends.sparse.csa2.fp4_mqa import Fp4PagedMqaLogitsRunner

    q, scales, kv, weights, lengths, table = _inputs(2, 2, width)[:6]
    q.fill_(0x22)
    scales.fill_(0x7F7F7F7F)
    weights.fill_(1)
    pages = kv.view(-1, 4352)
    pages[:, :4096] = 0x22
    pages[:, 4096:] = 127
    pages[table[1, :1], :4096] = 0
    assert table.stride() == (width // 64, 1)
    lengths[0] = width
    runner = Fp4PagedMqaLogitsRunner(q, width + 64)
    schedule = deep_gemm.get_paged_mqa_logits_metadata(lengths[:, None], 64, runner.sms)
    logits = runner([q, scales, kv, weights, lengths, table, schedule], tactic=2)
    # The two halves of the final tile must both read the last backed page.
    assert (logits[0, -128:] == 128 * 32).all()

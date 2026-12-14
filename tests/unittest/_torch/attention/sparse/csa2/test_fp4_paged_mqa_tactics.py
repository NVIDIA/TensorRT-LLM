# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check SM103 CSA2 scheduling against the original 32-head DeepGEMM scorer."""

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
    from tensorrt_llm._torch.attention.backends.sparse.csa2.indexer import CSA2Indexer
    from tensorrt_llm._torch.attention.backends.sparse.csa2.metadata import (
        CSA2TrtllmMetadata,
        split_row_logits_heads,
    )
    from tensorrt_llm._torch.attention.backends.sparse.csa2.params import CSA2Layout
    from tensorrt_llm._torch.attention.backends.sparse.csa2.sm103_support import (
        DISABLE_SM103_INDEXER_ENV,
    )
    from tensorrt_llm._torch.attention.kernels.blackwell.paged_mqa_logits.fp4_paged_mqa_logits import (
        Fp4PagedMqaLogitsRunner,
    )

    monkeypatch.setattr(AutoTuner, "_instance", AutoTuner())
    batch, width = 40, 4160 if next_n == 3 else 4096
    inputs = _inputs(next_n, batch, width)
    q, scales, kv, weights, lengths, table, schedule, maxima, visible = inputs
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
    runner = Fp4PagedMqaLogitsRunner(q.shape[2], q.shape[1], width, sms, True)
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
    live = torch.arange(width, device="cuda")[None, :] < visible[:, None]
    ref.masked_fill_(~live, -torch.inf)
    top = ref.topk(2048).indices
    blocks = ref.view(batch * next_n, -1, 32).amax(-1)
    valid_blocks = live.view(batch * next_n, -1, 32).any(-1)

    def check(logits: torch.Tensor) -> None:
        assert logits.dtype == torch.float32
        got = logits.masked_fill(~live, -torch.inf)
        assert torch.equal(got.view(torch.int32), ref.view(torch.int32))
        assert torch.equal(got.topk(2048).indices, top)
        assert torch.equal(maxima[:, : blocks.size(1)][valid_blocks], blocks[valid_blocks])
        # The next tactic reuses this arena. Poison both outputs to catch missing tiles.
        logits.fill_(torch.nan)
        maxima.fill_(torch.nan)

    valid = runner.get_valid_tactics(inputs, None)
    assert len(valid) == {2: 3, 3: 5, 4: 4, 6: 4}[next_n]
    if next_n in (2, 3):
        args = next_n, 32, batch, width, 512, 2048
        assert split_row_logits_heads(*args) == 0
        assert split_row_logits_heads(*args, device=torch.device("cpu")) == 0
        with monkeypatch.context() as patch:
            patch.setenv(DISABLE_SM103_INDEXER_ENV, "1")
            assert runner.get_valid_tactics(inputs, None) == []
            assert split_row_logits_heads(*args, device=q.device) == 0
    for tactic in valid:
        check(runner(inputs, tactic=tactic))
        if runner.configs()[tactic].v4_dws != "0":
            # Replay must reset the dynamic tail ticket even if tuning
            # ultimately selects a static schedule.
            dynamic = torch.cuda.CUDAGraph()
            with torch.cuda.graph(dynamic):
                replayed = runner(inputs, tactic=tactic)
            for _ in range(2):
                dynamic.replay()
                check(replayed)

    metadata = CSA2TrtllmMetadata(max_num_requests=batch, max_num_tokens=batch * next_n)
    metadata.csa2_indexer_next_n = next_n
    metadata.csa2_indexer_split_heads = split_row_logits_heads(
        next_n, 32, batch, width, 512, 2048, device=q.device
    )
    assert metadata.csa2_indexer_split_heads == 32
    metadata.csa2_indexer_k_cache = kv
    metadata.csa2_indexer_request_context = lengths
    metadata.csa2_indexer_block_table = table.repeat_interleave(next_n, dim=0)
    metadata.csa2_indexer_scheduler_metadata = schedule
    metadata.csa2_indexer_max_seq_len = width
    metadata.csa2_indexer_visible_lengths = visible
    indexer = CSA2Indexer(CSA2Layout((1,), (0,), (0,)), 0, 32, 128)

    def production() -> torch.Tensor:
        return indexer._paged_mqa_logits(
            metadata,
            q.view(-1, 1, 32, 64),
            weights.view(-1, 32),
            scales.view(-1, 1, 32),
            block_max=maxima,
        )

    check(production())
    with autotune():
        check(production())
    _, selected = AutoTuner.get().choose_one(runner.op, [runner], runner.tuning_config, inputs)
    assert selected in valid
    # A capture nested in a tuning scope must also use the cached winner.
    observed = []
    forward = Fp4PagedMqaLogitsRunner.forward

    def record(self, tensors, *, tactic=-1, **kwargs):
        observed.append(tactic)
        return forward(self, tensors, tactic=tactic, **kwargs)

    monkeypatch.setattr(Fp4PagedMqaLogitsRunner, "forward", record)
    for tuning in (False, True):
        graph = torch.cuda.CUDAGraph()
        with autotune(tune_mode=tuning), torch.cuda.graph(graph):
            captured = production()
        for _ in range(2):
            graph.replay()
            check(captured)
    assert observed == [selected, selected]
    # Older DeepGEMM wheels lack the first-24-head ReLU patch. Check the
    # overflow side of the boundary directly on a replay with updated scales.
    sf[0, 23] = 187
    graph.replay()
    assert torch.isposinf(captured[0, 0])
    assert captured[1, 0] == 2.0**126

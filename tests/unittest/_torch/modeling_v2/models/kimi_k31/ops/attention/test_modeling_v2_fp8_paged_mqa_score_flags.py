# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FP8 paged MQA score flags and counter reset across CUDA graph replay."""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.cute_dsl_fp8_paged_mqa_logits import (
    cute_dsl_fp8_paged_mqa_logits,
    logits_row_stride,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.fp8_paged_mqa_score_flags import (
    fp8_paged_mqa_score_flags as flags_op,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.paged_mqa_schedule import (
    paged_mqa_schedule,
)

__extra_import_path__ = ["../../../..", ".", "../.."]
import _k31_dsa_inputs as inputs  # noqa: E402
from _k31_utils import on_sm  # noqa: E402
from _validating import certifying  # noqa: E402,F401


def _args(lengths, seed, max_context_len):
    generator = torch.Generator().manual_seed(seed)
    batch = len(lengths)
    q = inputs.queries(batch * 6, "randn", generator).view(batch, 6, 32, 128)
    weights = inputs.weights(batch * 6, "randn", generator)
    kv, table = inputs.paged_cache(lengths, 64, "randn", generator, page_stride_pad=256)
    context = torch.tensor(lengths, device="cuda", dtype=torch.int32)
    schedule = torch.empty((inputs.num_sms() + 1, 2), device="cuda", dtype=torch.int32)
    paged_mqa_schedule(context[:, None], 64, inputs.num_sms(), schedule)
    storage = torch.full((batch * 6, logits_row_stride(max_context_len)), -123.0, device="cuda")
    return q, kv, weights, context, table, schedule, max_context_len, storage


def _check_scores(args, expected, lengths):
    storage = args[-1]
    for req, length in enumerate(lengths):
        rows = slice(req * 6, (req + 1) * 6)
        actual = storage[rows, :length]
        ref = expected[rows, :length]
        assert torch.equal(actual.view(torch.int32), ref.view(torch.int32))
        flagged = (
            ~torch.isfinite(ref)
            | (ref.view(torch.int32) == -2147483648)
            | ((ref != 0) & (ref.abs() < torch.finfo(torch.float32).tiny))
        ).any()
        assert (storage[rows, -2].view(torch.int32) == length).all()
        assert (storage[rows, -1].view(torch.int32) == flagged).all()


@on_sm(103)
@pytest.mark.parametrize("cell", flags_op.CELLS, ids=lambda c: c.why)
def test_score_flags_cell_and_replay(cell, certifying):  # noqa: F811
    certifying(flags_op)
    lengths = cell.spec["lengths"]
    args = _args(lengths, inputs.seed_of(cell), max(lengths))
    q, kv, weights, context, table, schedule, limit, storage = args
    ref_storage = torch.empty_like(storage)
    ref_view = ref_storage[:, :limit]
    counters = torch.full((2, 257), 43, dtype=torch.int32, device=q.device)

    def native():
        return cute_dsl_fp8_paged_mqa_logits(
            q, kv, weights, context, table, schedule, limit, 1, None, ref_view
        )

    output = flags_op(*args, counters)
    ref64 = flags_op.reference(*args, counters)
    native()
    _check_scores(args, ref_view, lengths)
    causal = (
        torch.arange(limit, device=q.device)[None, :]
        < (context.repeat_interleave(6) - 5 + torch.arange(len(lengths) * 6, device=q.device) % 6)[
            :, None
        ]
    )
    torch.testing.assert_close(output[causal], ref64[causal], atol=6e-4, rtol=5e-5)
    assert output.data_ptr() == storage.data_ptr()
    assert (counters.view(-1)[:512] == 0).all() and (counters.view(-1)[512:] == 43).all()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        flags_op(*args, counters)
    weights[0].zero_()
    native()
    graph.replay()
    _check_scores(args, ref_view, lengths)
    assert (storage[0, : lengths[0]].view(torch.int32) == 0).all()
    assert (storage[:6, -1].view(torch.int32) == 0).all()

    # A negative scale on a zero-valued query creates an exact negative zero on one real key.
    raw_cache = kv.view(kv.shape[0], -1).view(torch.int32)
    raw_cache[table[0, 0].long(), 64 * 128 // 4] = -2147483648
    if len(lengths) > 1:
        q.view(torch.uint8)[-1, 4, 0, 0] = 0x7F
    counters.fill_(72)
    storage.fill_(float("nan"))
    native()
    graph.replay()
    _check_scores(args, ref_view, lengths)
    assert storage[0, 0].view(torch.int32).item() == -2147483648
    assert (storage[:6, -1].view(torch.int32) == 1).all()
    assert (counters.view(-1)[:512] == 0).all() and (counters.view(-1)[512:] == 72).all()

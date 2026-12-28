# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A single forward mask controls routed rows and the LC2 KV length view."""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2._router_index import NoTarget

try:
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__dep import (  # noqa: E501
        lc2_decode,
        pad_mask,
    )
except NoTarget as exc:
    pytest.skip(str(exc), allow_module_level=True)
pytestmark = pytest.mark.cpu_only

ROWS = 8
DUMMY = 9


def _layer(moe_max_num_tokens: int) -> SimpleNamespace:
    return SimpleNamespace(
        block_sparse_moe=SimpleNamespace(
            local=True, moe_max_num_tokens=moe_max_num_tokens, padding=None
        )
    )


def _metadata(slots, dummy=DUMMY, num_contexts=0, counts=None):
    spec = SimpleNamespace(
        batch_slot_ids=torch.tensor(slots), dummy_slot_row=dummy, is_ragged_verify=False
    )
    return SimpleNamespace(
        num_contexts=num_contexts, num_seqs=len(slots), all_rank_num_tokens=counts
    ), spec


def test_the_mask_marks_the_padding_requests_rows():
    state = pad_mask.PadMask()
    attn, spec = _metadata([3, DUMMY, DUMMY, 1])
    state.begin(attn, spec, 4 * ROWS)
    expected = torch.tensor([0, 1, 1, 0], dtype=torch.uint8).repeat_interleave(ROWS)
    assert state.mask.dtype == torch.uint8
    assert torch.equal(state.mask, expected)
    state.end()
    assert state.mask is None


@pytest.mark.parametrize(
    "case", ["context", "uneven", "empty", "unpublished", "no_spec", "no_attn"]
)
def test_no_mask_outside_a_uniform_generation_step(case: str) -> None:
    attn, spec = _metadata(
        [3, DUMMY, DUMMY, 1],
        dummy=0 if case == "unpublished" else DUMMY,
        num_contexts=1 if case == "context" else 0,
    )
    # A context must disqualify the step even when the generation rows divide evenly.
    num_tokens = (attn.num_seqs - attn.num_contexts) * ROWS
    if case == "empty":
        num_tokens = 0
    elif case == "uneven":
        num_tokens += 1
    state = pad_mask.PadMask()
    state.begin(
        None if case == "no_attn" else attn,
        None if case == "no_spec" else spec,
        num_tokens,
    )
    assert state.mask is None
    assert state.requests is None


@pytest.mark.parametrize("counts", [[16], [8, 16, 8, 16]])
def test_a_launch_of_the_mask_rows_takes_it_and_others_take_none(counts):
    layer = _layer(moe_max_num_tokens=16)
    state = pad_mask.PadMask(rank=1)
    assert pad_mask.install([layer], state) == (1, None)
    state.lc2_layers = 1
    attn, spec = _metadata([DUMMY, 2], counts=counts)
    state.begin(attn, spec, 2 * ROWS)
    assert state.lc2_seq_lens(torch.tensor([8, 300])).tolist() == [0, 300]
    assert state.mask is not None
    padding = layer.block_sparse_moe.padding
    assert padding.for_rows(2 * ROWS) is state.mask
    assert padding.for_rows(2 * ROWS + 1) is None
    state.end()
    assert padding.for_rows(2 * ROWS) is None


@pytest.mark.parametrize(
    "num_tokens,counts",
    [
        pytest.param(32, [32, 32, 64, 32], id="peer-chunking"),
        pytest.param(32, [32, 24, 32, 32], id="adp-padding"),
        pytest.param(32, [32, 0, 32, 32], id="idle-rank"),
        pytest.param(64, None, id="chunking-without-counts"),
    ],
)
def test_partial_launch_disables_both_moe_mask_and_lc2_skip(
    num_tokens: int, counts: list[int] | None
) -> None:
    state = pad_mask.PadMask(rank=1)
    assert pad_mask.install([_layer(64), _layer(32), _layer(64)], state) == (3, None)
    state.lc2_layers = 1
    attn, spec = _metadata([DUMMY, *range(1, num_tokens // ROWS)], counts=counts)
    seq_lens = torch.full((attn.num_seqs,), 8, dtype=torch.int32)
    state.begin(attn, spec, num_tokens)

    assert state.mask is None
    assert state.lc2_seq_lens(seq_lens) is seq_lens


def _armed(slots, lc2_layers=2):
    state = pad_mask.PadMask()
    state.lc2_layers = lc2_layers
    attn, spec = _metadata(slots)
    state.begin(attn, spec, len(slots) * ROWS)
    return state


def test_lc2_reads_zero_kv_for_the_padding_requests_once_per_forward():
    state = _armed([3, DUMMY, DUMMY, 1])
    seq_lens = torch.tensor([100, 8, 8, 50], dtype=torch.int32)
    lens = state.lc2_seq_lens(seq_lens)
    assert lens.dtype == torch.int32 and lens.is_contiguous()
    assert lens.tolist() == [100, 0, 0, 50]
    assert seq_lens.tolist() == [100, 8, 8, 50]
    assert state.lc2_seq_lens(seq_lens) is lens
    state.end()
    assert state.lc2_seq_lens(seq_lens) is seq_lens


def test_a_taken_lc2_call_reads_the_masked_lengths(monkeypatch):
    calls = []
    monkeypatch.setattr(lc2_decode, "lc2_op", lambda: lambda *args: calls.append(args))
    monkeypatch.setattr(lc2_decode, "decline_reason", lambda *args: None)
    monkeypatch.setattr(pad_mask, "LC2_PAD_SKIP", True)
    monkeypatch.setattr(lc2_decode, "_PAD_ROWS", None)
    state = pad_mask.PadMask()
    pad_mask.arm_lc2(state, 1, 1)
    attn, spec = _metadata([DUMMY, 2])
    state.begin(attn, spec, 2 * ROWS)
    q = torch.zeros((2 * ROWS, 64, 128), dtype=torch.float8_e4m3fn)
    out = torch.zeros((2 * ROWS, 64, 128), dtype=torch.bfloat16)
    seq_lens = torch.tensor([8, 300], dtype=torch.int32)
    lc2_decode.dep_lc2_decode(
        q, None, None, None, None, seq_lens, sm_scale=1.0, output=out, decode_query_len=8
    )
    assert calls[0][9].tolist() == [0, 300]

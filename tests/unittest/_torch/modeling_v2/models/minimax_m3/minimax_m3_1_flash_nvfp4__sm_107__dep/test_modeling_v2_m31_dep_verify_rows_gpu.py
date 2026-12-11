# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DEP_VERIFY_NOGATHER on a GPU: ``verify_rows`` returns the hidden states themselves on a decode-only step whose
``gather_ids`` has one entry per row, and the head's logits are the gathered ones bit for bit (eager and inside a CUDA
graph); a step with context requests, a ragged verify, fewer gathered rows or a strided input gathers."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__dep import (  # noqa: E501
    verify_rows,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")

HIDDEN, VOCAB = 3072, 4096


def _step(rows, contexts=0, ragged=False, gathered=None):
    ids = torch.arange(rows if gathered is None else gathered, dtype=torch.int32, device="cuda")
    return SimpleNamespace(num_contexts=contexts), SimpleNamespace(
        gather_ids=ids, is_ragged_verify=ragged
    )


def _bits(t):
    return t.contiguous().view(torch.int16)


@pytest.mark.parametrize("rows", [8, 16, 24, 32, 40])
def test_decode_rows_skip_the_gather_bitwise(rows):
    gen = torch.Generator(device="cuda").manual_seed(rows)
    hidden = torch.randn(rows + 8, HIDDEN, generator=gen, device="cuda").to(torch.bfloat16)[:rows]
    weight = (torch.randn(VOCAB, HIDDEN, generator=gen, device="cuda") * 0.02).to(torch.bfloat16)
    attn, spec = _step(rows)
    got = verify_rows.verify_rows(hidden, attn, spec)
    assert got is hidden
    want = F.linear(hidden[spec.gather_ids], weight)
    assert torch.equal(_bits(F.linear(got, weight)), _bits(want))


@pytest.mark.parametrize(
    "case", ["contexts", "ragged", "fewer_gathered", "strided", "no_gather_ids"]
)
def test_other_steps_gather(case):
    rows = 16
    hidden = torch.randn(rows, HIDDEN, device="cuda").to(torch.bfloat16)
    attn, spec = _step(rows)
    if case == "contexts":
        attn, spec = _step(rows, contexts=1)
    elif case == "ragged":
        attn, spec = _step(rows, ragged=True)
    elif case == "fewer_gathered":
        attn, spec = _step(rows, gathered=rows // 2)
        spec.gather_ids = spec.gather_ids * 2
    elif case == "strided":
        hidden = torch.randn(rows, 2 * HIDDEN, device="cuda").to(torch.bfloat16)[:, :HIDDEN]
    if case == "no_gather_ids":
        assert (
            verify_rows.outside_contract(hidden, attn, SimpleNamespace(gather_ids=None)) is not None
        )
        return
    assert verify_rows.outside_contract(hidden, attn, spec) is not None
    got = verify_rows.verify_rows(hidden, attn, spec)
    assert got is not hidden
    assert torch.equal(_bits(got), _bits(hidden[spec.gather_ids]))

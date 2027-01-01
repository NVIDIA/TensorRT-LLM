# SPDX-FileCopyrightText: Copyright (c) 2026-2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
"""Reference comparisons for Ergo's mixed global E4M3 cache and BF16 attention."""

import pytest
import torch

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.modeling_v2.models.ergo.kernels.paged_verify_launch import VerifyPlan
from tensorrt_llm._torch.modeling_v2.models.ergo.ops.attention import context_scratch as scratch
from tensorrt_llm._torch.modeling_v2.models.ergo.ops.attention.mixed_kv_append import (
    ContextRows,
    MixedAppendPlan,
    mixed_kv_append,
)
from tensorrt_llm._torch.modeling_v2.models.ergo.ops.attention.paged_context_read import (
    ContextReadPlan,
    ContextRequest,
    paged_context_read,
)
from tensorrt_llm._torch.modeling_v2.models.ergo.ops.attention.paged_generation_read import (
    GenerationReadPlan,
    paged_generation_read,
)
from tensorrt_llm._torch.modeling_v2.models.ergo.ops.attention.paged_global_verify import (
    paged_global_verify,
)
from tensorrt_llm._torch.modeling_v2.models.ergo.ops.attention.verify_kv_append import (
    verify_kv_append,
)

__extra_import_path__ = ["../../../.."]
from _validating import certifying  # noqa: E402,F401


@pytest.fixture(scope="module")
def device() -> torch.device:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3):
        pytest.skip("Ergo mixed attention requires SM103")
    return torch.device("cuda", torch.cuda.current_device())


@pytest.fixture(scope="module")
def plans(
    device: torch.device,
) -> tuple[ContextReadPlan, dict[int, VerifyPlan | GenerationReadPlan]]:
    context = ContextReadPlan.prepare(device)
    pdl = get_env_enable_pdl()
    return context, {
        1: VerifyPlan.prepare(device, 3, enable_pdl=pdl),
        2: GenerationReadPlan.prepare(context, enable_pdl=pdl),
    }


def _paged_inputs(cell, device, rows, heads, lengths):
    """Independent physical K/V maps in a strided table with invalid unused slots."""
    rng = torch.Generator().manual_seed(cell.seed_base())
    # Even a fully padded batch has a table with invalid page IDs.
    batch, cols = len(lengths), max(1, (max(lengths) + 31) // 32)
    table = torch.full((batch + 1, 2, cols + 2), -1, dtype=torch.int32)
    table[1:, :, :cols] = torch.randperm(2 * batch * cols, generator=rng).view(batch, 2, cols)
    for i, n in enumerate(lengths, 1):
        table[i, :, (n + 31) // 32 :] = -1
    pages = torch.randn(2 * batch * cols, heads, 32, 128, generator=rng)
    qkv = torch.randn(rows, heads * 1280 + 8, generator=rng)
    return (
        qkv.to(device=device, dtype=torch.bfloat16)[:, :-8],
        pages.to(device=device, dtype=torch.float8_e4m3fn),
        table.to(device)[1:, :, :cols],
        torch.tensor(lengths, device=device, dtype=torch.int32),
    )


@pytest.mark.parametrize("cell", scratch.gather_context_pages.CELLS, ids=lambda c: c.why)
def test_gather_context_pages(cell, device, certifying):  # noqa: F811
    op = scratch.gather_context_pages
    certifying(op)
    heads = cell.spec.get("kv_heads", 2)
    # Include both signed zeros and subnormals, excluding NaN payloads.
    data = torch.arange(12 * heads * 32 * 128, device=device).byte().view(12, heads, 32, 128)
    data += torch.arange(12, device=device, dtype=torch.uint8)[:, None, None, None]
    data[(data & 127) == 127] = 1
    table = torch.arange(12, device=device, dtype=torch.int32).view(3, 2, 2).flip(0)
    desc = torch.tensor(cell.spec["gather"], device=device, dtype=torch.int32)
    scratch_kv = scratch.ScratchContextReader.prepare(device, 4, kv_heads=heads).kv
    keys, values = scratch_kv.fill_(-111).unbind()
    args = data.view(torch.float8_e4m3fn), table, desc, 2, keys, values
    op.is_valid(*args)
    with pytest.raises(AssertionError):
        op.is_valid(*args[:-1], keys)
    with pytest.raises(AssertionError):
        op.is_valid(*args[:-1], scratch_kv.flatten(0, 1)[1:5])
    expected = op.reference(*args)
    for actual, ref in zip(op(*args), expected, strict=True):
        assert torch.equal(actual.view(torch.int16), ref.view(torch.int16))


@pytest.mark.parametrize("cell", scratch.bf16_context_read.CELLS, ids=lambda c: c.why)
def test_bf16_context_read(cell, device, certifying):  # noqa: F811
    op = scratch.bf16_context_read
    certifying(op)
    heads = cell.spec.get("kv_heads", 2)
    rows, start = [], 0
    for n, length in zip(cell.spec["queries"], cell.spec["kv"], strict=True):
        rows.append(ContextRows(start, n, length))
        start += n
    (group,) = scratch.plan_groups(tuple(rows), frozenset(), 4, 152, kv_heads=heads)
    (call,) = scratch.PreparedScratchGroup.prepare(
        group, device, capacity=4, enable_pdl=False
    ).calls
    buffers = scratch.ScratchContextReader.prepare(device, 4, kv_heads=heads)
    rng = torch.Generator().manual_seed(789)
    for dst in buffers.kv.unbind():
        dst.copy_(torch.randn(dst.shape, generator=rng).to(torch.float8_e4m3fn).bfloat16())
    q = torch.randn(start, 8 * heads, 128, generator=rng).bfloat16().to(device)
    args = buffers, call, q, torch.full_like(q, torch.nan)
    assert torch.equal(call.table[:, 1], call.table[:, 0] + buffers.kv.size(1))
    expected = op.reference(*args)
    torch.testing.assert_close(op(*args), expected, atol=0.012, rtol=0.012)


@pytest.mark.parametrize(
    "op,cell",
    [pytest.param(op, c, id=c.why) for op in (mixed_kv_append, verify_kv_append) for c in op.CELLS],
)
def test_kv_append(op, cell, device, certifying):  # noqa: F811
    certifying(op)
    spec = cell.spec
    width = spec.get("width", 9)
    queries, kv = spec.get("queries", ()), spec.get("kv", ())
    gen = spec.get("gen", spec.get("lengths"))
    heads = spec.get("kv_heads", 2 if op is mixed_kv_append else 1)
    rows = sum(queries) + width * len(gen)
    qkv, pages, table, lengths = _paged_inputs(cell, device, rows, heads, kv + gen)
    # Test E4M3 saturation and ties at both rounding directions.
    qkv[:, heads * 1024 : heads * 1024 + 4] = qkv.new_tensor([512, -512, 1.0625, 1.1875])
    before = qkv.clone()
    args, kwargs = (qkv, pages, table, lengths), {"width": width}
    if op is mixed_kv_append:
        if queries:
            plan = MixedAppendPlan.prepare(
                queries,
                kv,
                generations=len(gen),
                generation_width=width,
                device=device,
            )
            lengths[: len(kv)] += 8  # Reserved device lengths exceed the logical context lengths.
        else:
            plan = MixedAppendPlan.generation_only(width, lengths)
        args, kwargs = (plan, *args), {}
    expected = op.reference(*args, **kwargs)
    assert op(*args, **kwargs) is pages
    assert torch.equal(pages.view(torch.uint8), expected.view(torch.uint8))
    assert torch.equal(qkv, before)


@pytest.mark.parametrize(
    "op,cell",
    [
        pytest.param(op, c, id=c.why)
        for op in (paged_context_read, paged_generation_read, paged_global_verify)
        for c in op.CELLS
    ],
)
def test_paged_attention(op, cell, device, plans, certifying):  # noqa: F811
    certifying(op)
    context, generation = plans
    spec = cell.spec
    heads = spec.get("kv_heads", 1 if op is paged_global_verify else 2)
    width = spec.get("width", 9)
    lengths = (spec["length"],) if op is paged_context_read else spec["lengths"]
    rows = spec.get("rows", len(lengths) * width)
    qkv, pages, table, lens = _paged_inputs(cell, device, rows, heads, lengths)
    q = qkv[:, : heads * 1024].view(rows, heads * 8, 128)
    out = torch.full(q.shape, torch.nan, device=device, dtype=q.dtype)
    plan = context if op is paged_context_read else generation[heads]
    kwargs = {}
    if op is paged_global_verify:
        out = out.flatten(1)
        args = plan, qkv, out, pages, table, lens
        kwargs = {"width": width}
        expected_pages = verify_kv_append.reference(qkv, pages, table, lens, width=width)
    else:
        expected_pages = pages.clone()
        if op is paged_context_read:
            args = plan, ContextRequest.prepare(**spec, device=device), q, out, pages, table[0]
        else:
            args = plan, width, q, out, pages, table, lens
    expected = op.reference(*args, **kwargs)
    assert op(*args, **kwargs) is out
    if not any(lengths):
        assert torch.count_nonzero(out) == 0
    error = (out.float() - expected.float()).abs()
    assert error.max() <= 0.015 and error.mean() <= 0.002
    assert torch.equal(pages.view(torch.uint8), expected_pages.view(torch.uint8))
    assert not plan.counters.any()

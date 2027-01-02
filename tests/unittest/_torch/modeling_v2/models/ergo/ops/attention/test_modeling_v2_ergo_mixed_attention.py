# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

from dataclasses import replace

import pytest
import torch

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.modeling_v2.catalog._op import Cell
from tensorrt_llm._torch.modeling_v2.models.ergo.kernels.paged_verify_launch import (
    QUERY_ROWS,
    VerifyPlan,
    compile_paged_read,
)
from tensorrt_llm._torch.modeling_v2.models.ergo.ops.attention import context_scratch as scratch
from tensorrt_llm._torch.modeling_v2.models.ergo.ops.attention.ergo_qk_norm import ergo_qk_norm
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
    verify_kv_append_reference,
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
        # Up to sixteen requests, as at a TEP8 generation capacity of 16.
        1: VerifyPlan.prepare(device, 16, enable_pdl=pdl),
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
    keys = torch.full((4, heads, 32, 128), -111, dtype=torch.bfloat16, device=device)
    args = data.view(torch.float8_e4m3fn), table, desc, 2, keys, keys.clone()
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
    (call,) = scratch.PreparedScratchGroup.prepare(group, device).calls
    buffers = scratch.ScratchContextReader.prepare(
        device, 4, kv_heads=heads, enable_pdl=get_env_enable_pdl()
    )
    rng = torch.Generator().manual_seed(789)
    for dst in (buffers.keys, buffers.values):
        dst.copy_(torch.randn(dst.shape, generator=rng).to(torch.float8_e4m3fn).bfloat16())
    q = torch.randn(start, 8 * heads, 128, generator=rng).bfloat16().to(device)
    args = buffers, call, q, torch.full_like(q, torch.nan)
    expected = op.reference(*args)
    torch.testing.assert_close(op(*args), expected, atol=0.012, rtol=0.012)


@pytest.mark.parametrize("cell", mixed_kv_append.CELLS, ids=lambda c: c.why)
def test_kv_append(cell, device, certifying):  # noqa: F811
    certifying(mixed_kv_append)
    spec = cell.spec
    width = spec.get("width", 9)
    queries, kv, gen = spec.get("queries", ()), spec.get("kv", ()), spec["gen"]
    heads = spec.get("kv_heads", 2)
    rows = sum(queries) + width * len(gen)
    qkv, pages, table, lengths = _paged_inputs(cell, device, rows, heads, kv + gen)
    # Test E4M3 saturation and ties at both rounding directions.
    qkv[:, heads * 1024 : heads * 1024 + 4] = qkv.new_tensor([512, -512, 1.0625, 1.1875])
    before = qkv.clone()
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
    args = plan, qkv, pages, table, lengths
    expected = mixed_kv_append.reference(*args)
    assert mixed_kv_append(*args) is pages
    assert torch.equal(pages.view(torch.uint8), expected.view(torch.uint8))
    assert torch.equal(qkv, before)


@pytest.mark.parametrize(
    "op,cell",
    [
        pytest.param(op, c, id=c.why)
        for op in (paged_context_read, paged_generation_read)
        for c in op.CELLS
    ],
)
def test_paged_attention(op, cell, device, plans, certifying):  # noqa: F811
    certifying(op)
    context, generation = plans
    spec = cell.spec
    heads = spec.get("kv_heads", 2)
    width = spec.get("width", 9)
    lengths = (spec["length"],) if op is paged_context_read else spec["lengths"]
    rows = spec.get("rows", len(lengths) * width)
    qkv, pages, table, lens = _paged_inputs(cell, device, rows, heads, lengths)
    q = qkv[:, : heads * 1024].view(rows, heads * 8, 128)
    out = torch.full(q.shape, torch.nan, device=device, dtype=q.dtype)
    plan = context if op is paged_context_read else generation[heads]
    expected_pages = pages.clone()
    if op is paged_context_read:
        args = plan, ContextRequest.prepare(**spec, device=device), q, out, pages, table[0]
    else:
        args = plan, width, q, out, pages, table, lens
    expected = op.reference(*args)
    assert op(*args) is out
    if not any(lengths):
        assert torch.count_nonzero(out) == 0
    error = (out.float() - expected.float()).abs()
    assert error.max() <= 0.015 and error.mean() <= 0.002
    assert torch.equal(pages.view(torch.uint8), expected_pages.view(torch.uint8))
    assert not plan.counters.any()


@pytest.mark.parametrize("cell", paged_global_verify.CELLS, ids=lambda c: c.why)
def test_global_verify(cell, device, plans, certifying):  # noqa: F811
    certifying(paged_global_verify)
    width = cell.spec.get("width", 9)
    lengths = cell.spec["lengths"]
    plan = plans[1][1]
    qkv, pages, table, lens = _paged_inputs(cell, device, len(lengths) * width, 1, lengths)
    rng = torch.Generator().manual_seed(cell.seed_base() + 1)
    weight = (1.0 + 0.2 * torch.randn(2, 128, generator=rng)).to(device)
    # The separate norm op gives the q/k heads that the append's launch stores and appends.
    normed = ergo_qk_norm(qkv.clone(), weight, 1e-12, 8, 1, 128)
    expected_pages = verify_kv_append_reference(normed, pages, table, lens, width=width)
    out = torch.full((len(qkv), 1024), torch.nan, device=device, dtype=qkv.dtype)
    args = plan, qkv, out, pages, table, lens
    # TP8 generation workers launch the append with the plan's dependency mode.
    kwargs = dict(qk_norm=(weight, 1e-12), width=width, enable_pdl=get_env_enable_pdl())
    expected = paged_global_verify.reference(*args, **kwargs)
    assert paged_global_verify(*args, **kwargs) is out
    assert torch.equal(qkv, normed)
    assert torch.equal(pages.view(torch.uint8), expected_pages.view(torch.uint8))
    if not any(lengths):
        assert torch.count_nonzero(out) == 0
    # Within one BF16 rounding: rows over a few keys reach magnitudes of 2-4.
    torch.testing.assert_close(out.float(), expected.float(), atol=0.015, rtol=2**-7)
    assert (out.float() - expected.float()).abs().mean() <= 0.002
    assert not plan.counters.any()


def _merge_twin(plan: VerifyPlan, device: torch.device, **merge) -> VerifyPlan:
    """`plan`'s workspace with both decode widths compiled with the merge options `merge`. Its
    nine-row kernel also serves one-request steps."""
    from cuda.bindings import driver

    ctas = torch.cuda.get_device_properties(device).multi_processor_count
    stream = driver.CUstream(torch.cuda.current_stream(device).cuda_stream)
    kw = dict(kv_heads=1, pdl=get_env_enable_pdl(), boundary_merge=True, **merge)
    return replace(
        plan,
        single=compile_paged_read(1, ctas, stream, **kw),
        verify=compile_paged_read(QUERY_ROWS, ctas, stream, **kw),
        verify_one=None,
    )


def _check_twin(plan: VerifyPlan, twin: VerifyPlan, lengths: tuple[int, ...], device) -> None:
    """Both plans give the same bits, launch after launch, within one BF16 rounding of the FP64
    reference."""
    cell = Cell(why=f"merge twin {lengths}", spec={})
    qkv, pages, table, lens = _paged_inputs(cell, device, len(lengths) * QUERY_ROWS, 1, lengths)
    rng = torch.Generator().manual_seed(cell.seed_base() + 1)
    norm = ((1.0 + 0.2 * torch.randn(2, 128, generator=rng)).to(device), 1e-12)
    kwargs = dict(qk_norm=norm, enable_pdl=get_env_enable_pdl())
    outs = []
    for p in (twin, plan):
        pool = pages.clone()
        for _ in range(3):
            out = torch.full((len(qkv), 1024), torch.nan, device=device, dtype=qkv.dtype)
            paged_global_verify(p, qkv.clone(), out, pool, table, lens, **kwargs)
        outs.append((out, pool))
    assert torch.equal(outs[0][0].view(torch.int16), outs[1][0].view(torch.int16))
    assert torch.equal(outs[0][1].view(torch.uint8), outs[1][1].view(torch.uint8))
    expected = paged_global_verify.reference(plan, qkv, out.clone(), pages, table, lens, **kwargs)
    torch.testing.assert_close(outs[1][0].float(), expected.float(), atol=0.015, rtol=2**-7)


@pytest.fixture(scope="module")
def whole_rows(device, plans) -> VerifyPlan:
    """The TP8 verify plan with whole-row merges only."""
    return _merge_twin(plans[1][1], device, half_merge=False, merge_helpers=True)


# MV2-EXCEPTION(unit-test): half-row merges promise the bits of whole-row merges
@pytest.mark.parametrize(
    "lengths",
    [(173000,), (300000,), (160000, 9), (16000,), (120000, 0, 9, 90000)],
    ids=lambda x: str(x),
)
def test_global_verify_half_merge_matches(lengths, device, plans, whole_rows):
    """Requests with a merger for every half row merge half rows: the same bits as whole-row
    merges."""
    _check_twin(plans[1][1], whole_rows, lengths, device)


@pytest.fixture(scope="module")
def without_helpers(device, plans) -> VerifyPlan:
    """The TP8 verify plan whose short requests merge on their own contributors."""
    return _merge_twin(plans[1][1], device, half_merge=True)


# MV2-EXCEPTION(unit-test): merges with helper CTAs promise the bits of merging on own contributors
@pytest.mark.parametrize(
    "lengths",
    [
        # Short requests of three to five contributors get every helper they need.
        (60000, 2000, 3000, 4000, 30000, 1500),
        (1200, 50000, 9, 3000),
        # Helpers run out: one request gets fewer than it needs, the later ones none.
        (3000, 400, 500, 600, 700, 800, 900, 1000),
        (2500,) + (600,) * 15,
        # One request runs the kernel without helpers.
        (16000,),
    ],
    ids=lambda x: str(x),
)
def test_global_verify_merge_helpers_match(lengths, device, plans, without_helpers):
    """Short requests merged with helper CTAs of the longest request: the same bits as merging on
    their own contributors."""
    _check_twin(plans[1][1], without_helpers, lengths, device)

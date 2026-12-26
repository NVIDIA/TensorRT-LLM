# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the qsa_topk_expand_decode entry.

Cells against the entry's reference (a stable descending sort, ties to the higher block,
then the expansion entry's reference): the block list and the token selection exactly.
Columns past each row's visible count carry garbage (huge values, NaN) that must never
be read. Beyond the cells: the wide rows against the canonical composition, a
stale-read check under graph replay at each decode-path cell's shape, and the
`token_topk` guard.
"""

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Cell
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.attention import (
    qsa_topk_expand_decode as _module,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.attention.qsa_canonical_selection import (  # noqa: E501
    qsa_canonical_selection,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.attention.qsa_expand_block_indices import (  # noqa: E501
    qsa_expand_block_indices,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.attention.qsa_topk_expand_decode import (  # noqa: E501
    qsa_topk_expand_decode as op,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.attention.qsa_topk_expand_decode import (  # noqa: E501
    takes_context,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.attention.qsa_topk_select import (  # noqa: E501
    qsa_topk_select,
)

__extra_import_path__ = ["../../../.."]
from _cells import certified_cells  # noqa: E402 — needs the path declared above
from _validating import certifying, validating  # noqa: E402,F401 — path above; fixture by name

assert torch.cuda.is_available(), "qsa_topk_expand_decode requires a CUDA device"

DEV = "cuda"
K, CR, TOKEN_TOPK = 512, 4, 2048


def _build(spec, seed):
    g = torch.Generator(device=DEV).manual_seed(seed)
    W = spec["width"]
    if "chunk" in spec or "requests" in spec:
        # Each request's consecutive rows (a context chunk, or a verify step's 1 + draft
        # rows): every row's KV length is the request's last row + 1.
        requests = spec["requests"] if "requests" in spec else (spec["chunk"],)
        pos = torch.cat(
            [torch.arange(s, s + c, dtype=torch.int64, device=DEV) for s, c in requests]
        )
        seqlen = torch.cat(
            [torch.full((c,), s + c, dtype=torch.int32, device=DEV) for s, c in requests]
        )
    else:
        pos = torch.tensor(spec["pos"], dtype=torch.int64, device=DEV)
        seqlen = (pos + 1).to(torch.int32)
    rows = pos.numel()
    assert rows == spec["rows"], (rows, spec["rows"])
    scores = torch.randn(rows, W, generator=g, device=DEV).abs() * 3.0
    if spec.get("relu_sparse"):
        # Fewer positive scores than the budget, so the zero class straddles it.
        scores = torch.relu(torch.randn(rows, W, generator=g, device=DEV) - 2.2)
        scores[:, ::7] = -0.0  # negative zero ties with zero
    if spec.get("relu_sum"):
        # The indexer's form: four heads' ReLUs summed, times a scale (zero in 1 of 16).
        scores = torch.zeros(rows, W, device=DEV)
        for _ in range(4):
            scores += torch.relu(torch.randn(rows, W, generator=g, device=DEV))
        scores *= 0.0884
    if spec.get("equal"):
        # Every score tied: the budget is the highest-index blocks.
        scores = torch.full((rows, W), 0.5, device=DEV)
    if spec.get("narrow"):
        scores = 1.0 + 0.05 * torch.rand(rows, W, generator=g, device=DEV)
    if spec.get("lognormal"):
        scores = torch.exp(1.74 + 0.2 * torch.randn(rows, W, generator=g, device=DEV))
        # bf16-like resolution, so equal scores tie; a zero in every other row.
        scores = scores.to(torch.bfloat16).float()
        scores[::2, 5] = 0.0
    ends = ((pos + 1) // CR).to(torch.int32)
    assert int(ends.max()) <= W, "a window wider than the score table"
    # Garbage past the visible blocks: huge values, and a NaN three columns on.
    cols = torch.arange(W, device=DEV)
    scores = torch.where(cols[None, :] >= ends[:, None], 1.0e30, scores)
    scores = torch.where(cols[None, :] == ends[:, None] + 3, float("nan"), scores)
    k = spec.get("k", K)
    topk = torch.full((rows, k), -7, dtype=torch.int32, device=DEV)
    return [scores, ends, pos, seqlen, topk, CR, k * CR]


#: Qwen4's QSA table under NVFP4 KV at max_seq_len 262144: 8196 pages, 65568 score columns.
_QWEN4_WIDTH = 65568
#: MTP3 verify requests, 4 rows each: the first ending at position 262143, then one from 0, one
#: straddling the budget, the rest spread over the table.
_QWEN4_VERIFY_160 = ((262140, 4),) + tuple((1000 + 1637 * r, 4) for r in range(1, 160))
_QWEN4_VERIFY_16 = tuple(
    (s, 4) for s in (262140, 0, 2044, 99996) + tuple(4096 + 17000 * i for i in range(12))
)

#: The shapes both Qwen4 ModelCores call this entry with: the NVFP4-KV decode path's verify
#: steps, the selection written through an exactly sized `out`.
_QWEN4_CELLS = (
    Cell(
        why="Qwen4 tp1/dep2/dep4 MTP3 verify with NVFP4 KV: 640 rows (160 requests x 4) at the "
        "65568-wide table, relu-sum, written through `out`",
        spec=dict(
            rows=640, requests=_QWEN4_VERIFY_160, relu_sum=True, out_margin=0, width=_QWEN4_WIDTH
        ),
    ),
    Cell(
        why="Qwen4 tp1/dep2/dep4 MTP3 verify with NVFP4 KV: 64 rows (16 requests x 4) at the "
        "65568-wide table, relu-sum, written through `out`",
        spec=dict(
            rows=64, requests=_QWEN4_VERIFY_16, relu_sum=True, out_margin=0, width=_QWEN4_WIDTH
        ),
    ),
)

#: The shapes each Qwen4 ModelCore calls this entry with beyond its own cells, by ModelCore
#: directory.
TARGET_CELLS: dict[str, tuple[Cell, ...]] = {
    "qwen4_exp/qwen4_35b_a3b_fp8__sm_103__default": _QWEN4_CELLS,
    "qwen4_exp/qwen4_35b_a3b_bf16__sm_103__default": _QWEN4_CELLS,
}

CELLS = certified_cells(op, TARGET_CELLS)


@pytest.mark.parametrize("cell", CELLS, ids=[c.why[:44] for c in CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811 — fixture by name
    certifying(op)
    args = _build(cell.spec, seed=zlib.crc32(cell.why.encode()) % 2**31)
    want_topk, want_sel = op.reference(*args)
    margin = cell.spec.get("out_margin")
    context = cell.spec.get("context", False)
    if context:
        assert takes_context(args[0], K), "the cell does not reach the context launch"
    if margin is None:
        sel = op(*args, context=context)
    else:
        # Rows [margin, margin + rows) of a step-sized selection; the rows around stay put.
        rows = args[0].shape[0]
        whole = torch.full((rows + 2 * margin, args[6] + CR - 1), -9, dtype=torch.int32, device=DEV)
        sel = op(*args, out=whole[margin : margin + rows], context=context)
        assert sel.data_ptr() == whole[margin].data_ptr()
        assert (whole[:margin] == -9).all() and (whole[margin + rows :] == -9).all(), (
            "rows outside out"
        )
    assert sel.dtype == torch.int32 and sel.shape == want_sel.shape
    assert torch.equal(args[4], want_topk), "block list"
    assert torch.equal(sel, want_sel.to(torch.int32)), "token selection"


@pytest.mark.parametrize("width", [65536, 65568, 65600])
@pytest.mark.parametrize("distribution", ["relu_sum", "relu_sparse", "equal"])
def test_wide_rows_equal_the_canonical_composition(width: int, distribution: str) -> None:
    """Match the fused block order and expansion to exact top-k plus canonical rewrite.

    The TP1 table includes eight pages of headroom; the default table includes four.
    Ragged windows cross the block budget and slab boundaries and carry every causal
    tail width. Both paths must ignore the poisoned score columns past each window.
    """
    positions = (0, 1, 2, 3, 2043, 2047, 2051, 16383, 84000, 99999, 262143)
    spec = dict(rows=len(positions), pos=positions, width=width, **{distribution: True})
    args = _build(spec, seed=width)
    scores, ends, pos, lengths, fused_topk, cr, token_topk = args
    lengths[8] += 3  # A verify row whose request continues past this query position.
    starts = torch.zeros_like(ends)
    composed_topk = torch.full_like(fused_topk, -1)
    qsa_topk_select(scores, starts, ends, composed_topk, index_topk=K)
    qsa_canonical_selection(scores, starts, ends, composed_topk)
    composed = qsa_expand_block_indices(
        composed_topk, pos, lengths, compress_ratio=cr, token_topk=token_topk
    )
    fused = op(*args)
    expected_topk, expected = op.reference(*args)
    assert torch.equal(composed_topk, expected_topk), "canonical block list"
    assert torch.equal(composed, expected), "canonical token expansion"
    assert torch.equal(fused_topk, composed_topk), "fused block order"
    assert torch.equal(fused, composed), "fused token expansion"


@pytest.mark.parametrize("rows", [149, 192, 288, 576, 1500])
@pytest.mark.parametrize("distribution", ["relu_sum", "relu_sparse"])
def test_wide_rows_past_one_wave_in_row_order(rows: int, distribution: str) -> None:
    """A `row_order` past one wave of rows (longest window first, and an arbitrary permutation):
    block lists and token selections equal the default launch's and the reference's, over
    ragged windows with ties."""
    g = torch.Generator(device=DEV).manual_seed(rows)
    pos = torch.randint(1, 262143, (rows,), generator=g, device=DEV)
    pos[::17] = 99999  # ties of window length
    pos[3] = 262143
    spec = dict(rows=rows, pos=pos.tolist(), width=65568, **{distribution: True})
    ends = _build(spec, seed=rows + 1)[1]
    orders = (
        None,
        torch.argsort(ends, descending=True, stable=True).to(torch.int32),
        torch.randperm(rows, generator=g, device=DEV).to(torch.int32),
    )
    outs = []
    for row_order in orders:
        args = _build(spec, seed=rows + 1)
        sel = op(*args, row_order=row_order)
        torch.cuda.synchronize()
        outs.append((args[4].clone(), sel.clone()))
    want_topk, want_sel = op.reference(*_build(spec, seed=rows + 1))
    for topk, sel in outs:
        assert torch.equal(topk, want_topk), "block list vs reference"
        assert torch.equal(sel, want_sel.to(torch.int32)), "token selection vs reference"


_CONTEXT_FILLS = ("relu_sum", "relu_sparse", "equal", "lognormal", "narrow")
#: The wide kernel's configuration (`_wide_config`, the last item of the compile key) of a
#: context launch: `CONTEXT_THREADS`-thread CTAs, `CONTEXT_CTAS` an SM, the prefilter, no row
#: order, the bound from all lanes.
_CONTEXT_CONFIG = (_module.CONTEXT_THREADS, _module.CONTEXT_CTAS, True, False, True)


class _CompiledKeys:
    """Stands in for the entry's compiled-kernel cache and records the key of every launch
    (`launch` looks its kernel up by it), so a test sees which configuration ran."""

    def __init__(self, inner):
        self.inner, self.keys = inner, []

    def get(self, key, default=None):
        self.keys.append(key)
        return self.inner.get(key, default)

    def __setitem__(self, key, value):
        self.inner[key] = value


@pytest.fixture
def compiled_keys(monkeypatch):
    keys = _CompiledKeys(_module._COMPILED)
    monkeypatch.setattr(_module, "_COMPILED", keys)
    return keys.keys


@pytest.mark.parametrize("width", [65536, 65568])
@pytest.mark.parametrize("fill", _CONTEXT_FILLS)
@pytest.mark.parametrize(
    "requests",
    [
        ((90000, 1024),),  # one request deep in its history
        ((0, 512), (4000, 1024), (200000, 512)),  # a cold one, a short one and a deep one
        ((262143 - 299, 300),),  # the end of the table, just past `CONTEXT_MIN_ROWS`
    ],
    ids=["deep", "mixed", "table end"],
)
@pytest.mark.parametrize("wide_768", ["0", "1"], ids=["wide768_off", "wide768_on"])
def test_context_launch_is_the_decode_launch(
    monkeypatch, wide_768: str, width: int, fill: str, requests, compiled_keys
) -> None:
    monkeypatch.setenv("TRTLLM_QWEN4_EXP_TOPK_WIDE_768", wide_768)
    """A context chunk on the context launch (smaller CTAs, no window cache, the bound from all
    lanes) selects exactly what the decode launch selects: block lists and token selections,
    over ties, flat and clustered rows, relu-sparse rows with negative zeros, windows of fewer
    than k blocks and of the whole table."""
    rows = sum(c for _, c in requests)
    spec = dict(rows=rows, requests=requests, width=width, **{fill: True})
    seed = zlib.crc32(f"{width}{fill}{requests}".encode()) % 2**31
    ctx_args = _build(spec, seed=seed)
    assert takes_context(ctx_args[0], K)
    ctx = op(*ctx_args, context=True)
    dec_args = _build(spec, seed=seed)
    dec = op(*dec_args)
    # The context call always takes the context configuration even when wide_768 is enabled;
    # the decode call takes the decode configuration for the active wide_768 setting.
    assert [key[-1] for key in compiled_keys] == [
        _CONTEXT_CONFIG,
        _module._wide_config(rows, ctx.device),
    ]
    if wide_768 == "0":
        assert compiled_keys[1][-1][0] == _module._WIDE_THREADS and not compiled_keys[1][-1][-1]
    else:
        assert compiled_keys[1][-1] == (768, 2, True, False, True)
    assert torch.equal(ctx_args[4], dec_args[4]), "block list"
    assert torch.equal(ctx, dec), "token selection"
    want_topk, want_sel = op.reference(*_build(spec, seed=seed))
    assert torch.equal(ctx_args[4], want_topk) and torch.equal(ctx, want_sel.to(torch.int32))


@pytest.mark.parametrize("rows", [1, 256])
def test_small_context_calls_keep_the_decode_launch(monkeypatch, rows: int, compiled_keys) -> None:
    monkeypatch.setenv("TRTLLM_QWEN4_EXP_TOPK_WIDE_768", "0")
    """At or below `CONTEXT_MIN_ROWS` rows, or over a table the narrow kernel serves, a
    `context=True` call is the decode launch."""
    spec = dict(rows=rows, requests=((70000, rows),), width=65568, relu_sum=True)
    assert not takes_context(_build(spec, seed=rows)[0], K)
    narrow = dict(rows=300, requests=((3000, 300),), width=2560, relu_sum=True)
    assert not takes_context(_build(narrow, seed=3)[0], K)
    for s in (spec, narrow):
        args = _build(s, seed=11)
        sel = op(*args, context=True)
        want_topk, want_sel = op.reference(*_build(s, seed=11))
        assert torch.equal(args[4], want_topk) and torch.equal(sel, want_sel.to(torch.int32))
    # The wide table's call took the decode configuration, the narrow table the narrow kernel.
    wide, narrow_key = compiled_keys
    assert wide[-1] == _module._wide_config(rows, DEV) and wide[-1] != _CONTEXT_CONFIG
    assert narrow_key[-1] is None


# The decode-path shapes, captured in the decode CUDA graph: tp1's one row at 2560 columns,
# the relu-sparse decode and verify cells (1 and 128 rows at core's width, 1024 at MTP's, 2048
# at 3104 one warp a row), and the wide tables' decode cells (`graph` in their spec).
_GRAPH_SPECS = [dict(rows=1, pos=(8700,), width=2560)] + [
    c.spec
    for c in op.CELLS
    if c.spec.get("graph") or (c.spec.get("relu_sparse") and "out_margin" not in c.spec)
]


@pytest.mark.parametrize(
    "spec", _GRAPH_SPECS, ids=[f"{s['rows']}x{s['width']}" for s in _GRAPH_SPECS]
)
def test_reads_after_the_wait_under_graph_replay(spec) -> None:
    args = _build(spec, seed=21)
    src = args[0].clone()

    def step():
        args[0].copy_(src * 1.0)
        return op(*args)

    warmup = torch.cuda.Stream()
    warmup.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(warmup):
        step()
    torch.cuda.current_stream().wait_stream(warmup)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        graph_sel = step()
    for trial in range(3):
        src.copy_(_build(spec, seed=100 + trial)[0])
        graph.replay()
        torch.cuda.synchronize()
        got_topk = args[4].clone()
        sel = op(src.clone(), *args[1:])
        assert torch.equal(graph_sel, sel) and torch.equal(got_topk, args[4]), f"replay {trial}"
        want_topk, want_sel = op.reference(src, *args[1:])
        assert torch.equal(got_topk, want_topk), f"replay {trial}: block list"
        assert torch.equal(graph_sel, want_sel), f"replay {trial}: token selection"


def test_row_order_sorted_in_the_graph_follows_the_replayed_metadata() -> None:
    """The decode step's ordered launch: the row order sorted inside the graph from the row
    ends, then read by the selection after the wait. Each replay refills the scores and the
    rows' positions, lengths and ends (288 ragged rows at the 65568-wide table)."""
    rows = 288
    g = torch.Generator(device=DEV).manual_seed(rows)

    def spec():
        pos = torch.randint(1, 262143, (rows,), generator=g, device=DEV)
        return dict(rows=rows, pos=pos.tolist(), width=65568, relu_sum=True)

    args = _build(spec(), seed=21)
    src = args[0].clone()

    def step():
        args[0].copy_(src * 1.0)
        order = torch.argsort(args[1], descending=True, stable=True).to(torch.int32)
        return op(*args, row_order=order)

    warmup = torch.cuda.Stream()
    warmup.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(warmup):
        step()
    torch.cuda.current_stream().wait_stream(warmup)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        graph_sel = step()
    for trial in range(3):
        fresh = _build(spec(), seed=100 + trial)
        src.copy_(fresh[0])
        for i in (1, 2, 3):
            args[i].copy_(fresh[i])
        graph.replay()
        torch.cuda.synchronize()
        want_topk, want_sel = op.reference(src, *args[1:])
        assert torch.equal(args[4], want_topk), f"replay {trial}: block list"
        assert torch.equal(graph_sel, want_sel), f"replay {trial}: token selection"


def test_guard_refuses_a_token_budget_that_is_not_k_blocks() -> None:
    """`token_topk` sizes the selection's rows while `k * compress_ratio` places the selected
    tokens: a smaller budget writes past each row, into the next row and, for the last one,
    past `out` -- here into the margin rows of a larger buffer, where it shows."""
    spec = dict(rows=2, pos=(9215, 9211), relu_sparse=True, width=2304)
    args = _build(spec, seed=5)
    budget = TOKEN_TOPK // 2  # 256 blocks' worth, while 512 are selected
    margin = 2
    whole = torch.full((2 + 2 * margin, budget + CR - 1), -9, dtype=torch.int32, device=DEV)
    args[6] = budget
    op(*args, out=whole[margin : margin + 2])
    torch.cuda.synchronize()
    assert (whole[margin + 2 :] != -9).any(), "the hazard this guard covers is gone"

    with validating(op), pytest.raises(AssertionError, match="token_topk = k \\* compress_ratio"):
        op(*args, out=whole[margin : margin + 2])

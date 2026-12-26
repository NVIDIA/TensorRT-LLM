# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the qwen3.8-27b sm_120 tp1 masked_embedding_gather entry.

A gather, so everything is gated bitwise. On each cell: the entry's reference, the
Embedding module's own masked `F.embedding` chain at TP1 (which the op replaces), and
the output shape following the id shape. Then a strided-id regression case and the
inputs the guard refuses.
"""

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.qwen3_5.qwen3_8_27b_nvfp4__sm_120__tp1.ops.embedding.masked_embedding_gather import (  # noqa: E501
    masked_embedding_gather as op,
)
from tensorrt_llm._torch.modules.embedding import pre_comm_embedding_ops
from tensorrt_llm._utils import get_sm_version

__extra_import_path__ = ["../../../.."]
from _validating import certifying, validating  # noqa: E402,F401

pytestmark = pytest.mark.skipif(
    get_sm_version() != 120, reason="the qwen3.8-27b sm_120 tp1 entries are certified on sm_120"
)

#: The checkpoint's vocabulary and hidden size.
VOCAB, HIDDEN = 248320, 5120


def _seed(text: str) -> int:
    return zlib.crc32(text.encode()) % 2**31


@pytest.fixture(scope="module")
def table():
    """The [248320, 5120] bf16 table (2.5 GB), built once per module."""
    g = torch.Generator(device="cuda").manual_seed(_seed("table"))
    weight = torch.empty(VOCAB, HIDDEN, device="cuda", dtype=torch.bfloat16)
    weight.normal_(0.0, 0.02, generator=g)
    yield weight
    del weight
    torch.cuda.empty_cache()


def _ids(spec, seed):
    """`random`: uniform in-vocab int32 ids. `edges`: the first and last rows, the -1 pad,
    ids at and past the vocab and the int32 extremes first, then random."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    ids = torch.randint(0, VOCAB, (spec["tokens"],), generator=g, device="cuda")
    if spec["ids"] == "edges":
        edges = torch.tensor([-1, 0, VOCAB - 1, VOCAB, VOCAB + 5, 2**31 - 1, -(2**31)])
        ids[: edges.numel()] = edges.to(ids.device)
    return ids.to(torch.int32)


def _compare(out: torch.Tensor, ref: torch.Tensor) -> None:
    """Bitwise, as raw 16-bit patterns: rows are copies (and -0.0 / +0.0 rows differ)."""
    assert out.dtype == ref.dtype and out.shape == ref.shape, (out.shape, ref.shape)
    assert torch.equal(out.view(torch.int16), ref.view(torch.int16)), "rows differ"


def _embedding_module_chain(ids: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    """The masked `F.embedding` chain the Embedding module runs at TP1, with its
    out-of-range guard."""
    return pre_comm_embedding_ops(
        ids,
        table,
        tp_size=1,
        tp_rank=0,
        tp_mode=None,
        vocab_start_index=0,
        vocab_end_index=VOCAB,
        gather_output=False,
        padding_size=0,
    )


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, certifying, table) -> None:  # noqa: F811 — fixture by name
    certifying(op)
    ids = _ids(cell.spec, seed=_seed(cell.why))
    before = ids.clone()
    out = op(ids, table)
    assert out.shape == (*ids.shape, HIDDEN) and out.dtype == table.dtype
    assert out.is_contiguous()
    assert torch.equal(ids, before), "the ids are read only"
    _compare(out, op.reference(ids, table))
    # The op replaces the Embedding module's chain: exactly that, +0.0 rows included.
    _compare(out, _embedding_module_chain(ids, table))
    # Any id shape gives `ids.shape + (hidden,)`; no ids give an empty result.
    _compare(op(ids.view(1, -1), table), out.view(1, -1, HIDDEN))
    assert op(ids[:0], table).shape == (0, HIDDEN)


def test_strided_ids_are_read_by_element(table) -> None:
    """A strided 1-D id view (every other id) gathers those ids, not their neighbours."""
    # MV2-EXCEPTION(unit-test): regression test; a strided 1-D id view was read as if dense
    # and gathered the wrong rows before b15dcd6db (PR 22204 review)
    base = _ids(dict(tokens=24, ids="edges"), seed=_seed("strided"))
    ids = base[::2]
    assert ids.stride(0) == 2
    _compare(op(ids, table), op.reference(ids.contiguous(), table))


@pytest.mark.parametrize(
    "make, match",
    [
        (lambda t: (torch.arange(4, device="cuda").float(), t), "integer"),
        (lambda t: (torch.arange(4, device="cuda", dtype=torch.int32), t[:64].t()), "stride"),
    ],
    ids=["float ids", "strided table"],
)
def test_guard_refuses_what_the_kernel_reads_silently(make, match, table) -> None:
    """Float ids are truncated to an index and a column-strided table is read as if
    contiguous: each returns plausible rows."""
    input_ids, weight = make(table)
    with pytest.raises(AssertionError, match=match):
        with validating(op):
            op(input_ids, weight)

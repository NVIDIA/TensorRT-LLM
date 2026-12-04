# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the default target's qsa_expand_block_indices variant.

Selections are built the way `qsa_topk_select` emits them: a random subset of
the complete visible groups, prefix-packed, then `-1`. Every gate is bitwise.

`TARGET_CELLS` holds the calls of targets whose row counts and positions the
entry's own cells do not reach.
"""

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Cell
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.attention.qsa_expand_block_indices import (  # noqa: E501
    qsa_expand_block_indices as op,
)

__extra_import_path__ = ["../../../.."]
from _cells import certified_cells  # noqa: E402 — needs the path declared above
from _validating import certifying, validating  # noqa: E402,F401

assert torch.cuda.is_available(), "qsa_expand_block_indices requires a CUDA device"


def _compare(out: torch.Tensor, ref: torch.Tensor) -> None:
    """Bitwise: these are KV-cache token indices, and one wrong entry reads
    a different key. There is no rounding for a tolerance to absorb."""
    assert out.dtype == ref.dtype == torch.int32, (out.dtype, ref.dtype)
    assert out.shape == ref.shape, (out.shape, ref.shape)
    torch.testing.assert_close(out, ref, rtol=0, atol=0)


DEV = "cuda"
CR, TOPK = 4, 2048
# The tp1 engine's max_seq_len: where `_serving_rows` places its continuation chunks.
ENGINE_MAX_SEQ_LEN = 8192
# The default target's longest sequence: every cell's bound.
ENVELOPE_MAX_SEQ_LEN = 262144


def _serving_rows(requests: int, context_lens: tuple) -> tuple[list[int], list[int]]:
    """Per-row positions and lengths of one packed step.

    Chunk 0 starts at 0, so its rows span every visible-group count up to the
    budget; later chunks are chunked-prefill continuations. Each remaining
    request is an MTP generation request with two rows at consecutive positions.
    """
    positions: list[int] = []
    lengths: list[int] = []
    for chunk, length in enumerate(context_lens):
        start = 0 if chunk == 0 else (907 * chunk) % (ENGINE_MAX_SEQ_LEN - length + 1)
        positions.extend(range(start, start + length))
        lengths.extend([start + length] * length)
    for gen in range(requests - len(context_lens)):
        position = 100 + (499 * gen) % 8000
        positions.extend((position, position + 1))
        lengths.extend((position + 2, position + 2))
    assert max(lengths, default=0) <= ENGINE_MAX_SEQ_LEN
    return positions, lengths


def _decode_positions(rows: int, top: int) -> list[int]:
    """One decode row per request, spread over [1, top): the first row sees one group,
    the last is near `top`, and `i % 4` cycles the tail width through 0..3."""
    step = (top - 4) // (rows - 1) // CR * CR
    positions = [1 + i * step + i % CR for i in range(rows)]
    assert positions[-1] < top
    return positions


def _rows(batch) -> tuple[list[int], list[int]]:
    kind = batch[0]
    if kind == "sweep":
        positions = [4096 + 13 * i for i in range(batch[1])]
    elif kind == "rows":
        positions = list(batch[1])
        assert max(positions) + 1 <= ENVELOPE_MAX_SEQ_LEN
    elif kind == "prompts":
        positions, lengths = [], []
        for length in batch[1]:
            positions.extend(range(length))
            lengths.extend([length] * length)
        return positions, lengths
    elif kind == "decode":
        positions = _decode_positions(batch[1], batch[2])
        assert max(positions) + 1 <= ENVELOPE_MAX_SEQ_LEN
    elif kind == "serving":
        return _serving_rows(batch[1], batch[2])
    elif kind == "chunk":
        start, rows = batch[1], batch[2]
        assert start + rows <= ENVELOPE_MAX_SEQ_LEN
        return list(range(start, start + rows)), [start + rows] * rows
    else:
        assert kind == "verify", kind
        starts, per_request = batch[1], batch[2]
        positions = [s + i for s in starts for i in range(per_request)]
        lengths = [s + per_request for s in starts for _ in range(per_request)]
        assert max(lengths) <= ENVELOPE_MAX_SEQ_LEN
        return positions, lengths
    return positions, [p + 1 for p in positions]


def _packed_selection(positions: torch.Tensor, compress_ratio: int, token_topk: int, seed: int):
    """A legal Top-K result: distinct complete visible groups, then -1 padding."""
    block_topk = token_topk // compress_ratio
    rows = positions.numel()
    if rows == 0:
        return torch.empty((0, block_topk), dtype=torch.int32, device=DEV)
    available = (positions.long() + 1) // compress_ratio
    width = max(block_topk, int(available.max()))
    gen = torch.Generator(device=DEV).manual_seed(seed)
    scores = torch.rand(rows, width, generator=gen, device=DEV)
    groups = torch.arange(width, device=DEV)
    scores = torch.where(groups[None, :] < available[:, None], scores, torch.inf)
    chosen = scores.argsort(dim=1)[:, :block_topk]
    taken = available.clamp(max=block_topk)
    chosen = torch.where(torch.arange(block_topk, device=DEV)[None, :] < taken[:, None], chosen, -1)
    return chosen.to(torch.int32)


def _build(spec, seed: int):
    positions, lengths = _rows(spec["batch"])
    cr, topk = spec["compress_ratio"], spec["token_topk"]
    query_positions = torch.tensor(positions, dtype=spec["position_dtype"], device=DEV)
    sequence_lengths = torch.tensor(lengths, dtype=spec["length_dtype"], device=DEV)
    blocks = _packed_selection(query_positions, cr, topk, seed)
    return (blocks, query_positions, sequence_lengths), dict(compress_ratio=cr, token_topk=topk)


#: qwen4_35b_a3b_bf16's selection geometry: its text_config `indexer_compress_ratio`
#: and `indexer_budget`.
QWEN4_35B_A3B_BF16_COMPRESS_RATIO = 4
QWEN4_35B_A3B_BF16_TOKEN_TOPK = 2048
#: The first position whose row has more complete groups (513) than the 512 it keeps.
QWEN4_35B_A3B_BF16_FIRST_SPARSE = 2052
#: The gates' max_seq_len 5120: the last prompt or decode position, and the last
#: MTP3 verify block's first row (its rows end at 5123).
QWEN4_35B_A3B_BF16_MAX_SEQ_LEN = 5120


def _spread(rows: int, lo: int, hi: int) -> tuple[int, ...]:
    """`rows` positions from `lo` to `hi`, both ends included; every tail width 0..3
    appears at the row counts below."""
    return tuple(lo + i * (hi - lo) // (rows - 1) for i in range(rows))


def _qwen4_35b_a3b_bf16_spec(batch) -> dict:
    """A cell spec at qwen4_35b_a3b_bf16's geometry and the engine's metadata dtypes.

    `batch` adds two kinds to the entry's (`_rows`):
      ("rows", positions)    one decode row per position, length = position + 1
      ("prompts", lengths)   fresh prompts from position 0, every row's length
                             its prompt's
    """
    return dict(
        batch=batch,
        position_dtype=torch.int64,  # qsa_logical_positions
        length_dtype=torch.int32,  # qsa_sequence_lengths
        compress_ratio=QWEN4_35B_A3B_BF16_COMPRESS_RATIO,
        token_topk=QWEN4_35B_A3B_BF16_TOKEN_TOPK,
    )


# The calls each target makes, by target directory under `models/`. qwen4_35b_a3b_bf16's
# engine (max_batch_size 64, max_num_tokens 8192, max_seq_len 5120, MTP up to depth 3) calls
# the column-split launch (below 128 rows) at decode batches 2..64 and the whole-row launch
# at MTP3 verify (64 x 4) and prefill (8192 rows, the envelope's largest).
_LAST = QWEN4_35B_A3B_BF16_MAX_SEQ_LEN - 1
TARGET_CELLS: dict[str, tuple[Cell, ...]] = {
    "qwen4_exp/qwen4_35b_a3b_bf16__sm_103__tp1": (
        Cell(
            why="qwen4_35b bf16 decode 2 rows at 4000 and 5119: column split",
            spec=_qwen4_35b_a3b_bf16_spec(("rows", (4000, _LAST))),
        ),
        Cell(
            why="qwen4_35b bf16 decode batch 64 over 2052..5119: column split",
            spec=_qwen4_35b_a3b_bf16_spec(
                ("rows", _spread(64, QWEN4_35B_A3B_BF16_FIRST_SPARSE, _LAST))
            ),
        ),
        Cell(
            why="qwen4_35b bf16 127 rows over 2052..5119: the last column-split launch",
            spec=_qwen4_35b_a3b_bf16_spec(
                ("rows", _spread(127, QWEN4_35B_A3B_BF16_FIRST_SPARSE, _LAST))
            ),
        ),
        Cell(
            why="qwen4_35b bf16 MTP3 verify 64 x 4 = 256 rows, positions up to 5123",
            spec=_qwen4_35b_a3b_bf16_spec(
                (
                    "verify",
                    _spread(64, QWEN4_35B_A3B_BF16_FIRST_SPARSE, QWEN4_35B_A3B_BF16_MAX_SEQ_LEN),
                    4,
                )
            ),
        ),
        Cell(
            why="qwen4_35b bf16 prefill 8192 rows: prompts 5120 + 3072, max_num_tokens",
            spec=_qwen4_35b_a3b_bf16_spec(("prompts", (QWEN4_35B_A3B_BF16_MAX_SEQ_LEN, 3072))),
        ),
    ),
}

CELLS = certified_cells(op, TARGET_CELLS)


@pytest.mark.parametrize("cell", CELLS, ids=[c.why[:56] for c in CELLS])
def test_certified_cells(cell, certifying):  # noqa: F811
    certifying(op)
    args, geometry = _build(cell.spec, seed=zlib.crc32(cell.why.encode()))
    out = op(*args, **geometry)
    rows = args[0].shape[0]
    final = geometry["token_topk"] + geometry["compress_ratio"] - 1
    assert out.dtype == torch.int32 and out.is_cuda and out.is_contiguous()
    assert tuple(out.shape) == (rows, final)
    _compare(out, op.reference(*args, **geometry))
    if cell.spec["batch"][0] in ("serving", "chunk", "prompts"):
        positions, lengths = args[1], args[2]
        assert bool((lengths.long() > positions.long() + 1).any()), (
            "a context cell must drive sequence_lengths past position + 1"
        )


@pytest.mark.parametrize("rows", [1, 64, 128, 256, 1024])
def test_cuda_graph_capture_and_replay(rows) -> None:
    """Capturable at decode and verify row counts (both launch shapes), and a replay
    recomputes from whatever the buffers now hold."""
    positions = torch.tensor([4096 + 7 * i for i in range(rows)], device=DEV)
    lengths = (positions + 1).to(torch.int32)
    blocks = _packed_selection(positions, CR, TOPK, seed=31)

    def call():
        return op(blocks, positions, lengths, compress_ratio=CR, token_topk=TOPK)

    eager = call().clone()
    warmup = torch.cuda.Stream()
    warmup.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(warmup):
        for _ in range(3):
            call()
    torch.cuda.current_stream().wait_stream(warmup)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = call()
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(captured, eager)

    blocks.copy_(_packed_selection(positions, CR, TOPK, seed=32))
    graph.replay()
    torch.cuda.synchronize()
    _compare(captured, op.reference(blocks, positions, lengths, compress_ratio=CR, token_topk=TOPK))


def test_op_rejects_a_width_that_does_not_match_the_geometry() -> None:
    """A selection buffer whose width is not `token_topk // compress_ratio` is the
    callable's own loud error, not a silent mis-expansion: why is_valid is empty."""
    positions = torch.tensor([4096, 4097], device=DEV)
    lengths = torch.tensor([4097, 4098], dtype=torch.int32, device=DEV)
    blocks = _packed_selection(positions, CR, TOPK, seed=17)
    with pytest.raises(ValueError, match="width does not match"):
        op(blocks, positions, lengths, compress_ratio=CR, token_topk=1024)

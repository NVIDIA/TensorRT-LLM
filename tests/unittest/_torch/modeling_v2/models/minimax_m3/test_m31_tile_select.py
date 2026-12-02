# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the family tile select (``tile_select``) of the MiniMax-M3.1-Flash sm_107 tp2ctx and dep2ctx targets:
its two native kernels against the built-in ``minimax_m3_select_blocks`` they replace, bit for bit.

- ``minimax_m31_select_prefill_tile`` (``TileSelect.select``, head-major scores; tp2ctx): per (query, head) row, the
  clamp(nValid, 0, numBlocks) leading blocks; the last localBlocks (from the unclamped count) forced to 1e29 and the
  first initBlocks to 1e30, local winning; ranked by the descending ordered key of the float bits (NaN above +inf, +0
  above -0, negative NaN below -inf), ties to the smaller block; -inf and negative-NaN picks -> -1; ascending ids, -1
  tail (selectPrefillTileSm103.h).
- ``minimax_m31_select_prefill_tile_rows`` (``TileSelect.select_rows``, the Q8KV8 scorer's row-major [T * H, pitch]
  buffer as an [H, pages, T] view with unit block stride; dep2ctx): the head-major kernel's table on the same values.

Adversarial values hit every clause: ties, +-0, both NaN signs, +-inf, all-equal rows, short rows, block counts across
the narrow / tile / wide boundaries (128 / 2600) up to the 5856-block shared-memory bound, 1 / 2 / 4 KV heads, row
counts off the 8-row tile, pitches 0 and 1 mod 4 and a 4-byte base offset. The built-in select ranks negative NaN
above finite scores from 129 blocks, against the contract, so comparisons with it leave negative NaN out there; a
positive-NaN extremum is checked against a host key sort of the contract instead. Skipped off sm_107.
"""

import pytest
import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.native import family_ops
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.tile_select import (
    TileSelect,
    TileSelectSettings,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7),
    reason="SM107 (Rubin) only",
)

# The two targets' tile selects (their modeling modules build the same ones).
TP2CTX = TileSelect(TileSelectSettings(target="tp2ctx", rows_enabled=False))
DEP2CTX = TileSelect(TileSelectSettings(target="dep2ctx", rows_enabled=True))

BLOCK = 128
POS_NAN, NEG_NAN = 0x7FC00000, -0x00400000  # 0xFFC00000 as int32
POS_NAN_MAX = 0x7FFFFFFF  # ordered key 0, the largest representable rank
I64_MAX = torch.iinfo(torch.int64).max


def _nvb(ctx_end, rows):
    """One request's last ``rows`` tokens at context ``ctx_end``: the counts climb by one block every 128 rows."""
    pos = torch.arange(ctx_end - rows, ctx_end, device="cuda")
    return ((pos + BLOCK) // BLOCK).to(torch.int32)


def _scores(kind, heads, blocks, rows, seed, neg_nan=True):
    g = torch.Generator(device="cuda").manual_seed(seed)
    shape = (heads, blocks, rows)
    if kind == "random":
        return torch.randn(shape, generator=g, device="cuda")
    if kind == "ties":
        return torch.randint(0, 8, shape, generator=g, device="cuda").float()
    if kind == "all_equal":
        return torch.full(shape, 0.5, device="cuda")
    if kind == "signed_zero":
        s = torch.zeros(shape, device="cuda")
        neg = torch.rand(shape, generator=g, device="cuda") < 0.5
        return torch.where(neg, -s, s)
    if kind == "specials":  # +-inf, both NaN signs, +-0 sprinkled into a tie-heavy field
        s = torch.randint(-3, 4, shape, generator=g, device="cuda").float()
        bits = s.view(torch.int32)
        pick = torch.randint(0, 12, shape, generator=g, device="cuda")
        nnan = NEG_NAN if neg_nan else POS_NAN
        special = torch.tensor(
            [0x7F800000, -0x00800000, POS_NAN, nnan, 0x00000000, -0x80000000],  # +inf -inf +nan -nan +0 -0
            dtype=torch.int32, device="cuda")  # fmt: skip
        bits = torch.where(pick < 6, special[pick.clamp(max=5)], bits)
        return bits.view(torch.float32)
    if (
        kind == "lane_skew"
    ):  # every 8th block wins: one lane of a narrow row owns the whole top 16 (its rescan)
        s = torch.randn(shape, generator=g, device="cuda")
        s[:, ::8, :] += 10.0
        return s
    raise ValueError(kind)


def _diff(a, b):
    d = (a != b).any(dim=-1)
    return f"{int(d.sum())} rows differ; first {d.nonzero()[:4].tolist()}"


def _key(bits):
    bits = bits.to(torch.int64) & 0xFFFFFFFF
    return torch.where(bits >= 0x80000000, bits, ~bits & 0x7FFFFFFF)


def _oracle(scores, nvb, init_blocks, local_blocks):
    """The contract above as a host key sort, independent of both kernels and of select_blocks: (rows, heads, 16)."""
    heads, blocks, rows = scores.shape
    key = _key(scores.cpu().contiguous().view(torch.int32))
    raw = nvb.cpu().to(torch.int64).view(1, 1, rows)
    b = torch.arange(blocks).view(1, blocks, 1)
    forced = _key(torch.tensor([1.0e30, 1.0e29]).view(torch.int32))
    key = torch.where(b < init_blocks, forced[0], key)
    key = torch.where(b >= (raw - local_blocks).clamp(min=0), forced[1], key)
    length = raw.clamp(0, blocks)
    top = torch.where(b < length, (key << 31) | b, I64_MAX).sort(dim=1).values[:, :16, :]
    valid = (torch.arange(16).view(1, 16, 1) < length.clamp(max=16)) & ((top >> 31) < 0xFF800000)
    ids = torch.where(valid, top & 0x7FFFFFFF, I64_MAX).sort(dim=1).values
    return torch.where(ids == I64_MAX, -1, ids).permute(2, 0, 1).to(torch.int32)


# The head-major kernel's cases: (name, heads, blocks, rows, ctx_end of the counts, init, local, kinds, seed,
# negative NaN among the specials, reference). The built-in select mis-ranks negative NaN from 129 blocks, so the
# narrow / tile boundary cases leave it out past 128 blocks.
_TILE = [
    ("served prefill rows", 1, 1290, 1160, 165000, 0, 1, ("random", "ties", "signed_zero", "specials"), 166160, True,
     "builtin"),
    ("served prefill rows, init and local", 1, 1290, 1160, 165000, 4, 8,
     ("random", "ties", "signed_zero", "specials"), 166160, True, "builtin"),
    ("two KV heads, early rows under 16 blocks", 2, 16, 2048, 2048, 0, 1, ("random", "specials"), 7, True, "builtin"),
    ("narrow-row kernel, 128 blocks", 4, 128, 1001, 128 * BLOCK, 4, 8, ("random", "ties", "lane_skew"), 128 * 7 + 4,
     True, "builtin"),
    ("tile kernel, 129 blocks", 4, 129, 1001, 129 * BLOCK, 4, 8, ("random", "ties", "lane_skew"), 129 * 7 + 4, False,
     "builtin"),
    ("lane skew, positive NaN 0x7fffffff, 121 blocks", 4, 121, 1001, 121 * BLOCK, 0, 1, (POS_NAN_MAX,), 121, None,
     "oracle"),
    ("lane skew, positive NaN 0x7fffffff, 128 blocks", 4, 128, 1001, 128 * BLOCK, 0, 1, (POS_NAN_MAX,), 128, None,
     "oracle"),
    ("lane skew, ordinary positive NaN, 121 blocks", 4, 121, 1001, 121 * BLOCK, 0, 1, (POS_NAN,), 121, None, "oracle"),
    ("lane skew, ordinary positive NaN, 128 blocks", 4, 128, 1001, 128 * BLOCK, 0, 1, (POS_NAN,), 128, None, "oracle"),
]  # fmt: skip


# MV2-EXCEPTION(unit-test): bit identity with the built-in minimax_m3_select_blocks is this op's contract: it does no
# floating point arithmetic (a top-16 index selection ranking the ordered integer key of the score bits, ties to the
# smaller block)
@pytest.mark.parametrize("case", _TILE, ids=[c[0] for c in _TILE])
def test_tile_table_is_select_blocks(case):
    """The tp2ctx tile select's table, on every kind of value, equals the built-in select (or, for the positive-NaN
    extremum the narrow kernel's exact rescan must still take, the host key sort of the contract)."""
    (
        name,
        heads,
        blocks,
        rows,
        ctx_end,
        init_blocks,
        local_blocks,
        kinds,
        seed,
        neg_nan,
        reference,
    ) = case
    nvb = _nvb(ctx_end, rows)
    for kind in kinds:
        if reference == "oracle":
            # Lane 0 of each narrow row owns every winner (blocks 0, 8, ...): the narrow kernel's exact rescan.
            g = torch.Generator(device="cuda").manual_seed(seed)
            scores = torch.randn(heads, blocks, rows, generator=g, device="cuda")
            scores.view(torch.int32)[:, ::8, :] = kind
        else:
            scores = _scores(kind, heads, blocks, rows, seed, neg_nan=neg_nan)
        scores = scores.contiguous()
        got = TP2CTX.select(scores, nvb, init_blocks, local_blocks)
        assert got is not None, f"{name}: the tile select declined a step inside its range"
        if reference == "oracle":
            want = _oracle(scores, nvb, init_blocks, local_blocks)
            assert not (got.cpu() != want).any(), f"{name} {kind}: {_diff(got.cpu(), want)}"
            continue
        ref = torch.ops.trtllm.minimax_m3_select_blocks(
            scores, nvb, 16, init_blocks, local_blocks, True
        )
        assert got.shape == ref.shape and got.stride() == ref.stride()
        assert got.dtype == ref.dtype == torch.int32
        assert torch.equal(got, ref), f"{name} {kind}: {_diff(got, ref)}"


def _row_major(values, pitch_mod, offset):
    """``values`` [H, B, T] copied into a [T * H, pitch] buffer (row t * H + h), pitch % 4 == pitch_mod, starting
    ``offset`` floats into its allocation; returned as the [H, B, T] view the scorer hands the select."""
    heads, blocks, rows = values.shape
    pitch = (blocks + 3) // 4 * 4 + pitch_mod
    flat = torch.full((offset + rows * heads * pitch,), float("nan"), device="cuda")
    buf = flat[offset:].view(rows * heads, pitch)
    view = buf.view(rows, heads, pitch)[:, :, :blocks].permute(1, 2, 0)
    view.copy_(values)
    assert view.stride(1) == 1 and torch.equal(
        view.nan_to_num(nan=-3.0), values.nan_to_num(nan=-3.0)
    )
    return view


def _same_selection_shape(a, b, nvb):
    """Both tables pick the same number of blocks per (row, head), each pick is a block the row can see, and no block
    is picked twice."""
    limit = nvb.long().view(-1, 1, 1)
    for t in (a, b):
        valid = t >= 0
        if bool((valid & (t.long() >= limit)).any()):
            return False
        picked = torch.where(valid, t, torch.full_like(t, -1)).sort(dim=-1).values
        if bool(((picked[..., 1:] == picked[..., :-1]) & (picked[..., 1:] >= 0)).any()):
            return False
    return torch.equal((a >= 0).sum(dim=-1), (b >= 0).sum(dim=-1))


# The row-major kernel's cases: (name, blocks, rows, counts, init, local, pitch % 4, offset, kinds).
_ROWS = [
    *(
        (f"{blocks} blocks, random counts, pitch {pm} mod 4, offset {off}", blocks, 1001, "random", 2, 3, pm, off,
         ("random", "ties", "all_equal", "specials"))
        for blocks in (128, 129, 5856)
        for pm, off in ((0, 0), (1, 1))
    ),
    ("served: 16384 rows at context 16384", 128, 16384, 16384, 0, 1, 0, 0, ("random",)),
    ("served: 1160 rows at context 165000", 1290, 1160, 165000, 0, 1, 0, 0, ("random",)),
    ("served: 4096 rows at context 65536", 512, 4096, 65536, 0, 1, 0, 0, ("random",)),
]  # fmt: skip


# MV2-EXCEPTION(unit-test): bit identity with the head-major tile kernel and the built-in minimax_m3_select_blocks is
# this op's contract: it does no floating point arithmetic (the same top-16 index selection by the ordered integer key
# of the score bits, read through a row-major view)
@pytest.mark.parametrize("case", _ROWS, ids=[c[0] for c in _ROWS])
def test_rows_table_is_the_tile_table(case):
    """The dep2ctx rows kernel on the row-major view writes the head-major tile kernel's table and the built-in select's
    (on all-equal scores past ~2.6K blocks the tile kernel and the built-in keep different, equally valid top-16
    sets: there only the selection's shape is compared); ``select_rows`` routes the view to it and the general
    selector declines it."""
    name, blocks, rows, counts, init_blocks, local_blocks, pitch_mod, offset, kinds = case
    heads = 4
    if counts == "random":
        g = torch.Generator(device="cuda").manual_seed(blocks * 31 + rows)
        # Random counts in [0, blocks + 3]: rows of one tile end apart, some past the table, some empty.
        nvb = torch.randint(0, blocks + 4, (rows,), generator=g, device="cuda", dtype=torch.int32)
    else:
        nvb = _nvb(counts, rows)
    for kind in kinds:
        if counts == "random":
            values = _scores(
                kind, heads, blocks, rows, blocks + rows + heads, neg_nan=blocks <= 128
            )
        else:
            values = _scores(kind, heads, blocks, rows, counts, neg_nan=True)
        view = _row_major(values, pitch_mod, offset)
        tile = torch.empty((heads, rows, 16), dtype=torch.int32, device="cuda").permute(1, 0, 2)
        rows_out = torch.empty_like(tile.permute(1, 0, 2)).permute(1, 0, 2)
        family_ops().minimax_m31_select_prefill_tile(
            values.contiguous(), nvb, tile, init_blocks, local_blocks
        )
        family_ops().minimax_m31_select_prefill_tile_rows(
            view, nvb, rows_out, init_blocks, local_blocks
        )
        routed = DEP2CTX.select_rows(view, nvb, init_blocks, local_blocks)
        # The general selector cannot read the row-major view; it must leave it to the rows kernel.
        assert DEP2CTX.select(view, nvb, init_blocks, local_blocks) is None
        builtin = torch.ops.trtllm.minimax_m3_select_blocks(
            view, nvb, 16, init_blocks, local_blocks, True
        )
        assert torch.equal(rows_out, tile), f"{name} {kind}: {_diff(rows_out, tile)}"
        assert routed is not None and torch.equal(routed, tile), f"{name} {kind}"
        if kind == "all_equal":
            assert _same_selection_shape(rows_out, builtin, nvb), f"{name} {kind}"
        else:
            assert torch.equal(rows_out, builtin), f"{name} {kind}: {_diff(rows_out, builtin)}"

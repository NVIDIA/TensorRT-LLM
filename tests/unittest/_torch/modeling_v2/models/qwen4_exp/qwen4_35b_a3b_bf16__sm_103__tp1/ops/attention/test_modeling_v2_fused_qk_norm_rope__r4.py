# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for qwen4_35b_a3b_bf16's `fused_qk_norm_rope__r4`, its local variant of the
`attention/fused_qk_norm_rope` catalog entry.

The catalog entry's test with this target's cells in place of the other targets': the main
attention rope on the fused input-projection row and on the MTP layer's compact q|k|v, with
the checkpoint's norm weights, rope values and position range.
"""

import zlib

import pytest
import torch

from tensorrt_llm._torch.attention.backends.interface import RopeParams
from tensorrt_llm._torch.attention.kernels.fused_qk_norm_rope_gate import (
    fused_qkv_gemma_rmsnorm_rope_gate,
)
from tensorrt_llm._torch.attention.rotary_embedding import MRotaryEmbedding
from tensorrt_llm._torch.modeling_v2.catalog._op import Cell
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.qwen4_35b_a3b_bf16__sm_103__tp1.ops.attention.fused_qk_norm_rope__r4 import (  # noqa: E501
    fused_qk_norm_rope as op,
)
from tensorrt_llm.functional import RotaryScalingType

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2"]
from _cells import certified_cells  # noqa: E402 — needs the path declared above
from _validating import (  # noqa: E402,F401 — needs the path declared above
    ULP,
    assert_within_ulp,
    certifying,
    validating,
)

assert torch.cuda.is_available(), "fused_qk_norm_rope requires a CUDA device"

# Spec keys that shape the test's inputs or gate rather than the op call.
_NOT_OP_ARGS = ("tokens", "max_position", "gemma_prefill_band", "norm_weight")


#: The element gate of a Gemma-norm cell at prefill token counts; see `_compare`.
GEMMA_PREFILL_ATOL = 0.125


def _compare(out: torch.Tensor, ref: torch.Tensor, *, element_atol: float | None = None) -> None:
    """A rotation is a two-term combination, and two terms can cancel.

    `x1 * cos - x2 * sin` goes to zero wherever the two products nearly
    match, and there torch's per-element rtol is meaningless: at 2048 tokens
    roughly 2e-4 of the outputs land close enough that a 7.3e-4 absolute
    difference reads as a relative difference of 23. The decode and 37-token
    cells pass under torch's default band only because they are too small to
    sample one.

    So: 2 ulp element-wise against the row scale, 1 of relative RMS -- tight,
    because one rotation is the shortest chain in this catalog. Over 16
    seeds the gpt-oss cells' worst is 0.0156 absolute, one output rounding
    step at magnitude 2-4: 1.3 ulp of the row scale, 0.04 RMS.

    This target's cells sit closer, for two reasons that are not defects: the
    Gemma `1 + w` over the checkpoint's norm weights (up to 3) puts the q/k
    heads at magnitudes 8-16, where one bf16 ulp is 0.0625, and the kernel's
    fast sincos loses phase as `position * freq` grows. Over 16 seeds per cell
    (6 at 8192 tokens), positions below 5124, the worst is 0.0625 max abs --
    one output rounding step, which against a row whose largest element is at
    least 8 is at most 2 ulp of the row scale -- measured 1.94 ulp at 64 and
    256 tokens and 1.97 at 8192, 0.072 ulp relative RMS. A cell that names
    `gemma_prefill_band` (GEMMA_PREFILL_ATOL = 0.125, one ulp above that step)
    gates each element at `GEMMA_PREFILL_ATOL + 1.6e-2 |ref|` instead and
    keeps the RMS gate; its 8192-token cells leave at most 0.0055 above the
    relative term. Every wrong variant `test_the_prefill_band_refuses_wrong_variants`
    holds them against lands 5.3-25 away, and every wrong mRoPE wiring 14-21.

    The release deployment's 32768-token cells, positions below 32768, take the
    same band and the same rounding step (0.0625, 1.97 ulp at 16/2/2); their wrong
    variants land 5.7-26 away. Past 32768 the sincos drift outgrows any band the
    built-in's own rope justifies, so those positions are refused instead:
    `test_guard_refuses_positions_past_the_certified_range` records the error by
    position range.
    """
    if element_atol is None:
        assert_within_ulp(out, ref, element_ulp=2.0, rms_ulp=1.0)
        return
    assert out.dtype == ref.dtype, (out.dtype, ref.dtype)
    assert out.shape == ref.shape, (out.shape, ref.shape)
    o, r = out.float(), ref.float()
    torch.testing.assert_close(o, r, rtol=1.6e-2, atol=element_atol)
    rel_rms = ((o - r).pow(2).mean().sqrt() / r.pow(2).mean().sqrt().clamp_min(1e-9)).item()
    assert rel_rms <= ULP[ref.dtype], f"relative RMS {rel_rms:.3e} exceeds 1 ulp"


def _seed(text: str) -> int:
    """A seed that is the same in every process; `hash()` of a str is not."""
    return zlib.crc32(text.encode())


def _distinct_rows(tokens: int, max_position: int, g: torch.Generator) -> torch.Tensor:
    """A contiguous int32 `[3, T]` whose three rows differ at every token.

    Rows that agree make every section wiring compute the same rotation, so a
    cell that drew them would certify nothing about the split.
    """
    row0 = torch.randint(0, max_position, (tokens,), generator=g, device="cuda")
    d1 = torch.randint(1, max_position, (tokens,), generator=g, device="cuda")
    d2 = torch.randint(1, max_position - 1, (tokens,), generator=g, device="cuda")
    d2 = d2 + (d2 >= d1).long()
    rows = torch.stack([row0, (row0 + d1) % max_position, (row0 + d2) % max_position])
    assert (rows[0] != rows[1]).all() and (rows[0] != rows[2]).all()
    assert (rows[1] != rows[2]).all()
    return rows.to(torch.int32).contiguous()


def _build(spec, seed):
    """Materialize one cell as (qkv, op kwargs, compare kwargs), with qkv
    separate because it is the buffer the op writes and the caller has to keep
    a copy of.

    Norm weights are drawn near 1, which under the Gemma form puts the q/k
    heads at their largest magnitude, unless the spec names a `norm_weight`
    range `(lo, hi)`: then uniform over it, with both ends drawn on the
    rotated dims 0 and 1 so the range's extremes are in every cell. Positions
    are `0..T-1` unless the spec names a `max_position`, in which case they
    are uniform below it -- three distinct rows under mRoPE, one flat row
    otherwise.
    """
    g = torch.Generator(device="cuda").manual_seed(seed)
    tokens = spec["tokens"]
    heads = spec["num_heads_q"] + spec["num_heads_k"] + spec["num_heads_v"]
    width = heads * spec["head_dim"]
    qkv = torch.randn(tokens, width, generator=g, device="cuda").to(torch.bfloat16)
    if "norm_weight" in spec:
        lo, hi = spec["norm_weight"]
        q_w, k_w = (
            torch.rand(spec["head_dim"], generator=g, device="cuda") * (hi - lo) + lo
            for _ in range(2)
        )
        for w in (q_w, k_w):
            w[0], w[1] = hi, lo
        q_w, k_w = q_w.to(torch.bfloat16), k_w.to(torch.bfloat16)
    else:
        q_w, k_w = (
            (torch.randn(spec["head_dim"], generator=g, device="cuda") * 0.1 + 1.0).to(
                torch.bfloat16
            )
            for _ in range(2)
        )
    max_position = spec.get("max_position")
    if max_position is None:
        position_ids = torch.arange(tokens, dtype=torch.int32, device="cuda")
    elif spec.get("use_mrope", False):
        position_ids = _distinct_rows(tokens, max_position, g)
    else:
        position_ids = torch.randint(
            0, max_position, (tokens,), generator=g, device="cuda", dtype=torch.int32
        )
    kwargs = {k: v for k, v in spec.items() if k not in _NOT_OP_ARGS}
    kwargs.update(eps=1e-6, q_weight=q_w, k_weight=k_w, position_ids=position_ids)
    compare_kwargs = {"element_atol": GEMMA_PREFILL_ATOL} if spec.get("gemma_prefill_band") else {}
    return qkv, kwargs, compare_kwargs


def _ulps(out: torch.Tensor, ref: torch.Tensor) -> tuple[float, float, float]:
    """Max abs, worst element against the row scale and relative RMS, the last two in bf16 ulp."""
    ulp = 2.0**-8
    o, r = out.float(), ref.float()
    row = r.abs().amax(dim=-1, keepdim=True).clamp_min(1e-9)
    elt = ((o - r).abs() / row).max().item() / ulp
    rms = ((o - r).pow(2).mean().sqrt() / r.pow(2).mean().sqrt()).item() / ulp
    return (o - r).abs().max().item(), elt, rms


def _deviation(out: torch.Tensor, ref: torch.Tensor) -> str:
    max_abs, elt, rms = _ulps(out, ref)
    return f"max abs {max_abs:.6f}, elt {elt:.2f} ulp, rms {rms:.3f} ulp"


# qwen4_35b_a3b_bf16 (its text_config): Gemma q/k norm at rms_norm_eps 1e-6 (`_build`'s eps), an
# unscaled rope on the first 64 of head_dim 256 (partial_rotary_factor 0.25, 32 pairs),
# rope_theta 1e7, NeoX pairing, interleaved mrope_section [11, 11, 10] passed as sections 11 / 11.
# Positions are drawn uniformly below `max_position` (a test axis, not an op argument): the
# kernel's fast sincos loses phase as `position * freq` grows, so the range is part of what a
# cell certifies: 5124 is the longest sequence the gates serve, 32768 the release deployment's
# max_num_tokens, and 1048576 its max_seq_len left unset (max_position_embeddings). The norm
# weights are drawn over the range the checkpoint's 22 q_norm / k_norm tensors (10 attention
# layers and the MTP layer) hold, measured from its safetensors: w in [-1.016, 2.000], so
# `1 + w` up to 3.
_CKPT_NORM_WEIGHT = (-1.016, 2.0)
_CKPT_ROPE = dict(
    rotary_dim=64,
    base=1e7,
    is_neox=True,
    is_qk_norm=True,
    use_gemma=True,
    use_mrope=True,
    mrope_section1=11,
    mrope_section2=11,
    max_position=5124,
    norm_weight=_CKPT_NORM_WEIGHT,
)
# The main attention's fused input projection row is 9984 wide, 39 heads of 256: 16 query heads,
# 2 key heads, then 21 heads' width (v, the output gate, the index projections and padding) that
# the call passes as v heads, which only sets the row stride.
_CKPT_FUSED_ROW = dict(num_heads_q=16, num_heads_k=2, num_heads_v=21, head_dim=256, **_CKPT_ROPE)
# The MTP layer's own compact q|k|v projection: 16 / 2 / 2 heads of 256.
_CKPT_MTP_QKV = dict(num_heads_q=16, num_heads_k=2, num_heads_v=2, head_dim=256, **_CKPT_ROPE)

# The shapes this target calls this entry with. Rows per step: decode 1 per request, MTP-3
# verify 4, captured batches up to 64 requests, and a prefill chunk of max_num_tokens 8192
# (the gates' envelope). The release deployment adds max_num_tokens 32768, max_batch_size 16 at
# MTP-3 (64 verify rows) and decode positions up to max_position_embeddings.
TARGET_CELLS: dict[str, tuple[Cell, ...]] = {
    "qwen4_exp/qwen4_35b_a3b_bf16__sm_103__tp1": (
        Cell(
            why="fused-row main rope, 1 token: decode of one request, 21 heads after k as stride",
            spec=dict(tokens=1, **_CKPT_FUSED_ROW),
        ),
        Cell(
            why="fused-row main rope, 64 tokens: decode at the largest captured batch",
            spec=dict(tokens=64, **_CKPT_FUSED_ROW),
        ),
        Cell(
            why="fused-row main rope, 256 tokens: MTP-3 verify of 64 requests x 4 rows",
            spec=dict(tokens=256, **_CKPT_FUSED_ROW),
        ),
        Cell(
            why="fused-row main rope, 8192 tokens: a max_num_tokens prefill chunk, under "
            "GEMMA_PREFILL_ATOL",
            spec=dict(tokens=8192, gemma_prefill_band=True, **_CKPT_FUSED_ROW),
        ),
        Cell(
            why="MTP compact q|k|v 16/2/2, 1 token: a draft step of one request",
            spec=dict(tokens=1, **_CKPT_MTP_QKV),
        ),
        Cell(
            why="MTP compact q|k|v 16/2/2, 256 tokens: the draft's first step after 64 x 4 verify",
            spec=dict(tokens=256, **_CKPT_MTP_QKV),
        ),
        Cell(
            why="MTP compact q|k|v 16/2/2, 8192 tokens: a prefill chunk, under GEMMA_PREFILL_ATOL",
            spec=dict(tokens=8192, gemma_prefill_band=True, **_CKPT_MTP_QKV),
        ),
        Cell(
            why="fused-row main rope, 16 tokens, positions to 1048576: release decode batch 16",
            spec=dict(_CKPT_FUSED_ROW, tokens=16, max_position=1048576),
        ),
        Cell(
            why="fused-row main rope, 32768 tokens below 32768: a release max_num_tokens prefill",
            spec=dict(_CKPT_FUSED_ROW, tokens=32768, max_position=32768, gemma_prefill_band=True),
        ),
        Cell(
            why="MTP compact q|k|v 16/2/2, 64 tokens, positions to 1048576: 16 x MTP-3 verify",
            spec=dict(_CKPT_MTP_QKV, tokens=64, max_position=1048576),
        ),
        Cell(
            why="MTP compact q|k|v 16/2/2, 32768 tokens below 32768: a release prefill",
            spec=dict(_CKPT_MTP_QKV, tokens=32768, max_position=32768, gemma_prefill_band=True),
        ),
    ),
}

CELLS = certified_cells(op, TARGET_CELLS)

#: Cells that draw positions past `op.MAX_POSITION`: the guard refuses them, and
#: `test_guard_refuses_positions_past_the_certified_range` measures why.
_PAST_THE_GUARD = [c for c in CELLS if c.spec.get("max_position", 0) > op.MAX_POSITION]


def _cell_params():
    pinned = pytest.mark.xfail(
        strict=True,
        raises=AssertionError,
        reason="positions past MAX_POSITION: the kernel's fast sincos drifts off the rotation",
    )
    return [
        pytest.param(c, id=c.why[:44], marks=pinned if c in _PAST_THE_GUARD else ()) for c in CELLS
    ]


@pytest.mark.parametrize("cell", _cell_params())
def test_certified_cells(cell, certifying) -> None:  # noqa: F811
    certifying(op)
    qkv, kwargs, compare_kwargs = _build(cell.spec, seed=_seed(cell.why))
    before = qkv.clone()
    ref = op.reference(qkv, **kwargs)
    out = op(qkv, **kwargs)
    assert out is qkv, "the op writes in place"
    print(f"\n  {cell.why[:60]}: {_deviation(out, ref)}")
    _compare(out, ref, **compare_kwargs)
    # The v heads pass through bit-exactly; `_compare` alone would allow them
    # an ulp.
    v_start = (kwargs["num_heads_q"] + kwargs["num_heads_k"]) * kwargs["head_dim"]
    assert torch.equal(out[:, v_start:], before[:, v_start:]), "the v heads were written"


def test_the_v_heads_are_left_alone() -> None:
    """The op's boundary, and nothing about the output shape shows it.

    A kernel that rotated the v heads too would still return a buffer of the
    right size, and every cell compares against a reference that makes the same
    claim -- so this pins it against the input instead.
    """
    spec = dict(CELLS[1].spec)
    qkv, kwargs, _ = _build(spec, seed=11)
    before = qkv.clone()
    op(qkv, **kwargs)
    v_start = (kwargs["num_heads_q"] + kwargs["num_heads_k"]) * kwargs["head_dim"]
    assert torch.equal(qkv[:, v_start:], before[:, v_start:])
    assert not torch.equal(qkv[:, :v_start], before[:, :v_start]), "q and k were not touched"


def _qwen_spec(num_heads_v: int, tokens: int) -> dict:
    """The certified mRoPE cell of this target's geometry, at `tokens` rows."""
    matches = [
        c.spec
        for c in CELLS
        if c.spec["num_heads_v"] == num_heads_v and c.spec.get("use_mrope", False)
    ]
    assert matches, f"no certified mRoPE cell with {num_heads_v} heads after k"
    spec = dict(matches[0])
    spec.pop("gemma_prefill_band", None)
    spec["tokens"] = tokens
    return spec


# The two geometries this target runs the main rope at: the fused input-projection row (21 heads
# after k) and the MTP layer's compact q|k|v (2).
_QWEN_GEOMETRIES = pytest.mark.parametrize("num_heads_v", [21, 2], ids=["fused_row", "mtp_qkv"])


@_QWEN_GEOMETRIES
def test_mrope_section_split_is_11_11_10(num_heads_v: int) -> None:
    """The [11, 11, 10] split, measured against the wrong wirings as well as the right one.

    At rotary_dim 64 there are 32 frequency pairs and the checkpoint's
    mrope_section sums to exactly 32: right only if 11 pairs land on row 0, 11
    on row 1 and 10 on row 2. Every wrong wiring is invisible whenever the
    three position rows agree -- a text batch, a single image -- so this
    compares against them explicitly. The rule is over frequency pairs, so it
    is independent of head_dim and the head counts; running it at both
    geometries makes that a measurement rather than an argument.
    """
    qkv0, kwargs, _ = _build(_qwen_spec(num_heads_v, 19), seed=10 + num_heads_v)
    pos = kwargs["position_ids"]

    def call(**over):
        qkv = qkv0.clone()
        with validating(op):
            return op(qkv, **{**kwargs, **over})

    def reference(**over):
        return op.reference(qkv0, **{**kwargs, **over})

    got = call()
    _compare(got, reference())

    # The correct wiring sits at most 0.0625 max abs; measured, every wrong one
    # lands 14.7-20.6 away, so an absolute 1.0 is 16x above the right answer and
    # an order of magnitude below every wrong one.
    for what, wrong in (
        (
            "row 0 for every pair (mRoPE inert)",
            reference(position_ids=pos[0].contiguous(), use_mrope=False),
        ),
        ("rows 1 and 2 exchanged", reference(position_ids=pos[[0, 2, 1]].contiguous())),
    ):
        far = (got.float() - wrong.float()).abs().max().item()
        print(f"\n  {what}: max abs {far:.6f}")
        assert far > 1.0, f"{what} is indistinguishable from the correct wiring ({far})"
        with pytest.raises(AssertionError):
            _compare(got, wrong)

    # mrope_section1 is load-bearing here: 3*11 = 33 keeps pair 31 on row 1,
    # 3*10 = 30 pushes it back to row 0.
    assert not torch.equal(call(mrope_section1=10), got)
    # mrope_section2 saturates instead: the largest j with j % 3 == 2 below 32
    # is 29, so every mrope_section2 >= 10 selects the same 10 pairs.
    assert torch.equal(call(mrope_section2=10), got)
    assert torch.equal(call(mrope_section2=12), got)


@_QWEN_GEOMETRIES
def test_mrope_reduces_to_plain_rope_when_rows_agree(num_heads_v: int) -> None:
    """Text tokens put the same position in all three rows; that must be the plain path.

    Bitwise, which is what lets the index plane run row 0 alone on the plain
    form and lets a text batch stay where its accuracy gates measured it.
    """
    qkv0, kwargs, _ = _build(_qwen_spec(num_heads_v, 5), seed=16 + num_heads_v)
    flat = kwargs["position_ids"][0].contiguous()

    def call(**over):
        qkv = qkv0.clone()
        with validating(op):
            return op(qkv, **{**kwargs, **over})

    three_equal_rows = flat.expand(3, flat.shape[0]).contiguous()
    assert torch.equal(
        call(position_ids=three_equal_rows),
        call(position_ids=flat, use_mrope=False, mrope_section1=0, mrope_section2=0),
    )


_BAND_CELLS = [c for c in CELLS if c.spec.get("gemma_prefill_band", False)]


@pytest.mark.parametrize("cell", _BAND_CELLS, ids=[c.why[:44] for c in _BAND_CELLS])
def test_the_prefill_band_refuses_wrong_variants(cell: Cell) -> None:
    """`GEMMA_PREFILL_ATOL` is wider than torch's bf16 band; this is what it still refuses.

    At each cell that takes the band (8192 and 32768 tokens, both geometries) the
    op's output is held against references that each get one thing wrong -- the
    plain-weight norm in place of Gemma's `1 + w`, the other rotary pairing, a
    base off by 10x, mRoPE rows 1 and 2 exchanged -- and each has to fail the
    band the cell passes.
    """
    qkv, kwargs, compare_kwargs = _build(cell.spec, seed=_seed("wrong variants " + cell.why))
    pos = kwargs["position_ids"]
    with validating(op):
        got = op(qkv.clone(), **kwargs)
    _compare(got, op.reference(qkv, **kwargs), **compare_kwargs)
    for what, over in (
        ("plain-weight norm", dict(use_gemma=False)),
        ("interleaved pairing", dict(is_neox=False)),
        ("base 1e6", dict(base=1e6)),
        ("rows 1 and 2 exchanged", dict(position_ids=pos[[0, 2, 1]].contiguous())),
    ):
        wrong = op.reference(qkv, **{**kwargs, **over})
        far = (got.float() - wrong.float()).abs().max().item()
        print(f"\n  {what}: max abs {far:.6f}")
        with pytest.raises(AssertionError):
            _compare(got, wrong, **compare_kwargs)


#: The checkpoint's mrope_section as the built-in passes it (sections 0 / 1 / 2).
_CKPT_MROPE_SECTION = (11, 11, 10)
#: Position ranges the drift is recorded over: the gates' 5124, the release's 32768
#: max_num_tokens, then up to max_position_embeddings.
_POSITION_RANGES = ((0, 5124), (5124, 32768), (32768, 131072), (131072, 1048576))


def _builtin_rope(qkv: torch.Tensor, kwargs: dict, cos_sin: torch.Tensor) -> torch.Tensor:
    """The built-in Qwen4Exp attention's main q/k norm and rope at the same inputs.

    `QKNormRoPEAttention.preprocess_qkv` takes `fused_qkv_gemma_rmsnorm_rope_gate`
    over its `MRotaryEmbedding` table, not this op: its projection interleaves a
    gate head after each q head, and it returns q|k|v packed. The q and k heads
    are put back into a copy of `qkv`, so the result compares with `reference`
    the way the op's output does.
    """
    hq, hk, d = kwargs["num_heads_q"], kwargs["num_heads_k"], kwargs["head_dim"]
    t = qkv.shape[0]
    heads = qkv.view(t, -1, d)
    q, k = heads[:, :hq], heads[:, hq : hq + hk]
    q_and_gate = torch.stack([q, torch.zeros_like(q)], dim=2).reshape(t, -1)
    packed = torch.cat([q_and_gate, k.reshape(t, -1), k.reshape(t, -1)], dim=-1).contiguous()
    out, _ = fused_qkv_gemma_rmsnorm_rope_gate(
        packed,
        kwargs["q_weight"],
        kwargs["k_weight"],
        cos_sin,
        kwargs["position_ids"],
        kwargs["eps"],
        hq,
        hk,
        d,
        kwargs["rotary_dim"],
        _CKPT_MROPE_SECTION,
    )
    result = qkv.clone()
    result[:, : (hq + hk) * d] = out[:, : (hq + hk) * d]
    return result


def test_guard_refuses_positions_past_the_certified_range() -> None:
    """Past `MAX_POSITION` the rotation drifts off `reference`; the built-in's rope does not.

    The kernel evaluates each angle `position * freq` with the fast `__sincosf`,
    whose phase error grows with the angle, so its error grows linearly with
    position: within the 2-ulp band below 32768, tens of ulp of the row scale
    toward 1048576. Rotary pair 0 carries the most, and its frequency is exactly
    1, so both sides rotate by the integer position itself: the drift is the
    sin/cos evaluation, not the frequencies. That is not the band's to absorb.
    The built-in Qwen4Exp attention rotates its main q/k by an fp32 cos|sin
    table (`_builtin_rope`), and at the same inputs it stays inside the band the
    kernel meets below 32768. So `is_valid` refuses those positions, the cells
    past them are pinned in `test_certified_cells`, and this test fails once
    the kernel stops drifting -- the cue to lift `MAX_POSITION` and the pins.

    Recorded per position range over 4096 tokens of the MTP layer's 16/2/2
    q|k|v with three distinct mRoPE rows, then at each pinned cell.
    """
    cos_sin = MRotaryEmbedding(
        RopeParams(
            dim=_CKPT_ROPE["rotary_dim"],
            theta=_CKPT_ROPE["base"],
            scale_type=RotaryScalingType.mrope,
            max_positions=_POSITION_RANGES[-1][1],
        ),
        head_dim=_CKPT_MTP_QKV["head_dim"],
        is_neox=True,
        mrope_section=list(_CKPT_MROPE_SECTION),
        mrope_interleaved=True,
    ).rotary_cos_sin
    for lo, hi in _POSITION_RANGES:
        spec = dict(_CKPT_MTP_QKV, tokens=4096, max_position=hi - lo)
        qkv, kwargs, _ = _build(spec, seed=_seed(f"positions {lo}"))
        kwargs["position_ids"] = (kwargs["position_ids"] + lo).contiguous()
        ref = op.reference(qkv, **kwargs)
        got = op(qkv.clone(), **kwargs)
        builtin = _builtin_rope(qkv, kwargs, cos_sin)
        print(
            f"\n  [{lo}, {hi}): kernel {_deviation(got, ref)}; built-in {_deviation(builtin, ref)}"
        )
        _compare(builtin, ref)
        if hi <= op.MAX_POSITION:
            _compare(got, ref)
        else:
            with pytest.raises(AssertionError):
                _compare(got, ref)

    assert _PAST_THE_GUARD, "no cell draws positions past MAX_POSITION"
    for cell in _PAST_THE_GUARD:
        qkv, kwargs, _ = _build(cell.spec, seed=_seed(cell.why))
        ref = op.reference(qkv, **kwargs)
        got = op(qkv.clone(), **kwargs)
        builtin = _builtin_rope(qkv, kwargs, cos_sin)
        print(
            f"\n  {cell.why[:60]}: kernel {_deviation(got, ref)}; "
            f"built-in {_deviation(builtin, ref)}"
        )
        _compare(builtin, ref)
        with pytest.raises(AssertionError):
            _compare(got, ref)
        with pytest.raises(AssertionError, match="past the certified"):
            with validating(op):
                op(qkv.clone(), **kwargs)


def _ok(**over):
    spec = dict(CELLS[0].spec)
    spec.update(over)
    return _build(spec, seed=3)[:2]


def test_guard_refuses_a_width_that_disagrees_with_the_head_counts() -> None:
    """Read as whatever the counts say; the heads come out shifted."""
    qkv, kwargs = _ok()
    with pytest.raises(AssertionError, match="last dim must be"):
        with validating(op):
            op(qkv[:, :-64], **kwargs)


def test_guard_refuses_a_rotary_dim_past_the_head() -> None:
    qkv, kwargs = _ok()
    kwargs["rotary_dim"] = 128
    with pytest.raises(AssertionError, match="exceeds head_dim"):
        with validating(op):
            op(qkv, **kwargs)


def test_guard_refuses_a_position_id_count_that_is_not_the_token_count() -> None:
    qkv, kwargs = _ok()
    kwargs["position_ids"] = torch.arange(3, dtype=torch.int32, device="cuda")
    with pytest.raises(AssertionError, match="one position per token"):
        with validating(op):
            op(qkv, **kwargs)

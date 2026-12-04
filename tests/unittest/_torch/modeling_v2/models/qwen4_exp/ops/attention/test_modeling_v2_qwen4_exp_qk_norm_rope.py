# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the qwen4_exp_qk_norm_rope entry.

`TARGET_CELLS` holds the calls of targets whose geometry, position range or index-plane mRoPE
differs from the entry's own cells: qwen4_35b_a3b_bf16 runs 16 q / 2 k heads of 256 in a 9984-wide
projection row, 4 index heads of 128 at column 9216, 3-D interleaved mRoPE (11, 10) on both planes
and positions up to 1048576.
"""

import functools
import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Cell
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.attention.qwen4_exp_qk_norm_rope import (  # noqa: E501
    _CUTE_MIN_TOKENS,
    CKPT,
    _cute_ok,
    _launch,
    _launch_cute,
    _launch_triton,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.attention.qwen4_exp_qk_norm_rope import (  # noqa: E501
    qwen4_exp_qk_norm_rope as op,
)

__extra_import_path__ = ["../../../.."]
from _cells import certified_cells  # noqa: E402 — needs the path declared above
from _validating import (  # noqa: E402,F401 — path above; fixture by name
    assert_within_ulp,
    certifying,
    validating,
)

assert torch.cuda.is_available(), "qwen4_exp_qk_norm_rope requires a CUDA device"

THETA = 1e7
EPS = 1e-6
TABLE_ROWS = 262144  # Qwen3.8's max_position_embeddings
#: Spec keys that shape the test's inputs rather than the op call.
_NOT_OP_ARGS = ("tokens", "max_position", "proj_width", "index_scratch_heads")

#: qwen4_35b_a3b_bf16 at tp1 (16 q / 2 k heads of 256, 4 index q heads of 128 at column 9216 of the
#: 9984-wide fused attention projection, 6-head index scratch, partial rotary 64, interleaved 3-D
#: mRoPE [11, 11, 10] on both the main and index planes).
_QWEN4_35B = dict(
    num_heads_q=16,
    num_heads_k=2,
    head_dim=256,
    index_heads=4,
    index_head_dim=128,
    index_q_col=9216,
    proj_width=9984,
    index_scratch_heads=6,
    rotary_dim=64,
    mrope_section1=11,
    mrope_section2=10,
    index_mrope_section1=11,
    index_mrope_section2=10,
)

TARGET_CELLS: dict[str, tuple[Cell, ...]] = {
    "qwen4_exp/qwen4_35b_a3b_bf16__sm_103__tp1": (
        Cell(
            why="qwen4_35b decode M=1: 1-head Triton launch, 3-D mRoPE both planes, pos to 1048576",
            spec=dict(tokens=1, max_position=1048576, **_QWEN4_35B),
        ),
        Cell(
            why="qwen4_35b decode M=16: release max_batch_size, 1-head Triton, pos to 1048576",
            spec=dict(tokens=16, max_position=1048576, **_QWEN4_35B),
        ),
        Cell(
            why="qwen4_35b decode M=128: 8-head Triton launch (2/8 live tail), pos to 1048576",
            spec=dict(tokens=128, max_position=1048576, **_QWEN4_35B),
        ),
        Cell(
            why="qwen4_35b prefill M=32768: CuTe DSL ring (6 warps), 3-D mRoPE both planes, "
            "pos to 32768",
            spec=dict(tokens=32768, max_position=32768, **_QWEN4_35B),
        ),
        Cell(
            why="qwen4_35b decode M=17: first row count on the 2-head/2-warp Triton launch "
            "(9 main programs), pos to 1048576",
            spec=dict(tokens=17, max_position=1048576, **_QWEN4_35B),
        ),
        Cell(
            why="qwen4_35b decode M=64: decode batch 64, MTP verify and draft rows, last on the "
            "2-head/2-warp Triton launch, pos to 1048576",
            spec=dict(tokens=64, max_position=1048576, **_QWEN4_35B),
        ),
        Cell(
            why="qwen4_35b verify M=256: MTP depth-3 verify of batch 64 on the 8-head Triton "
            "launch, pos to 1048576",
            spec=dict(tokens=256, max_position=1048576, **_QWEN4_35B),
        ),
        Cell(
            why="qwen4_35b mixed M=1023: last row count on the 8-head Triton launch below "
            "_CUTE_MIN_TOKENS, pos to 1048576",
            spec=dict(tokens=1023, max_position=1048576, **_QWEN4_35B),
        ),
        Cell(
            why="qwen4_35b release prefill M=32768: CuTe DSL ring (6 warps), max_seq_len unset, "
            "pos to 1048576",
            spec=dict(tokens=32768, max_position=1048576, **_QWEN4_35B),
        ),
    ),
}

CELLS = certified_cells(op, TARGET_CELLS)


def _seed(text: str) -> int:
    return zlib.crc32(text.encode())


@functools.lru_cache(maxsize=4)
def _table(rows: int = TABLE_ROWS, rot: int = CKPT["rotary_dim"]) -> torch.Tensor:
    """The target's rope table, built the way `post_load_weights` builds it."""
    exponent = torch.arange(0, rot, 2, dtype=torch.float64, device="cuda")
    inv_freq = (1.0 / (THETA ** (exponent / rot))).to(torch.float32)
    positions = torch.arange(rows, dtype=torch.float32, device="cuda")
    angles = positions.unsqueeze(1) * inv_freq.unsqueeze(0)
    return torch.cat([torch.cos(angles), torch.sin(angles)], dim=1).contiguous()


def _distinct_rows(tokens: int, max_position: int, g: torch.Generator) -> torch.Tensor:
    """A contiguous int32 `[3, T]` whose three rows differ at every token."""
    row0 = torch.randint(0, max_position, (tokens,), generator=g, device="cuda")
    d1 = torch.randint(1, max_position, (tokens,), generator=g, device="cuda")
    d2 = torch.randint(1, max_position - 1, (tokens,), generator=g, device="cuda")
    d2 = d2 + (d2 >= d1).long()
    rows = torch.stack([row0, (row0 + d1) % max_position, (row0 + d2) % max_position])
    return rows.to(torch.int32).contiguous()


def _build(spec, seed):
    """`(proj, scratch, kwargs)`: the fused projection row, the index scratch
    whose first `index_heads` heads are the `index_q` view, and the op's
    keyword arguments. Norm weights near 1 put q/k at their largest magnitude
    under the Gemma `1 + w`."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    t = spec["tokens"]
    proj = torch.randn(t, spec["proj_width"], generator=g, device="cuda").to(torch.bfloat16)
    scratch = torch.randn(
        t, spec["index_scratch_heads"], spec["index_head_dim"], generator=g, device="cuda"
    ).to(torch.bfloat16)

    def weight(n):
        return (torch.randn(n, generator=g, device="cuda") * 0.1 + 1.0).to(torch.bfloat16)

    max_position = spec.get("max_position", 32768)
    table_rows = max(TABLE_ROWS, max_position)
    positions = _distinct_rows(t, max_position, g)
    kwargs = {k: v for k, v in spec.items() if k not in _NOT_OP_ARGS}
    kwargs.update(
        index_q=scratch[:, : spec["index_heads"]],
        position_ids=positions,
        cos_sin=_table(table_rows, spec["rotary_dim"]),
        q_weight=weight(spec["head_dim"]),
        k_weight=weight(spec["head_dim"]),
        index_q_weight=weight(spec["index_head_dim"]),
        eps=EPS,
    )
    return proj, scratch, kwargs


def _deviation(out: torch.Tensor, ref: torch.Tensor) -> str:
    ulp = 2.0**-8
    o, r = out.float(), ref.float()
    row = r.abs().amax(dim=-1, keepdim=True).clamp_min(1e-9)
    elt = ((o - r).abs() / row).max().item() / ulp
    rms = ((o - r).pow(2).mean().sqrt() / r.pow(2).mean().sqrt()).item() / ulp
    cos = torch.nn.functional.cosine_similarity(o.flatten(), r.flatten(), dim=0).item()
    return (
        f"max abs {(o - r).abs().max().item():.6f}, elt {elt:.2f} ulp, "
        f"rms {rms:.3f} ulp, cos {cos:.8f}"
    )


def _main_cols(spec) -> int:
    return (spec["num_heads_q"] + spec["num_heads_k"]) * spec["head_dim"]


@pytest.mark.parametrize("cell", CELLS, ids=[c.why[:44] for c in CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811
    certifying(op)
    spec = cell.spec
    proj, scratch, kwargs = _build(spec, seed=_seed(cell.why))
    before, scratch_before = proj.clone(), scratch.clone()
    ref_proj, ref_iq = op.reference(proj, **kwargs)
    assert torch.equal(proj, before), "the reference mutated its input"
    out_proj, out_iq = op(proj, **kwargs)
    assert out_proj is proj and out_iq is kwargs["index_q"]
    main = _main_cols(spec)
    t = spec["tokens"]
    flat_ref = ref_iq.reshape(t, -1)
    flat_out = out_iq.reshape(t, -1)
    print(f"\n  {cell.why[:54]}: main {_deviation(proj[:, :main], ref_proj[:, :main])}")
    print(f"  {cell.why[:54]}: index {_deviation(flat_out, flat_ref)}")
    # fp32 throughout and one rounding, against an fp64 reference over the same
    # table: the two can differ by one output rounding step, which is up to 2
    # ulp of the row scale (an element just above a power of two in a row whose
    # largest magnitude sits just below the next one). Measured: max 1.78 ulp
    # element-wise (qwen4_35b M=32768), relative RMS <= 0.011 ulp, so the RMS gate is tight.
    assert_within_ulp(proj[:, :main], ref_proj[:, :main], element_ulp=2.0, rms_ulp=0.25)
    assert_within_ulp(flat_out, flat_ref, element_ulp=2.0, rms_ulp=0.25)
    assert torch.equal(proj[:, main:], before[:, main:]), "a column past the main k heads moved"
    heads = spec["index_heads"]
    assert torch.equal(scratch[:, heads:], scratch_before[:, heads:]), (
        "index_q wrote past its heads"
    )


def _launch_of(tokens: int) -> str:
    """The launch `__call__` makes at this geometry (`_cute_ok` holds for it; see
    `test_mrope_both_planes_qwen4_35b`)."""
    if tokens >= _CUTE_MIN_TOKENS:
        return "cute"
    return "triton %d-head/%d-warp" % _launch(tokens)


def test_qwen4_35b_cells_reach_every_launch_and_its_last_row() -> None:
    """qwen4_35b_a3b_bf16's cells run every launch its forward reaches, and the last row count of
    each launch below the CuTe kernel's, so a bound that moves off a cell fails here rather than
    leaving a cell's `why` naming a launch it no longer runs."""
    tokens = {c.spec["tokens"] for c in TARGET_CELLS["qwen4_exp/qwen4_35b_a3b_bf16__sm_103__tp1"]}
    assert {_launch_of(t) for t in tokens} == {
        "triton 1-head/2-warp",
        "triton 2-head/2-warp",
        "triton 8-head/8-warp",
        "cute",
    }
    for last in (16, 64, _CUTE_MIN_TOKENS - 1):
        assert last in tokens and _launch_of(last) != _launch_of(last + 1), last


@pytest.mark.parametrize("tokens", [16, _CUTE_MIN_TOKENS], ids=["triton-M16", "cute-M1024"])
def test_mrope_both_planes_qwen4_35b(tokens: int) -> None:
    """3-D interleaved mRoPE (11, 10) on BOTH the main and index planes at positions to 1048576,
    on both the Triton and CuTe DSL paths, with wrong-wiring negative controls."""
    spec = dict(tokens=tokens, max_position=1048576, **_QWEN4_35B)
    proj0, scratch0, kwargs = _build(spec, seed=_seed(f"mrope-both-{tokens}"))
    main = _main_cols(spec)
    weights = (kwargs["q_weight"], kwargs["k_weight"], kwargs["index_q_weight"])
    assert _cute_ok(
        proj0,
        kwargs["index_q"],
        kwargs["cos_sin"],
        weights,
        spec["num_heads_q"],
        spec["num_heads_k"],
        spec["head_dim"],
        spec["index_heads"],
        spec["index_head_dim"],
        spec["index_q_col"],
        spec["rotary_dim"],
    )

    def run(**over):
        p = proj0.clone()
        s = scratch0.clone()
        kw = dict(kwargs, index_q=s[:, : spec["index_heads"]], **over)
        with validating(op):
            return op(p, **kw)

    def ref(**over):
        return op.reference(proj0, **{**kwargs, **over})

    got_proj, got_iq = run()
    ref_proj, ref_iq = ref()
    assert_within_ulp(got_proj[:, :main], ref_proj[:, :main], element_ulp=2.0, rms_ulp=0.25)
    assert_within_ulp(
        got_iq.reshape(tokens, -1), ref_iq.reshape(tokens, -1), element_ulp=2.0, rms_ulp=0.25
    )

    # Wrong wirings must miss the band by orders of magnitude on the affected plane(s).
    pos = kwargs["position_ids"]
    swapped_proj, swapped_iq = ref(position_ids=pos[[0, 2, 1]].contiguous())
    coord0_proj, coord0_iq = ref(
        mrope_section1=0, mrope_section2=0, index_mrope_section1=0, index_mrope_section2=0
    )
    for label, wrong_main, wrong_iq in (
        ("coord0-only", coord0_proj[:, :main], coord0_iq.reshape(tokens, -1)),
        ("rows-1-2-swapped", swapped_proj[:, :main], swapped_iq.reshape(tokens, -1)),
    ):
        for plane_name, got, wrong in (
            ("main", got_proj[:, :main], wrong_main),
            ("index", got_iq.reshape(tokens, -1), wrong_iq),
        ):
            far = (got.float() - wrong.float()).abs().max().item()
            print(f"\n  [{tokens}] {label} {plane_name}: max abs {far:.6f}")
            assert far > 1.0, f"{label} {plane_name} indistinguishable ({far})"
            with pytest.raises(AssertionError):
                assert_within_ulp(got, wrong, element_ulp=2.0, rms_ulp=0.25)

    # Pair 31 depends on section1=11 (3*11 > 31 vs 3*10 <= 31) on both planes independently.
    alt_main_proj, alt_main_iq = run(mrope_section1=10)
    assert not torch.equal(alt_main_proj[:, :main], got_proj[:, :main])
    assert torch.equal(alt_main_iq, got_iq)
    alt_idx_proj, alt_idx_iq = run(index_mrope_section1=10)
    assert torch.equal(alt_idx_proj[:, :main], got_proj[:, :main])
    assert not torch.equal(alt_idx_iq, got_iq)

    # Text tokens (three agreeing position rows) reduce bitwise to plain (0, 0) rope on both planes.
    flat = pos[0]
    three_equal = flat.expand(3, tokens).contiguous()
    eq_proj, eq_iq = run(position_ids=three_equal)
    plain_proj, plain_iq = run(
        position_ids=three_equal,
        mrope_section1=0,
        mrope_section2=0,
        index_mrope_section1=0,
        index_mrope_section2=0,
    )
    assert torch.equal(eq_proj, plain_proj)
    assert torch.equal(eq_iq, plain_iq)


def test_cute_matches_triton_bitwise_qwen4_35b() -> None:
    """At qwen4_35b_a3b_bf16's geometry (16 q heads, 3-D mRoPE on both planes, positions to
    1048576), the CuTe DSL `_NormRopeRing` kernel is bitwise identical to Triton's 8-head launch."""
    spec = dict(tokens=_CUTE_MIN_TOKENS, max_position=1048576, **_QWEN4_35B)
    proj_c, scratch_c, kw_c = _build(spec, seed=_seed("cute-vs-triton-qwen4-35b"))
    proj_t, scratch_t = proj_c.clone(), scratch_c.clone()
    iq_t = scratch_t[:, : spec["index_heads"]]
    sections = (
        spec["mrope_section1"],
        spec["mrope_section2"],
        spec["index_mrope_section1"],
        spec["index_mrope_section2"],
    )
    _launch_cute(
        proj_c,
        kw_c["index_q"],
        kw_c["position_ids"],
        kw_c["cos_sin"],
        kw_c["q_weight"],
        kw_c["k_weight"],
        kw_c["index_q_weight"],
        spec["num_heads_q"],
        spec["index_q_col"],
        EPS,
        sections,
    )
    _launch_triton(
        proj_t,
        iq_t,
        kw_c["position_ids"],
        kw_c["cos_sin"],
        kw_c["q_weight"],
        kw_c["k_weight"],
        kw_c["index_q_weight"],
        spec["num_heads_q"],
        spec["num_heads_k"],
        spec["head_dim"],
        spec["index_heads"],
        spec["index_head_dim"],
        spec["index_q_col"],
        spec["rotary_dim"],
        EPS,
        sections,
    )
    assert torch.equal(proj_c, proj_t), "CuTe main plane differs from Triton 8-head launch"
    assert torch.equal(kw_c["index_q"], iq_t), "CuTe index plane differs from Triton 8-head launch"


@pytest.mark.parametrize(
    "spec",
    [
        dict(tokens=4, **CKPT),
        dict(tokens=16, max_position=1048576, **_QWEN4_35B),
        dict(tokens=64, max_position=1048576, **_QWEN4_35B),
        dict(tokens=256, max_position=1048576, **_QWEN4_35B),
    ],
    ids=["qwen3_8-M4", "qwen4_35b-M16-pos1M", "qwen4_35b-M64-pos1M", "qwen4_35b-M256-pos1M"],
)
def test_cuda_graph_replay_reads_fresh_inputs(spec) -> None:
    """Captured once, replayed after the inputs are rewritten in place:
    the replay equals an eager call on the new inputs, bit for bit. qwen4_35b_a3b_bf16's decode
    graphs reach each Triton launch: 16 rows (1-head), 64 (2-head, decode batch 64) and 256
    (8-head, MTP depth-3 verify of batch 64, the largest captured row count)."""
    proj, scratch, kwargs = _build(spec, seed=_seed(f"graph-{spec['tokens']}"))
    proj_new, _, kwargs_new = _build(spec, seed=_seed(f"graph-new-{spec['tokens']}"))
    eager_proj, eager_scratch = proj_new.clone(), scratch.clone()
    eager_kwargs = dict(kwargs_new, index_q=eager_scratch[:, : spec["index_heads"]])
    op(eager_proj, **eager_kwargs)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        op(proj.clone(), **dict(kwargs, index_q=scratch.clone()[:, : spec["index_heads"]]))
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        op(proj, **kwargs)
    proj.copy_(proj_new)
    for name in ("position_ids", "q_weight", "k_weight", "index_q_weight"):
        kwargs[name].copy_(kwargs_new[name])
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(proj, eager_proj)
    assert torch.equal(kwargs["index_q"], eager_kwargs["index_q"])


@pytest.mark.parametrize(
    "spec, bad_pos",
    [
        (dict(tokens=3, **CKPT), TABLE_ROWS),
        (dict(tokens=3, max_position=1048576, **_QWEN4_35B), 1048576),
    ],
    ids=["qwen3_8-262144", "qwen4_35b-1048576"],
)
def test_guard_refuses_a_position_past_the_table(spec, bad_pos: int) -> None:
    """An out-of-range position would read past the rope table."""
    proj, _, kwargs = _build(spec, seed=_seed(f"guard-{bad_pos}"))
    kwargs["position_ids"][0, 0] = bad_pos
    with validating(op), pytest.raises(AssertionError, match="past the rope table"):
        op(proj, **kwargs)

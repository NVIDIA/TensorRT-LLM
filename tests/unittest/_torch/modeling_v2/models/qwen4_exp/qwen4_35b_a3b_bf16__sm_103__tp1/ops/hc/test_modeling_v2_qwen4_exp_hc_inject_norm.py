# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test of the family entry `qwen4_exp_hc_inject_norm` at qwen4_35b_a3b_bf16's geometry.

The target calls the family's entry (`models/qwen4_exp/ops/hc/qwen4_exp_hc_inject_norm.py`)
unchanged; the entry's own cells (4 x 2560, the CuTe fold at top-10) are driven by its test in
the family tree. The cells here are the ones this target calls it with: 4 streams of 2048
(`text_config.hc_count`, `hidden_size`), eps 1e-6 (`rms_norm_eps`), the MoE sites' finalize
folded from the BF16 runner's un-finalized output at top-8 of 256 experts
(`num_experts_per_tok`, `num_experts`), rows from one decode token to max_num_tokens 8192 (the
gates) and 32768 (the release deployment, chunked prefill off). The MTP front's site
(`_mtp_front`) injects `fc_embedding`'s output at unit weight (`inject` `[T, 4]` ones), which
is bitwise the bf16 add of the built-in's front end; its cell holds that too.

At hidden 2048 `_fold_cute_ok` (2048 < hidden <= 4096) refuses the CuTe fold kernel, so every
call here runs the Triton kernel: eight warps a program below `_FEW_WARPS_MIN_ROWS` rows, two
from it, two streams a program with the fold. Each cell records its one launch and holds it to
that form. Gates as the family test's: one ulp of the activation dtype against the float64
reference, widened at the MoE sites by the combine's own rounding (`_compare_moe`). Beyond the
cells: the decode forms under CUDA-graph replay, and the band's separation from two wrong
variants.
"""

import sys
import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Cell
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.hc.qwen4_exp_hc_inject_norm import (  # noqa: E501
    qwen4_exp_hc_inject_norm as op,
)

__extra_import_path__ = ["../../../../.."]
from _validating import certifying  # noqa: E402,F401 — path above; fixture by name

assert torch.cuda.is_available(), "qwen4_exp_hc_inject_norm requires a CUDA device"

#: The entry's module (its kernels and dispatch guards).
M = sys.modules[type(op).__module__]

DEV = "cuda"
HC_COUNT = 4
HIDDEN = 2048
EPS = 1e-6
TOP_K = 8
# The grouped-norm weights of the 80 trunk sites (`layers.*.{attn,mlp}_hyper_connection.hc_norm`):
# RMS from 0.348 to 1.409, median 0.542; the extremes are layer 0's attention-side norm (the
# norm-only first site), -6.5 and 13.0.
GAMMA_RMS = 0.542
GAMMA_MIN = -6.5
GAMMA_MAX = 13.0
# The stack-final mixer's norm weight (`hyper_connection_mixer.hc_norm.weight`), which the last
# layer's MoE site normalizes with: RMS 2.766, from -0.543 to 10.125, 97.7% positive. The MTP
# layer's mixer (`mtp.hyper_connection_mixer.hc_norm.weight`) has the same form: RMS 3.519,
# -0.516 to 11.0.
FINAL_GAMMA_RMS = 2.766
FINAL_GAMMA_MIN = -0.543
FINAL_GAMMA_MAX = 10.125
# The MTP layer's attention-side norm weight (`mtp.layers.0.attn_hyper_connection.hc_norm.weight`),
# which the MTP front's site normalizes with: RMS 1.195, from -0.875 to 12.6875, 53.6% positive.
MTP_FRONT_GAMMA_RMS = 1.195
MTP_FRONT_GAMMA_MIN = -0.875
MTP_FRONT_GAMMA_MAX = 12.6875
#: The release deployment's max_num_tokens (chunked prefill off): a prefill step's rows, and a
#: prefill-time draft step's.
RELEASE_MAX_NUM_TOKENS = 32768


def _cell(why: str, rows: int, **spec) -> Cell:
    return Cell(why=why, spec=dict(rows=rows, **spec))


# spec: rows, inject (True), unit_inject (False: the injection weights are [T, 4] ones), moe
# (False: shared + gate_logits [T, 1] too), fold (0: top-k of the finalize folded in), drop
# (False: three slots -1), site ("trunk": a trunk site's norm weight; "stack_final": the
# stack-final mixer's; "mtp_front": the MTP layer's attention-side norm). Rows: decode 1 per
# request, MTP-3 verify 4, batches to 64 (captured, 256 rows at most); prefill eager to
# max_num_tokens 8192 (the gates) and 32768 (the release deployment).
CELLS: tuple[Cell, ...] = (
    _cell("decode 1 row, attention / GDN site: inject, eight-warp form", 1),
    _cell("decode batch 64, attention / GDN site: inject, eight-warp form", 64),
    _cell("MTP-3 verify 64 x 4 rows, attention / GDN site: inject, the captured maximum", 256),
    _cell("prefill 8192 rows (max_num_tokens), attention / GDN site: inject, two-warp form", 8192),
    _cell("decode 1 row, MoE site: combine + top-8 finalize fold", 1, moe=True, fold=TOP_K),
    _cell("decode batch 64, MoE site: combine + top-8 finalize fold", 64, moe=True, fold=TOP_K),
    # Every expert is local at tp1, so the runner maps no slot to -1 here; the cell holds the
    # entry's skip of a -1 slot at this geometry all the same.
    _cell(
        "MTP-3 verify 256 rows, MoE site: combine + top-8 fold, three slots -1",
        256,
        moe=True,
        fold=TOP_K,
        drop=True,
    ),
    _cell("prefill 8192 rows, MoE site: combine over finalized rows, two-warp", 8192, moe=True),
    _cell("norm only at decode: the stack's first site (layer 0 attention norm)", 1, inject=False),
    _cell("norm only at 8192 rows: the stack's first site, prefill, two-warp", 8192, inject=False),
    _cell(
        "decode batch 64, last MoE site: combine + top-8 fold, stack-final norm weight",
        64,
        moe=True,
        fold=TOP_K,
        site="stack_final",
    ),
    _cell(
        "prefill 32768 rows (release max_num_tokens), attention / GDN site: inject, two-warp",
        RELEASE_MAX_NUM_TOKENS,
    ),
    _cell(
        "prefill 32768 rows (release), MoE site: combine over finalized rows, two-warp",
        RELEASE_MAX_NUM_TOKENS,
        moe=True,
    ),
    _cell(
        "MTP front 32768 rows (release prefill-time draft): unit-weight inject of x_e",
        RELEASE_MAX_NUM_TOKENS,
        unit_inject=True,
        site="mtp_front",
    ),
)


def _ulp_ratio(out: torch.Tensor, ref: torch.Tensor) -> float:
    """Worst element's distance from `ref` in units of `eps(dtype) * |ref|`
    (one ulp of the reference value, or a little more). 1 means one ulp."""
    eps = torch.finfo(ref.dtype).eps
    ref64 = ref.double()
    tiny = torch.finfo(ref.dtype).tiny
    return ((out.double() - ref64).abs() / (eps * ref64.abs() + tiny)).max().item()


def _distribution(got: torch.Tensor, want: torch.Tensor) -> str:
    """Relative L2, cosine and the count of elements that differ, for the report."""
    g, w = got.double().flatten(), want.double().flatten()
    rel_l2 = ((g - w).norm() / w.norm().clamp_min(1e-300)).item()
    cos = torch.nn.functional.cosine_similarity(g, w, dim=0).item()
    return f"rel_l2 {rel_l2:.2e} cos {cos:.9f} differ {int((got != want).sum())}/{got.numel()}"


def _compare(out, ref) -> None:
    """Both outputs within one ulp of the float64 result rounded once.

    The op rounds each output once from an fp32 value whose own error is
    ~1e-6 relative (a 16-bit product is exact in fp32; the RMS is a 2048-term
    fp32 sum), so it can differ from the once-rounded float64 value only where
    the two straddle a rounding midpoint: by exactly one ulp."""
    for got, want in zip(out, ref):
        assert got.dtype == want.dtype and got.shape == want.shape
        ratio = _ulp_ratio(got, want)
        assert ratio <= 1.0, f"{ratio:.4g} ulp"


def _combine(block_out, shared, gate_logits) -> torch.Tensor:
    """The MoE block output in float64, rounded once to `block_out`'s dtype."""
    s = torch.sigmoid(gate_logits.double().reshape(-1, 1))
    return (block_out.double() + s * shared.double()).to(block_out.dtype)


def _routed(block_out, topk_weights, topk_rows):
    """The routed rows: `block_out` itself, or with the fold the float64 finalize of
    the permuted rows rounded once."""
    if topk_rows is None:
        return block_out
    valid = (topk_rows >= 0).unsqueeze(-1)
    picked = block_out.double()[topk_rows.clamp(min=0).long()]
    w = topk_weights.double().unsqueeze(-1)
    return torch.where(valid, picked * w, 0.0).sum(1).to(block_out.dtype)


def _moe_ratios(args, out, ref) -> tuple[float, float]:
    """`hc_out` against its band and `normed` in ulp, at a MoE site.

    `hc_out`: the op's combine is an fp32 value rounded once, the reference's a
    float64 value rounded once; where the two straddle a rounding midpoint they
    differ by one ulp of the block output, and the accumulate carries that
    scaled by `inject`. So the band is one ulp of `hc_out` plus one ulp of the
    combine times `|inject|`, element by element. With the finalize fold the
    routed row has its own rounding (fp32 FMAs against the float64 sum), one
    more ulp of the routed row times `|inject|`.

    `normed`: one ulp of the float64 norm of the residual the op stored,
    `reference(hc_out, None, None, ...)` -- the dataflow the op states."""
    hyper_input, block_out, inject, gamma, eps, c, shared, gate = args[:8]
    topk_weights, topk_rows = args[8:] if len(args) > 8 else (None, None)
    (hc, normed), (ref_hc, _) = out, ref
    assert hc.dtype == ref_hc.dtype and hc.shape == ref_hc.shape
    feps, tiny = torch.finfo(ref_hc.dtype).eps, torch.finfo(ref_hc.dtype).tiny
    routed = _routed(block_out, topk_weights, topk_rows)
    b = _combine(routed, shared, gate).double().abs()
    if topk_rows is not None:
        b = b + routed.double().abs()
    band = feps * ref_hc.double().abs() + (
        feps * b.unsqueeze(-2) * inject.double().abs().unsqueeze(-1)
    ).flatten(-2)
    hc_ratio = ((hc.double() - ref_hc.double()).abs() / (band + tiny)).max().item()
    own = op.reference(hc, None, None, gamma, eps, c)[1]
    return hc_ratio, _ulp_ratio(normed, own)


def _compare_moe(args, out, ref) -> None:
    hc_ratio, normed_ratio = _moe_ratios(args, out, ref)
    assert hc_ratio <= 1.0, f"hc_out {hc_ratio:.4g}x the band"
    assert normed_ratio <= 1.0, f"normed {normed_ratio:.4g} ulp"


def _build(spec, seed):
    rows, width, dtype = spec["rows"], HC_COUNT * HIDDEN, torch.bfloat16
    g = torch.Generator(device=DEV).manual_seed(seed)
    hyper_input = (torch.randn(rows, width, generator=g, device=DEV) * 3.0).to(dtype)
    site = spec.get("site", "trunk")
    if site == "stack_final":
        gamma = torch.randn(width, generator=g, device=DEV).abs() * FINAL_GAMMA_RMS
        gamma = gamma.clamp(max=FINAL_GAMMA_MAX)
        gamma[0], gamma[width // 2] = FINAL_GAMMA_MAX, FINAL_GAMMA_MIN
    elif site == "mtp_front":
        gamma = torch.randn(width, generator=g, device=DEV) * MTP_FRONT_GAMMA_RMS
        gamma = gamma.clamp(MTP_FRONT_GAMMA_MIN, MTP_FRONT_GAMMA_MAX)
        gamma[0], gamma[width // 2] = MTP_FRONT_GAMMA_MAX, MTP_FRONT_GAMMA_MIN
    else:
        gamma = torch.randn(width, generator=g, device=DEV) * GAMMA_RMS
        gamma[0], gamma[width // 2] = GAMMA_MAX, GAMMA_MIN
    gamma = gamma.to(dtype)
    block_out = inject = shared = gate_logits = None
    if spec.get("inject", True):
        block_out = (torch.randn(rows, HIDDEN, generator=g, device=DEV) * 2.0).to(dtype)
        if spec.get("unit_inject", False):
            # The MTP front's `_MtpWeights.unit_inject` rows: `x_e` added to every stream.
            inject = torch.ones(rows, HC_COUNT, dtype=dtype, device=DEV)
        else:
            # The site's injection weights, 2 * sigmoid(.), in (0, 2).
            inject = (2.0 * torch.sigmoid(torch.randn(rows, HC_COUNT, generator=g, device=DEV))).to(
                dtype
            )
    if spec.get("moe", False):
        shared = (torch.randn(rows, HIDDEN, generator=g, device=DEV) * 2.0).to(dtype)
        gate_logits = (torch.randn(rows, 1, generator=g, device=DEV) * 2.0).to(dtype)
    top_k = spec.get("fold", 0)
    if not top_k:
        return hyper_input, block_out, inject, gamma, EPS, HC_COUNT, shared, gate_logits
    # The BF16 runner's un-finalized triple, as `trtllm::bf16_moe_runner` stores it: the
    # permuted FC2 rows `[P, hidden]` bf16 (P padded past the slots), the Renormalize routing
    # weights `[T, k]` bf16 and `expanded_idx_to_permuted_idx` `[T, k]` int32.
    n_perm = rows * top_k + 37
    block_out = (torch.randn(n_perm, HIDDEN, generator=g, device=DEV) * 2.0).to(dtype)
    order = torch.randperm(n_perm, generator=g, device=DEV)[: rows * top_k]
    topk_rows = order.reshape(rows, top_k).to(torch.int32)
    if spec.get("drop"):
        topk_rows[:, -3:] = -1
    topk_weights = torch.softmax(torch.randn(rows, top_k, generator=g, device=DEV), -1).to(dtype)
    return (
        hyper_input,
        block_out,
        inject,
        gamma,
        EPS,
        HC_COUNT,
        shared,
        gate_logits,
        topk_weights,
        topk_rows,
    )


class _Launches:
    """The entry's Triton kernel, recording each launch's grid and keyword arguments."""

    def __init__(self, kernel):
        self.kernel = kernel
        self.seen = []

    def __getattr__(self, name):
        # `fn` and `warmup`: what `warm_variants` reads off the kernel.
        return getattr(self.kernel, name)

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            self.seen.append((grid, kwargs))
            return self.kernel[grid](*args, **kwargs)

        return launch


def _no_cute_fold(*args, **kwargs):
    raise AssertionError("the CuTe fold kernel ran at hidden 2048; no cell here certifies it")


@pytest.mark.parametrize("cell", CELLS, ids=[c.why[:44] for c in CELLS])
def test_certified_cells(cell, certifying, monkeypatch) -> None:  # noqa: F811 — fixture by name
    certifying(op)
    launches = _Launches(M._hc_inject_norm_kernel)
    monkeypatch.setattr(M, "_hc_inject_norm_kernel", launches)
    monkeypatch.setattr(M, "_fold_cute", _no_cute_fold)
    args = _build(cell.spec, seed=zlib.crc32(cell.why.encode()) % 2**31)
    before = [a.clone() if isinstance(a, torch.Tensor) else a for a in args]
    hc, normed = op(*args)
    for a, b in zip(args, before):
        assert not isinstance(a, torch.Tensor) or torch.equal(a, b), "every input is read-only"

    rows, fold = cell.spec["rows"], cell.spec.get("fold", 0)
    spp = 2 if fold else 1
    assert len(launches.seen) == 1, launches.seen
    grid, kw = launches.seen[0]
    assert grid == (rows * HC_COUNT // spp,)
    assert (kw["HIDDEN"], kw["BLOCK"], kw["HC_COUNT"], kw["TOPK"]) == (HIDDEN, 2048, HC_COUNT, fold)
    assert kw["STREAMS_PER_PROGRAM"] == spp
    assert kw["num_warps"] == (8 if rows < M._FEW_WARPS_MIN_ROWS else 2)

    if args[1] is None:
        assert hc is args[0], "norm-only returns hyper_input itself"
    else:
        assert hc.is_contiguous() and hc.data_ptr() != args[0].data_ptr(), "hc_out is fresh"
    assert normed.is_contiguous()
    ref = op.reference(*args)
    print(
        f"\n[{cell.why}] hc_out {_distribution(hc, ref[0])}; normed {_distribution(normed, ref[1])}"
    )
    if args[6] is None:
        _compare((hc, normed), ref)
    else:
        _compare_moe(args, (hc, normed), ref)
    if cell.spec.get("unit_inject", False):
        # At unit weight the accumulate is the fp32 add rounded once: bitwise the front end's
        # bf16 `x_h + x_e` broadcast onto every stream.
        bf16_add = (args[0].unflatten(-1, (HC_COUNT, HIDDEN)) + args[1].unsqueeze(-2)).flatten(-2)
        assert torch.equal(hc, bf16_add), "the unit-weight injection is not the bf16 add"


@pytest.mark.parametrize(
    "spec",
    [dict(rows=64, moe=True, fold=TOP_K), dict(rows=256), dict(rows=64, inject=False)],
    ids=["fold-64", "inject-256", "norm-only-64"],
)
def test_decode_forms_under_graph_replay(spec) -> None:
    """The decode sites run inside the captured step: after an eager first call (which
    compiles both warp forms), a captured call replayed over fresh operands copied into its
    inputs is bitwise the eager call on those operands."""
    static = _build(spec, seed=101)
    fresh = _build(spec, seed=202)
    op(*static)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        hc, normed = op(*static)
    for dst, src in zip(static, fresh):
        if isinstance(dst, torch.Tensor):
            dst.copy_(src)
    graph.replay()
    torch.cuda.synchronize()
    want_hc, want_normed = op(*fresh)
    assert torch.equal(hc, want_hc)
    assert torch.equal(normed, want_normed)


def test_the_band_rejects_wrong_variants() -> None:
    """Negative controls for the gates above, at a 64-row fold cell: a norm over the whole
    8192-column residual (what the MTP layer's `pre_fc_norm_hidden` computes, not this op) and a
    finalize that drops the last slot each land far outside the band the correct op meets."""
    args = _build(dict(rows=64, moe=True, fold=TOP_K), seed=303)
    hc, normed = op(*args)
    gamma = args[3]
    whole_width = op.reference(hc, None, None, gamma, EPS, 1)[1]
    ratio = _ulp_ratio(normed, whole_width)
    print(f"\nwhole-width norm: {ratio:.4g} ulp of normed")
    assert ratio > 10.0
    dropped = args[9].clone()
    dropped[:, -1] = -1
    wrong = op.reference(*args[:9], dropped)
    hc_ratio, _ = _moe_ratios(args, (hc, normed), wrong)
    print(f"finalize without its last slot: {hc_ratio:.4g}x the hc_out band")
    assert hc_ratio > 10.0

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DEP_ROUTER_FOLD ops on an SM107 GPU (``minimax_m31_router_fold_operand`` / ``_router_fold_gemm`` /
``_add_rmsnorm_fold`` and the family fold of ``minimax_m3/router_fold.py``).

* The fold operand is the exact BF16 value of an MXFP8 row (128x4-swizzled scales) beside the residual row.
* The fold GEMM's partials over K-chunks match an fp64 product of the same BF16 operands.
* The fold norm writes the plain norm's outputs bit for bit (normalized rows, residual, the shared MXFP8 hand-off) and
  logits = rstd x the partials summed; a perturbed partial changes exactly its logit (negative control).
* End to end with a real fold weight: the folded logits are the fp64 fold of the served math (rel-L2 < 1e-4) and closer
  to the fp64 router than the stock BF16-split router.
* DEP_ROUTER_FOLD_FULL_JOIN: in a CUDA graph, the PDL fold norm joined through ``fold_done_event`` behind a delayed aux
  branch (poisoned, then written partials) writes the eager outputs on every replay.
"""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2._router_index import NoTarget
from tensorrt_llm._torch.modeling_v2.models.minimax_m3 import router_fold as fold
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.native import family_ops


def _family_has(name: str) -> bool:
    try:
        return hasattr(family_ops(), name)
    except NoTarget:
        return False


H, A, E = 6144, 8192, 128
EPS = 1e-6
ROWS = (1, 24, 64, 80, 93, 128)

_OPS = (
    "minimax_m31_router_fold_operand",
    "minimax_m31_router_fold_gemm",
    "minimax_m31_add_rmsnorm_fold",
    "minimax_m31_add_rmsnorm",
)


def _ready() -> bool:
    return (
        torch.cuda.is_available()
        and torch.cuda.get_device_capability() == (10, 7)
        and all(_family_has(name) for name in _OPS)
    )


pytestmark = pytest.mark.skipif(
    not _ready(), reason="needs an SM107 GPU and the DEP_ROUTER_FOLD ops"
)


def _deq_linear(q: torch.Tensor, s: torch.Tensor, n: int, k: int) -> torch.Tensor:
    return q.view(torch.float8_e4m3fn).double().view(n, k // 32, 32) * torch.exp2(
        s.view(torch.uint8)[: n * (k // 32)].double().view(n, k // 32, 1) - 127.0
    )


@pytest.mark.parametrize("rows", ROWS)
def test_fold_operand_is_exact(rows):
    torch.manual_seed(rows)
    a = (torch.randn(rows, A, device="cuda") * 3.0).to(torch.bfloat16)
    q, sf = torch.ops.trtllm.mxfp8_quantize(a, True)
    ql, sfl = torch.ops.trtllm.mxfp8_quantize(a, False)
    res = torch.randn(rows, H, device="cuda").to(torch.bfloat16)
    out = torch.full((rows, A + H), float("nan"), device="cuda", dtype=torch.bfloat16)
    family_ops().minimax_m31_router_fold_operand(q, sf.view(torch.uint8), res, out)
    assert torch.equal(out[:, :A].double(), _deq_linear(ql, sfl, rows, A).view(rows, A))
    assert torch.equal(out[:, A:], res)


@pytest.mark.parametrize("rows", (24, 80, 128))
def test_fold_gemm_partials(rows):
    torch.manual_seed(100 + rows)
    k = A + H
    x = (torch.randn(rows, k, device="cuda")).to(torch.bfloat16)
    w = (torch.randn(fold.TERMS * E, k, device="cuda") * 0.02).to(torch.bfloat16)
    p = torch.empty(fold.SPLITS, rows, fold.TERMS * E, device="cuda", dtype=torch.float32)
    family_ops().minimax_m31_router_fold_gemm(x, w, p)
    kc = k // fold.SPLITS
    ref = torch.stack(
        [
            x[:, s * kc : (s + 1) * kc].double() @ w[:, s * kc : (s + 1) * kc].double().t()
            for s in range(fold.SPLITS)
        ]
    )
    # fp32 accumulation over a K-chunk of 1792 products: ~1e-6 relative to the fp64 sum
    assert float((p.double() - ref).norm() / ref.norm()) < 1e-5
    p2 = torch.empty_like(p)
    family_ops().minimax_m31_router_fold_gemm(x, w, p2)
    assert torch.equal(p, p2)


@pytest.mark.parametrize("rows", ROWS)
@pytest.mark.parametrize("mxfp8", (False, True))
def test_fold_norm_keeps_the_norm_outputs_and_writes_the_logits(rows, mxfp8):
    torch.manual_seed(200 + rows)
    x0 = torch.randn(rows, H, device="cuda").to(torch.bfloat16)
    r0 = torch.randn(rows, H, device="cuda").to(torch.bfloat16)
    g = (1.0 + 0.1 * torch.randn(H, device="cuda")).to(torch.bfloat16)
    p = torch.randn(fold.SPLITS, rows, fold.TERMS * E, device="cuda")
    sf_bytes = (rows + 127) // 128 * 128 * (H // 32)

    def plain():
        x, r = x0.clone(), r0.clone()
        q = torch.empty(rows, H, device="cuda", dtype=torch.float8_e4m3fn) if mxfp8 else None
        sf = torch.zeros(sf_bytes, device="cuda", dtype=torch.uint8) if mxfp8 else None
        family_ops().minimax_m31_add_rmsnorm(x, r, g, EPS, q, sf, None, False)
        return x, r, q, sf

    def folded(parts):
        x, r = x0.clone(), r0.clone()
        q = torch.empty(rows, H, device="cuda", dtype=torch.float8_e4m3fn) if mxfp8 else None
        sf = torch.zeros(sf_bytes, device="cuda", dtype=torch.uint8) if mxfp8 else None
        logits = torch.full((rows, E), float("nan"), device="cuda")
        family_ops().minimax_m31_add_rmsnorm_fold(
            x, r, g, EPS, q, sf, parts, logits, fold.TERMS, False
        )
        return x, r, q, sf, logits

    xs, rs, qs, sfs = plain()
    xf, rf, qf, sff, logits = folded(p)
    assert torch.equal(xf, xs) and torch.equal(rf, rs)
    if mxfp8:
        assert torch.equal(qf.view(torch.uint8), qs.view(torch.uint8)) and torch.equal(sff, sfs)
    h = x0.float() + r0.float()
    rstd = torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + EPS).double()
    ref = rstd * p.double().view(fold.SPLITS, rows, fold.TERMS, E).sum((0, 2))
    assert torch.isfinite(logits).all()
    assert float((logits.double() - ref).norm() / ref.norm()) < 1e-5
    # negative control: one perturbed partial moves exactly its own logit
    p2 = p.clone()
    p2[fold.SPLITS - 1, rows - 1, 2 * E + 5] += 1.0
    logits2 = folded(p2)[4]
    diff = (logits2 != logits).nonzero().tolist()
    assert diff == [[rows - 1, 5]]


@pytest.mark.parametrize("rows", (24, 64, 80))
def test_folded_router_end_to_end(rows):
    torch.manual_seed(300 + rows)
    wo = (torch.randn(H, A, device="cuda") * 0.02).to(torch.bfloat16)
    wq, wsf = torch.ops.trtllm.mxfp8_quantize(wo, True)
    wr = torch.randn(E, H, device="cuda") * 0.02
    g = (1.0 + 0.1 * torch.randn(H, device="cuda")).to(torch.bfloat16)
    folded = fold.fold_router_weight(wr, g, wq.view(torch.float8_e4m3fn), wsf)
    assert folded.shape == (fold.TERMS * E, A + H) and folded.dtype == torch.bfloat16
    a = (torch.randn(rows, A, device="cuda") * 0.5).to(torch.bfloat16)
    q, sf = torch.ops.trtllm.mxfp8_quantize(a, True)
    ql, sfl = torch.ops.trtllm.mxfp8_quantize(a, False)
    res0 = (torch.randn(rows, H, device="cuda") * 0.5).to(torch.bfloat16)
    a_d = _deq_linear(ql, sfl, rows, A).view(rows, A)
    wo_d = fold.mxfp8_weight_fp64(wq.view(torch.float8_e4m3fn), wsf)
    o = (a_d @ wo_d.t()).to(
        torch.bfloat16
    )  # the o_proj output the norm adds (any bf16 rows of the served shape)
    operand = torch.empty(rows, A + H, device="cuda", dtype=torch.bfloat16)
    family_ops().minimax_m31_router_fold_operand(q, sf.view(torch.uint8), res0, operand)
    parts = torch.empty(fold.SPLITS, rows, fold.TERMS * E, device="cuda")
    family_ops().minimax_m31_router_fold_gemm(operand, folded, parts)
    x, r = o.clone(), res0.clone()
    logits = torch.empty(rows, E, device="cuda")
    family_ops().minimax_m31_add_rmsnorm_fold(
        x, r, g, EPS, None, None, parts, logits, fold.TERMS, False
    )
    h = o.float() + res0.float()
    rstd = torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + EPS)
    fold64 = fold.fold_logits_reference(a_d, res0, folded, rstd)
    assert float((logits.double() - fold64).norm() / fold64.norm()) < 1e-4
    # the fp64 router on the fp64 math (no bf16 rounding of o / h / x) and the stock BF16-split router
    h64 = a_d @ wo_d.t() + res0.double()
    x64 = h64 * torch.rsqrt(h64.pow(2).mean(-1, keepdim=True) + EPS) * g.double()
    ref = x64 @ wr.double().t()
    xs, rs = o.clone(), res0.clone()
    family_ops().minimax_m31_add_rmsnorm(xs, rs, g, EPS, None, None, None, False)
    from tensorrt_llm._torch.models.modeling_minimaxm3 import split_router_weight_bf16

    split = split_router_weight_bf16(wr)
    stock = torch.ops.trtllm.cublas_mm(
        torch.cat([xs] * 3, -1), split.t(), bias=None, out_dtype=torch.float32
    )
    err_fold = float((logits.double() - ref).norm() / ref.norm())
    err_stock = float((stock.double() - ref).norm() / ref.norm())
    assert err_fold < err_stock


@pytest.mark.parametrize("rows", (24, 32))
def test_fold_over_a_term_prefix(rows):
    """DEP_ROUTER_FOLD_TERMS: the fold GEMM over the first ``terms`` BF16 terms (a row prefix of the one folded weight,
    no copy) and the norm summing that many terms give rstd x [a | res] @ (those terms summed)^T; fewer terms move the
    logits farther from the fp64 router, in term order, and one term is still closer than the stock BF16-split router
    is on these operands."""
    torch.manual_seed(400 + rows)
    wo = (torch.randn(H, A, device="cuda") * 0.02).to(torch.bfloat16)
    wq, wsf = torch.ops.trtllm.mxfp8_quantize(wo, True)
    wr = torch.randn(E, H, device="cuda") * 0.02
    g = (1.0 + 0.1 * torch.randn(H, device="cuda")).to(torch.bfloat16)
    folded = fold.fold_router_weight(wr, g, wq.view(torch.float8_e4m3fn), wsf)
    a = (torch.randn(rows, A, device="cuda") * 0.5).to(torch.bfloat16)
    q, sf = torch.ops.trtllm.mxfp8_quantize(a, True)
    ql, sfl = torch.ops.trtllm.mxfp8_quantize(a, False)
    res0 = (torch.randn(rows, H, device="cuda") * 0.5).to(torch.bfloat16)
    a_d = _deq_linear(ql, sfl, rows, A).view(rows, A)
    wo_d = fold.mxfp8_weight_fp64(wq.view(torch.float8_e4m3fn), wsf)
    o = (a_d @ wo_d.t()).to(torch.bfloat16)
    operand = torch.empty(rows, A + H, device="cuda", dtype=torch.bfloat16)
    family_ops().minimax_m31_router_fold_operand(q, sf.view(torch.uint8), res0, operand)
    h = o.float() + res0.float()
    rstd = torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + EPS)
    h64 = a_d @ wo_d.t() + res0.double()
    ref = (
        h64 * torch.rsqrt(h64.pow(2).mean(-1, keepdim=True) + EPS) * g.double()
    ) @ wr.double().t()
    errs = {}
    # (terms, K-chunks): DEP_ROUTER_FOLD_TERMS runs one term over the site's 8 chunks; 16 chunks only reorder the sums
    for terms, splits in ((1, fold.SPLITS), (1, 16), (2, fold.SPLITS), (fold.TERMS, fold.SPLITS)):
        prefix = folded[: terms * E]
        assert prefix.is_contiguous() and prefix.data_ptr() == folded.data_ptr()
        parts = torch.full((splits, rows, terms * E), float("nan"), device="cuda")
        family_ops().minimax_m31_router_fold_gemm(operand, prefix, parts)
        x, r = o.clone(), res0.clone()
        logits = torch.full((rows, E), float("nan"), device="cuda")
        family_ops().minimax_m31_add_rmsnorm_fold(
            x, r, g, EPS, None, None, parts, logits, terms, False
        )
        own = fold.fold_logits_reference(a_d, res0, prefix, rstd, terms)
        assert float((logits.double() - own).norm() / own.norm()) < 1e-4, (terms, splits)
        errs[(terms, splits)] = float((logits.double() - ref).norm() / ref.norm())
    # the chunk count only reorders fp32 sums: the same error class
    assert abs(errs[(1, 16)] - errs[(1, fold.SPLITS)]) < 0.05 * errs[(1, fold.SPLITS)]
    errs = {terms: errs[(terms, fold.SPLITS)] for terms in (1, 2, fold.TERMS)}
    assert errs[1] > errs[2] > errs[fold.TERMS]
    xs, rs = o.clone(), res0.clone()
    family_ops().minimax_m31_add_rmsnorm(xs, rs, g, EPS, None, None, None, False)
    from tensorrt_llm._torch.models.modeling_minimaxm3 import split_router_weight_bf16

    stock = torch.ops.trtllm.cublas_mm(
        torch.cat([xs] * 3, -1),
        split_router_weight_bf16(wr).t(),
        bias=None,
        out_dtype=torch.float32,
    )
    assert errs[1] < float((stock.double() - ref).norm() / ref.norm())


@pytest.mark.parametrize("rows", (16, 24, 32))
def test_fold_norm_after_a_delayed_fold_branch_in_a_graph(rows):
    """DEP_ROUTER_FOLD_FULL_JOIN in a CUDA graph: the PDL fold norm after o_proj's stand-in (a PDL norm on the main
    stream) and a delayed aux branch that poisons the partials, sleeps, then writes them, joined through
    ``fold_done_event``: every replay's logits and norm outputs are bitwise the eager ones."""
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__dep import (  # noqa: E501
        router_fold as rf,
    )

    torch.manual_seed(300 + rows)
    g = (1.0 + 0.1 * torch.randn(H, device="cuda")).to(torch.bfloat16)
    x0 = torch.randn(rows, H, device="cuda").to(torch.bfloat16)
    r0 = torch.randn(rows, H, device="cuda").to(torch.bfloat16)
    good = torch.randn(fold.SPLITS, rows, fold.TERMS * E, device="cuda")
    parts = torch.empty_like(good)
    x, r, xa, ra = x0.clone(), r0.clone(), x0.clone(), r0.clone()
    logits = torch.empty(rows, E, device="cuda")
    aux = torch.cuda.Stream()

    def step():
        main = torch.cuda.current_stream()
        aux.wait_stream(main)
        with torch.cuda.stream(aux):
            parts.fill_(float("nan"))
            torch.cuda._sleep(100000)
            parts.copy_(good)
            done = rf.fold_done_event(aux, parts.device)
        family_ops().minimax_m31_add_rmsnorm(xa, ra, g, EPS, None, None, None, True)
        main.wait_event(done)
        family_ops().minimax_m31_add_rmsnorm_fold(
            x, r, g, EPS, None, None, parts, logits, fold.TERMS, True
        )

    def reset():
        for t, t0 in ((x, x0), (r, r0), (xa, x0), (ra, r0)):
            t.copy_(t0)
        logits.zero_()

    reset()
    step()
    torch.cuda.synchronize()
    want = [t.clone() for t in (x, r, logits)]
    assert torch.isfinite(logits).all()
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        reset()
        step()
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        step()
    for _ in range(10):
        reset()
        graph.replay()
        torch.cuda.synchronize()
        assert all(torch.equal(a, b) for a, b in zip((x, r, logits), want))

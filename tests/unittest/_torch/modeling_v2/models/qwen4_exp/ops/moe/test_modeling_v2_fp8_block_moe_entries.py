# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU tests for the FP8 MoE entries `fp8_block_scale_moe_runner__cached_dispatch`,
`moe_front_router_quant__decode`, `mtp_moe_combine_inject__decode`, `moe_tpb_decode__decode`
and `moe_prefill_grouped__prefill`: their certified cells and the paths no cell reaches."""

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Cell, true_fp32_matmul
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.hc.qwen4_exp_post_inject import (  # noqa: E501
    qwen4_exp_post_inject,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.moe import (  # noqa: E501
    fp8_block_scale_moe_runner__cached_dispatch as _runner_mod,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.moe import (  # noqa: E501
    moe_prefill_grouped__prefill as _grouped,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.moe import (  # noqa: E501
    moe_tpb_decode__decode as _tpb,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.moe.fp8_block_scale_moe_runner__cached_dispatch import (  # noqa: E501
    BLOCK,
    WIDE_DECODE_MIN_ROWS,
    WIDE_DECODE_SMALL_TACTICS,
    WIDE_DECODE_TACTIC,
    fp8_block_scale_moe_runner,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.moe.moe_front_router_quant__decode import (  # noqa: E501
    moe_front_router_quant,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.moe.mtp_moe_combine_inject__decode import (  # noqa: E501
    mtp_moe_combine_inject,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.moe.renorm_moe_routing_op import (  # noqa: E501
    renorm_moe_routing_op,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.quantization.fp8_quantize_1x128 import (  # noqa: E501
    fp8_quantize_1x128,
)
from tensorrt_llm._torch.moe.fused_shared_expert import fused_sigmoid_gate_mul_add

__extra_import_path__ = ["../../../.."]
from _cells import certified_cells  # noqa: E402 — needs the path declared above
from _validating import (  # noqa: E402,F401 — path above; fixture by name
    ULP,
    assert_within_ulp,
    certifying,
)

assert torch.cuda.is_available(), "the MoE and dense entries require a CUDA device"

DEV = "cuda"
_BF16_ULP = 2.0**-8


def _seed(text: str) -> int:
    return zlib.crc32(text.encode())


# ------------------------------------------------------- fp8_block_scale_moe_runner ---


def _moe_compare(out: torch.Tensor, ref: torch.Tensor) -> None:
    """Gate in bf16 ulp of each row's max: 16 element-wise, 0.75 RMS. Kernel and reference differ
    only by accumulation order and FC1 sums at e4m3 rounding boundaries (measured 6.65 / 0.306)."""
    assert out.dtype == ref.dtype == torch.bfloat16, (out.dtype, ref.dtype)
    assert out.shape == ref.shape, (out.shape, ref.shape)
    o, r = out.float(), ref.float()
    rowmax = r.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
    d = (o - r) / (rowmax * 2.0**-8)
    elt, rms = d.abs().max().item(), d.pow(2).mean().sqrt().item()
    assert elt <= 16.0, f"{elt:.2f} ulp element-wise > 16"
    assert rms <= 0.75, f"{rms:.3f} ulp RMS > 0.75"


#: The arguments a step writes: what a captured graph reads afresh on each replay.
STEP_INPUTS = ("hidden_states", "hidden_states_scale", "topk_weights", "topk_ids")

_WEIGHTS: dict = {}


def _weights(hidden: int, inter: int, experts: int, seed: int):
    """`(w1, w1s, w2, w2s)` drawn directly in e4m3 / fp32, so every value is exact. Cached: the
    checkpoint stack is 2.5 GB. Drawn 32 experts at a time to cap the fp32 transient."""
    key = (hidden, inter, experts, seed)
    if key not in _WEIGHTS:
        g = torch.Generator(device=DEV).manual_seed(seed)
        w1 = torch.empty(experts, 2 * inter, hidden, dtype=torch.float8_e4m3fn, device=DEV)
        w2 = torch.empty(experts, hidden, inter, dtype=torch.float8_e4m3fn, device=DEV)
        for lo in range(0, experts, 32):
            hi = min(lo + 32, experts)
            w1[lo:hi] = torch.randn(hi - lo, 2 * inter, hidden, device=DEV, generator=g)
            w2[lo:hi] = torch.randn(hi - lo, hidden, inter, device=DEV, generator=g)
        w1s = 0.01 + 0.02 * torch.rand(
            experts, 2 * inter // BLOCK, hidden // BLOCK, device=DEV, generator=g
        )
        w2s = 0.01 + 0.02 * torch.rand(
            experts, hidden // BLOCK, inter // BLOCK, device=DEV, generator=g
        )
        _WEIGHTS[key] = (w1, w1s, w2, w2s)
    return _WEIGHTS[key]


def _stack_window(
    offset: int, width: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """`(w1, w1s, w2, w2s)` of experts `[offset, offset + width)` of the checkpoint-shape stack."""
    win = slice(offset, offset + width)
    w1, w1s, w2, w2s = (t[win] for t in _weights(2560, 640, 512, seed=2560 + 640 + 512))
    return w1, w1s, w2, w2s


def _kwargs(hs, hs_scale, weights, offset, local, num_experts=512, top_k=10, inter=640, **routing):
    w1, w1s, w2, w2s = weights
    # fmt: off
    base = dict(
        routing_logits=None, routing_bias=None, hidden_states=hs, hidden_states_scale=hs_scale,
        gemm1_weights=w1, gemm1_weights_scale=w1s, gemm2_weights=w2, gemm2_weights_scale=w2s,
        num_experts=num_experts, top_k=top_k, num_fused_shared_experts=None, n_group=None,
        topk_group=None, intermediate_size=inter, local_expert_offset=offset,
        local_num_experts=local, routed_scaling_factor=None, routing_method_type=1,
        topk_weights=None, topk_ids=None, gemm1_clamp_limit=None,
    )
    # fmt: on
    return dict(base, **routing)


def _runner_kwargs(xq, xsf, offset, width, **routing) -> dict:
    return _kwargs(xq, xsf, _stack_window(offset, width), offset, width, **routing)


#: The block-major decode MoE's geometries (`moe_tpb_decode__decode.GEOMETRIES`) by cell name.
_Q38 = _tpb.QWEN38_FLASH
_Q4 = _tpb.QWEN4_A3B
_GEOMETRY = {"qwen38": _Q38, "qwen4": _Q4}


def _geo_window(g, offset: int, width: int):
    """`(w1, w1s, w2, w2s)` of experts `[offset, offset + width)` of geometry `g`'s stack
    (Qwen3.8-Flash-Next's is `_stack_window`'s)."""
    stack = _weights(g.hidden, g.inter, g.experts, seed=g.hidden + g.inter + g.experts)
    return tuple(t[offset : offset + width] for t in stack)


def _geo_runner_kwargs(g, xq, xsf, offset, width, **routing) -> dict:
    """`_runner_kwargs` over geometry `g`'s stack."""
    window = _geo_window(g, offset, width)
    return _kwargs(xq, xsf, window, offset, width, g.experts, g.top_k, g.inter, **routing)


def _args(
    tokens, hidden, inter, num_experts, top_k, local_expert_offset=0, local_num_experts=None, seed=0
):
    """Pre-routed op arguments over a window of one stack; one seed's windows split one layer."""
    local = num_experts if local_num_experts is None else local_num_experts
    window = slice(local_expert_offset, local_expert_offset + local)
    stack = _weights(hidden, inter, num_experts, seed=hidden + inter + num_experts)
    g = torch.Generator(device=DEV).manual_seed(seed)
    hs = (2.0 * torch.randn(tokens, hidden, device=DEV, generator=g)).to(torch.float8_e4m3fn)
    # [H/128, T]: the transposed layout fp8_quantize_1x128 returns here.
    hs_scale = 0.5 + torch.rand(hidden // BLOCK, tokens, device=DEV, generator=g)
    logits = torch.randn(tokens, num_experts, device=DEV, generator=g)
    weights, ids = torch.topk(torch.softmax(logits, dim=-1), top_k, dim=-1)
    return _kwargs(
        hs,
        hs_scale,
        tuple(t[window] for t in stack),
        local_expert_offset,
        local,
        num_experts,
        top_k,
        inter,
        topk_weights=weights.to(torch.bfloat16).contiguous(),
        topk_ids=ids.to(torch.int32).contiguous(),
    )


def _window_args(cell, salt: int = 0) -> tuple[dict, torch.Tensor]:
    """The cell's arguments and in-window slots, redrawn while the routing misses the window."""
    geometry = {k: v for k, v in cell.spec.items() if k != "capture"}
    for attempt in range(8):
        args = _args(**geometry, seed=_seed(cell.why) + salt + attempt)
        hit = _in_window(args)
        if hit.any():
            return args, hit
    raise AssertionError(f"no slot routes into the window: {cell.why!r} would certify nothing")


def _in_window(args) -> torch.Tensor:
    """`[T, top_k]`: which slots the call's window answers for."""
    local = args["topk_ids"].long() - args["local_expert_offset"]
    return (local >= 0) & (local < args["local_num_experts"])


def _moe_check(out: torch.Tensor, args: dict, hit: torch.Tensor, ref=None) -> None:
    """Zero where no slot routes into the window, in the gate of `ref` (the runner's pre-routed
    reference over `args` when not given)."""
    assert out.shape == args["hidden_states"].shape and out.dtype == torch.bfloat16
    miss = ~hit.any(-1)
    assert torch.equal(out[miss], torch.zeros_like(out[miss]))
    _moe_compare(out, fp8_block_scale_moe_runner.reference(**args) if ref is None else ref)


def _warm_on_side_stream(fn) -> None:
    """One eager call on a side stream before a capture, as `torch.cuda.graph` asks."""
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        fn()
    torch.cuda.current_stream().wait_stream(side)


def _check_logits_routed_runner(cell):
    """A call that routes in the kernel (`routing_logits`, renormalized top-k, as decode runs
    it) against the reference over the same rows pre-routed by `renorm_moe_routing_op`."""
    s = cell.spec
    sizes = (s["hidden"], s["inter"], s["num_experts"], s["top_k"])
    geo = next(g for g in (_Q38, _Q4) if (g.hidden, g.inter, g.experts, g.top_k) == sizes)
    logits, pre_routed = _logits_args(
        s["tokens"], s["local_expert_offset"], s["local_num_experts"], _seed(cell.why), geo
    )
    hit = _in_window(pre_routed)
    assert hit.any(), f"no slot routes into the window: {cell.why!r} would certify nothing"
    routed = dict(pre_routed, routing_logits=logits, topk_ids=None, topk_weights=None)
    _moe_check(fp8_block_scale_moe_runner(**routed), pre_routed, hit)


def _check_moe_runner(cell):
    if cell.spec.get("routing") == "logits":
        _check_logits_routed_runner(cell)
        return
    args, hit = _window_args(cell)
    out = fp8_block_scale_moe_runner(**args)
    _moe_check(out, args, hit)
    if not cell.spec.get("capture"):
        return
    static = {k: (v.clone() if k in STEP_INPUTS else v) for k, v in args.items()}
    _warm_on_side_stream(lambda: fp8_block_scale_moe_runner(**static))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replayed = fp8_block_scale_moe_runner(**static)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(replayed, out), "the replay differs from the eager call it captured"
    second, hit2 = _window_args(cell, salt=1 << 20)
    assert not torch.equal(second["topk_ids"], args["topk_ids"]), "the second step reroutes"
    for name in STEP_INPUTS:
        static[name].copy_(second[name])
    graph.replay()
    torch.cuda.synchronize()
    step2 = replayed.clone()
    assert torch.equal(step2, fp8_block_scale_moe_runner(**second)), "second replay vs eager"
    _moe_check(step2, second, hit2)


# ------------------------------------------------------- moe_front_router_quant__decode ---


def _front_operands(
    rows: int, seed: int, experts: int = 512, hidden: int = 2560
) -> tuple[torch.Tensor, torch.Tensor]:
    """bf16 MoE rows whose 1x128 blocks span many octaves (one zero block), and a router."""
    g = torch.Generator(device=DEV).manual_seed(seed)
    nb = hidden // 128
    x = torch.randn(rows, hidden, device=DEV, generator=g)
    octaves = torch.randint(-24, 12, (rows, nb, 1), device=DEV, generator=g).float()
    x = (x.reshape(rows, nb, 128) * torch.exp2(octaves)).reshape(rows, hidden)
    x[0, :128] = 0.0
    router = 0.02 * torch.randn(experts, hidden, device=DEV, generator=g)
    return x.to(torch.bfloat16).contiguous(), router.to(torch.bfloat16).contiguous()


def _front_check(x, router, logits, xq, xsf, label: str) -> None:
    """Logits within one bf16 ulp of each row's largest |logit| of the exact product; codes and
    scales bitwise `fp8_quantize_1x128`'s, the scales within 4 fp32 ulp of the exact quotient."""
    _, _, ref_scales = moe_front_router_quant.reference(x, router)
    exact = x.double() @ router.double().t()
    rowmax = exact.abs().amax(dim=-1, keepdim=True)
    err = ((logits.double() - exact) / rowmax).abs().max().item()
    assert err <= _BF16_ULP, f"{label}: logits {err / _BF16_ULP:.3f} bf16 ulp off"
    want_q, want_s = fp8_quantize_1x128(x, use_ue8m0=False)
    assert torch.equal(xq.view(torch.uint8), want_q.view(torch.uint8)), f"{label}: e4m3 codes"
    assert torch.equal(xsf, want_s), f"{label}: activation scales"
    ratio = (xsf.double() / ref_scales.double() - 1.0).abs().max().item()
    assert ratio <= 4 * 2.0**-23, f"{label}: scales {ratio:.3g} from the exact quotient"


def _check_front(cell):
    rows = cell.spec["rows"]
    experts, hidden = cell.spec["router"]
    x, router = _front_operands(rows, _seed(cell.why), experts, hidden)
    moe_front_router_quant.is_valid(x, router)
    logits, xq, xsf = moe_front_router_quant(x, router)
    _front_check(x, router, logits, xq, xsf, cell.why[:44])
    if not cell.spec["capture"]:
        return
    static = x.clone()
    _warm_on_side_stream(lambda: moe_front_router_quant(static, router))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outs = moe_front_router_quant(static, router)
    graph.replay()
    torch.cuda.synchronize()
    for got, want in zip(outs, (logits, xq, xsf)):
        assert torch.equal(got.view(torch.uint8), want.view(torch.uint8))
    x2, _ = _front_operands(rows, _seed(cell.why) + 1, experts, hidden)
    static.copy_(x2)
    graph.replay()
    torch.cuda.synchronize()
    for got, want in zip(outs, moe_front_router_quant(x2, router)):
        assert torch.equal(got.view(torch.uint8), want.view(torch.uint8)), "second replay"
    _front_check(x2, router, *[o.clone() for o in outs], label=f"{cell.why[:44]} (second replay)")


def _coarse(logits: torch.Tensor) -> torch.Tensor:
    """Three values a row: exact ties decide most of the ranking."""
    return (logits.float().sign() * (logits.float().abs() > 0.5)).to(torch.bfloat16)


def _runner_routes_as_renorm(rows, width, offset, ties):
    """`routing_logits=` is bitwise the runner pre-routed by `renorm_moe_routing_op`."""
    x, router = _front_operands(rows, 7 * rows + width + offset)
    logits, xq, xsf = moe_front_router_quant(x, router)
    if ties:
        logits = _coarse(logits)
    ids, weights = renorm_moe_routing_op(logits, topk=10, output_dtype=torch.bfloat16)
    pre_routed = fp8_block_scale_moe_runner(
        **_runner_kwargs(xq, xsf, offset, width, topk_weights=weights, topk_ids=ids)
    )
    routed = fp8_block_scale_moe_runner(
        **_runner_kwargs(xq, xsf, offset, width, routing_logits=logits)
    )
    torch.cuda.synchronize()
    assert torch.equal(routed, pre_routed), (
        f"{(routed != pre_routed).sum().item()} of {routed.numel()} elements differ"
    )


def _wide_tactic_under_skewed_routing(rows, offset):
    """A logits-routed 256-expert window takes its pinned decode tactic for the row count, which
    under skewed routing like a real decode batch's is bitwise the fallback and in the gate."""
    x, router = _front_operands(rows, 17 * rows + offset)
    logits = (x.float() @ router.float().t()).to(torch.bfloat16)
    # MoE input is plain randn: `x`'s huge values saturate SiLU and make the RMS check unstable.
    g = torch.Generator(device=DEV).manual_seed(19 * rows + offset)
    moe_in = torch.randn(rows, 2560, device=DEV, generator=g).to(torch.bfloat16)
    xq, xsf = fp8_quantize_1x128(moe_in, use_ue8m0=False)
    hot = offset + 7
    logits[:, hot] = logits.abs().amax() + 4.0
    logits[: rows // 3, offset + 100] = logits.abs().amax() + 2.0
    inputs = [logits, None, xq, xsf, *_stack_window(offset, 256), None, None]
    geometry = (512, 10, 640, offset, 256, 1, 0, None, 8192, False)
    saved = dict(_runner_mod._DISPATCH)
    _runner_mod._DISPATCH.clear()
    try:
        runner, tactic = _runner_mod._dispatch(geometry, inputs)
    finally:
        _runner_mod._DISPATCH.clear()
        _runner_mod._DISPATCH.update(saved)
    fallback = [int(v) for v in runner.get_fallback_tactic(2560, rows)]
    if rows >= WIDE_DECODE_MIN_ROWS:
        want = WIDE_DECODE_TACTIC
    else:
        want = [t for start, t in WIDE_DECODE_SMALL_TACTICS if rows >= start][-1]
    assert list(tactic) == list(want), (tactic, want)
    out = runner.forward(inputs, tactic=list(tactic))
    ref = runner.forward(inputs, tactic=fallback)
    ids, weights = renorm_moe_routing_op(logits, topk=10, output_dtype=torch.bfloat16)
    assert bool((ids == hot).any(dim=-1).all()), "the hot expert is not in every row's top-10"
    exact = fp8_block_scale_moe_runner.reference(
        **_runner_kwargs(xq, xsf, offset, 256, topk_weights=weights, topk_ids=ids)
    )
    torch.cuda.synchronize()
    assert torch.equal(out, ref), "the chosen tactic changes the output"
    _moe_compare(out, exact)


_FRONT_WINDOWS = ((128, 384), (256, 256), (512, 0))
#: `(path, rows, window width, window offset, coarse logits)`.
# fmt: off
_FRONT_CASES = (
    [("runner", r, w, o, t) for r in (1, 16) for w, o in _FRONT_WINDOWS for t in (False, True)]
    + [("wide_tactic", r, 256, o, False) for r in (3, 96, 167, 168, 576) for o in (0, 256)]
)
# fmt: on


@pytest.mark.parametrize("path, rows, width, offset, ties", _FRONT_CASES, ids=lambda v: str(v))
def test_logits_routed_runner_routes_as_renorm(path, rows, width, offset, ties):
    """The logits-routed runner routes as `renorm_moe_routing_op` does, along each `path`."""
    if path == "runner":
        _runner_routes_as_renorm(rows, width, offset, ties)
    else:
        _wide_tactic_under_skewed_routing(rows, offset)


# ------------------------------------------------ contiguous grouped prefill experts ---


def _logits_args(tokens: int, offset: int, local: int, seed: int, geo=_Q38):
    """bf16 router logits and the runner's arguments pre-routed from them over a stack window
    (of geometry `geo`, Qwen3.8-Flash-Next's by default)."""
    g = torch.Generator(device=DEV).manual_seed(seed)
    x = torch.randn(tokens, geo.hidden, device=DEV, generator=g).to(torch.bfloat16)
    logits = torch.randn(tokens, geo.experts, device=DEV, generator=g).to(torch.bfloat16)
    xq, xsf = fp8_quantize_1x128(x, use_ue8m0=False)
    ids, w = renorm_moe_routing_op(logits, topk=geo.top_k, output_dtype=torch.bfloat16)
    routing = dict(topk_weights=w.contiguous(), topk_ids=ids.contiguous())
    return logits, _geo_runner_kwargs(geo, xq, xsf, offset, local, **routing)


def _reroute(args: dict, logits: torch.Tensor) -> None:
    ids, w = renorm_moe_routing_op(logits, topk=10, output_dtype=torch.bfloat16)
    args["topk_ids"], args["topk_weights"] = ids.contiguous(), w.contiguous()


def _grouped_call(args, reference=False, **kw):
    """The grouped entry (or, with `reference`, its `reference`) over the runner's arguments."""
    names = ("hidden_states", "hidden_states_scale", "topk_ids", "topk_weights", "gemm1_weights")
    names += ("gemm1_weights_scale", "gemm2_weights", "gemm2_weights_scale", "local_expert_offset")
    entry = _grouped.moe_prefill_grouped
    return (entry.reference if reference else entry)(*(args[n] for n in names), **kw)


def _grouped_matches_the_reference(tokens, offset, local):
    """The contiguous grouped path is in the gate, zero outside the window, deterministic despite
    atomic slot ranks, and bitwise the same with either FC1 epilogue."""
    _, args = _logits_args(tokens, offset, local, seed=_seed(f"grouped{tokens}-{offset}"))
    out = _grouped_call(args)
    _moe_check(out, args, _in_window(args), ref=_grouped_call(args, reference=True))
    assert torch.equal(out, _grouped_call(args))
    epi = _grouped.EPI_QUANT
    try:
        _grouped.EPI_QUANT = not epi
        assert torch.equal(out, _grouped_call(args))
    finally:
        _grouped.EPI_QUANT = epi


def _grouped_skewed_and_empty():
    """All rows on ten experts (warmup dummy tokens) pass the gate; an empty window gives zeros."""
    logits, args = _logits_args(2048, 0, 256, seed=_seed("grouped-skew"))
    hot = torch.tensor([3, 4, 40, 41, 42, 100, 101, 180, 250, 255], device=DEV)
    logits = logits.clone()
    logits[:, hot] += 30.0
    _reroute(args, logits)
    out = _grouped_call(args)
    _moe_check(out, args, _in_window(args))
    assert torch.equal(out, _grouped_call(args))
    args["local_expert_offset"] = 256
    assert torch.equal(_grouped_call(args), torch.zeros_like(out))


def _grouped_fin_first(first):
    """`fin_first` rows are final when `after_first` gets the output, and the whole output is
    bitwise the one-launch finalize's."""
    logits, args = _logits_args(3000, 128, 256, seed=_seed("grouped-finfirst"))
    logits = logits.clone()
    logits[:, 140:150] += 4.0
    _reroute(args, logits)
    ref = _grouped_call(args)
    r0, r1 = (0, 1408) if first == "head" else (1500, ref.shape[0])
    seen = []

    def after_first(out):
        torch.cuda.synchronize()
        seen.append(out[r0:r1].clone())

    got = _grouped_call(args, fin_first=(r0, r1), after_first=after_first)
    torch.cuda.synchronize()
    assert len(seen) == 1 and torch.equal(seen[0], ref[r0:r1])
    assert torch.equal(got, ref)


def _grouped_graph_replay():
    """Replays over two steps' inputs are bitwise their eager calls (tiles rebuilt on device)."""
    _, args = _logits_args(2048, 256, 256, seed=_seed("groupedcap"))
    _, args2 = _logits_args(2048, 256, 256, seed=_seed("groupedcap2"))
    eager, eager2 = _grouped_call(args), _grouped_call(args2)
    static = {k: (v.clone() if k in STEP_INPUTS else v) for k, v in args.items()}
    _warm_on_side_stream(lambda: _grouped_call(static))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = _grouped_call(static)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, eager)
    for k in STEP_INPUTS:
        static[k].copy_(args2[k])
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, eager2)


def _grouped_qwen4(tokens, offset, local):
    """Qwen4-35B-A3B's experts (hidden 2048, intermediate 512, top 8 of 256): in the gate, zero
    outside the window, deterministic."""
    args = _args(
        tokens, 2048, 512, 256, 8, offset, local, seed=_seed(f"q4grouped{tokens}-{offset}")
    )
    out = _grouped_call(args)
    _moe_check(out, args, _in_window(args), ref=_grouped_call(args, reference=True))
    assert torch.equal(out, _grouped_call(args))


def _check_prefill_grouped(cell):
    """The cell's window against the entry's reference: Qwen3.8-Flash-Next's experts routed from
    logits (and bitwise the same with either FC1 epilogue), Qwen4-35B-A3B's pre-routed."""
    s = cell.spec
    window = (s["tokens"], s["offset"], s["local"])
    if (s["hidden"], s["inter"], s["top_k"]) == _grouped.QWEN38_GEOMETRY:
        _grouped_matches_the_reference(*window)
    else:
        assert (s["hidden"], s["inter"], s["top_k"], s["experts"]) == (2048, 512, 8, 256), s
        _grouped_qwen4(*window)


@pytest.mark.parametrize("case", ["skewed", "fin_first-head", "fin_first-tail", "graph"])
def test_prefill_grouped(case):
    """The contiguous grouped prefill experts on the paths no cell reaches, case by case."""
    if case == "skewed":
        _grouped_skewed_and_empty()
    elif case.startswith("fin_first-"):
        _grouped_fin_first(case.split("-")[1])
    else:
        _grouped_graph_replay()


# ------------------------------------------------------- mtp_moe_combine_inject__decode ---


def _check_mtp_combine(cell):
    """Bitwise the unfused ops, within bf16 rounding of the fp32 reference; a capture replays."""
    rows, hc, hidden = cell.spec["rows"], cell.spec["hc_count"], cell.spec["hidden"]
    g = torch.Generator(device=DEV).manual_seed(_seed(cell.why))

    def operands():
        buf = torch.randn(rows, 2 * hc * hidden, device=DEV, generator=g).to(torch.bfloat16)
        x = buf[:, : hc * hidden]
        routed = (0.5 * torch.randn(rows, hidden, device=DEV, generator=g)).to(torch.bfloat16)
        shared = (0.5 * torch.randn(rows, hidden, device=DEV, generator=g)).to(torch.bfloat16)
        gug = (2.0 * torch.randn(rows, 1288, device=DEV, generator=g)).to(torch.bfloat16)
        gate = gug[:, 1280:1281] if cell.spec["gate"] == "strided" else gug[:, 1280].contiguous()
        inject = (2.0 * torch.sigmoid(torch.randn(rows, hc, device=DEV, generator=g))).to(
            torch.bfloat16
        )
        return x, routed, gate, shared, inject

    def composed(x, routed, gate, shared, inject):
        return qwen4_exp_post_inject(
            x, fused_sigmoid_gate_mul_add(routed.clone(), gate, shared), inject
        )

    ops = operands()
    got = mtp_moe_combine_inject(*ops)
    assert torch.equal(got.view(torch.int16), composed(*ops).view(torch.int16))
    torch.testing.assert_close(
        got.float(), mtp_moe_combine_inject.reference(*ops).float(), atol=0.07, rtol=0.02
    )
    static = [t.clone() for t in ops]
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = mtp_moe_combine_inject(*static)
    new = operands()
    for s, n in zip(static, new):
        s.copy_(n)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, composed(*new))


# ------------------------------------------------------------ moe_tpb_decode__decode ---


_TPB_BLOCKS: dict = {}


def _tpb_blocks(rank: int, g=_Q38):
    """Tep4 rank `rank`'s block-major routed experts (`moe_tpb_decode.BlockExperts`) from the
    checkpoint stack `_weights` draws for geometry `g` (rows `[up ; gate]`): block j is expert e's
    128-row intermediate block b, `(e, b)` the j-th of `block_ids(rank, g)`; `w1` its up rows then
    its gate rows, `s1` their scale rows, `w2` its down_proj columns, `s2` their scale column.
    Cached per rank and geometry."""
    if (rank, g) not in _TPB_BLOCKS:
        w1, w1s, w2, w2s = _geo_window(g, 0, g.experts)
        inter, nb = g.inter, g.inter // BLOCK
        experts, blocks = _tpb.block_ids(rank, g)
        n, f32 = len(experts), torch.float32
        tw1 = torch.empty(n, 2 * BLOCK, g.hidden, dtype=torch.float8_e4m3fn, device=DEV)
        ts1 = torch.empty(n, 2, g.hidden // BLOCK, dtype=f32, device=DEV)
        tw2 = torch.empty(n, g.hidden, BLOCK, dtype=torch.float8_e4m3fn, device=DEV)
        ts2 = torch.empty(n, g.hidden // BLOCK, dtype=f32, device=DEV)
        for j, (e, b) in enumerate(zip(experts, blocks)):
            rows = slice(BLOCK * b, BLOCK * (b + 1))
            tw1[j, :BLOCK].copy_(w1[e, :inter][rows])
            tw1[j, BLOCK:].copy_(w1[e, inter:][rows])
            ts1[j, 0].copy_(w1s[e, b])
            ts1[j, 1].copy_(w1s[e, nb + b])
            tw2[j].copy_(w2[e][:, rows])
            ts2[j].copy_(w2s[e][:, b])
        _TPB_BLOCKS[(rank, g)] = _tpb.BlockExperts(tw1, ts1, tw2, ts2, rank)
    return _TPB_BLOCKS[(rank, g)]


def _tpb_shared_blocks(gate, up, dn, rank: int, g=_Q38):
    """Tep4 rank `rank`'s shared-expert slice `(gu, dn)` (`moe_tpb_decode.SharedBlocks`): item sb
    is columns `[w rank + 32 sb, +32)` (w = shared_inter / 4), its gate / up rows interleaved by
    4 (`gu [items, 64, H]`) and its down_proj columns (`dn [items, H, 32]`)."""
    w, cols = g.shared_inter // _tpb.RANKS, _tpb.SHARED_ITEM_COLS
    gu = torch.empty(g.shared_items, 2 * cols, g.hidden, dtype=gate.dtype, device=DEV)
    dn_items = torch.empty(g.shared_items, g.hidden, cols, dtype=dn.dtype, device=DEV)
    for sb in range(g.shared_items):
        lo = w * rank + cols * sb
        pair = (gate[lo : lo + cols].reshape(8, 4, -1), up[lo : lo + cols].reshape(8, 4, -1))
        gu[sb].copy_(torch.stack(pair, dim=1).reshape(2 * cols, -1))
        dn_items[sb].copy_(dn[:, lo : lo + cols])
    return gu, dn_items


def _tpb_call(fn, logits, args, blocks, **kw):
    return fn(logits, args["hidden_states"], args["hidden_states_scale"], blocks, **kw)


def _tpb_shared(rows: int, seed: int, geo=_Q38):
    """A MoE site's bf16 rows and a bf16 shared expert: gate / up rows `[I, H]`, the
    gate-logit row `[H]` and the down projection `[H, I]` (I, H: `geo`'s shared_inter, hidden)."""
    g = torch.Generator(device=DEV).manual_seed(seed)
    inter, hidden = geo.shared_inter, geo.hidden
    x = torch.randn(rows, hidden, device=DEV, generator=g)
    x = (x / x.abs().amax(-1, keepdim=True)).to(torch.bfloat16).contiguous()
    gate = (0.02 * torch.randn(inter, hidden, device=DEV, generator=g)).to(torch.bfloat16)
    up = (0.02 * torch.randn(inter, hidden, device=DEV, generator=g)).to(torch.bfloat16)
    gl = (0.02 * torch.randn(hidden, device=DEV, generator=g)).to(torch.bfloat16).contiguous()
    dn = (0.02 * torch.randn(hidden, inter, device=DEV, generator=g)).to(torch.bfloat16)
    return x, gate, up, gl, dn


def _unfused_shared(x, gate, up, gl, dn):
    """`(sigmoid(gate logit), shared)` of the unfused bf16 path, in fp32."""
    inter = gate.shape[0]
    with true_fp32_matmul():
        gugate = (x.float() @ torch.cat([gate, up]).float().t()).to(torch.bfloat16).float()
        act = (
            (torch.nn.functional.silu(gugate[:, :inter]) * gugate[:, inter:])
            .to(torch.bfloat16)
            .float()
        )
        shared = (act @ dn.float().t()).to(torch.bfloat16).float()
        logit = (x.float() @ gl.float()).to(torch.bfloat16).float().unsqueeze(1)
    return torch.sigmoid(logit), shared


def _check_tpb(cell):
    """Block-major decode experts in the gate of `reference`, deterministic, and replayable."""
    rows, rank = cell.spec["rows"], cell.spec["rank"]
    g = _GEOMETRY[cell.spec["geometry"]]
    logits, args = _logits_args(rows, 0, g.experts, seed=_seed(cell.why), geo=g)
    blocks = _tpb_blocks(rank, g)
    out = _tpb_call(_tpb.moe_tpb_decode, logits, args, blocks)
    _moe_compare(out, _tpb_call(_tpb.moe_tpb_decode.reference, logits, args, blocks))
    assert torch.equal(out, _tpb_call(_tpb.moe_tpb_decode, logits, args, blocks)), "a re-run"
    if not cell.spec["capture"]:
        return
    logits2, args2 = _logits_args(rows, 0, g.experts, seed=_seed(cell.why) + 1, geo=g)
    eager2 = _tpb_call(_tpb.moe_tpb_decode, logits2, args2, blocks)
    slog = logits.clone()
    sx = args["hidden_states"].clone()
    ssf = args["hidden_states_scale"].clone()
    _warm_on_side_stream(lambda: _tpb.moe_tpb_decode(slog, sx, ssf, blocks))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = _tpb.moe_tpb_decode(slog, sx, ssf, blocks)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(captured, out)
    slog.copy_(logits2)
    sx.copy_(args2["hidden_states"])
    ssf.copy_(args2["hidden_states_scale"])
    graph.replay()
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(captured, eager2)


def _tpb_ranks_sum(rows, g=_Q38):
    """The four round-robin ranks' partials summed in fp32 sit in the MoE gate of the whole-stack
    runner reference and of the trtllm-gen runner's four quarter windows summed alike."""
    tag = "" if g == _Q38 else f"-{g.hidden}"
    logits, args = _logits_args(rows, 0, g.experts, seed=_seed(f"tpb-sum-{rows}{tag}"), geo=g)
    parts = [_tpb_call(_tpb.moe_tpb_decode, logits, args, _tpb_blocks(r, g)) for r in range(4)]
    total = sum(p.float() for p in parts).to(torch.bfloat16)
    with true_fp32_matmul():
        ref = fp8_block_scale_moe_runner.reference(**args)
    _moe_compare(total, ref)
    xq, xsf = args["hidden_states"], args["hidden_states_scale"]
    routing = dict(topk_weights=args["topk_weights"], topk_ids=args["topk_ids"])
    q = g.experts // 4
    windows = [
        fp8_block_scale_moe_runner(**_geo_runner_kwargs(g, xq, xsf, q * r, q, **routing))
        for r in range(4)
    ]
    _moe_compare(total, sum(p.float() for p in windows).to(torch.bfloat16))


def _tpb_shared_slice(rows, g=_Q38):
    """With the shared fold each rank's partial sits in its reference's gate, and the four summed
    sit in the layer's: the routed reference + sigmoid(gate logit) x the unfused shared expert."""
    tag = "" if g == _Q38 else f"-{g.hidden}"
    logits, args = _logits_args(rows, 0, g.experts, seed=_seed(f"tpb-shared-{rows}{tag}"), geo=g)
    x, gate, up, gl, dn = _tpb_shared(rows, _seed(f"tpb-shared-w-{rows}{tag}"), g)
    total = torch.zeros(rows, g.hidden, device=DEV)
    for r in range(4):
        gu_r, dn_r = _tpb_shared_blocks(gate, up, dn, r, g)
        sh = _tpb.SharedBlocks(x, gu_r, gl, dn_r)
        blocks = _tpb_blocks(r, g)
        out = _tpb_call(_tpb.moe_tpb_decode, logits, args, blocks, shared=sh)
        with true_fp32_matmul():
            ref = _tpb_call(_tpb.moe_tpb_decode.reference, logits, args, blocks, shared=sh)
        _moe_compare(out, ref)
        assert torch.equal(out, _tpb_call(_tpb.moe_tpb_decode, logits, args, blocks, shared=sh))
        total += out.float()
    with true_fp32_matmul():
        routed = fp8_block_scale_moe_runner.reference(**args).float()
    scale, shared = _unfused_shared(x, gate, up, gl, dn)
    _moe_compare(total.to(torch.bfloat16), (routed + scale * shared).to(torch.bfloat16))


_TPB_CASES = (
    [("ranks_sum", rows, "qwen38") for rows in (1, 3, 6, 8)]
    + [("shared_slice", rows, "qwen38") for rows in (3, 6, 8)]
    # Qwen4-35B-A3B: its MTP draft (1 row) and MTP-3 verify (4) rows, and two requests' verify (8).
    + [("ranks_sum", rows, "qwen4") for rows in (1, 4, 8)]
    + [("shared_slice", rows, "qwen4") for rows in (4, 8)]
)


@pytest.mark.parametrize("case, rows, geometry", _TPB_CASES, ids=lambda v: str(v))
def test_tpb_decode_moe(case, rows, geometry):
    """The TPB decode experts: rank sums and the shared-expert fold."""
    g = _GEOMETRY[geometry]
    if case == "ranks_sum":
        _tpb_ranks_sum(rows, g)
    else:
        _tpb_shared_slice(rows, g)


# ------------------------------------------------------------------ certified cells ---


def _qwen4_experts(tokens: int, offset: int, local: int) -> dict:
    """A runner cell over Qwen4-35B-A3B's routed experts (hidden 2048, intermediate 512, top 8 of
    256): a rank's window of `local` experts from `offset`, pre-routed, eager."""
    return dict(
        tokens=tokens,
        hidden=2048,
        inter=512,
        num_experts=256,
        top_k=8,
        local_expert_offset=offset,
        local_num_experts=local,
        capture=False,
    )


#: The FP8 runner calls of the Qwen4 FP8 ModelCore, by ModelCore directory: every expert at tp1,
#: a 128-expert window at tp2/tep2/dep2 and a 64-expert window at tp4/tep4/dep4.
FP8_BLOCK_SCALE_MOE_RUNNER_TARGET_CELLS: dict[str, tuple[Cell, ...]] = {
    "qwen4_exp/qwen4_35b_a3b_fp8__sm_103__default": (
        Cell(
            why="Qwen4 tp1 decode, 1 row: all 256 experts",
            spec=_qwen4_experts(1, 0, 256),
        ),
        Cell(
            why="Qwen4 tp1 context step, 1960 rows, the largest pre-routed: all 256 experts",
            spec=_qwen4_experts(1960, 0, 256),
        ),
        Cell(
            why="Qwen4 tp2/tep2 decode, 1 row: 128-expert window 128",
            spec=_qwen4_experts(1, 128, 128),
        ),
        Cell(
            why="Qwen4 dep2 prefill, 16384 gathered rows: 128-expert window 0",
            spec=_qwen4_experts(16384, 0, 128),
        ),
        Cell(
            why="Qwen4 tp4/tep4 decode, 1 row: 64-expert window 192",
            spec=_qwen4_experts(1, 192, 64),
        ),
        Cell(
            why="Qwen4 dep4 prefill, 32768 gathered rows: 64-expert window 64",
            spec=_qwen4_experts(32768, 64, 64),
        ),
        *(
            Cell(
                why=f"Qwen4 {where}, routed in the kernel: {window}",
                spec=dict(_qwen4_experts(rows, offset, local), routing="logits"),
            )
            for where, rows, offset, local, window in (
                ("tp1 decode, 1 row", 1, 0, 256, "all 256 experts"),
                ("tp1 MTP3 verify, 16 requests x 4 rows", 64, 0, 256, "all 256 experts"),
                ("tp1 MTP3 verify, 160 requests x 4 rows", 640, 0, 256, "all 256 experts"),
                ("tp2/tep2 decode, 1 row", 1, 128, 128, "128-expert window 128"),
                ("tp2/tep2 MTP3 verify, 16 x 4 rows", 64, 0, 128, "128-expert window 0"),
                (
                    "tp4/tep4 verify of 16 rows, past the block-major rows",
                    16,
                    192,
                    64,
                    "64-expert window 192",
                ),
            )
        ),
    ),
}

#: The Qwen4 FP8 ModelCore's MoE front end calls beyond the entry's own Qwen4 cells (1, 4 and 8
#: rows), by ModelCore directory.
MOE_FRONT_ROUTER_QUANT_TARGET_CELLS: dict[str, tuple[Cell, ...]] = {
    "qwen4_exp/qwen4_35b_a3b_fp8__sm_103__default": (
        Cell(
            why="Qwen4 tp4/tep4 decode MoE front end at 2 rows: 256 experts over hidden 2048",
            spec=dict(rows=2, capture=False, router=(256, 2048)),
        ),
    ),
}

#: The Qwen4 ModelCores' draft-layer combine: four residual streams of hidden 2048 and the
#: shared expert's gate logit as a strided column, the same at every layout.
_QWEN4_MTP_COMBINE = tuple(
    Cell(
        why=f"Qwen4 {where}, {rows} rows: 4 streams of 2048, strided gate logit",
        spec=dict(rows=rows, hc_count=4, hidden=2048, gate="strided"),
    )
    for rows, where in (
        (1, "draft step at every layout"),
        (16, "tp1/tp2 draft step of 16 requests"),
        (8192, "tp1/dep2/dep4 draft over an 8192-row prefill chunk"),
    )
)

#: The shapes each Qwen4 ModelCore calls `mtp_moe_combine_inject` with, by ModelCore directory.
MTP_MOE_COMBINE_INJECT_TARGET_CELLS: dict[str, tuple[Cell, ...]] = {
    "qwen4_exp/qwen4_35b_a3b_fp8__sm_103__default": _QWEN4_MTP_COMBINE,
    "qwen4_exp/qwen4_35b_a3b_bf16__sm_103__default": _QWEN4_MTP_COMBINE,
}

#: The Qwen4 FP8 ModelCore's block-major decode calls beyond the entry's own Qwen4 cells (1, 4
#: and 8 rows), by ModelCore directory.
MOE_TPB_DECODE_TARGET_CELLS: dict[str, tuple[Cell, ...]] = {
    "qwen4_exp/qwen4_35b_a3b_fp8__sm_103__default": (
        Cell(
            why="Qwen4 tp4/tep4 decode routed experts at 2 rows, tep4 rank 2",
            spec=dict(rows=2, rank=2, capture=False, geometry="qwen4"),
        ),
    ),
}

#: The Qwen4 FP8 ModelCore's grouped prefill calls beyond the entry's own cells, by ModelCore
#: directory: a rank's whole-expert window, all 256 experts at tp1, 128 at tp2/tep2, 64 at
#: tp4/tep4.
MOE_PREFILL_GROUPED_TARGET_CELLS: dict[str, tuple[Cell, ...]] = {
    "qwen4_exp/qwen4_35b_a3b_fp8__sm_103__default": tuple(
        Cell(
            why=f"Qwen4 {where}, {rows} rows: {window}",
            spec=dict(
                hidden=2048,
                inter=512,
                top_k=8,
                experts=256,
                tokens=rows,
                offset=offset,
                local=local,
            ),
        )
        for where, rows, offset, local, window in (
            ("tp1 smallest prefill chunk", 256, 0, 256, "all 256 experts"),
            ("tp2/tep2 smallest prefill chunk", 256, 128, 128, "128-expert window 128"),
            ("tp2/tep2 prefill chunk", 4096, 0, 128, "128-expert window 0"),
            ("tp4/tep4 smallest prefill chunk", 256, 192, 64, "64-expert window 192"),
            ("tp4/tep4 prefill chunk", 8192, 64, 64, "64-expert window 64"),
        )
    ),
}

#: Each entry, its cells (its own and the ModelCores'), and its checker, which builds a cell's
#: operands and compares entry and `reference`.
_CELL_CHECKS = (
    (
        fp8_block_scale_moe_runner,
        certified_cells(fp8_block_scale_moe_runner, FP8_BLOCK_SCALE_MOE_RUNNER_TARGET_CELLS),
        _check_moe_runner,
    ),
    (
        moe_front_router_quant,
        certified_cells(moe_front_router_quant, MOE_FRONT_ROUTER_QUANT_TARGET_CELLS),
        _check_front,
    ),
    (
        mtp_moe_combine_inject,
        certified_cells(mtp_moe_combine_inject, MTP_MOE_COMBINE_INJECT_TARGET_CELLS),
        _check_mtp_combine,
    ),
    (
        _tpb.moe_tpb_decode,
        certified_cells(_tpb.moe_tpb_decode, MOE_TPB_DECODE_TARGET_CELLS),
        _check_tpb,
    ),
    (
        _grouped.moe_prefill_grouped,
        certified_cells(_grouped.moe_prefill_grouped, MOE_PREFILL_GROUPED_TARGET_CELLS),
        _check_prefill_grouped,
    ),
)
CASES = [(entry, check, cell) for entry, cells, check in _CELL_CHECKS for cell in cells]


@pytest.mark.parametrize(
    "entry, check, cell", CASES, ids=[f"{type(e).__name__}-{c.why[:40]}" for e, _, c in CASES]
)
def test_certified_cells(entry, check, cell, certifying):  # noqa: F811 — fixture by name
    certifying(entry)
    check(cell)

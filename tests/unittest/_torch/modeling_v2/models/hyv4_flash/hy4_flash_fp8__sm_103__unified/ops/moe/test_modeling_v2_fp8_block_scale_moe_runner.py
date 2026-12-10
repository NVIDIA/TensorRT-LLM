# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the Hy4-Flash target-local `fp8_block_scale_moe_runner` OpWrapper.

Drives every cell in `Fp8BlockScaleMoeRunner.CELLS` through `certifying(op)` against
`op.reference`, verifies CUDA-graph capture and 2-step replay bitwise parity on captured cells,
validates EP window summation (`tep4`, `tep2`, `tep8`) and TP4 intermediate split summation
against the unsharded 512-expert reference, verifies end-to-end compatibility with
`fp8_quantize_1x128`, checks warm AutoTuner cache parity, verifies wrong-variant negative
controls (including `[gate; up]` vs `[up; gate]`, missing bias, biased combine weights,
unclamped SwiGLU, wrong scaling factor, and square transposed activation scales at T=12),
exercises `output=` in-place writing, and verifies every `is_valid` guard and loud C++ rejection.
"""

from __future__ import annotations

import zlib
from collections.abc import Callable, Iterator

import pytest
import torch

from tensorrt_llm._torch.autotuner import AutoTuner, autotune
from tensorrt_llm._torch.modeling_v2.catalog._op import Cell
from tensorrt_llm._torch.modeling_v2.models.hyv4_flash.hy4_flash_fp8__sm_103__unified.ops.moe.fp8_block_scale_moe_runner import (  # noqa: E501
    BLOCK,
    ROUTING_DEEPSEEK_V3,
    ROUTING_RENORMALIZE,
    route_deepseek_v3,
)
from tensorrt_llm._torch.modeling_v2.models.hyv4_flash.hy4_flash_fp8__sm_103__unified.ops.moe.fp8_block_scale_moe_runner import (  # noqa: E501
    fp8_block_scale_moe_runner as op,
)
from tensorrt_llm._torch.modeling_v2.models.hyv4_flash.hy4_flash_fp8__sm_103__unified.ops.quantization.fp8_quantize_1x128 import (  # noqa: E501
    fp8_quantize_1x128,
)

__extra_import_path__ = ["../../../../.."]
from _validating import certifying, validating  # noqa: E402,F401 — path above; fixture by name

assert torch.cuda.is_available(), "fp8_block_scale_moe_runner requires a CUDA device"

DEV = "cuda"
ULP = 2.0**-8

#: Hy4-Flash LatentMoE constants verified against checkpoint `config.json`.
HY4_HIDDEN = 1536
HY4_INTER = 1536
HY4_TP4_INTER = 384
HY4_EXPERTS = 512
HY4_TOP_K = 16
HY4_SCALE = 3.998
HY4_CLAMP = 10.0


def _metrics(out: torch.Tensor, ref: torch.Tensor) -> tuple[float, float, float, float]:
    """Distribution metrics comparing `out` against `ref`:
    `(max_elt_ulp, rms_ulp, p99_ulp, cos_sim)`.

    `elt_ulp` normalizes each element's error by its reference row's largest magnitude times
    one BF16 ulp (`2^-8`).
    """
    o, r = out.float(), ref.float()
    rowmax = r.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
    d = (o - r) / (rowmax * ULP)
    abs_d = d.abs()
    max_elt = abs_d.max().item()
    rms = d.pow(2).mean().sqrt().item()
    p99 = torch.quantile(abs_d.reshape(-1), 0.99).item()
    # Cosine similarity on non-zero rows (an empty-window row is bitwise zero on both sides).
    nonzero = r.abs().amax(dim=-1) > 0
    if nonzero.any():
        cos = (
            torch.nn.functional.cosine_similarity(o[nonzero], r[nonzero], dim=-1).min().item()
        )
    else:
        cos = 1.0
    return max_elt, rms, p99, cos


def _compare(out: torch.Tensor, ref: torch.Tensor) -> tuple[float, float, float, float]:
    """Gate output distribution against `reference`:
    `max_elt <= 16.0` bf16 ulp, `rms <= 0.75` bf16 ulp, `p99 <= 4.0` bf16 ulp,
    `min_row_cos >= 0.9999`.

    Kernel and reference read bit-identical e4m3/fp32 operands, pick identical top-16 experts
    (the routing ladder separates adjacent ranks by 1.37e-3 >> fp32 sigmoid ulp), and model
    both 1x128 e4m3 intermediate requantizations, clamped SwiGLU, bf16 FC2 rows, and bf16
    combine weights. Residual differences come solely from fp32 GEMM accumulation order
    occasionally crossing an e4m3 rounding midpoint in an intermediate element and fp32 exp/tanh
    ulp differences in SiLU/sigmoid.

    Measured worst over all 28 certified cells on sm_103: 2.89 ulp element-wise, 0.049 ulp RMS,
    0.258 ulp p99, 0.999950 min row cosine similarity. Wrong-variant negative controls sit far
    outside this band (RMS 5.19..219.01 ulp, >100x above worst certified cell).
    """
    assert out.dtype == ref.dtype == torch.bfloat16, (out.dtype, ref.dtype)
    assert out.shape == ref.shape, (out.shape, ref.shape)
    assert torch.isfinite(out).all(), "kernel produced non-finite values"
    elt, rms, p99, cos = _metrics(out, ref)
    assert elt <= 16.0, f"{elt:.2f} ulp element-wise > 16.0"
    assert rms <= 0.75, f"{rms:.3f} ulp RMS > 0.75"
    assert p99 <= 4.0, f"{p99:.3f} ulp p99 > 4.0"
    assert cos >= 0.9999, f"min row cosine similarity {cos:.6f} < 0.9999"
    return elt, rms, p99, cos


# ── Operands ──────────────────────────────────────────────────────────────────


def _draw_stack(hidden: int, inter: int, experts: int, seed: int) -> tuple[torch.Tensor, ...]:
    """Draw `(w1, w1s, w2, w2s)` directly in e4m3 / fp32 so kernel and reference read
    bit-identical operands.

    FC1 scales in `[0.08, 0.16)` with `H=1536` and activations `~ N(0, 2)` put FC1 outputs at
    ~9.4 RMS so `gemm1_clamp_limit=10.0` actively clamps ~15% of gates and ~29% of ups.
    FC2 scales in `[0.01, 0.02)` keep layer outputs at `O(40)` in BF16.
    """
    g = torch.Generator(device=DEV).manual_seed(seed)
    w1 = torch.empty(experts, 2 * inter, hidden, dtype=torch.float8_e4m3fn, device=DEV)
    w2 = torch.empty(experts, hidden, inter, dtype=torch.float8_e4m3fn, device=DEV)
    for lo in range(0, experts, 32):
        hi = min(lo + 32, experts)
        w1[lo:hi] = torch.randn(hi - lo, 2 * inter, hidden, device=DEV, generator=g)
        w2[lo:hi] = torch.randn(hi - lo, hidden, inter, device=DEV, generator=g)
    w1s = 0.08 + 0.08 * torch.rand(
        experts, 2 * inter // BLOCK, hidden // BLOCK, device=DEV, generator=g
    )
    w2s = 0.01 + 0.01 * torch.rand(
        experts, hidden // BLOCK, inter // BLOCK, device=DEV, generator=g
    )
    return w1, w1s, w2, w2s


@pytest.fixture(scope="module")
def stack() -> Iterator[Callable[..., tuple[torch.Tensor, ...]]]:
    """Module-scoped cache of the 512-expert stacks (`I=1536` ~3.6 GB, `I=384` ~0.9 GB)."""
    built: dict[tuple[int, int, int], tuple[torch.Tensor, ...]] = {}

    def get(hidden: int, inter: int, experts: int) -> tuple[torch.Tensor, ...]:
        key = (hidden, inter, experts)
        if key not in built:
            built[key] = _draw_stack(hidden, inter, experts, seed=hidden * 7 + inter * 13 + experts)
        return built[key]

    try:
        yield get
    finally:
        built.clear()


def _routing(tokens: int, experts: int, g: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """FP32 router logits and correction bias whose top-16 cannot tie.

    Each token's biased scores `sigmoid(logit) + bias` are a random permutation of an evenly
    spaced ladder from 0.85 down to 0.15: adjacent ranks sit `0.7 / 511 = 1.37e-3` apart (~10^4x
    above fp32 sigmoid error), so kernel and reference pick identical top-16 experts. The bias
    in `[-0.1, 0.1]` shifts unbiased scores by up to ~73 ladder steps so dropping the bias or
    keeping it in combine weights fails the gate decisively.
    """
    bias = (torch.rand(experts, generator=g, device=DEV) - 0.5) * 0.2
    ladder = torch.linspace(0.85, 0.15, experts, device=DEV)
    order = torch.rand(tokens, experts, generator=g, device=DEV).argsort(dim=-1)
    choice = torch.empty(tokens, experts, device=DEV).scatter_(1, order, ladder.repeat(tokens, 1))
    score = choice - bias
    logits = torch.log(score) - torch.log1p(-score)
    return logits.contiguous(), bias.contiguous()


def _args(spec: dict, stack_fn: Callable, seed: int) -> dict:
    """Build explicit kwargs for `op` / `op.reference` from a cell `spec`."""
    tokens = spec["tokens"]
    hidden = spec["hidden"]
    inter = spec["inter"]
    experts = spec["num_experts"]
    top_k = spec["top_k"]
    offset = spec["local_expert_offset"]
    local = spec["local_num_experts"]
    mode = spec["mode"]

    w1_all, w1s_all, w2_all, w2s_all = stack_fn(hidden, inter, experts)
    window = slice(offset, offset + local)
    w1 = w1_all[window].contiguous()
    w1s = w1s_all[window].contiguous()
    w2 = w2_all[window].contiguous()
    w2s = w2s_all[window].contiguous()

    g = torch.Generator(device=DEV).manual_seed(seed)
    hs = (2.0 * torch.randn(tokens, hidden, device=DEV, generator=g)).to(torch.float8_e4m3fn)
    # K-block-major `[H/128, T]`, matching `fp8_quantize_1x128` output layout on sm_103.
    hs_scale = (0.5 + torch.rand(hidden // BLOCK, tokens, device=DEV, generator=g)).contiguous()
    logits, bias = _routing(tokens, experts, g)

    if mode == "logits":
        routing_logits = logits
        routing_bias = bias
        topk_ids = None
        topk_weights = None
    elif mode == "pre_routed":
        ids, wts = route_deepseek_v3(logits, bias, top_k, spec["routed_scaling_factor"])
        routing_logits = None
        routing_bias = None
        topk_ids = ids.to(torch.int32).contiguous()
        topk_weights = wts.to(torch.bfloat16).contiguous()
    else:
        raise ValueError(f"unknown mode {mode!r}")

    return dict(
        routing_logits=routing_logits,
        routing_bias=routing_bias,
        hidden_states=hs,
        hidden_states_scale=hs_scale,
        gemm1_weights=w1,
        gemm1_weights_scale=w1s,
        gemm2_weights=w2,
        gemm2_weights_scale=w2s,
        num_experts=experts,
        top_k=top_k,
        num_fused_shared_experts=0,
        n_group=spec["n_group"],
        topk_group=spec["topk_group"],
        intermediate_size=inter,
        local_expert_offset=offset,
        local_num_experts=local,
        routed_scaling_factor=spec["routed_scaling_factor"],
        routing_method_type=ROUTING_DEEPSEEK_V3,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        gemm1_clamp_limit=spec["gemm1_clamp_limit"],
    )


def _routed_ids(args: dict) -> torch.Tensor:
    """`[T, top_k]` int64 global expert ids routed by `args`."""
    if args["topk_ids"] is not None:
        return args["topk_ids"].long()
    ids, _ = route_deepseek_v3(
        args["routing_logits"],
        args["routing_bias"],
        args["top_k"],
        args["routed_scaling_factor"],
    )
    return ids


def _in_window(args: dict) -> torch.Tensor:
    """`[T, top_k]` bool mask of slots landing in this rank's local expert window."""
    local = _routed_ids(args) - args["local_expert_offset"]
    return (local >= 0) & (local < args["local_num_experts"])


def _seed(cell: Cell) -> int:
    return zlib.crc32(cell.why.encode()) % 2**31


def _window_args(cell: Cell, stack_fn: Callable) -> tuple[dict, torch.Tensor, int]:
    """Ensure at least one slot hits the local window so a 1-token EP cell is never vacuous."""
    base = _seed(cell)
    for attempt in range(16):
        args = _args(cell.spec, stack_fn, seed=base + attempt)
        hit = _in_window(args)
        if hit.any():
            return args, hit, base + attempt
    raise AssertionError(f"no slot routed into window for {cell.why!r}")


def _capture_and_replay(args1: dict, args2: dict, eager1: torch.Tensor) -> None:
    """Capture one `op(**static)` call after side-stream warmup and verify 2-step replay
    with distinct activations and routing inputs matches eager bitwise."""
    dynamic_keys = (
        "hidden_states",
        "hidden_states_scale",
        "routing_logits",
        "routing_bias",
        "topk_ids",
        "topk_weights",
    )
    static = dict(args1)
    for k in dynamic_keys:
        if static[k] is not None:
            static[k] = static[k].clone()

    # Warm up on a side stream (populates C++ runner cache / workspaces cleanly before capture).
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):
            op(**static)
    torch.cuda.current_stream().wait_stream(side)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replayed = op(**static)

    # Step 1 replay must be bitwise identical to eager1.
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(replayed, eager1), "captured step-1 replay differs from eager"

    # Step 2: overwrite dynamic inputs with distinct step-2 data and replay.
    for k in dynamic_keys:
        if static[k] is not None:
            static[k].copy_(args2[k])
    graph.replay()
    torch.cuda.synchronize()
    step2 = replayed.clone()
    eager2 = op(**args2)
    assert torch.equal(step2, eager2), "captured step-2 replay differs from eager"
    assert not torch.equal(step2, eager1), "step-2 replay repeated step-1 output"


# ── Certified cells ───────────────────────────────────────────────────────────


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:56] for c in op.CELLS])
def test_certified_cells(cell: Cell, certifying, stack) -> None:  # noqa: F811
    certifying(op)
    args, hit, used_seed = _window_args(cell, stack)
    out = op(**args)
    assert out.shape == args["hidden_states"].shape and out.dtype == torch.bfloat16
    assert out.is_contiguous() and out.device == args["hidden_states"].device

    # Tokens with zero slots in this EP window must come back bitwise zero.
    empty_rows = ~hit.any(dim=-1)
    if empty_rows.any():
        assert torch.equal(out[empty_rows], torch.zeros_like(out[empty_rows])), (
            "token with no experts in local window was non-zero"
        )

    ref = op.reference(**args)
    elt, rms, p99, cos = _compare(out, ref)
    print(
        f"  {cell.why[:52]}: max={elt:.2f} ulp, rms={rms:.3f} ulp, "
        f"p99={p99:.3f} ulp, cos={cos:.6f}, hits={hit.sum().item()}/{hit.numel()}"
    )

    if not cell.spec.get("capture"):
        return

    # Find a distinct step-2 input that also hits the window.
    args2 = None
    for delta in range(1, 17):
        cand = _args(cell.spec, stack, seed=used_seed + 1000 + delta)
        if _in_window(cand).any():
            args2 = cand
            break
    assert args2 is not None
    _capture_and_replay(args, args2, out)


# ── EP window summation & TP4 intermediate split summation ───────────────────


@pytest.mark.parametrize(
    ("local", "offsets"),
    [
        (128, (0, 128, 256, 384)),
        (256, (0, 256)),
        (64, (0, 64, 128, 192, 256, 320, 384, 448)),
    ],
    ids=["tep4_4x128", "tep2_2x256", "tep8_8x64"],
)
@pytest.mark.parametrize("mode", ["logits", "pre_routed"])
def test_ep_windows_sum_to_full_512_expert_reference(
    local: int, offsets: tuple[int, ...], mode: str, stack
) -> None:
    """Summing every EP rank's BF16 partial in FP32 (what AllReduce / ReduceScatter computes)
    matches the unsharded 512-expert reference, and dropping any active rank's window fails."""
    tokens = 64
    seed = 900 + local + (0 if mode == "logits" else 50)
    full_spec = dict(
        tokens=tokens,
        hidden=HY4_HIDDEN,
        inter=HY4_INTER,
        num_experts=HY4_EXPERTS,
        top_k=HY4_TOP_K,
        n_group=1,
        topk_group=1,
        routed_scaling_factor=HY4_SCALE,
        gemm1_clamp_limit=HY4_CLAMP,
        local_expert_offset=0,
        local_num_experts=HY4_EXPERTS,
        mode=mode,
    )
    whole = _args(full_spec, stack, seed=seed)
    parts = [
        op(
            **_args(
                dict(full_spec, local_expert_offset=o, local_num_experts=local),
                stack,
                seed=seed,
            )
        )
        for o in offsets
    ]
    total = torch.stack([p.float() for p in parts]).sum(0).to(torch.bfloat16)
    ref = op.reference(**whole)
    elt, rms, p99, cos = _compare(total, ref)
    print(f"  EP {len(offsets)}x{local} ({mode}): max={elt:.2f}, rms={rms:.3f}, cos={cos:.6f}")

    # Negative control: dropping any window that received at least one routed slot must fail.
    ids = _routed_ids(whole)
    for i, o in enumerate(offsets):
        if not ((ids >= o) & (ids < o + local)).any():
            continue
        short = torch.stack([p.float() for j, p in enumerate(parts) if j != i]).sum(0)
        with pytest.raises(AssertionError):
            _compare(short.to(torch.bfloat16), ref)


def test_tp4_intermediate_split_sums_to_unsharded_reference(stack) -> None:
    """Sharding `I=1536` into 4 TP ranks of `I=384` (slicing `[up; gate]` halves independently
    and `down_proj` columns) and summing the 4 BF16 partials in FP32 matches the unsharded
    `I=1536` reference (validating Hy4-Flash's `tp4` sharding layout)."""
    tokens = 64
    seed = 1234
    full_spec = dict(
        tokens=tokens,
        hidden=HY4_HIDDEN,
        inter=HY4_INTER,
        num_experts=HY4_EXPERTS,
        top_k=HY4_TOP_K,
        n_group=1,
        topk_group=1,
        routed_scaling_factor=HY4_SCALE,
        gemm1_clamp_limit=HY4_CLAMP,
        local_expert_offset=0,
        local_num_experts=HY4_EXPERTS,
        mode="logits",
    )
    whole = _args(full_spec, stack, seed=seed)
    w1, w1s, w2, w2s = (
        whole["gemm1_weights"],
        whole["gemm1_weights_scale"],
        whole["gemm2_weights"],
        whole["gemm2_weights_scale"],
    )
    shard_i = HY4_TP4_INTER
    shard_b = shard_i // BLOCK

    parts = []
    for r in range(4):
        lo, hi = r * shard_i, (r + 1) * shard_i
        blo, bhi = r * shard_b, (r + 1) * shard_b
        # FC1 is [up ; gate]: slice each half independently, then re-concatenate [up_r ; gate_r].
        w1_r = torch.cat([w1[:, lo:hi, :], w1[:, HY4_INTER + lo : HY4_INTER + hi, :]], dim=1)
        w1s_r = torch.cat(
            [w1s[:, blo:bhi, :], w1s[:, HY4_INTER // BLOCK + blo : HY4_INTER // BLOCK + bhi, :]],
            dim=1,
        )
        w2_r = w2[:, :, lo:hi]
        w2s_r = w2s[:, :, blo:bhi]
        args_r = dict(
            whole,
            gemm1_weights=w1_r.contiguous(),
            gemm1_weights_scale=w1s_r.contiguous(),
            gemm2_weights=w2_r.contiguous(),
            gemm2_weights_scale=w2s_r.contiguous(),
            intermediate_size=shard_i,
        )
        parts.append(op(**args_r))

    total = torch.stack([p.float() for p in parts]).sum(0).to(torch.bfloat16)
    ref = op.reference(**whole)
    elt, rms, p99, cos = _compare(total, ref)
    print(f"  TP4 4x384 summed vs I=1536 ref: max={elt:.2f}, rms={rms:.3f}, cos={cos:.6f}")


# ── End-to-end with fp8_quantize_1x128 & in-place output= ────────────────────


def test_end_to_end_with_fp8_quantize_1x128_and_inplace_output(stack) -> None:
    """`fp8_quantize_1x128(x, use_ue8m0=False)` feeds straight into `fp8_block_scale_moe_runner`
    without transposing scales, and `output=` writes the exact same bits in-place."""
    g = torch.Generator(device=DEV).manual_seed(555)
    x_bf16 = (2.0 * torch.randn(384, HY4_HIDDEN, device=DEV, generator=g)).to(torch.bfloat16)
    hs, hs_scale = fp8_quantize_1x128(x_bf16, use_ue8m0=False)
    assert hs.shape == (384, HY4_HIDDEN) and hs_scale.shape == (HY4_HIDDEN // BLOCK, 384)

    spec = dict(
        tokens=384,
        hidden=HY4_HIDDEN,
        inter=HY4_INTER,
        num_experts=HY4_EXPERTS,
        top_k=HY4_TOP_K,
        n_group=1,
        topk_group=1,
        routed_scaling_factor=HY4_SCALE,
        gemm1_clamp_limit=HY4_CLAMP,
        local_expert_offset=128,
        local_num_experts=128,
        mode="logits",
    )
    args = _args(spec, stack, seed=555)
    args["hidden_states"] = hs
    args["hidden_states_scale"] = hs_scale

    out = op(**args)
    ref = op.reference(**args)
    _compare(out, ref)

    # In-place `output=` must return empty `[0]` and populate `buf` bitwise identically.
    buf = torch.full_like(out, 123.0)
    ret = op(**dict(args, output=buf))
    assert ret.numel() == 0 and ret.dtype == torch.bfloat16
    assert torch.equal(buf, out), "in-place output= differs from allocating call"


# ── Side-stream determinism & warm AutoTuner cache parity ────────────────────


def test_side_stream_matches_default_stream_bitwise(stack) -> None:
    """Execution on a non-default CUDA stream produces bitwise identical outputs."""
    spec = dict(
        tokens=64,
        hidden=HY4_HIDDEN,
        inter=HY4_INTER,
        num_experts=HY4_EXPERTS,
        top_k=HY4_TOP_K,
        n_group=1,
        topk_group=1,
        routed_scaling_factor=HY4_SCALE,
        gemm1_clamp_limit=HY4_CLAMP,
        local_expert_offset=128,
        local_num_experts=128,
        mode="logits",
    )
    args = _args(spec, stack, seed=321)
    default_out = op(**args)
    alt = torch.cuda.Stream()
    alt.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(alt):
        alt_out = op(**args)
    alt.synchronize()
    assert torch.equal(alt_out, default_out)


@pytest.mark.parametrize(
    ("inter", "offset", "local", "mode"),
    [
        (HY4_TP4_INTER, 0, 512, "logits"),
        (HY4_INTER, 128, 128, "pre_routed"),
    ],
    ids=["tp4_whole_logits", "dep4_window_prerouted"],
)
def test_autotuned_tactic_matches_fallback_tactic(
    inter: int, offset: int, local: int, mode: str, stack
) -> None:
    """A warm AutoTuner profiling cache changes the tactic, not the numerical result."""
    spec = dict(
        tokens=256,
        hidden=HY4_HIDDEN,
        inter=inter,
        num_experts=HY4_EXPERTS,
        top_k=HY4_TOP_K,
        n_group=1,
        topk_group=1,
        routed_scaling_factor=HY4_SCALE,
        gemm1_clamp_limit=HY4_CLAMP,
        local_expert_offset=offset,
        local_num_experts=local,
        mode=mode,
    )
    args = _args(spec, stack, seed=42)
    AutoTuner.get().clear_cache()
    try:
        cold = op(**args)
        with autotune():
            op(**args)
        entries = len(AutoTuner.get().profiling_cache)
        assert entries > 0, "autotuning wrote no cache entries"
        warm = op(**args)
        elt_wc, rms_wc, _, _ = _metrics(warm, cold)
        print(f"  warm vs cold ({entries} entries): max={elt_wc:.2f} ulp, rms={rms_wc:.3f} ulp")
        assert torch.equal(warm, cold), "warm autotuned tactic differed from cold fallback"
        _compare(warm, op.reference(**args))
    finally:
        AutoTuner.get().clear_cache()


# ── Wrong-variant negative controls ──────────────────────────────────────────


def test_wrong_variants_fail_the_comparison_band_with_wide_margin(stack) -> None:
    """Prove `_compare` rejects every real modeling/convention bug on certified Hy4-Flash data:
    swapped `[gate; up]` weights, missing bias, biased combine weights, missing SwiGLU clamp,
    wrong scaling factor, and square transposed activation scales at `T == H/128 == 12`."""
    spec = dict(
        tokens=12,
        hidden=HY4_HIDDEN,
        inter=HY4_INTER,
        num_experts=HY4_EXPERTS,
        top_k=HY4_TOP_K,
        n_group=1,
        topk_group=1,
        routed_scaling_factor=HY4_SCALE,
        gemm1_clamp_limit=HY4_CLAMP,
        local_expert_offset=0,
        local_num_experts=128,
        mode="logits",
    )
    args = _args(spec, stack, seed=777)
    out = op(**args)
    _compare(out, op.reference(**args))

    # 1. Swapped [gate; up] instead of [up; gate] (checkpoint on-disk order!).
    w1 = args["gemm1_weights"]
    w1s = args["gemm1_weights_scale"]
    swapped_w1 = torch.cat([w1[:, HY4_INTER:, :], w1[:, :HY4_INTER, :]], dim=1).contiguous()
    swapped_w1s = torch.cat(
        [w1s[:, HY4_INTER // BLOCK :, :], w1s[:, : HY4_INTER // BLOCK, :]], dim=1
    ).contiguous()

    # 2. Biased combine weights (forgot to subtract bias after selecting top-k).
    ids, _ = route_deepseek_v3(
        args["routing_logits"], args["routing_bias"], HY4_TOP_K, HY4_SCALE
    )
    choice = 0.5 * torch.tanh(0.5 * args["routing_logits"]) + 0.5 + args["routing_bias"]
    biased = choice.gather(1, ids)
    biased = biased * HY4_SCALE / biased.sum(dim=-1, keepdim=True)
    pre_routed_base = dict(args, routing_logits=None, routing_bias=None)

    # 3. Transposed square activation scales at T == H/128 == 12.
    assert args["hidden_states_scale"].shape == (12, 12)

    wrong_refs = {
        "swapped [gate; up] weights": dict(
            args, gemm1_weights=swapped_w1, gemm1_weights_scale=swapped_w1s
        ),
        "selection without routing_bias": dict(
            args, routing_bias=torch.zeros_like(args["routing_bias"])
        ),
        "biased combine weights": dict(
            pre_routed_base,
            topk_ids=ids.to(torch.int32),
            topk_weights=biased.to(torch.bfloat16),
        ),
        "no SwiGLU clamp (limit=None)": dict(args, gemm1_clamp_limit=None),
        "wrong routed_scaling_factor (1.0 vs 3.998)": dict(args, routed_scaling_factor=1.0),
        "transposed square hidden_states_scale (12x12)": dict(
            args, hidden_states_scale=args["hidden_states_scale"].t().contiguous()
        ),
    }
    for name, bad_args in wrong_refs.items():
        elt, rms, p99, cos = _metrics(out, op.reference(**bad_args))
        print(f"  neg control [{name}]: max={elt:.2f} ulp, rms={rms:.3f} ulp, cos={cos:.5f}")
        with pytest.raises(AssertionError):
            _compare(out, op.reference(**bad_args))


# ── `is_valid` guards (demonstrating silent unguarded hazards, then refusal) ─


def _small_args(seed: int = 7) -> dict:
    """Small valid layer (E=64, top_k=4, H=256, I=128) for fast guard & rejection tests."""
    g = torch.Generator(device=DEV).manual_seed(seed)
    tokens, hidden, inter, experts, top_k = 4, 256, 128, 64, 4
    w1, w1s, w2, w2s = _draw_stack(hidden, inter, experts, seed=seed + 10)
    hs = (2.0 * torch.randn(tokens, hidden, device=DEV, generator=g)).to(torch.float8_e4m3fn)
    hs_scale = (0.5 + torch.rand(hidden // BLOCK, tokens, device=DEV, generator=g)).contiguous()
    logits, bias = _routing(tokens, experts, g)
    return dict(
        routing_logits=logits,
        routing_bias=bias,
        hidden_states=hs,
        hidden_states_scale=hs_scale,
        gemm1_weights=w1,
        gemm1_weights_scale=w1s,
        gemm2_weights=w2,
        gemm2_weights_scale=w2s,
        num_experts=experts,
        top_k=top_k,
        num_fused_shared_experts=0,
        n_group=1,
        topk_group=1,
        intermediate_size=inter,
        local_expert_offset=0,
        local_num_experts=experts,
        routed_scaling_factor=HY4_SCALE,
        routing_method_type=ROUTING_DEEPSEEK_V3,
        gemm1_clamp_limit=HY4_CLAMP,
    )


def test_guard_refuses_strided_hidden_states() -> None:
    """Raw op reads strided `hidden_states` as dense and silently returns wrong numbers;
    `is_valid` refuses it."""
    a = _small_args(seed=11)
    wide = torch.zeros(4, 512, dtype=torch.float8_e4m3fn, device=DEV)
    wide[:, ::2] = a["hidden_states"]
    strided = wide[:, ::2]
    assert not strided.is_contiguous()

    unguarded = op(**dict(a, hidden_states=strided))
    with pytest.raises(AssertionError):
        _compare(unguarded, op.reference(**a))

    with validating(op), pytest.raises(AssertionError, match="hidden_states must be contiguous"):
        op(**dict(a, hidden_states=strided))


def test_guard_refuses_nonzero_act_type() -> None:
    """Raw op silently ignores `act_type != 0` (always computes SwiGLU); `is_valid` refuses it."""
    a = _small_args(seed=12)
    base = op(**a)
    unguarded = op(**dict(a, act_type=1))
    assert torch.equal(unguarded, base), "raw op no longer silently ignores act_type != 0"
    with validating(op), pytest.raises(AssertionError, match="act_type=1 is silently ignored"):
        op(**dict(a, act_type=1))


def test_guard_refuses_logits_or_bias_alongside_topk_ids() -> None:
    """Raw op silently ignores `routing_logits` and `routing_bias` when `topk_ids` are given."""
    a = _small_args(seed=13)
    ids, wts = route_deepseek_v3(a["routing_logits"], a["routing_bias"], a["top_k"], HY4_SCALE)
    ids_i32 = ids.to(torch.int32).contiguous()
    wts_bf16 = wts.to(torch.bfloat16).contiguous()

    clean = op(**dict(a, routing_logits=None, routing_bias=None, topk_ids=ids_i32, topk_weights=wts_bf16))
    # Huge garbage logits/bias are silently ignored by the raw op.
    noisy = dict(
        a,
        routing_logits=torch.full_like(a["routing_logits"], -1e4),
        routing_bias=torch.full_like(a["routing_bias"], 1e4),
        topk_ids=ids_i32,
        topk_weights=wts_bf16,
    )
    assert torch.equal(op(**noisy), clean)
    with validating(op), pytest.raises(AssertionError, match="ignored when topk_ids"):
        op(**noisy)


def test_guard_refuses_bias_with_non_bias_routing_method() -> None:
    """`ROUTING_RENORMALIZE` silently ignores `routing_bias`; `is_valid` refuses it."""
    a = _small_args(seed=14)
    no_bias = op(**dict(a, routing_bias=None, routing_method_type=ROUTING_RENORMALIZE))
    huge_bias = op(
        **dict(
            a,
            routing_bias=torch.full_like(a["routing_bias"], 1e3),
            routing_method_type=ROUTING_RENORMALIZE,
        )
    )
    assert torch.equal(huge_bias, no_bias), "ROUTING_RENORMALIZE no longer ignores routing_bias"
    with validating(op), pytest.raises(AssertionError, match="ignores routing_bias"):
        op(**dict(a, routing_method_type=ROUTING_RENORMALIZE))


def test_guard_refuses_deepseek_routing_without_bias() -> None:
    """DeepSeek-V3 logits routing reads `routing_bias[e]` without a null check (would fault the
    CUDA context if driven unguarded); `is_valid` refuses `routing_bias=None` before launch."""
    a = _small_args(seed=15)
    with validating(op), pytest.raises(AssertionError, match="faults on None"):
        op(**dict(a, routing_bias=None))


def test_guard_refuses_window_outside_routing_space(stack) -> None:
    """Passing `num_experts=128` (window count) instead of `512` (routing space) on rank 1
    silently returns all zeros at T=1 on the raw op (and faults at larger T); `is_valid`
    refuses `local_expert_offset >= num_experts`."""
    spec = dict(
        tokens=1,
        hidden=HY4_HIDDEN,
        inter=HY4_INTER,
        num_experts=HY4_EXPERTS,
        top_k=HY4_TOP_K,
        n_group=1,
        topk_group=1,
        routed_scaling_factor=HY4_SCALE,
        gemm1_clamp_limit=HY4_CLAMP,
        local_expert_offset=128,
        local_num_experts=128,
        mode="pre_routed",
    )
    # Pick a seed with at least one expert in [128, 256).
    a = None
    for s in range(20):
        cand = _args(spec, stack, seed=s)
        if _in_window(cand).any():
            a = cand
            break
    assert a is not None
    wrong = dict(a, num_experts=128)
    unguarded = op(**wrong)
    assert torch.count_nonzero(unguarded) == 0, "expected silent zeros on unguarded op"
    assert torch.count_nonzero(op.reference(**a)) > 0
    with validating(op), pytest.raises(AssertionError, match="outside the routing space"):
        op(**wrong)


# ── Loud C++ precondition rejections (why `is_valid` does not duplicate them) ─


@pytest.mark.parametrize(
    "name", ["gemm1_weights", "gemm1_weights_scale", "gemm2_weights", "gemm2_weights_scale"]
)
def test_window_call_refuses_whole_stack_weights_loudly(name: str, stack) -> None:
    """The C++ op checks every weight and scale tensor's dim 0 against `local_num_experts`."""
    spec = dict(
        tokens=16,
        hidden=HY4_HIDDEN,
        inter=HY4_INTER,
        num_experts=HY4_EXPERTS,
        top_k=HY4_TOP_K,
        n_group=1,
        topk_group=1,
        routed_scaling_factor=HY4_SCALE,
        gemm1_clamp_limit=HY4_CLAMP,
        local_expert_offset=128,
        local_num_experts=128,
        mode="logits",
    )
    a = _args(spec, stack, seed=5)
    whole_tensors = dict(
        zip(
            ("gemm1_weights", "gemm1_weights_scale", "gemm2_weights", "gemm2_weights_scale"),
            stack(HY4_HIDDEN, HY4_INTER, HY4_EXPERTS),
        )
    )
    with pytest.raises(RuntimeError, match=f"{name} has incorrect"):
        op(**dict(a, **{name: whole_tensors[name]}))


def test_loud_cpp_rejections_for_bad_dtype_and_alignment() -> None:
    """Wrong activation dtype and non-128-multiple `intermediate_size` fail loudly in C++."""
    a = _small_args(seed=19)
    with pytest.raises(RuntimeError, match="hidden_states must be fp8"):
        op(**dict(a, hidden_states=a["hidden_states"].to(torch.bfloat16)))

    bad_i = 192
    w1_bad = torch.zeros(64, 2 * bad_i, 256, dtype=torch.float8_e4m3fn, device=DEV)
    w1s_bad = torch.ones(64, 3, 2, dtype=torch.float32, device=DEV)
    w2_bad = torch.zeros(64, 256, bad_i, dtype=torch.float8_e4m3fn, device=DEV)
    w2s_bad = torch.ones(64, 2, 1, dtype=torch.float32, device=DEV)
    with pytest.raises(RuntimeError, match="no valid fallback tactic|multiple of 128"):
        op(
            **dict(
                a,
                gemm1_weights=w1_bad,
                gemm1_weights_scale=w1s_bad,
                gemm2_weights=w2_bad,
                gemm2_weights_scale=w2s_bad,
                intermediate_size=bad_i,
            )
        )

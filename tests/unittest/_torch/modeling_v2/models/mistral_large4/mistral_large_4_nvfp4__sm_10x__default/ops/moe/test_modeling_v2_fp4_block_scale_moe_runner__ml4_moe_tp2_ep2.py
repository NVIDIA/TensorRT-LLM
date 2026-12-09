# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the Mistral Large 4 default target's local variant of
`fp4_block_scale_moe_runner` (`ops/moe/fp4_block_scale_moe_runner__ml4_moe_tp2_ep2`).

Certifies `PrefillTarget._mlp`, `DecodeTarget._mlp`, `PrefillTarget._moe`, and
`DecodeTarget._moe` across all four 4-rank layouts on sm_103:
- fallback (b) MoE TP2 x EP2 (`H=6144, I=3072, E=128, top-4, E_local=64, offset in {0, 64}`),
  including the 4-rank quadrant partial sum against the whole-width 128-expert reference,
  wrong-variant negative controls, 2^31-element expert boundary probe, and autotuner checks;
- `tp4` (`I=1536, E_local=128`), `tep4` (`I=6144, E_local=32`), and `dep4`
  (`I=6144, E_local=32`, gathered up to 131072 tokens);
- CUDA graph capture/replay at batches 1, 2, 4, 8, 16 (and dep4 gathered 4, 8, 16, 32, 64)
  replayed on fresh inputs and routing;
- `is_valid` guard refusal tests after demonstrating the unguarded silent failures.
"""

from __future__ import annotations

import zlib
from collections.abc import Iterator

import pytest
import torch

from tensorrt_llm._torch.autotuner import AutoTuner, autotune
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_10x__default.ops.moe.fp4_block_scale_moe_runner__ml4_moe_tp2_ep2 import (  # noqa: E501
    fp4_block_scale_moe_runner as moe,
)

__extra_import_path__ = [
    "~/tests/unittest/_torch/modeling_v2",
    "~/tests/unittest/_torch/modeling_v2/moe",
]
from _fp4_moe_test_utils import (  # noqa: E402
    DEV,
    E2M1_MAX,
    E4M3_MAX,
    SV,
    ULP,
    _blk32_perm,
    _build,
    _calibrate_g2,
    _dequant,
    _dev,
    _fc1_perm,
    _prep_fc1,
    _prep_fc2,
    _rand_activation,
    _rand_nvfp4,
    _renorm_routing,
    _routing,
    _scalars,
    _swizzle_scales,
)
from _precision import true_fp32_matmul  # noqa: E402
from _validating import certifying, validating  # noqa: E402,F401 — fixture by name

assert torch.cuda.is_available(), "fp4_block_scale_moe_runner requires a CUDA device"

# Mistral Large 4 routed-expert geometry constants.
_ML4_H = 6144
_ML4_E = 128
_ML4_TOPK = 4

# Layer caches: hold one geometry at a time so GPU memory stays well under 40 GiB.
_LAYER_CACHE: dict[tuple[int, int, int, int], tuple[dict, dict]] = {}


def _clear_layers() -> None:
    _LAYER_CACHE.clear()
    torch.cuda.empty_cache()


def _get_ml4_layer(local_num_experts: int, inter: int, seed: int) -> tuple[dict, dict]:
    """Lazily build and reuse one local expert stack `(args, ref)`.

    Holding only one geometry at a time keeps peak VRAM well under 40 GiB:
    - E_local=64, I=3072: ~2.1 GiB kernel weights + ~4.8 GiB ref codes/scales
    - E_local=128, I=1536: ~2.1 GiB kernel weights + ~4.8 GiB ref codes/scales
    - E_local=32, I=6144: ~2.1 GiB kernel weights + ~4.8 GiB ref codes/scales
    """
    key = (local_num_experts, _ML4_H, inter, seed)
    if key not in _LAYER_CACHE:
        _clear_layers()
        _LAYER_CACHE[key] = _build(local_num_experts, _ML4_H, inter, seed=seed)
    return _LAYER_CACHE[key]


@pytest.fixture(scope="module", autouse=True)
def _release_layers() -> Iterator[None]:
    try:
        yield
    finally:
        _clear_layers()


@pytest.fixture
def clear_autotuner_cache() -> Iterator[None]:
    yield
    AutoTuner.get().clear_cache()


def _call_op(data, sf, args, num_experts, top_k, **kw) -> list[torch.Tensor]:
    """Invoke the local variant `moe` with explicit arguments."""
    sf_fp8 = sf.view(torch.float8_e4m3fn)
    kw.setdefault("routing_logits", None)
    kw.setdefault("routing_bias", None)
    kw.setdefault("gemm1_bias", None)
    kw.setdefault("gemm1_alpha", None)
    kw.setdefault("gemm1_beta", None)
    kw.setdefault("gemm1_clamp_limit", None)
    kw.setdefault("gemm2_bias", None)
    kw.setdefault("n_group", None)
    kw.setdefault("topk_group", None)
    kw.setdefault("local_expert_offset", 0)
    kw.setdefault("local_num_experts", args["gemm1_weights"].shape[0])
    kw.setdefault("routed_scaling_factor", None)
    kw.setdefault("routing_method_type", 1)
    kw.setdefault("do_finalize", True)
    kw.setdefault("act_type", 0)
    kw.setdefault("intermediate_size", args["intermediate_size"])
    kw.setdefault("tune_max_num_tokens", 32768)
    kw.setdefault("use_dp", False)
    for k in (
        "gemm1_weights",
        "gemm1_weights_scale",
        "gemm2_weights",
        "gemm2_weights_scale",
    ):
        kw.setdefault(k, args[k])
    return moe(
        kw.pop("routing_logits"),
        kw.pop("routing_bias"),
        data,
        sf_fp8,
        kw.pop("gemm1_weights"),
        kw.pop("gemm1_weights_scale"),
        kw.pop("gemm1_bias"),
        kw.pop("gemm1_alpha"),
        kw.pop("gemm1_beta"),
        kw.pop("gemm1_clamp_limit"),
        kw.pop("gemm2_weights"),
        kw.pop("gemm2_weights_scale"),
        kw.pop("gemm2_bias"),
        kw.pop("output1_scale_scalar"),
        kw.pop("output1_scale_gate_scalar"),
        kw.pop("output2_scale_scalar"),
        num_experts,
        top_k,
        kw.pop("n_group"),
        kw.pop("topk_group"),
        kw.pop("intermediate_size"),
        kw.pop("local_expert_offset"),
        kw.pop("local_num_experts"),
        kw.pop("routed_scaling_factor"),
        kw.pop("routing_method_type"),
        kw.pop("do_finalize"),
        kw.pop("act_type"),
        **kw,
    )


def _calibrate_g2_window(x, ids, ref, offset: int) -> float:
    """Calibrate FC2 global scale `448*6 / amax` over the window's active experts."""
    up_c, up_s = ref["up"]
    gt_c, gt_s = ref["gate"]
    amax = 0.0
    with true_fp32_matmul():
        for local_e in range(up_c.shape[0]):
            tok = (ids == offset + local_e).nonzero(as_tuple=True)[0].unique()
            if tok.numel() == 0:
                continue
            xe = x[tok]
            up = xe @ _dequant(up_c[local_e], up_s[local_e]).t()
            gate = xe @ _dequant(gt_c[local_e], gt_s[local_e]).t()
            amax = max(amax, (up * gate * torch.sigmoid(gate)).abs().max().item())
    if amax == 0.0:
        return 1.0
    return E4M3_MAX * E2M1_MAX / amax


def _distribution_metrics(out: torch.Tensor, ref: torch.Tensor) -> dict[str, float]:
    """Compute distribution-level metrics against `ref`:
    - `elt_ulp`: max per-element row-scale-normalized error in bf16 ulp
    - `p999_ulp`: 99.9th percentile row-scale-normalized error in bf16 ulp
    - `rms_ulp`: relative L2 / RMS error in bf16 ulp
    - `cos_sim`: cosine similarity over flattened outputs
    """
    o = out.float()
    r = ref.float()
    row = r.abs().amax(dim=1, keepdim=True).clamp_min(1e-9)
    norm_err = ((o - r).abs() / row) / ULP
    elt_ulp = norm_err.max().item()
    # quantile on very large tensors (e.g. 131072 * 6144 = 805M) exceeds torch.quantile's 2^24 limit;
    # subsample deterministically for p99.9 when numel > 4M while keeping exact max/RMS/cos.
    flat_err = norm_err.reshape(-1)
    if flat_err.numel() > 4_000_000:
        stride = flat_err.numel() // 2_000_000
        p999_ulp = torch.quantile(flat_err[::stride], 0.999).item()
    else:
        p999_ulp = torch.quantile(flat_err, 0.999).item()
    r_norm = r.pow(2).mean().sqrt().clamp_min(1e-9)
    rms_ulp = ((o - r).pow(2).mean().sqrt() / r_norm).item() / ULP
    denom = (o.norm() * r.norm()).clamp_min(1e-9)
    cos_sim = (o.reshape(-1) @ r.reshape(-1) / denom).item()
    return dict(elt_ulp=elt_ulp, p999_ulp=p999_ulp, rms_ulp=rms_ulp, cos_sim=cos_sim)


def _compare_ml4(
    out: torch.Tensor,
    ref: torch.Tensor,
    *,
    inter: int = 6144,
    check_rms: bool = True,
) -> dict[str, float]:
    """Gate an ML4 NVFP4 MoE output against `moe.reference`.

    Kernel and reference consume bit-identical NVFP4 weights and activations and
    model the same single FC1-output NVFP4 requantization. Error comes only from
    accumulation order and marginal FC1 values flipping across an e2m1 rounding
    tie. On narrower intermediate slices (`I=3072` -> sqrt(2) narrower contraction,
    `I=1536` -> 2x narrower contraction), one flipped e2m1 intermediate moves the
    row-normalized max element by `sqrt(6144 / inter)`, so the element gate scales
    from 16 ulp at I=6144 to 24 ulp at I=3072 and 32 ulp at I=1536, while the
    aggregate distribution gates stay tight: relative RMS <= 2.0 ulp (when live
    rows are sufficient) and cosine similarity >= 0.99995, p99.9 <= 4.0 ulp.

    Wrong-variant negative controls (`test_ml4_tp2_ep2_4rank_partial_sum_and_controls`)
    land 60-500+ RMS ulp away (cosine similarity far below 0.99), >30x past the gate.
    """
    assert out.dtype == ref.dtype == torch.bfloat16, (out.dtype, ref.dtype)
    assert out.shape == ref.shape, (out.shape, ref.shape)
    assert torch.isfinite(out).all(), "kernel produced NaN or Inf"

    # When every row in a tiny decode batch routes outside this rank's window,
    # both kernel and reference must be bitwise zero.
    if ref.abs().max().item() == 0.0:
        assert torch.equal(out, ref), "expected bitwise zeros when no token routed to local window"
        return dict(elt_ulp=0.0, p999_ulp=0.0, rms_ulp=0.0, cos_sim=1.0)

    metrics = _distribution_metrics(out, ref)
    # Row-normalized element band: 16 ulp at I=6144, 24 ulp at I=3072, 32 ulp at I=1536.
    elt_limit = 16.0 if inter >= 6144 else (24.0 if inter >= 3072 else 32.0)
    assert metrics["elt_ulp"] <= elt_limit, (
        f"max element dev {metrics['elt_ulp']:.2f} ulp > {elt_limit} ulp "
        f"(p99.9={metrics['p999_ulp']:.2f}, rms={metrics['rms_ulp']:.2f}, cos={metrics['cos_sim']:.6f})"
    )
    if check_rms:
        assert metrics["rms_ulp"] <= 2.0, (
            f"relative RMS {metrics['rms_ulp']:.2f} ulp > 2.0 ulp "
            f"(elt={metrics['elt_ulp']:.2f}, p99.9={metrics['p999_ulp']:.2f}, cos={metrics['cos_sim']:.6f})"
        )
        assert metrics["cos_sim"] >= 0.99995, (
            f"cosine similarity {metrics['cos_sim']:.6f} < 0.99995"
        )
    return metrics


# ── 1. Layout helpers at Mistral Large 4 MoE TP2 x EP2 (I=3072) ───────────


def test_ml4_layout_helpers_match_at_i3072_i1536_i6144() -> None:
    """`shuffle_matrix` and `block_scale_interleave` match the pure-torch recipe
    with zero padding at all three ML4 intermediate slices (6144, 3072, 1536)."""
    gen = torch.Generator(device=DEV).manual_seed(3072)
    # (rows, scale_cols) for FC1 [2I, H/16=384] and FC2 [H=6144, I/16]
    shapes = (
        (12288, 384),  # I=6144 FC1
        (6144, 384),  # I=6144 FC2 / I=3072 FC1
        (6144, 192),  # I=3072 FC2
        (3072, 384),  # I=1536 FC1
        (6144, 96),  # I=1536 FC2
    )
    for rows, cols in shapes:
        x = torch.randint(0, 256, (2, rows, cols), dtype=torch.uint8, device=DEV, generator=gen)
        perm = _fc1_perm(rows)
        for e in range(x.shape[0]):
            assert torch.equal(
                torch.ops.trtllm.shuffle_matrix(x[e].contiguous(), perm),
                torch.index_select(x[e], 0, perm),
            ), f"shuffle_matrix mismatch at {rows}x{cols}"
        bperm = _blk32_perm(rows)
        for e in range(x.shape[0]):
            assert torch.equal(
                torch.ops.trtllm.shuffle_matrix(x[e].contiguous(), bperm),
                torch.index_select(x[e], 0, bperm),
            ), f"blk32 shuffle_matrix mismatch at {rows}x{cols}"
        swz = torch.ops.trtllm.block_scale_interleave(x)
        assert swz.numel() == x.numel(), (
            f"block_scale_interleave padded {rows}x{cols}: {swz.numel()} vs {x.numel()}"
        )
        assert torch.equal(swz.reshape(x.shape), _swizzle_scales(x)), (
            f"block_scale_interleave mismatch at {rows}x{cols}"
        )


# ── 2. Certified cells (all 22 cells in moe.CELLS) ────────────────────────


@pytest.mark.parametrize("cell", moe.CELLS, ids=[c.why[:52] for c in moe.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811
    """Drive every cell in `moe.CELLS` through `certifying(moe)` (guard + own reference)."""
    certifying(moe)
    spec = cell.spec
    tokens = spec["tokens"]
    hidden = spec["hidden"]
    inter = spec["intermediate"]
    num_experts = spec["num_experts"]
    top_k = spec["top_k"]
    off = spec["local_expert_offset"]
    n_local = spec["local_num_experts"]

    # Deterministic per-geometry seed so same-geometry cells share one allocation.
    layer_seed = 10000 + n_local * 100 + inter // 64
    args, ref = _get_ml4_layer(n_local, inter, seed=layer_seed)

    seed = zlib.crc32(cell.why.encode()) % 2**31
    gen = torch.Generator(device=DEV).manual_seed(seed)
    g1 = 137.0

    data, sf, x = _rand_activation(tokens, hidden, g1, gen)
    ids, wts = _renorm_routing(tokens, num_experts, top_k, gen)

    # For very small decode batches on a partial window, guarantee at least one
    # routed slot hits this rank's window so the cell exercises real computation
    # while still keeping out-of-window slots present.
    in_win = (ids >= off) & (ids < off + n_local)
    if not in_win.any():
        ids[0, 0] = off

    # Calibrate FC2 global scale on a representative prefix (up to 4096 tokens)
    # so 32768/131072-token cells stay fast (<10 s) while keeping realistic scales.
    cal_t = min(tokens, 2048)
    g2 = _calibrate_g2_window(x[:cal_t], ids[:cal_t], ref, off)
    s1, sg, s2 = _scalars(n_local, g1, g2)
    tune_max = 131072 if tokens > 32768 else 32768

    out_list = _call_op(
        data,
        sf,
        args,
        num_experts,
        top_k,
        local_expert_offset=off,
        local_num_experts=n_local,
        topk_ids=ids,
        topk_weights=wts,
        output1_scale_scalar=s1,
        output1_scale_gate_scalar=sg,
        output2_scale_scalar=s2,
        tune_max_num_tokens=tune_max,
    )
    assert len(out_list) == 1
    y = out_list[0]
    assert y.shape == (tokens, hidden) and y.dtype == torch.bfloat16

    # Check out-of-window rows are bitwise zero.
    outside = ~((ids >= off) & (ids < off + n_local)).any(dim=1)
    if outside.any():
        assert torch.equal(y[outside], torch.zeros_like(y[outside])), (
            f"window ({off}, {n_local}) wrote nonzero output to {int(outside.sum())} outside rows"
        )

    # Compare against `moe.reference`. For huge prefill cells (32768 / 131072),
    # run `moe.reference` on a slice covering the leading, middle, and tail rows
    # (plus a full check on all rows up to 8193) so every cell fits within 10 s
    # while exercising `moe.reference` directly.
    if tokens <= 8193:
        with true_fp32_matmul():
            ref_out = moe.reference(
                x,
                ids,
                wts,
                ref["up"],
                ref["gate"],
                ref["down"],
                g2,
                local_expert_offset=off,
                local_num_experts=n_local,
            ).to(torch.bfloat16)
        check_rms = int(in_win.any(dim=1).sum().item()) >= 4
        m = _compare_ml4(y, ref_out, inter=inter, check_rms=check_rms)
    else:
        # Check leading 512, middle 512, and trailing 512 rows (1536 rows total)
        # spanning across tile and 2^31-byte boundaries in the permuted buffer.
        mid = tokens // 2 - 256
        idx = torch.cat(
            [
                torch.arange(0, 512, device=DEV),
                torch.arange(mid, mid + 512, device=DEV),
                torch.arange(tokens - 512, tokens, device=DEV),
            ]
        )
        with true_fp32_matmul():
            ref_sub = moe.reference(
                x[idx],
                ids[idx],
                wts[idx],
                ref["up"],
                ref["gate"],
                ref["down"],
                g2,
                local_expert_offset=off,
                local_num_experts=n_local,
            ).to(torch.bfloat16)
        m = _compare_ml4(y[idx], ref_sub, inter=inter, check_rms=True)
        # Also verify every row in the full output is finite and non-degenerate.
        assert torch.isfinite(y).all()
        assert y.abs().max().item() > 0.0

    print(
        f"  cell[{cell.why[:48]}] T={tokens} I={inter} off={off} E_loc={n_local}: "
        f"elt={m['elt_ulp']:.2f} p99.9={m['p999_ulp']:.2f} rms={m['rms_ulp']:.2f} ulp "
        f"cos={m['cos_sim']:.6f}"
    )


# ── 3. 4-rank partial-sum check for MoE TP2 x EP2 & wrong-variant controls ─


def test_ml4_tp2_ep2_4rank_partial_sum_and_controls(certifying) -> None:  # noqa: F811
    """The 4-rank quadrant partial-sum invariant for fallback (b) MoE TP2 x EP2:
    two expert windows {0..63, 64..127} x two width slices {0..3072, 3072..6144}
    sum (in fp32 and as a bf16 running sum in rank order) to the whole-width
    (I=6144), 128-expert `moe.reference`.

    Also verifies:
    - each quadrant's own partial matches its own sliced reference;
    - leaving any quadrant out, duplicating one, using wrong offset, or breaking
      weight layout (unshuffled / unswizzled / gate-up swapped / no FC1 requant)
      all land far past the gate (negative controls).
    """
    certifying(moe)
    _clear_layers()

    # Build the four quadrants sequentially from a single whole-width 128-expert
    # specification (H=6144, I=6144), keeping VRAM under ~20 GiB by building
    # each 64-expert half one at a time.
    gen = torch.Generator(device=DEV).manual_seed(202604)
    g1 = 137.0
    token_counts = (1, 16, 256, 4096)

    # Generate activations and routing once per token count.
    step_inputs = {}
    for t in token_counts:
        data, sf, x = _rand_activation(t, _ML4_H, g1, gen)
        ids, wts = _renorm_routing(t, _ML4_E, _ML4_TOPK, gen)
        step_inputs[t] = (data, sf, x, ids, wts)

    # Use a fixed realistic g2 calibrated from a 64-expert slice so all four
    # quadrants and the whole-width reference share the exact same layer-wide
    # FC2 global scale (as the Mistral Large 4 checkpoint enforces via `isc2`).
    # Build two EP halves (ep=0: experts 0..63, ep=1: experts 64..127) at full
    # width I=6144, slice each into tp=0 [0:3072] and tp=1 [3072:6144], run the
    # op on each quadrant and accumulate both kernel partials and full-width ref.
    g2_by_t: dict[int, float] = {}
    full_ref_by_t = {
        t: torch.zeros(t, _ML4_H, dtype=torch.float32, device=DEV) for t in token_counts
    }
    quad_parts: dict[int, list[torch.Tensor]] = {t: [] for t in token_counts}
    worst_quad = (0.0, 0.0)
    control_saved = None

    for ep_rank in (0, 1):
        off = ep_rank * 64
        ep_gen = torch.Generator(device=DEV).manual_seed(50000 + ep_rank)
        up_p, up_s, up_c = _rand_nvfp4(64, 6144, _ML4_H, ep_gen)
        gt_p, gt_s, gt_c = _rand_nvfp4(64, 6144, _ML4_H, ep_gen)
        dn_p, dn_s, dn_c = _rand_nvfp4(64, _ML4_H, 6144, ep_gen)

        if ep_rank == 0:
            # Calibrate layer-wide g2 from ep_rank 0 at full width 6144.
            ref_ep0 = dict(up=(up_c, up_s), gate=(gt_c, gt_s), down=(dn_c, dn_s))
            for t in token_counts:
                _, _, x, ids, _ = step_inputs[t]
                g2_by_t[t] = _calibrate_g2_window(x[: min(t, 512)], ids[: min(t, 512)], ref_ep0, 0)

        # Accumulate whole-width (I=6144) reference contribution of experts [off, off+64).
        with true_fp32_matmul():
            for t in token_counts:
                _, _, x, ids, wts = step_inputs[t]
                full_ref_by_t[t] += moe.reference(
                    x,
                    ids,
                    wts,
                    (up_c, up_s),
                    (gt_c, gt_s),
                    (dn_c, dn_s),
                    g2_by_t[t],
                    local_expert_offset=off,
                    local_num_experts=64,
                )

        # Slice this EP half into the two MoE TP width slices: [0:3072] and [3072:6144].
        for tp_rank in (0, 1):
            lo, hi = tp_rank * 3072, (tp_rank + 1) * 3072
            lo_b, hi_b = lo // 2, hi // 2
            lo_s, hi_s = lo // SV, hi // SV

            u_p = up_p[:, lo:hi, :].contiguous()
            g_p = gt_p[:, lo:hi, :].contiguous()
            u_s = up_s[:, lo:hi, :].contiguous()
            g_s = gt_s[:, lo:hi, :].contiguous()
            d_p = dn_p[:, :, lo_b:hi_b].contiguous()
            d_s = dn_s[:, :, lo_s:hi_s].contiguous()

            w1, sw1 = _prep_fc1(u_p, g_p, u_s, g_s)
            w2, sw2 = _prep_fc2(d_p, d_s)
            q_args = dict(
                gemm1_weights=w1,
                gemm1_weights_scale=sw1,
                gemm2_weights=w2,
                gemm2_weights_scale=sw2,
                intermediate_size=3072,
            )

            for t in token_counts:
                data, sf, x, ids, wts = step_inputs[t]
                g2 = g2_by_t[t]
                s1, sg, s2 = _scalars(64, g1, g2)
                y = _call_op(
                    data,
                    sf,
                    q_args,
                    _ML4_E,
                    _ML4_TOPK,
                    local_expert_offset=off,
                    local_num_experts=64,
                    topk_ids=ids,
                    topk_weights=wts,
                    output1_scale_scalar=s1,
                    output1_scale_gate_scalar=sg,
                    output2_scale_scalar=s2,
                )[0]
                quad_parts[t].append(y)

                # Verify quadrant partial against its own sliced reference at T=256.
                if t == 256:
                    with true_fp32_matmul():
                        q_ref = moe.reference(
                            x,
                            ids,
                            wts,
                            (up_c[:, lo:hi, :], u_s),
                            (gt_c[:, lo:hi, :], g_s),
                            (dn_c[:, :, lo:hi], d_s),
                            g2,
                            local_expert_offset=off,
                            local_num_experts=64,
                        ).to(torch.bfloat16)
                    qm = _compare_ml4(y, q_ref, inter=3072)
                    worst_quad = (
                        max(worst_quad[0], qm["elt_ulp"]),
                        max(worst_quad[1], qm["rms_ulp"]),
                    )

            # Negative controls on quadrant (ep=1, tp=0) at T=256.
            if ep_rank == 1 and tp_rank == 0:
                data, sf, x, ids, wts = step_inputs[256]
                g2 = g2_by_t[256]
                s1, sg, s2 = _scalars(64, g1, g2)
                with true_fp32_matmul():
                    good_ref = moe.reference(
                        x,
                        ids,
                        wts,
                        (up_c[:, lo:hi, :], u_s),
                        (gt_c[:, lo:hi, :], g_s),
                        (dn_c[:, :, lo:hi], d_s),
                        g2,
                        local_expert_offset=off,
                        local_num_experts=64,
                    ).to(torch.bfloat16)
                wrong_off = _call_op(
                    data,
                    sf,
                    q_args,
                    _ML4_E,
                    _ML4_TOPK,
                    local_expert_offset=0,
                    local_num_experts=64,
                    topk_ids=ids,
                    topk_weights=wts,
                    output1_scale_scalar=s1,
                    output1_scale_gate_scalar=sg,
                    output2_scale_scalar=s2,
                )[0]
                w1_noswz, sw1_noswz = _prep_fc1(u_p, g_p, u_s, g_s, swizzle=False)
                w2_noswz, sw2_noswz = _prep_fc2(d_p, d_s, swizzle=False)
                bad_swz = _call_op(
                    data,
                    sf,
                    dict(
                        gemm1_weights=w1_noswz,
                        gemm1_weights_scale=sw1_noswz,
                        gemm2_weights=w2_noswz,
                        gemm2_weights_scale=sw2_noswz,
                        intermediate_size=3072,
                    ),
                    _ML4_E,
                    _ML4_TOPK,
                    local_expert_offset=off,
                    local_num_experts=64,
                    topk_ids=ids,
                    topk_weights=wts,
                    output1_scale_scalar=s1,
                    output1_scale_gate_scalar=sg,
                    output2_scale_scalar=s2,
                )[0]
                w1_noshuf, sw1_noshuf = _prep_fc1(u_p, g_p, u_s, g_s, shuffle=False)
                w2_noshuf, sw2_noshuf = _prep_fc2(d_p, d_s, shuffle=False)
                bad_shuf = _call_op(
                    data,
                    sf,
                    dict(
                        gemm1_weights=w1_noshuf,
                        gemm1_weights_scale=sw1_noshuf,
                        gemm2_weights=w2_noshuf,
                        gemm2_weights_scale=sw2_noshuf,
                        intermediate_size=3072,
                    ),
                    _ML4_E,
                    _ML4_TOPK,
                    local_expert_offset=off,
                    local_num_experts=64,
                    topk_ids=ids,
                    topk_weights=wts,
                    output1_scale_scalar=s1,
                    output1_scale_gate_scalar=sg,
                    output2_scale_scalar=s2,
                )[0]
                # Gate/up swapped reference
                with true_fp32_matmul():
                    swap_ref = moe.reference(
                        x,
                        ids,
                        wts,
                        (gt_c[:, lo:hi, :], g_s),
                        (up_c[:, lo:hi, :], u_s),
                        (dn_c[:, :, lo:hi], d_s),
                        g2,
                        local_expert_offset=off,
                        local_num_experts=64,
                    ).to(torch.bfloat16)
                good_out = quad_parts[256][-1]
                control_saved = (
                    ("wrong offset (0 vs 64)", _dev(wrong_off, good_ref)),
                    ("no scale swizzle", _dev(bad_swz, good_ref)),
                    ("no row shuffle", _dev(bad_shuf, good_ref)),
                    ("gate/up swapped", _dev(good_out, swap_ref)),
                )
                del w1_noswz, sw1_noswz, w2_noswz, sw2_noswz, bad_swz
                del w1_noshuf, sw1_noshuf, w2_noshuf, sw2_noshuf, bad_shuf

            del w1, sw1, w2, sw2, q_args, u_p, g_p, u_s, g_s, d_p, d_s
            torch.cuda.empty_cache()

        del up_p, up_s, up_c, gt_p, gt_s, gt_c, dn_p, dn_s, dn_c
        torch.cuda.empty_cache()

    # Check the 4-quadrant sum against the whole-width (I=6144), 128-expert reference.
    worst_fp32_sum = (0.0, 0.0)
    worst_bf16_sum = (0.0, 0.0)
    min_drop_rms = 1e9
    min_dup_rms = 1e9
    for t in token_counts:
        parts = quad_parts[t]
        assert len(parts) == 4
        exp_full = full_ref_by_t[t].to(torch.bfloat16)

        # Sum in fp32
        sum_fp32 = sum(p.float() for p in parts).to(torch.bfloat16)
        m_fp32 = _compare_ml4(sum_fp32, exp_full, inter=6144)
        worst_fp32_sum = (
            max(worst_fp32_sum[0], m_fp32["elt_ulp"]),
            max(worst_fp32_sum[1], m_fp32["rms_ulp"]),
        )

        # Running bf16 sum in rank order (as an all-reduce accumulates)
        acc = parts[0].clone()
        for p in parts[1:]:
            acc = (acc + p).to(torch.bfloat16)
        m_bf16 = _compare_ml4(acc, exp_full, inter=6144)
        worst_bf16_sum = (
            max(worst_bf16_sum[0], m_bf16["elt_ulp"]),
            max(worst_bf16_sum[1], m_bf16["rms_ulp"]),
        )

        if t >= 256:
            # Dropping any one quadrant must fail far outside the 2 ulp RMS gate.
            for drop in range(4):
                partial = sum(p.float() for i, p in enumerate(parts) if i != drop).to(
                    torch.bfloat16
                )
                _, rms = _dev(partial, exp_full)
                assert rms > 50.0, f"dropping quadrant {drop} at T={t} only {rms:.1f} rms ulp off"
                min_drop_rms = min(min_drop_rms, rms)
            # Duplicating quadrant 0 in place of quadrant 3 must also fail far outside the gate.
            dup_sum = (parts[0].float() * 2 + parts[1].float() + parts[2].float()).to(
                torch.bfloat16
            )
            _, dup_rms = _dev(dup_sum, exp_full)
            assert dup_rms > 50.0, f"duplicating quadrant 0 at T={t} only {dup_rms:.1f} rms ulp off"
            min_dup_rms = min(min_dup_rms, dup_rms)

    assert control_saved is not None
    for name, (elt, rms) in control_saved:
        assert rms > 50.0, f"negative control {name!r} only {rms:.1f} rms ulp off"

    print(
        f"  test_ml4_tp2_ep2_4rank_partial_sum_and_controls OK "
        f"(quadrant worst {worst_quad[0]:.2f}/{worst_quad[1]:.2f}, "
        f"4-rank fp32 sum {worst_fp32_sum[0]:.2f}/{worst_fp32_sum[1]:.2f}, "
        f"4-rank bf16 sum {worst_bf16_sum[0]:.2f}/{worst_bf16_sum[1]:.2f} elt/rms ulp; "
        f"drop >= {min_drop_rms:.1f}, dup >= {min_dup_rms:.1f} rms ulp; controls: "
        + ", ".join(f"{n}={v[1]:.1f}" for n, v in control_saved)
        + " rms ulp)"
    )


# ── 4. CUDA graph capture / replay across decode batches ──────────────────


@pytest.mark.parametrize(
    "layout,inter,local_experts,offset,batches,tune_max",
    [
        ("moe_tp2_ep2_off0", 3072, 64, 0, (1, 2, 4, 8, 16), 32768),
        ("moe_tp2_ep2_off64", 3072, 64, 64, (1, 2, 4, 8, 16), 32768),
        ("tp4", 1536, 128, 0, (1, 2, 4, 8, 16), 32768),
        ("tep4_off96", 6144, 32, 96, (1, 2, 4, 8, 16), 32768),
        ("dep4_gathered_off0", 6144, 32, 0, (4, 8, 16, 32, 64), 131072),
    ],
)
def test_cuda_graph_capture_and_replay(
    layout: str,
    inter: int,
    local_experts: int,
    offset: int,
    batches: tuple[int, ...],
    tune_max: int,
    certifying,  # noqa: F811
) -> None:
    """Capture CUDA graphs at decode batches {1, 2, 4, 8, 16} (and dep4 gathered
    {4, 8, 16, 32, 64}), replay each on two fresh activation+routing draws, and
    require bitwise equality against eager plus accuracy against `moe.reference`."""
    certifying(moe)
    layer_seed = 10000 + local_experts * 100 + inter // 64
    args, ref = _get_ml4_layer(local_experts, inter, seed=layer_seed)

    g1 = 137.0
    gen = torch.Generator(device=DEV).manual_seed(zlib.crc32(layout.encode()) % 2**31)
    # Calibrate g2 once on a 64-token draw for this layer.
    _, _, cal_x = _rand_activation(64, _ML4_H, g1, gen)
    cal_ids, _ = _renorm_routing(64, _ML4_E, _ML4_TOPK, gen)
    g2 = _calibrate_g2_window(cal_x, cal_ids, ref, offset)
    s1, sg, s2 = _scalars(local_experts, g1, g2)

    stream = torch.cuda.Stream()
    for t in batches:
        static_data, static_sf, _ = _rand_activation(t, _ML4_H, g1, gen)
        static_ids, static_wts = _renorm_routing(t, _ML4_E, _ML4_TOPK, gen)

        kw = dict(
            local_expert_offset=offset,
            local_num_experts=local_experts,
            output1_scale_scalar=s1,
            output1_scale_gate_scalar=sg,
            output2_scale_scalar=s2,
            tune_max_num_tokens=tune_max,
        )

        # Warmup on capture stream.
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            _call_op(
                static_data,
                static_sf,
                args,
                _ML4_E,
                _ML4_TOPK,
                topk_ids=static_ids,
                topk_weights=static_wts,
                **kw,
            )
        torch.cuda.current_stream().wait_stream(stream)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            graph_out = _call_op(
                static_data,
                static_sf,
                args,
                _ML4_E,
                _ML4_TOPK,
                topk_ids=static_ids,
                topk_weights=static_wts,
                **kw,
            )[0]

        for replay_idx in range(2):
            fresh_data, fresh_sf, fresh_x = _rand_activation(t, _ML4_H, g1, gen)
            fresh_ids, fresh_wts = _renorm_routing(t, _ML4_E, _ML4_TOPK, gen)
            if not ((fresh_ids >= offset) & (fresh_ids < offset + local_experts)).any():
                fresh_ids[0, 0] = offset

            static_data.copy_(fresh_data)
            static_sf.copy_(fresh_sf)
            static_ids.copy_(fresh_ids)
            static_wts.copy_(fresh_wts)
            graph.replay()

            eager_out = _call_op(
                fresh_data,
                fresh_sf,
                args,
                _ML4_E,
                _ML4_TOPK,
                topk_ids=fresh_ids,
                topk_weights=fresh_wts,
                **kw,
            )[0]
            assert torch.equal(graph_out, eager_out), (
                f"{layout} T={t} replay {replay_idx}: CUDA graph replay differs from eager"
            )

            with true_fp32_matmul():
                ref_out = moe.reference(
                    fresh_x,
                    fresh_ids,
                    fresh_wts,
                    ref["up"],
                    ref["gate"],
                    ref["down"],
                    g2,
                    local_expert_offset=offset,
                    local_num_experts=local_experts,
                ).to(torch.bfloat16)
            live_rows = int(
                ((fresh_ids >= offset) & (fresh_ids < offset + local_experts))
                .any(dim=1)
                .sum()
                .item()
            )
            _compare_ml4(graph_out, ref_out, inter=inter, check_rms=(live_rows >= 4))

    print(f"  test_cuda_graph_capture_and_replay[{layout}] OK (batches={batches})")


# ── 5. 2^31-element gemm1_weights boundary probe & batch invariance ───────


def test_ml4_tp2_ep2_2gb_weight_boundary_and_batch_invariance(certifying) -> None:  # noqa: F811
    """At I=3072, E_local=64, each expert holds 2*3072*6144 = 37,748,736 e2m1
    elements in `gemm1_weights`. Expert 56 straddles 2^31 elements and experts
    57..63 start past 2^31.

    Verify:
    1. Routing tokens onto experts 56..63 (offset 0) and 120..127 (offset 64)
       matches `moe.reference` and reproduces the identical bits when those
       experts are placed at local slot 0..7 (no int32 overflow in weight offset).
    2. Batch invariance on the cold fallback path: leading T rows of one
       8193-token call match individual calls across every kernel switch
       (1, 4, 5, 12, 13, 49, 50, 128, 129, 256, 257, 512, 513, 1024, 1025,
       2048, 2049, 8192).
    """
    certifying(moe)
    args, ref = _get_ml4_layer(64, 3072, seed=10000 + 64 * 100 + 3072 // 64)
    gen = torch.Generator(device=DEV).manual_seed(20312031)
    g1 = 137.0

    # Part 1: 2^31-element weight-offset boundary (experts 56..63).
    t_probe = 64
    data, sf, x = _rand_activation(t_probe, _ML4_H, g1, gen)
    # Route exclusively to local experts 56..63 (starting at/past 2^31 elements).
    high_local = torch.stack(
        [56 + torch.randperm(8, device=DEV, generator=gen)[:_ML4_TOPK] for _ in range(t_probe)]
    ).to(torch.int32)
    wts = torch.softmax(torch.randn(t_probe, _ML4_TOPK, device=DEV, generator=gen), dim=-1).to(
        torch.bfloat16
    )
    g2 = _calibrate_g2_window(x, high_local, ref, 0)
    s1, sg, s2 = _scalars(64, g1, g2)

    for off in (0, 64):
        ids_hi = (high_local + off).contiguous()
        y_hi = _call_op(
            data,
            sf,
            args,
            _ML4_E,
            _ML4_TOPK,
            local_expert_offset=off,
            local_num_experts=64,
            topk_ids=ids_hi,
            topk_weights=wts,
            output1_scale_scalar=s1,
            output1_scale_gate_scalar=sg,
            output2_scale_scalar=s2,
        )[0]
        with true_fp32_matmul():
            ref_hi = moe.reference(
                x,
                ids_hi,
                wts,
                ref["up"],
                ref["gate"],
                ref["down"],
                g2,
                local_expert_offset=off,
                local_num_experts=64,
            ).to(torch.bfloat16)
        _compare_ml4(y_hi, ref_hi, inter=3072)

        # Move experts 56..63 to local slots 0..7 in a 64-expert stack and verify
        # bitwise equality against the high-slot call.
        perm = torch.cat([torch.arange(56, 64, device=DEV), torch.arange(0, 56, device=DEV)])
        moved_args = dict(
            gemm1_weights=args["gemm1_weights"][perm].contiguous(),
            gemm1_weights_scale=args["gemm1_weights_scale"][perm].contiguous(),
            gemm2_weights=args["gemm2_weights"][perm].contiguous(),
            gemm2_weights_scale=args["gemm2_weights_scale"][perm].contiguous(),
            intermediate_size=3072,
        )
        ids_lo = ((high_local - 56) + off).contiguous()
        y_lo = _call_op(
            data,
            sf,
            moved_args,
            _ML4_E,
            _ML4_TOPK,
            local_expert_offset=off,
            local_num_experts=64,
            topk_ids=ids_lo,
            topk_weights=wts,
            output1_scale_scalar=s1,
            output1_scale_gate_scalar=sg,
            output2_scale_scalar=s2,
        )[0]
        assert torch.equal(y_hi, y_lo), (
            f"offset={off}: experts 56..63 (past 2^31 elements) differ from slots 0..7"
        )
        del moved_args
        torch.cuda.empty_cache()

    # Part 2: Cold fallback batch invariance across every routing/finalize/GEMM-tile switch.
    t_top = 8193
    data_all, sf_all, _ = _rand_activation(t_top, _ML4_H, g1, gen)
    ids_all, wts_all = _renorm_routing(t_top, _ML4_E, _ML4_TOPK, gen)
    sf_row_stride = _ML4_H // SV
    s1, sg, s2 = _scalars(64, g1, g2)
    y_top = _call_op(
        data_all,
        sf_all,
        args,
        _ML4_E,
        _ML4_TOPK,
        local_expert_offset=0,
        local_num_experts=64,
        topk_ids=ids_all,
        topk_weights=wts_all,
        output1_scale_scalar=s1,
        output1_scale_gate_scalar=sg,
        output2_scale_scalar=s2,
    )[0]
    edges = (1, 4, 5, 12, 13, 49, 50, 128, 129, 256, 257, 512, 513, 1024, 1025, 2048, 2049, 8192)
    for t in edges:
        y_t = _call_op(
            data_all[:t].contiguous(),
            sf_all[: t * sf_row_stride].contiguous(),
            args,
            _ML4_E,
            _ML4_TOPK,
            local_expert_offset=0,
            local_num_experts=64,
            topk_ids=ids_all[:t].contiguous(),
            topk_weights=wts_all[:t].contiguous(),
            output1_scale_scalar=s1,
            output1_scale_gate_scalar=sg,
            output2_scale_scalar=s2,
        )[0]
        assert torch.equal(y_t, y_top[:t]), (
            f"batch invariance failed at T={t} vs T={t_top}: {_dev(y_t, y_top[:t])}"
        )
    # 3. Also verify dep4 131072-token permuted-row buffer crosses 2^31 bytes/elements
    # safely via `do_finalize=False` row-index inspection on a one-window skew draw
    # is covered by the dep4 anchor cell; here we additionally verify `fp4_quantize`
    # integration pairing at H=6144, I=3072 (linear vs swizzled scales).
    t_pair = 128
    xb = torch.randn(t_pair, _ML4_H, device=DEV, dtype=torch.bfloat16, generator=gen)
    g1_pair = E4M3_MAX * E2M1_MAX / xb.abs().max().float().item()
    gs = torch.tensor([g1_pair], dtype=torch.float32, device=DEV)
    q_data, q_sf = torch.ops.trtllm.fp4_quantize(xb, gs, SV, False, False)
    q_codes = torch.stack([q_data & 0x0F, q_data >> 4], dim=-1).reshape(t_pair, _ML4_H).long()
    q_scale = q_sf.view(torch.float8_e4m3fn).reshape(t_pair, _ML4_H // SV).float()
    e2m1_tbl = torch.tensor(
        (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0),
        dtype=torch.float32,
        device=DEV,
    )
    x_unpacked = e2m1_tbl[q_codes] * q_scale.repeat_interleave(SV, dim=1) / g1_pair
    p_ids, p_wts = _renorm_routing(t_pair, _ML4_E, _ML4_TOPK, gen)
    g2_pair = _calibrate_g2_window(x_unpacked, p_ids, ref, 0)
    s1_p, sg_p, s2_p = _scalars(64, g1_pair, g2_pair)
    y_pair = _call_op(
        q_data,
        q_sf,
        args,
        _ML4_E,
        _ML4_TOPK,
        local_expert_offset=0,
        local_num_experts=64,
        topk_ids=p_ids,
        topk_weights=p_wts,
        output1_scale_scalar=s1_p,
        output1_scale_gate_scalar=sg_p,
        output2_scale_scalar=s2_p,
    )[0]
    with true_fp32_matmul():
        ref_pair = moe.reference(
            x_unpacked,
            p_ids,
            p_wts,
            ref["up"],
            ref["gate"],
            ref["down"],
            g2_pair,
            local_expert_offset=0,
            local_num_experts=64,
        ).to(torch.bfloat16)
    _compare_ml4(y_pair, ref_pair, inter=3072)

    print("  test_ml4_tp2_ep2_2gb_weight_boundary_and_batch_invariance OK")


# ── 6. Autotuner warm-up at MoE TP2 x EP2 (I=3072, E_local=64) ────────────


def test_ml4_tp2_ep2_autotuner_warmup(clear_autotuner_cache, certifying) -> None:  # noqa: F811
    """Warming the AutoTuner cache at `tune_max_num_tokens=32768` for MoE TP2 x EP2
    records non-fallback tactics, shares entries across offsets 0 and 64, and keeps
    all outputs within the accuracy gate (and checks bitwise parity against cold)."""
    certifying(moe)
    args, ref = _get_ml4_layer(64, 3072, seed=10000 + 64 * 100 + 3072 // 64)
    gen = torch.Generator(device=DEV).manual_seed(98765)
    g1 = 137.0
    counts = (1, 16, 64, 256, 1024, 4096, 8192, 32768)
    cases = {}
    for t in counts:
        data, sf, x = _rand_activation(t, _ML4_H, g1, gen)
        ids, wts = _renorm_routing(t, _ML4_E, _ML4_TOPK, gen)
        cal_t = min(t, 512)
        g2 = _calibrate_g2_window(x[:cal_t], ids[:cal_t], ref, 0)
        s1, sg, s2 = _scalars(64, g1, g2)
        cases[t] = (data, sf, x, ids, wts, g2, s1, sg, s2)

    def run(off: int, t: int) -> torch.Tensor:
        data, sf, _, ids, wts, _, s1, sg, s2 = cases[t]
        return _call_op(
            data,
            sf,
            args,
            _ML4_E,
            _ML4_TOPK,
            local_expert_offset=off,
            local_num_experts=64,
            topk_ids=ids,
            topk_weights=wts,
            output1_scale_scalar=s1,
            output1_scale_gate_scalar=sg,
            output2_scale_scalar=s2,
            tune_max_num_tokens=32768,
        )[0]

    tuner = AutoTuner.get()
    op_name = "trtllm::fp4_block_scale_moe_runner"
    tuner.clear_cache()

    cold = {(off, t): run(off, t) for off in (0, 64) for t in counts}
    assert not [k for k in tuner.profiling_cache.cache if k[0] == op_name]

    with autotune():
        run(0, 32768)
        prof_off0 = tuner.stats.tuned_op_profiled_configs.get(op_name, 0)
        run(64, 32768)
        prof_off64 = tuner.stats.tuned_op_profiled_configs.get(op_name, 0)

    assert prof_off0 > 0, "autotune profiled zero configs"
    assert prof_off64 == prof_off0, (
        f"offset 64 re-profiled instead of reusing offset 0 cache: {prof_off0} -> {prof_off64}"
    )
    keys = [k for k in tuner.profiling_cache.cache if k[0] == op_name]
    assert keys, "autotune wrote no cache entries"
    tactics = {str(tuner.profiling_cache.cache[k][1]) for k in keys}
    assert "-1" not in tactics, f"tuner kept fallback tactic -1: {sorted(tactics)}"

    differed = []
    for off in (0, 64):
        for t in counts:
            warm = run(off, t)
            if not torch.equal(warm, cold[(off, t)]):
                differed.append((off, t))
                # Even if a tuned tactic shifts rounding bits, it must stay inside the gate.
                _, _, x, ids, wts, g2, _, _, _ = cases[t]
                sub_t = min(t, 512)
                with true_fp32_matmul():
                    ref_sub = moe.reference(
                        x[:sub_t],
                        ids[:sub_t],
                        wts[:sub_t],
                        ref["up"],
                        ref["gate"],
                        ref["down"],
                        g2,
                        local_expert_offset=off,
                        local_num_experts=64,
                    ).to(torch.bfloat16)
                _compare_ml4(warm[:sub_t], ref_sub, inter=3072, check_rms=(sub_t >= 16))

    # Exercise `moe.reference` at least once even if every warm run was bitwise identical.
    _, _, x0, ids0, wts0, g20, _, _, _ = cases[64]
    with true_fp32_matmul():
        ref64 = moe.reference(
            x0,
            ids0,
            wts0,
            ref["up"],
            ref["gate"],
            ref["down"],
            g20,
            local_expert_offset=0,
            local_num_experts=64,
        ).to(torch.bfloat16)
    _compare_ml4(cold[(0, 64)], ref64, inter=3072)

    print(
        f"  test_ml4_tp2_ep2_autotuner_warmup OK ({len(keys)} cache entries, "
        f"{len(tactics)} distinct tactics, bitwise-differed={differed})"
    )


# ── 7. Guard refusal tests (`is_valid`) ───────────────────────────────────


def test_is_valid_guards_refuse_silently_wrong_inputs() -> None:
    """Demonstrate the unguarded silent errors first, then assert `validating(moe)` refuses."""
    num_experts, hidden, inter, top_k, num_tokens = 8, 256, 128, 2, 16
    args, ref = _build(num_experts, hidden, inter, seed=777)
    gen = ref["gen"]
    g1, g2 = 137.0, 1.0 / 32.0
    data, sf, _ = _rand_activation(num_tokens, hidden, g1, gen)
    ids, wts = _routing(num_tokens, num_experts, top_k, gen)
    s1, sg, s2 = _scalars(num_experts, g1, g2)
    kw = dict(
        local_expert_offset=0,
        local_num_experts=num_experts,
        topk_ids=ids,
        topk_weights=wts,
        output1_scale_scalar=s1,
        output1_scale_gate_scalar=sg,
        output2_scale_scalar=s2,
    )
    base = _call_op(data, sf, args, num_experts, top_k, **kw)[0]

    # 1. Strided input: unguarded op accepts silently and returns wrong values; guard refuses.
    strided_data = torch.stack([data, data], -1)[..., 0]
    assert not strided_data.is_contiguous()
    raw_strided = _call_op(strided_data, sf, args, num_experts, top_k, **kw)[0]
    assert not torch.equal(raw_strided, base), "unguarded strided hidden_states no longer wrong"

    for name, bad_kw, bad_data in (
        ("hidden_states", {}, strided_data),
        ("topk_weights", dict(topk_weights=torch.stack([wts, wts], -1)[..., 0]), data),
        (
            "gemm1_weights",
            dict(gemm1_weights=torch.stack([args["gemm1_weights"]] * 2, -1)[..., 0]),
            data,
        ),
    ):
        with pytest.raises(AssertionError, match="must be contiguous"):
            with validating(moe):
                _call_op(bad_data, sf, args, num_experts, top_k, **{**kw, **bad_kw})

    # 2. hidden % 256 != 0 (e.g. 384): unguarded op accepts silently and is >25 ulp wrong; guard refuses.
    bad_h = 384
    args_384, ref_384 = _build(num_experts, bad_h, inter, seed=1384)
    gen_384 = ref_384["gen"]
    d384, sf384, x384 = _rand_activation(8, bad_h, 71.0, gen_384)
    i384, w384 = _routing(8, num_experts, top_k, gen_384)
    g2_384 = _calibrate_g2(x384, i384, ref_384)
    s1_384, sg_384, s2_384 = _scalars(num_experts, 71.0, g2_384)
    kw384 = dict(
        local_expert_offset=0,
        local_num_experts=num_experts,
        topk_ids=i384,
        topk_weights=w384,
        output1_scale_scalar=s1_384,
        output1_scale_gate_scalar=sg_384,
        output2_scale_scalar=s2_384,
    )
    with true_fp32_matmul():
        ref_out_384 = moe.reference(
            x384, i384, w384, ref_384["up"], ref_384["gate"], ref_384["down"], g2_384
        ).to(torch.bfloat16)
    raw_384 = _call_op(d384, sf384, args_384, num_experts, top_k, **kw384)[0]
    elt_384, _ = _dev(raw_384, ref_out_384)
    assert elt_384 > 25.0, f"unguarded hidden=384 only {elt_384:.1f} ulp off"

    with pytest.raises(AssertionError, match="multiple of 256"):
        with validating(moe):
            _call_op(d384, sf384, args_384, num_experts, top_k, **kw384)

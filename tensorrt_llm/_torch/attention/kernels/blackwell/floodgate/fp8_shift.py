# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Rescale FP8 indexer queries and head weights so that fp16 accumulation cannot overflow."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import gdc_launch_dependents, gdc_wait

# Largest |q| after rescaling: 128 * 0.875 * 448 (the largest e4m3 key) < 65504 (fp16 max).
FP16_SAFE_Q_MAX = 0.875
# Bound on every |q . k| (and every partial sum) after rescaling by the L2 norm: by Cauchy-Schwarz,
# |q . k| <= ||q|| * ||k|| <= ||q|| * sqrt(D) * 448, kept below 59000 (fp16 max 65504, minus slack).
FP16_SAFE_DOT = 59000.0


@triton.jit
def _clear_state(clear_ptr, tok, CLEAR: tl.constexpr, CLEAR_P2: tl.constexpr):
    words = tl.arange(0, CLEAR_P2)
    tl.store(clear_ptr + tok * CLEAR + words, tl.zeros([CLEAR_P2], tl.int32), mask=words < CLEAR)


@triton.jit
def _rescale_tokens_kernel(
    q_ptr,
    w_ptr,
    q_out_ptr,
    w_out_ptr,
    clear_ptr,
    unit_ptr,
    q_max,
    request_lens,
    ROWS_PER_REQUEST: tl.constexpr,
    TOPK: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    L2: tl.constexpr,
    CLEAR: tl.constexpr,
    CLEAR_P2: tl.constexpr,
    UNIT: tl.constexpr,
    PDL: tl.constexpr,
    PREFETCH_WEIGHTS: tl.constexpr,
):
    if PDL:
        # The next kernel may launch now; this one ends only after the kernel before it.
        gdc_launch_dependents()
    tok = tl.program_id(0).to(tl.int64)
    if ROWS_PER_REQUEST:
        # One program per query. Direct lists still need a clean state header.
        if tl.load(request_lens + tok // ROWS_PER_REQUEST) <= TOPK:
            if CLEAR > 0:
                _clear_state(clear_ptr, tok, CLEAR, CLEAR_P2)
            return
    heads = tl.arange(0, H)
    offs = (tok * H + heads)[:, None] * D + tl.arange(0, D)[None, :]
    if PREFETCH_WEIGHTS:
        # Keep the weight loads ahead of the query loads so they overlap the norm reduction.
        w = tl.load(w_ptr + tok * H + heads).to(tl.float32)
        tl.debug_barrier()
    x = tl.load(q_ptr + offs).to(tl.float32)
    if L2:
        mag = tl.maximum(tl.sqrt(tl.sum(x * x, axis=1)), 1e-30)
    else:
        mag = tl.maximum(tl.max(tl.abs(x), axis=1), 1e-30)
    shift = tl.maximum(tl.ceil(tl.log2(mag / q_max)), 0.0)
    tl.store(q_out_ptr + offs, (x * tl.exp2(-shift)[:, None]).to(tl.float8e4nv))
    if not PREFETCH_WEIGHTS:
        w = tl.load(w_ptr + tok * H + heads)
    factor = tl.exp2(shift)
    raw = w
    w = raw * factor
    w_abs_sum = tl.maximum(tl.sum(tl.abs(w), axis=0), 1e-30)
    # Leave room for the FP8 compensation and the reduction over heads.
    large = w_abs_sum > 8.507059173023462e37  # 2**126
    if large:
        w = raw * (factor * 2.3283064365386963e-10)  # 2**-32
        w_abs_sum = tl.sum(tl.abs(w), axis=0)
    unit = tl.exp2(-tl.ceil(tl.log2(w_abs_sum)))
    w_out = w * unit
    tl.store(w_out_ptr + tok * H + heads, w_out.to(w_out_ptr.dtype.element_ty))
    if UNIT:
        # Construct subnormal powers of two exactly, even with flush-to-zero enabled.
        exponent = 117 - tl.ceil(tl.log2(w_abs_sum)).to(tl.int32)
        tiny = (1 << tl.maximum(exponent, 0)).to(tl.float32, bitcast=True)
        tl.store(unit_ptr + tok, tl.where(large, tiny, unit))
    if PDL:
        # Wait for all attention reads before clearing the retired row states.
        gdc_wait()
    if CLEAR > 0:
        _clear_state(clear_ptr, tok, CLEAR, CLEAR_P2)


def rescale_fp8_tokens(
    q: torch.Tensor,
    weights: torch.Tensor,
    bound: str = "l2",
    w_dtype: torch.dtype = torch.float32,
    clear: torch.Tensor | None = None,
    pdl: bool = False,
    unit: torch.Tensor | None = None,
    request_lens: torch.Tensor | None = None,
    topk: int = 2048,
    destinations: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rescale e4m3 indexer queries ``[..., H, D]`` and their head weights ``[..., H]`` by powers
    of two for fp16 accumulation.

    Each (token, head) query row is scaled (rows already within the bound are unchanged) and its
    weight by the inverse, so that every q.k with an e4m3 key, and every partial sum of it, stays
    below the fp16 maximum: with ``bound="l2"`` its L2 norm is brought to at most
    59000 / (sqrt(D) * 448) (Cauchy-Schwarz with the largest possible key), with ``"amax"`` its
    largest magnitude to at most 0.875 (128 * 0.875 * 448 < 65504). The L2 bound shifts rows
    with outliers about 4 bits less, so fewer elements become subnormal. Each token's weights are
    then scaled by one power of two so that their absolute sum is in (0.5, 1], which keeps every partial sum
    of ``sum_h w[h] * relu(q[h] . k)`` below the same bound; a token's scores change by that
    power of two only, so their order is kept. Query values that leave the e4m3 normal range
    are rounded to subnormals (or zero), i.e. to multiples of 2^-9, which for queries quantized
    to the full FP8 range is comparable to the step of their original quantization.

    The weights are returned as ``w_dtype``. ``clear``, an optional contiguous int32
    ``[tokens, words]`` buffer, is zeroed in the same launch. ``unit``, an optional fp32
    ``[>= tokens]`` buffer, receives each token's power of two applied to its weights (its scores'
    unit: the factor between the rescaled and the original ``sum_h w[h] * relu(q[h] . k)``).

    With ``pdl`` the launch is a programmatic dependent of the kernel before it (whose inputs
    must be complete before that kernel's own dependency point: the queries and weights come
    from earlier kernels) and lets the next kernel launch at once; it still ends only after
    the kernel before it, so a dependent that waits for it also waits for that kernel.

    For a full-request scan, ``request_lens`` is the INT32 vector of final causal lengths.
    Queries in requests of at most topk keys leave both rescale outputs uninitialized.
    The state clear still covers all rows.
    """
    assert q.dtype == torch.float8_e4m3fn and q.is_contiguous()
    h, d = q.shape[-2], q.shape[-1]
    assert h & (h - 1) == 0 and d & (d - 1) == 0, "heads and head dim must be powers of two"
    n_tokens = q.numel() // (h * d)
    assert weights.numel() == n_tokens * h
    assert bound in ("l2", "amax")
    if bound == "amax" and d != 128:
        raise ValueError("amax rescaling requires a head dimension of 128")
    q_max = FP16_SAFE_DOT / (d**0.5 * 448.0) if bound == "l2" else FP16_SAFE_Q_MAX
    if destinations is None:
        q_out = torch.empty_like(q)
        w_out = torch.empty(weights.shape, dtype=w_dtype, device=weights.device)
    else:
        q_out, w_out = destinations
        for dst, src, dtype in ((q_out, q, q.dtype), (w_out, weights, w_dtype)):
            if (
                dst.shape != src.shape
                or dst.device != src.device
                or dst.dtype != dtype
                or not dst.is_contiguous()
            ):
                raise ValueError("Invalid rescale destination")
    rows_per_request = 0
    if request_lens is not None:
        assert not pdl and unit is None
        assert request_lens.dtype == torch.int32 and request_lens.device == q.device
        assert request_lens.ndim == 1 and request_lens.numel() > 0 and request_lens.is_contiguous()
        assert n_tokens % request_lens.numel() == 0
        rows_per_request = n_tokens // request_lens.numel()
    words = 0
    if clear is not None:
        assert clear.dtype == torch.int32 and clear.is_contiguous()
        assert clear.shape[0] == n_tokens
        words = clear.numel() // n_tokens
    if unit is not None:
        assert unit.dtype == torch.float32 and unit.is_contiguous() and unit.shape[0] >= n_tokens
    prefetch_weights = (
        h in (32, 64)
        and d == 128
        and bound == "l2"
        and words == 288  # Decode state header and 256 histogram bins.
        and unit is None
        and w_dtype == torch.float16
        and weights.dtype in (torch.float16, torch.bfloat16, torch.float32)
    )
    if not prefetch_weights:
        weights = weights.float()
    _rescale_tokens_kernel[(n_tokens,)](
        q,
        weights.contiguous(),
        q_out,
        w_out,
        clear if clear is not None else q_out,
        unit if unit is not None else q_out,
        q_max,
        request_lens,
        ROWS_PER_REQUEST=rows_per_request,
        TOPK=topk,
        H=h,
        D=d,
        L2=bound == "l2",
        CLEAR=words,
        CLEAR_P2=triton.next_power_of_2(max(words, 1)),
        UNIT=unit is not None,
        PDL=pdl,
        PREFETCH_WEIGHTS=prefetch_weights,
        # The weight reduction order affects rounding at power-of-two boundaries.
        num_warps=4,
        launch_pdl=pdl,
    )
    return q_out, w_out


__all__ = ["FP16_SAFE_DOT", "FP16_SAFE_Q_MAX", "rescale_fp8_tokens"]

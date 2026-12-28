# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Block verification for one-model speculative decoding.

Block verification (Sun et al., 2024, https://arxiv.org/abs/2403.10444) judges
the drafted block jointly. It is lossless, equals token-level rejection sampling
for one draft, and accepts at least as many tokens in expectation.

With 0-based draft positions ``j = 0..K-1``, drafts ``x_j ~ q_j``, target rows
``p_j`` (``p_K`` is the bonus row) and i.i.d. uniforms ``u_j``:

* capped running joint ratio ``w_j = min(1, w_{j-1} p_j(x_j) / q_j(x_j))``,
  ``w_{-1} = 1``;
* look-ahead residual mass ``r_j = sum_x max(w_j p_{j+1}(x) - q_{j+1}(x), 0)``
  for ``j < K - 1``;
* acceptance thresholds ``h_j = r_j / (r_j + 1 - w_j)`` (1 when the denominator
  is 0) for ``j < K - 1``, and ``h_{K-1} = w_{K-1}``;
* accepted length ``L``: the largest ``j + 1`` with ``u_j <= h_j``, else 0.
  Every position is tested; a failed position does not stop the scan;
* emitted token: ``y ~ max(w_{L-1} p_L - q_L, 0)`` renormalized when ``L < K``,
  the bonus ``y ~ p_K`` when ``L = K``.

This is Algorithm 2 of Sun et al. (2024).

Everything here is tensor arithmetic on static shapes with no host
synchronization, so it can run inside a captured CUDA graph.

Fused form. On CUDA inputs it takes (float32 probabilities, at most 31 drafts),
:func:`counter_uniforms` and :func:`block_verify` replace their long chains of
small kernels (the uniform hash, the running ratio, the thresholds, the
acceptance test and the output assembly) with five Triton launches, and return
the same tensors bit for bit. Every operation that rounds stays the PyTorch
operation of the eager form on the same shapes: ``log``, ``exp``, the
look-ahead residual rows and their sums, the emitted row and the sampler. The
Triton kernels only move, compare and select values, do integer work, add or
subtract logarithms (never a subnormal operand or result), and divide in
float64 before rounding once to float32 (the correctly rounded float32
quotient). A GPU that flushed float32 subnormals to zero could change a
threshold below ``2**-100`` only, which no uniform from
:func:`counter_uniforms` (at least ``2**-33``) or ``torch.rand`` reaches. Any
other input runs the eager form.
"""

from collections.abc import Callable

import torch
import triton
import triton.language as tl

_MASK32 = 0xFFFFFFFF
# Salt that keeps these draws apart from any other hash of the same
# (seed, offset); the value is MurmurHash2's multiplier.
_UNIFORM_DOMAIN = 0x5BD1E995
# Whether CUDA inputs the fused form takes run it (see the module docstring).
_FUSED = True


def _mul_u32(values: torch.Tensor, constant: int) -> torch.Tensor:
    """``(values * constant) mod 2**32`` for int64 tensors holding uint32 values.

    The 32-bit constant is split into 16-bit halves so no intermediate product
    leaves the int64 range.
    """
    low = values * (constant & 0xFFFF)
    high = ((values * (constant >> 16)) & 0xFFFF) << 16
    return (low + high) & _MASK32


def _mix_u32(values: torch.Tensor) -> torch.Tensor:
    """A full-avalanche 32-bit integer finalizer (lowbias32)."""
    values = values ^ (values >> 16)
    values = _mul_u32(values, 0x7FEB352D)
    values = values ^ (values >> 15)
    values = _mul_u32(values, 0x846CA68B)
    return values ^ (values >> 16)


def counter_uniforms(seed: torch.Tensor, offset: torch.Tensor, num_draws: int) -> torch.Tensor:
    """Counter-based uniforms in (0, 1), identical on every rank and replay.

    Draw ``d`` of row ``r`` hashes ``(seed[r], offset[r], d)``.

    Args:
        seed: ``[rows]`` integer seeds.
        offset: ``[rows]`` integer offsets.
        num_draws: values per row.
    Returns:
        ``[rows, num_draws]`` float64, with 32 random bits per value.
    """
    if _FUSED and _fused_uniforms_takes(seed, offset, num_draws):
        with torch.cuda.device(seed.device):
            return _counter_uniforms_fused(seed, offset, num_draws)
    seed = seed.to(torch.int64).unsqueeze(-1)
    offset = offset.to(torch.int64).unsqueeze(-1)
    draws = torch.arange(num_draws, dtype=torch.int64, device=seed.device)
    key = _mix_u32((seed & _MASK32) ^ _UNIFORM_DOMAIN)
    key = _mix_u32(key ^ ((seed >> 32) & _MASK32))
    key = _mix_u32(key ^ (offset & _MASK32))
    key = _mix_u32(key ^ ((offset >> 32) & _MASK32))
    bits = _mix_u32(_mix_u32(key ^ draws))
    return (bits.to(torch.float64) + 0.5) * 2.0**-32


def sample_from_weights(weights: torch.Tensor, uniforms: torch.Tensor) -> torch.Tensor:
    """Inverse-CDF draw from each row of ``[rows, vocab]`` nonnegative weights.

    Takes ``[rows]`` uniforms; returns int64 indices (meaningless for an all-zero row).
    """
    cdf = weights.to(torch.float64).cumsum(-1)
    threshold = uniforms.to(torch.float64).unsqueeze(-1) * cdf[:, -1:]
    index = torch.searchsorted(cdf, threshold, right=True).squeeze(-1)
    return index.clamp_(max=weights.shape[-1] - 1)


def _is_distribution(probs: torch.Tensor, keepdim: bool = False) -> torch.Tensor:
    """Per row of ``[..., V]`` probabilities: every entry in [0, 1] (NaN fails)."""
    low, high = torch.aminmax(probs, dim=-1, keepdim=keepdim)
    return (low >= 0) & (high <= 1)


def _lookahead_mass(
    target_probs: torch.Tensor, draft_probs: torch.Tensor, w: torch.Tensor, j: int
) -> torch.Tensor:
    """``r_j`` of the module docstring as ``[B]`` float32, in one ``[B, V]`` pass."""
    residual = target_probs[:, j + 1].float() * w[:, j : j + 1]
    return residual.sub_(draft_probs[:, j + 1].float()).clamp_min_(0.0).sum(-1)


def block_acceptance_thresholds(
    draft_tokens: torch.Tensor, draft_probs: torch.Tensor, target_probs: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """The running capped joint ratios and the acceptance thresholds.

    Args:
        draft_tokens: ``[B, K]`` draft token ids.
        draft_probs: ``[B, K, V]`` distributions the drafts were drawn from.
        target_probs: ``[B, K + 1, V]`` target distributions (the request's
            sampling filters applied).
    Returns:
        ``log_w`` and ``h``, both ``[B, K]`` float32: ``log_w[:, j] = log w_j``
        and ``h[:, j] = h_j`` in the notation of the module docstring.
    """
    num_drafts = draft_tokens.shape[1]
    vocab_size = target_probs.shape[-1]
    tokens = draft_tokens.long().clamp(0, vocab_size - 1).unsqueeze(-1)
    p_x = target_probs[:, :num_drafts].gather(-1, tokens).squeeze(-1).float()
    q_x = draft_probs.gather(-1, tokens).squeeze(-1).float()
    # A draft its own proposal gives no mass to was not drawn from it; such a
    # draft (and a non-finite ratio) must never be accepted.
    log_ratio = torch.where(q_x > 0, p_x.log() - q_x.log(), torch.full_like(q_x, float("-inf")))
    log_ratio = torch.nan_to_num(log_ratio, nan=float("-inf"))

    log_w = torch.empty_like(log_ratio)
    running = torch.zeros_like(log_ratio[:, 0])
    for j in range(num_drafts):
        running = torch.clamp(running + log_ratio[:, j], max=0.0)
        log_w[:, j] = running
    w = log_w.exp()

    # h_{K-1} = w_{K-1}. The look-ahead thresholds of positions 0..K-2 take
    # one [B, V] pass each, so the scratch never spans the whole block. A
    # look-ahead row that is not a distribution (e.g. a slot the draft sampler
    # never wrote) gives a threshold of 0: with it, w_j = 0 would no longer
    # imply h_j = 0, and a draft the target rules out could be accepted.
    h = w.clone()
    for j in range(num_drafts - 1):
        q_next = draft_probs[:, j + 1]
        mass = _lookahead_mass(target_probs, draft_probs, w, j)
        denom = mass + 1.0 - w[:, j]
        valid = _is_distribution(q_next)
        h[:, j] = torch.where(
            valid & (denom > 0), mass / denom, (valid & (denom == 0)).to(mass.dtype)
        )
    return log_w, h


def _emitted_weights(
    target_probs: torch.Tensor,
    draft_probs: torch.Tensor,
    num_drafts: int,
    accepted_len: torch.Tensor,
    w_prev: torch.Tensor,
) -> torch.Tensor:
    """The ``[B, V]`` weights of the emitted token, given ``L`` and ``w_{L-1}`` (``[B, 1]``)."""
    vocab_size = target_probs.shape[-1]
    row = accepted_len.view(-1, 1, 1)
    p_row = target_probs.gather(1, row.expand(-1, 1, vocab_size)).squeeze(1).float()
    q_row = (
        draft_probs.gather(1, row.clamp(max=num_drafts - 1).expand(-1, 1, vocab_size))
        .squeeze(1)
        .float()
    )
    is_bonus = (accepted_len == num_drafts).unsqueeze(-1)
    residual = torch.where(is_bonus, p_row, (w_prev * p_row - q_row).clamp_min(0.0))
    # The residual is empty only with probability zero; fall back to the
    # target row so rounding can never leave nothing to draw from. A proposal
    # row that is not a distribution falls back too: its residual could put
    # mass on tokens the target rules out.
    usable = is_bonus | (
        _is_distribution(q_row, keepdim=True) & (residual.sum(-1, keepdim=True) > 0)
    )
    return torch.where(usable, residual, p_row)


def _draw_emitted(
    weights: torch.Tensor,
    resample_uniforms: torch.Tensor | None,
    sample_emitted: Callable[[torch.Tensor], torch.Tensor] | None,
) -> torch.Tensor:
    """The emitted token ids ``[B]`` (int64) drawn from ``[B, V]`` weights."""
    if sample_emitted is not None:
        return sample_emitted(weights).long().clamp(0, weights.shape[-1] - 1)
    return sample_from_weights(weights, resample_uniforms)


def block_verify(
    draft_tokens: torch.Tensor,
    draft_probs: torch.Tensor,
    target_probs: torch.Tensor,
    uniforms: torch.Tensor,
    resample_uniforms: torch.Tensor | None = None,
    sample_emitted: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Verify a batch of drafted blocks with block verification.

    Args:
        draft_tokens: ``[B, K]`` draft token ids.
        draft_probs: ``[B, K, V]`` distributions the drafts were drawn from.
        target_probs: ``[B, K + 1, V]`` target distributions (the request's
            sampling filters applied); row ``K`` is the bonus row.
        uniforms: ``[B, K]`` acceptance uniforms in (0, 1).
        resample_uniforms: ``[B]`` uniforms in (0, 1) for the emitted token,
            drawn by inverse CDF (:func:`sample_from_weights`).
        sample_emitted: alternatively, ``([B, V] nonnegative weights) -> [B]``
            ids: draws the emitted token from the normalized weights (e.g. a
            seeded sampler kernel). Exactly one of the two is given.
    Returns:
        ``accepted_tokens`` ``[B, K + 1]`` int32 -- the ``L`` accepted drafts,
        the emitted token, then ``-1`` -- and ``num_accepted_tokens`` ``[B]``
        int32 ``= L + 1``, the layout of the token-level kernel.
    """
    assert (resample_uniforms is None) != (sample_emitted is None), (
        "block_verify takes exactly one of resample_uniforms and sample_emitted"
    )
    if _FUSED and _fused_block_verify_takes(draft_tokens, draft_probs, target_probs, uniforms):
        with torch.cuda.device(draft_tokens.device):
            return _block_verify_fused(
                draft_tokens, draft_probs, target_probs, uniforms, resample_uniforms, sample_emitted
            )
    num_drafts = draft_tokens.shape[1]
    log_w, h = block_acceptance_thresholds(draft_tokens, draft_probs, target_probs)

    positions = torch.arange(1, num_drafts + 1, dtype=torch.int64, device=draft_tokens.device)
    passed = uniforms.to(torch.float64) <= h.to(torch.float64)
    accepted_len = (positions * passed).amax(-1)

    # w_{L-1}, with w_{-1} = 1.
    log_w_prev = torch.cat([torch.zeros_like(log_w[:, :1]), log_w], dim=1).gather(
        1, accepted_len.view(-1, 1)
    )
    residual = _emitted_weights(
        target_probs, draft_probs, num_drafts, accepted_len, log_w_prev.exp()
    )
    emitted = _draw_emitted(residual, resample_uniforms, sample_emitted)

    slots = torch.arange(num_drafts + 1, dtype=torch.int64, device=draft_tokens.device)
    drafts = torch.cat([draft_tokens.long(), torch.zeros_like(draft_tokens[:, :1]).long()], dim=1)
    accepted_tokens = torch.where(
        slots < accepted_len.unsqueeze(-1), drafts, torch.full_like(drafts, -1)
    )
    accepted_tokens = torch.where(
        slots == accepted_len.unsqueeze(-1), emitted.unsqueeze(-1), accepted_tokens
    )
    return accepted_tokens.to(torch.int32), (accepted_len + 1).to(torch.int32)


# Fused form (see the module docstring).

_TOKEN_DTYPES = (torch.int32, torch.int64)
_MAX_FUSED_DRAFTS = 31
_MAX_FUSED_DRAWS = 64


def _fused_uniforms_takes(seed: torch.Tensor, offset: torch.Tensor, num_draws: int) -> bool:
    return (
        seed.is_cuda
        and seed.dim() == 1
        and offset.dim() == 1
        and seed.shape == offset.shape
        and offset.device == seed.device
        and seed.dtype in _TOKEN_DTYPES
        and offset.dtype in _TOKEN_DTYPES
        and seed.numel() > 0
        and 0 < num_draws <= _MAX_FUSED_DRAWS
    )


def _fused_block_verify_takes(
    draft_tokens: torch.Tensor,
    draft_probs: torch.Tensor,
    target_probs: torch.Tensor,
    uniforms: torch.Tensor,
) -> bool:
    if not draft_tokens.is_cuda or draft_tokens.dim() != 2 or target_probs.dim() != 3:
        return False
    batch, num_drafts = draft_tokens.shape
    vocab_size = target_probs.shape[-1]
    return (
        batch > 0
        and 0 < num_drafts <= _MAX_FUSED_DRAFTS
        and vocab_size > 0
        and draft_tokens.dtype in _TOKEN_DTYPES
        and tuple(target_probs.shape) == (batch, num_drafts + 1, vocab_size)
        and tuple(draft_probs.shape) == (batch, num_drafts, vocab_size)
        and target_probs.dtype == torch.float32
        and draft_probs.dtype == torch.float32
        and tuple(uniforms.shape) == (batch, num_drafts)
        and uniforms.dtype in (torch.float32, torch.float64)
        and all(t.device == draft_tokens.device for t in (draft_probs, target_probs, uniforms))
        # Triton compiles one variant per pointer alignment; probabilities are
        # too large to copy, so unaligned ones run the eager form.
        and target_probs.data_ptr() % 16 == 0
        and draft_probs.data_ptr() % 16 == 0
    )


def _dense_aligned(t: torch.Tensor) -> torch.Tensor:
    """``t`` if it is contiguous and 16-byte aligned, else a contiguous copy.

    Triton compiles one kernel variant per pointer alignment, so a slice at an
    odd offset (``request_seeds[start:end]``) would compile a second variant,
    possibly for the first time inside a CUDA graph capture. Used for the small
    per-row inputs only.
    """
    if t.is_contiguous() and t.data_ptr() % 16 == 0:
        return t
    return t.clone(memory_format=torch.contiguous_format)


def _next_pow2(n: int) -> int:
    return 1 << max(0, (n - 1).bit_length())


@triton.jit
def _bv_low32(x):
    # x mod 2**32 for int64 x (the ``x & 0xFFFFFFFF`` of the eager form).
    return x - ((x >> 32) << 32)


@triton.jit
def _bv_mul_u32(values, c_low, c_high):
    # (values * (c_high * 2**16 + c_low)) mod 2**32 for 0 <= values < 2**32, as _mul_u32.
    low = values * c_low
    high = ((values * c_high) & 0xFFFF) << 16
    return _bv_low32(low + high)


@triton.jit
def _bv_mix_u32(values):
    values = values ^ (values >> 16)
    values = _bv_mul_u32(values, 0x352D, 0x7FEB)
    values = values ^ (values >> 15)
    values = _bv_mul_u32(values, 0xA68B, 0x846C)
    return values ^ (values >> 16)


@triton.jit
def _bv_uniforms_kernel(
    seed_ptr,
    offset_ptr,
    out_ptr,
    num_draws,
    DOMAIN: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # One row of counter_uniforms.
    row = tl.program_id(0)
    seed = tl.load(seed_ptr + row).to(tl.int64)
    offset = tl.load(offset_ptr + row).to(tl.int64)
    key = _bv_mix_u32(_bv_low32(seed) ^ DOMAIN)
    key = _bv_mix_u32(key ^ _bv_low32(seed >> 32))
    key = _bv_mix_u32(key ^ _bv_low32(offset))
    key = _bv_mix_u32(key ^ _bv_low32(offset >> 32))
    draws = tl.arange(0, BLOCK).to(tl.int64)
    bits = _bv_mix_u32(_bv_mix_u32(key ^ draws))
    # bits < 2**32: the conversion to float64, + 0.5 and the power-of-two scale are exact.
    values = (bits.to(tl.float64) + 0.5) * 2.3283064365386963e-10
    tl.store(out_ptr + row.to(tl.int64) * num_draws + draws, values, mask=draws < num_draws)


@triton.jit
def _bv_gather_kernel(
    tokens_ptr,
    stride_tok_b,
    stride_tok_k,
    target_ptr,
    stride_t_b,
    stride_t_k,
    stride_t_v,
    draft_ptr,
    stride_d_b,
    stride_d_k,
    stride_d_v,
    pq_ptr,
    vocab_size,
    K: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # pq[b, 0, j] = p_j(x_j) and pq[b, 1, j] = q_j(x_j) (copies), x_j clamped to the vocabulary.
    b = tl.program_id(0).to(tl.int64)
    j = tl.arange(0, BLOCK_K)
    in_k = j < K
    tok = tl.load(tokens_ptr + b * stride_tok_b + j * stride_tok_k, mask=in_k, other=0)
    tok = tl.minimum(tl.maximum(tok.to(tl.int64), 0), vocab_size - 1)
    p = tl.load(
        target_ptr + b * stride_t_b + j * stride_t_k + tok * stride_t_v, mask=in_k, other=0.0
    )
    q = tl.load(
        draft_ptr + b * stride_d_b + j * stride_d_k + tok * stride_d_v, mask=in_k, other=0.0
    )
    tl.store(pq_ptr + b * (2 * K) + j, p, mask=in_k)
    tl.store(pq_ptr + b * (2 * K) + K + j, q, mask=in_k)


@triton.jit
def _bv_log_weights_kernel(pq_ptr, log_pq_ptr, log_w_ptr, K: tl.constexpr):
    # The eager log ratio (where, nan_to_num) and its running clamp at 0, one row per program.
    # Every sum adds logarithms of float32 values, which are 0 or at least 2**-24 in
    # magnitude, so no operand or result is subnormal.
    b = tl.program_id(0).to(tl.int64)
    running = 0.0
    for j in tl.static_range(K):
        q = tl.load(pq_ptr + b * (2 * K) + K + j)
        log_p = tl.load(log_pq_ptr + b * (2 * K) + j)
        log_q = tl.load(log_pq_ptr + b * (2 * K) + K + j)
        # q > 0 on the bit pattern: true for positive subnormals, false for -0.0 and NaN.
        q_bits = q.to(tl.int32, bitcast=True)
        q_positive = (q_bits > 0) & (q_bits <= 0x7F800000)
        ratio = tl.where(q_positive, log_p - log_q, float("-inf"))
        # nan_to_num(nan=-inf): NaN -> -inf, an infinite ratio -> the float32 extreme.
        mapped = tl.where(
            ratio == float("inf"),
            3.4028234663852886e38,
            tl.where(ratio == float("-inf"), -3.4028234663852886e38, ratio),
        )
        ratio = tl.where(ratio != ratio, float("-inf"), mapped)
        total = running + ratio
        running = tl.where(total != total, total, tl.where(total < 0.0, total, 0.0))
        tl.store(log_w_ptr + b * K + j, running)


@triton.jit
def _bv_decide_kernel(
    uniforms_ptr,
    stride_u_b,
    stride_u_k,
    w_ptr,
    mass_ptr,
    valid_ptr,
    accepted_len_ptr,
    w_prev_ptr,
    K: tl.constexpr,
):
    # The thresholds h_j, the tests u_j <= h_j in float64, L and w_{L-1} (w_{-1} = 1).
    b = tl.program_id(0).to(tl.int64)
    accepted_len = b * 0
    for j in tl.static_range(K):
        u = tl.load(uniforms_ptr + b * stride_u_b + j * stride_u_k).to(tl.float64)
        w_j = tl.load(w_ptr + b * K + j)
        if j < K - 1:
            mass = tl.load(mass_ptr + b * (K - 1) + j)
            valid = tl.load(valid_ptr + b * (K - 1) + j) != 0
            denom = (mass + 1.0) - w_j
            quotient = (mass.to(tl.float64) / denom.to(tl.float64)).to(tl.float32)
            h = tl.where(
                valid & (denom > 0.0),
                quotient,
                tl.where(valid & (denom == 0.0), 1.0, 0.0),
            )
        else:
            h = w_j
        accepted_len = tl.where(u <= h.to(tl.float64), j + 1, accepted_len)
    prev = tl.load(w_ptr + b * K + tl.maximum(accepted_len - 1, 0))
    tl.store(accepted_len_ptr + b, accepted_len)
    tl.store(w_prev_ptr + b, tl.where(accepted_len == 0, 1.0, prev))


@triton.jit
def _bv_assemble_kernel(
    tokens_ptr,
    stride_tok_b,
    stride_tok_k,
    emitted_ptr,
    accepted_len_ptr,
    out_tokens_ptr,
    out_counts_ptr,
    K: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # [L accepted drafts, the emitted token, -1, ...] and L + 1, as int32.
    b = tl.program_id(0).to(tl.int64)
    slots = tl.arange(0, BLOCK_K)
    accepted_len = tl.load(accepted_len_ptr + b)
    emitted = tl.load(emitted_ptr + b).to(tl.int64)
    drafts = tl.load(
        tokens_ptr + b * stride_tok_b + slots * stride_tok_k, mask=slots < K, other=0
    ).to(tl.int64)
    out = tl.where(slots < accepted_len, drafts, -1)
    out = tl.where(slots == accepted_len, emitted, out)
    tl.store(out_tokens_ptr + b * (K + 1) + slots, out.to(tl.int32), mask=slots < K + 1)
    tl.store(out_counts_ptr + b, (accepted_len + 1).to(tl.int32))


def _counter_uniforms_fused(
    seed: torch.Tensor, offset: torch.Tensor, num_draws: int
) -> torch.Tensor:
    rows = seed.shape[0]
    seed = _dense_aligned(seed)
    offset = _dense_aligned(offset)
    out = torch.empty((rows, num_draws), dtype=torch.float64, device=seed.device)
    _bv_uniforms_kernel[(rows,)](
        seed,
        offset,
        out,
        num_draws,
        DOMAIN=_UNIFORM_DOMAIN,
        BLOCK=_next_pow2(num_draws),
        num_warps=1,
    )
    return out


def _block_verify_fused(
    draft_tokens: torch.Tensor,
    draft_probs: torch.Tensor,
    target_probs: torch.Tensor,
    uniforms: torch.Tensor,
    resample_uniforms: torch.Tensor | None,
    sample_emitted: Callable[[torch.Tensor], torch.Tensor] | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    batch, num_drafts = draft_tokens.shape
    vocab_size = target_probs.shape[-1]
    device = draft_tokens.device
    draft_tokens = _dense_aligned(draft_tokens)
    uniforms = _dense_aligned(uniforms)
    block_k = _next_pow2(num_drafts + 1)

    pq = torch.empty((batch, 2, num_drafts), dtype=torch.float32, device=device)
    _bv_gather_kernel[(batch,)](
        draft_tokens,
        draft_tokens.stride(0),
        draft_tokens.stride(1),
        target_probs,
        target_probs.stride(0),
        target_probs.stride(1),
        target_probs.stride(2),
        draft_probs,
        draft_probs.stride(0),
        draft_probs.stride(1),
        draft_probs.stride(2),
        pq,
        vocab_size,
        K=num_drafts,
        BLOCK_K=block_k,
        num_warps=1,
    )
    log_pq = pq.log()
    log_w = torch.empty((batch, num_drafts), dtype=torch.float32, device=device)
    _bv_log_weights_kernel[(batch,)](pq, log_pq, log_w, K=num_drafts, num_warps=1)
    w = log_w.exp()

    if num_drafts > 1:
        # The eager form's own [B, V] passes; min and max do not round, so the
        # distribution checks of all look-ahead rows can share one pass.
        mass = torch.stack(
            [_lookahead_mass(target_probs, draft_probs, w, j) for j in range(num_drafts - 1)],
            dim=1,
        )
        valid = _is_distribution(draft_probs[:, 1:]).view(torch.uint8)
    else:
        mass = valid = w  # not read: there is no look-ahead position
    accepted_len = torch.empty((batch,), dtype=torch.int64, device=device)
    w_prev = torch.empty((batch,), dtype=torch.float32, device=device)
    _bv_decide_kernel[(batch,)](
        uniforms,
        uniforms.stride(0),
        uniforms.stride(1),
        w,
        mass,
        valid,
        accepted_len,
        w_prev,
        K=num_drafts,
        num_warps=1,
    )

    weights = _emitted_weights(
        target_probs, draft_probs, num_drafts, accepted_len, w_prev.view(-1, 1)
    )
    emitted = _dense_aligned(_draw_emitted(weights, resample_uniforms, sample_emitted).view(-1))

    accepted_tokens = torch.empty((batch, num_drafts + 1), dtype=torch.int32, device=device)
    counts = torch.empty((batch,), dtype=torch.int32, device=device)
    _bv_assemble_kernel[(batch,)](
        draft_tokens,
        draft_tokens.stride(0),
        draft_tokens.stride(1),
        emitted,
        accepted_len,
        accepted_tokens,
        counts,
        K=num_drafts,
        BLOCK_K=block_k,
        num_warps=1,
    )
    return accepted_tokens, counts

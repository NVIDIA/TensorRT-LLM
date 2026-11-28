# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Triton FLA prefill kernels against reference formulas, at shapes with partial
tail rows and columns.

The vendored Triton gated delta rule is the GDN prefill wherever FlashInfer has no
GDN prefill kernel for the GPU (`is_flashinfer_gdn_prefill_supported_arch` in
`tensorrt_llm/_utils.py`), and the PPLX decider calls it on every GPU. Packed
lengths are unaligned to the 16/64-token chunks, K (80 or 200) and V (48) leave a
partial tile under every block size autotune can pick, and there are fewer key
heads than value heads. `chunk_local_cumsum` and `solve_tril` are also checked
directly, in the variants and block sizes the gated delta rule does not reach.
"""

import pytest
import torch

from tensorrt_llm._torch.modules.fla.chunk import chunk_gated_delta_rule
from tensorrt_llm._torch.modules.fla.cumsum import chunk_local_cumsum
from tensorrt_llm._torch.modules.fla.l2norm import l2norm_fwd
from tensorrt_llm._torch.modules.fla.solve_tril import solve_tril

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8,
    reason="BF16 Triton kernels require CUDA compute capability >= 8.0",
)

SEQLENS = (1, 17, 63, 65, 130)
NUM_K_HEADS, NUM_V_HEADS, HEAD_V_DIM = 2, 4, 48
#: K=200 also runs chunk_delta_h's third and fourth 64-wide K blocks.
HEAD_K_DIMS = (80, 200)
NUM_SLOTS = 8
#: One pool slot per sequence, out of order; slots 2, 4 and 5 stay untouched.
SLOTS = (6, 0, 3, 7, 1)
#: The band of tests/unittest/_torch/modeling_v2/models/qwen4_exp/ops/ssm/
#: test_modeling_v2_flashinfer_chunk_gated_delta_rule.py, sized for WY operands
#: rounded to bf16. fp16 inputs round them to fp16, which is finer, and are held to
#: the same band.
RTOL, ATOL_OUTPUT, ATOL_STATE = 1.6e-2, 2e-3, 2e-2


def _gdn_operands(dtype: torch.dtype, head_k_dim: int, seqlens=SEQLENS, slots=SLOTS):
    """Operands in the domain the GDN prefill path produces (unit-norm
    q/k, negative log gates, sigmoid beta), drawn on the CPU and then moved."""
    gen = torch.Generator().manual_seed(2026)
    total = sum(seqlens)

    def unit(*shape):
        x = torch.randn(*shape, generator=gen)
        return x / torch.sqrt(x.pow(2).sum(-1, keepdim=True) + 1e-6)

    q = unit(1, total, NUM_K_HEADS, head_k_dim).to(dtype)
    k = unit(1, total, NUM_K_HEADS, head_k_dim).to(dtype)
    v = torch.randn(1, total, NUM_V_HEADS, HEAD_V_DIM, generator=gen).to(dtype)
    g = -torch.nn.functional.softplus(torch.randn(1, total, NUM_V_HEADS, generator=gen) - 3)
    beta = torch.randn(1, total, NUM_V_HEADS, generator=gen).sigmoid()
    pool = torch.randn(NUM_SLOTS, NUM_V_HEADS, HEAD_V_DIM, head_k_dim, generator=gen) * 0.1
    cu_seqlens = torch.tensor([0, *torch.tensor(seqlens).cumsum(0).tolist()], dtype=torch.long)
    indices = torch.tensor(slots, dtype=torch.int32)
    return [t.cuda() for t in (q, k, v, g, beta, pool, cu_seqlens, indices)]


def _fp64_reference(q, k, v, g, beta, pool, indices, cu_seqlens):
    """`(o, pool as the call leaves it)` from the token-at-a-time recurrence in
    fp64, rounded once: `o` to `q.dtype`, the states to the pool's dtype."""
    dt = torch.float64
    repeats = v.shape[2] // q.shape[2]
    scale = q.shape[-1] ** -0.5
    out = torch.zeros(v.shape, dtype=dt, device=q.device)
    ref_pool = pool.clone()
    bounds = cu_seqlens.tolist()
    for n, slot in enumerate(indices.tolist()):
        state = pool[slot].to(dt)
        for t in range(bounds[n], bounds[n + 1]):
            q_t = q[0, t].to(dt).repeat_interleave(repeats, dim=0) * scale
            k_t = k[0, t].to(dt).repeat_interleave(repeats, dim=0)
            state = state * g[0, t].to(dt).exp()[:, None, None]
            u = (v[0, t].to(dt) - (state * k_t[:, None, :]).sum(-1)) * beta[0, t].to(dt)[:, None]
            state = state + u[:, :, None] * k_t[:, None, :]
            out[0, t] = (state * q_t[:, None, :]).sum(-1)
        ref_pool[slot] = state.to(pool.dtype)
    return out.to(q.dtype), ref_pool


@pytest.mark.parametrize("head_k_dim", HEAD_K_DIMS)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@torch.inference_mode()
def test_chunk_gated_delta_rule_matches_fp64_reference(dtype: torch.dtype, head_k_dim: int) -> None:
    """Packed varlen calls against the fp64 recurrence, in the three forms the
    model code uses: dense states in and out (the GDN in-forward snapshot split),
    no states (the PPLX decider), and an indexed pool updated in place (the GDN
    mixer's prefill)."""
    q, k, v, g, beta, pool, cu_seqlens, indices = _gdn_operands(dtype, head_k_dim)
    ref_o, ref_pool = _fp64_reference(q, k, v, g, beta, pool, indices, cu_seqlens)
    pool_before = pool.clone()
    # Every token and head has an output above atol, so a zeroed row cannot pass.
    assert ref_o.float().abs().amax(-1).min() > 2 * ATOL_OUTPUT

    o, final = chunk_gated_delta_rule(
        q,
        k,
        v,
        g,
        beta,
        initial_state=pool.index_select(0, indices),
        output_final_state=True,
        cu_seqlens=cu_seqlens,
    )
    torch.testing.assert_close(o.float(), ref_o.float(), rtol=RTOL, atol=ATOL_OUTPUT)
    torch.testing.assert_close(
        final.to(pool.dtype), ref_pool.index_select(0, indices), rtol=RTOL, atol=ATOL_STATE
    )

    ref_o_zero, _ = _fp64_reference(q, k, v, g, beta, torch.zeros_like(pool), indices, cu_seqlens)
    o, final = chunk_gated_delta_rule(q, k, v, g, beta, cu_seqlens=cu_seqlens)
    assert final is None
    torch.testing.assert_close(o.float(), ref_o_zero.float(), rtol=RTOL, atol=ATOL_OUTPUT)

    o, _ = chunk_gated_delta_rule(
        q,
        k,
        v,
        g,
        beta,
        initial_state=pool,
        initial_state_indices=indices,
        inplace_indexed_state_update=True,
        cu_seqlens=cu_seqlens,
    )
    torch.testing.assert_close(o.float(), ref_o.float(), rtol=RTOL, atol=ATOL_OUTPUT)
    torch.testing.assert_close(pool, ref_pool, rtol=RTOL, atol=ATOL_STATE)
    untouched = [s for s in range(NUM_SLOTS) if s not in SLOTS]
    assert torch.equal(pool[untouched], pool_before[untouched])


@torch.inference_mode()
def test_chunk_gated_delta_rule_equal_length_batch() -> None:
    """Two 130-token sequences as a [2, 130] batch without `cu_seqlens`, which
    runs every kernel's equal-length branch, against the fp64 recurrence over the
    same tokens packed."""
    seqlens = (130, 130)
    q, k, v, g, beta, pool, cu_seqlens, indices = _gdn_operands(
        torch.bfloat16, HEAD_K_DIMS[0], seqlens, SLOTS[:2]
    )
    ref_o, ref_pool = _fp64_reference(q, k, v, g, beta, pool, indices, cu_seqlens)

    def batch(x):
        return x.view(len(seqlens), seqlens[0], *x.shape[2:])

    o, final = chunk_gated_delta_rule(
        batch(q),
        batch(k),
        batch(v),
        batch(g),
        batch(beta),
        initial_state=pool.index_select(0, indices),
        output_final_state=True,
    )
    torch.testing.assert_close(
        o.reshape(ref_o.shape).float(), ref_o.float(), rtol=RTOL, atol=ATOL_OUTPUT
    )
    torch.testing.assert_close(
        final.to(pool.dtype), ref_pool.index_select(0, indices), rtol=RTOL, atol=ATOL_STATE
    )


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("layout", ["varlen", "batch", "head_first"])
@pytest.mark.parametrize("width", [None, 40])
@torch.inference_mode()
def test_chunk_local_cumsum_matches_torch(width, layout: str, reverse: bool) -> None:
    """64-token chunk sums against fp64 `cumsum`. `width=None` ([.., T, H]) runs
    the scalar kernel and `width=40` ([.., T, H, 40], not a multiple of its 16/32/64
    column blocks) the vector kernel; `varlen` packs SEQLENS, `batch` and
    `head_first` are a [2, 130] batch. `reverse` also passes a scale."""
    chunk, num_heads = 64, 3
    lens = SEQLENS if layout == "varlen" else (130, 130)
    tail = () if width is None else (width,)
    x = torch.randn(sum(lens), num_heads, *tail, generator=torch.Generator().manual_seed(64))
    scale = 0.5 if reverse else None

    ref = torch.empty_like(x, dtype=torch.float64)
    bounds = [0, *torch.tensor(lens).cumsum(0).tolist()]
    for bos, eos in zip(bounds[:-1], bounds[1:]):
        for start in range(bos, eos, chunk):
            seg = x[start : min(start + chunk, eos)].double()
            ref[start : start + len(seg)] = (
                seg.flip(0).cumsum(0).flip(0) if reverse else seg.cumsum(0)
            ) * (scale or 1.0)

    cu_seqlens = None
    if layout == "varlen":
        g, cu_seqlens = x[None], torch.tensor(bounds, dtype=torch.long).cuda()
    else:
        g = x.view(len(lens), lens[0], *x.shape[1:])
        if layout == "head_first":
            g = g.transpose(1, 2).contiguous()
    out = chunk_local_cumsum(
        g.cuda(),
        chunk_size=chunk,
        reverse=reverse,
        scale=scale,
        cu_seqlens=cu_seqlens,
        head_first=layout == "head_first",
    )
    if layout == "head_first":
        out = out.transpose(1, 2)
    torch.testing.assert_close(out.reshape(ref.shape).double(), ref.cuda(), rtol=1e-5, atol=1e-4)


@pytest.mark.parametrize("chunk", [16, 32, 64])
@torch.inference_mode()
def test_solve_tril_matches_inverse(chunk: int, monkeypatch) -> None:
    """`(I + A)^-1` of each packed chunk against fp64 `torch.linalg.inv`, every
    output column included. `chunk_gated_delta_rule` only uses chunk 64; 16 and
    32 are reached here alone. The outputs come from `torch.empty`, which is made
    to return NaN-filled tensors, so a block the kernels never write fails."""
    num_heads = 3
    total = sum(SEQLENS)
    bounds = [0, *torch.tensor(SEQLENS).cumsum(0).tolist()]
    row = torch.cat([torch.arange(n) % chunk for n in SEQLENS])
    a = torch.randn(total, num_heads, chunk, generator=torch.Generator().manual_seed(32)) * 0.1
    # Strictly lower triangular within each chunk, as chunk_scaled_dot_kkt_fwd writes it.
    a = a * (torch.arange(chunk)[None, :] < row[:, None])[:, None, :]

    ref = torch.zeros(a.shape, dtype=torch.float64)
    for bos, eos in zip(bounds[:-1], bounds[1:]):
        for start in range(bos, eos, chunk):
            n = min(chunk, eos - start)
            blk = a[start : start + n, :, :n].double().transpose(0, 1)
            ref[start : start + n, :, :n] = torch.linalg.inv(
                torch.eye(n, dtype=torch.float64) + blk
            ).transpose(0, 1)

    empty = torch.empty

    def nan_empty(*args, **kwargs):
        t = empty(*args, **kwargs)
        return t.fill_(float("nan")) if t.is_floating_point() else t

    monkeypatch.setattr(torch, "empty", nan_empty)
    ai = solve_tril(a[None].cuda(), cu_seqlens=torch.tensor(bounds, dtype=torch.long).cuda())
    monkeypatch.undo()
    torch.testing.assert_close(ai[0].double(), ref.cuda(), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("dim", [96, 600])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@torch.inference_mode()
def test_l2norm_fwd_matches_formula(dtype: torch.dtype, dim: int) -> None:
    """17 rows and a column tail: dim 96 (of 128) runs l2norm_fwd_kernel in
    16-row blocks, dim 600 (of 1024) runs the row-per-program l2norm_fwd_kernel1."""
    eps = 1e-6
    x = torch.randn(17, dim, generator=torch.Generator().manual_seed(17)).to("cuda", dtype)
    y = l2norm_fwd(x, eps=eps)
    xf = x.float()
    ref = xf / torch.sqrt(xf.pow(2).sum(-1, keepdim=True) + eps)
    torch.testing.assert_close(y, ref.to(dtype))

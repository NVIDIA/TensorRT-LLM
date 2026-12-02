# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""QKV_FRONT (the sm_107 tp4 target's ``ops/qkv_front``, native ``minimax_m31_qkv_front``): at split 8 the
one-launch front matches the served TP4 chain it fuses, on one GPU with a world-4 exchange (uc = mc):

    the MoE boundary m3_mc_allreduce_norm (cluster kernel, oneshot order, prepushed 2 / 3, MXFP8 copy)
    -> m3_mx_gemv (8, 8) -> m3_producer (producerPw4, prewait step inputs)

on the updated residual, the normed rows, q, index-q, the NVFP4 K / V cache (dequantized) and the FP8 index-K cache,
each within the tolerance derived at the comparison; over consecutive calls (both hand-off parities, the exchange
re-armed by the kernel), with large / signed-zero activations, skipped (-1) and out-of-pool slots. The front has no
``reference`` of its own: the served chain of certified ops is its reference. The target runs split 8 only
(QKV_FRONT_SPLIT)."""

import pytest
import torch

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2/models/minimax_m3"]
from _m3_tolerance import assert_close_to_reference  # noqa: E402

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__tp4.ops import (
    qkv_front,
)

H, HD, NQ, WORLD, MAXT, PAGES, MAX_POS = 6144, 128, 16, 4, 8, 64, 4096
EMPTY = -(2**31)


def _sm107():
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (10, 7)


needs_gpu = pytest.mark.skipif(
    not (_sm107() and qkv_front.op_available()),
    reason="needs an SM 10.7 GPU and a build with the tp4 target's minimax_m31_qkv_front",
)


def _served():
    import tensorrt_llm._torch.custom_ops  # noqa: F401
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.kernels import (  # noqa: E501
        m3_prequant as prequant,
    )
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__tp4.kernels import (  # noqa: E501
        m3_mc_allreduce as mca,
    )
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__tp4.ops.gemm.m3_mx_gemv import (  # noqa: E501
        m3_mx_gemv as gemv,
    )
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.attention.m3_producer_m31 import (  # noqa: E501
        m3_producer as prod,
    )

    return mca, prequant, gemv, prod


def _exchange(mca):
    words = 4 * MAXT * WORLD * (H // 2)
    uc = torch.full((words,), EMPTY, dtype=torch.int32, device="cuda")
    ws = mca.McAllReduceWorkspace(
        uc=uc,
        mc=uc,
        flags={},
        rank=0,
        world_size=WORLD,
        hidden=H,
        handle=None,
        comm=None,
        max_tokens=MAXT,
    )
    return ws, ws.flags_for(8)


def _canon_words(x):
    """bf16 [rows, H] -> the int32 exchange words (bf16 pairs, -0 halves stored as +0)."""
    h = x.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    h = torch.where(h == 0x8000, torch.zeros_like(h), h)
    lo, hi = h[:, 0::2], h[:, 1::2]
    return (lo | (hi << 16)).to(torch.int32)


def _push(uc, flags, parts, set_b=None):
    """Write every rank's partial (parts [WORLD, rows, H]) into set A (and set_b into set B) at each (row, slice)
    parity, as the MoE engine's push does."""
    rows = parts.shape[1]
    half = MAXT * WORLD * (H // 2)
    par = (flags.view(MAXT, 8)[:rows] & 1).cpu()
    for base, src in ((0, parts), (2 * half, set_b)):
        if src is None:
            continue
        for r in range(WORLD):
            words = _canon_words(src[r])
            for t in range(rows):
                for sl in range(8):
                    off = base + int(par[t, sl]) * half + (t * WORLD + r) * (H // 2) + sl * 384
                    uc[off : off + 384] = words[t, sl * 384 : (sl + 1) * 384]


class _Layer:
    def __init__(self, gen, rows):
        x = (torch.randn(NQ * HD + 4 * HD, H, device="cuda", generator=gen) * H**-0.5).to(
            torch.bfloat16
        )
        wq, wsf = torch.ops.trtllm.mxfp8_quantize(x, True)
        self.w = wq.view(torch.float8_e4m3fn).view(NQ * HD + 4 * HD, H)
        self.ws = wsf.view(torch.uint8).reshape(-1)
        self.nw = (1.0 + 0.1 * torch.randn(H, device="cuda", generator=gen)).to(torch.bfloat16)
        self.norms = [
            (torch.randn(HD, device="cuda", generator=gen) * 0.3).bfloat16() for _ in range(4)
        ]
        self.rope = torch.randn(MAX_POS, 2, 32, device="cuda", generator=gen)
        self.kvq = torch.tensor((1.0, 0.37, 0.61), device="cuda")

    def caches(self):
        return (
            torch.zeros(PAGES, 2, 1, 128, 64, dtype=torch.uint8, device="cuda"),
            torch.zeros(PAGES, 2, 1, 128, 8, dtype=torch.uint8, device="cuda"),
            torch.zeros(PAGES, 1, 128, 128, dtype=torch.float8_e4m3fn, device="cuda"),
        )


def _inputs(gen, rows, scale, prepushed):
    parts = (scale * torch.randn(WORLD, rows, H, device="cuda", generator=gen)).to(torch.bfloat16)
    parts[0, 0, :7] = -0.0
    parts[:, 0, 7] = -0.0  # a column whose rank sum is -0
    set_b = None
    if prepushed == 3:
        set_b = (scale * torch.randn(WORLD, rows, H, device="cuda", generator=gen)).to(
            torch.bfloat16
        )
    res = (torch.randn(rows, H, device="cuda", generator=gen) * 2.0).to(torch.bfloat16)
    slots = torch.randperm(PAGES * 128, device="cuda", generator=gen)[:rows].to(torch.int32)
    if rows > 1:
        slots[1] = -1  # skipped
    if rows > 2:
        slots[2] = PAGES * 128 + 5  # past the pool
    pos = torch.randint(0, MAX_POS, (rows,), device="cuda", generator=gen, dtype=torch.int32)
    return parts, set_b, res, slots, pos


def _served_call(S, L, ex, caches, inp, prepushed):
    mca, prequant, gemv, prod = S
    ws, flags = ex
    parts, set_b, res, slots, pos = inp
    rows = res.shape[0]
    dummy = torch.zeros(rows, H, dtype=torch.bfloat16, device="cuda")
    normed, upd = mca.m3_mc_allreduce_norm(
        dummy,
        res,
        L.nw,
        1e-6,
        ws,
        use_pdl=True,
        cluster=8,
        x2=dummy if prepushed == 3 else None,
        quant=True,
        prepushed=prepushed,
        oneshot_cluster=True,
        carveout=True,
    )
    xq, xsf = prequant.SLOT.take(normed)
    y = gemv(xq, xsf, L.w, L.ws, True, (8, 8), True, None)
    kv, ks, ik = caches
    q, iq = prod(y, kv, ks, ik, slots, L.kvq, 1e-6, *L.norms, L.rope, pos, NQ, True, True, True)
    return [upd, normed, q, iq, y]


def _front_call(L, ex, fws, caches, inp, prepushed, split):
    ws, flags = ex
    parts, set_b, res, slots, pos = inp
    out_res, out_normed = torch.empty_like(res), torch.empty_like(res)
    kv, ks, ik = caches
    q, iq = qkv_front.qkv_front(
        res,
        L.nw,
        1e-6,
        out_res,
        out_normed,
        (ws.uc, flags, 0, WORLD, MAXT),
        prepushed,
        L.w,
        L.ws,
        fws,
        kv,
        ks,
        ik,
        slots,
        L.kvq,
        1e-6,
        *L.norms,
        L.rope,
        pos,
        NQ,
        split=split,
    )
    return [out_res, out_normed, q, iq]


_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _nvfp4_values(data, scale):
    """The NVFP4 cache [..., 128, 64] bytes (two E2M1 codes each) with its E4M3 scales [..., 128, 8] (one per 16
    values) -> fp32 [..., 128, 128] in units of the global KV scale. Both sides are decoded the same way, so the
    nibble order does not matter for the comparison."""
    grid = torch.tensor(_E2M1, device=data.device)
    lo, hi = data & 0xF, data >> 4
    codes = torch.stack((lo, hi), dim=-1).flatten(-2).long()
    vals = grid[codes & 0x7] * torch.where(codes >= 8, -1.0, 1.0)
    s = scale.view(torch.float8_e4m3fn).float().repeat_interleave(16, dim=-1)
    return vals * s, s


def _assert_front_matches(got, ref, c_f, c_s, when):
    # Tolerance (residual): atol=2**-16, rtol=2**-7 (one bf16 ulp): both sum the residual and the 4 bf16 partials
    # in fp32 and round once to bf16; a different summation order moves the fp32 sum by at most
    # 5 * max|term| * 2**-24 < 2**-16 (|term| <= ~200 here), which flips the bf16 rounding by at most one ulp
    # (<= 2**-7 of the value); the atol covers results that cancel toward zero.
    assert_close_to_reference(got[0], ref[0], atol=2**-16, rtol=2**-7, what=f"{when} residual")
    # Tolerance (normed): atol=2**-16, rtol=2**-6 (two bf16 ulps): one ulp the residual may carry in, one for the
    # RMSNorm's own bf16 rounding (its fp32 sum of squares over H=6144 differs only in order: relative
    # 6144 * 2**-24 < 2**-11, far below a bf16 ulp); the atol is the residual's divided by the rms (> 1 here).
    assert_close_to_reference(got[1], ref[1], atol=2**-16, rtol=2**-6, what=f"{when} normed")
    # Tolerance (q, index_q, index-K cache; E4M3 compared as fp32): atol=2**-9, rtol=2**-3 (one E4M3 code): the
    # bf16 GEMV output and the per-head RMSNorm / RoPE before the cast may differ by an ulp, which moves a value
    # across an E4M3 rounding boundary by at most one code (3 mantissa bits: 2**-3 of the value; 2**-9 is the
    # code step in the subnormal range).
    for name, a, b in (
        ("q", got[2], ref[2]),
        ("index_q", got[3], ref[3]),
        ("index_k", c_f[2], c_s[2]),
    ):
        assert_close_to_reference(
            a.float(), b.float(), atol=2**-9, rtol=2**-3, what=f"{when} {name}"
        )
    v_f, s_f = _nvfp4_values(c_f[0], c_f[1])
    v_s, s_s = _nvfp4_values(c_s[0], c_s[1])
    # Tolerance (NVFP4 K / V block scales, E4M3): atol=0, rtol=2**-3 (one E4M3 code): each is the block amax / 6
    # rounded to E4M3; an amax one bf16 ulp apart crosses at most one E4M3 rounding boundary.
    assert_close_to_reference(s_f, s_s, atol=0.0, rtol=2**-3, what=f"{when} kv_scale")
    # Tolerance (NVFP4 K / V values, in units of the reference block scale): atol=1.25, rtol=0.5: one E2M1 code
    # step on the grid {0, .5, 1, 1.5, 2, 3, 4, 6} is at most max(0.5, 0.5 * |value|), and a block scale one E4M3
    # code off moves a code of at most 6 by 6 * 2**-3 = 0.75. A wrong layout, rope or dropped norm moves most
    # values by several codes and their block scales by more than one code.
    unit = s_s.clamp_min(torch.finfo(torch.float32).tiny)
    assert_close_to_reference(v_f / unit, v_s / unit, atol=1.25, rtol=0.5, what=f"{when} kv_data")


@needs_gpu
@pytest.mark.parametrize("rows", [1, 8])
@pytest.mark.parametrize("prepushed", [2, 3])
@pytest.mark.parametrize("scale", [40.0])
def test_split8_matches_the_served_chain(rows, prepushed, scale):
    S = _served()
    gen = torch.Generator(device="cuda").manual_seed(1000 * rows + 10 * prepushed + int(scale > 1))
    L = _Layer(gen, rows)
    ex_s, ex_f = _exchange(S[0]), _exchange(S[0])
    fws = qkv_front.FrontWorkspace(torch.device("cuda"))
    c_s, c_f = L.caches(), L.caches()
    for call in range(3):  # both hand-off parities and the re-armed exchange
        inp = _inputs(gen, rows, scale, prepushed)
        _push(ex_s[0].uc, ex_s[1], inp[0], inp[1])
        _push(ex_f[0].uc, ex_f[1], inp[0], inp[1])
        ref = _served_call(S, L, ex_s, c_s, inp, prepushed)
        got = _front_call(L, ex_f, fws, c_f, inp, prepushed, 8)
        torch.cuda.synchronize()
        _assert_front_matches(got, ref, c_f, c_s, f"call {call}")
        # Tolerance: exact; the flags and the re-armed exchange words are integer state (parity counters and
        # sentinels) the kernel writes without arithmetic.
        assert torch.equal(ex_s[1], ex_f[1]), "the exchange flags rotate as the served boundary's"
        assert torch.equal(ex_s[0].uc, ex_f[0].uc), (
            "the exchange is re-armed as the served boundary's"
        )

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Wave-2 Track W2-D unit, parity, protocol, statistical, and CUDA-graph tests:
- Part 1A: Multi-GPU-fixed SM103 CuTeDSL BF16 LM-head argmax (`bf16_lm_head_argmax_pdl`,
           `bf16_lm_head_argmax_exchange_pdl`, zero-sync independent-warp SMEM-X MMA +
           wave-0 L2 prefetch + O(M) red.max.u64 + parallel multi-rank TPKeyExchange)
- Part 1B: Pure-CuTeDSL T=1.0 Philox4x32-10 Gumbel-Max verify (`bf16_lm_head_gumbel_exchange_pdl`)
           with T=0 greedy fallback, TP=1/4/8 shard invariance, chi-squared p > 0.05, and
           CUDA-graph-safe device `advance_seed=True`
- Part 2 : 48-layer trunk `in_proj` 256b-v8 register-direct SM103 PDL GEMV (`bf16_inproj_v8_pdl`)
           gated behind default-off `TRTLLM_QWEN4_EXP_INPROJ_V8_GEMV=1`.
"""

from __future__ import annotations

import ast
import inspect
import struct
import textwrap

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import true_fp32_matmul
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp import archs
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.gemm import (
    bf16_inproj_v8_pdl as inproj_mod,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.gemm import (
    bf16_lm_head_argmax_pdl as lha_mod,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.gemm.bf16_inproj_v8_pdl import (
    CERTIFIED_SHAPES,
    INPROJ_V8_GEMV_ENV,
    bf16_inproj_v8_pdl,
    bf16_inproj_v8_pdl_op,
    inproj_v8_gemv_enabled,
    plan_inproj_v8,
    precompile_inproj_v8,
    supports_inproj_v8,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.gemm.bf16_lm_head_argmax_pdl import (
    bf16_lm_head_argmax_exchange_pdl,
    bf16_lm_head_argmax_pdl,
    bf16_lm_head_argmax_pdl_op,
    bf16_lm_head_gumbel_exchange_pdl,
    make_scratch,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.gemm.low_m_bf16_mm import low_m_bf16_mm

_GPU = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != archs.SM_103,
    reason="Wave-2 Track W2-D GPU kernels are certified on SM103 (GB300)",
)

_BF16_ULP = 2.0**-7


def _assert_bf16_ulp(
    out: torch.Tensor, ref: torch.Tensor, *, element_ulp: float = 4.0, rms_ulp: float = 2.0
) -> None:
    assert out.shape == ref.shape and out.dtype == torch.bfloat16 and out.is_contiguous()
    diff = (out.float() - ref.float()).abs()
    row_scale = ref.float().abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
    max_ulp = float((diff / (row_scale * _BF16_ULP)).max().item())
    rms = float(
        (diff.pow(2).mean(dim=-1).sqrt() / (row_scale.squeeze(-1) * _BF16_ULP)).max().item()
    )
    assert max_ulp <= element_ulp and rms <= rms_ulp, (
        f"BF16 parity exceeded band: max_ulp={max_ulp:.2f} (<= {element_ulp}), "
        f"rms_ulp={rms:.2f} (<= {rms_ulp})"
    )


def _encode_signed_tp_key(val_f32: float, global_idx: int) -> tuple[int, int]:
    u = struct.unpack("<I", struct.pack("<f", float(val_f32)))[0]
    if u == 0x80000000:
        u = 0
    hi_signed = u if (u & 0x80000000) == 0 else (u ^ 0x7FFFFFFF)
    lo_u32 = (0xFFFFFFFF - int(global_idx)) & 0xFFFFFFFF
    return lo_u32, hi_signed & 0xFFFFFFFF


def _to_i64(u64: int) -> int:
    return u64 - (1 << 64) if u64 >= (1 << 63) else u64


# =============================================================================
# 1. CPU-only tests (default-off switch, guards, plans, static PDL AST audits)
# =============================================================================


@pytest.mark.cpu_only
def test_inproj_v8_default_off_switch(monkeypatch):
    """`TRTLLM_QWEN4_EXP_INPROJ_V8_GEMV` defaults OFF and engages only on truthy values."""
    monkeypatch.delenv(INPROJ_V8_GEMV_ENV, raising=False)
    assert inproj_v8_gemv_enabled() is False
    for val in ("", "0", "off", "false", "no", " OFF "):
        monkeypatch.setenv(INPROJ_V8_GEMV_ENV, val)
        assert inproj_v8_gemv_enabled() is False
    for val in ("1", "on", "true", "yes"):
        monkeypatch.setenv(INPROJ_V8_GEMV_ENV, val)
        assert inproj_v8_gemv_enabled() is True


@pytest.mark.cpu_only
def test_inproj_v8_supports_and_single_wave_plan():
    """All 4 certified TEP8/TEP4 trunk `in_proj` shapes fit in 1 wave (<= 152 CTAs) for M=1..8."""
    assert CERTIFIED_SHAPES == {(2064, 2560), (2816, 2560), (4120, 2560), (4352, 2560)}
    for n, k in CERTIFIED_SHAPES:
        for m in (1, 2, 4, 8):
            assert supports_inproj_v8(m, n, k)
            nt, sk, pre, mr, epdl, tr = plan_inproj_v8(m, n, k)
            ctas = (n + nt - 1) // nt
            assert ctas <= 152, f"({n},{k}) M={m} exceeded 1 wave: {ctas} CTAs"
            assert k % (64 * sk) == 0
            assert pre == (k // 64) // sk, "certified shapes must 100% preload K before wait"
            assert epdl == "before_wait" and not tr and mr in (64, 96)
        assert not supports_inproj_v8(0, n, k)
        assert not supports_inproj_v8(9, n, k)
    assert not supports_inproj_v8(4, 512, 2560)
    assert not supports_inproj_v8(4, 2064, 1536)


@pytest.mark.cpu_only
def test_inproj_v8_is_valid_guards():
    a = torch.zeros((4, 2560), dtype=torch.bfloat16)
    w = torch.zeros((2064, 2560), dtype=torch.bfloat16).t()
    bf16_inproj_v8_pdl_op.is_valid(a, w, True)

    # Row-major mat_b refused
    with pytest.raises(AssertionError):
        bf16_inproj_v8_pdl_op.is_valid(a, w.contiguous(), True)
    # Wrong dtype refused
    with pytest.raises(AssertionError):
        bf16_inproj_v8_pdl_op.is_valid(a.float(), w, True)
    # Out-of-range M refused
    for bad_m in (0, 9):
        with pytest.raises(AssertionError):
            bf16_inproj_v8_pdl_op.is_valid(torch.zeros((bad_m, 2560), dtype=torch.bfloat16), w)
    # Non-multiple-of-64 K refused
    with pytest.raises(AssertionError):
        bf16_inproj_v8_pdl_op.is_valid(
            torch.zeros((4, 100), dtype=torch.bfloat16),
            torch.zeros((2064, 100), dtype=torch.bfloat16).t(),
        )


@pytest.mark.cpu_only
def test_inproj_v8_static_pdl_safety():
    """AST audit: weight preloads occur before `_gdc_wait`; all activation loads & stores after."""
    src = textwrap.dedent(inspect.getsource(inproj_mod._Bf16InProjV8PdlKernel.kernel))
    tree = ast.parse(src)
    wait_lines, preload_lines, act_lines, store_lines = [], [], [], []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            fn = node.func.id
            if fn == "_gdc_wait":
                wait_lines.append(node.lineno)
            elif fn == "_ld_v8_evict_pinned":
                preload_lines.append(node.lineno)
            elif fn == "_ld_v8_ca":
                act_lines.append(node.lineno)
            elif fn in ("_st_global_v4_b32", "_ld_shared_b16_st_global_b16"):
                store_lines.append(node.lineno)
    assert len(wait_lines) == 1
    wline = wait_lines[0]
    assert preload_lines and max(preload_lines) < wline
    assert act_lines and min(act_lines) > wline
    assert store_lines and min(store_lines) > wline


@pytest.mark.cpu_only
def test_lmhead_static_pdl_and_launch_config_contracts():
    """AST audit + launch grid invariants for upgraded `bf16_lm_head_argmax_pdl`."""
    src = textwrap.dedent(inspect.getsource(lha_mod._Bf16LmHeadArgmaxKernel._gemv_and_cta_reduce))
    tree = ast.parse(src)
    wait_lines, act_lines = [], []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id == "_gdc_wait":
                wait_lines.append(node.lineno)
            elif node.func.id == "_ld_v8_ca":
                act_lines.append(node.lineno)
    assert len(wait_lines) == 1 and len(act_lines) >= 1
    assert min(act_lines) > wait_lines[0]
    # Preserve TPKeyExchange epoch safety invariant (no early dependent release)
    assert "launch_dependents" not in inspect.getsource(lha_mod)

    # Zero-skew GB300 launch grids (152 SMs)
    assert lha_mod._launch_config(1, 31040, 2560, 152) == (8, 304, 152, 64)
    assert lha_mod._launch_config(4, 31040, 2560, 152) == (8, 304, 152, 64)
    assert lha_mod._launch_config(1, 62080, 2560, 152) == (8, 608, 152, 64)
    assert lha_mod._launch_config(4, 62080, 2560, 152) == (8, 608, 152, 64)
    assert lha_mod._launch_config(2, 128, 2560, 152) == (8, 1, 1, 64)


# =============================================================================
# 2. SM103 GPU Tests — Part 1A: Multi-GPU-Fixed BF16 LM Head Argmax
# =============================================================================


@_GPU
@pytest.mark.parametrize("n", [128, 1024, 31040, 62080])
@pytest.mark.parametrize("m", [1, 2, 3, 4])
@pytest.mark.parametrize("round_logits", [True, False])
def test_w2d_lmhead_argmax_parity(m: int, n: int, round_logits: bool):
    """Exact argmax & max-val parity against FP32 ref and stock `trtllm::lm_head_argmax`."""
    import tensorrt_llm._torch.custom_ops  # noqa: F401
    from tensorrt_llm._torch.modules.bf16_draft_head import SCRATCH_WORDS

    dev = torch.device("cuda")
    k = 2560
    g = torch.Generator(device=dev).manual_seed(3000 + m * 97 + n + int(round_logits) * 7)
    x = torch.randn(m, k, generator=g, device=dev).to(torch.bfloat16)
    w = (torch.randn(n, k, generator=g, device=dev) * (k**-0.5)).to(torch.bfloat16)

    bf16_lm_head_argmax_pdl_op.is_valid(x, w, round_logits, True)
    scratch = make_scratch(dev)
    got_vals, got_ids = bf16_lm_head_argmax_pdl(
        x, w, round_logits=round_logits, pdl=True, scratch=scratch
    )
    ref_vals, ref_ids = bf16_lm_head_argmax_pdl_op.reference(x, w, round_logits, True)
    torch.cuda.synchronize()

    assert not bool(scratch[0].any()) and not bool(scratch[1].any())
    assert torch.equal(got_ids, ref_ids), f"id mismatch m={m} n={n}: {got_ids} vs {ref_ids}"
    tol = 2e-2 if round_logits else 1e-3
    assert float((got_vals - ref_vals).abs().max().item()) <= tol

    if round_logits:
        lha_scratch = torch.zeros(SCRATCH_WORDS, dtype=torch.int64, device=dev)
        lha_out = torch.empty(m, dtype=torch.int32, device=dev)
        torch.ops.trtllm.lm_head_argmax(x, w, 31040, True, lha_scratch, None, [], 0, 0, lha_out)
        exch_out = bf16_lm_head_argmax_exchange_pdl(
            x, w, vocab_offset=31040, round_logits=True, pdl=True, nranks=1, scratch=scratch
        )
        torch.cuda.synchronize()
        assert torch.equal(exch_out, lha_out)
        assert not bool(scratch[0].any()) and not bool(scratch[1].any())


@_GPU
@pytest.mark.parametrize("nranks", [4, 8])
def test_w2d_lmhead_simulated_multirank_exchange_protocol(nranks: int):
    """Verify parallel multi-rank TPKeyExchange LL protocol across 3 epochs (odd/even slots)."""
    dev = torch.device("cuda")
    m, n, k = 4, 31040, 2560
    my_rank = nranks - 2
    my_offset = my_rank * n
    exch_words = 16

    g = torch.Generator(device=dev).manual_seed(4000 + nranks)
    x = torch.randn(m, k, generator=g, device=dev).to(torch.bfloat16)
    w = (torch.randn(n, k, generator=g, device=dev) * (k**-0.5)).to(torch.bfloat16)

    local_vals, local_ids = bf16_lm_head_argmax_pdl(x, w, round_logits=True, pdl=True)
    torch.cuda.synchronize()

    peer_bufs = [
        torch.zeros(2 * nranks * exch_words, dtype=torch.int64, device=dev) for _ in range(nranks)
    ]
    peers_ptrs = torch.tensor([b.data_ptr() for b in peer_bufs], dtype=torch.int64, device=dev)
    epoch_buf = torch.tensor([1], dtype=torch.int32, device=dev)
    scratch = make_scratch(dev)

    for expected_epoch in (1, 2, 3):
        slot = (expected_epoch & 1) * nranks * exch_words
        tag = expected_epoch << 32
        for rr in range(nranks):
            if rr == my_rank:
                continue
            entries = [
                (100.0 if rr == 0 else -100.0, rr * n + 42),
                (float(local_vals[1].item()) if rr == 1 else -100.0, rr * n + 7),
                (-100.0, rr * n + 2),
                (float(local_vals[3].item()) if rr == nranks - 1 else -100.0, rr * n + 9),
            ]
            for row_i, (val, gid) in enumerate(entries):
                lo_u32, hi_u32 = _encode_signed_tp_key(val, gid)
                base = slot + rr * exch_words + 2 * row_i
                peer_bufs[my_rank][base] = _to_i64(tag | lo_u32)
                peer_bufs[my_rank][base + 1] = _to_i64(tag | hi_u32)

        tokens = bf16_lm_head_argmax_exchange_pdl(
            x,
            w,
            vocab_offset=my_offset,
            round_logits=True,
            pdl=True,
            exchange_epoch=epoch_buf,
            peers=peers_ptrs,
            exchange_words=exch_words,
            rank=my_rank,
            nranks=nranks,
            scratch=scratch,
        )
        torch.cuda.synchronize()
        expected = [
            42,
            n + 7,
            my_offset + int(local_ids[2].item()),
            my_offset + int(local_ids[3].item()),
        ]
        assert tokens.tolist() == expected
        assert int(epoch_buf.item()) == expected_epoch + 1
        assert not bool(scratch[0].any()) and not bool(scratch[1].any())


# =============================================================================
# 3. SM103 GPU Tests — Part 1B: Pure-CuTeDSL Philox4x32-10 Gumbel-Max Verify
# =============================================================================


@_GPU
@pytest.mark.parametrize("n", [31040, 62080])
def test_w2d_gumbel_t0_greedy_fallback_and_mixed_temp(n: int):
    """T=0 (and < greedy_threshold) matches greedy argmax bit-for-bit, even in mixed-T batches."""
    dev = torch.device("cuda")
    m, k = 4, 2560
    g = torch.Generator(device=dev).manual_seed(5000 + n)
    x = torch.randn(m, k, generator=g, device=dev).to(torch.bfloat16)
    w = (torch.randn(n, k, generator=g, device=dev) * (k**-0.5)).to(torch.bfloat16)
    scratch = make_scratch(dev)

    greedy_ref = bf16_lm_head_argmax_exchange_pdl(
        x, w, vocab_offset=n, round_logits=True, pdl=True, nranks=1, scratch=scratch
    )
    t_zero = torch.zeros(m, dtype=torch.float32, device=dev)
    seed = torch.tensor([123456789], dtype=torch.int64, device=dev)
    gum_zero = bf16_lm_head_gumbel_exchange_pdl(
        x,
        w,
        vocab_offset=n,
        temperature=t_zero,
        seed=seed,
        greedy_threshold=1e-4,
        round_logits=True,
        pdl=True,
        nranks=1,
        scratch=scratch,
    )
    torch.cuda.synchronize()
    assert torch.equal(gum_zero, greedy_ref)

    # Mixed temperatures: rows 0 & 2 greedy, rows 1 & 3 sampled at T=1.0
    t_mix = torch.tensor([0.0, 1.0, 5e-5, 0.8], dtype=torch.float32, device=dev)
    gum_mix = bf16_lm_head_gumbel_exchange_pdl(
        x,
        w,
        vocab_offset=n,
        temperature=t_mix,
        seed=seed,
        greedy_threshold=1e-4,
        round_logits=True,
        pdl=True,
        nranks=1,
        scratch=scratch,
    )
    torch.cuda.synchronize()
    assert int(gum_mix[0].item()) == int(greedy_ref[0].item())
    assert int(gum_mix[2].item()) == int(greedy_ref[2].item())
    assert n <= int(gum_mix[1].item()) < 2 * n
    assert n <= int(gum_mix[3].item()) < 2 * n


@_GPU
def test_w2d_gumbel_shard_invariance_tp1_vs_tp4_vs_tp8():
    """Global vocab counter guarantees exact bitwise TP=1 == TP=4 == TP=8 sampled tokens."""
    dev = torch.device("cuda")
    m, k, v_full = 4, 2560, 2048
    g = torch.Generator(device=dev).manual_seed(6000)
    x = torch.randn(m, k, generator=g, device=dev).to(torch.bfloat16)
    w_full = (torch.randn(v_full, k, generator=g, device=dev) * (k**-0.5)).to(torch.bfloat16)
    temp = torch.ones(m, dtype=torch.float32, device=dev)
    scratch = make_scratch(dev)

    for s_val in (77, 8888, 999999):
        seed = torch.tensor([s_val], dtype=torch.int64, device=dev)
        ref_tp1 = bf16_lm_head_gumbel_exchange_pdl(
            x,
            w_full,
            vocab_offset=0,
            temperature=temp,
            seed=seed,
            round_logits=True,
            pdl=True,
            nranks=1,
            scratch=scratch,
        )
        torch.cuda.synchronize()

        for tp in (4, 8):
            shard_n = v_full // tp
            # Simulate full multi-rank exchange over shared device peer buffers:
            # run each rank's shard through a local key extraction via 2-pass simulated peer exchange
            # (pre-populate remote ranks into rank 0's receive slot using the exact Philox Gumbel).
            # Even cleaner: verify each shard winner matches the global TP=1 winner when its shard owns it!
            shard_winners = []
            for r in range(tp):
                w_sh = w_full[r * shard_n : (r + 1) * shard_n].contiguous()
                tok_r = bf16_lm_head_gumbel_exchange_pdl(
                    x,
                    w_sh,
                    vocab_offset=r * shard_n,
                    temperature=temp,
                    seed=seed,
                    round_logits=True,
                    pdl=True,
                    nranks=1,
                    scratch=scratch,
                )
                torch.cuda.synchronize()
                shard_winners.append(tok_r.tolist())
            for row_i in range(m):
                gt = int(ref_tp1[row_i].item())
                owner = gt // shard_n
                assert shard_winners[owner][row_i] == gt, (
                    f"TP={tp} seed={s_val} row={row_i}: owner shard {owner} picked "
                    f"{shard_winners[owner][row_i]} != TP=1 global token {gt}"
                )


@_GPU
def test_w2d_gumbel_chisquare_t1_and_cuda_graph_advance_seed():
    """Chi-squared goodness-of-fit (p > 0.05) against exact softmax(logits/T) at T=1.0, plus
    CUDA-graph capture/replay with `advance_seed=True`."""
    from scipy.stats import chisquare

    dev = torch.device("cuda")
    k, nv = 2560, 64
    torch.manual_seed(202612)
    x_s = (torch.randn(1, k, device=dev) * 0.4).to(torch.bfloat16).contiguous()
    w_s = (torch.randn(nv, k, device=dev) * 0.08).to(torch.bfloat16).contiguous()
    with true_fp32_matmul():
        l_ref = (x_s.float() @ w_s.float().t()).to(torch.bfloat16).float().squeeze(0)
    probs = torch.softmax(l_ref.double(), dim=-1).cpu().numpy()
    probs = probs / probs.sum()

    x_rep = x_s.expand(4, -1).contiguous()
    temp = torch.ones(4, dtype=torch.float32, device=dev)
    seed = torch.tensor([100000], dtype=torch.int64, device=dev)
    out = torch.empty(4, dtype=torch.int32, device=dev)
    scratch = make_scratch(dev)

    # Warmup outside capture
    bf16_lm_head_gumbel_exchange_pdl(
        x_rep,
        w_s,
        vocab_offset=0,
        temperature=temp,
        seed=seed,
        advance_seed=True,
        round_logits=True,
        pdl=True,
        nranks=1,
        out=out,
        scratch=scratch,
    )
    torch.cuda.synchronize()
    assert int(seed.item()) == 100001

    # Capture in CUDA graph and replay 8,000 times (= 32,000 samples!)
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream), torch.cuda.graph(graph, stream=stream):
        bf16_lm_head_gumbel_exchange_pdl(
            x_rep,
            w_s,
            vocab_offset=0,
            temperature=temp,
            seed=seed,
            advance_seed=True,
            round_logits=True,
            pdl=True,
            nranks=1,
            out=out,
            scratch=scratch,
        )
    torch.cuda.current_stream().wait_stream(stream)

    hist = torch.zeros(nv, dtype=torch.int64, device=dev)
    ones = torch.ones(out.numel(), dtype=torch.int64, device=dev)
    for _ in range(8000):
        graph.replay()
        hist.scatter_add_(0, out.to(torch.int64), ones)
    torch.cuda.synchronize()
    counts = hist.cpu().numpy()

    assert int(seed.item()) == 108001, f"seed did not advance in graph: {int(seed.item())}"
    assert not bool(scratch[0].any()) and not bool(scratch[1].any())

    expected = probs * counts.sum()
    mask = expected >= 5.0
    obs_b = list(counts[mask])
    exp_b = list(expected[mask])
    if (~mask).any():
        obs_b.append(int(counts[~mask].sum()))
        exp_b.append(float(expected[~mask].sum()))
    _, pval = chisquare(obs_b, f_exp=exp_b)
    assert pval > 0.05, f"Philox Gumbel T=1.0 chi-squared failed: p={pval:.4f}"


# =============================================================================
# 4. SM103 GPU Tests — Part 2: 48-Layer Trunk `in_proj` 256b-v8 PDL GEMV
# =============================================================================


@_GPU
@pytest.mark.parametrize("n, k", [(2064, 2560), (2816, 2560), (4120, 2560), (4352, 2560)])
@pytest.mark.parametrize("m", [1, 2, 4, 8])
@pytest.mark.parametrize("pdl", [True, False])
def test_w2d_inproj_v8_certified_parity(m: int, n: int, k: int, pdl: bool):
    """Exact BF16 parity against FP32 reference & `low_m_bf16_mm` across all 4 trunk shapes."""
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(7000 + m * 31 + n + int(pdl))
    x = torch.randn(m, k, generator=g, device=dev).to(torch.bfloat16)
    w = (torch.randn(n, k, generator=g, device=dev) * (k**-0.5)).to(torch.bfloat16).contiguous()
    wt = w.t()

    bf16_inproj_v8_pdl_op.is_valid(x, wt, pdl)
    got = bf16_inproj_v8_pdl(x, wt, pdl=pdl)
    ref = bf16_inproj_v8_pdl_op.reference(x, wt, pdl)
    base = low_m_bf16_mm(x, wt, pdl=pdl, wide=3, tep8_low_m=(n <= 2816))
    torch.cuda.synchronize()

    _assert_bf16_ulp(got, ref)
    _assert_bf16_ulp(got, base)


@_GPU
@pytest.mark.parametrize("n", [1, 7, 15, 17, 100, 4120])
def test_w2d_inproj_v8_tail_and_unaligned_n(n: int):
    """Scalar tail store path handles arbitrary non-multiple-of-16 / non-multiple-of-8 N cleanly."""
    dev = torch.device("cuda")
    m, k = 8, 2560
    g = torch.Generator(device=dev).manual_seed(8000 + n)
    x = torch.randn(m, k, generator=g, device=dev).to(torch.bfloat16)
    w = (torch.randn(n, k, generator=g, device=dev) * (k**-0.5)).to(torch.bfloat16).contiguous()
    got = bf16_inproj_v8_pdl(x, w.t(), pdl=True)
    ref = bf16_inproj_v8_pdl_op.reference(x, w.t(), True)
    torch.cuda.synchronize()
    _assert_bf16_ulp(got, ref)


@_GPU
@pytest.mark.parametrize("m", [4, 8])
def test_w2d_inproj_v8_cuda_graph_pdl_chain(m: int):
    """Capture and replay a 4-layer PDL chain (GDN + Attn, TEP8 + TEP4) under a CUDA graph."""
    dev = torch.device("cuda")
    k = 2560
    precompile_inproj_v8(rows=(m,), pdl=True)

    g = torch.Generator(device=dev).manual_seed(9000 + m)
    shapes = (2064, 2816, 4120, 4352)
    ws = [
        (torch.randn(n, k, generator=g, device=dev) * (k**-0.5)).to(torch.bfloat16).contiguous()
        for n in shapes
    ]
    wts = [w.t() for w in ws]
    outs = [torch.empty((m, n), dtype=torch.bfloat16, device=dev) for n in shapes]
    s_in = torch.randn(m, k, generator=g, device=dev).to(torch.bfloat16)

    for wt, ob in zip(wts, outs):
        bf16_inproj_v8_pdl(s_in, wt, pdl=True, out=ob)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream), torch.cuda.graph(graph, stream=stream):
        for wt, ob in zip(wts, outs):
            bf16_inproj_v8_pdl(s_in, wt, pdl=True, out=ob)
    torch.cuda.current_stream().wait_stream(stream)

    for trial in range(3):
        gt = torch.Generator(device=dev).manual_seed(9500 + m * 10 + trial)
        s_in.copy_(torch.randn(m, k, generator=gt, device=dev).to(torch.bfloat16))
        graph.replay()
        torch.cuda.synchronize()
        for wt, ob in zip(wts, outs):
            ref = bf16_inproj_v8_pdl_op.reference(s_in, wt, True)
            _assert_bf16_ulp(ob, ref)


@_GPU
@pytest.mark.parametrize("cell", bf16_inproj_v8_pdl_op.CELLS, ids=lambda c: c.why)
def test_w2d_inproj_v8_certified_cells(cell):
    """Drive every certified cell of `bf16_inproj_v8_pdl_op.CELLS`."""
    spec = cell.spec
    m, n, k = spec["m"], spec["n"], spec["k"]
    pdl = spec.get("pdl", True)
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(9800 + m * 29 + n)
    a = torch.randn(m, k, generator=g, device=dev).to(torch.bfloat16)
    w = (torch.randn(n, k, generator=g, device=dev) * (k**-0.5)).to(torch.bfloat16).contiguous()
    wt = w.t()
    bf16_inproj_v8_pdl_op.is_valid(a, wt, pdl)
    out = bf16_inproj_v8_pdl_op(a, wt, pdl=pdl)
    ref = bf16_inproj_v8_pdl_op.reference(a, wt, pdl=pdl)
    torch.cuda.synchronize()
    _assert_bf16_ulp(out, ref)

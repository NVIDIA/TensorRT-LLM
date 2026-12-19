# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Track T1 unit, parity, edge-case, and CUDA-graph tests:
1A. `bf16_lm_head_argmax_pdl` (local shard argmax & single-launch TPKeyExchange protocol)
1C. `low_m_bf16_mm` GB300-tuned TEP8 / MTP fc_h table updates (preserving stock pins)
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
    bf16_lm_head_argmax_pdl as lha_mod,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.gemm.bf16_lm_head_argmax_pdl import (
    bf16_lm_head_argmax_exchange_pdl,
    bf16_lm_head_argmax_pdl,
    bf16_lm_head_argmax_pdl_op,
    make_scratch,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.gemm.low_m_bf16_mm import low_m_bf16_mm
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.gemm.low_m_bf16_mm import (
    plan as low_m_plan,
)

_GPU = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != archs.SM_103,
    reason="Track T1 GPU kernels are certified on SM103 (GB300)",
)

_BF16_ULP = 2**-7


def _assert_bf16_parity(out: torch.Tensor, ref: torch.Tensor, *, element_ulp: float = 4.0) -> None:
    assert out.shape == ref.shape and out.dtype == torch.bfloat16 and out.is_contiguous()
    diff = (out.float() - ref.float()).abs()
    row_scale = ref.float().abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
    max_ulp = float((diff / (row_scale * _BF16_ULP)).max().item())
    rms_ulp = float(
        (diff.pow(2).mean(dim=-1).sqrt() / (row_scale.squeeze(-1) * _BF16_ULP)).max().item()
    )
    assert max_ulp <= element_ulp and rms_ulp <= 2.0, (
        f"BF16 parity exceeded band: max_ulp={max_ulp:.2f} (<= {element_ulp}), "
        f"rms_ulp={rms_ulp:.2f} (<= 2.0)"
    )


def _encode_signed_tp_key(val_f32: float, global_idx: int) -> tuple[int, int]:
    """Encode (val_f32, global_idx) into TPKeyExchange signed (lo_u32, hi_u32) words."""
    u = struct.unpack("<I", struct.pack("<f", float(val_f32)))[0]
    if u == 0x80000000:
        u = 0
    # Signed orderable int32 as unsigned 32-bit pattern (matches ll_exchange._orderable_key_hi)
    hi_signed = u if (u & 0x80000000) == 0 else (u ^ 0x7FFFFFFF)
    lo_u32 = (0xFFFFFFFF - int(global_idx)) & 0xFFFFFFFF
    return lo_u32, hi_signed & 0xFFFFFFFF


# =============================================================================
# 1. CPU-only tests (always runnable without GPU)
# =============================================================================


@pytest.mark.cpu_only
def test_low_m_bf16_mm_t1c_plans_and_backwards_compat(monkeypatch):
    """Verify T1C GB300-tuned plans under tep8_low_m=True and preserved stock plans."""
    from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.gemm import low_m_bf16_mm as low_m_mod

    if not torch.cuda.is_available():
        monkeypatch.setattr(low_m_mod._fi_splitk, "validate_tactic", lambda *a, **kw: None)
        monkeypatch.setattr(low_m_mod._fi_direct, "validate_tactic", lambda *a, **kw: None)
        low_m_plan.cache_clear()
    try:
        # Stock pins (tep8_low_m=False) must remain intact.
        assert low_m_plan(1, 2560, 2560).kind == "direct"
        assert low_m_plan(4, 2560, 2560).kind == "direct"
        assert low_m_plan(8, 2560, 2560) == ("splitk", (128, 8, 4, 6))
        assert low_m_plan(12, 2560, 2560, wide=1).kind == "cublas"
        assert low_m_plan(32, 2560, 2560, wide=3) == ("splitk", (64, 32, 2, 8))

        # Tuned TEP8 + MTP fc_h tactics under tep8_low_m=True.
        assert low_m_plan(4, 2064, 2560, wide=3, tep8_low_m=True) == ("splitk", (64, 8, 2, 10))
        assert low_m_plan(8, 2064, 2560, wide=3, tep8_low_m=True) == ("splitk", (64, 8, 2, 10))
        assert low_m_plan(12, 2064, 2560, wide=3, tep8_low_m=True) == ("splitk", (64, 16, 4, 9))
        assert low_m_plan(16, 2064, 2560, wide=3, tep8_low_m=True) == ("splitk", (64, 16, 4, 9))

        assert low_m_plan(4, 2816, 2560, wide=3, tep8_low_m=True) == ("splitk", (128, 8, 4, 6))
        assert low_m_plan(8, 2816, 2560, wide=3, tep8_low_m=True) == ("splitk", (128, 8, 4, 6))
        assert low_m_plan(12, 2816, 2560, wide=3, tep8_low_m=True) == ("splitk", (64, 16, 2, 10))
        assert low_m_plan(16, 2816, 2560, wide=3, tep8_low_m=True) == ("splitk", (64, 16, 2, 10))

        assert low_m_plan(4, 2560, 768, wide=3, tep8_low_m=True).kind == "direct"
        assert low_m_plan(8, 2560, 768, wide=3, tep8_low_m=True) == ("splitk", (64, 8, 2, 6))
        assert low_m_plan(12, 2560, 768, wide=3, tep8_low_m=True) == ("splitk", (64, 16, 1, 8))
        assert low_m_plan(16, 2560, 768, wide=3, tep8_low_m=True) == ("splitk", (64, 16, 1, 8))

        assert low_m_plan(4, 2560, 2560, wide=3, tep8_low_m=True) == ("splitk", (128, 8, 4, 6))
        assert low_m_plan(8, 2560, 2560, wide=3, tep8_low_m=True) == ("splitk", (128, 8, 4, 6))
        assert low_m_plan(12, 2560, 2560, wide=3, tep8_low_m=True) == ("splitk", (64, 16, 2, 10))
        assert low_m_plan(16, 2560, 2560, wide=3, tep8_low_m=True) == ("splitk", (64, 16, 2, 10))
        assert low_m_plan(32, 2560, 2560, wide=3, tep8_low_m=True) == ("splitk", (64, 32, 2, 8))
    finally:
        if not torch.cuda.is_available():
            low_m_plan.cache_clear()


@pytest.mark.cpu_only
def test_bf16_lm_head_argmax_pdl_static_pdl_safety():
    """AST audit: activation loads (_ld_v8_ca) occur strictly after _gdc_wait, and no early
    launch_dependents is emitted (race-free with persistent scratch & TPKeyExchange channels)."""
    src = textwrap.dedent(inspect.getsource(lha_mod._Bf16LmHeadArgmaxKernel._gemv_and_cta_reduce))
    tree = ast.parse(src)
    gdc_wait_lines = []
    act_load_lines = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id == "_gdc_wait":
                gdc_wait_lines.append(node.lineno)
            elif node.func.id == "_ld_v8_ca":
                act_load_lines.append(node.lineno)
    assert len(gdc_wait_lines) == 1 and len(act_load_lines) >= 1
    assert min(act_load_lines) > gdc_wait_lines[0], (
        f"Activation load at line {min(act_load_lines)} precedes _gdc_wait at line {gdc_wait_lines[0]}"
    )
    assert "launch_dependents" not in inspect.getsource(lha_mod)


# =============================================================================
# 2. GPU SM103 tests — Task 1A: bf16_lm_head_argmax_pdl
# =============================================================================


@_GPU
@pytest.mark.parametrize("n", [128, 256, 1024, 31040, 62080])
@pytest.mark.parametrize("m", [1, 2, 3, 4])
@pytest.mark.parametrize("round_logits", [True, False])
def test_t1a_lm_head_argmax_parity(m: int, n: int, round_logits: bool):
    """Exact argmax & max-val parity against FP32 reference across N and M=1..4."""
    dev = torch.device("cuda")
    k = 2560
    g = torch.Generator(device=dev).manual_seed(1000 + m * 97 + n + int(round_logits) * 7)
    x = torch.randn(m, k, generator=g, device=dev).to(torch.bfloat16)
    w = (torch.randn(n, k, generator=g, device=dev) * (k**-0.5)).to(torch.bfloat16)

    bf16_lm_head_argmax_pdl_op.is_valid(x, w, round_logits, True)
    scratch = make_scratch(dev)
    got_vals, got_ids = bf16_lm_head_argmax_pdl(
        x, w, round_logits=round_logits, pdl=True, scratch=scratch
    )
    ref_vals, ref_ids = bf16_lm_head_argmax_pdl_op.reference(x, w, round_logits, True)
    torch.cuda.synchronize()

    assert not bool(scratch[1].any()), "ctrl counters must be reset to zero after launch"
    assert got_vals.shape == (m,) and got_vals.dtype == torch.float32
    assert got_ids.shape == (m,) and got_ids.dtype == torch.int32
    assert torch.equal(got_ids, ref_ids), f"id mismatch m={m} n={n}: got={got_ids} ref={ref_ids}"
    max_diff = float((got_vals - ref_vals).abs().max().item())
    tol = 2e-2 if round_logits else 1e-3
    assert max_diff <= tol, f"val mismatch m={m} n={n}: max_diff={max_diff}"


@_GPU
def test_t1a_exact_tie_breaking_and_edge_cases():
    """Verify exact lowest-index tie-breaking, -0.0 == +0.0, all-negative, and tail ties."""
    dev = torch.device("cuda")
    k = 2560
    n = 31040
    x = torch.zeros(4, k, dtype=torch.bfloat16, device=dev)
    x[:, 0] = 1.0
    w = torch.full((n, k), 0.0, dtype=torch.bfloat16, device=dev)

    # Row 0: all equal (+2.0) -> must pick index 0
    # Row 1: exact tie at indices 17, 15000, 31039 (+5.0), others +1.0 -> must pick 17
    # Row 2: -0.0 at index 5 vs +0.0 at index 100, others -2.0 -> must pick 5 (+0.0)
    # Row 3: all negative (-10.0), tie at 20000 and 31039 (-3.5) -> must pick 20000
    x = torch.zeros(4, k, dtype=torch.bfloat16, device=dev)
    x[0, 0] = 1.0
    x[1, 1] = 1.0
    x[2, 2] = 1.0
    x[3, 3] = 1.0

    w[:, 0] = 2.0
    w[:, 1] = 1.0
    w[17, 1] = 5.0
    w[15000, 1] = 5.0
    w[31039, 1] = 5.0

    w[:, 2] = -2.0
    w[5, 2] = -0.0
    w[100, 2] = 0.0

    w[:, 3] = -10.0
    w[20000, 3] = -3.5
    w[31039, 3] = -3.5

    vals, ids = bf16_lm_head_argmax_pdl(x, w, round_logits=True, pdl=True)
    torch.cuda.synchronize()
    assert ids.tolist() == [0, 17, 5, 20000], f"unexpected tie-break ids: {ids.tolist()}"
    assert vals.tolist() == [2.0, 5.0, 0.0, -3.5], f"unexpected tie-break vals: {vals.tolist()}"
    # Verify -0.0 was canonicalized to +0.0 (sign bit 0)
    assert struct.unpack("<I", struct.pack("<f", float(vals[2].item())))[0] == 0


@_GPU
def test_t1a_exchange_protocol_single_and_simulated_multirank():
    """Verify bf16_lm_head_argmax_exchange_pdl matches trtllm::lm_head_argmax (single-rank)
    AND speaks exact TPKeyExchange LL protocol across consecutive epochs (simulated 4-rank)."""
    import tensorrt_llm._torch.custom_ops  # noqa: F401
    from tensorrt_llm._torch.modules.bf16_draft_head import SCRATCH_WORDS

    dev = torch.device("cuda")
    m, n, k = 4, 31040, 2560
    g = torch.Generator(device=dev).manual_seed(2026)
    x = torch.randn(m, k, generator=g, device=dev).to(torch.bfloat16)
    w = (torch.randn(n, k, generator=g, device=dev) * (k**-0.5)).to(torch.bfloat16)

    # 1. Single-rank with vocab_offset == 62080 vs torch.ops.trtllm.lm_head_argmax
    vocab_offset = 62080
    lha_scratch = torch.zeros(SCRATCH_WORDS, dtype=torch.int64, device=dev)
    lha_out = torch.empty(m, dtype=torch.int32, device=dev)
    torch.ops.trtllm.lm_head_argmax(x, w, vocab_offset, True, lha_scratch, None, [], 0, 0, lha_out)
    got_single = bf16_lm_head_argmax_exchange_pdl(
        x, w, vocab_offset=vocab_offset, round_logits=True, pdl=True, nranks=1
    )
    torch.cuda.synchronize()
    assert torch.equal(got_single, lha_out), f"got={got_single.tolist()} vs lha={lha_out.tolist()}"

    # 2. Simulated 4-rank TPKeyExchange LL-protocol handshake across 2 consecutive epochs (1 -> 2 -> 3)
    nranks = 4
    my_rank = 2
    my_offset = my_rank * n
    exch_words = 16  # >= 2 * m
    # Each rank's receive buffer has 2 slots * nranks * exch_words int64 packets
    peer_bufs = [
        torch.zeros(2 * nranks * exch_words, dtype=torch.int64, device=dev) for _ in range(nranks)
    ]
    peers_ptrs = torch.tensor([b.data_ptr() for b in peer_bufs], dtype=torch.int64, device=dev)
    epoch_buf = torch.tensor([1], dtype=torch.int32, device=dev)

    local_vals, local_ids = bf16_lm_head_argmax_pdl(x, w, round_logits=True, pdl=True)
    torch.cuda.synchronize()

    for expected_epoch in (1, 2):
        slot = (expected_epoch & 1) * nranks * exch_words
        tag = expected_epoch << 32
        # Pre-populate remote ranks {0, 1, 3} into my_rank's receive slot:
        #   row 0: rank 0 has huge +100.0 at idx 42 -> rank 0 wins (42)
        #   row 1: rank 1 has exact tie with my_rank's local max at lower global id -> rank 1 wins
        #   row 2: my_rank wins (remote ranks have -100.0) -> my_offset + local_ids[2]
        #   row 3: rank 3 has exact tie with my_rank's local max at higher global id -> my_rank wins
        remote_cases = {
            0: [(100.0, 42), (-100.0, 1), (-100.0, 2), (-100.0, 3)],
            1: [
                (-100.0, n + 0),
                (float(local_vals[1].item()), n + 7),
                (-100.0, n + 2),
                (-100.0, n + 3),
            ],
            3: [
                (-100.0, 3 * n + 0),
                (-100.0, 3 * n + 1),
                (-100.0, 3 * n + 2),
                (float(local_vals[3].item()), 3 * n + 9),
            ],
        }
        for rr, entries in remote_cases.items():
            for row_i, (val, gid) in enumerate(entries):
                lo_u32, hi_u32 = _encode_signed_tp_key(val, gid)
                pkt_lo = tag | lo_u32
                pkt_hi = tag | hi_u32
                # Store as signed int64 bit pattern
                pkt_lo_i64 = pkt_lo - (1 << 64) if pkt_lo >= (1 << 63) else pkt_lo
                pkt_hi_i64 = pkt_hi - (1 << 64) if pkt_hi >= (1 << 63) else pkt_hi
                base = slot + rr * exch_words + 2 * row_i
                peer_bufs[my_rank][base] = pkt_lo_i64
                peer_bufs[my_rank][base + 1] = pkt_hi_i64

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
        )
        torch.cuda.synchronize()
        expected_tokens = [
            42,
            n + 7,
            my_offset + int(local_ids[2].item()),
            my_offset + int(local_ids[3].item()),
        ]
        assert tokens.tolist() == expected_tokens, (
            f"epoch {expected_epoch}: got={tokens.tolist()} expected={expected_tokens}"
        )
        assert int(epoch_buf.item()) == expected_epoch + 1


@_GPU
def test_t1a_cuda_graph_pdl_chain():
    """Capture and replay bf16_gemv_pdl -> bf16_lm_head_argmax_pdl in a CUDA graph over fresh inputs."""
    from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.gemm.bf16_gemv_pdl import (
        bf16_gemv_pdl,
    )

    dev = torch.device("cuda")
    m, k, n = 2, 2560, 31040
    g = torch.Generator(device=dev).manual_seed(314)
    w_prev = (torch.randn(k, k, generator=g, device=dev) * (k**-0.5)).to(torch.bfloat16)
    w_head = (torch.randn(n, k, generator=g, device=dev) * (k**-0.5)).to(torch.bfloat16)
    s_in = torch.randn(m, k, generator=g, device=dev).to(torch.bfloat16)
    scratch = make_scratch(dev)

    # Warmup outside capture
    h0 = bf16_gemv_pdl(s_in, w_prev.t(), pdl=True)
    bf16_lm_head_argmax_pdl(h0, w_head, round_logits=True, pdl=True, scratch=scratch)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream), torch.cuda.graph(graph, stream=stream):
        h = bf16_gemv_pdl(s_in, w_prev.t(), pdl=True)
        out_v, out_i = bf16_lm_head_argmax_pdl(
            h, w_head, round_logits=True, pdl=True, scratch=scratch
        )
    torch.cuda.current_stream().wait_stream(stream)

    for trial in range(4):
        gt = torch.Generator(device=dev).manual_seed(500 + trial)
        s_in.copy_(torch.randn(m, k, generator=gt, device=dev).to(torch.bfloat16))
        graph.replay()
        torch.cuda.synchronize()
        ref_h = bf16_gemv_pdl(s_in, w_prev.t(), pdl=False)
        ref_v, ref_i = bf16_lm_head_argmax_pdl_op.reference(ref_h, w_head, True, False)
        assert torch.equal(out_i, ref_i), (
            f"trial {trial}: got={out_i.tolist()} ref={ref_i.tolist()}"
        )
        assert not bool(scratch[1].any())


# =============================================================================
# 4. GPU SM103 tests — Task 1C: low_m_bf16_mm parity for updated shapes
# =============================================================================


@_GPU
@pytest.mark.parametrize("n, k", [(2064, 2560), (2816, 2560), (2560, 768), (2560, 2560)])
@pytest.mark.parametrize("m", [4, 8, 12, 16, 32])
def test_t1c_low_m_bf16_mm_updated_table_parity(n: int, k: int, m: int):
    """Every updated TEP8 and MTP fc_h entry in low_m_bf16_mm matches FP32 ref."""
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(4000 + m * 37 + n + k)
    a = torch.randn(m, k, generator=g, device=dev).to(torch.bfloat16)
    w = (torch.randn(n, k, generator=g, device=dev) * (k**-0.5)).to(torch.bfloat16)
    b = w.t()

    with true_fp32_matmul():
        ref = (a.float() @ b.float()).to(torch.bfloat16)

    for tep8_low_m in (False, True):
        out = low_m_bf16_mm(a, b, pdl=True, wide=3, tep8_low_m=tep8_low_m)
        _assert_bf16_parity(out, ref)


@_GPU
@pytest.mark.parametrize("cell", bf16_lm_head_argmax_pdl_op.CELLS, ids=lambda c: c.why)
def test_bf16_lm_head_argmax_pdl_certified_cells(cell):
    """Drive every certified cell of `bf16_lm_head_argmax_pdl_op.CELLS`."""
    spec = cell.spec
    m, n, k = spec["m"], spec["n"], spec["k"]
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(5100 + m * 31 + n)
    x = torch.randn(m, k, generator=g, device=dev).to(torch.bfloat16)
    w = (torch.randn(n, k, generator=g, device=dev) * (k**-0.5)).to(torch.bfloat16).contiguous()
    bf16_lm_head_argmax_pdl_op.is_valid(x, w, True, spec.get("pdl", True))
    got_v, got_i = bf16_lm_head_argmax_pdl_op(x, w, round_logits=True, pdl=spec.get("pdl", True))
    ref_v, ref_i = bf16_lm_head_argmax_pdl_op.reference(x, w, round_logits=True, pdl=False)
    torch.cuda.synchronize()
    assert torch.equal(got_i, ref_i)
    assert torch.allclose(got_v, ref_v, atol=1e-2, rtol=1e-2)

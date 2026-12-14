# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The Kimi K3 Helix16 generation target's FP4 MLA decode against this tree's FP4 MLA decode.

Both decodes read the same pages: this tree's FP4 MLA KV cache manager, filled by this tree's
context and generation cache updates (``scatter_fp4_mla_kv_cache``) with the generation step's
packed query rows, as the FP4 MLA backend's own decode tests build them
(``tests/unittest/_torch/attention/test_fp4_mla.py``). The target's decode
(``ops/attention/_fp4_mla_decode_ull.run_decode``) reads them through ``metadata.fp4_mla_state``
(``g2608/fp4_mla_contract.py``); this tree's decode is ``run_fp4_mla_attention_decode``. Batch
sizes 1-4, K3's 96 heads and 8 query tokens per request (K=7), Helix statistics on, two
consecutive steps of the same shape (the second appends the first step's tokens), eager and
replayed from one CUDA graph.

The two decodes are different kernels with different task plans: the target runs 8 task slots
per request, its makespan plan and FP16 split partials; this tree picks its own slot count and
plan and keeps FP32 partials. They agree within the FP4 decode bound of the target's own decode
test (per (token, head) row: relative L2 error < 0.05 and cosine > 0.998; Helix row maxima and
sums within 2e-2 and 5e-2 absolute, 2e-2 relative), not bitwise. A CUDA graph replay equals the
eager decode of the same step bitwise.
"""

import functools
import importlib.util
from pathlib import Path

import pytest
import torch

H, LORA, ROPE, PAGE = 96, 512, 64, 128
Q_LEN = 8  # 1 + K=7 draft tokens per request
SM_SCALE = 0.1
# Tokens per request on one Helix rank; each step's 8 tokens stay inside the last page.
SEQ_LENS = [3100, 2900, 3000, 3300]

_BACKEND_TEST = Path(__file__).resolve().parents[4] / "attention" / "test_fp4_mla.py"


def _target_decode():
    from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.ops.attention import (  # noqa: E501
        _fp4_mla_decode_ull,
    )

    return _fp4_mla_decode_ull


def _unavailable() -> bool:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7):
        return True
    return not _target_decode().cutedsl_backend()


pytestmark = pytest.mark.skipif(
    _unavailable(),
    reason="needs an SM107 GPU and a CuTe DSL that builds the FP4 MLA decode kernels",
)


@functools.cache
def _backend_helpers():
    """This tree's FP4 MLA backend test module (its decode-case builder)."""
    spec = importlib.util.spec_from_file_location("_g2608_fp4_mla_backend_tests", _BACKEND_TEST)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _case(n, seed):
    """``n`` requests of :data:`SEQ_LENS` tokens, the last :data:`Q_LEN` of each this step's,
    written by this tree's cache updates; returns (manager, metadata) with the target's view."""
    from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.g2608.fp4_mla_contract import (
        bind_fp4_mla_state,
    )

    mgr, md, _, kv_lora_rank, rope_dim = _backend_helpers()._build_fp4_mla_attention_decode_case(
        seq_lens=SEQ_LENS[:n],
        num_heads=H,
        seed=seed,
        query_len_per_seq=Q_LEN,
        enable_helix=True,
    )
    assert (kv_lora_rank, rope_dim) == (LORA, ROPE)
    state = bind_fp4_mla_state(md)
    # This tree's generation update wrote the packed query layout the target's decode reads.
    rows = _target_decode().packed_rows_per_seq(H, Q_LEN)
    assert rows > 0 and state.prequantized_q_rows_per_seq == rows
    return mgr, md


def _next_step(md, seq_lens, seed):
    """The next same-shape step: every request appends this step's :data:`Q_LEN` tokens (all
    drafts accepted) with new KV rows and new query rows. Device tensors a CUDA graph reads are
    updated in place; the generation lengths and plans of the last step are invalidated as the
    backend's ``prepare`` does. Returns the new lengths."""
    from tensorrt_llm._torch.attention_backend.fp4_mla import scatter_fp4_mla_kv_cache

    torch.manual_seed(seed)
    dev = torch.device("cuda")
    num_queries = len(seq_lens) * Q_LEN
    new_lens = [s + Q_LEN for s in seq_lens]
    assert all(-(-s // PAGE) == -(-e // PAGE) for s, e in zip(seq_lens, new_lens))
    positions = torch.cat(
        [torch.arange(s, s + Q_LEN, dtype=torch.int32, device=dev) for s in seq_lens]
    )
    md.kv_lens_cuda_runtime.copy_(torch.tensor(new_lens, dtype=torch.int32, device=dev))
    md.positions.copy_(positions)
    md.helix_position_offsets.copy_(positions)
    md.helix_local_slots.copy_(positions)
    md.helix_kv_bounds.copy_(positions + 1)
    md.fp4_mla_generation_lengths_num_tokens = -1
    md.fp4_mla_generation_lengths_num_seqs = -1
    md.fp4_mla_generation_lengths_num_contexts = -1
    md._fp4_mla_packed_plan_key = None
    latent = (torch.randn(num_queries, LORA + ROPE, device=dev) * 0.5).clamp_(-3.0, 3.0).bfloat16()
    q_nope = torch.randn(num_queries, H, LORA, device=dev).clamp_(-4.0, 4.0).bfloat16()
    q_pe = torch.randn(num_queries, H, ROPE, device=dev).clamp_(-4.0, 4.0).bfloat16()
    q_quant_input = torch.cat((q_nope, torch.zeros_like(q_pe)), dim=-1).contiguous()
    rotary_cos_sin = torch.zeros((max(new_lens) + PAGE, ROPE, 2), dtype=torch.float32, device=dev)
    rotary_cos_sin[..., 0] = 1.0
    assert scatter_fp4_mla_kv_cache(
        md,
        latent,
        layer_idx=0,
        token_offset=0,
        phase="generation",
        local_layer=0,
        v_head_dim=LORA,
        rotary_cos_sin=rotary_cos_sin,
        q_pe=q_pe,
        q_rope_out=q_quant_input[..., LORA:],
        q_quant_input=q_quant_input,
        helix_position_offsets=md.helix_position_offsets,
        helix_is_inactive_rank=md.helix_is_inactive_rank,
    )
    assert md._fp4_mla_q_batch_capacity == num_queries
    torch.cuda.synchronize()
    return new_lens


def _buffers(n):
    num_tokens = n * Q_LEN
    q = torch.empty(num_tokens, H, LORA + ROPE, device="cuda", dtype=torch.bfloat16)
    out = torch.empty(num_tokens, H, LORA, device="cuda", dtype=torch.bfloat16)
    stats = torch.empty(num_tokens, H, 2, device="cuda", dtype=torch.float32)
    return q, out, stats


def _launch(decode, md, q, out, stats):
    """One decode of every query row of the step into ``out`` / ``stats`` (no synchronization)."""
    decode(
        md,
        0,
        0,
        q,
        out,
        sm_scale=SM_SCALE,
        kv_lora_rank=LORA,
        qk_rope_head_dim=ROPE,
        prequantized_q=md._fp4_mla_prequantized_q,
        prequantized_q_sf=md._fp4_mla_prequantized_q_sf,
        q_batch_capacity=md._fp4_mla_q_batch_capacity,
        softmax_stats_tensor=stats,
    )


def _run(decode, md, n, *, target):
    """A fresh eager decode of the step; returns (output, stats)."""
    q, out, stats = _buffers(n)
    out.fill_(float("nan"))
    stats.fill_(float("nan"))
    if target:
        _target_decode().begin_step(md)
    _launch(decode, md, q, out, stats)
    torch.cuda.synchronize()
    return out, stats


def _this_trees_decode():
    from tensorrt_llm._torch.attention_backend.fp4_mla import run_fp4_mla_attention_decode

    return run_fp4_mla_attention_decode


def _assert_matches(got, ref):
    """Per (token, head) row: relative L2 error and cosine against this tree's decode; the Helix
    statistics within the target's FP4 decode tolerance."""
    out, stats = got
    ref_out, ref_stats = ref
    assert not torch.isnan(out).any() and not torch.isnan(stats).any()
    got_rows = out.float().reshape(-1, LORA)
    ref_rows = ref_out.float().reshape(-1, LORA)
    ref_norms = torch.linalg.vector_norm(ref_rows, dim=1)
    assert bool((ref_norms > 1e-3).all())
    relative = torch.linalg.vector_norm(got_rows - ref_rows, dim=1) / ref_norms
    cosine = (got_rows * ref_rows).sum(1) / (torch.linalg.vector_norm(got_rows, dim=1) * ref_norms)
    assert float(relative.max()) < 0.05, float(relative.max())
    assert float(cosine.min()) > 0.998, float(cosine.min())
    torch.testing.assert_close(stats[..., 0], ref_stats[..., 0], atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(stats[..., 1], ref_stats[..., 1], atol=5e-2, rtol=2e-2)


def _assert_bitwise(got, ref):
    assert torch.equal(got[0].view(torch.int16), ref[0].view(torch.int16))
    assert torch.equal(got[1].view(torch.int32), ref[1].view(torch.int32))


@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_eager_decode_matches_this_trees_decode_over_two_steps(n):
    mgr, md = _case(n, seed=101 + n)
    try:
        seq_lens = SEQ_LENS[:n]
        for step in range(2):
            if step:
                seq_lens = _next_step(md, seq_lens, seed=211 + n)
            ref = _run(_this_trees_decode(), md, n, target=False)
            got = _run(_target_decode().run_decode, md, n, target=True)
            _assert_matches(got, ref)
            # A second decode of the same step finds its plan current and repeats bit for bit.
            _assert_bitwise(_run(_target_decode().run_decode, md, n, target=False), got)
    finally:
        mgr.shutdown()


@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_cuda_graph_replay_matches_eager_and_this_trees_decode_over_two_steps(n):
    """One capture per batch size (graph-mode metadata: the bucket's exact task capacity, the
    generation lengths fused with the plan inside the graph), replayed for two steps."""
    target = _target_decode()
    mgr, md = _case(n, seed=307 + n)
    try:
        md.is_cuda_graph = True
        q, out, stats = _buffers(n)
        # Warm up on a side stream: compiles the kernels and allocates the bucket's workspaces.
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            target.begin_step(md)
            _launch(target.run_decode, md, q, out, stats)
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()
        eager = (out.clone(), stats.clone())

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            target.begin_step(md)
            _launch(target.run_decode, md, q, out, stats)
        assert md._fp4_mla_generation_lengths_capture_recorded

        seq_lens = SEQ_LENS[:n]
        for step in range(2):
            if step:
                seq_lens = _next_step(md, seq_lens, seed=401 + n)
                # The eager decode of this step on the graph-mode metadata.
                eager = _run(target.run_decode, md, n, target=True)
            ref = _run(_this_trees_decode(), md, n, target=False)
            out.fill_(float("nan"))
            stats.fill_(float("nan"))
            graph.replay()
            torch.cuda.synchronize()
            replayed = (out.clone(), stats.clone())
            _assert_bitwise(replayed, eager)
            _assert_matches(replayed, ref)
        del graph
    finally:
        mgr.shutdown()

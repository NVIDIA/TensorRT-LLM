# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Parity tests for the SM103 FP8 prefill sampled-pivot Top-K selector."""

import pytest
import torch


@pytest.mark.cpu_only
@pytest.mark.parametrize("keys", [4096, 102400, 106483, 139261, 401405])
def test_sample_step_covers_all_64_page_offsets(keys):
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__dep.kernels.attention import (
        fp8_hybrid_topk,
    )

    sample = range(0, keys, fp8_hybrid_topk._sample_step(keys))
    assert len(sample) <= 1024
    assert {column % 64 for column in sample[:64]} == set(range(64))


@pytest.mark.parametrize(
    ("rows", "keys", "prefix"),
    [(4096, 106483, 102144), (7681, 139261, 131534), (7169, 401405, 394217)],
)
def test_sampled_prefill_topk_matches_causal_gvr_with_ties(monkeypatch, rows, keys, prefix):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3):
        pytest.skip("Requires SM103")
    if torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count != 152:
        pytest.skip("Requires the 152-SM prefill schedule")

    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.attention.gvr_topk_decode_host import (
        run_prefill,
    )
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.attention.prefill_mqa_schedule import (
        prefill_mqa_schedule,
    )
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__dep.kernels.attention import (
        fp8_hybrid_topk,
    )
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.fp8_mqa_logits import (
        fp8_mqa_logits,
    )

    generator = torch.Generator(device="cuda").manual_seed(61)
    q = torch.randn(rows, 32, 128, device="cuda", dtype=torch.float16, generator=generator)
    q[0].zero_()
    q = q.to(torch.float8_e4m3fn)
    k = torch.randn(keys, 128, device="cuda", dtype=torch.float16, generator=generator).to(q.dtype)
    w = torch.randn(rows, 32, device="cuda", generator=generator)
    scale = torch.rand(keys, device="cuda", generator=generator)
    out = torch.empty((rows, 2048), device="cuda", dtype=torch.int32)

    runner = fp8_hybrid_topk.HybridTopK()
    if rows == 4096:
        # Lowering DeepGEMM's effective SM count must safely fall back (return False).
        with monkeypatch.context() as mp:
            mp.setattr(fp8_hybrid_topk, "get_num_sms", lambda: 128)
            assert not runner.run(q, w, k, scale, out, prefix)
    if rows % 8:
        out.fill_(-3)
        assert not runner.run(q, w[:, :1].expand_as(w), k, scale, out, prefix)
        assert (out == -3).all()
        # DeepGEMM plain RuntimeError OOM on dense tail must also fall back cleanly.
        with monkeypatch.context() as mp:

            def _oom(*a, **kw):
                raise RuntimeError("CUDA out of memory. Tried to allocate 1.00 GiB")

            mp.setattr(fp8_hybrid_topk, "fp8_mqa_logits", _oom)
            assert not runner.run(q, w, k, scale, out, prefix)

    selected = torch.tensor([0, 1, 271, rows // 2, rows - 8, rows - 2, rows - 1], device="cuda")
    if rows == 4096:
        observed_boundary_sizes: list[list[int]] = []
        orig_repair = fp8_hybrid_topk._repair

        def _spy_repair(q_arg, k_arg, w_arg, ks_arg, out_arg, sizes_arg, prefix_arg):
            observed_boundary_sizes.append(sizes_arg[selected, 1].tolist())
            return orig_repair(q_arg, k_arg, w_arg, ks_arg, out_arg, sizes_arg, prefix_arg)

        with monkeypatch.context() as mp:
            mp.setattr(fp8_hybrid_topk, "_repair", _spy_repair)
            assert runner.run(q, w, k, scale, out, prefix)
        assert len(observed_boundary_sizes) == 1
        assert observed_boundary_sizes[0][0] == -1
        assert any(sz >= 0 for sz in observed_boundary_sizes[0][1:]), observed_boundary_sizes[0]
    else:
        assert runner.run(q, w, k, scale, out, prefix)

    ends = (prefix + selected + 1).int()
    starts = torch.zeros_like(ends)
    scores = fp8_mqa_logits(
        q.view(torch.uint8)[selected].view(q.dtype),
        k,
        scale,
        w[selected],
        starts,
        ends,
        schedule_meta=prefill_mqa_schedule(starts, ends, keys, 152),
    )
    reference = torch.empty_like(out[selected])
    run_prefill(scores, starts, ends, reference, keys, prefetch_long_rows=True, use_sfac128=True)
    assert torch.equal(out[selected].sort(dim=-1).values, reference.sort(dim=-1).values)


def test_sampled_prefill_topk_page_biased_scores_certify_and_match_gvr(monkeypatch):
    """With winners concentrated at multiples of 32 (page-offset bias), odd sampling avoids
    mass repair and matches dense causal GVR bit-for-bit across causal stride boundaries."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3):
        pytest.skip("Requires SM103")
    if torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count != 152:
        pytest.skip("Requires the 152-SM prefill schedule")

    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.attention.gvr_topk_decode_host import (
        run_prefill,
    )
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.attention.prefill_mqa_schedule import (
        prefill_mqa_schedule,
    )
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__dep.kernels.attention import (
        fp8_hybrid_topk,
    )
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.fp8_mqa_logits import (
        fp8_mqa_logits,
    )

    rows, keys, prefix = 4096, 106483, 102144
    q = torch.zeros((rows, 32, 128), device="cuda", dtype=torch.float16)
    q[:, 0, 0] = 1.0
    q = q.to(torch.float8_e4m3fn)
    k = torch.zeros((keys, 128), device="cuda", dtype=torch.float16)
    k[:, 0] = 1.0
    k = k.to(q.dtype)
    w = torch.zeros((rows, 32), device="cuda", dtype=torch.float32)
    w[:, 0] = 1.0
    idx = torch.arange(keys, device="cuda", dtype=torch.float32)
    scale = 1.0 + idx / float(keys) + 2.0 * ((torch.arange(keys, device="cuda") % 32) == 0).float()
    out = torch.empty((rows, 2048), device="cuda", dtype=torch.int32)

    repaired_counts: list[int] = []
    orig_repair = fp8_hybrid_topk._repair

    def _spy_repair(q_arg, k_arg, w_arg, ks_arg, out_arg, sizes_arg, prefix_arg):
        repaired_counts.append(int((sizes_arg[:, 1] < 0).sum().item()))
        return orig_repair(q_arg, k_arg, w_arg, ks_arg, out_arg, sizes_arg, prefix_arg)

    runner = fp8_hybrid_topk.HybridTopK()
    with monkeypatch.context() as mp:
        mp.setattr(fp8_hybrid_topk, "_repair", _spy_repair)
        assert runner.run(q, w, k, scale, out, prefix)

    assert len(repaired_counts) == 1
    assert repaired_counts[0] < rows // 16, f"too many repaired rows: {repaired_counts[0]}/{rows}"

    selected = torch.tensor([0, 124, 125, 126, 2047, 4095], device="cuda")
    ends = (prefix + selected + 1).int()
    starts = torch.zeros_like(ends)
    scores = fp8_mqa_logits(
        q.view(torch.uint8)[selected].view(q.dtype),
        k,
        scale,
        w[selected],
        starts,
        ends,
        schedule_meta=prefill_mqa_schedule(starts, ends, keys, 152),
    )
    reference = torch.empty_like(out[selected])
    run_prefill(scores, starts, ends, reference, keys, prefetch_long_rows=True, use_sfac128=True)
    assert torch.equal(out[selected].sort(dim=-1).values, reference.sort(dim=-1).values)

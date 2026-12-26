# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Parity tests for the SM103 FP8 prefill sampled-pivot Top-K selector."""

import pytest
import torch


@pytest.fixture
def fp8_hybrid_topk():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3):
        pytest.skip("Requires SM103")
    if torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count != 152:
        pytest.skip("Requires the 152-SM prefill schedule")

    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__dep.kernels.attention import (
        fp8_hybrid_topk,
    )

    return fp8_hybrid_topk


def _check_causal_gvr(q, k, scale, w, out, prefix, selected):
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.attention.gvr_topk_decode_host import (
        run_prefill,
    )
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.attention.prefill_mqa_schedule import (
        prefill_mqa_schedule,
    )
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.fp8_mqa_logits import (
        fp8_mqa_logits,
    )

    keys = k.shape[0]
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


@pytest.mark.parametrize(
    ("rows", "keys", "prefix"),
    [
        (4096, 106483, 102144),
        (10177, 98307, 88071),
        (7681, 110593, 102891),
        (6657, 229373, 222699),
        (3773, 596092, 592319),
    ],
)
def test_sampled_prefill_topk_matches_causal_gvr_with_ties(
    monkeypatch, fp8_hybrid_topk, rows, keys, prefix
):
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
            tail_rows = []

            def _oom(queries, *args, **kwargs):
                if queries.data_ptr() != q[rows - rows % 8 :].data_ptr():
                    return fp8_mqa_logits(queries, *args, **kwargs)
                tail_rows.append(len(queries))
                raise RuntimeError("CUDA out of memory. Tried to allocate 1.00 GiB")

            mp.setattr(fp8_hybrid_topk, "fp8_mqa_logits", _oom)
            assert not runner.run(q, w, k, scale, out, prefix)
            assert tail_rows == [rows % 8]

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

    _check_causal_gvr(q, k, scale, w, out, prefix, selected)

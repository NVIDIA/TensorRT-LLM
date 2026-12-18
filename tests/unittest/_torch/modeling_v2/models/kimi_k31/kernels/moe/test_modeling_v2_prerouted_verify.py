# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM103 coverage for the K31 routed FC2 consumer."""

from dataclasses import replace

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="requires SM103",
)


def test_tp8_multicast_prefetch_window() -> None:
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.moe.moe_tail_splitk_multicast_gemm import (
        SplitKMulticastUpProjection,
    )

    projection = SplitKMulticastUpProjection(
        latent_dim=3584, hidden_dim=7168, shard_dim=896, max_m=32
    )
    tokens = torch.empty((32, 3584), device="cuda", dtype=torch.bfloat16)
    storage = tokens.new_empty(6144 * 7168 + 1)
    weight = storage[:-1].view(6144, 7168)
    for m in (24, 30):
        x = tokens[:m]
        assert projection._prefetch_ptr(weight, x) == weight.data_ptr()
        assert projection._prefetch_ptr(weight[:3808], x) == weight.data_ptr()
        assert projection._prefetch_ptr(weight, tokens[: m - 1]) == 0
        assert projection._prefetch_ptr(weight, tokens[: m + 1]) == 0
        assert projection._prefetch_ptr(None, x) == 0
        assert projection._prefetch_ptr(storage[1:].view_as(weight), x) == 0
        assert projection._prefetch_ptr(weight.view(7168, 6144).T, x) == 0
        assert projection._prefetch_ptr(weight.view(torch.int16), x) == 0
        assert projection._prefetch_ptr(weight[:3072], x) == 0


def test_prerouted_verify_dispatch(monkeypatch) -> None:
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.moe import (
        moe_tail_collective as col,
    )
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.moe.moe_tail_routed_output import (
        PreroutedFC2Output,
        UnfinalizedRoutedOutput,
    )

    plan = col.MnnvlNormPlan(3584, 9, 8, 16, ((16, 112, 4),))
    rows = torch.empty((128, 3584), device="cuda", dtype=torch.bfloat16)
    weights = rows.new_empty((8, 16))
    slots = rows.new_empty((8, 16), dtype=torch.int32)
    marked = PreroutedFC2Output(rows, weights, slots)
    monkeypatch.delenv("TRTLLM_K31_MOE_TAIL_EARLY_PDL", raising=False)
    use = col._use_prerouted_verify
    assert use(marked, 8, 16, 7168, plan)
    assert not use(UnfinalizedRoutedOutput(*marked), 8, 16, 7168, plan)
    assert not use(rows, 8, 16, 7168, plan)
    assert not use(marked, 7, 16, 7168, plan)
    assert not use(marked, 8, 8, 7168, plan)
    assert not use(marked, 8, 16, 7168, None)
    assert not use(PreroutedFC2Output(rows, weights, slots[:7]), 8, 16, 7168, plan)
    assert not use(marked, 8, 16, 7168, replace(plan, oneshot_max_rows=7))
    assert not use(marked, 8, 16, 7168, replace(plan, oneshot_rank_chunk=16))
    assert not use(marked, 8, 16, 7168, replace(plan, geometries=((16, 64, 7),)))
    tp8 = col.MnnvlNormPlan(3584, 18, 8, 8, ((32, 112, 4),))
    weights8 = rows.new_empty((30, 16))
    slots8 = rows.new_empty((30, 16), dtype=torch.int32)
    for m in (18, 24, 29, 30):
        source = PreroutedFC2Output(rows, weights8[:m], slots8[:m])
        assert use(source, m, 8, 7168, tp8) == (m in (24, 30))
        assert not use(UnfinalizedRoutedOutput(*source), m, 8, 7168, tp8)
        assert not use(source, m, 16, 7168, tp8)
        assert not use(source, m, 8, 7168, replace(tp8, twoshot_rank_chunk=4))
    assert not use(source, 30, 8, 7168, replace(tp8, geometries=((24, 112, 4),)))
    monkeypatch.setenv("TRTLLM_K31_MOE_TAIL_EARLY_PDL", "0")
    assert not use(source, 30, 8, 7168, tp8)
    assert not use(marked, 8, 16, 7168, plan)


def test_prerouted_verify_slot_order():
    import cuda.bindings.driver as cuda
    import cutlass.cute as cute
    from cutlass import Int64

    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.moe import (
        moe_tail_collective as col,
    )
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.moe import (
        moe_tail_primitives as prim,
    )

    @cute.kernel
    def finalize(y: cute.Tensor, slots: cute.Tensor, weights: cute.Tensor, out: cute.Tensor):
        token, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        routes = col._load_top16_routes(slots, weights, token)
        cute.arch.griddepcontrol_wait()
        addr = Int64((y.iterator + tid * 8).toint())
        packed = prim.finalize_prerouted_top16_bf16(addr, routes)
        dst = Int64((out.iterator + token * 3584 + tid * 8).toint())
        prim.store_global_u32x4(dst, prim.sanitize_negative_zero(packed))

    @cute.jit
    def launch(
        y: cute.Tensor,
        slots: cute.Tensor,
        weights: cute.Tensor,
        out: cute.Tensor,
        stream: cuda.CUstream,
    ):
        finalize(y, slots, weights, out).launch(
            grid=(8, 1, 1), block=(448, 1, 1), stream=stream, use_pdl=True
        )

    rng = torch.Generator(device="cuda").manual_seed(417)
    y = torch.randn((256, 3584), generator=rng, device="cuda", dtype=torch.bfloat16)
    slots = torch.zeros((8, 16), dtype=torch.int32, device="cuda")
    weights = y.new_zeros((8, 16))
    out = y.new_empty((8, 3584))
    args = [prim.to_cute(t) for t in (y, slots, weights, out)]
    launch(*args, cuda.CUstream(torch.cuda.current_stream().cuda_stream))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        launch(*args, cuda.CUstream(torch.cuda.current_stream().cuda_stream))

    for stride in (1, 2, 13, 255):
        slots.copy_((torch.arange(128, device="cuda").view_as(slots) * stride + 31) % 256)
        slots[0].fill_(-1)
        slots[2:, ::2].fill_(-7)
        slots[3, 1:-1].fill_(-1)
        weights.normal_(generator=rng)
        weights[0].fill_(float("nan"))
        y.normal_(generator=rng)
        out.fill_(float("nan"))
        graph.replay()
        acc = torch.zeros_like(out, dtype=torch.float32)
        for k in range(16):
            idx = slots[:, k]
            product = y[idx.clamp_min(0).long()].float() * weights[:, k, None].float()
            acc += torch.where(idx[:, None] >= 0, product, 0.0)
        expected = acc.bfloat16()
        expected.masked_fill_(expected == 0, 0.0)
        torch.testing.assert_close(
            out.view(torch.int16), expected.view(torch.int16), rtol=0, atol=0
        )


def test_one_shot_preserves_mnnvl_order_across_verify_sizes(monkeypatch):
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.moe import (
        moe_tail_collective as col,
    )
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.moe import moe_tail_latent as tail
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.moe.moe_tail_mnnvl_norm import (
        norm_geometry,
    )

    monkeypatch.delenv(tail.ENV_TEP16_TAIL_ONESHOT_MAX_ROWS, raising=False)
    assert tail.fused_tail_rows(16, 48).oneshot_max == 16
    monkeypatch.setenv(tail.ENV_TEP16_TAIL_ONESHOT_MAX_ROWS, "48")
    limit = tail.fused_tail_rows(16, 48).oneshot_max
    assert limit == 48
    plan = col.MnnvlNormPlan(3584, 9, 8, 16, ((38, 112, 4), (limit, 224, 2)))
    compiled = set()

    def compile_kernel(**kwargs):
        compiled.add((kwargs["max_m"], kwargs["role_mode"], kwargs["norm_plan"]))

    def launch(latent, *args, **kwargs):
        rows = latent.shape[0]
        key = kwargs["max_m"], kwargs["role_mode"], kwargs["norm_plan"]
        assert key in compiled
        assert kwargs["norm_plan"].geometries == (
            (kwargs["max_m"], *norm_geometry(rows, 3584, 152)),
        )

    monkeypatch.setattr(col, "compile_kernel", compile_kernel)
    monkeypatch.setattr(col, "launch", launch)
    buf = torch.empty(1)
    collective = col.CollectiveKernel(
        rank=0,
        tp_size=16,
        latent_dim=3584,
        hidden_dim=7168,
        max_m=limit,
        rms_eps=1e-5,
        routed_workspace=buf,
        routed_flags=buf,
        routed_multicast_ptr=0,
        shared_workspace=buf,
        shared_flags=buf,
        shared_peer_ptrs=buf,
        norm_plan=plan,
    )
    x = torch.empty(limit, 3584, dtype=torch.bfloat16)
    shared = torch.empty(limit, 7168, dtype=torch.bfloat16)
    for rows in (38, 39, 42, 48, 36, 8):
        collective(x[:rows], shared[:rows], x[0])
    collective.reduce_shared(shared[:8])
    collective.routed_after_shared(x[:8], shared[:8], x[0])

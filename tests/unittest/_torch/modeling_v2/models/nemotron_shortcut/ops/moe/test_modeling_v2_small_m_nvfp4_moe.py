# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Certified-cell and edge-case tests for SmallMNvfp4Moe and SmallMNvfp4PreQMoe."""

from __future__ import annotations

from collections.abc import Callable

import pytest
import torch

from tensorrt_llm._torch.cute_dsl_utils import set_sm_reserve, sm_reserve
from tensorrt_llm._torch.modeling_v2.catalog._op import Cell
from tensorrt_llm._torch.modeling_v2.catalog.quantization.fp4_quantize import fp4_quantize
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.moe.small_m_nvfp4_moe import (
    new_state,
    small_m_nvfp4_moe,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.moe.small_m_nvfp4_preq_moe import (
    small_m_nvfp4_preq_moe,
)

__extra_import_path__ = ["../../../.."]
from _validating import certifying, validating  # noqa: E402,F401

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() not in ((10, 0), (10, 3), (10, 7)),
    reason="SmallMExpertEngine requires Blackwell SM100/SM103/SM107",
)

CLAMP = 7.0


def _quantize_experts(
    weight_bf16: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    experts, out_f, in_f = weight_bf16.shape
    packed = []
    scales = []
    alphas = []
    for e in range(experts):
        amax = weight_bf16[e].abs().max().float().clamp_min(1e-6)
        inv_s = torch.tensor([(448.0 * 6.0) / amax.item()], dtype=torch.float32, device="cuda")
        q, s = fp4_quantize(weight_bf16[e].contiguous(), inv_s, 16, False, True)
        packed.append(q)
        scales.append(s)
        alphas.append(1.0 / inv_s.item())
    return (
        torch.stack(packed, dim=0).contiguous(),
        torch.stack(scales, dim=0).contiguous(),
        torch.tensor(alphas, dtype=torch.float32, device="cuda"),
    )


def _make_problem(
    tokens: int,
    local_experts: int,
    hidden: int,
    inter: int,
    topk: int,
    ep_rank: int,
    num_slots: int,
    seed: int = 0,
) -> tuple[torch.Tensor, ...]:
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = (torch.randn(tokens, hidden, generator=g, device="cuda") * 0.5).to(torch.bfloat16)
    up_w_bf16 = (torch.randn(local_experts, inter, hidden, generator=g, device="cuda") * 0.08).to(
        torch.bfloat16
    )
    down_w_bf16 = (torch.randn(local_experts, hidden, inter, generator=g, device="cuda") * 0.08).to(
        torch.bfloat16
    )
    up_q, up_s, up_w_scale = _quantize_experts(up_w_bf16)
    down_q, down_s, down_w_scale = _quantize_experts(down_w_bf16)
    # Use non-dyadic inverse scales to avoid exact E2M1 midpoint ties between hardware
    # rcp.approx.ftz quantization and the IEEE FP32 reference.
    up_inv_in = torch.tensor([5.37], dtype=torch.float32, device="cuda")
    down_inv_in = torch.tensor([3.73], dtype=torch.float32, device="cuda")
    up_alpha = (up_w_scale / up_inv_in).contiguous()
    down_alpha = (down_w_scale / down_inv_in).contiguous()
    logits = torch.randn(tokens, num_slots, generator=g, device="cuda")
    ids = torch.topk(logits, topk, dim=-1, sorted=False).indices.to(torch.int32).contiguous()
    scores = torch.softmax(
        torch.randn(tokens, topk, generator=g, device="cuda"), dim=-1
    ).contiguous()
    return (
        x,
        ids,
        scores,
        up_q,
        up_s,
        up_inv_in,
        up_alpha,
        down_q,
        down_s,
        down_inv_in,
        down_alpha,
    )


def _misalign_u8(tensor: torch.Tensor) -> torch.Tensor:
    buf = torch.empty(tensor.numel() + 1, dtype=torch.uint8, device=tensor.device)
    view = buf[1:].view(tensor.shape)
    view.copy_(tensor)
    return view


@pytest.mark.parametrize("cell", small_m_nvfp4_moe.CELLS, ids=lambda c: c.why[:48])
def test_small_m_nvfp4_moe_cells(cell: Cell, certifying: Callable[..., None]) -> None:  # noqa: F811
    certifying(small_m_nvfp4_moe)
    s = cell.spec
    args = _make_problem(
        s["tokens"],
        s["local_experts"],
        s["hidden"],
        s["inter"],
        s["topk"],
        s["ep_rank"],
        s["num_slots"],
        seed=s["tokens"] * 13 + s["ep_rank"],
    )
    in_features = s.get("in_features", s["hidden"])
    out_features = s.get("out_features", s["hidden"])
    if in_features < s["hidden"]:
        args = (args[0][:, :in_features].contiguous(), *args[1:])
    prev_reserve = sm_reserve()
    try:
        if s["local_experts"] >= 32:
            # Force multi-unit scheduling, ring wrap, and TMEM buffer reuse on two CTAs.
            sm_count = torch.cuda.get_device_properties(args[0].device).multi_processor_count
            if sm_count > 2:
                set_sm_reserve(sm_count - 2)
        out = small_m_nvfp4_moe(*args, out_features, s["ep_rank"], CLAMP)
    finally:
        set_sm_reserve(prev_reserve)
    ref = small_m_nvfp4_moe.reference(*args, out_features, s["ep_rank"], CLAMP)
    assert out.shape == (s["tokens"], out_features)
    torch.testing.assert_close(out, ref, rtol=2e-2, atol=2e-2)
    if s["tokens"] == 1:
        flat_args = (*args[:4], args[4].reshape(-1), *args[5:8], args[8].reshape(-1), *args[9:])
        ref_flat = small_m_nvfp4_moe.reference(*flat_args, out_features, s["ep_rank"], CLAMP)
        assert torch.equal(ref, ref_flat)


@pytest.mark.parametrize("cell", small_m_nvfp4_preq_moe.CELLS, ids=lambda c: c.why[:48])
def test_small_m_nvfp4_preq_moe_cells(cell: Cell, certifying: Callable[..., None]) -> None:  # noqa: F811
    certifying(small_m_nvfp4_preq_moe)
    s = cell.spec
    (
        x,
        ids,
        scores,
        up_q,
        up_s,
        up_inv_in,
        up_alpha,
        down_q,
        down_s,
        down_inv_in,
        down_alpha,
    ) = _make_problem(
        s["tokens"],
        s["local_experts"],
        s["hidden"],
        s["inter"],
        s["topk"],
        s["ep_rank"],
        s["num_slots"],
        seed=s["tokens"] * 29 + s["ep_rank"],
    )
    x_q, x_sf = fp4_quantize(x.contiguous(), up_inv_in, 16, False, False)
    out = small_m_nvfp4_preq_moe(
        x_q,
        x_sf,
        ids,
        scores,
        up_q,
        up_s,
        up_alpha,
        down_q,
        down_s,
        down_inv_in,
        down_alpha,
        s["hidden"],
        s["ep_rank"],
        CLAMP,
    )
    ref = small_m_nvfp4_preq_moe.reference(
        x_q,
        x_sf,
        ids,
        scores,
        up_q,
        up_s,
        up_alpha,
        down_q,
        down_s,
        down_inv_in,
        down_alpha,
        s["hidden"],
        s["ep_rank"],
        CLAMP,
    )
    torch.testing.assert_close(out, ref, rtol=2e-2, atol=2e-2)
    if s["tokens"] == 1:
        ref_flat = small_m_nvfp4_preq_moe.reference(
            x_q,
            x_sf,
            ids,
            scores,
            up_q,
            up_s.reshape(-1),
            up_alpha,
            down_q,
            down_s.reshape(-1),
            down_inv_in,
            down_alpha,
            s["hidden"],
            s["ep_rank"],
            CLAMP,
        )
        assert torch.equal(ref, ref_flat)


def test_small_m_empty_local_experts_and_skewed_cuda_graph() -> None:
    # Empty local experts (all tokens routed to ep_rank=0 while running ep_rank=1).
    args = _make_problem(16, 4, 256, 256, 2, ep_rank=1, num_slots=8, seed=101)
    x, ids, scores, *rest = args
    remote_ids = torch.tensor([[0, 1]] * 16, dtype=torch.int32, device="cuda")
    out_zero = small_m_nvfp4_moe(x, remote_ids, scores, *rest, 256, 1, CLAMP)
    assert torch.count_nonzero(out_zero) == 0

    # Skewed routing (all 48 tokens to two local experts, splitting across n_max=32 segments)
    # captured and replayed inside a CUDA graph.
    args48 = _make_problem(48, 4, 256, 256, 2, ep_rank=0, num_slots=4, seed=202)
    x48, _, scores48, *rest48 = args48
    skewed_ids = torch.tensor([[0, 1]] * 48, dtype=torch.int32, device="cuda")
    ref = small_m_nvfp4_moe.reference(x48, skewed_ids, scores48, *rest48, 256, 0, CLAMP)
    # Warmup before graph capture.
    _ = small_m_nvfp4_moe(x48, skewed_ids, scores48, *rest48, 256, 0, CLAMP)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        graphed = small_m_nvfp4_moe(x48, skewed_ids, scores48, *rest48, 256, 0, CLAMP)
    g.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(graphed, ref, rtol=2e-2, atol=2e-2)

    # Overwrite the captured routing ids in place with remote experts and replay again.
    remote48 = torch.tensor([[4, 5]] * 48, dtype=torch.int32, device="cuda")
    skewed_ids.copy_(remote48)
    g.replay()
    torch.cuda.synchronize()
    eager_remote = small_m_nvfp4_moe(x48, remote48, scores48, *rest48, 256, 0, CLAMP)
    assert torch.count_nonzero(graphed) == 0
    assert torch.equal(graphed, eager_remote)

    # Overwrite with a new local expert pair and replay against an eager call with explicit state.
    local48 = torch.tensor([[2, 3]] * 48, dtype=torch.int32, device="cuda")
    skewed_ids.copy_(local48)
    g.replay()
    torch.cuda.synchronize()
    eager_local = small_m_nvfp4_moe(
        x48, local48, scores48, *rest48, 256, 0, CLAMP, state=new_state(x48.device)
    )
    assert torch.count_nonzero(graphed) > 0
    torch.testing.assert_close(graphed, eager_local, rtol=1e-5, atol=1e-5)


def test_small_m_rejects_invalid_and_misaligned_inputs() -> None:
    args = _make_problem(4, 4, 256, 256, 2, ep_rank=0, num_slots=4, seed=303)
    bad_scale = torch.ones(4, dtype=torch.float32, device="cuda")
    bad_args = (*args[:9], bad_scale, args[10])
    with validating(small_m_nvfp4_moe), pytest.raises(AssertionError):
        small_m_nvfp4_moe(*bad_args, 256, 0, CLAMP)

    # Unaligned packed weights fail both validation and direct launch.
    bad_up = _misalign_u8(args[3])
    misaligned_weight_args = (*args[:3], bad_up, *args[4:])
    with validating(small_m_nvfp4_moe), pytest.raises(AssertionError):
        small_m_nvfp4_moe(*misaligned_weight_args, 256, 0, CLAMP)
    with pytest.raises(ValueError, match="up_weight must be 32-byte aligned"):
        small_m_nvfp4_moe(*misaligned_weight_args, 256, 0, CLAMP)

    # Unaligned pre-quantized operands fail validation and copy into aligned storage on direct call.
    x, ids, scores, up_q, up_s, up_inv_in, up_alpha, down_q, down_s, down_inv_in, down_alpha = args
    x_q, x_sf = fp4_quantize(x.contiguous(), up_inv_in, 16, False, False)
    bad_xq = _misalign_u8(x_q)
    bad_xsf = _misalign_u8(x_sf)
    with validating(small_m_nvfp4_preq_moe), pytest.raises(AssertionError):
        small_m_nvfp4_preq_moe(
            bad_xq,
            x_sf,
            ids,
            scores,
            up_q,
            up_s,
            up_alpha,
            down_q,
            down_s,
            down_inv_in,
            down_alpha,
            256,
            0,
            CLAMP,
        )
    with validating(small_m_nvfp4_preq_moe), pytest.raises(AssertionError):
        small_m_nvfp4_preq_moe(
            x_q,
            bad_xsf,
            ids,
            scores,
            up_q,
            up_s,
            up_alpha,
            down_q,
            down_s,
            down_inv_in,
            down_alpha,
            256,
            0,
            CLAMP,
        )
    out = small_m_nvfp4_preq_moe(
        bad_xq,
        bad_xsf,
        ids,
        scores,
        up_q,
        up_s,
        up_alpha,
        down_q,
        down_s,
        down_inv_in,
        down_alpha,
        256,
        0,
        CLAMP,
    )
    ref = small_m_nvfp4_preq_moe.reference(
        x_q,
        x_sf,
        ids,
        scores,
        up_q,
        up_s,
        up_alpha,
        down_q,
        down_s,
        down_inv_in,
        down_alpha,
        256,
        0,
        CLAMP,
    )
    torch.testing.assert_close(out, ref, rtol=2e-2, atol=2e-2)


def test_small_m_per_stream_state_isolation() -> None:
    """Verify two non-default CUDA streams overlap concurrently with independent default state."""
    from tensorrt_llm._torch.modeling_v2.catalog.quantization.fp4_quantize import fp4_quantize
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.kernels.moe.small_m_experts import (
        activation_table,
        small_m_experts,
    )

    args_a = _make_problem(64, 16, 512, 512, 4, ep_rank=0, num_slots=16, seed=401)
    args_b = _make_problem(64, 16, 512, 512, 4, ep_rank=0, num_slots=16, seed=402)
    ref_a = small_m_nvfp4_moe.reference(*args_a, 512, 0, CLAMP)
    ref_b = small_m_nvfp4_moe.reference(*args_b, 512, 0, CLAMP)

    def _prep(args):
        x, ids, scores, up_q, up_s, up_inv, up_a, dn_q, dn_s, dn_inv, dn_a = args
        x_q, x_sf = fp4_quantize(x.contiguous(), up_inv, 16, False, False)
        out = torch.empty((x.shape[0], 512), dtype=torch.float32, device=x.device)
        return (x_q, x_sf, ids, scores, up_q, up_s, up_a, dn_q, dn_s, dn_inv, dn_a, out)

    from tensorrt_llm._torch.cute_dsl_utils import sm_reserve

    dev = args_a[0].device
    sm_count = torch.cuda.get_device_properties(dev).multi_processor_count
    avail_sms = sm_count - sm_reserve()
    # Cap each launch to at most half of available SMs so both persistent grids execute concurrently.
    half_spare = avail_sms - max(1, avail_sms // 2)
    table = activation_table(CLAMP, torch.device("cuda"))
    assert table[0].device == dev
    assert activation_table(CLAMP, dev)[0].data_ptr() == table[0].data_ptr()

    prep_a = _prep(args_a)
    prep_b = _prep(args_b)

    # Also verify invalid table device and excessive combined SM reservation are rejected.
    cpu_table = (table[0].cpu(), table[1], table[2])
    with pytest.raises(ValueError, match="activation table"):
        small_m_experts(*prep_a, cpu_table, ep_rank=0)
    with pytest.raises(ValueError, match="spare_sms"):
        small_m_experts(*prep_a, table, ep_rank=0, spare_sms=avail_sms)

    stream_a = torch.cuda.Stream(device=dev)
    stream_b = torch.cuda.Stream(device=dev)
    gate_stream = torch.cuda.Stream(device=dev)

    # Warm both streams so compilation and per-stream state allocation happen before overlap.
    with torch.cuda.stream(stream_a):
        small_m_experts(*prep_a, table, ep_rank=0, spare_sms=half_spare)
    with torch.cuda.stream(stream_b):
        small_m_experts(*prep_b, table, ep_rank=0, spare_sms=half_spare)
    torch.cuda.synchronize(dev)

    # Hold both streams behind a brief GPU gate op so Python enqueues all overlapping calls first.
    gate_a = torch.randn((1024, 1024), dtype=torch.bfloat16, device=dev)
    gate_b = torch.randn((1024, 1024), dtype=torch.bfloat16, device=dev)
    start_ev = torch.cuda.Event()
    done_a = torch.cuda.Event()
    done_b = torch.cuda.Event()
    with torch.cuda.stream(gate_stream):
        _ = gate_a @ gate_b
        start_ev.record(gate_stream)

    stream_a.wait_event(start_ev)
    stream_b.wait_event(start_ev)
    outs_a = [torch.empty_like(prep_a[-1]) for _ in range(4)]
    outs_b = [torch.empty_like(prep_b[-1]) for _ in range(4)]
    for out_a, out_b in zip(outs_a, outs_b):
        with torch.cuda.stream(stream_a):
            small_m_experts(*prep_a[:-1], out_a, table, ep_rank=0, spare_sms=half_spare)
        with torch.cuda.stream(stream_b):
            small_m_experts(*prep_b[:-1], out_b, table, ep_rank=0, spare_sms=half_spare)
    done_a.record(stream_a)
    done_b.record(stream_b)
    done_a.synchronize()
    done_b.synchronize()

    for out_a, out_b in zip(outs_a, outs_b):
        torch.testing.assert_close(out_a, ref_a, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(out_b, ref_b, rtol=2e-2, atol=2e-2)


def test_small_m_high_topk_decode_segment_cap() -> None:
    """Verify small-M decode (n_max=16, mask_words=2) compiles and matches at high topk."""
    args = _make_problem(16, 32, 256, 256, 22, ep_rank=0, num_slots=32, seed=505)
    out = small_m_nvfp4_moe(*args, 256, 0, CLAMP)
    ref = small_m_nvfp4_moe.reference(*args, 256, 0, CLAMP)
    torch.testing.assert_close(out, ref, rtol=2e-2, atol=2e-2)

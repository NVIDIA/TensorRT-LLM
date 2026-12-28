# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The kernel paths of the Praxis-1 MoE boundary against its torch reference.

Each kernel test runs on the GPUs that select the kernel: the CUTLASS fused MoE on the SM120 family,
the trtllm-gen BF16 runner on SM100 and SM103. The layout test of the trtllm-gen runner runs on CPU.
Every test gets an AutoTuner of its own, so none reads the tactics another one tuned.
"""

from types import SimpleNamespace

import pytest
import torch
from _torch.helpers import isolate_autotuner_cache

from tensorrt_llm._torch.autotuner import AutoTuner, autotune
from tensorrt_llm._torch.moe.fused_moe.quantization import BF16TRTLLMGenFusedMoEMethod
from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.components.layers import (
    MoEFeedForward,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.ops import moe_trtllm_gen
from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.ops.moe import (
    CUTLASS_SMS,
    TRTLLM_GEN_SMS,
    moe_feed_forward,
    pack_routed_experts,
    select_moe_impl,
)
from tensorrt_llm._utils import get_sm_version

SM = get_sm_version() if torch.cuda.is_available() else None
KERNEL_SMS = {"cutlass": CUTLASS_SMS, "trtllm_gen": TRTLLM_GEN_SMS}
# The kernel this GPU selects for bf16 banks, if any.
GPU_KERNEL = next((impl for impl, sms in KERNEL_SMS.items() if SM in sms), None)
SCALE = 2.5


def _kernel(impl: str):
    return pytest.param(
        impl,
        marks=pytest.mark.skipif(
            SM not in KERNEL_SMS[impl], reason=f"the {impl} MoE runs on SM {KERNEL_SMS[impl]}"
        ),
    )


KERNELS = [_kernel("cutlass"), _kernel("trtllm_gen")]
needs_kernel_gpu = pytest.mark.skipif(
    GPU_KERNEL is None, reason=f"no MoE kernel serves SM {SM}; kernels serve {KERNEL_SMS}"
)


@pytest.fixture(autouse=True)
def _fresh_tuner(monkeypatch: pytest.MonkeyPatch) -> None:
    """Give each test on a GPU an AutoTuner of its own; the previous one comes back afterwards."""
    if torch.cuda.is_available():
        isolate_autotuner_cache(monkeypatch)


def _layer_weights(
    experts: int, dim: int, hidden: int, *, device: str = "cuda", seed: int = 0
) -> dict[str, torch.Tensor]:
    """bf16 weights scaled by ``1 / sqrt(fan_in)`` and a float32 routing bias."""
    g = torch.Generator(device=device).manual_seed(seed)

    def randn(*shape: int, fan_in: int) -> torch.Tensor:
        x = torch.randn(*shape, generator=g, device=device, dtype=torch.bfloat16)
        return x.mul_(fan_in**-0.5)

    return dict(
        router_weight=randn(experts, dim, fan_in=dim),
        expert_bias=torch.randn(experts, generator=g, device=device) * 0.05,
        gate_up=randn(experts, dim, 2 * hidden, fan_in=dim),
        down=randn(experts, hidden, dim, fan_in=hidden),
        shared_gate_up=randn(dim, 2 * hidden, fan_in=dim),
        shared_down=randn(hidden, dim, fan_in=hidden),
    )


def _tokens(n: int, dim: int, *, seed: int = 1) -> torch.Tensor:
    g = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randn(n, dim, generator=g, device="cuda", dtype=torch.bfloat16)


def _moe(tokens: torch.Tensor, w: dict, experts, top_k: int) -> torch.Tensor:
    return moe_feed_forward(
        tokens,
        router_weight=w["router_weight"],
        expert_bias=w["expert_bias"],
        experts=experts,
        shared_gate_up=w["shared_gate_up"],
        shared_down=w["shared_down"],
        top_k=top_k,
        routed_scaling_factor=SCALE,
    )


def _assert_bf16_close(out: torch.Tensor, ref: torch.Tensor) -> None:
    """A kernel rounds at other points than the reference: bf16 noise, not a layout error.

    The routed and shared outputs can cancel in their sum, so an element of the sum may differ by
    a bf16 step of the largest values of the layer, whatever its own size.
    """
    assert out.dtype == ref.dtype == torch.bfloat16 and out.shape == ref.shape
    rel_l2 = ((out.float() - ref.float()).norm() / ref.float().norm()).item()
    assert rel_l2 < 1e-2, f"rel-L2 {rel_l2:.3e}"
    scale = max(ref.float().abs().max().item(), 1.0)
    torch.testing.assert_close(out.float(), ref.float(), rtol=2e-2, atol=2e-2 * scale)


def test_trtllm_gen_layout_is_what_the_trtllm_gen_moe_feeds_the_runner():
    """The packed banks equal the BlockMajorK banks TRT-LLM's BF16 trtllm-gen MoE builds."""
    experts, dim, hidden = 3, 256, 128
    g = torch.Generator().manual_seed(0)
    gate_up = torch.randn(experts, dim, 2 * hidden, generator=g).bfloat16()
    down = torch.randn(experts, hidden, dim, generator=g).bfloat16()
    gemm1, gemm2 = moe_trtllm_gen.pack(gate_up, down)
    # TRT-LLM's banks: w3_w1 [E, 2H, C], the up (w3) rows before the gate (w1) rows; w2 [E, C, H].
    w3_w1 = torch.cat([gate_up[..., hidden:], gate_up[..., :hidden]], dim=-1).transpose(1, 2)
    w2 = down.transpose(1, 2)
    module = SimpleNamespace(w3_w1_weight=w3_w1, is_gated_activation=True)
    expected1, expected2 = BF16TRTLLMGenFusedMoEMethod()._transform_expert_stacks_for_trtllm_gen(
        module, w3_w1.contiguous(), w2.contiguous()
    )
    assert gemm1.shape == (experts, dim // 64, 2 * hidden, 64)
    assert gemm2.shape == (experts, hidden // 64, dim, 64)
    assert torch.equal(gemm1, expected1) and torch.equal(gemm2, expected2)


def test_a_kernel_refuses_banks_it_does_not_run():
    g = torch.Generator().manual_seed(0)
    gate_up, down = torch.randn(4, 64, 32, generator=g), torch.randn(4, 16, 64, generator=g)
    with pytest.raises(ValueError, match="does not run"):
        pack_routed_experts(gate_up, down, impl="cutlass")
    with pytest.raises(ValueError, match="does not run"):
        pack_routed_experts(gate_up.bfloat16(), down.bfloat16(), impl="trtllm_gen")


def test_the_trtllm_gen_runner_routes_1_to_32_of_more_experts():
    """Its routing kernels reject other counts, such as a local 128-expert, 33-pick layout."""
    assert moe_trtllm_gen._routes(128, 1) and moe_trtllm_gen._routes(128, 32)
    assert not moe_trtllm_gen._routes(128, 33)
    assert not moe_trtllm_gen._routes(8, 8) and not moe_trtllm_gen._routes(8, 0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the MoE kernels take CUDA banks")
def test_a_top_k_the_trtllm_gen_runner_cannot_route_is_refused_before_packing():
    w = _layer_weights(128, 256, 128)
    gate_up, down = w["gate_up"], w["down"]
    assert moe_trtllm_gen.supports(gate_up, down, 32)
    assert not moe_trtllm_gen.supports(gate_up, down, 33)
    with pytest.raises(ValueError, match="does not run"):
        pack_routed_experts(gate_up, down, top_k=33, impl="trtllm_gen")
    if GPU_KERNEL == "trtllm_gen":
        # Selection falls back to the reference, as for banks the runner does not take.
        assert select_moe_impl(gate_up, down, 32) == "trtllm_gen"
        assert select_moe_impl(gate_up, down, 33) == "torch"


@needs_kernel_gpu
def test_the_gpu_selects_its_kernel_for_bf16_banks_only():
    w = _layer_weights(8, 256, 128)
    assert select_moe_impl(w["gate_up"], w["down"]) == GPU_KERNEL
    assert select_moe_impl(w["gate_up"].float(), w["down"].float()) == "torch"
    assert select_moe_impl(w["gate_up"].cpu(), w["down"].cpu()) == "torch"
    # Widths that are not whole kernel tiles fall back to the reference.
    unaligned = _layer_weights(8, 200, 100)
    assert select_moe_impl(unaligned["gate_up"], unaligned["down"]) == "torch"


@pytest.mark.parametrize("impl", KERNELS)
@pytest.mark.parametrize("num_tokens", [1, 37, 512])
def test_kernel_matches_the_reference(impl, num_tokens):
    experts, dim, hidden, top_k = 16, 256, 128, 4
    w = _layer_weights(experts, dim, hidden)
    tokens = _tokens(num_tokens, dim)
    kernel = pack_routed_experts(w["gate_up"], w["down"], impl=impl)
    reference = pack_routed_experts(w["gate_up"], w["down"], impl="torch")
    assert kernel.impl == impl
    _assert_bf16_close(_moe(tokens, w, kernel, top_k), _moe(tokens, w, reference, top_k))


@pytest.mark.parametrize("impl", KERNELS)
def test_kernel_matches_the_reference_under_skewed_routing(impl):
    """Every token picks expert 3, most experts get no token: the grouped GEMMs' edge cases."""
    experts, dim, hidden, top_k = 16, 256, 128, 2
    w = _layer_weights(experts, dim, hidden)
    w["expert_bias"] = torch.full_like(w["expert_bias"], -10.0)
    w["expert_bias"][3], w["expert_bias"][5] = 10.0, 9.5
    w["expert_bias"][7] = 9.0
    tokens = _tokens(300, dim)
    kernel = pack_routed_experts(w["gate_up"], w["down"], impl=impl)
    reference = pack_routed_experts(w["gate_up"], w["down"], impl="torch")
    _assert_bf16_close(_moe(tokens, w, kernel, top_k), _moe(tokens, w, reference, top_k))


# The autotuner keys of each kernel's custom op.
TUNED_OPS = {
    "cutlass": ("trtllm::fused_moe::gemm1", "trtllm::fused_moe::gemm2"),
    "trtllm_gen": ("trtllm::bf16_moe_runner",),
}


@pytest.mark.parametrize("impl", KERNELS)
def test_kernel_tunes_under_autotune(impl):
    """The pipeline warmup runs the kernels under ``autotune()``: tactics are cached and stay correct."""
    experts, dim, hidden, top_k = 16, 256, 128, 4
    w = _layer_weights(experts, dim, hidden)
    tokens = _tokens(256, dim)
    kernel = pack_routed_experts(w["gate_up"], w["down"], impl=impl)
    reference = pack_routed_experts(w["gate_up"], w["down"], impl="torch")
    cache = AutoTuner.get().profiling_cache
    assert len(cache) == 0  # the test's own tuner
    with autotune(skip_dynamic_tuning_buckets=True):
        _moe(tokens, w, kernel, top_k)
    assert all(cache.get_specific_custom_op(op) for op in TUNED_OPS[impl]), list(cache.cache)
    _assert_bf16_close(_moe(tokens, w, kernel, top_k), _moe(tokens, w, reference, top_k))


@pytest.mark.parametrize("impl", KERNELS)
def test_kernel_path_replays_in_a_cuda_graph(impl):
    """No host sync on the kernel path: the whole layer captures, and a replay reads new tokens."""
    experts, dim, hidden, top_k = 16, 256, 128, 4
    w = _layer_weights(experts, dim, hidden)
    kernel = pack_routed_experts(w["gate_up"], w["down"], impl=impl)
    tokens = _tokens(256, dim)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        _moe(tokens, w, kernel, top_k)
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = _moe(tokens, w, kernel, top_k)
    tokens.copy_(_tokens(256, dim, seed=7))
    graph.replay()
    torch.testing.assert_close(out, _moe(tokens, w, kernel, top_k), rtol=0, atol=0)


def _cuda_ms(fn, iters: int = 5) -> float:
    fn()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def _peak_bytes(fn) -> int:
    """Peak memory ``fn`` allocates above what is allocated when it starts."""
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    fn()
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() - base


@needs_kernel_gpu
def test_a_full_size_layer_packs_in_place_and_beats_the_reference_loop():
    """One Praxis-1 MoE layer (C=3072, H=1280, 128 experts, top 8) on 4096 tokens.

    Packing keeps one copy of the routed banks on the GPU: the checkpoint layout is released. The
    kernel matches the reference loop and runs faster than it.
    """
    experts, dim, hidden, top_k, num_tokens = 128, 3072, 1280, 8, 4096
    with torch.device("meta"):
        layer = MoEFeedForward(
            dim=dim, hidden=hidden, num_experts=experts, top_k=top_k, routed_scaling_factor=SCALE
        )
    layer = layer.to(torch.bfloat16).to_empty(device="cuda").eval()
    g = torch.Generator(device="cuda").manual_seed(0)
    with torch.no_grad():
        for param, fan_in in (
            (layer.router.weight, dim),
            (layer.routed.gate_up_weight, dim),
            (layer.routed.down_weight, hidden),
            (layer.shared.gate_up, dim),
            (layer.shared.down, hidden),
        ):
            param.normal_(0.0, fan_in**-0.5, generator=g)
        layer.expert_bias.normal_(0.0, 0.05, generator=g)
    w = dict(
        router_weight=layer.router.weight,
        expert_bias=layer.expert_bias,
        shared_gate_up=layer.shared.gate_up,
        shared_down=layer.shared.down,
    )
    tokens = _tokens(num_tokens, dim)
    bank_bytes = sum(
        p.numel() * p.element_size()
        for p in (layer.routed.gate_up_weight, layer.routed.down_weight)
    )

    with torch.no_grad():
        reference = pack_routed_experts(
            layer.routed.gate_up_weight, layer.routed.down_weight, impl="torch"
        )
        reference_peak = _peak_bytes(lambda: _moe(tokens, w, reference, top_k))
        expected = _moe(tokens, w, reference, top_k)
        reference_ms = _cuda_ms(lambda: _moe(tokens, w, reference, top_k))

        before = torch.cuda.memory_allocated()
        pack_peak = _peak_bytes(layer.prepare_experts)
        after = torch.cuda.memory_allocated()
        assert layer.impl == GPU_KERNEL
        assert layer.routed.gate_up_weight.numel() == layer.routed.down_weight.numel() == 0
        # The packed banks are buffers of the layer, which the memory monitor counts.
        assert sum(b.numel() * b.element_size() for b in layer.buffers()) >= bank_bytes
        assert abs(after - before) < 64 << 20, (before, after)
        assert pack_peak <= 1.05 * bank_bytes, (pack_peak, bank_bytes)

        # The first call also allocates the kernel's workspace.
        kernel_peak = _peak_bytes(lambda: layer(tokens))
        out = layer(tokens)
        kernel_ms = _cuda_ms(lambda: layer(tokens))
    _assert_bf16_close(out, expected)
    print(
        f"\nfull-size MoE layer, {num_tokens} tokens, SM {SM}, {GPU_KERNEL}: "
        f"reference {reference_ms:.2f} ms (peak +{reference_peak / 2**20:.0f} MiB), "
        f"kernel {kernel_ms:.2f} ms (first call peak +{kernel_peak / 2**20:.0f} MiB); "
        f"banks {bank_bytes / 2**30:.2f} GiB, allocated {before / 2**30:.2f} GiB before "
        f"packing and {after / 2**30:.2f} GiB after, packing peak +{pack_peak / 2**30:.2f} GiB"
    )
    assert kernel_ms < reference_ms

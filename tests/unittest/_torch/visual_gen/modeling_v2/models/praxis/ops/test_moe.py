# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Routing numerics and the torch reference of the Praxis-1 MoE boundary."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.ops.moe import (
    moe_feed_forward,
    pack_routed_experts,
    route_sigmoid_topk,
    routed_experts,
    select_moe_impl,
    shared_expert,
)

pytestmark = pytest.mark.cpu_only

EXPERTS, TOP_K, DIM, HIDDEN, SCALE = 8, 3, 32, 16, 2.5


def _weights(dtype: torch.dtype, seed: int = 0) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)

    def randn(*shape: int, std: float) -> torch.Tensor:
        return (torch.randn(*shape, generator=g) * std).to(dtype)

    return dict(
        router_weight=randn(EXPERTS, DIM, std=0.3),
        expert_bias=torch.randn(EXPERTS, generator=g) * 0.1,
        gate_up=randn(EXPERTS, DIM, 2 * HIDDEN, std=0.2),
        down=randn(EXPERTS, HIDDEN, DIM, std=0.2),
        shared_gate_up=randn(DIM, 2 * HIDDEN, std=0.2),
        shared_down=randn(HIDDEN, DIM, std=0.2),
    )


def _tokens(n: int, dtype: torch.dtype, seed: int = 1) -> torch.Tensor:
    return torch.randn(n, DIM, generator=torch.Generator().manual_seed(seed)).to(dtype)


def test_router_scores_in_float32_and_the_bias_only_selects():
    w = _weights(torch.bfloat16)
    tokens = _tokens(64, torch.bfloat16)
    ids, weights = route_sigmoid_topk(
        tokens, router_weight=w["router_weight"], expert_bias=w["expert_bias"], top_k=TOP_K
    )
    scores = torch.sigmoid(F.linear(tokens.float(), w["router_weight"].float()))
    expected_ids = torch.topk(scores + w["expert_bias"], TOP_K, dim=-1).indices
    assert ids.dtype == torch.int64 and torch.equal(ids, expected_ids)
    picked = scores.gather(-1, ids)
    assert weights.dtype == torch.bfloat16
    assert torch.equal(weights, (picked / picked.sum(-1, keepdim=True)).bfloat16())
    # A large bias forces expert 0 into every top-k, but its weight is still its plain score.
    bias = torch.zeros(EXPERTS)
    bias[0] = 100.0
    ids, weights = route_sigmoid_topk(
        tokens.float(), router_weight=w["router_weight"], expert_bias=bias, top_k=TOP_K
    )
    assert (ids[:, 0] == 0).all()
    picked = scores.gather(-1, ids)
    torch.testing.assert_close(weights, picked / picked.sum(-1, keepdim=True))


def _dense_moe(tokens, w, *, topk_ids, topk_weights) -> torch.Tensor:
    """Float64 reference: every expert on every token, combined with a sparse weight matrix."""
    x = tokens.double()
    combine = torch.zeros(tokens.shape[0], EXPERTS, dtype=torch.float64)
    combine.scatter_add_(1, topk_ids, topk_weights.double())
    gate, up = torch.einsum("tc,ech->eth", x, w["gate_up"].double()).chunk(2, dim=-1)
    out = torch.einsum("eth,ehc->etc", F.silu(gate) * up, w["down"].double())
    return torch.einsum("te,etc->tc", combine, out)


@pytest.mark.parametrize("dtype, tol", [(torch.float32, 1e-5), (torch.bfloat16, 3e-2)])
def test_routed_experts_match_a_dense_combination(dtype, tol):
    w = _weights(dtype)
    tokens = _tokens(64, dtype)
    ids, weights = route_sigmoid_topk(
        tokens, router_weight=w["router_weight"], expert_bias=w["expert_bias"], top_k=TOP_K
    )
    scaled = weights.float() * SCALE
    out = routed_experts(
        tokens, topk_ids=ids, topk_weights=scaled, gate_up=w["gate_up"], down=w["down"]
    )
    assert out.dtype == dtype
    expected = _dense_moe(tokens, w, topk_ids=ids, topk_weights=scaled)
    torch.testing.assert_close(out.double(), expected, rtol=tol, atol=tol)


def test_routed_experts_round_like_a_fused_expert_kernel():
    """bf16 gate|up and activation; float32 down product times the weight, rounded once."""
    w = _weights(torch.bfloat16)
    tokens = _tokens(40, torch.bfloat16)
    ids, weights = route_sigmoid_topk(
        tokens, router_weight=w["router_weight"], expert_bias=w["expert_bias"], top_k=TOP_K
    )
    scaled = weights.float() * SCALE
    out = routed_experts(
        tokens, topk_ids=ids, topk_weights=scaled, gate_up=w["gate_up"], down=w["down"]
    )
    picks = torch.zeros(40, TOP_K, DIM, dtype=torch.bfloat16)
    for e in range(EXPERTS):
        # The picks of expert e in token order: the same rows, in the same order, as the reference.
        token, slot = (ids == e).nonzero(as_tuple=True)
        gate, up = (tokens[token] @ w["gate_up"][e]).chunk(2, dim=-1)
        act = (F.silu(gate.float()) * up.float()).bfloat16()
        down = act.float() @ w["down"][e].float()
        picks[token, slot] = (down * scaled[token, slot][:, None]).bfloat16()
    assert torch.equal(out, picks.float().sum(1).bfloat16())


def test_shared_expert_is_an_eager_swiglu():
    w = _weights(torch.bfloat16)
    tokens = _tokens(8, torch.bfloat16)
    gate, up = (tokens @ w["shared_gate_up"]).chunk(2, dim=-1)
    expected = (F.silu(gate) * up) @ w["shared_down"]
    out = shared_expert(tokens, gate_up=w["shared_gate_up"], down=w["shared_down"])
    assert torch.equal(out, expected)


@pytest.mark.parametrize("device_index, impl", [(0, "trtllm_gen"), (1, "cutlass")])
def test_the_kernel_follows_the_gpu_of_the_banks(monkeypatch, device_index, impl):
    """On a node with an SM100 GPU 0 and an SM120 GPU 1, the banks on each GPU get its kernel."""
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.ops import (
        moe_cutlass,
        moe_trtllm_gen,
    )

    capability = {0: (10, 0), 1: (12, 0)}
    monkeypatch.setattr(
        torch.cuda, "get_device_capability", lambda device: capability[torch.device(device).index]
    )
    monkeypatch.setattr(moe_trtllm_gen, "supports", lambda *args: True)
    monkeypatch.setattr(moe_cutlass, "supports", lambda *args: True)
    banks = SimpleNamespace(device=torch.device("cuda", device_index), dtype=torch.bfloat16)
    assert select_moe_impl(banks, banks, TOP_K) == impl


def test_moe_feed_forward_is_routed_plus_shared():
    w = _weights(torch.bfloat16)
    tokens = _tokens(32, torch.bfloat16)
    assert select_moe_impl(w["gate_up"], w["down"]) == "torch"
    experts = pack_routed_experts(w["gate_up"], w["down"])
    assert experts.impl == "torch"
    assert experts.gate_up is w["gate_up"] and experts.down is w["down"]
    out = moe_feed_forward(
        tokens,
        router_weight=w["router_weight"],
        expert_bias=w["expert_bias"],
        experts=experts,
        shared_gate_up=w["shared_gate_up"],
        shared_down=w["shared_down"],
        top_k=TOP_K,
        routed_scaling_factor=SCALE,
    )
    ids, weights = route_sigmoid_topk(
        tokens, router_weight=w["router_weight"], expert_bias=w["expert_bias"], top_k=TOP_K
    )
    routed = routed_experts(
        tokens,
        topk_ids=ids,
        topk_weights=weights.float() * SCALE,
        gate_up=w["gate_up"],
        down=w["down"],
    )
    shared = shared_expert(tokens, gate_up=w["shared_gate_up"], down=w["shared_down"])
    assert out.dtype == torch.bfloat16 and torch.equal(out, routed + shared)


def test_a_token_is_routed_independently_of_the_other_tokens():
    """Routing reads one token at a time, so a token's output ignores the rest of the batch."""
    w = _weights(torch.float32)
    tokens = _tokens(48, torch.float32)
    experts = pack_routed_experts(w["gate_up"], w["down"])
    kwargs = dict(
        router_weight=w["router_weight"],
        expert_bias=w["expert_bias"],
        experts=experts,
        shared_gate_up=w["shared_gate_up"],
        shared_down=w["shared_down"],
        top_k=TOP_K,
        routed_scaling_factor=SCALE,
    )
    full = moe_feed_forward(tokens, **kwargs)
    other = tokens.clone()
    other[16:] = _tokens(32, torch.float32, seed=7)
    torch.testing.assert_close(
        moe_feed_forward(other, **kwargs)[:16], full[:16], rtol=1e-6, atol=1e-6
    )


def test_pack_rejects_banks_that_are_not_one_layer_of_experts():
    w = _weights(torch.float32)
    with pytest.raises(ValueError, match=r"are not \[E, C, 2H\] and \[E, H, C\]"):
        pack_routed_experts(w["gate_up"], w["down"][:, :-1])

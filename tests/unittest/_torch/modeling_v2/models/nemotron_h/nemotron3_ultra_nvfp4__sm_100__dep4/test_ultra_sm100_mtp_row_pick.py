# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Row-pick regression tests for the ADP4 MTP layer.

The GPU cases run Ultra's forward and production GEMM/norm operations with
deterministic attention, EP and collective boundary doubles. They establish the
row-selection contract, not attention-kernel or distributed-collective accuracy.
"""

import ast
import inspect
import textwrap
from dataclasses import dataclass, field
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from tensorrt_llm._torch.modeling_v2.models.nemotron_h.nemotron3_ultra_nvfp4__sm_100__dep4 import (  # noqa: E501
    mtp,
)
from tensorrt_llm._torch.speculative.interface import draft_layer_picks_rows


def _config(*, full_size: bool = False) -> SimpleNamespace:
    cfg = SimpleNamespace(
        hidden_size=8192 if full_size else 32,
        layer_norm_epsilon=1e-5,
        head_dim=128 if full_size else 16,
        num_attention_heads=64 if full_size else 2,
        num_key_value_heads=2 if full_size else 1,
        moe_shared_expert_intermediate_size=10240 if full_size else 64,
        n_routed_experts=512 if full_size else 8,
        num_experts_per_tok=22 if full_size else 2,
        routed_scaling_factor=5.0,
        moe_latent_size=2048 if full_size else 16,
        moe_intermediate_size=5120 if full_size else 32,
    )
    mapping = SimpleNamespace(
        moe_ep_size=4,
        moe_ep_rank=3,
        world_size=4,
        enable_attention_dp=True,
        cp_size=1,
    )
    return SimpleNamespace(pretrained_config=cfg, mapping=mapping, moe_backend_requested="CUTLASS")


@pytest.mark.cpu_only
@pytest.mark.parametrize("enabled", [False, True])
def test_capability_is_default_off_and_fixed_at_construction(monkeypatch, enabled: bool) -> None:
    monkeypatch.delenv("TRTLLM_ULTRA_MTP_ROW_PICK", raising=False)
    monkeypatch.delenv("TLLM_SPEC_DISABLE_DRAFT_ROW_PICK", raising=False)
    if enabled:
        monkeypatch.setenv("TRTLLM_ULTRA_MTP_ROW_PICK", "1")
    config = _config(full_size=True)
    with torch.device("meta"):
        layer = mtp.UltraMtpLayer(config, layer_idx=3)
    assert layer.supports_pick_rows is enabled
    assert draft_layer_picks_rows(layer, config.mapping) is enabled
    assert layer.w["qkv"].shape == (8704, 8192)
    assert layer.w["expert_up"].shape == (128, 5120, 2048)
    monkeypatch.setenv("TRTLLM_ULTRA_MTP_ROW_PICK", "0" if enabled else "1")
    assert draft_layer_picks_rows(layer, config.mapping) is enabled


@pytest.mark.cpu_only
def test_row_pick_is_an_explicit_forward_argument_without_runtime_env_reads() -> None:
    signature = inspect.signature(mtp.UltraMtpLayer.forward)
    assert signature.parameters["pick_rows"].default is None
    tree = ast.parse(textwrap.dedent(inspect.getsource(mtp.UltraMtpLayer.forward)))
    assert not any(
        isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id == "os"
        for node in ast.walk(tree)
    )


@dataclass
class _Boundaries:
    layer: mtp.UltraMtpLayer
    kv: torch.Tensor
    attention_rows: list[int] = field(default_factory=list)
    gathered_rows: list[int] = field(default_factory=list)
    moe_rows: list[int] = field(default_factory=list)

    def attention(self, *, q: torch.Tensor, output: torch.Tensor, **kwargs) -> torch.Tensor:
        self.attention_rows.append(q.shape[0])
        self.kv.copy_(q)
        # Depend on earlier rows: filtering before attention must change results.
        output.copy_(q[:, : self.layer.q_rows].float().cumsum(0).to(q.dtype))
        return output

    def gather(self, x: torch.Tensor, *args) -> torch.Tensor:
        self.gathered_rows.append(x.shape[0])
        return torch.cat([x] * 4, dim=0)

    def gather_payloads(self, payloads, mapping, dim: int):
        assert dim == 0 and mapping.world_size == 4
        self.gathered_rows.append(payloads[0].shape[0])
        return [torch.cat([x] * 4, dim=0) for x in payloads]

    def scatter(self, x: torch.Tensor, *args) -> torch.Tensor:
        # Four identical simulated sends, selecting rank 3's receive window.
        return x.chunk(4, dim=0)[3] * 4

    def moe(self, latent, ids, weights, up, bias1, down, bias2, dtype, tactics, **kwargs):
        assert kwargs == dict(ep_size=4, ep_rank=3, activation_type=mtp._RELU2)
        self.moe_rows.append(latent.shape[0])
        output = torch.zeros_like(latent)
        offset = 3 * up.shape[0]
        for expert in range(up.shape[0]):
            selected = (weights * (ids == offset + expert)).sum(-1, keepdim=True)
            hidden = F.linear(latent, up[expert]).relu().square()
            output = output + F.linear(hidden, down[expert]) * selected.to(latent.dtype)
        return (output.to(dtype),)


def _route(logits, bias, n_group, topk_group, top_k, scale):
    probabilities = logits.sigmoid()
    ids = (probabilities + bias).topk(top_k, dim=-1).indices
    weights = probabilities.gather(1, ids)
    weights = weights / weights.sum(-1, keepdim=True) * scale
    return weights, ids.to(torch.int32)


def _setup(monkeypatch, rows: int, compact: bool):
    monkeypatch.setenv("TRTLLM_ULTRA_MTP_ROW_PICK", "1")
    monkeypatch.setenv("TRTLLM_ULTRA_ADP4_COMPACT_MOE", "1" if compact else "0")
    layer = mtp.UltraMtpLayer(_config(), layer_idx=3).cuda()
    generator = torch.Generator(device="cuda").manual_seed(1337)
    with torch.no_grad():
        for name, weight in layer.w.items():
            weight.normal_(0, 0.08, generator=generator)
            if "norm" in name:
                weight.add_(1)
        # Ensure at least one selected local expert contributes.
        layer.w["gate_bias"][-2:].add_(4)
    layer.dp_group = [0, 1, 2, 3]
    layer.dp_process_group = None
    layer.kv_scale = torch.ones(1, device="cuda")
    qkv_width = layer.q_rows + 2 * layer.kv_rows
    boundaries = _Boundaries(
        layer, torch.empty(rows, qkv_width, device="cuda", dtype=torch.bfloat16)
    )
    monkeypatch.setattr(mtp, "thop_attention", boundaries.attention)
    monkeypatch.setattr(mtp, "attention_step_args", lambda metadata: {})
    monkeypatch.setattr(mtp, "allgather", boundaries.gather)
    monkeypatch.setattr(mtp, "allgather_payloads", boundaries.gather_payloads)
    monkeypatch.setattr(mtp, "reducescatter", boundaries.scatter)
    monkeypatch.setattr(mtp, "noaux_tc_op", _route)
    monkeypatch.setattr(torch.ops.trtllm, "fused_moe", boundaries.moe)
    embedding = torch.randn(23, 32, dtype=torch.bfloat16, device="cuda", generator=generator)
    inputs = dict(
        input_ids=torch.arange(rows, device="cuda", dtype=torch.int32) % embedding.shape[0],
        position_ids=torch.arange(rows, device="cuda", dtype=torch.int32),
        hidden_states=torch.randn(
            rows, 32, dtype=torch.bfloat16, device="cuda", generator=generator
        ),
        embed_tokens=lambda ids: F.embedding(ids, embedding),
        attn_metadata=SimpleNamespace(
            kv_cache_manager=SimpleNamespace(layer_offsets={3: 7}), max_seq_len=128
        ),
        spec_metadata=SimpleNamespace(wants_advanced_draft_sampling=True),
    )
    inputs["input_ids"][-1] = -1
    return layer, boundaries, inputs


def _assert_picked_close(actual: torch.Tensor, expected: torch.Tensor) -> None:
    # Changing GEMM's M may change FP32 accumulation order at BF16 rounding
    # boundaries. Bound each element by four BF16 ulps of its row's scale
    # and aggregate relative RMS by two BF16 ulps.
    assert actual.shape == expected.shape and actual.dtype == expected.dtype == torch.bfloat16
    scale = expected.float().abs().amax(-1, keepdim=True).clamp_min(1e-9)
    torch.testing.assert_close(actual.float() / scale, expected.float() / scale, rtol=0, atol=2**-6)
    error = (actual.float() - expected.float()).square().mean().sqrt()
    reference = expected.float().square().mean().sqrt().clamp_min(1e-9)
    assert (error / reference).item() <= 2**-7


_GPU = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires one CUDA device")


@_GPU
@pytest.mark.parametrize("compact", [False, True])
@pytest.mark.parametrize(
    "rows, indices",
    [(18, [0, 7, 17]), (15, [2, 8, 14])],
    ids=["decode-variable-accept", "context-and-decode"],
)
@torch.inference_mode()
def test_picked_forward_matches_full_with_ragged_counts(
    monkeypatch, compact, rows, indices
) -> None:
    layer, boundaries, inputs = _setup(monkeypatch, rows, compact)
    pick = torch.tensor(indices, dtype=torch.long, device="cuda")
    full_counts, picked_counts = [rows + 2, rows - 1, rows + 1, rows], [4, 1, 2, 3]
    full = layer(**inputs, all_rank_num_tokens=full_counts)
    full_kv = boundaries.kv.clone()
    picked = layer(**inputs, all_rank_num_tokens=picked_counts, pick_rows=pick)
    _assert_picked_close(picked, full[pick])
    torch.testing.assert_close(boundaries.kv, full_kv, rtol=0, atol=0)
    assert boundaries.attention_rows == [rows, rows]
    assert boundaries.gathered_rows == [max(full_counts), max(picked_counts)]
    assert boundaries.moe_rows == [4 * max(full_counts), 4 * max(picked_counts)]
    assert inputs["input_ids"][-1].item() == -1, "forward must not mutate padded token IDs"
    assert torch.count_nonzero(picked).item() > 0


@_GPU
@torch.inference_mode()
def test_graph_uses_changed_pick_indices_inputs_and_full_kv(monkeypatch) -> None:
    rows = 18
    layer, boundaries, inputs = _setup(monkeypatch, rows, compact=True)
    pick = torch.tensor([0, 7, 17], dtype=torch.long, device="cuda")
    picked_counts = [4, 1, 2, 3]
    full_counts = [20, 17, 19, 18]
    for _ in range(3):
        layer(**inputs, all_rank_num_tokens=picked_counts, pick_rows=pick)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = layer(**inputs, all_rank_num_tokens=picked_counts, pick_rows=pick)
    original = captured.clone()
    inputs["hidden_states"].mul_(0.25).add_(0.125)
    inputs["input_ids"].add_(1)
    pick.copy_(torch.tensor([4, 8, 13], dtype=torch.long, device="cuda"))
    full = layer(**inputs, all_rank_num_tokens=full_counts)
    expected_kv = boundaries.kv.clone()
    graph.replay()
    torch.cuda.synchronize()
    _assert_picked_close(captured, full[pick])
    torch.testing.assert_close(boundaries.kv, expected_kv, rtol=0, atol=0)
    assert not torch.equal(captured, original), (
        "graph replay reused the old row selection or inputs"
    )


@pytest.mark.cpu_only
def test_last_query_requires_unpadded_local_context_and_worker_row_pick() -> None:
    from unittest.mock import Mock

    from tensorrt_llm._torch.modeling_v2.models.nemotron_h.nemotron3_ultra_nvfp4__sm_100__dep4 import (
        mtp_last_query,
    )

    md = SimpleNamespace(
        num_contexts=2,
        num_generations=0,
        num_ctx_tokens=1024,
        kv_lens_runtime=torch.tensor([81_344, 80_320]),
        tokens_per_block=32,
        use_paged_context_fmha=True,
        kv_cache_manager=Mock(spec=mtp_last_query.KVCacheManagerV2),
        is_cuda_graph=False,
        is_cross=False,
    )
    pick = torch.tensor([959, 1023])
    assert mtp_last_query.can_use_last_query(md, 1024, pick)
    assert not mtp_last_query.can_use_last_query(md, 1024, None)
    assert not mtp_last_query.can_use_last_query(md, 1025, pick)
    for name, value in (
        ("num_contexts", 1),
        ("num_generations", 1),
        ("kv_lens_runtime", torch.tensor([81_344, 79_999])),
        ("tokens_per_block", 64),
        ("use_paged_context_fmha", False),
        ("is_cuda_graph", True),
        ("is_cross", True),
        ("kv_cache_manager", None),
    ):
        altered = SimpleNamespace(**(vars(md) | {name: value}))
        assert not mtp_last_query.can_use_last_query(altered, 1024, pick)

    short = SimpleNamespace(**(vars(md) | {"num_ctx_tokens": 512}))
    assert not mtp_last_query.can_use_last_query(short, 512, torch.tensor([479, 511]))
    oversized = SimpleNamespace(**(vars(md) | {"num_ctx_tokens": 4097}))
    assert not mtp_last_query.can_use_last_query(oversized, 4097, torch.tensor([3999, 4096]))
    wide = SimpleNamespace(
        **(vars(md) | {"num_contexts": 3, "kv_lens_runtime": torch.full((3,), 81_408)})
    )
    assert not mtp_last_query.can_use_last_query(wide, 1024, torch.tensor([799, 959, 1023]))

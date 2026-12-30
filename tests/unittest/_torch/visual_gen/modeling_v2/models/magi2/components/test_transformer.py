# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A two-layer MAGI-2 transformer with random weights in the official checkpoint layout."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.visual_gen.config import DiffusionModelConfig
from tensorrt_llm._torch.visual_gen.mapping import VisualGenMapping
from tensorrt_llm._torch.visual_gen.modeling_v2.models.magi2.components.attention_backends import (
    AttentionResources,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.magi2.components.transformer import (
    Magi2Transformer,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.magi2.weights import load_transformer_weights
from tensorrt_llm.visual_gen.args import AttentionConfig

_HEADS, _HIDDEN, _EXPERTS, _FFN = 4, 512, 8, 256
_CONFIG = SimpleNamespace(
    num_layers=2,
    hidden_size=_HIDDEN,
    num_attention_heads=_HEADS,
    attention_head_dim=128,
    video_channels=8,
    audio_channels=6,
    text_channels=16,
    time_channels=8,
    dense_layers=(0,),
    dense_intermediate_size=_FFN,
    shared_intermediate_size=2 * _FFN,
    num_expert_heads=_HEADS,
    num_experts=_EXPERTS,
    # Every token takes every expert. With fewer, rounding flips choices between close scores.
    num_experts_per_token=_EXPERTS,
    expert_intermediate_size=_FFN,
    expert_scale=2.0,
)
requires_sm100 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0),
    reason="certified on SM100",
)


def _checkpoint() -> dict[str, torch.Tensor]:
    """Random tensors with the official names and shapes."""
    generator = torch.Generator().manual_seed(7)

    def weight(*shape: int) -> torch.Tensor:
        return torch.randn(shape, generator=generator) * shape[-1] ** -0.5

    width = 4 * _HIDDEN
    tensors = {}
    for name, channels in (("video", 8), ("audio", 6), ("text", 16)):
        tensors[f"pre_adapter.{name}_embedder.weight"] = weight(width, channels)
        tensors[f"pre_adapter.{name}_embedder.bias"] = weight(width)
    for name, channels in (("video", 8), ("audio", 6)):
        tensors[f"post_adapter.final_norm_{name}.weight"] = weight(width)
        tensors[f"post_adapter.final_linear_{name}.weight"] = weight(channels, width)
    for layer, groups in enumerate((3, 1)):
        prefix = f"block.layers.{layer}."
        block = {"mhc_norm.weight": weight(groups, width)}
        for part in ("attn", "mlp"):
            block[f"mhc_phi_fused_{part}"] = weight(width, 24)
            for kind, shape in (("pre", (4,)), ("post", (4,)), ("res", (4, 4))):
                block[f"mhc_alpha_{kind}_{part}"] = torch.full((1,), 0.5)
                block[f"mhc_bias_{kind}_{part}"] = weight(*shape)
        block |= {
            "attention.pre_norm.weight": weight(groups, _HIDDEN),
            "attention.q_norm.weight": weight(groups, 128),
            "attention.k_norm.weight": weight(groups, 128),
            "attention.linear_g.weight": weight(groups, _HEADS, _HIDDEN),
            "attention.linear_qkv.weight": weight(groups, 3 * _HIDDEN, _HIDDEN),
            "attention.linear_proj.weight": weight(groups, _HIDDEN, _HIDDEN),
            "attention.sinks": torch.linspace(0, 6, _HEADS),
            "mlp.pre_norm.weight": weight(3, _HIDDEN),
        }
        if layer == 0:
            block["mlp.up_gate_proj.weight"] = weight(3, 2 * _FFN, _HIDDEN)
            block["mlp.down_proj.weight"] = weight(3, _HIDDEN, _FFN)
        else:
            rows = _HEADS * _EXPERTS
            block |= {
                "mlp.split_linear.weight": weight(_HIDDEN, _HIDDEN),
                "mlp.merge_linear.weight": weight(_HIDDEN, _HIDDEN),
                "mlp.shared_expert_fc1.weight": weight(1, 2 * _FFN, _HIDDEN),
                "mlp.shared_expert_fc2.weight": weight(1, _HIDDEN, _FFN),
                "mlp.modality_specific_shared_expert_fc1.weight": weight(3, 2 * _FFN, _HIDDEN),
                "mlp.modality_specific_shared_expert_fc2.weight": weight(3, _HIDDEN, _FFN),
                "mlp.moe_mlp.gate": weight(rows, 128),
                "mlp.moe_mlp.router.expert_bias_ema": weight(rows),
                "mlp.moe_mlp.W_up": weight(rows, 128, _FFN),
                "mlp.moe_mlp.W_gate": weight(rows, 128, _FFN),
                "mlp.moe_mlp.W_down": weight(rows, _FFN, 128),
            }
        tensors |= {prefix + name: value for name, value in block.items()}
    return tensors


def _build(backend: str, device: str, vgm: VisualGenMapping | None = None) -> Magi2Transformer:
    config = DiffusionModelConfig(
        pretrained_config=_CONFIG,
        attention=AttentionConfig(backend=backend),
        visual_gen_mapping=vgm,
    )
    with torch.device(device):
        return Magi2Transformer(config, AttentionResources()).eval().requires_grad_(False)


@torch.inference_mode()
def _run(model: Magi2Transformer) -> torch.Tensor:
    """The flow of an image-conditioned sample whose 178 tokens need padding on 4 ranks."""
    load_transformer_weights(model, _checkpoint())
    generator = torch.Generator(device="cuda").manual_seed(11)

    def randn(*shape: int) -> torch.Tensor:
        return torch.randn(shape, device="cuda", generator=generator)

    video, audio = model(
        randn(8, 4, 4, 6),
        randn(26, 6),
        randn(31, 16),
        torch.tensor(0.7, device="cuda"),
        image=randn(8, 1, 4, 6),
        image_mark=randn(1, 16),
    )
    return torch.cat([video.flatten(), audio.flatten()])


def _relative_error(actual: torch.Tensor, expected: torch.Tensor) -> float:
    return ((actual - expected).norm() / expected.norm()).item()


@requires_sm100
@pytest.mark.parametrize("backend", ["TRTLLM", "CUDNN", "FLASHINFER", "CUTEDSL", "FA4"])
def test_attention_backends_agree(backend) -> None:
    assert _relative_error(_run(_build(backend, "cuda")), _run(_build("VANILLA", "cuda"))) < 0.02


@pytest.mark.cpu_only
def test_loader_rejects_missing_and_unknown_tensors() -> None:
    tensors = _checkpoint()
    model = _build("VANILLA", "cpu")
    load_transformer_weights(model, tensors)
    with pytest.raises(ValueError, match="unexpected tensors"):
        load_transformer_weights(model, tensors | {"block.layers.2.extra": torch.zeros(1)})
    tensors.pop("block.layers.1.attention.sinks")
    with pytest.raises(KeyError, match="layers.1.attention.sinks"):
        load_transformer_weights(model, tensors)


def _logic_ulysses(rank: int, world_size: int) -> None:
    vgm = VisualGenMapping(world_size=world_size, rank=rank, ulysses_size=world_size)
    vgm.build_mesh()
    error = _relative_error(_run(_build("FA4", "cuda", vgm)), _run(_build("FA4", "cuda")))
    assert error < 0.02


@requires_sm100
@pytest.mark.skipif(torch.cuda.device_count() < 4, reason="requires four GPUs")
def test_ulysses_matches_one_gpu(monkeypatch) -> None:
    from multi_gpu._worker_pool import run_distributed

    # The ranks import the pool and this module by name.
    parents = Path(__file__).resolve().parents
    for root in (parents[4], parents[2]):
        if str(root) not in sys.path:
            monkeypatch.syspath_prepend(str(root))
    run_distributed(4, _logic_ulysses, dist_backend="nccl", timeout=300, preload=("tensorrt_llm",))

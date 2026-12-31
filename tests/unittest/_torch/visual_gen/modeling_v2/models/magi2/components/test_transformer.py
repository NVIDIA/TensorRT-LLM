# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A two-layer MAGI-2 transformer with random weights in the official checkpoint layout.

``official_outputs.safetensors`` holds what the official code returns for the same weights and
inputs: https://github.com/SandAI-org/MAGI-2-preview at f68a0f9bbccbea56e0177a9bd912abc3b18ffe61.
Only its attention kernel, which needs another GPU generation, was replaced by a plain FP32 softmax.
A change to the weights or inputs below, or to the toy flow in ``test_preview_pipeline.py``, needs
new outputs.
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file

from tensorrt_llm._torch.visual_gen.config import DiffusionModelConfig
from tensorrt_llm._torch.visual_gen.mapping import VisualGenMapping
from tensorrt_llm._torch.visual_gen.modeling_v2.models.magi2.components.attention_backends import (
    AttentionResources,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.magi2.components.transformer import (
    Magi2Transformer,
    rope_tables,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.magi2.weights import load_transformer_weights
from tensorrt_llm.visual_gen.args import AttentionConfig

_OFFICIAL_OUTPUTS = Path(__file__).parents[1] / "official_outputs.safetensors"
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
_GROUP_ROWS = [120, 26, 32]  # Video, audio and text rows of the image sample.
requires_sm100 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0),
    reason="certified on SM100",
)


def _checkpoint() -> dict[str, torch.Tensor]:
    """Random tensors with the official names and shapes."""
    generator = torch.Generator().manual_seed(7)

    def weight(*shape: int, std: float | None = None) -> torch.Tensor:
        return torch.randn(shape, generator=generator) * (std or shape[-1] ** -0.5)

    width = 4 * _HIDDEN
    tensors = {}
    for name, channels in (("video", 8), ("audio", 6), ("text", 16)):
        tensors[f"pre_adapter.{name}_embedder.weight"] = weight(width, channels)
        tensors[f"pre_adapter.{name}_embedder.bias"] = weight(width, std=1.0)
    for name, channels in (("video", 8), ("audio", 6)):
        tensors[f"post_adapter.final_norm_{name}.weight"] = weight(width, std=0.3)
        tensors[f"post_adapter.final_linear_{name}.weight"] = weight(channels, width)
    for layer, groups in enumerate((3, 1)):
        prefix = f"block.layers.{layer}."
        block = {"mhc_norm.weight": weight(groups, width, std=0.3)}
        scales = iter((0.3, 0.5, 0.7, 0.4, 0.6, 0.8))
        for part in ("attn", "mlp"):
            block[f"mhc_phi_fused_{part}"] = weight(width, 24, std=2.0)
            for kind, shape, std in (("pre", (4,), 1.0), ("post", (4,), 1.0), ("res", (4, 4), 6.0)):
                block[f"mhc_alpha_{kind}_{part}"] = torch.tensor([next(scales)])
                block[f"mhc_bias_{kind}_{part}"] = weight(*shape, std=std)
            if layer == 1:
                # As in the real weights, tiny entries alone connect half of the streams.
                block[f"mhc_bias_res_{part}"][2:] -= 50.0
                block[f"mhc_bias_res_{part}"][:, 2:] -= 20.0
        block |= {
            "attention.pre_norm.weight": weight(groups, _HIDDEN, std=0.3),
            "attention.q_norm.weight": weight(groups, 128, std=0.3),
            "attention.k_norm.weight": weight(groups, 128, std=0.3),
            "attention.linear_g.weight": weight(groups, _HEADS, _HIDDEN),
            "attention.linear_qkv.weight": weight(groups, 3 * _HIDDEN, _HIDDEN),
            "attention.linear_proj.weight": weight(groups, _HIDDEN, _HIDDEN),
            "attention.sinks": torch.linspace(0, 6, _HEADS),
            "mlp.pre_norm.weight": weight(3, _HIDDEN, std=0.3),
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
        for name in block:
            if name.endswith(("up_gate_proj.weight", "expert_fc1.weight", "W_up", "W_gate")):
                block[name] *= 4  # Some activations then exceed the clamp at 7.
        tensors |= {prefix + name: value for name, value in block.items()}
    return tensors


def _build(backend: str, device: str, vgm: VisualGenMapping | None = None) -> Magi2Transformer:
    config = DiffusionModelConfig(
        pretrained_config=_CONFIG,
        attention=AttentionConfig(backend=backend),
        visual_gen_mapping=vgm,
    )
    with torch.device(device):
        model = Magi2Transformer(config, AttentionResources()).eval().requires_grad_(False)
    load_transformer_weights(model, _checkpoint())
    return model


def _randn(*shape: int, seed: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(shape, generator=generator).to("cuda", dtype)


def _sample(name: str) -> tuple[torch.Tensor | None, ...]:
    """Video, audio, text, timestep, image and image mark of a small sample.

    The image sample has 178 tokens, which need padding on 4 ranks. The other one has no image and
    a single text token, which has its own rule for the time position.
    """
    image = name == "image"
    return (
        _randn(8, 4, 4, 6, seed=1),
        _randn(26, 6, seed=2),
        _randn(31 if image else 1, 16, seed=3),
        torch.tensor(0.7, device="cuda"),
        _randn(8, 1, 4, 6, seed=4) if image else None,
        _randn(1, 16, seed=5) if image else None,
    )


@torch.inference_mode()
def _flow(model: Magi2Transformer, name: str) -> torch.Tensor:
    video, audio = model(*_sample(name))
    return torch.cat([video.flatten(), audio.flatten()])


def _sublayer_inputs() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Token rows, residual streams and positions for one sublayer call."""
    grid = torch.arange(6.0, device="cuda")
    return (
        _randn(178, _HIDDEN, seed=6, dtype=torch.bfloat16),
        _randn(178, 4, _HIDDEN, seed=7, dtype=torch.bfloat16),
        torch.cartesian_prod(grid, grid - 2.5, grid - 2.5)[:178],
    )


def _sampled(out: torch.Tensor) -> torch.Tensor:
    """Every 33rd channel, which keeps the stored outputs small and touches every head."""
    return out[..., ::33]


@torch.inference_mode()
def _sublayer_outputs(model: Magi2Transformer) -> dict[str, torch.Tensor]:
    x, streams, positions = _sublayer_inputs()
    rope = rope_tables(positions, model.head_dim)
    outputs = {}
    for index, block in enumerate(model.blocks):
        outputs[f"attention.{index}"] = block.attention(x, rope, _GROUP_ROWS, len(x))
        outputs[f"feed_forward.{index}"] = block.feed_forward(x, _GROUP_ROWS)
        for name in ("attention_connection", "feed_forward_connection"):
            connection = getattr(block, name)
            post, mix, mixed = connection.enter(streams, _GROUP_ROWS)
            outputs[f"{name}_enter.{index}"] = mixed
            outputs[f"{name}_leave.{index}"] = connection.leave(streams, x, post, mix)
    # The model uses all 8 experts, because rounding inside it can change a choice. Here the router
    # gets exactly the official inputs, so 3 of 8 can be compared.
    experts = model.blocks[1].feed_forward.experts
    experts.num_experts_per_token = 3
    outputs["experts"] = experts(x)
    return {name: _sampled(out) for name, out in outputs.items()}


def _relative_error(actual: torch.Tensor, expected: torch.Tensor) -> float:
    return ((actual - expected).norm() / expected.norm()).item()


@requires_sm100
@pytest.mark.parametrize("backend", ["VANILLA", "TRTLLM", "CUDNN", "FLASHINFER", "CUTEDSL", "FA4"])
def test_transformer_matches_the_official_code(backend) -> None:
    official = load_file(_OFFICIAL_OUTPUTS, device="cuda")
    model = _build(backend, "cuda")
    for name in ("image", "text"):
        error = _relative_error(_flow(model, name), official[f"flow.{name}"])
        assert error < 0.025, name


@requires_sm100
def test_sublayers_match_the_official_code() -> None:
    official = load_file(_OFFICIAL_OUTPUTS, device="cuda")
    outputs = _sublayer_outputs(_build("FA4", "cuda"))
    errors = {
        (name, modality): _relative_error(actual, expected)
        for name, out in outputs.items()
        for modality, actual, expected in zip(
            ("video", "audio", "text"), out.split(_GROUP_ROWS), official[name].split(_GROUP_ROWS)
        )
    }
    assert all(error < 0.01 for error in errors.values()), errors


@pytest.mark.cpu_only
def test_loader_rejects_missing_and_unknown_tensors() -> None:
    tensors = _checkpoint()
    model = _build("VANILLA", "cpu")
    with pytest.raises(ValueError, match="unexpected tensors"):
        load_transformer_weights(model, tensors | {"block.layers.2.extra": torch.zeros(1)})
    tensors.pop("block.layers.1.attention.sinks")
    with pytest.raises(KeyError, match="layers.1.attention.sinks"):
        load_transformer_weights(model, tensors)


@pytest.mark.cpu_only
def test_each_ulysses_rank_loads_its_own_heads() -> None:
    def mapping(rank: int) -> SimpleNamespace:
        shared = dict(ulysses_size=2, ulysses_group="ulysses", seq_size=2, cp_size=1)
        return SimpleNamespace(
            **shared, ulysses_rank=rank, seq_rank=rank, seq_group=lambda: "ulysses"
        )

    whole = _build("VANILLA", "cpu")
    ranks = [_build("VANILLA", "cpu", mapping(rank)) for rank in (0, 1)]
    for name, expected in whole.named_parameters():
        parts = [model.get_parameter(name) for model in ranks]
        split = "sinks" in name or ("experts" in name and "activation" not in name)
        # The shared projections around the experts are "to_experts" and "from_experts".
        split = split and "_experts" not in name
        for part in [torch.cat(parts)] if split else parts:
            torch.testing.assert_close(part, expected, rtol=0, atol=0, msg=name)


def _logic_ulysses(rank: int, world_size: int) -> None:
    vgm = VisualGenMapping(world_size=world_size, rank=rank, ulysses_size=world_size)
    vgm.build_mesh()
    expected = _flow(_build("FA4", "cuda"), "image")
    assert _relative_error(_flow(_build("FA4", "cuda", vgm), "image"), expected) < 0.02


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

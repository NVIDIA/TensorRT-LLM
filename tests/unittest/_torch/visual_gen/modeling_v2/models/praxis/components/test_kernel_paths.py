# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The Praxis-1 DiT on its GPU kernel paths against the torch reference path on CPU.

A tiny random model with MoE blocks in both towers, at widths the MoE kernels take (multiples of
128), runs DROID-like and YAM-like windows of a first and a later call: in float32 and bf16 on the
CPU reference path, and in bf16 on the GPU with the MoE kernel of its SM and FlexAttention.
"""

import copy

import pytest
import torch
from torch import nn

from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.components import layers
from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.components.layers import (
    MoEFeedForward,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.components.transformer import (
    PraxisTransformer,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.ops.moe import (
    CUTLASS_SMS,
    TRTLLM_GEN_SMS,
    RoutedExpertBanks,
)

from ._tiny_praxis import tiny_arch, tiny_model

GRIDS = {"droid": (8, 26), "yam": (8, 39)}
CHUNK_FRAMES = 2
TEXT_TOKENS = 7


def _gpu_kernel() -> str | None:
    if not torch.cuda.is_available():
        return None
    major, minor = torch.cuda.get_device_capability()
    sm = 10 * major + minor
    return "cutlass" if sm in CUTLASS_SMS else "trtllm_gen" if sm in TRTLLM_GEN_SMS else None


GPU_KERNEL = _gpu_kernel()


def test_a_kernel_pack_releases_the_checkpoint_banks(monkeypatch):
    """After a kernel pack the module keeps one copy of the routed experts: the packed one.

    The packed banks are non-persistent buffers, so ``buffers()`` (which the memory monitor walks)
    counts them and the state dict keeps the checkpoint layout; forward reads them.
    """
    layer = MoEFeedForward(dim=16, hidden=8, num_experts=4, top_k=2, routed_scaling_factor=2.5)
    for param in layer.parameters():
        nn.init.normal_(param)
    packed: list[RoutedExpertBanks] = []
    top_ks: list[int] = []

    def kernel_pack(gate_up, down, *, top_k):
        top_ks.append(top_k)
        packed.append(RoutedExpertBanks("cutlass", gate_up.detach().clone(), down.detach().clone()))
        return packed[-1]

    read: list[RoutedExpertBanks] = []

    def moe_feed_forward(tokens, *, experts, **kwargs):
        read.append(experts)
        return tokens

    monkeypatch.setattr(layers, "pack_routed_experts", kernel_pack)
    monkeypatch.setattr(layers, "moe_feed_forward", moe_feed_forward)
    keys = set(layer.state_dict())
    assert layer.impl is None
    layer.prepare_experts()
    assert layer.impl == "cutlass" and top_ks == [2]
    assert layer.routed.gate_up_weight.numel() == layer.routed.down_weight.numel() == 0
    buffers = dict(layer.named_buffers())
    assert buffers["gate_up_packed"] is packed[0].gate_up
    assert buffers["down_packed"] is packed[0].down
    assert set(layer.state_dict()) == keys
    # A module cast replaces the buffers; forward reads the buffers the module holds then.
    layer.double()
    layer(torch.zeros(3, 16, dtype=torch.float64))
    assert read[-1].impl == "cutlass"
    assert read[-1].gate_up is layer.gate_up_packed and read[-1].down is layer.down_packed
    assert layer.gate_up_packed.dtype == torch.float64
    with pytest.raises(RuntimeError, match="released"):
        layer.prepare_experts()


def _arch():
    """Width 256, 4 query and 2 KV heads of 64, 8 experts of 128 (top 2); MoE blocks after block 0."""
    return tiny_arch(
        dim=256,
        head_dim=64,
        num_kv_heads=2,
        dense_ffn_hidden=256,
        num_routed_experts=8,
        top_k=2,
        expert_hidden=128,
        expert_trunk_dim=256,
        num_registers=4,
        latent_channels=16,
        decoder_channels=4,
        encoder_depth=3,
        encoder_dense_blocks=[0],
        tap_blocks=[0, 2],
        decoder_depth=2,
        decoder_dense_blocks=[0],
        num_future_per_chunk=8,
    )


def _model(arch) -> PraxisTransformer:
    """float32 on CPU, weights of std 0.05 and routing biases of std 0.5."""
    model = tiny_model(arch)
    torch.manual_seed(1)
    with torch.no_grad():
        for param in model.parameters():
            nn.init.normal_(param, std=0.05)
        for name, buffer in model.named_buffers():
            if name.endswith("expert_bias"):
                nn.init.normal_(buffer, std=0.5)
    return model


def _window(arch, grid: str, *, chunks: int):
    height, width = GRIDS[grid]
    frames = chunks * CHUNK_FRAMES
    g = torch.Generator().manual_seed(chunks)
    channels = arch.latent_channels
    return dict(
        hidden_states=torch.randn(1, channels, frames, height, width, generator=g),
        encoder_hidden_states=torch.randn(1, TEXT_TOKENS, arch.text_dim, generator=g),
        timestep=torch.full((1, chunks), 0.7),
        anchor=torch.randn(1, channels, 1, height, width, generator=g),
        clean=(
            torch.randn(1, channels, frames - CHUNK_FRAMES, height, width, generator=g)
            if chunks > 1
            else None
        ),
        noised_actions=torch.randn(1, frames, arch.action_dim, generator=g),
        action_timestep=torch.full((1, chunks), 0.7),
        proprio=torch.randn(1, chunks, arch.proprio_dim, generator=g),
    )


def _cast(inputs: dict, device: str, dtype: torch.dtype) -> dict:
    """The window on ``device``; the latents, text and flow time in ``dtype``."""
    model_dtype = ("hidden_states", "encoder_hidden_states", "timestep", "anchor", "clean")
    return {
        name: None
        if value is None
        else value.to(device, dtype if name in model_dtype else value.dtype)
        for name, value in inputs.items()
    }


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.double().cpu(), b.double().cpu()
    return ((a - b).norm() / b.norm()).item()


@pytest.mark.skipif(GPU_KERNEL is None, reason="no MoE kernel serves this GPU")
@pytest.mark.parametrize("grid", list(GRIDS))
@pytest.mark.parametrize("chunks", [1, 2], ids=["first_call", "later_call"])
def test_gpu_kernel_paths_match_the_reference_path(grid, chunks):
    """The GPU bf16 velocities are as close to float32 as the CPU bf16 reference path is."""
    arch = _arch()
    model = _model(arch)
    inputs = _window(arch, grid, chunks=chunks)
    reference = model(**inputs)
    model_bf16 = copy.deepcopy(model).to(torch.bfloat16)
    model_bf16.post_load_weights()
    reference_bf16 = model_bf16(**_cast(inputs, "cpu", torch.bfloat16))
    model_gpu = copy.deepcopy(model).to("cuda", torch.bfloat16)
    model_gpu.post_load_weights()
    moe_layers = [m for m in model_gpu.modules() if isinstance(m, MoEFeedForward)]
    assert len(moe_layers) == 3 and all(m.impl == GPU_KERNEL for m in moe_layers)
    assert all(m.routed.gate_up_weight.numel() == 0 for m in moe_layers)
    assert all(m.gate_up_packed.is_cuda and m.down_packed.is_cuda for m in moe_layers)
    gpu = model_gpu(**_cast(inputs, "cuda", torch.bfloat16))
    for name, ref, ref_bf16, out in zip(("video", "action"), reference, reference_bf16, gpu):
        assert out.dtype == torch.bfloat16 and out.shape == ref.shape and out.isfinite().all()
        noise = _rel_l2(ref_bf16, ref)
        error = _rel_l2(out, ref)
        print(
            f"\n{grid} {chunks} chunk(s) {name}: rel-L2 to float32: CPU bf16 {noise:.2e}, "
            f"GPU {error:.2e}; GPU to CPU bf16 {_rel_l2(out, ref_bf16):.2e}"
        )
        assert error < 2 * noise + 1e-3, (name, error, noise)

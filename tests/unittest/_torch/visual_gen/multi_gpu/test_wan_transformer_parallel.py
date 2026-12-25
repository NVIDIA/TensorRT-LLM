# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Wan transformer and parallel VAE correctness tests.

Compares distributed WanTransformer3DModel forward passes against a single-GPU
reference using the same input and randomly-initialized (stabilized) weights —
no real checkpoint is loaded.

Run with:
    pytest tests/unittest/_torch/visual_gen/multi_gpu/test_wan_transformer_parallel.py -v -s
"""

import gc
import os
from types import SimpleNamespace
from typing import Callable

os.environ["TLLM_DISABLE_MPI"] = "1"

import pytest
import torch
import torch.distributed as dist

from tensorrt_llm._torch.visual_gen.config import (
    AttentionConfig,
    DiffusionModelConfig,
    TorchCompileConfig,
)
from tensorrt_llm._torch.visual_gen.mapping import VisualGenMapping

from ._worker_pool import run_distributed
from .tp_shard_utils import copy_tp_parameter

try:
    from tensorrt_llm._torch.visual_gen.attention.backends.flash_attn4 import (
        _flash_attn_fwd as _fa4_fwd,
    )
    from tensorrt_llm._torch.visual_gen.attention.backends.parallel import (
        _flash_attn_combine as _fa_combine,
    )

    _flash_attn4_available = _fa4_fwd is not None
    _attn2d_available = _fa4_fwd is not None and _fa_combine is not None
except (ImportError, OSError):
    _flash_attn4_available = False
    _attn2d_available = False


@pytest.fixture(autouse=True, scope="module")
def _cleanup_mpi_env():
    yield
    os.environ.pop("TLLM_DISABLE_MPI", None)


# =============================================================================
# Distributed helpers
# =============================================================================


def run_test_in_distributed(world_size: int, test_fn: Callable, use_cuda: bool = True, **kwargs):
    if use_cuda and torch.cuda.device_count() < world_size:
        pytest.skip(f"Test requires {world_size} GPUs, only {torch.cuda.device_count()} available")
    run_distributed(
        world_size,
        test_fn,
        dist_backend="nccl" if use_cuda else "gloo",
        preload=("tensorrt_llm",),
        **kwargs,
    )


# =============================================================================
# WAN transformer test config / data
# =============================================================================


# Small in-code WAN transformer config (reduced layers/dims) so tests run
# without loading a real checkpoint. head_dim=128 keeps the FA4 backend happy;
# num_attention_heads=8 is divisible by every ulysses_size exercised below.
_WAN_TEST_CONFIG = dict(
    num_attention_heads=8,
    attention_head_dim=128,
    num_layers=2,
    in_channels=16,
    out_channels=16,
    text_dim=256,
    freq_dim=256,
    ffn_dim=512,
    patch_size=[1, 2, 2],
    eps=1e-6,
    cross_attn_norm=True,
)

# Latent video dims chosen so the patchified sequence length
# (T/p_t * H/p_h * W/p_w = 4 * 8 * 8 = 256) is divisible by every world_size.
_VIDEO_T = 4
_VIDEO_H = 16
_VIDEO_W = 16
_TEXT_SEQ = 32
_TIMESTEP = 0.5

SEED_WEIGHTS = 42
SEED_INPUT = 100

ATOL = 1e-2
RTOL = 1e-3

# All valid 8-GPU combinations of (tp, ulysses, ring, attn2d):
# world_size = tp * (ring or attn2d_row*attn2d_col or 1) * ulysses = 8
_WAN_8GPU_PARALLEL_COMBINATIONS = [
    # Ulysses-only family (no ring / no attn2d)
    ("ulysses_only_ul8", dict(dit_ulysses_size=8)),
    # Ring/Ulysses family
    ("ring4_ul2", dict(dit_ring_size=4, dit_ulysses_size=2)),
    # Attention2D/Ulysses family
    ("attn2d_1x4_ul2", dict(dit_attn2d_row_size=1, dit_attn2d_col_size=4, dit_ulysses_size=2)),
    # Attention2D/Ulysses family
    ("attn2d_1x8_ul1", dict(dit_attn2d_row_size=1, dit_attn2d_col_size=8, dit_ulysses_size=1)),
    ("attn2d_2x4_ul1", dict(dit_attn2d_row_size=2, dit_attn2d_col_size=4, dit_ulysses_size=1)),
    # TP + Attention2D (guard removed in mapping.py — commit 084755212d)
    (
        "tp2_attn2d_2x1_ul2",
        dict(dit_tp_size=2, dit_attn2d_row_size=2, dit_attn2d_col_size=1, dit_ulysses_size=2),
    ),
    (
        "tp2_attn2d_2x2_ul1",
        dict(dit_tp_size=2, dit_attn2d_row_size=2, dit_attn2d_col_size=2),
    ),
]


def _stabilize_model_weights(model, *, gain: float = 0.02):
    """Reinitialize model weights for a stable BF16 forward pass.

    Random default init (std~1.0) overflows BF16 through multiple transformer
    blocks. Use a small uniform init that keeps activations bounded so the
    distributed-vs-single-GPU comparison is meaningful.
    """
    with torch.no_grad():
        for _, p in model.named_parameters():
            if p.ndim >= 2:
                fan_in = p.shape[1]
                std = gain / max(1.0, fan_in**0.5)
                p.data.uniform_(-std, std)
            else:
                p.data.uniform_(-0.01, 0.01)


def _make_model_config(
    pretrained_dict,
    *,
    cfg_size=1,
    tp_size=1,
    ulysses_size=1,
    ring_size=1,
    parallel_vae_size=1,
    attn2d_row_size=1,
    attn2d_col_size=1,
    backend="FA4",
    **parallel_kwargs,
):
    # Accept both shorthand names (cfg_size, ...) and VisualGen-style names
    # (dit_cfg_size, ...), since tests pass the latter.
    cfg_size = parallel_kwargs.pop("dit_cfg_size", cfg_size)
    tp_size = parallel_kwargs.pop("dit_tp_size", tp_size)
    ulysses_size = parallel_kwargs.pop("dit_ulysses_size", ulysses_size)
    ring_size = parallel_kwargs.pop("dit_ring_size", ring_size)
    attn2d_row_size = parallel_kwargs.pop("dit_attn2d_row_size", attn2d_row_size)
    attn2d_col_size = parallel_kwargs.pop("dit_attn2d_col_size", attn2d_col_size)
    if parallel_kwargs:
        raise TypeError(f"Unexpected parallel config args: {sorted(parallel_kwargs.keys())}")

    pretrained_config = SimpleNamespace(**pretrained_dict)
    use_dist = (
        cfg_size > 1
        or tp_size > 1
        or ulysses_size > 1
        or ring_size > 1
        or attn2d_row_size * attn2d_col_size > 1
    ) and dist.is_initialized()
    if use_dist:
        ws = dist.get_world_size()
        rk = dist.get_rank()
    else:
        ws = 1
        rk = 0
    vgm = VisualGenMapping(
        world_size=ws,
        rank=rk,
        cfg_size=cfg_size,
        tp_size=tp_size,
        ulysses_size=ulysses_size,
        ring_size=ring_size,
        parallel_vae_size=parallel_vae_size,
        attn2d_row_size=attn2d_row_size,
        attn2d_col_size=attn2d_col_size,
    )
    config = DiffusionModelConfig(
        pretrained_config=pretrained_config,
        torch_compile=TorchCompileConfig(enable=False),
        attention=AttentionConfig(backend=backend),
        visual_gen_mapping=vgm,
        skip_create_weights_in_init=False,
    )
    config.mapping = vgm.to_llm_mapping()
    return config


def _free(*objs) -> None:
    for o in objs:
        del o
    gc.collect()
    torch.cuda.empty_cache()


def _copy_ref_weights_to_tp(ref_model, tp_model, pretrained_config) -> None:
    """Copy reference weights into a TP model using its local parameter layouts."""
    ref_params = dict(ref_model.named_parameters())
    vgm = tp_model.model_config.visual_gen_mapping
    num_heads = int(pretrained_config["num_attention_heads"])
    head_dim = int(pretrained_config["attention_head_dim"])

    with torch.no_grad():
        for tp_name, tp_param in tp_model.named_parameters():
            copy_tp_parameter(
                tp_name,
                ref_params[tp_name],
                tp_param,
                vgm.tp_rank,
                vgm.tp_size,
                num_heads,
                head_dim,
                ulysses_size=vgm.ulysses_size,
            )


# =============================================================================
# Core logic
# =============================================================================


def _logic_wan_transformer_parallel_vs_single_gpu(
    rank: int,
    world_size: int,
    *,
    parallel_cfg_kwargs: dict,
    label: str,
):
    from tensorrt_llm._torch.visual_gen.models.wan.transformer_wan import WanTransformer3DModel

    device = torch.device(f"cuda:{rank}")
    dtype = torch.bfloat16

    pretrained_cfg = _WAN_TEST_CONFIG
    B, C, T, H, W = (1, int(pretrained_cfg["in_channels"]), _VIDEO_T, _VIDEO_H, _VIDEO_W)
    text_dim = int(pretrained_cfg["text_dim"])

    torch.manual_seed(SEED_WEIGHTS)
    ref_config = _make_model_config(pretrained_cfg, backend="FA4")
    ref_model = WanTransformer3DModel(ref_config).to(device).to(dtype)
    _stabilize_model_weights(ref_model)
    ref_state = ref_model.state_dict()

    torch.manual_seed(SEED_WEIGHTS)
    dist_config = _make_model_config(pretrained_cfg, backend="FA4", **parallel_cfg_kwargs)
    dist_model = WanTransformer3DModel(dist_config).to(device).to(dtype)

    if dist_config.visual_gen_mapping.tp_size > 1:
        _copy_ref_weights_to_tp(ref_model, dist_model, pretrained_cfg)
    else:
        dist_model.load_state_dict(ref_state)

    torch.manual_seed(SEED_INPUT)
    hidden_states = torch.randn((B, C, T, H, W), device=device, dtype=dtype) * 0.1
    encoder_hidden_states = torch.randn(B, _TEXT_SEQ, text_dim, device=device, dtype=dtype) * 0.1
    timestep = torch.tensor([_TIMESTEP], device=device, dtype=dtype)

    with torch.no_grad():
        ref_output = ref_model(
            hidden_states=hidden_states,
            timestep=timestep,
            encoder_hidden_states=encoder_hidden_states,
        )
        dist_output = dist_model(
            hidden_states=hidden_states,
            timestep=timestep,
            encoder_hidden_states=encoder_hidden_states,
        )

    assert dist_output.shape == (B, C, T, H, W), (
        f"[{label}] Rank {rank}: expected shape {(B, C, T, H, W)}, got {tuple(dist_output.shape)}"
    )
    assert torch.isfinite(dist_output).all(), f"[{label}] Rank {rank}: non-finite output"

    abs_diff = (dist_output.float() - ref_output.float()).abs()
    max_abs_diff = abs_diff.max().item()
    mean_abs_diff = abs_diff.mean().item()

    if rank == 0:
        print(
            f"[{label}] comparison stats: "
            f"max_abs_diff={max_abs_diff:.6e}, mean_abs_diff={mean_abs_diff:.6e}"
        )

    torch.testing.assert_close(
        dist_output,
        ref_output,
        rtol=RTOL,
        atol=ATOL,
        msg=f"Rank {rank}: [{label}] WanTransformer3DModel output differs from single-GPU FA4 reference",
    )

    _free(ref_model, dist_model, ref_output, dist_output)


def _assert_wan_parity(label: str, actual: torch.Tensor, expected: torch.Tensor) -> None:
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    x, y = actual.float().flatten(), expected.float().flatten()
    assert y.norm() > 0, f"{label}: zero reference"
    stats = {
        "component": label,
        "dtype": actual.dtype,
        "shape": tuple(actual.shape),
        "relative_l2": ((x - y).norm() / y.norm()).item(),
        "cosine": torch.nn.functional.cosine_similarity(x, y, dim=0).item(),
        "max_abs": (x - y).abs().max().item(),
    }
    assert stats["relative_l2"] <= 1e-2 and stats["cosine"] >= 0.9999, stats


@torch.no_grad()
def _logic_cfg2_ulysses2_vae_subgroup(rank: int, world_size: int) -> None:
    """T1 parity for one synchronous CFG/Ulysses step and a width-sharded Wan VAE decode.

    Compare the guided noise and decoded pixels separately with the same local
    weights and inputs. Only the two conditional ranks own the VAE decode.
    """
    from tensorrt_llm._torch.visual_gen.attention.backends import UlyssesAttention
    from tensorrt_llm._torch.visual_gen.config import DiffusionPipelineConfig
    from tensorrt_llm._torch.visual_gen.models.wan.parallel_vae import ParallelVAE_TrtllmWan
    from tensorrt_llm._torch.visual_gen.models.wan.transformer_wan import WanTransformer3DModel
    from tensorrt_llm._torch.visual_gen.pipeline import BasePipeline
    from tensorrt_llm.visual_gen.args import ParallelConfig

    from .test_parallel_vae import _broadcast_params, _create_small_trtllm_vae

    assert world_size == 4
    device = torch.device("cuda", rank)
    torch.manual_seed(SEED_WEIGHTS)
    ref_config = _make_model_config(_WAN_TEST_CONFIG, backend="VANILLA")
    ref = WanTransformer3DModel(ref_config).to(device, torch.bfloat16).eval()
    # The smaller default makes the two CFG branches indistinguishable in BF16.
    _stabilize_model_weights(ref, gain=0.4)
    _broadcast_params(ref)
    config = _make_model_config(
        _WAN_TEST_CONFIG, backend="VANILLA", cfg_size=2, ulysses_size=2, parallel_vae_size=2
    )
    config.parallel = ParallelConfig(
        cfg_size=2, ulysses_size=2, parallel_vae_size=2, parallel_vae_split_dim="width"
    )
    model = WanTransformer3DModel(config).to(device, torch.bfloat16).eval()
    model.load_state_dict(ref.state_dict())
    assert isinstance(model.blocks[0].attn1.attn, UlyssesAttention)
    assert not model.blocks[0]._use_async_ulysses

    pipeline = BasePipeline.__new__(BasePipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.pipeline_config = DiffusionPipelineConfig(
        parallel=config.parallel, visual_gen_mapping=config.visual_gen_mapping
    )
    torch.manual_seed(SEED_INPUT)
    shape = (1, _WAN_TEST_CONFIG["in_channels"], _VIDEO_T, _VIDEO_H, _VIDEO_W)
    latent = torch.randn(shape, device=device, dtype=torch.bfloat16) * 0.1
    embeds = torch.randn(
        2, _TEXT_SEQ, _WAN_TEST_CONFIG["text_dim"], device=device, dtype=torch.bfloat16
    )
    dist.broadcast(latent, src=0)
    dist.broadcast(embeds, src=0)
    timestep = torch.tensor([_TIMESTEP], device=device, dtype=torch.bfloat16)
    pos, neg = embeds.chunk(2)
    scale = 5.0
    cfg = pipeline._setup_cfg_config(scale, pos, neg)
    assert cfg["enabled"] and cfg["seq_parallel_size"] == 2
    torch.testing.assert_close(cfg["local_embeds"], pos if rank < 2 else neg)

    def forward(
        x: torch.Tensor,
        extra_latents: dict[str, torch.Tensor],
        step_index: int,
        t: torch.Tensor,
        local: torch.Tensor,
        extras: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        return model(hidden_states=x, timestep=t, encoder_hidden_states=local)

    guided = pipeline._denoise_step_cfg_parallel(
        latents=latent,
        extra_stream_latents={},
        step_index=0,
        timestep=timestep,
        local_embeds=cfg["local_embeds"],
        forward_fn=forward,
        guidance_scale=scale,
        guidance_rescale=0.0,
        seq_parallel_size=cfg["seq_parallel_size"],
        local_extras=cfg["local_extras"],
    )[0]
    cond = ref(hidden_states=latent, timestep=timestep, encoder_hidden_states=pos)
    uncond = ref(hidden_states=latent, timestep=timestep, encoder_hidden_states=neg)
    reference = uncond + scale * (cond - uncond)
    # Omitting guidance must change the output by more than the parity tolerance.
    assert (reference - cond).float().norm() > 1e-2 * reference.float().norm()
    _assert_wan_parity("CFG2 / Ulysses2", guided, reference)

    pipeline.vae = _create_small_trtllm_vae(device)
    _broadcast_params(pipeline.vae)
    z = torch.randn(1, 4, 3, 16, 16, device=device)
    dist.broadcast(z, src=0)
    expected = pipeline.vae.decode(z, return_dict=False)[0].clone() if rank < 2 else None
    pipeline.setup_parallel_vae()
    assert pipeline.decodes_latents() == (rank < 2)
    assert isinstance(pipeline.vae, ParallelVAE_TrtllmWan) == (rank < 2)
    pixels = pipeline.decode_latents(z, lambda x: pipeline.vae.decode(x, return_dict=False)[0])
    if rank < 2:
        _assert_wan_parity("VAE subgroup", pixels, expected)
    else:
        assert pixels is None
    dist.barrier()


# =============================================================================
# Tests
# =============================================================================


@pytest.mark.integration
@pytest.mark.wan_t2v
class TestWanTransformerParallel:
    """Wan component correctness across parallel topologies."""

    def test_cfg2_ulysses2_vae_subgroup_4gpu(self) -> None:
        run_test_in_distributed(world_size=4, test_fn=_logic_cfg2_ulysses2_vae_subgroup)

    def _require_flash_attn4(self) -> None:
        assert _flash_attn4_available, (
            "FlashAttn4 JIT kernels not available; expected on the Blackwell CI runner"
        )

    @pytest.mark.parametrize(
        "label,parallel_cfg_kwargs",
        _WAN_8GPU_PARALLEL_COMBINATIONS,
        ids=[name for name, _ in _WAN_8GPU_PARALLEL_COMBINATIONS],
    )
    def test_parallel_all_combinations_vs_single_gpu_8gpu(self, label, parallel_cfg_kwargs):
        self._require_flash_attn4()
        run_test_in_distributed(
            world_size=8,
            test_fn=_logic_wan_transformer_parallel_vs_single_gpu,
            parallel_cfg_kwargs=parallel_cfg_kwargs,
            label=label,
        )

    def test_parallel_attn2d_2x2_vs_single_gpu_4gpu(self):
        self._require_flash_attn4()
        run_test_in_distributed(
            world_size=4,
            test_fn=_logic_wan_transformer_parallel_vs_single_gpu,
            parallel_cfg_kwargs=dict(dit_attn2d_row_size=2, dit_attn2d_col_size=2),
            label="attn2d(2x2)-4gpu",
        )

    def test_parallel_attn2d_2x2_ulysses2_vs_single_gpu_8gpu(self):
        """world=8, attn2d=2×2, ulysses=2 vs single-GPU FA4 reference."""
        self._require_flash_attn4()
        assert _attn2d_available, (
            "FA4 / flash_attn_combine JIT kernels not available; expected on the Blackwell CI runner"
        )
        run_test_in_distributed(
            world_size=8,
            test_fn=_logic_wan_transformer_parallel_vs_single_gpu,
            parallel_cfg_kwargs=dict(
                dit_attn2d_row_size=2,
                dit_attn2d_col_size=2,
                dit_ulysses_size=2,
            ),
            label="attn2d(2x2),ul=2-8gpu",
        )

    def test_parallel_ring4_vs_single_gpu_4gpu(self):
        self._require_flash_attn4()
        run_test_in_distributed(
            world_size=4,
            test_fn=_logic_wan_transformer_parallel_vs_single_gpu,
            parallel_cfg_kwargs=dict(dit_ring_size=4),
            label="ring=4-4gpu",
        )

    def test_parallel_ring2_ul2_vs_single_gpu_4gpu(self):
        self._require_flash_attn4()
        run_test_in_distributed(
            world_size=4,
            test_fn=_logic_wan_transformer_parallel_vs_single_gpu,
            parallel_cfg_kwargs=dict(dit_ring_size=2, dit_ulysses_size=2),
            label="ring=2,ul=2-4gpu",
        )


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])

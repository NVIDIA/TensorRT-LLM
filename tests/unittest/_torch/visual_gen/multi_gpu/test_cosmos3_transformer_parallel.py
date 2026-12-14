# SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for Cosmos3VFMTransformer parallelism (TP, Ulysses, CFG).

Synthetic config + stabilized random weights; compares distributed forwards against
a single-GPU reference on the same rank (same pattern as test_wan_tp / test_flux_tp).
No checkpoint loading.

Run with:
    pytest tests/unittest/_torch/visual_gen/multi_gpu/test_cosmos3_transformer_parallel.py -v -s
"""

import contextlib
import os
from types import SimpleNamespace
from typing import Callable, Tuple
from unittest.mock import patch

os.environ["TLLM_DISABLE_MPI"] = "1"
os.environ["TRTLLM_DISABLE_COSMOS3_GUARDRAILS"] = "1"

import pytest
import torch
import torch.distributed as dist

from tensorrt_llm._torch.visual_gen.config import (
    AttentionConfig,
    DiffusionModelConfig,
    TorchCompileConfig,
    create_attention_metadata_state,
)
from tensorrt_llm._torch.visual_gen.mapping import VisualGenMapping
from tensorrt_llm._torch.visual_gen.models.cosmos3 import transformer_cosmos3
from tensorrt_llm._torch.visual_gen.models.cosmos3.multiview import parse_multiview_attention_policy
from tensorrt_llm._torch.visual_gen.models.cosmos3.pipeline_cosmos3_multiview import (
    Cosmos3MultiviewPipeline,
    MultiviewTextInputs,
)
from tensorrt_llm._torch.visual_gen.models.cosmos3.pipeline_cosmos3_sim_auto import (
    Cosmos3SimAutoPipeline,
)
from tensorrt_llm._torch.visual_gen.models.cosmos3.sim_auto import (
    SIM_AUTO_CONFIG_KEY,
    sim_auto_multiview_block,
)
from tensorrt_llm._torch.visual_gen.models.cosmos3.transformer_cosmos3 import (
    COSMOS3_EDGE_BACKBONE_TYPE,
    COSMOS3_MULTIVIEW_BACKBONE_TYPE,
    QWEN3_RECIPE,
    Cosmos3CrossAttention,
    Cosmos3VFMTransformer,
    _resolve_cosmos3_cross_attention_backend,
)
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.quantization.mode import QuantAlgo
from tensorrt_llm.visual_gen.args import DeCoQuantAttentionConfig

from ._worker_pool import run_distributed

# feature_parity_test_utils and cosmos3_multiview_test_weights are in
# tests/unittest/_torch/visual_gen (spawned workers inherit pytest's sys.path entry for it).
__extra_import_path__ = [".."]

from cosmos3_multiview_test_weights import checkpoint_like_multiview_weights
from cosmos3_sim_auto_test_config import sim_auto_block
from feature_parity_test_utils import RELAXED, STRICT, ParityTolerance, assert_feature_parity

# Attention2D (attn2d) wraps the compute backend in Attention2DAttention, which
# requires (a) an LSE-capable inner backend — only FA4, VANILLA does not support
# LSE — and (b) the ``flash_attn_combine`` JIT kernel.  Detect both up front so the
# attn2d tests fail loudly when the kernels are missing on their Blackwell runner —
# a build/dependency problem, not a reason to skip.
try:
    from tensorrt_llm._torch.visual_gen.attention.backends.flash_attn4 import (
        _flash_attn_fwd as _fa4_fwd,
    )
    from tensorrt_llm._torch.visual_gen.attention.backends.parallel import (
        _flash_attn_combine as _fa_combine,
    )

    _ATTN2D_AVAILABLE = _fa4_fwd is not None and _fa_combine is not None
except ImportError:
    _ATTN2D_AVAILABLE = False

# The FA4 multiview tests need FA4 only, not the attn2d combine kernel.
try:
    from tensorrt_llm._torch.visual_gen.attention.backends.flash_attn4 import (
        _flash_attn_fwd as _fa4_fwd,
    )

    _FA4_AVAILABLE = _fa4_fwd is not None
except ImportError:
    _FA4_AVAILABLE = False

pytestmark = pytest.mark.cosmos3

# Small Cosmos3 config: 8 Q / 4 KV (GQA), hidden_size = 8 * 64 = 512.
# Divisible by TP=2 and TP×Ulysses=4 for both Q and KV head counts.
_COSMOS3_TEST_CONFIG = dict(
    hidden_size=512,
    intermediate_size=512,
    num_hidden_layers=4,
    latent_patch_size=2,
    latent_channel=4,
    position_embedding_type="unified_3d_mrope",
    num_attention_heads=8,
    num_key_value_heads=4,
    head_dim=64,
    rope_scaling={"rope_type": "default", "mrope_section": [12, 10, 10]},
    rms_norm_eps=1e-6,
    vocab_size=1024,
    rope_theta=1_000_000.0,
    max_position_embeddings=4096,
    timestep_scale=1.0,
    base_fps=24.0,
    unified_3d_mrope_temporal_modality_margin=100,
    enable_fps_modulation=True,
)

# attn2d needs an LSE-capable backend (FA4); FA4's CUTE kernels run with head_dim=128.
# Same architecture as _COSMOS3_TEST_CONFIG otherwise (heads still divisible by
# Ulysses=2 for the attn2d+ulysses case). mrope_section must sum to head_dim//2
# (=64 here), so this config uses the real checkpoint sections.
_COSMOS3_FA4_CONFIG = dict(
    _COSMOS3_TEST_CONFIG,
    head_dim=128,
    hidden_size=8 * 128,
    intermediate_size=1024,
    rope_scaling={"rope_type": "default", "mrope_section": [24, 20, 20]},
)

# Edge (Nemotron-dense) recipe. The point of covering it here is the MLP: the
# Qwen recipe builds a GatedMLP whose gate_proj/up_proj the loader fuses into
# gate_up_proj, while Edge builds a plain relu² MLP with no fusion — a
# different column/row sharding path that the configs above never reach. The
# latent-geometry values are the recipe's validated invariants and cannot
# shrink; only the backbone dimensions do.
_COSMOS3_EDGE_CONFIG = dict(
    _COSMOS3_TEST_CONFIG,
    backbone_type=COSMOS3_EDGE_BACKBONE_TYPE,
    hidden_act="relu2",
    use_und_k_norm_for_gen=True,
    attention_bias=False,
    sound_gen=False,
    sound_dim=None,
    latent_channel=48,
    latent_patch_size=2,
    patch_latent_dim=192,
    rope_axes_dim=[12, 10, 10],
    qk_norm_for_text=False,
    rms_norm_eps=1e-5,
    temporal_compression_factor=4,
)

# Video: [B, C, T, H, W]. patch_size=2 → seq_len = T * (H/2) * (W/2).
# T=2, H=W=4 → seq_len=8 (divisible by Ulysses=2). T>1 exercises fps modulation.
_LATENT_T = 2
_LATENT_H = 4
_LATENT_W = 4
_TEXT_LEN = 8
_MAX_TEXT_LEN = 16
_TIMESTEP = 500.0
_NUM_TRAIN_TIMESTEPS = 1000.0
_FPS = 24.0

# Audio (sound) modality: audio tokens are appended to the gen sequence, so the
# combined seq becomes video_tokens (8) + T_audio. Keep T_audio even so the
# combined length stays divisible by Ulysses=2 (the sharder also pads, but this
# keeps the parity comparison free of padding artifacts).
_AUDIO_DIM = 16
_T_AUDIO = 4
_SOUND_LATENT_FPS = 24.0

# Same architecture as _COSMOS3_TEST_CONFIG, with the audio modality enabled.
# The transformer reads audio attributes via the legacy ``sound_*`` keys.
_COSMOS3_AUDIO_CONFIG = dict(
    **_COSMOS3_TEST_CONFIG,
    sound_gen=True,
    sound_dim=_AUDIO_DIM,
    sound_latent_fps=_SOUND_LATENT_FPS,
    temporal_compression_factor_sound=1,
)

_ACTION_DIM = 64
_T_ACTION = 4
_COSMOS3_ACTION_CONFIG = dict(
    **_COSMOS3_TEST_CONFIG,
    action_gen=True,
    action_dim=_ACTION_DIM,
    num_embodiment_domains=32,
)

# Multiview (camera-rig) recipe, three cameras: 8 Q / 4 KV heads so Ulysses 2 and 4 divide
# both. Latent 2 x 2 per frame -> one token per frame and camera; 5 frames per camera, control
# + target -> 30 generation tokens, padded under Ulysses 4.
_MV_CAMERA_IDS = {
    "camera_front_wide_120fov": 0,
    "camera_cross_right_120fov": 1,
    "camera_cross_left_120fov": 5,
}
_COSMOS3_MULTIVIEW_CONFIG = dict(
    action_dim=32,
    action_gen=False,
    attention_bias=False,
    attention_dropout=0.0,
    backbone_type=COSMOS3_MULTIVIEW_BACKBONE_TYPE,
    base_fps=30,
    enable_fps_modulation=True,
    head_dim=8,
    hidden_act="silu",
    hidden_size=64,
    intermediate_size=128,
    latent_channel=48,
    latent_patch_size=2,
    multiview={
        "cameras": list(_MV_CAMERA_IDS),
        "cross_view_past_window_seconds": 0.4,
        "lidar": {"latent_channels": 128},
        "rig_view_embedding": {
            "camera_ids": dict(_MV_CAMERA_IDS),
            "lidar_id": 11,
            "num_embeddings": 12,
        },
    },
    num_attention_heads=8,
    num_embodiment_domains=32,
    num_hidden_layers=2,
    num_key_value_heads=4,
    patch_latent_dim=192,
    qk_norm_for_text=True,
    rms_norm_eps=1e-6,
    rope_axes_dim=[2, 1, 1],
    rope_scaling={"mrope_interleaved": True, "mrope_section": [2, 1, 1], "rope_type": "default"},
    rope_theta=5000000,
    sound_dim=None,
    sound_gen=False,
    sound_latent_fps=25,
    timestep_scale=0.001,
    unified_3d_mrope_reset_spatial_ids=True,
    unified_3d_mrope_temporal_modality_margin=15000,
    use_und_k_norm_for_gen=False,
    vocab_size=64,
)
# Root config.json attention policy of the released checkpoint.
_MV_ROOT_CONFIG = {
    "per_view_captions": True,
    "per_view_caption_task": "av_joint_camera_lidar_transfer",
    "model": {
        "config": {
            "joint_attn_implementation": "multiview",
            "diffusion_expert_config": {"num_view_embeddings": 12},
            "multiview_attention": {
                "backend": "maskless",
                "geometry_position_encoding": "baseline",
                "maskless_cross_view_band_keys": "other_views",
                "maskless_cross_view_band_radius": 0,
                "maskless_cross_view_include_frame_zero": False,
                "mask": {
                    "attention_scope": "decomposed",
                    "control_attends_sensor": True,
                    "lidar_attends_captions": True,
                    "radar_attends_captions": True,
                    "cross_view_temporal_window": {
                        "bounds": [-0.4, 0.0],
                        "includes_first_frame": False,
                    },
                    "same_view_temporal_window": {
                        "control_to_control_bounds": None,
                        "control_to_sensor_bounds": None,
                        "sensor_to_control_bounds": None,
                        "sensor_to_sensor_bounds": None,
                    },
                },
            },
        }
    },
}
# The multiview recipe with FA4-sized heads (head_dim 128; MRoPE axes sum to head_dim / 2).
_COSMOS3_MULTIVIEW_FA4_CONFIG = dict(
    _COSMOS3_MULTIVIEW_CONFIG,
    head_dim=128,
    hidden_size=8 * 128,
    intermediate_size=1024,
    rope_axes_dim=[24, 20, 20],
    rope_scaling={"mrope_interleaved": True, "mrope_section": [24, 20, 20], "rope_type": "default"},
)
_MV_FRAMES_PER_VIEW = 5
_MV_CAPTION_LENS = (9, 6, 7)
_MV_VIEW_IDS = (1, 0, 5)
_MV_GUIDANCE = 3.0

SEED_WEIGHTS = 123
SEED_INPUT = 456
SEED_COND_TEXT = 42
SEED_UNCOND_TEXT = 123

RTOL = 1e-2
ATOL = 1e-2


@pytest.mark.parametrize(
    ("backend", "mapping", "expected"),
    [
        ("TRTLLM", None, "VANILLA"),
        ("CUTEDSL", None, "CUTEDSL"),
        (
            "CUTEDSL",
            SimpleNamespace(ulysses_size=1, attn2d_row_size=1, attn2d_col_size=1),
            "CUTEDSL",
        ),
        (
            "FA4",
            SimpleNamespace(ulysses_size=2, attn2d_row_size=2, attn2d_col_size=2),
            "FA4",
        ),
    ],
)
def test_cosmos3_cross_attention_backend_resolution(backend, mapping, expected):
    assert _resolve_cosmos3_cross_attention_backend(backend, mapping) == expected
    # DeCo-Attention keeps CUTEDSL with FP8 PV and raises with NVFP4 PV.
    recipe = DeCoQuantAttentionConfig()
    assert _resolve_cosmos3_cross_attention_backend(backend, mapping, recipe) == expected
    recipe = DeCoQuantAttentionConfig(v_dtype="nvfp4")
    if expected == "CUTEDSL":
        with pytest.raises(ValueError, match="does not support v_dtype nvfp4"):
            _resolve_cosmos3_cross_attention_backend(backend, mapping, recipe)
    else:
        assert _resolve_cosmos3_cross_attention_backend(backend, mapping, recipe) == expected


@pytest.mark.cpu_only
def test_cosmos3_cross_attention_keeps_nccl_with_ce_plan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tensorrt_llm._torch.visual_gen.attention import attention as attention_module
    from tensorrt_llm._torch.visual_gen.attention.attention import Attention
    from tensorrt_llm.visual_gen.args import ParallelConfig

    plans: list[object] = []

    def record_plan(inner: object, **kwargs: object) -> object:
        plans.append(kwargs["ulysses_head_plan"])
        return inner

    monkeypatch.setattr(attention_module, "wrap_parallel_attention", record_plan)
    # Equal Q/K/V head counts would otherwise attach a CE exchange.
    pretrained = dict(_COSMOS3_TEST_CONFIG, num_key_value_heads=8)
    config = _make_model_config(pretrained, ulysses_size=2)
    config.parallel = ParallelConfig(ulysses_size=2, ulysses_head_plan="whole")
    config.skip_create_weights_in_init = True
    with torch.device("meta"):
        cross = Cosmos3CrossAttention(
            hidden_size=pretrained["hidden_size"],
            num_attention_heads=pretrained["num_attention_heads"],
            num_key_value_heads=pretrained["num_key_value_heads"],
            head_dim=pretrained["head_dim"],
            model_config=config,
            recipe=QWEN3_RECIPE,
        )
        Attention(
            hidden_size=pretrained["hidden_size"],
            num_attention_heads=pretrained["num_attention_heads"],
            num_key_value_heads=pretrained["num_key_value_heads"],
            head_dim=pretrained["head_dim"],
            config=config,
        )
    assert cross._is_cross_attention_layer
    assert plans == [None, "whole"]


def test_cosmos3_deco_cross_attention(require_deco_kernels):
    """A fused generation projection still attends to a separate text prefix."""
    device = require_deco_kernels()

    from tensorrt_llm._torch.visual_gen.attention.backends.cute_dsl import DeCoAttention
    from tensorrt_llm._torch.visual_gen.attention.backends.vanilla import VanillaAttention
    from tensorrt_llm._torch.visual_gen.cute_dsl_kernels.blackwell import deco_attention

    config = _make_model_config(_COSMOS3_FA4_CONFIG, backend="CUTEDSL")
    config.attention = AttentionConfig(
        backend="CUTEDSL", quant_attention_config=DeCoQuantAttentionConfig(ignore_steps=[0])
    )
    config.attention_metadata_state = create_attention_metadata_state()
    layer = Cosmos3CrossAttention(1024, 8, 4, 128, config, QWEN3_RECIPE)
    assert isinstance(layer.attn, DeCoAttention)
    assert layer.attn.is_cross_attention

    # The first sample has no text. Its padded text rows must never enter attention.
    gen = torch.Generator(device=device).manual_seed(SEED_INPUT)
    q, k, v, kt, vt = (
        torch.randn(2, s, h, 128, dtype=torch.bfloat16, device=device, generator=gen)
        for s, h in ((2048, 8), (2048, 4), (2048, 4), (16, 4), (16, 4))
    )
    kt[0].fill_(float("nan"))
    vt[0].fill_(float("nan"))
    inputs = (q, k, v, kt, vt, [0, 16], None)
    with patch.object(deco_attention, "prepare", wraps=deco_attention.prepare) as prepare:
        output = layer._forward_with_text_prefixes(*inputs)
        config.attention_metadata_state["attention_quant_ignored"] = True
        assert isinstance(layer.attn, VanillaAttention)
        ref = layer._forward_with_text_prefixes(*inputs).float()
    lengths = [(call.args[0].shape[1], call.args[1].shape[1]) for call in prepare.call_args_list]
    assert lengths == [(2048, 2048), (2048, 2064)]
    assert (output.float() - ref).norm() < 0.5 * ref.norm()


@pytest.mark.parametrize("ulysses_size", [1, 2])
def test_cosmos3_cross_attention_rejects_cute_dsl_with_attention2d(ulysses_size):
    mapping = SimpleNamespace(
        ulysses_size=ulysses_size,
        attn2d_row_size=2,
        attn2d_col_size=2,
    )
    with pytest.raises(ValueError, match="Use attention backend FA4"):
        _resolve_cosmos3_cross_attention_backend("CUTEDSL", mapping)


def test_cute_dsl_ulysses_backend_rejected():
    config = _make_model_config(
        _COSMOS3_TEST_CONFIG,
        ulysses_size=2,
        backend="CUTEDSL",
    )
    with pytest.raises(ValueError, match="Use attention backend VANILLA or FA4"):
        Cosmos3CrossAttention(
            hidden_size=_COSMOS3_TEST_CONFIG["hidden_size"],
            num_attention_heads=_COSMOS3_TEST_CONFIG["num_attention_heads"],
            num_key_value_heads=_COSMOS3_TEST_CONFIG["num_key_value_heads"],
            head_dim=_COSMOS3_TEST_CONFIG["head_dim"],
            model_config=config,
            recipe=QWEN3_RECIPE,
        )

    assert config.attention.backend == "CUTEDSL"


def test_cosmos3_deco_nvfp4_pv_rejected():
    config = _make_model_config(_COSMOS3_TEST_CONFIG, backend="CUTEDSL")
    config.attention.quant_attention_config = DeCoQuantAttentionConfig(v_dtype="nvfp4")
    with pytest.raises(ValueError, match="does not support v_dtype nvfp4"):
        Cosmos3CrossAttention(
            hidden_size=_COSMOS3_TEST_CONFIG["hidden_size"],
            num_attention_heads=_COSMOS3_TEST_CONFIG["num_attention_heads"],
            num_key_value_heads=_COSMOS3_TEST_CONFIG["num_key_value_heads"],
            head_dim=_COSMOS3_TEST_CONFIG["head_dim"],
            model_config=config,
            recipe=QWEN3_RECIPE,
        )


@pytest.fixture(autouse=True, scope="module")
def _cleanup_mpi_env():
    yield
    os.environ.pop("TLLM_DISABLE_MPI", None)


# =============================================================================
# Distributed helpers
# =============================================================================


def run_test_in_distributed(world_size: int, test_fn: Callable, use_cuda: bool = True):
    if use_cuda and torch.cuda.device_count() < world_size:
        pytest.skip(f"Test requires {world_size} GPUs, only {torch.cuda.device_count()} available")
    run_distributed(
        world_size, test_fn, dist_backend="nccl" if use_cuda else "gloo", preload=("tensorrt_llm",)
    )


# =============================================================================
# Model config + weight helpers
# =============================================================================


def _make_model_config(
    pretrained_dict,
    *,
    cfg_size=1,
    tp_size=1,
    ulysses_size=1,
    attn2d_row_size=1,
    attn2d_col_size=1,
    backend="VANILLA",
    quant_config=None,
):
    pretrained_config = SimpleNamespace(**pretrained_dict)
    ws = cfg_size * tp_size * ulysses_size * attn2d_row_size * attn2d_col_size
    if ws > 1 and dist.is_initialized():
        ws = dist.get_world_size()
        rk = dist.get_rank()
    else:
        rk = 0
    vgm = VisualGenMapping(
        world_size=ws,
        rank=rk,
        cfg_size=cfg_size,
        tp_size=tp_size,
        ulysses_size=ulysses_size,
        attn2d_row_size=attn2d_row_size,
        attn2d_col_size=attn2d_col_size,
    )
    config = DiffusionModelConfig(
        pretrained_config=pretrained_config,
        quant_config=quant_config if quant_config is not None else QuantConfig(),
        torch_compile=TorchCompileConfig(enable=False),
        attention=AttentionConfig(backend=backend),
        visual_gen_mapping=vgm,
        skip_create_weights_in_init=False,
    )
    config.mapping = vgm.to_llm_mapping()
    return config


def _stabilize_model_weights(model: Cosmos3VFMTransformer) -> None:
    """Small uniform init so BF16 forwards stay bounded through both pathways."""
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "norm" in name and name.endswith(".weight"):
                p.fill_(1.0)
            elif p.ndim >= 2:
                fan_in = p.shape[1]
                std = 0.02 / max(1.0, fan_in**0.5)
                p.data.uniform_(-std, std)
            else:
                p.data.uniform_(-0.01, 0.01)


# Shared static activation scale for synthetic FP8 "calibration". One value for
# every projection keeps q/k/v (and gate/up) scales equal, which is the invariant
# ModelOpt calibration produces and the shared-quantize fast path relies on.
_FP8_INPUT_SCALE = 1e-2
_FP8_SCALE_SUFFIXES = ("weight_scale", "input_scale", "inv_input_scale", "kv_scales")


def _init_static_fp8_weights(model: Cosmos3VFMTransformer) -> None:
    """Synthesize a calibrated static-FP8 state on the unsharded model.

    Non-quantized parameters get the `_stabilize_model_weights` init; each FP8
    Linear gets weights quantized from the same distribution with a per-tensor
    amax/448 weight_scale and the shared static input_scale.
    """
    from tensorrt_llm._torch.modules.linear import Linear as TrtllmLinear

    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.dtype == torch.float8_e4m3fn or name.endswith(_FP8_SCALE_SUFFIXES):
                continue
            if "norm" in name and name.endswith(".weight"):
                p.fill_(1.0)
            elif p.ndim >= 2:
                fan_in = p.shape[1]
                std = 0.02 / max(1.0, fan_in**0.5)
                p.data.uniform_(-std, std)
            else:
                p.data.uniform_(-0.01, 0.01)
        for _, module in model.named_modules():
            if not (
                isinstance(module, TrtllmLinear) and module.weight.dtype == torch.float8_e4m3fn
            ):
                continue
            fan_in = module.weight.shape[1]
            std = 0.02 / max(1.0, fan_in**0.5)
            w = torch.empty(
                module.weight.shape, device=module.weight.device, dtype=torch.float32
            ).uniform_(-std, std)
            weight_scale = w.abs().amax() / 448.0
            module.weight.data.copy_((w / weight_scale).to(torch.float8_e4m3fn))
            module.weight_scale.data.copy_(weight_scale)
            module.input_scale.data.fill_(_FP8_INPUT_SCALE)
            module.inv_input_scale.data.fill_(1.0 / _FP8_INPUT_SCALE)


def _assert_static_fp8_engaged(model: Cosmos3VFMTransformer) -> None:
    """The test must exercise W8A8 with split projections, not silently run BF16."""
    cross_attn = model.gen_layers[0].cross_attention
    assert cross_attn.to_q.weight.dtype == torch.float8_e4m3fn
    assert cross_attn._maybe_share_qkv_quantize is True
    mlp = model.gen_layers[0].mlp
    assert mlp.gate_proj.weight.dtype == torch.float8_e4m3fn
    assert mlp._maybe_share_gate_up_quantize is True


def _shard_dim0(tensor, tp_rank, tp_size):
    chunk = tensor.shape[0] // tp_size
    return tensor[tp_rank * chunk : (tp_rank + 1) * chunk].contiguous()


def _shard_dim1(tensor, tp_rank, tp_size):
    chunk = tensor.shape[1] // tp_size
    return tensor[:, tp_rank * chunk : (tp_rank + 1) * chunk].contiguous()


def _shard_fused_qkv(tensor, tp_rank, tp_size, q_dim, kv_dim):
    q, k, v = tensor.split([q_dim, kv_dim, kv_dim], dim=0)
    return torch.cat(
        [
            _shard_dim0(q, tp_rank, tp_size),
            _shard_dim0(k, tp_rank, tp_size),
            _shard_dim0(v, tp_rank, tp_size),
        ],
        dim=0,
    )


def _shard_fused_gate_up(tensor, tp_rank, tp_size):
    half = tensor.shape[0] // 2
    gate, up = tensor.split([half, half], dim=0)
    return torch.cat(
        [
            _shard_dim0(gate, tp_rank, tp_size),
            _shard_dim0(up, tp_rank, tp_size),
        ],
        dim=0,
    )


def _qkv_output_dims() -> Tuple[int, int]:
    """Full (q_dim, kv_dim) for fused gen-path QKV (GQA-aware)."""
    q_dim = _COSMOS3_TEST_CONFIG["num_attention_heads"] * _COSMOS3_TEST_CONFIG["head_dim"]
    kv_dim = _COSMOS3_TEST_CONFIG["num_key_value_heads"] * _COSMOS3_TEST_CONFIG["head_dim"]
    return q_dim, kv_dim


def _fused_qkv_dims(ref_param: torch.Tensor) -> Tuple[int, int]:
    """Return (q_dim, kv_dim) for a fused QKV weight/bias stacked as [Q|K|V] on dim 0."""
    q_dim, kv_dim = _qkv_output_dims()
    expected = q_dim + 2 * kv_dim
    if ref_param.shape[0] == expected:
        return q_dim, kv_dim
    raise ValueError(
        f"Cannot infer fused QKV dims from shape {ref_param.shape}; "
        f"expected dim0={expected} for GQA config"
    )


def _copy_ref_weights_to_tp(ref_model, tp_model, tp_rank, tp_size):
    """Copy TP=1 reference weights into a TP-sharded model (WAN/Flux pattern)."""
    ref_params = dict(ref_model.named_parameters())

    with torch.no_grad():
        for tp_name, tp_param in tp_model.named_parameters():
            if tp_name not in ref_params:
                continue

            ref_param = ref_params[tp_name]

            if tp_param.shape == ref_param.shape:
                tp_param.data.copy_(ref_param.data)
            elif tp_param.ndim >= 2 and tp_param.shape[1] == ref_param.shape[1]:
                if "qkv_proj" in tp_name:
                    q_dim, kv_dim = _fused_qkv_dims(ref_param)
                    tp_param.data.copy_(
                        _shard_fused_qkv(ref_param.data, tp_rank, tp_size, q_dim, kv_dim)
                    )
                elif "gate_up_proj" in tp_name:
                    tp_param.data.copy_(_shard_fused_gate_up(ref_param.data, tp_rank, tp_size))
                else:
                    tp_param.data.copy_(_shard_dim0(ref_param.data, tp_rank, tp_size))
            elif tp_param.ndim >= 2 and tp_param.shape[0] == ref_param.shape[0]:
                tp_param.data.copy_(_shard_dim1(ref_param.data, tp_rank, tp_size))
            elif tp_param.ndim == 1 and tp_param.shape[0] < ref_param.shape[0]:
                if "qkv_proj" in tp_name:
                    q_dim, kv_dim = _fused_qkv_dims(ref_param)
                    tp_param.data.copy_(
                        _shard_fused_qkv(ref_param.data, tp_rank, tp_size, q_dim, kv_dim)
                    )
                elif "gate_up_proj" in tp_name:
                    tp_param.data.copy_(_shard_fused_gate_up(ref_param.data, tp_rank, tp_size))
                else:
                    tp_param.data.copy_(_shard_dim0(ref_param.data, tp_rank, tp_size))
            else:
                raise ValueError(
                    f"Cannot shard {tp_name}: ref={ref_param.shape}, tp={tp_param.shape}"
                )


def _cosmos3_inputs(
    device: torch.device,
    *,
    channels: int,
    text_seed: int,
    batch: int = 1,
    dtype: torch.dtype = torch.bfloat16,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Tuple[int, int, int]]:
    torch.manual_seed(SEED_INPUT)
    hidden_states = (
        torch.randn(
            batch,
            channels,
            _LATENT_T,
            _LATENT_H,
            _LATENT_W,
            device=device,
            dtype=dtype,
        )
        * 0.1
    )
    timestep = torch.full((batch,), _TIMESTEP, device=device, dtype=torch.float32)
    torch.manual_seed(text_seed)
    text_ids = torch.randint(1, 1000, (batch, _MAX_TEXT_LEN), device=device, dtype=torch.long)
    text_mask = torch.zeros(batch, _MAX_TEXT_LEN, device=device, dtype=torch.long)
    text_mask[:, :_TEXT_LEN] = 1
    return hidden_states, timestep, text_ids, text_mask, (_LATENT_T, _LATENT_H, _LATENT_W)


def _forward(
    model: Cosmos3VFMTransformer,
    device: torch.device,
    text_seed: int,
    pretrained_dict: dict = None,
) -> torch.Tensor:
    # Latent channel count is a recipe invariant, not a free knob: the Edge
    # recipe validates 48 where the Qwen test config uses 4.
    config = pretrained_dict if pretrained_dict is not None else _COSMOS3_TEST_CONFIG
    channels = config["latent_channel"]
    hs, ts, text_ids, text_mask, video_shape = _cosmos3_inputs(
        device, channels=channels, text_seed=text_seed
    )
    model.reset_cache()
    with torch.inference_mode():
        return model(
            hidden_states=hs,
            timestep=ts / _NUM_TRAIN_TIMESTEPS,
            raw_timestep=ts,
            text_ids=text_ids,
            text_mask=text_mask,
            video_shape=video_shape,
            fps=_FPS,
        ).video


def _forward_with_unequal_text_lengths(
    model: Cosmos3VFMTransformer, device: torch.device, text_seed: int
) -> torch.Tensor:
    channels = _COSMOS3_TEST_CONFIG["latent_channel"]
    hs, ts, text_ids, text_mask, video_shape = _cosmos3_inputs(
        device, channels=channels, text_seed=text_seed, batch=2
    )
    text_mask.zero_()
    text_mask[0, :2] = 1
    text_mask[1, :_TEXT_LEN] = 1
    model.reset_cache()
    with torch.inference_mode():
        return model(
            hidden_states=hs,
            timestep=ts / _NUM_TRAIN_TIMESTEPS,
            raw_timestep=ts,
            text_ids=text_ids,
            text_mask=text_mask,
            video_shape=video_shape,
            fps=_FPS,
        ).video


def _forward_with_audio(
    model: Cosmos3VFMTransformer, device: torch.device, text_seed: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Forward an audio-enabled model; returns (video_velocity, audio_velocity)."""
    channels = _COSMOS3_TEST_CONFIG["latent_channel"]
    hs, ts, text_ids, text_mask, video_shape = _cosmos3_inputs(
        device, channels=channels, text_seed=text_seed
    )
    # Deterministic audio noise, independent of the (seed-controlled) video/text
    # inputs, so ref and parallel models see identical audio_latents.
    torch.manual_seed(SEED_INPUT + 1)
    audio_latents = (
        torch.randn(hs.shape[0], _AUDIO_DIM, _T_AUDIO, device=device, dtype=hs.dtype) * 0.1
    )
    model.reset_cache()
    with torch.inference_mode():
        out = model(
            hidden_states=hs,
            timestep=ts / _NUM_TRAIN_TIMESTEPS,
            raw_timestep=ts,
            text_ids=text_ids,
            text_mask=text_mask,
            video_shape=video_shape,
            fps=_FPS,
            audio_latents=audio_latents,
        )
    return out.video, out.audio


def _forward_with_action(
    model: Cosmos3VFMTransformer, device: torch.device, text_seed: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    channels = _COSMOS3_TEST_CONFIG["latent_channel"]
    hs, ts, text_ids, text_mask, video_shape = _cosmos3_inputs(
        device, channels=channels, text_seed=text_seed
    )
    torch.manual_seed(SEED_INPUT + 2)
    action_latents = (
        torch.randn(hs.shape[0], _T_ACTION, _ACTION_DIM, device=device, dtype=hs.dtype) * 0.1
    )
    domain_ids = torch.tensor([7], dtype=torch.long, device=device)
    model.reset_cache()
    with torch.inference_mode():
        out = model(
            hidden_states=hs,
            timestep=ts / _NUM_TRAIN_TIMESTEPS,
            raw_timestep=ts,
            text_ids=text_ids,
            text_mask=text_mask,
            video_shape=video_shape,
            fps=_FPS,
            action_latents=action_latents,
            action_domain_ids=domain_ids,
        )
    return out.video, out.action


def _build_ref_and_parallel(
    *,
    tp_size: int = 1,
    ulysses_size: int = 1,
    cfg_size: int = 1,
    attn2d_row_size: int = 1,
    attn2d_col_size: int = 1,
    backend: str = "VANILLA",
    pretrained_dict: dict = None,
) -> Tuple[Cosmos3VFMTransformer, Cosmos3VFMTransformer, VisualGenMapping, torch.device]:
    pretrained_dict = pretrained_dict if pretrained_dict is not None else _COSMOS3_TEST_CONFIG
    device = torch.device(f"cuda:{dist.get_rank() % torch.cuda.device_count()}")

    torch.manual_seed(SEED_WEIGHTS)
    # Reference is the unsharded model on the same compute backend, so parity isolates
    # the parallelism (e.g. FA4-full vs FA4+attn2d) rather than comparing backends.
    ref_config = _make_model_config(pretrained_dict, tp_size=1, ulysses_size=1, backend=backend)
    # Do not .to(bfloat16) the whole module — RoPE inv_freq must stay fp32 (see
    # Qwen3VLTextRotaryEmbedding.forward). post_load_weights() sets Linear/MLP to bf16.
    ref_model = Cosmos3VFMTransformer(ref_config).to(device).eval()
    _stabilize_model_weights(ref_model)
    ref_model.post_load_weights()

    torch.manual_seed(SEED_WEIGHTS)
    parallel_config = _make_model_config(
        pretrained_dict,
        cfg_size=cfg_size,
        tp_size=tp_size,
        ulysses_size=ulysses_size,
        attn2d_row_size=attn2d_row_size,
        attn2d_col_size=attn2d_col_size,
        backend=backend,
    )
    vgm = parallel_config.visual_gen_mapping
    parallel_model = Cosmos3VFMTransformer(parallel_config).to(device).eval()
    if tp_size > 1:
        _copy_ref_weights_to_tp(ref_model, parallel_model, vgm.tp_rank, tp_size)
    else:
        parallel_model.load_state_dict(ref_model.state_dict())
    parallel_model.post_load_weights()

    return ref_model, parallel_model, vgm, device


def _build_fp8_ref_and_parallel(
    *,
    tp_size: int = 1,
    ulysses_size: int = 1,
    cfg_size: int = 1,
) -> Tuple[Cosmos3VFMTransformer, Cosmos3VFMTransformer, VisualGenMapping, torch.device]:
    """Static-FP8 variant of `_build_ref_and_parallel`.

    Both models carry the same synthetic calibrated FP8 state (same weights,
    same per-tensor scales), so parity isolates the parallelism over the
    W8A8 path with split q/k/v and gate/up projections.
    """
    device = torch.device(f"cuda:{dist.get_rank() % torch.cuda.device_count()}")

    torch.manual_seed(SEED_WEIGHTS)
    ref_config = _make_model_config(
        _COSMOS3_TEST_CONFIG,
        quant_config=QuantConfig(quant_algo=QuantAlgo.FP8),
    )
    ref_model = Cosmos3VFMTransformer(ref_config).to(device).eval()
    _init_static_fp8_weights(ref_model)
    ref_model.post_load_weights()
    _assert_static_fp8_engaged(ref_model)

    parallel_config = _make_model_config(
        _COSMOS3_TEST_CONFIG,
        cfg_size=cfg_size,
        tp_size=tp_size,
        ulysses_size=ulysses_size,
        quant_config=QuantConfig(quant_algo=QuantAlgo.FP8),
    )
    vgm = parallel_config.visual_gen_mapping
    parallel_model = Cosmos3VFMTransformer(parallel_config).to(device).eval()
    if tp_size > 1:
        _copy_ref_weights_to_tp(ref_model, parallel_model, vgm.tp_rank, tp_size)
    else:
        parallel_model.load_state_dict(ref_model.state_dict())
    parallel_model.post_load_weights()
    _assert_static_fp8_engaged(parallel_model)

    return ref_model, parallel_model, vgm, device


def _build_multiview_model(
    config: DiffusionModelConfig, device: torch.device
) -> Cosmos3VFMTransformer:
    """BF16 multiview transformer with float32 buffers (RoPE) and the validated policy."""
    model = Cosmos3VFMTransformer(config)
    fp32_buffers = {
        (id(module), name): buf.clone()
        for module in model.modules()
        for name, buf in module._buffers.items()
        if buf is not None and buf.is_floating_point()
    }
    model = model.to(device, torch.bfloat16).eval()
    for module in model.modules():
        for name in list(module._buffers):
            key = (id(module), name)
            if key in fp32_buffers:
                module._buffers[name] = fp32_buffers[key].to(device)
    model.multiview_attention = parse_multiview_attention_policy(
        _MV_ROOT_CONFIG, model.multiview_rig
    )
    return model


def _weights_config(pretrained_dict: dict) -> SimpleNamespace:
    """The config the checkpoint-like weights read; a causal config declares its rig in its
    ``cosmos3_nano_sim_auto`` block."""
    config = dict(pretrained_dict)
    if SIM_AUTO_CONFIG_KEY in config:
        config["multiview"] = sim_auto_multiview_block(config[SIM_AUTO_CONFIG_KEY])
    return SimpleNamespace(**config)


def _build_multiview_ref_and_parallel(
    *,
    cfg_size: int = 1,
    ulysses_size: int = 1,
    backend: str = "VANILLA",
    pretrained_dict: dict = _COSMOS3_MULTIVIEW_CONFIG,
) -> Tuple[Cosmos3VFMTransformer, Cosmos3VFMTransformer, torch.device]:
    device = torch.device(f"cuda:{dist.get_rank() % torch.cuda.device_count()}")
    ref_model = _build_multiview_model(_make_model_config(pretrained_dict, backend=backend), device)
    ref_model.load_weights(
        checkpoint_like_multiview_weights(_weights_config(pretrained_dict), seed=SEED_WEIGHTS)
    )
    parallel_model = _build_multiview_model(
        _make_model_config(
            pretrained_dict, cfg_size=cfg_size, ulysses_size=ulysses_size, backend=backend
        ),
        device,
    )
    parallel_model.load_state_dict(ref_model.state_dict())
    ref_model.post_load_weights()
    parallel_model.post_load_weights()
    return ref_model, parallel_model, device


def _multiview_inputs(device: torch.device, text_seed: int, *, with_control: bool = True) -> dict:
    """Keyword arguments of a three-camera image2video forward.

    With ``with_control`` the sample is a transfer sample (control item, then target);
    without, the target is the only vision item (15 generation tokens, padded under Ulysses).
    """
    frames = 3 * _MV_FRAMES_PER_VIEW
    torch.manual_seed(SEED_INPUT)
    hs = torch.randn(1, 48, frames, 2, 2, device=device, dtype=torch.bfloat16)
    control = torch.randn_like(hs)
    mask = torch.ones(1, 1, frames, 1, 1, device=device, dtype=torch.bfloat16)
    mask[:, :, [0, _MV_FRAMES_PER_VIEW, 2 * _MV_FRAMES_PER_VIEW]] = 0
    torch.manual_seed(text_seed)
    text_ids = torch.randint(1, 64, (3, max(_MV_CAPTION_LENS)), device=device)
    text_mask = torch.zeros_like(text_ids)
    for row, length in enumerate(_MV_CAPTION_LENS):
        text_mask[row, :length] = 1
    raw_timestep = torch.tensor([993.0], device=device)
    return dict(
        hidden_states=hs,
        timestep=raw_timestep / 1000,
        raw_timestep=raw_timestep,
        text_ids=text_ids,
        text_mask=text_mask,
        video_shape=(frames, 2, 2),
        fps=30.0,
        noisy_frame_mask=mask,
        control_latents=[control] if with_control else None,
        view_ids=torch.tensor(_MV_VIEW_IDS, device=device),
    )


def _multiview_forward(
    model: Cosmos3VFMTransformer, device: torch.device, text_seed: int, *, with_control: bool = True
) -> torch.Tensor:
    """Forward of :func:`_multiview_inputs`: ``[1, 48, 3 * T, 2, 2]`` velocity."""
    inputs = _multiview_inputs(device, text_seed, with_control=with_control)
    model.reset_cache()
    with torch.inference_mode():
        out = model(**inputs).video
    plan = model.cached_multiview_plan
    assert plan is not None, "the decomposed multiview path did not run"
    assert plan.num_items == (2 if with_control else 1)
    return out


def _cfg_text_seed(rank: int, *, tp_size: int, ulysses_size: int, cfg_size: int) -> int:
    if cfg_size > 1:
        cfg_rank = rank // (tp_size * ulysses_size)
        return SEED_COND_TEXT if cfg_rank == 0 else SEED_UNCOND_TEXT
    return SEED_COND_TEXT


def _assert_parity(actual: torch.Tensor, expected: torch.Tensor, *, msg: str) -> None:
    assert actual.shape == expected.shape, f"{msg}: shape {actual.shape} vs {expected.shape}"
    actual_f = actual.float()
    expected_f = expected.float()
    assert not torch.isnan(actual_f).any(), msg
    assert not torch.isinf(actual_f).any(), msg
    torch.testing.assert_close(actual_f, expected_f, rtol=RTOL, atol=ATOL, msg=msg)


def _assert_multiview_ulysses_parity(
    rank: int, actual: torch.Tensor, expected: torch.Tensor, *, label: str
) -> None:
    """The RELAXED feature-parity gate of a multiview Ulysses output vs one GPU."""
    metrics = assert_feature_parity(
        actual, expected, RELAXED, msg=f"Rank {rank}: {label} vs single-GPU"
    )
    if rank == 0:
        print(f"[{label}] {metrics}", flush=True)


def _multiview_pipeline(
    model: Cosmos3VFMTransformer, vgm: VisualGenMapping | None
) -> Cosmos3MultiviewPipeline:
    """A ``Cosmos3MultiviewPipeline`` around ``model`` without a checkpoint: the state that
    ``guided_velocity`` and ``branch_velocity`` read."""
    pipeline = object.__new__(Cosmos3MultiviewPipeline)
    # BasePipeline is an nn.Module: set up its registries before assigning the transformer.
    torch.nn.Module.__init__(pipeline)
    pipeline.pipeline_config = SimpleNamespace(torch_dtype=torch.bfloat16, visual_gen_mapping=vgm)
    pipeline.offloader = SimpleNamespace(context_if_requested=lambda name: contextlib.nullcontext())
    pipeline.transformer = model
    pipeline.num_train_timesteps = 1000
    return pipeline


def _multiview_guided_inputs(
    device: torch.device, *, with_control: bool = True
) -> Tuple[torch.Tensor, list, dict]:
    """``guided_velocity`` arguments of the :func:`_multiview_inputs` sample: the flat
    ``[control | target]`` state (``[target]`` without ``with_control``), the conditional and
    unconditional caption branches (different caption ids), and the per-call keyword arguments
    the pipeline's denoising loop passes."""
    cond = _multiview_inputs(device, SEED_COND_TEXT, with_control=with_control)
    uncond = _multiview_inputs(device, SEED_UNCOND_TEXT, with_control=with_control)
    target = cond["hidden_states"]
    state = target.float().reshape(-1)
    if with_control:
        state = torch.cat([cond["control_latents"][0].float().reshape(-1), state])
    branches = [
        (name, MultiviewTextInputs(inputs["text_ids"], inputs["text_mask"], _MV_CAPTION_LENS))
        for name, inputs in (("cond", cond), ("uncond", uncond))
    ]
    kwargs = dict(
        timestep=cond["raw_timestep"].reshape(1, 1),
        item_shape=tuple(target.shape),
        has_control=with_control,
        noisy_frame_mask=cond["noisy_frame_mask"],
        view_ids=cond["view_ids"],
        fps=cond["fps"],
    )
    # The host copies of view_ids and of the noisy-frame mask (no device sync in the forward).
    kwargs["host_view_ids"] = _MV_VIEW_IDS
    kwargs["host_noisy_frames"] = tuple(
        bool(v) for v in cond["noisy_frame_mask"].flatten().tolist()
    )
    return state, branches, kwargs


def _guided_velocity(
    pipeline: Cosmos3MultiviewPipeline, state: torch.Tensor, branches: list, kwargs: dict
) -> Tuple[torch.Tensor, dict, int]:
    """One CFG denoising call ``pipeline.guided_velocity(...)``.

    Returns the guided velocity, the velocity of every branch this process ran (by name, in
    call order) and the number of transformer calls.
    """
    ran = {}

    def branch_velocity(*args, branch, **branch_kwargs):
        velocity = Cosmos3MultiviewPipeline.branch_velocity(
            pipeline, *args, branch=branch, **branch_kwargs
        )
        ran[branch] = velocity.clone()
        return velocity

    forwards = []
    pipeline.branch_velocity = branch_velocity
    hook = pipeline.transformer.register_forward_pre_hook(lambda *_: forwards.append(None))
    try:
        with torch.inference_mode():
            out = pipeline.guided_velocity(
                state, branches=branches, guidance=_MV_GUIDANCE, step_index=0, **kwargs
            )
    finally:
        hook.remove()
        del pipeline.branch_velocity
    return out.clone(), ran, len(forwards)


def _cfg_branch(rank: int, ulysses_size: int = 1) -> str:
    """The caption branch of global rank ``rank`` under CFG-2 x Ulysses ``ulysses_size`` without
    TP: Ulysses is the innermost mesh dimension, so the CFG rank is ``rank // ulysses_size``."""
    return "cond" if rank // ulysses_size == 0 else "uncond"


def _assert_multiview_ulysses_active(model: Cosmos3VFMTransformer, ulysses_size: int) -> None:
    """Ulysses is on: the mapping has ``ulysses_size`` Ulysses ranks and every generation
    layer's attention runs sequence-parallel."""
    vgm = model.model_config.visual_gen_mapping
    assert vgm.ulysses_size == ulysses_size, f"ulysses_size {vgm.ulysses_size} != {ulysses_size}"
    assert all(layer.cross_attention._sequence_parallel for layer in model.gen_layers)


def _assert_multiview_cfg_guided_velocity(
    rank: int,
    ref_model: Cosmos3VFMTransformer,
    parallel_model: Cosmos3VFMTransformer,
    device: torch.device,
    tol: ParityTolerance,
    *,
    label: str,
    ulysses_size: int = 1,
    with_control: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """CFG-2 through ``Cosmos3MultiviewPipeline.guided_velocity`` with ``parallel_model`` (its own
    mapping) vs the same call with ``ref_model`` on one GPU, which runs both caption branches.

    Asserts that each CFG rank ran only its own branch with one transformer call, so a match
    needs the other rank's velocity from the CFG gather, and gates the guided velocities with
    ``tol``. Returns this rank's branch velocity and the reference velocity of that branch.
    """
    vgm = parallel_model.model_config.visual_gen_mapping
    assert vgm.cfg_size == 2
    state, branches, kwargs = _multiview_guided_inputs(device, with_control=with_control)

    ref_out, ref_ran, ref_forwards = _guided_velocity(
        _multiview_pipeline(ref_model, None), state, branches, kwargs
    )
    assert list(ref_ran) == ["cond", "uncond"] and ref_forwards == 2
    # The combine needs both branches: neither branch velocity alone is the guided velocity.
    assert not torch.allclose(ref_ran["cond"], ref_ran["uncond"], rtol=1e-3, atol=1e-3)

    out, ran, forwards = _guided_velocity(
        _multiview_pipeline(parallel_model, vgm), state, branches, kwargs
    )
    own = _cfg_branch(rank, ulysses_size)
    assert list(ran) == [own] and forwards == 1, f"Rank {rank}: ran {list(ran)}, {forwards} calls"
    assert parallel_model.cached_multiview_plan.num_items == (2 if with_control else 1)
    metrics = assert_feature_parity(
        out, ref_out, tol, msg=f"Rank {rank}: {label} guided velocity vs single-GPU"
    )
    if rank == 0:
        print(f"[{label} guided velocity] {metrics}", flush=True)
    return ran[own], ref_ran[own]


# =============================================================================
# Test logic (module-level so the pool can pickle it by reference)
# =============================================================================


def _logic_cosmos3_tp_vs_single_gpu(rank, world_size):
    ref_model, tp_model, _, device = _build_ref_and_parallel(tp_size=world_size)
    text_seed = _cfg_text_seed(rank, tp_size=world_size, ulysses_size=1, cfg_size=1)

    ref_out = _forward(ref_model, device, text_seed)
    tp_out = _forward(tp_model, device, text_seed)

    if rank == 0:
        diff = (tp_out.float() - ref_out.float()).abs()
        print(
            f"[tp={world_size}] max_abs_diff={diff.max().item():.6e}, "
            f"mean_abs_diff={diff.mean().item():.6e}",
            flush=True,
        )

    _assert_parity(tp_out, ref_out, msg=f"Rank {rank}: TP output differs from single-GPU reference")


def _logic_cosmos3_edge_tp_vs_single_gpu(rank, world_size):
    ref_model, tp_model, _, device = _build_ref_and_parallel(
        tp_size=world_size, pretrained_dict=_COSMOS3_EDGE_CONFIG
    )
    text_seed = _cfg_text_seed(rank, tp_size=world_size, ulysses_size=1, cfg_size=1)

    ref_out = _forward(ref_model, device, text_seed, _COSMOS3_EDGE_CONFIG)
    tp_out = _forward(tp_model, device, text_seed, _COSMOS3_EDGE_CONFIG)

    _assert_parity(
        tp_out, ref_out, msg=f"Rank {rank}: Edge TP output differs from single-GPU reference"
    )


def _logic_cosmos3_edge_ulysses_vs_single_gpu(rank, world_size):
    ref_model, ulysses_model, _, device = _build_ref_and_parallel(
        ulysses_size=world_size, pretrained_dict=_COSMOS3_EDGE_CONFIG
    )
    text_seed = _cfg_text_seed(rank, tp_size=1, ulysses_size=world_size, cfg_size=1)

    ref_out = _forward(ref_model, device, text_seed, _COSMOS3_EDGE_CONFIG)
    ulysses_out = _forward(ulysses_model, device, text_seed, _COSMOS3_EDGE_CONFIG)

    _assert_parity(
        ulysses_out,
        ref_out,
        msg=f"Rank {rank}: Edge Ulysses output differs from single-GPU reference",
    )


def _logic_cosmos3_ulysses_vs_single_gpu(rank, world_size):
    ref_model, ulysses_model, _, device = _build_ref_and_parallel(ulysses_size=world_size)
    text_seed = _cfg_text_seed(rank, tp_size=1, ulysses_size=world_size, cfg_size=1)

    ref_out = _forward(ref_model, device, text_seed)
    from tensorrt_llm._torch.visual_gen.attention.backends import parallel as parallel_attention

    original_prefix_helper = parallel_attention._run_attention_with_replicated_kv

    def fail_disabled_prefix_helper(*_args, **_kwargs):
        raise AssertionError("Uniform Ulysses text must not enter the compiler-disabled helper")

    parallel_attention._run_attention_with_replicated_kv = fail_disabled_prefix_helper
    try:
        ulysses_out = _forward(ulysses_model, device, text_seed)
    finally:
        parallel_attention._run_attention_with_replicated_kv = original_prefix_helper

    if rank == 0:
        diff = (ulysses_out.float() - ref_out.float()).abs()
        print(
            f"[ulysses={world_size}] max_abs_diff={diff.max().item():.6e}, "
            f"mean_abs_diff={diff.mean().item():.6e}",
            flush=True,
        )

    _assert_parity(
        ulysses_out,
        ref_out,
        msg=f"Rank {rank}: Ulysses output differs from single-GPU reference",
    )


def _logic_cosmos3_ulysses_unequal_text_vs_single_gpu(rank, world_size):
    """Text-tower K/V trimming under Ulysses is T1 against the unsharded forward."""
    ref_model, ulysses_model, _, device = _build_ref_and_parallel(ulysses_size=world_size)
    text_seed = _cfg_text_seed(rank, tp_size=1, ulysses_size=world_size, cfg_size=1)

    ref_out = _forward_with_unequal_text_lengths(ref_model, device, text_seed)

    captured_text_tower = {}

    def capture_text_tower(_module, inputs, output):
        captured_text_tower["text_ids_shape"] = inputs[0].shape
        captured_text_tower["text_mask_shape"] = inputs[1].shape
        captured_text_tower["cached_kv"] = output

    handle = ulysses_model.language_model.register_forward_hook(capture_text_tower)
    try:
        ulysses_out = _forward_with_unequal_text_lengths(ulysses_model, device, text_seed)
    finally:
        handle.remove()

    # The sequence-parallel cache must remain a full, trimmed text prefix on
    # every rank. Ulysses shards its heads only after the generated-token A2A.
    expected_text_shape = torch.Size((2, _TEXT_LEN))
    assert captured_text_tower["text_ids_shape"] == expected_text_shape
    assert captured_text_tower["text_mask_shape"] == expected_text_shape
    assert ulysses_model.cached_kv[0][0].shape[1] == _TEXT_LEN
    assert ulysses_model.cached_kv is captured_text_tower["cached_kv"]
    assert ulysses_model.cached_real_text_lens.device.type == "cpu"
    torch.testing.assert_close(
        ulysses_model.cached_real_text_lens,
        torch.tensor([2, _TEXT_LEN], dtype=torch.int32),
    )
    ulysses_out_float = ulysses_out.float()
    ref_out_float = ref_out.float()
    error = ulysses_out_float - ref_out_float
    diff = error.abs()
    ref_norm = torch.linalg.vector_norm(ref_out_float)
    assert ref_norm > 0, "Reference output must have nonzero norm"
    relative_l2 = torch.linalg.vector_norm(error) / ref_norm
    cosine = torch.nn.functional.cosine_similarity(
        ulysses_out_float.flatten(), ref_out_float.flatten(), dim=0
    )
    if rank == 0:
        print(
            f"[ulysses={world_size},text_lens=2/{_TEXT_LEN}] "
            f"max_abs_diff={diff.max().item():.6e}, "
            f"mean_abs_diff={diff.mean().item():.6e}, "
            f"relative_l2={relative_l2.item():.6e}, "
            f"cosine={cosine.item():.6e}",
            flush=True,
        )

    assert relative_l2 <= 1e-2
    assert cosine >= 0.9999

    _assert_parity(
        ulysses_out,
        ref_out,
        msg=f"Rank {rank}: unequal-length Ulysses output differs from single-GPU reference",
    )
    torch.testing.assert_close(
        ulysses_out_float,
        ref_out_float,
        rtol=1e-4,
        atol=1e-5,
        msg=f"Rank {rank}: unequal-length Ulysses regression exceeded tight tolerance",
    )


def _logic_cosmos3_ulysses_audio_vs_single_gpu(rank, world_size):
    ref_model, ulysses_model, _, device = _build_ref_and_parallel(
        ulysses_size=world_size, pretrained_dict=_COSMOS3_AUDIO_CONFIG
    )
    text_seed = _cfg_text_seed(rank, tp_size=1, ulysses_size=world_size, cfg_size=1)

    ref_video, ref_audio = _forward_with_audio(ref_model, device, text_seed)
    ulysses_video, ulysses_audio = _forward_with_audio(ulysses_model, device, text_seed)

    if rank == 0:
        vdiff = (ulysses_video.float() - ref_video.float()).abs()
        adiff = (ulysses_audio.float() - ref_audio.float()).abs()
        print(
            f"[ulysses={world_size}+audio] "
            f"video max_abs_diff={vdiff.max().item():.6e}, "
            f"audio max_abs_diff={adiff.max().item():.6e}",
            flush=True,
        )

    _assert_parity(
        ulysses_video,
        ref_video,
        msg=f"Rank {rank}: Ulysses+audio VIDEO differs from single-GPU reference",
    )
    _assert_parity(
        ulysses_audio,
        ref_audio,
        msg=f"Rank {rank}: Ulysses+audio AUDIO differs from single-GPU reference",
    )


def _logic_cosmos3_ulysses_action_vs_single_gpu(rank, world_size):
    ref_model, ulysses_model, _, device = _build_ref_and_parallel(
        ulysses_size=world_size, pretrained_dict=_COSMOS3_ACTION_CONFIG
    )
    text_seed = _cfg_text_seed(rank, tp_size=1, ulysses_size=world_size, cfg_size=1)

    ref_video, ref_action = _forward_with_action(ref_model, device, text_seed)
    ulysses_video, ulysses_action = _forward_with_action(ulysses_model, device, text_seed)

    if rank == 0:
        vdiff = (ulysses_video.float() - ref_video.float()).abs()
        adiff = (ulysses_action.float() - ref_action.float()).abs()
        print(
            f"[ulysses={world_size}+action] "
            f"video max_abs_diff={vdiff.max().item():.6e}, "
            f"action max_abs_diff={adiff.max().item():.6e}",
            flush=True,
        )

    _assert_parity(
        ulysses_video,
        ref_video,
        msg=f"Rank {rank}: Ulysses+action VIDEO differs from single-GPU reference",
    )
    _assert_parity(
        ulysses_action,
        ref_action,
        msg=f"Rank {rank}: Ulysses+action ACTION differs from single-GPU reference",
    )


def _logic_cosmos3_tp_ulysses_vs_single_gpu(rank, world_size):
    tp_size = 2
    ulysses_size = 2
    ref_model, combined_model, _, device = _build_ref_and_parallel(
        tp_size=tp_size, ulysses_size=ulysses_size
    )
    text_seed = _cfg_text_seed(rank, tp_size=tp_size, ulysses_size=ulysses_size, cfg_size=1)

    ref_out = _forward(ref_model, device, text_seed)
    combined_out = _forward(combined_model, device, text_seed)

    if rank == 0:
        diff = (combined_out.float() - ref_out.float()).abs()
        print(
            f"[tp={tp_size},ulysses={ulysses_size}] max_abs_diff={diff.max().item():.6e}, "
            f"mean_abs_diff={diff.mean().item():.6e}",
            flush=True,
        )

    _assert_parity(
        combined_out,
        ref_out,
        msg=f"Rank {rank}: TP+Ulysses output differs from single-GPU reference",
    )


def _logic_cosmos3_cfg_ulysses_vs_single_gpu(rank, world_size):
    cfg_size = 2
    ulysses_size = 2
    ref_model, parallel_model, _, device = _build_ref_and_parallel(
        cfg_size=cfg_size, ulysses_size=ulysses_size
    )
    text_seed = _cfg_text_seed(rank, tp_size=1, ulysses_size=ulysses_size, cfg_size=cfg_size)

    ref_out = _forward(ref_model, device, text_seed)
    parallel_out = _forward(parallel_model, device, text_seed)

    cfg_rank = rank // ulysses_size
    if rank == 0:
        diff = (parallel_out.float() - ref_out.float()).abs()
        print(
            f"[cfg={cfg_size},ulysses={ulysses_size},stream={cfg_rank}] "
            f"max_abs_diff={diff.max().item():.6e}, "
            f"mean_abs_diff={diff.mean().item():.6e}",
            flush=True,
        )

    _assert_parity(
        parallel_out,
        ref_out,
        msg=f"Rank {rank}: CFG+Ulysses output differs from single-GPU reference",
    )


# Cosmos3-Nano-Sim-Auto: the multiview transformer with the causal config block in place of the
# multiview block. 10 latent frames per camera = chunks [0], [1-3], [4-6], [7-9]: the last chunk
# reads a memory where chunk [4-6] has replaced chunk [1-3].
_COSMOS3_SIM_AUTO_CONFIG = {
    **{key: value for key, value in _COSMOS3_MULTIVIEW_CONFIG.items() if key != "multiview"},
    SIM_AUTO_CONFIG_KEY: sim_auto_block(),
}
_SIM_AUTO_FRAMES_PER_VIEW = 10


def _sim_auto_rollout(
    model: Cosmos3VFMTransformer, device: torch.device, *, cuda_graph_runner=None
) -> Tuple[torch.Tensor, list]:
    """``Cosmos3SimAutoPipeline._rollout`` of a three-camera sample on ``model``: the final
    latent and the velocity of every forward, in call order. With ``cuda_graph_runner`` (whose
    wrapper is ``model.forward``) the rollout keeps its memory buffers, as the pipeline does
    with CUDA graphs."""
    pipeline = object.__new__(Cosmos3SimAutoPipeline)
    # BasePipeline is an nn.Module: set up its registries before assigning the transformer.
    torch.nn.Module.__init__(pipeline)
    pipeline.pipeline_config = SimpleNamespace(torch_dtype=torch.bfloat16)
    pipeline._device = device
    pipeline.offloader = SimpleNamespace(context_if_requested=lambda name: contextlib.nullcontext())
    pipeline.transformer = model
    pipeline._cuda_graph_runners = {}
    if cuda_graph_runner is not None:
        pipeline._cuda_graph_runners["transformer"] = cuda_graph_runner
    velocities = []

    def chunk_velocity(*args, **kwargs):
        velocity = Cosmos3SimAutoPipeline._chunk_velocity(pipeline, *args, **kwargs)
        velocities.append(velocity.clone())
        return velocity

    pipeline._chunk_velocity = chunk_velocity
    num_views, frames = len(_MV_VIEW_IDS), _SIM_AUTO_FRAMES_PER_VIEW
    torch.manual_seed(SEED_INPUT)
    control = torch.randn(1, 48, num_views * frames, 2, 2, device=device)
    target = torch.randn_like(control)  # the rollout reads frame 0 of every camera only
    torch.manual_seed(SEED_COND_TEXT)
    text_ids = torch.randint(1, 64, (num_views, max(_MV_CAPTION_LENS)), device=device)
    text_mask = torch.zeros_like(text_ids)
    for row, length in enumerate(_MV_CAPTION_LENS):
        text_mask[row, :length] = 1
    model.reset_cache()
    with torch.inference_mode():
        latent = pipeline._rollout(
            SimpleNamespace(seed=SEED_INPUT, fps=30.0),
            control,
            target,
            MultiviewTextInputs(text_ids, text_mask, _MV_CAPTION_LENS),
            view_ids=torch.tensor(_MV_VIEW_IDS, device=device),
            num_views=num_views,
            frames_per_view=frames,
            latent_hw=(2, 2),
        )
    model.reset_cache()
    return latent, velocities


def _logic_cosmos3_sim_auto_ulysses_vs_single_gpu(rank: int, world_size: int) -> None:
    ref_model, parallel_model, device = _build_multiview_ref_and_parallel(
        ulysses_size=world_size, pretrained_dict=_COSMOS3_SIM_AUTO_CONFIG
    )
    assert parallel_model.sim_auto is not None
    _assert_multiview_ulysses_active(parallel_model, world_size)
    caches = []

    def recording(begin_rolling):
        def begin(*args, **kwargs):
            caches.append(begin_rolling(*args, **kwargs))
            return caches[-1]

        return begin

    ref_model.begin_rolling = recording(ref_model.begin_rolling)
    parallel_model.begin_rolling = recording(parallel_model.begin_rolling)
    ref_latent, ref_velocities = _sim_auto_rollout(ref_model, device)
    latent, velocities = _sim_auto_rollout(parallel_model, device)
    del ref_model.begin_rolling, parallel_model.begin_rolling
    # Each rank's memory holds only its block of key/value heads.
    ref_cache, cache = caches
    kv_heads = ref_model.num_kv_heads
    for (ref_k, ref_v), (k, v) in zip(ref_cache.layers, cache.layers):
        assert ref_k.shape[2] == ref_v.shape[2] == kv_heads
        assert k.shape[2] == v.shape[2] == kv_heads // world_size
        assert k.shape[:2] == ref_k.shape[:2] and k.shape[3] == ref_k.shape[3]
    # 4 chunks: a refresh, then three times 4 steps and (except after the last) a refresh.
    assert len(velocities) == len(ref_velocities) == 15

    # Negative control: without the memory write, every chunk after the first must lose parity,
    # so the tolerance can tell a missing or misplaced memory write from bf16 noise.
    ulysses_attention = Cosmos3CrossAttention._multiview_ulysses_attention

    def without_memory(self, *args):
        return ulysses_attention(self, *args[:6])

    Cosmos3CrossAttention._multiview_ulysses_attention = without_memory
    try:
        wrong_latent, _ = _sim_auto_rollout(parallel_model, device)
    finally:
        Cosmos3CrossAttention._multiview_ulysses_attention = ulysses_attention

    if rank == 0:
        diff = (latent - ref_latent).abs()
        wrong_diff = (wrong_latent - ref_latent).abs()
        print(
            f"[sim-auto ulysses={world_size}] latent max_abs_diff={diff.max().item():.6e}, "
            f"mean_abs_diff={diff.mean().item():.6e}, "
            f"without_memory_max_abs_diff={wrong_diff.max().item():.6e}",
            flush=True,
        )
    for index, (velocity, ref_velocity) in enumerate(zip(velocities, ref_velocities)):
        _assert_multiview_ulysses_parity(
            rank, velocity, ref_velocity, label=f"sim-auto forward {index}"
        )
    _assert_multiview_ulysses_parity(rank, latent, ref_latent, label="sim-auto latent")
    with pytest.raises(AssertionError):
        _assert_multiview_ulysses_parity(
            rank, wrong_latent, ref_latent, label="sim-auto latent without memory"
        )


def _logic_cosmos3_sim_auto_cuda_graph_ulysses_vs_eager(rank: int, world_size: int) -> None:
    """The Ulysses causal rollout with the Sim-Auto CUDA-graph runner (all-to-all and memory
    writes inside the graphs) vs the same model eager, at the same world size: one rollout
    that captures, then one that only replays."""
    from tensorrt_llm._torch.visual_gen.cuda_graph_runner import CUDAGraphRunnerConfig
    from tensorrt_llm._torch.visual_gen.models.cosmos3.multiview_cuda_graph import (
        Cosmos3MultiviewCUDAGraphRunner,
    )

    _, model, device = _build_multiview_ref_and_parallel(
        ulysses_size=world_size, pretrained_dict=_COSMOS3_SIM_AUTO_CONFIG
    )
    _assert_multiview_ulysses_active(model, world_size)
    eager_latent, eager_velocities = _sim_auto_rollout(model, device)
    runner = Cosmos3MultiviewCUDAGraphRunner(
        CUDAGraphRunnerConfig(use_cuda_graph=True),
        transformer=model,
        max_graphs=Cosmos3SimAutoPipeline.MAX_CUDA_GRAPHS,
    )
    model.register_cuda_graph_extra_key_fns(runner)
    model.forward = runner.wrap(model.forward)
    try:
        for call in ("capture", "replay"):
            latent, velocities = _sim_auto_rollout(model, device, cuda_graph_runner=runner)
            # Chunk 0, the denoising and memory-write forwards of chunks [1-3] and [4-6]; chunk
            # [7-9] denoises on the graph of chunk [4-6].
            assert len(runner.graphs) == 5, f"Rank {rank}: {call} ran {len(runner.graphs)} graphs"
            assert len(velocities) == len(eager_velocities) == 15
            for index, (velocity, expected) in enumerate(zip(velocities, eager_velocities)):
                assert_feature_parity(
                    velocity, expected, STRICT, msg=f"Rank {rank}: {call} forward {index}"
                )
            metrics = assert_feature_parity(
                latent, eager_latent, STRICT, msg=f"Rank {rank}: {call} rollout latent"
            )
            if rank == 0:
                bitwise = torch.equal(latent, eager_latent) and all(
                    torch.equal(v, e) for v, e in zip(velocities, eager_velocities)
                )
                print(
                    f"[sim-auto cuda graph {call} ulysses={world_size}] {metrics} "
                    f"bitwise={bitwise}",
                    flush=True,
                )
    finally:
        runner.clear()
        del model.forward


def _logic_cosmos3_multiview_ulysses_vs_single_gpu(rank: int, world_size: int) -> None:
    ref_model, parallel_model, device = _build_multiview_ref_and_parallel(ulysses_size=world_size)
    ref_out = _multiview_forward(ref_model, device, SEED_COND_TEXT)
    parallel_out = _multiview_forward(parallel_model, device, SEED_COND_TEXT)

    # Negative control: the caption K/V head slice of the next rank must break parity, so
    # the tolerance can tell a wrong rank -> caption head block wiring from bf16 noise.
    local_heads = transformer_cosmos3.multiview_attention_local_heads

    def next_rank_heads(*args, rank, world_size, **kwargs):
        return local_heads(*args, rank=(rank + 1) % world_size, world_size=world_size, **kwargs)

    transformer_cosmos3.multiview_attention_local_heads = next_rank_heads
    try:
        wrong_out = _multiview_forward(parallel_model, device, SEED_COND_TEXT)
    finally:
        transformer_cosmos3.multiview_attention_local_heads = local_heads

    diff = (parallel_out.float() - ref_out.float()).abs()
    wrong_diff = (wrong_out.float() - ref_out.float()).abs()
    if rank == 0:
        print(
            f"[multiview ulysses={world_size}] max_abs_diff={diff.max().item():.6e}, "
            f"mean_abs_diff={diff.mean().item():.6e}, "
            f"wrong_caption_heads_max_abs_diff={wrong_diff.max().item():.6e}",
            flush=True,
        )
    _assert_parity(
        parallel_out,
        ref_out,
        msg=f"Rank {rank}: multiview Ulysses output differs from single-GPU reference",
    )
    _assert_multiview_ulysses_parity(
        rank, parallel_out, ref_out, label=f"multiview ulysses={world_size}"
    )
    # A non-finite wrong output would also fail allclose; the control needs a finite one.
    assert torch.isfinite(wrong_out).all(), f"Rank {rank}: wrong-head output is not finite"
    assert not torch.allclose(wrong_out.float(), ref_out.float(), rtol=RTOL, atol=ATOL), (
        f"Rank {rank}: the parity tolerance does not detect a wrong caption head slice "
        f"(max_abs_diff {wrong_diff.max().item():.6e})"
    )


def _logic_cosmos3_multiview_no_control_ulysses_vs_single_gpu(rank: int, world_size: int) -> None:
    ref_model, parallel_model, device = _build_multiview_ref_and_parallel(ulysses_size=world_size)
    _assert_multiview_ulysses_active(parallel_model, world_size)
    ref_out = _multiview_forward(ref_model, device, SEED_COND_TEXT, with_control=False)
    parallel_out = _multiview_forward(parallel_model, device, SEED_COND_TEXT, with_control=False)
    if rank == 0:
        diff = (parallel_out.float() - ref_out.float()).abs()
        print(
            f"[multiview no control ulysses={world_size}] "
            f"max_abs_diff={diff.max().item():.6e}, mean_abs_diff={diff.mean().item():.6e}",
            flush=True,
        )
    _assert_parity(
        parallel_out,
        ref_out,
        msg=f"Rank {rank}: multiview Ulysses output without control differs from single-GPU",
    )
    _assert_multiview_ulysses_parity(
        rank, parallel_out, ref_out, label=f"multiview no control ulysses={world_size}"
    )


def _logic_cosmos3_multiview_no_control_cfg_ulysses_vs_single_gpu(
    rank: int, world_size: int
) -> None:
    """CFG-2 x Ulysses without control: the transformer forward of this rank's caption branch,
    then the CFG-2 ``guided_velocity`` (Ulysses inside each CFG group) vs one GPU."""
    cfg_size = 2
    ulysses_size = world_size // cfg_size
    ref_model, parallel_model, device = _build_multiview_ref_and_parallel(
        cfg_size=cfg_size, ulysses_size=ulysses_size
    )
    _assert_multiview_ulysses_active(parallel_model, ulysses_size)
    text_seed = _cfg_text_seed(rank, tp_size=1, ulysses_size=ulysses_size, cfg_size=cfg_size)
    ref_out = _multiview_forward(ref_model, device, text_seed, with_control=False)
    parallel_out = _multiview_forward(parallel_model, device, text_seed, with_control=False)
    _assert_parity(
        parallel_out,
        ref_out,
        msg=f"Rank {rank}: multiview CFG+Ulysses output without control differs from single-GPU",
    )
    label = f"multiview no control cfg={cfg_size} ulysses={ulysses_size}"
    _assert_multiview_ulysses_parity(rank, parallel_out, ref_out, label=label)
    _assert_multiview_cfg_guided_velocity(
        rank,
        ref_model,
        parallel_model,
        device,
        RELAXED,
        label=label,
        ulysses_size=ulysses_size,
        with_control=False,
    )


def _logic_cosmos3_multiview_cfg_guided_velocity(rank: int, world_size: int) -> None:
    """``guided_velocity`` over a real CFG group: CFG rank 0 runs ``cond``, rank 1 ``uncond``."""
    assert world_size == 2
    device = torch.device(f"cuda:{rank % torch.cuda.device_count()}")
    guidance = 6.0
    numel = 4099

    def velocity(branch: str) -> torch.Tensor:
        # Clearly different branches: an inverted combine or rank mapping cannot match.
        gen = torch.Generator(device="cpu").manual_seed(11 if branch == "cond" else 22)
        v = torch.randn(numel, generator=gen)
        return (v if branch == "cond" else 3.0 * v + 5.0).to(device)

    calls = []

    def branch_velocity(state, timestep, text, *, branch, step_index, **kwargs):
        calls.append((branch, text, step_index, kwargs))
        return velocity(branch)

    pipeline = object.__new__(Cosmos3MultiviewPipeline)
    pipeline.branch_velocity = branch_velocity
    branches = [("cond", "cond-captions"), ("uncond", "uncond-captions")]

    def guided(vgm):
        pipeline.pipeline_config = SimpleNamespace(visual_gen_mapping=vgm)
        calls.clear()
        out = pipeline.guided_velocity(
            torch.zeros(numel, device=device),
            torch.tensor([[500.0]], device=device),
            branches,
            guidance=guidance,
            step_index=3,
            item_shape=(1, 2, 3),
        )
        return out, list(calls)

    single, single_calls = guided(None)
    assert [call[0] for call in single_calls] == ["cond", "uncond"]

    vgm = VisualGenMapping(world_size=world_size, rank=rank, cfg_size=2)
    out, parallel_calls = guided(vgm)
    # The rank -> branch convention of the base CFG gather (index 0 = conditional), checked
    # against the global rank so that a wrong mapping cannot agree with itself.
    name = "cond" if rank == 0 else "uncond"
    assert len(parallel_calls) == 1, f"Rank {rank}: {parallel_calls}"
    assert parallel_calls[0][:3] == (name, f"{name}-captions", 3), f"Rank {rank}"
    assert parallel_calls[0][3] == {"item_shape": (1, 2, 3)}
    cond, uncond = velocity("cond"), velocity("uncond")
    assert torch.equal(out, uncond + guidance * (cond - uncond)), f"Rank {rank}: wrong CFG combine"
    assert torch.equal(out, single), f"Rank {rank}: CFG-parallel differs from the single process"


def _logic_cosmos3_multiview_cfg_ulysses_vs_single_gpu(rank: int, world_size: int) -> None:
    """CFG-2 x Ulysses on the transfer sample: the transformer forward of this rank's caption
    branch, then the CFG-2 ``guided_velocity`` (Ulysses inside each CFG group) vs one GPU."""
    cfg_size = 2
    ulysses_size = world_size // cfg_size
    ref_model, parallel_model, device = _build_multiview_ref_and_parallel(
        cfg_size=cfg_size, ulysses_size=ulysses_size
    )
    _assert_multiview_ulysses_active(parallel_model, ulysses_size)
    text_seed = _cfg_text_seed(rank, tp_size=1, ulysses_size=ulysses_size, cfg_size=cfg_size)
    ref_out = _multiview_forward(ref_model, device, text_seed)
    parallel_out = _multiview_forward(parallel_model, device, text_seed)
    _assert_parity(
        parallel_out,
        ref_out,
        msg=f"Rank {rank}: multiview CFG+Ulysses output differs from single-GPU reference",
    )
    label = f"multiview cfg={cfg_size} ulysses={ulysses_size}"
    _assert_multiview_ulysses_parity(rank, parallel_out, ref_out, label=label)
    _assert_multiview_cfg_guided_velocity(
        rank, ref_model, parallel_model, device, RELAXED, label=label, ulysses_size=ulysses_size
    )


def _logic_cosmos3_multiview_cfg_vs_single_gpu(rank: int, world_size: int) -> None:
    """CFG-2 through ``Cosmos3MultiviewPipeline.guided_velocity`` on VANILLA (three-camera
    transfer sample, control + target) vs the same call on one GPU, which runs both caption
    branches itself."""
    ref_model, parallel_model, device = _build_multiview_ref_and_parallel(cfg_size=world_size)
    vgm = parallel_model.model_config.visual_gen_mapping
    assert (vgm.cfg_size, vgm.seq_size) == (2, 1)
    _assert_multiview_cfg_guided_velocity(
        rank, ref_model, parallel_model, device, STRICT, label=f"multiview cfg={world_size}"
    )


def _assert_multiview_attention_on_fa4(model: Cosmos3VFMTransformer) -> None:
    """The decomposed multiview passes run on FA4, not on the ATen default."""
    for layer in model.gen_layers:
        assert layer.cross_attention.attn_backend == "FA4"
        assert layer.cross_attention._multiview_attend is not transformer_cosmos3.attention_with_lse


def _logic_cosmos3_multiview_fa4_cfg_vs_single_gpu(rank, world_size):
    """CFG-2 through ``Cosmos3MultiviewPipeline.guided_velocity`` on FA4 vs the same call on one
    GPU with FA4. Every CFG rank runs its branch's whole sample on the same kernels and shapes
    as the single-GPU FA4 model, so its branch velocity is bitwise equal."""
    ref_model, parallel_model, device = _build_multiview_ref_and_parallel(
        cfg_size=world_size, backend="FA4", pretrained_dict=_COSMOS3_MULTIVIEW_FA4_CONFIG
    )
    vgm = parallel_model.model_config.visual_gen_mapping
    assert (vgm.cfg_size, vgm.seq_size) == (2, 1)
    _assert_multiview_attention_on_fa4(parallel_model)
    text_seed = _cfg_text_seed(rank, tp_size=1, ulysses_size=1, cfg_size=world_size)
    ref_out = _multiview_forward(ref_model, device, text_seed)
    parallel_out = _multiview_forward(parallel_model, device, text_seed)
    diff = (parallel_out.float() - ref_out.float()).abs()
    if rank == 0:
        print(f"[multiview fa4 cfg={world_size}] max_abs_diff={diff.max().item():.6e}", flush=True)
    assert torch.equal(parallel_out, ref_out), (
        f"Rank {rank}: multiview FA4 CFG output is not bitwise equal to single-GPU FA4 "
        f"(max_abs_diff {diff.max().item():.6e})"
    )
    branch_out, ref_branch_out = _assert_multiview_cfg_guided_velocity(
        rank, ref_model, parallel_model, device, STRICT, label=f"multiview fa4 cfg={world_size}"
    )
    assert torch.equal(branch_out, ref_branch_out), (
        f"Rank {rank}: the FA4 branch velocity under CFG-2 is not bitwise equal to single-GPU FA4"
    )


def _logic_cosmos3_multiview_fa4_ulysses_vs_single_gpu(rank, world_size):
    """Ulysses on FA4 vs single-GPU FA4: the sequence-sharded projections and the per-rank FA4
    calls over fewer heads change kernel shapes, so parity is within the bf16 tolerance."""
    ref_model, parallel_model, device = _build_multiview_ref_and_parallel(
        ulysses_size=world_size, backend="FA4", pretrained_dict=_COSMOS3_MULTIVIEW_FA4_CONFIG
    )
    _assert_multiview_attention_on_fa4(parallel_model)
    _assert_multiview_ulysses_active(parallel_model, world_size)
    ref_out = _multiview_forward(ref_model, device, SEED_COND_TEXT)
    parallel_out = _multiview_forward(parallel_model, device, SEED_COND_TEXT)
    if rank == 0:
        diff = (parallel_out.float() - ref_out.float()).abs()
        print(
            f"[multiview fa4 ulysses={world_size}] max_abs_diff={diff.max().item():.6e}, "
            f"mean_abs_diff={diff.mean().item():.6e}",
            flush=True,
        )
    _assert_parity(
        parallel_out,
        ref_out,
        msg=f"Rank {rank}: multiview FA4 Ulysses output differs from single-GPU FA4",
    )
    _assert_multiview_ulysses_parity(
        rank, parallel_out, ref_out, label=f"multiview fa4 ulysses={world_size}"
    )


def _logic_cosmos3_multiview_cuda_graph_ulysses_vs_eager(rank, world_size):
    """The Ulysses multiview forward under ``Cosmos3MultiviewCUDAGraphRunner`` (the all-to-all is
    inside the graph) vs the same model eager, at the same world size: capture on one noisy
    latent, then replay on another of the same shape (same graph key)."""
    from tensorrt_llm._torch.visual_gen.cuda_graph_runner import CUDAGraphRunnerConfig
    from tensorrt_llm._torch.visual_gen.models.cosmos3.multiview_cuda_graph import (
        Cosmos3MultiviewCUDAGraphRunner,
    )

    _, model, device = _build_multiview_ref_and_parallel(ulysses_size=world_size)
    vgm = model.model_config.visual_gen_mapping
    assert (vgm.cfg_size, vgm.ulysses_size) == (1, world_size)
    assert all(layer.cross_attention._sequence_parallel for layer in model.gen_layers)
    inputs = _multiview_inputs(device, SEED_COND_TEXT)
    # One control tensor, as the pipeline passes it: the runner refreshes tensor arguments.
    inputs["control_latents"] = inputs["control_latents"][0]
    # Same seed on every rank: the Ulysses ranks share the sample.
    torch.manual_seed(SEED_INPUT + 1)
    replay_inputs = dict(inputs, hidden_states=torch.randn_like(inputs["hidden_states"]))

    def run(forward, call_inputs):
        model.reset_cache()
        with torch.inference_mode():
            return forward(**call_inputs).video.clone()

    eager = run(model.forward, inputs)
    assert model.cached_multiview_plan.num_items == 2, "the decomposed multiview path did not run"
    eager_replay = run(model.forward, replay_inputs)
    # A replay that returned the capture's stale output would fail the gate.
    with pytest.raises(AssertionError):
        assert_feature_parity(eager, eager_replay, STRICT, msg="eager on the two latents")
    runner = Cosmos3MultiviewCUDAGraphRunner(
        CUDAGraphRunnerConfig(use_cuda_graph=True), transformer=model
    )
    model.register_cuda_graph_extra_key_fns(runner)
    python_forwards = []

    def counted_forward(*args, **kwargs):
        python_forwards.append(None)
        return model.forward(*args, **kwargs)

    graphed = runner.wrap(counted_forward)
    for call, call_inputs, expected in (
        ("capture", inputs, eager),
        ("replay", replay_inputs, eager_replay),
    ):
        forwards_before = len(python_forwards)
        out = run(graphed, call_inputs)
        assert len(runner.graphs) == 1, f"Rank {rank}: {call} ran {len(runner.graphs)} graphs"
        # The capture runs the Python forward (warmup and capture); the replay runs none.
        ran_python = len(python_forwards) > forwards_before
        assert ran_python == (call == "capture"), f"Rank {rank}: {call} ran_python={ran_python}"
        metrics = assert_feature_parity(
            out, expected, STRICT, msg=f"Rank {rank}: multiview Ulysses CUDA graph {call} vs eager"
        )
        if rank == 0:
            print(f"[multiview cuda graph {call} ulysses={world_size}] {metrics}", flush=True)


def _logic_cosmos3_fp8_tp_vs_single_gpu(rank, world_size):
    ref_model, tp_model, _, device = _build_fp8_ref_and_parallel(tp_size=world_size)
    text_seed = _cfg_text_seed(rank, tp_size=world_size, ulysses_size=1, cfg_size=1)

    ref_out = _forward(ref_model, device, text_seed)
    tp_out = _forward(tp_model, device, text_seed)

    if rank == 0:
        diff = (tp_out.float() - ref_out.float()).abs()
        print(
            f"[fp8,tp={world_size}] max_abs_diff={diff.max().item():.6e}, "
            f"mean_abs_diff={diff.mean().item():.6e}",
            flush=True,
        )

    _assert_parity(
        tp_out, ref_out, msg=f"Rank {rank}: FP8 TP output differs from single-GPU FP8 reference"
    )


def _logic_cosmos3_fp8_ulysses_vs_single_gpu(rank, world_size):
    ref_model, ulysses_model, _, device = _build_fp8_ref_and_parallel(ulysses_size=world_size)
    text_seed = _cfg_text_seed(rank, tp_size=1, ulysses_size=world_size, cfg_size=1)

    ref_out = _forward(ref_model, device, text_seed)
    ulysses_out = _forward(ulysses_model, device, text_seed)

    if rank == 0:
        diff = (ulysses_out.float() - ref_out.float()).abs()
        print(
            f"[fp8,ulysses={world_size}] max_abs_diff={diff.max().item():.6e}, "
            f"mean_abs_diff={diff.mean().item():.6e}",
            flush=True,
        )

    _assert_parity(
        ulysses_out,
        ref_out,
        msg=f"Rank {rank}: FP8 Ulysses output differs from single-GPU FP8 reference",
    )


def _logic_cosmos3_fp8_ulysses_unequal_text_vs_single_gpu(rank, world_size):
    """The replicated-K/V sequence-parallel cross-attention path under SEPARATE_QKV."""
    ref_model, ulysses_model, _, device = _build_fp8_ref_and_parallel(ulysses_size=world_size)
    text_seed = _cfg_text_seed(rank, tp_size=1, ulysses_size=world_size, cfg_size=1)

    ref_out = _forward_with_unequal_text_lengths(ref_model, device, text_seed)
    ulysses_out = _forward_with_unequal_text_lengths(ulysses_model, device, text_seed)

    assert ulysses_model.cached_kv[0][0].shape[1] == _TEXT_LEN
    torch.testing.assert_close(
        ulysses_model.cached_real_text_lens,
        torch.tensor([2, _TEXT_LEN], dtype=torch.int32),
    )

    if rank == 0:
        diff = (ulysses_out.float() - ref_out.float()).abs()
        print(
            f"[fp8,ulysses={world_size},text_lens=2/{_TEXT_LEN}] "
            f"max_abs_diff={diff.max().item():.6e}, "
            f"mean_abs_diff={diff.mean().item():.6e}",
            flush=True,
        )

    _assert_parity(
        ulysses_out,
        ref_out,
        msg=f"Rank {rank}: FP8 unequal-length Ulysses output differs from FP8 reference",
    )


def _logic_cosmos3_fp8_cfg_vs_single_gpu(rank, world_size):
    ref_model, parallel_model, _, device = _build_fp8_ref_and_parallel(cfg_size=world_size)
    text_seed = _cfg_text_seed(rank, tp_size=1, ulysses_size=1, cfg_size=world_size)

    ref_out = _forward(ref_model, device, text_seed)
    parallel_out = _forward(parallel_model, device, text_seed)

    _assert_parity(
        parallel_out,
        ref_out,
        msg=f"Rank {rank}: FP8 CFG output differs from single-GPU FP8 reference",
    )


def _logic_cosmos3_fp8_tp_ulysses_vs_single_gpu(rank, world_size):
    tp_size = 2
    ulysses_size = 2
    ref_model, combined_model, _, device = _build_fp8_ref_and_parallel(
        tp_size=tp_size, ulysses_size=ulysses_size
    )
    text_seed = _cfg_text_seed(rank, tp_size=tp_size, ulysses_size=ulysses_size, cfg_size=1)

    ref_out = _forward(ref_model, device, text_seed)
    combined_out = _forward(combined_model, device, text_seed)

    if rank == 0:
        diff = (combined_out.float() - ref_out.float()).abs()
        print(
            f"[fp8,tp={tp_size},ulysses={ulysses_size}] max_abs_diff={diff.max().item():.6e}, "
            f"mean_abs_diff={diff.mean().item():.6e}",
            flush=True,
        )

    _assert_parity(
        combined_out,
        ref_out,
        msg=f"Rank {rank}: FP8 TP+Ulysses output differs from single-GPU FP8 reference",
    )


def _logic_cosmos3_fp8_attn2d_rejected(rank, world_size):
    config = _make_model_config(
        _COSMOS3_TEST_CONFIG,
        attn2d_row_size=world_size,
        quant_config=QuantConfig(quant_algo=QuantAlgo.FP8),
    )
    with pytest.raises(NotImplementedError, match="context parallelism"):
        Cosmos3VFMTransformer(config)


def _logic_cosmos3_attn2d_vs_single_gpu(rank, world_size):
    # 2x1 attn2d mesh (Q gathered across rows, K/V kept local). FA4 backend since
    # Attention2DAttention requires an LSE-capable inner backend.
    try:
        ref_model, attn2d_model, _, device = _build_ref_and_parallel(
            attn2d_row_size=2,
            attn2d_col_size=1,
            backend="FA4",
            pretrained_dict=_COSMOS3_FA4_CONFIG,
        )
    except ImportError:
        pytest.skip("FA4 / flash_attn_combine JIT kernels not available")

    text_seed = _cfg_text_seed(rank, tp_size=1, ulysses_size=1, cfg_size=1)

    ref_out = _forward(ref_model, device, text_seed)
    attn2d_out = _forward(attn2d_model, device, text_seed)

    if rank == 0:
        diff = (attn2d_out.float() - ref_out.float()).abs()
        print(
            f"[attn2d=2x1] max_abs_diff={diff.max().item():.6e}, "
            f"mean_abs_diff={diff.mean().item():.6e}",
            flush=True,
        )

    _assert_parity(
        attn2d_out,
        ref_out,
        msg=f"Rank {rank}: Attention2D (2x1) output differs from single-GPU reference",
    )


def _logic_cosmos3_attn2d_unequal_text_vs_single_gpu(rank, world_size):
    """A real 1x2 mesh partitions unequal text prefixes across columns."""
    try:
        ref_model, attn2d_model, _, device = _build_ref_and_parallel(
            attn2d_row_size=1,
            attn2d_col_size=2,
            backend="FA4",
            pretrained_dict=_COSMOS3_FA4_CONFIG,
        )
    except ImportError:
        pytest.skip("FA4 / flash_attn_combine JIT kernels not available")

    text_seed = _cfg_text_seed(rank, tp_size=1, ulysses_size=1, cfg_size=1)
    ref_out = _forward_with_unequal_text_lengths(ref_model, device, text_seed)
    attn2d_out = _forward_with_unequal_text_lengths(attn2d_model, device, text_seed)

    _assert_parity(
        attn2d_out,
        ref_out,
        msg=f"Rank {rank}: Attention2D (1x2) unequal text differs from single-GPU reference",
    )


def _logic_cosmos3_attn2d_ulysses_vs_single_gpu(rank, world_size):
    # 2x1 attn2d mesh composed with Ulysses=2 (seq_size = attn2d * ulysses = 4).
    attn2d_row_size = 2
    ulysses_size = 2
    try:
        ref_model, parallel_model, _, device = _build_ref_and_parallel(
            ulysses_size=ulysses_size,
            attn2d_row_size=attn2d_row_size,
            attn2d_col_size=1,
            backend="FA4",
            pretrained_dict=_COSMOS3_FA4_CONFIG,
        )
    except ImportError:
        pytest.skip("FA4 / flash_attn_combine JIT kernels not available")

    text_seed = _cfg_text_seed(rank, tp_size=1, ulysses_size=ulysses_size, cfg_size=1)

    ref_out = _forward(ref_model, device, text_seed)
    parallel_out = _forward(parallel_model, device, text_seed)

    if rank == 0:
        diff = (parallel_out.float() - ref_out.float()).abs()
        print(
            f"[attn2d=2x1,ulysses={ulysses_size}] max_abs_diff={diff.max().item():.6e}, "
            f"mean_abs_diff={diff.mean().item():.6e}",
            flush=True,
        )

    _assert_parity(
        parallel_out,
        ref_out,
        msg=f"Rank {rank}: Attention2D+Ulysses output differs from single-GPU reference",
    )


# =============================================================================
# Tests
# =============================================================================


@pytest.mark.gpu2
class TestCosmos3TransformerParallel:
    """Cosmos3 TP / Ulysses / CFG parity vs single-GPU (synthetic weights, no checkpoint)."""

    def test_tp2_vs_single_gpu(self):
        run_test_in_distributed(world_size=2, test_fn=_logic_cosmos3_tp_vs_single_gpu)

    def test_ulysses2_vs_single_gpu(self):
        run_test_in_distributed(world_size=2, test_fn=_logic_cosmos3_ulysses_vs_single_gpu)

    def test_ulysses2_unequal_text_lengths_vs_single_gpu(self):
        """CFG-in-one-batch text padding is excluded from sequence-parallel K/V."""
        run_test_in_distributed(
            world_size=2,
            test_fn=_logic_cosmos3_ulysses_unequal_text_vs_single_gpu,
        )

    def test_edge_tp2_vs_single_gpu(self):
        """Edge's non-gated relu² MLP shards without the gate_up fusion the
        Qwen recipe uses, so column/row splitting takes a different path."""
        run_test_in_distributed(world_size=2, test_fn=_logic_cosmos3_edge_tp_vs_single_gpu)

    def test_edge_ulysses2_vs_single_gpu(self):
        """Edge under sequence sharding: no und Q/K norm, and the reasoner's
        keys are normed only where the generator consumes them."""
        run_test_in_distributed(world_size=2, test_fn=_logic_cosmos3_edge_ulysses_vs_single_gpu)

    def test_ulysses2_audio_vs_single_gpu(self):
        """Ulysses parity with the audio modality on: video + audio tokens are
        sharded together across the sequence dimension."""
        run_test_in_distributed(world_size=2, test_fn=_logic_cosmos3_ulysses_audio_vs_single_gpu)

    def test_ulysses2_action_vs_single_gpu(self):
        """Ulysses parity with action tokens appended to the GEN sequence."""
        run_test_in_distributed(world_size=2, test_fn=_logic_cosmos3_ulysses_action_vs_single_gpu)

    @pytest.mark.gpu4
    def test_tp2_ulysses2_vs_single_gpu(self):
        run_test_in_distributed(world_size=4, test_fn=_logic_cosmos3_tp_ulysses_vs_single_gpu)

    @pytest.mark.gpu4
    def test_cfg2_ulysses2_vs_single_gpu(self):
        run_test_in_distributed(world_size=4, test_fn=_logic_cosmos3_cfg_ulysses_vs_single_gpu)

    def test_multiview_ulysses2_vs_single_gpu(self) -> None:
        """Decomposed three-camera attention with heads exchanged by Ulysses."""
        run_test_in_distributed(
            world_size=2, test_fn=_logic_cosmos3_multiview_ulysses_vs_single_gpu
        )

    def test_sim_auto_ulysses2_vs_single_gpu(self) -> None:
        """Causal rollout over four chunks: the memory each rank writes is its block of heads."""
        run_test_in_distributed(world_size=2, test_fn=_logic_cosmos3_sim_auto_ulysses_vs_single_gpu)

    def test_sim_auto_cuda_graph_ulysses2_vs_eager(self) -> None:
        """Causal rollout under CUDA graphs with Ulysses 2 equals the eager rollout."""
        run_test_in_distributed(
            world_size=2, test_fn=_logic_cosmos3_sim_auto_cuda_graph_ulysses_vs_eager
        )

    @pytest.mark.gpu4
    def test_multiview_ulysses4_vs_single_gpu(self) -> None:
        """30 generation tokens over 4 ranks: the padding rows are dropped before attention."""
        run_test_in_distributed(
            world_size=4, test_fn=_logic_cosmos3_multiview_ulysses_vs_single_gpu
        )

    def test_multiview_no_control_ulysses2_vs_single_gpu(self) -> None:
        """Target-only sample: 15 generation tokens, padded to 16 across 2 ranks."""
        run_test_in_distributed(
            world_size=2, test_fn=_logic_cosmos3_multiview_no_control_ulysses_vs_single_gpu
        )

    @pytest.mark.gpu4
    def test_multiview_no_control_ulysses4_vs_single_gpu(self) -> None:
        run_test_in_distributed(
            world_size=4, test_fn=_logic_cosmos3_multiview_no_control_ulysses_vs_single_gpu
        )

    @pytest.mark.gpu4
    def test_multiview_no_control_cfg2_ulysses2_vs_single_gpu(self) -> None:
        run_test_in_distributed(
            world_size=4, test_fn=_logic_cosmos3_multiview_no_control_cfg_ulysses_vs_single_gpu
        )

    def test_multiview_cfg2_guided_velocity(self) -> None:
        """CFG-parallel multiview denoise step over real NCCL: rank -> branch and gather order."""
        run_test_in_distributed(world_size=2, test_fn=_logic_cosmos3_multiview_cfg_guided_velocity)

    @pytest.mark.gpu4
    def test_multiview_cfg2_ulysses2_vs_single_gpu(self) -> None:
        run_test_in_distributed(
            world_size=4, test_fn=_logic_cosmos3_multiview_cfg_ulysses_vs_single_gpu
        )

    def test_multiview_cfg2_vs_single_gpu(self) -> None:
        """CFG-2 guided velocity of a transfer sample (control + target) on VANILLA through the
        pipeline's CFG path vs both branches on one GPU, strict."""
        run_test_in_distributed(world_size=2, test_fn=_logic_cosmos3_multiview_cfg_vs_single_gpu)

    def test_multiview_fa4_cfg2_vs_single_gpu(self):
        """CFG-2 guided velocity on the configured FA4 backend through the pipeline's CFG path vs
        both branches on one GPU with FA4, strict; the branch velocity is bitwise equal."""
        assert _FA4_AVAILABLE, "FA4 kernels not available; expected on the Blackwell CI runner"
        run_test_in_distributed(
            world_size=2, test_fn=_logic_cosmos3_multiview_fa4_cfg_vs_single_gpu
        )

    def test_multiview_fa4_ulysses2_vs_single_gpu(self):
        """Multiview attention on the configured FA4 backend under Ulysses-2."""
        assert _FA4_AVAILABLE, "FA4 kernels not available; expected on the Blackwell CI runner"
        run_test_in_distributed(
            world_size=2, test_fn=_logic_cosmos3_multiview_fa4_ulysses_vs_single_gpu
        )

    def test_multiview_cuda_graph_ulysses2_vs_eager(self):
        """Multiview CUDA graph capture, then replay on a new latent, under Ulysses-2
        (all-to-all in the graph) vs eager, strict."""
        run_test_in_distributed(
            world_size=2, test_fn=_logic_cosmos3_multiview_cuda_graph_ulysses_vs_eager
        )

    def test_attn2d_2x1_vs_single_gpu(self):
        assert _ATTN2D_AVAILABLE, (
            "FA4 / flash_attn_combine JIT kernels not available; expected on the Blackwell CI runner"
        )
        run_test_in_distributed(world_size=2, test_fn=_logic_cosmos3_attn2d_vs_single_gpu)

    def test_attn2d_1x2_unequal_text_lengths_vs_single_gpu(self):
        assert _ATTN2D_AVAILABLE, (
            "FA4 / flash_attn_combine JIT kernels not available; expected on the Blackwell CI runner"
        )
        run_test_in_distributed(
            world_size=2,
            test_fn=_logic_cosmos3_attn2d_unequal_text_vs_single_gpu,
        )

    @pytest.mark.gpu4
    def test_attn2d_2x1_ulysses2_vs_single_gpu(self):
        assert _ATTN2D_AVAILABLE, (
            "FA4 / flash_attn_combine JIT kernels not available; expected on the Blackwell CI runner"
        )
        run_test_in_distributed(world_size=4, test_fn=_logic_cosmos3_attn2d_ulysses_vs_single_gpu)

    def test_fp8_tp2_vs_single_gpu(self):
        run_test_in_distributed(world_size=2, test_fn=_logic_cosmos3_fp8_tp_vs_single_gpu)

    def test_fp8_ulysses2_vs_single_gpu(self):
        run_test_in_distributed(world_size=2, test_fn=_logic_cosmos3_fp8_ulysses_vs_single_gpu)

    def test_fp8_ulysses2_unequal_text_lengths_vs_single_gpu(self):
        """SEPARATE_QKV cross-attention through the replicated-K/V Ulysses path."""
        run_test_in_distributed(
            world_size=2,
            test_fn=_logic_cosmos3_fp8_ulysses_unequal_text_vs_single_gpu,
        )

    def test_fp8_cfg2_vs_single_gpu(self):
        run_test_in_distributed(world_size=2, test_fn=_logic_cosmos3_fp8_cfg_vs_single_gpu)

    @pytest.mark.gpu4
    def test_fp8_tp2_ulysses2_vs_single_gpu(self):
        run_test_in_distributed(world_size=4, test_fn=_logic_cosmos3_fp8_tp_ulysses_vs_single_gpu)

    def test_fp8_attn2d_rejected(self):
        """Attention2D/ring sequence sharding is unvalidated with split q/k/v: refuse loudly."""
        run_test_in_distributed(world_size=2, test_fn=_logic_cosmos3_fp8_attn2d_rejected)


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])

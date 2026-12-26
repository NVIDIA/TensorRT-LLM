# SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for Cosmos3VFMTransformer parallelism (TP, Ulysses, CFG).

Synthetic config + stabilized random weights; compares distributed forwards against
a single-GPU reference on the same rank (same pattern as test_wan_tp / test_flux_tp).
No checkpoint loading.

Run with:
    pytest tests/unittest/_torch/visual_gen/multi_gpu/test_cosmos3_transformer_parallel.py -v -s
"""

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
from tensorrt_llm._torch.visual_gen.models.cosmos3.transformer_cosmos3 import (
    COSMOS3_EDGE_BACKBONE_TYPE,
    QWEN3_RECIPE,
    Cosmos3CrossAttention,
    Cosmos3VFMTransformer,
    _resolve_cosmos3_cross_attention_backend,
)
from tensorrt_llm._torch.visual_gen.utils import Modality
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.quantization.mode import QuantAlgo
from tensorrt_llm.visual_gen.args import DeCoQuantAttentionConfig

from ._worker_pool import run_distributed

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
    """A fused generation projection still attends to a separate text prefix and tags each row."""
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
    # The generated rows hold 2000 video tokens and 48 audio tokens.
    gen_runs = ((Modality.VISUAL, 2000), (Modality.AUDIO, 48))
    inputs = (q, k, v, kt, vt, [0, 16], None, gen_runs)
    with (
        patch.object(deco_attention, "prepare", wraps=deco_attention.prepare) as prepare,
        patch.object(
            deco_attention, "smoothing_basis_inputs", wraps=deco_attention.smoothing_basis_inputs
        ) as basis_inputs,
    ):
        output = layer._forward_with_text_prefixes(*inputs)
        config.attention_metadata_state["attention_quant_ignored"] = True
        assert isinstance(layer.attn, VanillaAttention)
        ref = layer._forward_with_text_prefixes(*inputs).float()
    lengths = [(call.args[0].shape[1], call.args[1].shape[1]) for call in prepare.call_args_list]
    assert lengths == [(2048, 2048), (2048, 2064)]
    generated = [0] * 2000 + [2] * 48
    assert basis_inputs.call_count == 2
    for call, text_len in zip(basis_inputs.call_args_list, (0, 16)):
        query_tags, key_tags = call.args[5], call.kwargs["kv_token_tags"]
        assert query_tags.tolist() == generated
        assert key_tags.tolist() == [1] * text_len + generated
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

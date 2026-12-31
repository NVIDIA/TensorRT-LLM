# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU-only unit tests for MiniMax-H3 V2 cross-step AdaLN precompute and layout-info fast paths."""

import math
from collections.abc import Callable

import pytest
import torch
import torch.nn.functional as F

from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components import (
    mlp as mlp_module,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components import (
    transformer as transformer_module,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.transformer import (
    MiniMaxH3Transformer3DModel,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.packing import (
    MINIMAX_H3_TEXT_TAG,
    build_packed_sequence,
    build_row_timestep_plan,
    build_row_timesteps,
)

from .test_minimax_h3_transformer import _initialize_weights, _make_model_config


def _cpu_swiglu(x: torch.Tensor, scale: torch.Tensor | None = None) -> torch.Tensor:
    del scale
    gate, up = x.chunk(2, dim=-1)
    return (F.silu(gate.float()) * up.float()).to(x.dtype)


def _patch_cpu_ops(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(transformer_module, "h3_adaln_supported", lambda *args, **kwargs: False)
    monkeypatch.setattr(mlp_module, "swiglu", _cpu_swiglu)


@pytest.mark.cpu_only
def test_prepare_adaln_plan_and_layout_info_match_unbatched_forward(monkeypatch):
    _patch_cpu_ops(monkeypatch)
    cfg = _make_model_config(num_layers=2, num_refiner_layers=1)
    model = MiniMaxH3Transformer3DModel(cfg).eval()
    _initialize_weights(model)

    patch_size = tuple(cfg.pretrained_config.patch_size)
    layout = build_packed_sequence(
        torch.full((4,), MINIMAX_H3_TEXT_TAG, dtype=torch.long),
        num_latent_frames=2,
        latent_height=2,
        latent_width=2,
        num_audio_latents=3,
        patch_size=patch_size,
    )
    ts_plan = [
        build_row_timesteps(layout, 0.0, 0.0, 0.1, 1.0),
        build_row_timesteps(layout, 0.25, 0.35, 0.25, 1.0),
        build_row_timesteps(layout, 0.75, 0.85, 0.75, 1.0),
    ]
    g = torch.Generator().manual_seed(11)
    prompt = torch.randn((1, 4, cfg.pretrained_config.text_dim), generator=g, dtype=torch.bfloat16)
    video_patch_dim = cfg.pretrained_config.in_channels * math.prod(patch_size)
    v_lat = torch.randn(
        (1, layout.video_indices.numel(), video_patch_dim),
        generator=g,
        dtype=torch.float32,
    )
    a_lat = torch.randn(
        (1, layout.audio_indices.numel(), cfg.pretrained_config.audio_in_channels),
        generator=g,
        dtype=torch.float32,
    )

    with torch.inference_mode():
        ctx_plain = model.prepare_static_context(prompt, layout.position_ids)
        ctx_fast = model.prepare_static_context(prompt, layout.position_ids)
        info = model.attach_layout_info(
            ctx_fast,
            token_tags=layout.token_tags,
            video_indices=layout.video_indices,
            audio_indices=layout.audio_indices,
            text_indices=layout.text_indices,
            num_condition_video_rows=layout.num_condition_video_rows,
            timestep_plan=ts_plan,
            cpu_timestep_plan=ts_plan,
        )
        assert info.pack_kind == "t2va"

        adaln_plan = model.prepare_adaln_plan([u for u, _ in ts_plan])
        assert adaln_plan is not None and len(adaln_plan) == len(ts_plan)

        for step_idx, (u_ts, ts_idx) in enumerate(ts_plan):
            v_ref, a_ref = model(
                hidden_states=v_lat,
                audio_hidden_states=a_lat,
                encoder_hidden_states=None,
                timestep=torch.tensor([1.0 - 0.25 * step_idx]),
                conditioning_timesteps=u_ts,
                timestep_indices=ts_idx,
                token_tags=layout.token_tags,
                position_ids=None,
                video_indices=layout.video_indices,
                audio_indices=layout.audio_indices,
                text_indices=layout.text_indices,
                return_dict=False,
                static_context=ctx_plain,
            )
            v_opt, a_opt = model(
                hidden_states=v_lat,
                audio_hidden_states=a_lat,
                encoder_hidden_states=None,
                timestep=torch.tensor([1.0 - 0.25 * step_idx]),
                conditioning_timesteps=u_ts,
                timestep_indices=ts_idx,
                token_tags=layout.token_tags,
                position_ids=None,
                video_indices=layout.video_indices,
                audio_indices=layout.audio_indices,
                text_indices=layout.text_indices,
                return_dict=False,
                static_context=ctx_fast,
                precomputed_adaln=adaln_plan[step_idx],
            )
            torch.testing.assert_close(v_opt, v_ref, rtol=1e-2, atol=1e-2)
            torch.testing.assert_close(a_opt, a_ref, rtol=1e-2, atol=1e-2)


@pytest.mark.cpu_only
def test_attach_layout_info_rejects_out_of_range_token_tags(monkeypatch):
    _patch_cpu_ops(monkeypatch)
    cfg = _make_model_config(num_layers=1, num_refiner_layers=0)
    model = MiniMaxH3Transformer3DModel(cfg).eval()
    layout = build_packed_sequence(
        torch.full((2,), MINIMAX_H3_TEXT_TAG, dtype=torch.long),
        num_latent_frames=1,
        latent_height=2,
        latent_width=2,
        num_audio_latents=1,
        patch_size=tuple(cfg.pretrained_config.patch_size),
    )
    prompt = torch.zeros((1, 2, cfg.pretrained_config.text_dim), dtype=torch.bfloat16)
    ctx = model.prepare_static_context(prompt, layout.position_ids)
    bad_tags = layout.token_tags.clone()
    bad_tags[0] = 99
    with pytest.raises(ValueError, match="token_tags"):
        model.attach_layout_info(
            ctx,
            token_tags=bad_tags,
            video_indices=layout.video_indices,
            audio_indices=layout.audio_indices,
            text_indices=layout.text_indices,
        )


@pytest.mark.cpu_only
def test_attach_layout_info_validates_steps_that_share_an_index_tensor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_cpu_ops(monkeypatch)
    cfg = _make_model_config(num_layers=1, num_refiner_layers=0)
    model = MiniMaxH3Transformer3DModel(cfg).eval()
    layout = build_packed_sequence(
        torch.full((2,), MINIMAX_H3_TEXT_TAG, dtype=torch.long),
        num_latent_frames=1,
        latent_height=2,
        latent_width=2,
        num_audio_latents=1,
        patch_size=tuple(cfg.pretrained_config.patch_size),
    )
    prompt = torch.zeros((1, 2, cfg.pretrained_config.text_dim), dtype=torch.bfloat16)
    ctx = model.prepare_static_context(prompt, layout.position_ids)
    plan = build_row_timestep_plan(layout, [0.0, 0.25, 0.75], [0.0, 0.35, 0.85], [0.999] * 3, 1.0)
    assert plan[1][1] is plan[2][1]

    def attach(
        timestep_plan: list[tuple[torch.Tensor, torch.Tensor]],
    ) -> transformer_module.MiniMaxH3LayoutInfo:
        return model.attach_layout_info(
            ctx,
            token_tags=layout.token_tags,
            video_indices=layout.video_indices,
            audio_indices=layout.audio_indices,
            text_indices=layout.text_indices,
            num_condition_video_rows=layout.num_condition_video_rows,
            timestep_plan=timestep_plan,
            cpu_timestep_plan=timestep_plan,
        )

    info = attach(plan)
    for values, indices in plan:
        assert info.has_validated_timesteps(indices, values)
        expected = (indices * transformer_module.MINIMAX_H3_MODALITY_NUM + layout.token_tags).to(
            torch.int32
        )
        assert torch.equal(info.get_adaln_indices_i32(indices, values), expected)

    # A shared index tensor is still checked against the timestep table of every step.
    values, indices = plan[2]
    with pytest.raises(ValueError, match="outside the timestep table"):
        attach([plan[1], (values[:1], indices)])


@pytest.mark.cpu_only
def test_gated_mlp_respects_down_proj_quant_exclusion(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_cpu_ops(monkeypatch)
    from tensorrt_llm._torch.visual_gen.config import DiffusionModelConfig
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components import (
        linear_strategies as h3_linear_strategies,
    )
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components import (
        mlp as h3_mlp_mod,
    )
    from tensorrt_llm.models.modeling_utils import QuantConfig
    from tensorrt_llm.quantization.mode import QuantAlgo

    monkeypatch.setattr(h3_linear_strategies, "_cuda_sm_version", lambda: 100)
    monkeypatch.setattr(h3_mlp_mod, "get_sm_version", lambda: 100)
    monkeypatch.setattr(
        h3_mlp_mod,
        "swiglu_block_fp8",
        lambda *_a, **_kw: pytest.fail("swiglu_block_fp8 must not run after down_proj exclusion"),
    )

    cfg = DiffusionModelConfig(
        quant_config=QuantConfig(quant_algo=QuantAlgo.FP8_BLOCK_SCALES),
    )
    mlp = h3_mlp_mod.GatedMLP(
        hidden_size=128,
        intermediate_size=128,
        bias=False,
        dtype=torch.bfloat16,
        config=cfg,
    )
    assert mlp.down_proj.has_fp8_block_scales
    assert mlp.down_proj.packed_sm100

    # Mirror apply_quant_config_exclude_modules() disabling quantization after __init__.
    mlp.gate_up_proj.disable_quantization()
    mlp.down_proj.disable_quantization()
    assert not mlp.down_proj.has_fp8_block_scales

    out = mlp(torch.zeros((1, 4, 128), dtype=torch.bfloat16))
    assert out.shape == (1, 4, 128)
    assert out.dtype == torch.bfloat16


@pytest.mark.cpu_only
def test_adaln_gate_res_norm_mod_can_use_rejects_cpu_tensor() -> None:
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.ops.adaln import (
        gate_res_norm_mod as h3_gate_res_norm_mod,
    )
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.ops.adaln import (
        norm_mod as h3_norm_mod,
    )

    cpu_bf16 = torch.zeros((1, 4, 128), dtype=torch.bfloat16)
    norm_weight = torch.ones((128,), dtype=torch.bfloat16)
    assert not h3_gate_res_norm_mod.can_use(enabled=True, hidden_states=cpu_bf16)
    assert not h3_norm_mod.can_use(enabled=True, hidden_states=cpu_bf16, norm_weight=norm_weight)


@pytest.mark.cpu_only
def test_gated_mlp_caches_sm_version_in_init_for_fp8_block_swiglu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_cpu_ops(monkeypatch)
    from tensorrt_llm._torch.visual_gen.config import DiffusionModelConfig
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components import (
        linear_strategies as h3_linear_strategies,
    )
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components import (
        mlp as h3_mlp_mod,
    )
    from tensorrt_llm.models.modeling_utils import QuantConfig
    from tensorrt_llm.quantization.mode import QuantAlgo

    cfg = DiffusionModelConfig(
        quant_config=QuantConfig(quant_algo=QuantAlgo.FP8_BLOCK_SCALES),
    )

    def _build_mlp(sm_version: int) -> mlp_module.GatedMLP:
        monkeypatch.setattr(h3_linear_strategies, "_cuda_sm_version", lambda: sm_version)
        monkeypatch.setattr(h3_mlp_mod, "get_sm_version", lambda: sm_version)
        mlp = h3_mlp_mod.GatedMLP(
            hidden_size=128,
            intermediate_size=128,
            bias=False,
            dtype=torch.bfloat16,
            config=cfg,
        )
        assert mlp.down_proj.has_fp8_block_scales
        assert mlp.down_proj.packed_sm100
        monkeypatch.setattr(
            mlp.gate_up_proj,
            "forward",
            lambda inp: torch.zeros((*inp.shape[:-1], 256), dtype=inp.dtype),
        )
        monkeypatch.setattr(
            mlp.down_proj,
            "forward",
            lambda inp: torch.zeros((*inp.shape[:-1], 128), dtype=torch.bfloat16),
        )
        return mlp

    mlp_sm100 = _build_mlp(100)
    mlp_sm107 = _build_mlp(107)

    block_fp8_calls = 0

    def _record_swiglu_block_fp8(inp: torch.Tensor) -> torch.Tensor:
        nonlocal block_fp8_calls
        block_fp8_calls += 1
        return torch.zeros((inp.shape[0], 128), dtype=torch.bfloat16)

    monkeypatch.setattr(h3_mlp_mod, "swiglu_block_fp8", _record_swiglu_block_fp8)
    monkeypatch.setattr(
        h3_mlp_mod,
        "get_sm_version",
        lambda: pytest.fail("get_sm_version must not be queried in forward()"),
    )

    x = torch.zeros((1, 4, 128), dtype=torch.bfloat16)
    out_sm100 = mlp_sm100(x)
    assert out_sm100.shape == (1, 4, 128)
    assert block_fp8_calls == 1

    out_sm107 = mlp_sm107(x)
    assert out_sm107.shape == (1, 4, 128)
    assert block_fp8_calls == 1


@pytest.mark.cpu_only
def test_h3_cudnn_ignore_shares_caches_without_mutating_model_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    import tensorrt_llm.visual_gen.args as vg_args
    from tensorrt_llm._torch.visual_gen.config import DiffusionModelConfig
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.attention_adapters import (
        H3CudnnAttention,
    )
    from tensorrt_llm.mapping import Mapping
    from tensorrt_llm.models.modeling_utils import QuantConfig
    from tensorrt_llm.visual_gen.args import AttentionConfig, QuantAttentionConfig

    monkeypatch.setattr(vg_args, "get_sm_version", lambda: 100)
    pretrained_config = SimpleNamespace(
        num_attention_heads=2,
        attention_head_dim=16,
        hidden_size=32,
        num_layers=3,
        num_refiner_layers=1,
        ffn_dim=32,
        in_channels=2,
        audio_in_channels=3,
        patch_size=(1, 1, 1),
        text_dim=5,
        freq_dim=8,
        time_embed_hidden_dim=12,
        time_embed_dim=6,
        rope_freq_dim=1,
        rope_theta=10000.0,
        norm_eps=1e-5,
        qk_norm_eps=1e-5,
        final_norm_eps=1e-5,
    )
    model_config = DiffusionModelConfig(
        component_name="transformer",
        pretrained_config=pretrained_config,
        quant_config=QuantConfig(),
        mapping=Mapping(),
        attention=AttentionConfig(
            backend="CUDNN",
            quant_attention_config=QuantAttentionConfig(
                qk_dtype="fp8",
                v_dtype="fp8",
                ignore=["token_refiner.*", "transformer_blocks.0.attn"],
            ),
        ),
        attention_metadata_state=None,
    )
    model = MiniMaxH3Transformer3DModel(model_config)
    assert model_config.attention_metadata_state is None

    refiner_attn = model.token_refiner.refiner_blocks[0].attn.attn
    block0_attn = model.transformer_blocks[0].attn.attn
    block1_attn = model.transformer_blocks[1].attn.attn
    block2_attn = model.transformer_blocks[2].attn.attn
    assert isinstance(refiner_attn, H3CudnnAttention) and refiner_attn.recipe is None
    assert isinstance(block0_attn, H3CudnnAttention) and block0_attn.recipe is None
    assert isinstance(block1_attn, H3CudnnAttention) and block1_attn.recipe is not None
    assert isinstance(block2_attn, H3CudnnAttention) and block2_attn.recipe is not None

    assert refiner_attn.runner._graphs is block0_attn.runner._graphs
    assert refiner_attn.runner._scales is block0_attn.runner._scales
    assert block1_attn.runner._graphs is block2_attn.runner._graphs
    assert block1_attn.runner._scales is block2_attn.runner._scales
    assert refiner_attn.runner._graphs is not block1_attn.runner._graphs
    assert refiner_attn.runner._scales is not block1_attn.runner._scales

    refiner_attn.runner._graphs[("bf16",)] = object()
    block1_attn.runner._graphs[("quant",)] = object()
    model.cleanup()
    assert not refiner_attn.runner._graphs
    assert not block1_attn.runner._graphs


@pytest.mark.cpu_only
def test_h3_transformer_propagates_step_context_and_cuda_graph_extra_keys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    import tensorrt_llm.visual_gen.args as vg_args
    from tensorrt_llm._torch.attention.backends.fmha.registry import FMHA_LIBS
    from tensorrt_llm._torch.visual_gen.config import DiffusionModelConfig
    from tensorrt_llm._torch.visual_gen.cuda_graph_runner import (
        CUDAGraphRunner,
        CUDAGraphRunnerConfig,
    )
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.attention_adapters import (
        H3PrimsDenseAttention,
        H3ScheduledQuantAttention,
        H3StepContext,
        H3TrtllmContextAttention,
        takes_step_context,
    )
    from tensorrt_llm.visual_gen.args import AttentionConfig, VCQuantAttentionConfig

    monkeypatch.setattr(vg_args, "get_sm_version", lambda: 100)
    vc_attn = AttentionConfig(
        backend="TRTLLM",
        quant_attention_config=VCQuantAttentionConfig(
            qk_dtype="bf16", v_dtype="fp8", ignore_steps=[0]
        ),
    )
    assert takes_step_context(vc_attn)

    for name in ("prims_ts", "prims_ts_block_sparse"):
        monkeypatch.setattr(FMHA_LIBS[name], "is_available", staticmethod(lambda layer: True))
    monkeypatch.setenv("TLLM_FMHA_LIBS", "+prims_ts")
    _patch_cpu_ops(monkeypatch)

    pretrained = SimpleNamespace(
        num_attention_heads=1,
        attention_head_dim=64,
        hidden_size=64,
        num_layers=1,
        num_refiner_layers=1,
        ffn_dim=64,
        in_channels=2,
        audio_in_channels=3,
        patch_size=(1, 1, 1),
        text_dim=5,
        freq_dim=8,
        time_embed_hidden_dim=12,
        time_embed_dim=6,
        rope_freq_dim=8,
        rope_theta=10000.0,
        norm_eps=1e-5,
        qk_norm_eps=1e-5,
        final_norm_eps=1e-5,
    )
    model_cfg = DiffusionModelConfig(
        pretrained_config=pretrained,
        attention=vc_attn,
        attention_metadata_state=None,
    )
    model = MiniMaxH3Transformer3DModel(model_cfg).eval()
    assert model_cfg.attention_metadata_state is None
    assert model._takes_step_context

    # CUDA Graph extra keys derive both attention_quant_ignored and vc_smooth_phase from step_context.
    runner = CUDAGraphRunner(CUDAGraphRunnerConfig(use_cuda_graph=True))
    model.register_cuda_graph_extra_key_fns(runner)
    assert runner._get_extra_key() == (("attention_quant_ignored", False),)
    assert runner._get_extra_key(
        step_context=H3StepContext(denoise_step=(0, 20), attention_quant_ignored=True)
    ) == (("attention_quant_ignored", True), ("vc_smooth_phase", 3))
    assert runner._get_extra_key(
        step_context=H3StepContext(denoise_step=(1, 20), attention_quant_ignored=False)
    ) == (("attention_quant_ignored", False), ("vc_smooth_phase", 1))
    assert runner._get_extra_key(
        step_context=H3StepContext(denoise_step=(4, 20), attention_quant_ignored=False)
    ) == (("attention_quant_ignored", False), ("vc_smooth_phase", 2))
    assert runner._get_extra_key(
        step_context=H3StepContext(denoise_step=(5, 20), attention_quant_ignored=False)
    ) == (("attention_quant_ignored", False), ("vc_smooth_phase", 0))

    recorded: list[tuple[str, str, H3StepContext | None]] = []
    refiner_sched = model.token_refiner.refiner_blocks[0].attn.attn
    trunk_sched = model.transformer_blocks[0].attn.attn
    assert isinstance(refiner_sched, H3ScheduledQuantAttention)
    assert isinstance(trunk_sched, H3ScheduledQuantAttention)
    assert isinstance(refiner_sched.quantized, H3PrimsDenseAttention)
    assert isinstance(refiner_sched.unquantized, H3TrtllmContextAttention)
    assert isinstance(trunk_sched.quantized, H3PrimsDenseAttention)
    assert isinstance(trunk_sched.unquantized, H3TrtllmContextAttention)

    def _spy_quant(label: str):
        def _run(
            q: torch.Tensor,
            k: torch.Tensor,
            v: torch.Tensor,
            *,
            step_context: H3StepContext | None = None,
        ) -> torch.Tensor:
            recorded.append((label, "quant", step_context))
            return q

        return _run

    def _spy_unquant(label: str):
        def _fwd(q: torch.Tensor, k=None, v=None, **_kwargs: object) -> torch.Tensor:
            del k, v
            recorded.append((label, "bf16", None))
            return q.flatten(2)

        return _fwd

    monkeypatch.setattr(refiner_sched.quantized, "_run_dense", _spy_quant("refiner"))
    monkeypatch.setattr(refiner_sched.unquantized, "forward", _spy_unquant("refiner"))
    monkeypatch.setattr(trunk_sched.quantized, "_run_dense", _spy_quant("trunk"))
    monkeypatch.setattr(trunk_sched.unquantized, "forward", _spy_unquant("trunk"))

    layout = build_packed_sequence(
        torch.full((2,), MINIMAX_H3_TEXT_TAG, dtype=torch.long),
        num_latent_frames=1,
        latent_height=1,
        latent_width=1,
        num_audio_latents=1,
        patch_size=(1, 1, 1),
    )
    u_ts, ts_idx = build_row_timesteps(layout, 0.0, 0.0, 0.1, 1.0)
    prompt = torch.zeros((1, 2, 5), dtype=torch.bfloat16)
    v_lat = torch.zeros((1, layout.video_indices.numel(), 2), dtype=torch.float32)
    a_lat = torch.zeros((1, layout.audio_indices.numel(), 3), dtype=torch.float32)

    with torch.inference_mode():
        static_quant = model.prepare_static_context(
            prompt, layout.position_ids, step_context=H3StepContext(attention_quant_ignored=False)
        )
        static_bf16 = model.prepare_static_context(
            prompt, layout.position_ids, step_context=H3StepContext(attention_quant_ignored=True)
        )
        for idx, ignored, ctx in (
            (0, True, static_bf16),
            (10, False, static_quant),
        ):
            model(
                hidden_states=v_lat,
                audio_hidden_states=a_lat,
                encoder_hidden_states=None,
                timestep=torch.tensor([1.0 - 0.1 * idx]),
                conditioning_timesteps=u_ts,
                timestep_indices=ts_idx,
                token_tags=layout.token_tags,
                position_ids=None,
                video_indices=layout.video_indices,
                audio_indices=layout.audio_indices,
                text_indices=layout.text_indices,
                return_dict=False,
                static_context=ctx,
                step_context=H3StepContext(denoise_step=(idx, 20), attention_quant_ignored=ignored),
            )

    assert recorded == [
        ("refiner", "quant", H3StepContext(denoise_step=None, attention_quant_ignored=False)),
        ("refiner", "bf16", None),
        ("trunk", "bf16", None),
        ("trunk", "quant", H3StepContext(denoise_step=(10, 20), attention_quant_ignored=False)),
    ]

    recorded.clear()
    stack_cache_calls = 0

    def _positional_stack_cache(
        x: torch.Tensor,
        run_blocks: Callable[[torch.Tensor], torch.Tensor],
    ) -> torch.Tensor:
        nonlocal stack_cache_calls
        stack_cache_calls += 1
        return run_blocks(x)

    with torch.inference_mode():
        model(
            v_lat,
            a_lat,
            prompt,
            torch.tensor([1.0]),
            u_ts,
            ts_idx,
            layout.token_tags,
            layout.position_ids,
            layout.video_indices,
            layout.audio_indices,
            layout.text_indices,
            None,
            False,
            None,
            None,
            None,
            _positional_stack_cache,
        )

    assert stack_cache_calls == 1
    assert recorded == [
        ("refiner", "quant", None),
        ("trunk", "quant", None),
    ]


def test_adaln_plan_budget_and_oom_fallback_return_none() -> None:
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.transformer import (
        ADALN_PLAN_MAX_BYTES,
        build_adaln_plan_with_budget,
    )

    called = 0

    def _should_not_run() -> list[int]:
        nonlocal called
        called += 1
        return [1]

    # Over 1 GiB budget returns None without invoking build_fn.
    over_timesteps = (ADALN_PLAN_MAX_BYTES // (50 * 6 * 3584 * 2)) + 10
    assert (
        build_adaln_plan_with_budget(
            num_blocks=50,
            total_timesteps=over_timesteps,
            hidden_size=3584,
            build_fn=_should_not_run,
        )
        is None
    )
    assert called == 0

    # CUDA OOM during build returns None cleanly.
    def _raise_oom() -> list[int]:
        raise torch.cuda.OutOfMemoryError("simulated oom")

    assert (
        build_adaln_plan_with_budget(
            num_blocks=2,
            total_timesteps=4,
            hidden_size=64,
            build_fn=_raise_oom,
        )
        is None
    )

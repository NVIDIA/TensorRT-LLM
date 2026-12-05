# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""LTX-2.3 two-stage pipeline scheduling and LoRA lifecycle regressions."""

import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modules.linear import Linear
from tensorrt_llm._torch.visual_gen.config import DiffusionPipelineConfig
from tensorrt_llm._torch.visual_gen.models.ltx2 import pipeline_ltx2_two_stages as ltx2_two_stages
from tensorrt_llm.visual_gen.args import AttentionConfig, CudaGraphConfig

os.environ.setdefault("TLLM_DISABLE_MPI", "1")


class TestLTX23TwoStagePipeline:
    @pytest.mark.cpu_only
    def test_two_stage_exclusions_preserve_local_step_metadata(self):
        from test_common.visual_gen_quantization import ToyDiT

        from tensorrt_llm._torch.visual_gen.config import DiffusionModelConfig
        from tensorrt_llm._torch.visual_gen.models.ltx23.pipeline_ltx23_two_stages import (
            LTX23TwoStagesPipeline,
        )
        from tensorrt_llm._torch.visual_gen.pipeline import BasePipeline
        from tensorrt_llm._torch.visual_gen.quantization.transformer_quant_dispatcher import (
            TransformerQuantSchedule,
        )
        from tensorrt_llm.visual_gen.args import LinearQuantConfig, QuantAttentionConfig

        class Pipeline(LTX23TwoStagesPipeline):
            def _init_transformer(self):
                self.transformer = ToyDiT(
                    block_count=1, model_config=self.pipeline_config.model_configs["transformer"]
                )

        config = DiffusionPipelineConfig(
            cuda_graph=CudaGraphConfig(enable=False),
            model_configs={
                "transformer": DiffusionModelConfig(
                    component_name="transformer",
                    quant_config=LinearQuantConfig(quant_algo="FP8", ignore_steps=[9]),
                    dynamic_weight_quant=True,
                    attention=AttentionConfig(
                        backend="CUTEDSL",
                        quant_attention_config=QuantAttentionConfig(
                            qk_dtype="nvfp4", v_dtype="fp8", ignore_steps=[8]
                        ),
                    ),
                )
            },
        )
        pipeline = object.__new__(Pipeline)
        BasePipeline.__init__(pipeline, config)
        dispatcher = pipeline._transformer_quant_dispatchers["transformer"]
        for stage1_count in (8, 10):
            pipeline.scheduler = SimpleNamespace(timesteps=torch.arange(stage1_count))
            for offset, count in ((0, stage1_count), (stage1_count, 3)):
                with pipeline.transformer_quant_stage(ignore_steps_offset=offset):
                    for local_step, _ in pipeline._profile_denoise_steps(range(count)):
                        step = offset + local_step
                        model_config = pipeline.transformer.model_config
                        assert model_config.attention_metadata_state["denoise_step"] == (
                            local_step,
                            count,
                        )
                        assert (model_config.quant_config.quant_algo is None) == (step == 9)
                        assert model_config.attention_metadata_state["attention_quant_ignored"] == (
                            step == 8
                        )
            assert pipeline.transformer is dispatcher.select(None)
        pipeline.scheduler = SimpleNamespace(timesteps=torch.arange(8))
        pipeline._transformer_quant_schedules["transformer"] = TransformerQuantSchedule(
            linear=frozenset({11})
        )
        with pytest.raises(ValueError, match="11 steps"):
            next(pipeline._profile_denoise_steps(range(8)))
        assert pipeline.transformer is dispatcher.select(None)

    @pytest.mark.cpu_only
    @pytest.mark.parametrize("fail", [False, True])
    @pytest.mark.parametrize("ignored_steps", [[], [8, 10]])
    def test_ltx23_refinement_uses_model_local_lora_and_text_cache(self, fail, ignored_steps):
        """Exercise dual-model ownership, actual refinement routing and failure cleanup."""
        from unittest.mock import Mock, patch

        from tensorrt_llm._torch.visual_gen.config import DiffusionModelConfig
        from tensorrt_llm._torch.visual_gen.models.ltx2.ltx2_core.patchifier import (
            AudioPatchifier,
            VideoLatentPatchifier,
        )
        from tensorrt_llm._torch.visual_gen.models.ltx23 import (
            pipeline_ltx23_two_stages as two_stage,
        )
        from tensorrt_llm._torch.visual_gen.models.ltx23.pipeline_ltx23 import LTX23Pipeline
        from tensorrt_llm.visual_gen.args import LinearQuantConfig

        calls, prepared = [], []
        delta = torch.full((2, 2), 0.25, dtype=torch.bfloat16)

        class Transformer(torch.nn.Module):
            def __init__(self, model_config):
                super().__init__()
                self.model_config = model_config
                self.proj = torch.nn.Linear(2, 2, bias=False, dtype=torch.bfloat16)
                torch.nn.init.constant_(
                    self.proj.weight, 1.0 if model_config.quant_config.quant_algo else 2.0
                )

            def prepare_text_cache(self, **kwargs):
                prepared.append(self)
                return self.proj.weight.detach().clone()

            def forward(self, video, audio, *, text_cache, timestep):
                torch.testing.assert_close(self.proj.weight, originals[id(self)] + delta)
                torch.testing.assert_close(text_cache, self.proj.weight)
                assert audio.latent is audio_latents
                calls.append(self)
                if fail and len(calls) == 2:
                    raise RuntimeError("refinement failed")
                return torch.zeros_like(video.latent), None

        class Pipeline(two_stage.LTX23TwoStagesPipeline):
            def _init_transformer(self):
                self.transformer = Transformer(self.pipeline_config.model_configs["transformer"])

        config = DiffusionPipelineConfig(
            device="cpu",
            cuda_graph=CudaGraphConfig(enable=False),
            model_configs={
                "transformer": DiffusionModelConfig(
                    component_name="transformer",
                    quant_config=LinearQuantConfig(quant_algo="FP8", ignore_steps=ignored_steps),
                    dynamic_weight_quant=True,
                    attention_metadata_state={},
                )
            },
        )
        pipeline = Pipeline(config)
        models = [model for _, model in pipeline.transformer_quant_models("transformer")]
        assert len(models) == (2 if ignored_steps else 1)
        originals = {id(model): model.proj.weight.detach().clone() for model in models}
        original_ptrs = {id(model): model.proj.weight.data_ptr() for model in models}
        pipeline._distilled_lora_deltas = {"proj.weight": delta}
        pipeline.post_load_weights()
        assert pipeline._lora_weights.applied_count == len(models)
        assert {id(entry.weight_param) for entry in pipeline._lora_weights._entries} == {
            id(model.proj.weight) for model in models
        }
        assert not pipeline._distilled_lora_deltas
        pipeline.scheduler = SimpleNamespace(timesteps=torch.arange(8))
        pipeline.video_patchifier = VideoLatentPatchifier(patch_size=1)
        pipeline.audio_patchifier = AudioPatchifier(patch_size=1)
        pipeline.video_decoder = SimpleNamespace(per_channel_statistics=None)
        pipeline.spatial_upsampler = torch.nn.Identity()
        video = torch.ones((1, 2, 1, 2, 2), dtype=torch.bfloat16)
        latents = pipeline.video_patchifier.patchify(video)
        audio_latents = torch.ones((1, 1, 2), dtype=torch.bfloat16)
        original_latents = latents.clone()
        original_audio = audio_latents.clone()
        video_shape = two_stage.VideoLatentShape.from_torch_shape(video.shape)
        audio_shape = two_stage.AudioLatentShape(1, 1, 1, 2)
        context = torch.ones((1, 2, 2), dtype=torch.bfloat16)
        decoded = two_stage.PipelineOutput()
        with (
            patch.object(two_stage, "upsample_video", side_effect=lambda value, *args: value),
            patch.object(LTX23Pipeline, "_decode_denoise_output", return_value=decoded) as decode,
        ):
            for _ in range(2):
                calls.clear()
                prepared.clear()
                kwargs = dict(
                    latents=latents,
                    audio_latents=audio_latents,
                    video_shape=video_shape,
                    audio_shape=audio_shape,
                    video_context=context,
                    audio_context=context,
                    context_mask=None,
                    generator=torch.Generator().manual_seed(42),
                    timer=Mock(spec=two_stage.CudaPhaseTimer),
                    frame_rate=24.0,
                    output_type="pt",
                )
                if fail:
                    with pytest.raises(RuntimeError, match="refinement failed"):
                        pipeline._decode_denoise_output(**kwargs)
                    decode.assert_not_called()
                else:
                    assert pipeline._decode_denoise_output(**kwargs) is decoded
                    assert decode.call_args.kwargs["audio_latents"] is audio_latents
                assert prepared == models
                assert calls == [
                    models[int(step in ignored_steps)] for step in ((8, 9) if fail else (8, 9, 10))
                ]
                assert pipeline._quant_ignore_step_offset == 0
                assert pipeline._lora_state == "original"
                assert pipeline.transformer is models[0]
                for model in models:
                    assert model.proj.weight.data_ptr() == original_ptrs[id(model)]
                    torch.testing.assert_close(model.proj.weight, originals[id(model)])
                    assert model.model_config.attention_metadata_state["denoise_step"] is None
                torch.testing.assert_close(latents, original_latents)
                torch.testing.assert_close(audio_latents, original_audio)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    @pytest.mark.parametrize("quant_algo", ["FP8_BLOCK_SCALES", "NVFP4"])
    def test_ltx23_quantized_cache_survives_post_load(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, quant_algo: str
    ) -> None:
        """Real quantization/post-load must preserve live LoRA bindings and GEMM scales."""
        import safetensors.torch

        from tensorrt_llm._torch.visual_gen.models.ltx23 import (
            pipeline_ltx23_two_stages as two_stage,
        )
        from tensorrt_llm._torch.visual_gen.models.ltx23.pipeline_ltx23 import LTX23Pipeline
        from tensorrt_llm._torch.visual_gen.quantization.loader import DynamicLinearWeightLoader
        from tensorrt_llm.models.modeling_utils import QuantConfig

        if torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
            pytest.skip("LTX-2.3 quantized recipes require SM100/SM103")

        out_features, in_features = (256, 256) if quant_algo == "FP8_BLOCK_SCALES" else (112, 256)
        quant_config = QuantConfig(
            quant_algo=quant_algo, group_size=16 if quant_algo == "NVFP4" else 128
        )
        model_config = SimpleNamespace(
            quant_config=quant_config, quant_config_dict=None, dynamic_weight_quant=True
        )
        loader = DynamicLinearWeightLoader(model_config)

        class TinyTransformer(torch.nn.Module):
            def __init__(self) -> None:
                """Keep a real quantized projection, including post-load parameter replacement."""
                super().__init__()
                self.proj = Linear(
                    in_features,
                    out_features,
                    bias=False,
                    dtype=torch.bfloat16,
                    quant_config=quant_config,
                    reduce_output=False,
                    force_dynamic_quantization=True,
                ).cuda()
                self.proj.use_fp8_small_m_gemm = True

            def post_load_weights(self) -> None:
                """Execute the production Linear layout and derived-state transformations."""
                self.proj.post_load_weights()

        generator = torch.Generator(device="cuda").manual_seed(42)
        weight = torch.randn(
            out_features, in_features, generator=generator, device="cuda", dtype=torch.bfloat16
        )
        transformer = TinyTransformer()
        checkpoint_weights = {
            "weight": weight,
            "input_scale": torch.ones_like(transformer.proj.input_scale),
        }
        loader.load_linear_weights(transformer.proj, "proj", [checkpoint_weights])
        lora_path = tmp_path / "lora.safetensors"
        a = torch.full((8, in_features), 0.125, dtype=torch.bfloat16)
        b = torch.full((out_features, 8), 0.5, dtype=torch.bfloat16)
        safetensors.torch.save_file(
            {"proj.lora_A.weight": a, "proj.lora_B.weight": b}, str(lora_path)
        )
        upsampler_path = tmp_path / "upscaler.safetensors"
        upsampler_path.touch()
        pipeline = two_stage.LTX23TwoStagesPipeline.__new__(two_stage.LTX23TwoStagesPipeline)
        torch.nn.Module.__init__(pipeline)
        pipeline.pipeline_config = SimpleNamespace(
            torch_dtype=torch.bfloat16,
            cache_backend=None,
            extra_attrs={
                "spatial_upsampler_path": str(upsampler_path),
                "distilled_lora_path": str(lora_path),
            },
        )
        pipeline.transformer = transformer
        # Isolate unrelated checkpoint I/O; quantization, post-load and GEMM remain real.
        with monkeypatch.context() as component_io:
            component_io.setattr(LTX23Pipeline, "load_standard_components", lambda *a, **kw: None)
            component_io.setattr(
                two_stage, "_load_spatial_upsampler", lambda *a, **kw: torch.nn.Identity()
            )
            pipeline.load_standard_components(str(tmp_path), torch.device("cuda"))
        pipeline.post_load_weights()
        cache = pipeline._lora_weights
        assert cache.applied_count == 1
        assert cache._entries[0].weight_param is transformer.proj.weight
        if quant_algo == "FP8_BLOCK_SCALES":
            assert transformer.proj.weight_scale.dtype == torch.int32
            original_dense = ltx2_two_stages._dequantize_fp8_weight(
                transformer.proj.weight, transformer.proj.weight_scale, packed=True
            ).to(torch.bfloat16)
        else:
            assert transformer.proj.weight.shape[0] > out_features
            original_dense = ltx2_two_stages._dequantize_fp4_weight(
                transformer.proj.weight,
                transformer.proj.weight_scale,
                transformer.proj.weight_scale_2,
                transformer.proj.weight.shape[0],
                in_features,
            )[:out_features]
        delta = (b.float() @ a.float()).to(device="cuda", dtype=torch.bfloat16)
        reference = TinyTransformer()
        loader.load_linear_weights(
            reference.proj, "proj", [{**checkpoint_weights, "weight": original_dense + delta}]
        )
        reference.post_load_weights()
        inputs = torch.randn(
            64, in_features, generator=generator, device="cuda", dtype=torch.bfloat16
        )
        original_output = transformer.proj(inputs)
        merged_output = reference.proj(inputs)
        original = {
            name: (value, value.data_ptr(), value.detach().clone())
            for name, value in list(transformer.named_parameters())
            + list(transformer.named_buffers())
        }
        try:
            for _ in range(2):
                cache.bind_merged()
                for name, expected in reference.named_buffers():
                    actual = transformer.get_buffer(name)
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                    assert actual.stride() == expected.stride()
                torch.testing.assert_close(transformer.proj(inputs), merged_output, rtol=0, atol=0)
                assert not torch.equal(transformer.proj(inputs), original_output)
                cache.bind_original()
                for value, pointer, saved in original.values():
                    assert value.data_ptr() == pointer
                    torch.testing.assert_close(value, saved, rtol=0, atol=0)
                torch.testing.assert_close(
                    transformer.proj(inputs), original_output, rtol=0, atol=0
                )
        finally:
            cache.bind_original()

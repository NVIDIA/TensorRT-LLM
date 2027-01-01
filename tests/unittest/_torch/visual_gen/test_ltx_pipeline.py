# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
"""LTX-family pipeline and shared LoRA regressions.

Tests cover:
- Pipeline loading (BF16, FP8, FP8_BLOCK_SCALES)
- FP8 weight verification
- FP8 vs BF16 single-layer numerical correctness
- FP8 vs BF16 memory comparison
- Attention backend comparison (VANILLA vs TRTLLM)

Requires LTX-2 checkpoint. Does NOT require the LTX-2 reference code.
"""

import gc
import json
import os
import weakref
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from test_common.llm_data import get_checkpoint

from tensorrt_llm._torch.modules.linear import Linear
from tensorrt_llm._torch.visual_gen.config import DiffusionPipelineConfig
from tensorrt_llm._torch.visual_gen.models import ltx_common
from tensorrt_llm._torch.visual_gen.models.ltx2 import pipeline_ltx2_two_stages as ltx2_two_stages
from tensorrt_llm._torch.visual_gen.models.ltx2.ltx2_core.upsampler import (
    LatentUpsamplerConfigurator,
)
from tensorrt_llm._torch.visual_gen.models.ltx2.pipeline_ltx2 import LTX2_FORCE_ONE_STAGE_ENV
from tensorrt_llm._torch.visual_gen.models.ltx23.pipeline_ltx23_two_stages import (
    LTX23TwoStagesPipeline,
)
from tensorrt_llm._torch.visual_gen.pipeline_loader import PipelineComponent, PipelineLoader
from tensorrt_llm.visual_gen.args import (
    AttentionConfig,
    CacheDiTConfig,
    CudaGraphConfig,
    TorchCompileConfig,
    VisualGenArgs,
)

# Skip non-transformer components.  ``skip_components`` is an internal
# escape hatch on ``PipelineLoader.load`` used by unit tests to focus on
# the transformer; LTX-2 native components (audio_vae, vocoder,
# connectors, video_encoder) load from the checkpoint automatically.
SKIP_COMPONENTS = [
    PipelineComponent.TEXT_ENCODER,
    PipelineComponent.TOKENIZER,
    PipelineComponent.VAE,
    PipelineComponent.SCHEDULER,
]


_LTX2_BF16_SUBDIR = "LTX-2/ltx-2-19b-dev.safetensors"
_LTX2_FP8_SUBDIR = "LTX-2/ltx-2-19b-dev-fp8.safetensors"
_LTX2_GEMMA3_SUBDIR = "gemma/gemma-3-12b-it"
_LTX2_UPSAMPLER_SUBDIR = "LTX-2/ltx-2-spatial-upscaler-x2-1.0.safetensors"
_LTX2_LORA_SUBDIR = "LTX-2/ltx-2-19b-distilled-lora-384.safetensors"


def _ltx2_pipeline_config(**overrides):
    """Build pipeline_config with the Gemma3 text_encoder_path LTX-2 needs.

    LTX-2's tokenizer + text encoder are loaded from a separate Gemma
    directory (not the diffusion checkpoint), so every full-pipeline
    load needs ``text_encoder_path`` set. Tests can pass extra keys via
    ``overrides`` (e.g. ``spatial_upsampler_path`` for two-stage).
    """
    cfg = {"text_encoder_path": get_checkpoint(_LTX2_GEMMA3_SUBDIR)}
    cfg.update(overrides)
    return cfg


def _write_minimal_ltx2_native_checkpoint(tmp_path):
    import safetensors.torch

    checkpoint_path = tmp_path / "ltx-2-19b-dev.safetensors"
    safetensors.torch.save_file(
        {"__metadata_marker__": torch.zeros(1)},
        str(checkpoint_path),
        metadata={"config": json.dumps({"transformer": {"_class_name": "LTX2"}})},
    )
    return checkpoint_path


def _get_ltx2_transformer_inputs(transformer, device="cuda", dtype=torch.bfloat16):
    """Create test inputs for the LTX2 transformer (Modality objects).

    Constructs minimal video + audio Modality inputs compatible with the
    transformer's TransformerArgsPreprocessor.
    """
    from tensorrt_llm._torch.visual_gen.models.ltx2.ltx2_core.modality import Modality

    torch.manual_seed(42)
    batch = 1
    n_frames, grid_h, grid_w = 1, 4, 4
    v_patches = n_frames * grid_h * grid_w
    a_patches = 8
    text_len = 8

    cfg = getattr(transformer, "_transformer_config", {})
    in_channels = cfg.get("in_channels", 128)
    caption_channels = cfg.get("caption_channels", 3840)
    audio_in_channels = cfg.get("audio_in_channels", 128)

    v_positions = torch.zeros(batch, 3, v_patches, 2, device=device)
    idx = 0
    for f in range(n_frames):
        for h in range(grid_h):
            for w in range(grid_w):
                v_positions[:, 0, idx, :] = torch.tensor([f, f + 1], dtype=torch.float32)
                v_positions[:, 1, idx, :] = torch.tensor([h, h + 1], dtype=torch.float32)
                v_positions[:, 2, idx, :] = torch.tensor([w, w + 1], dtype=torch.float32)
                idx += 1

    a_positions = torch.zeros(batch, 1, a_patches, 2, device=device)
    for i in range(a_patches):
        a_positions[:, 0, i, :] = torch.tensor([i, i + 1], dtype=torch.float32)

    v_context = torch.randn(batch, text_len, caption_channels, device=device, dtype=dtype)
    a_context = torch.randn(batch, text_len, caption_channels, device=device, dtype=dtype)

    video = Modality(
        latent=torch.randn(batch, v_patches, in_channels, device=device, dtype=dtype),
        timesteps=torch.tensor([0.5], device=device),
        positions=v_positions,
        context=v_context,
    )
    audio = Modality(
        latent=torch.randn(batch, a_patches, audio_in_channels, device=device, dtype=dtype),
        timesteps=torch.tensor([0.5], device=device),
        positions=a_positions,
        context=a_context,
    )
    text_cache = transformer.prepare_text_cache(
        video_context=v_context,
        video_positions=v_positions,
        audio_context=a_context,
        audio_positions=a_positions,
        dtype=dtype,
    )
    return video, audio, text_cache


def _extract_output(output):
    """Extract tensors from (video_out, audio_out) tuple."""
    if isinstance(output, tuple) and len(output) == 2:
        return output
    return output, None


def _find_first_quantizable_linear(transformer):
    """Find the first Linear layer in transformer blocks suitable for testing."""
    for name, module in transformer.named_modules():
        if isinstance(module, Linear) and "blocks" in name:
            return module, name
    return None, None


# ============================================================================
# Fixtures
# ============================================================================


@pytest.fixture
def ltx2_bf16_checkpoint_exists():
    """Resolve the LTX2 BF16 checkpoint, failing loudly if it is not staged."""
    return get_checkpoint(_LTX2_BF16_SUBDIR)


@pytest.fixture
def ltx2_fp8_checkpoint_exists():
    """Resolve the LTX2 FP8 checkpoint, failing loudly if it is not staged."""
    return get_checkpoint(_LTX2_FP8_SUBDIR)


# ============================================================================
# Quantization Tests
# ============================================================================


class TestLTX2Quantization:
    """Test LTX2 quantization loading and FP8 weight verification."""

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    @pytest.mark.parametrize("quant_algo", ["FP8", "FP8_BLOCK_SCALES", "FP8_PER_CHANNEL_PER_TOKEN"])
    def test_load_with_quantization(self, ltx2_bf16_checkpoint_exists, quant_algo: str):
        """Test loading LTX2 with FP8 quantization and verify FP8 weights."""
        args = VisualGenArgs(
            model=ltx2_bf16_checkpoint_exists,
            quant_config={"quant_algo": quant_algo, "dynamic": True},
            pipeline_config=_ltx2_pipeline_config(),
        )

        pipeline = PipelineLoader(args).load(skip_warmup=True, skip_components=SKIP_COMPONENTS)

        assert pipeline.pipeline_config.quant_config.quant_algo is not None

        quant_count = 0
        found_fp8 = False
        assert pipeline.transformer is not None
        for name, module in pipeline.transformer.named_modules():
            if isinstance(module, Linear):
                if module.quant_config and module.quant_config.quant_algo:
                    quant_count += 1
                    if "blocks" in name and hasattr(module, "weight") and module.weight is not None:
                        if not found_fp8:
                            assert module.weight.dtype == torch.float8_e4m3fn, (
                                f"Linear {name} should have FP8 weight, got {module.weight.dtype}"
                            )
                            assert hasattr(module, "weight_scale"), (
                                f"Linear {name} missing weight_scale"
                            )
                            found_fp8 = True
                            print(
                                f"\n[{quant_algo}] FP8 layer {name}: weight {module.weight.shape}"
                            )

        print(f"[{quant_algo}] Quantized {quant_count} Linear layers")
        assert quant_count > 0, "No layers were quantized"
        assert found_fp8, f"No FP8 Linear modules found in blocks for {quant_algo}"

        del pipeline
        gc.collect()
        torch.cuda.empty_cache()


# ============================================================================
# FP8 Numerical Correctness Tests
# ============================================================================


class TestLTX2FP8NumericalCorrectness:
    """Test FP8 vs BF16 numerical accuracy at single-layer level."""

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    @pytest.mark.parametrize("quant_algo", ["FP8", "FP8_BLOCK_SCALES"])
    def test_fp8_vs_bf16_single_layer(self, ltx2_bf16_checkpoint_exists, quant_algo: str):
        """Test FP8 vs BF16 numerical accuracy on a single Linear layer.

        1. Use F.linear() with BF16 weights as ground truth reference
        2. Verify BF16 layer matches F.linear exactly
        3. Compare FP8 layer output against reference
        """
        print(f"\n[Compare {quant_algo}] Loading BF16 pipeline...")
        args_bf16 = VisualGenArgs(
            model=ltx2_bf16_checkpoint_exists,
            pipeline_config=_ltx2_pipeline_config(),
        )
        pipeline_bf16 = PipelineLoader(args_bf16).load(
            skip_warmup=True, skip_components=SKIP_COMPONENTS
        )

        print(f"[Compare {quant_algo}] Loading {quant_algo} pipeline...")
        args_fp8 = VisualGenArgs(
            model=ltx2_bf16_checkpoint_exists,
            quant_config={"quant_algo": quant_algo, "dynamic": True},
            pipeline_config=_ltx2_pipeline_config(),
        )
        pipeline_fp8 = PipelineLoader(args_fp8).load(
            skip_warmup=True, skip_components=SKIP_COMPONENTS
        )

        linear_bf16, layer_name = _find_first_quantizable_linear(pipeline_bf16.transformer)
        linear_fp8, _ = _find_first_quantizable_linear(pipeline_fp8.transformer)

        assert linear_bf16 is not None, "Could not find a Linear layer in BF16 transformer"
        assert linear_fp8 is not None, "Could not find a Linear layer in FP8 transformer"

        weight_bf16 = linear_bf16.weight.data.clone()
        bias_bf16 = linear_bf16.bias.data.clone() if linear_bf16.bias is not None else None

        torch.manual_seed(42)
        hidden_size = linear_bf16.in_features
        batch_seq_len = 1024
        input_tensor = torch.randn(batch_seq_len, hidden_size, dtype=torch.bfloat16, device="cuda")
        print(f"[Compare] Layer: {layer_name}, Input shape: {input_tensor.shape}")

        with torch.no_grad():
            expected = F.linear(input_tensor, weight_bf16, bias_bf16)
            result_bf16 = linear_bf16(input_tensor)
            result_fp8 = linear_fp8(input_tensor)

        assert torch.allclose(result_bf16, expected, rtol=1e-5, atol=1e-6), (
            "BF16 layer should match F.linear reference exactly"
        )

        max_diff = torch.max(torch.abs(result_fp8 - expected)).item()
        cos_sim = F.cosine_similarity(
            result_fp8.flatten().float(), expected.flatten().float(), dim=0
        )
        mse = F.mse_loss(result_fp8.flatten().float(), expected.flatten().float())

        print(
            f"\n[{layer_name}] max_diff={max_diff:.6f}, cos_sim={cos_sim.item():.6f}, mse={mse.item():.6f}"
        )

        assert cos_sim > 0.99, f"Cosine similarity too low: {cos_sim.item()}"
        assert mse < 1.0, f"MSE too high: {mse.item()}"

        del pipeline_bf16, pipeline_fp8
        torch.cuda.empty_cache()


# ============================================================================
# FP8 Memory Comparison Tests
# ============================================================================


class TestLTX2FP8Memory:
    """Test FP8 memory reduction for LTX2."""

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_fp8_vs_bf16_memory_comparison(self, ltx2_bf16_checkpoint_exists):
        """Test FP8 uses ~2x less memory than BF16."""

        def get_module_memory_gb(module):
            return sum(p.numel() * p.element_size() for p in module.parameters()) / 1024**3

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        args_bf16 = VisualGenArgs(
            model=ltx2_bf16_checkpoint_exists,
            pipeline_config=_ltx2_pipeline_config(),
        )
        pipeline_bf16 = PipelineLoader(args_bf16).load(
            skip_warmup=True, skip_components=SKIP_COMPONENTS
        )

        bf16_model_mem = get_module_memory_gb(pipeline_bf16.transformer)
        print(f"\n[BF16] Transformer memory: {bf16_model_mem:.2f} GB")

        del pipeline_bf16
        torch.cuda.empty_cache()

        torch.cuda.reset_peak_memory_stats()

        args_fp8 = VisualGenArgs(
            model=ltx2_bf16_checkpoint_exists,
            quant_config={"quant_algo": "FP8", "dynamic": True},
            pipeline_config=_ltx2_pipeline_config(),
        )
        pipeline_fp8 = PipelineLoader(args_fp8).load(
            skip_warmup=True, skip_components=SKIP_COMPONENTS
        )

        fp8_model_mem = get_module_memory_gb(pipeline_fp8.transformer)
        print(f"[FP8] Transformer memory: {fp8_model_mem:.2f} GB")

        model_mem_ratio = bf16_model_mem / fp8_model_mem
        print(f"\n[Comparison] Model memory ratio (BF16/FP8): {model_mem_ratio:.2f}x")

        assert model_mem_ratio > 1.8, f"FP8 should use ~2x less memory, got {model_mem_ratio:.2f}x"

        del pipeline_fp8
        torch.cuda.empty_cache()


# ============================================================================
# Attention Backend Comparison Tests
# ============================================================================


class TestLTX2AttentionBackend:
    """Test VANILLA vs TRTLLM attention backend numerical correctness."""

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_attention_backend_comparison(self, ltx2_bf16_checkpoint_exists):
        """Test that VANILLA and TRTLLM backends produce similar outputs.

        Load each backend sequentially (two full LTX2 transformers don't
        fit in GPU memory simultaneously).
        """
        print("\n[Attention Backend Test] Loading baseline transformer (VANILLA)...")
        args_baseline = VisualGenArgs(
            model=ltx2_bf16_checkpoint_exists,
            attention_config=AttentionConfig(backend="VANILLA"),
            pipeline_config=_ltx2_pipeline_config(),
        )
        pipeline_baseline = PipelineLoader(args_baseline).load(
            skip_warmup=True, skip_components=SKIP_COMPONENTS
        )
        transformer_baseline = pipeline_baseline.transformer

        video_input, audio_input, text_cache_baseline = _get_ltx2_transformer_inputs(
            transformer_baseline
        )

        print("[Attention Backend Test] Running VANILLA transformer forward...")
        with torch.no_grad():
            output_baseline = transformer_baseline(
                video=video_input, audio=audio_input, text_cache=text_cache_baseline
            )
        vout_baseline, aout_baseline = _extract_output(output_baseline)
        vout_baseline_cpu = vout_baseline.cpu() if vout_baseline is not None else None

        del pipeline_baseline, transformer_baseline
        gc.collect()
        torch.cuda.empty_cache()

        print("[Attention Backend Test] Loading TRTLLM transformer...")
        args_trtllm = VisualGenArgs(
            model=ltx2_bf16_checkpoint_exists,
            attention_config=AttentionConfig(backend="TRTLLM"),
            pipeline_config=_ltx2_pipeline_config(),
        )
        pipeline_trtllm = PipelineLoader(args_trtllm).load(
            skip_warmup=True, skip_components=SKIP_COMPONENTS
        )
        transformer_trtllm = pipeline_trtllm.transformer

        print("[Attention Backend Test] Running TRTLLM transformer forward...")
        _, _, text_cache_trtllm = _get_ltx2_transformer_inputs(transformer_trtllm)
        with torch.no_grad():
            output_trtllm = transformer_trtllm(
                video=video_input, audio=audio_input, text_cache=text_cache_trtllm
            )
        vout_trtllm, aout_trtllm = _extract_output(output_trtllm)
        vout_trtllm_cpu = vout_trtllm.cpu() if vout_trtllm is not None else None

        if vout_baseline_cpu is not None and vout_trtllm_cpu is not None:
            assert vout_baseline_cpu.shape == vout_trtllm_cpu.shape, (
                f"Video output shape mismatch: "
                f"VANILLA={vout_baseline_cpu.shape}, TRTLLM={vout_trtllm_cpu.shape}"
            )

            for name, out in [("VANILLA", vout_baseline_cpu), ("TRTLLM", vout_trtllm_cpu)]:
                assert not torch.isnan(out).any(), f"{name} video output contains NaN"
                assert not torch.isinf(out).any(), f"{name} video output contains Inf"

            v_baseline_float = vout_baseline_cpu.float()
            v_trtllm_float = vout_trtllm_cpu.float()

            max_diff = torch.max(torch.abs(v_trtllm_float - v_baseline_float)).item()
            cos_sim = F.cosine_similarity(
                v_trtllm_float.flatten(), v_baseline_float.flatten(), dim=0
            ).item()

            print(f"\n{'=' * 60}")
            print("TRTLLM vs VANILLA Comparison (Video Output)")
            print(f"{'=' * 60}")
            print(f"Max absolute difference: {max_diff:.6f}")
            print(f"Cosine similarity: {cos_sim:.6f}")
            print(f"{'=' * 60}")

            assert cos_sim > 0.99, (
                f"TRTLLM should produce similar results to VANILLA: cos_sim={cos_sim:.6f}"
            )
            print(f"\n[PASS] TRTLLM backend matches VANILLA: cos_sim={cos_sim:.6f} (>0.99)")

        del pipeline_trtllm, transformer_trtllm
        gc.collect()
        torch.cuda.empty_cache()


# ============================================================================
# Batch Support Unit Tests (no model loading required)
# ============================================================================


class TestLTX2BatchSupport:
    """Test batch support logic without loading the full pipeline."""

    @pytest.mark.cpu_only
    def test_video_pixel_shape_batch_propagation(self):
        """VideoPixelShape(batch=N) propagates through VideoLatentShape."""
        from tensorrt_llm._torch.visual_gen.models.ltx2.ltx2_core.types import (
            VideoLatentShape,
            VideoPixelShape,
        )

        for batch_size in [1, 2, 4]:
            pixel_shape = VideoPixelShape(
                batch=batch_size, frames=9, height=512, width=768, fps=24.0
            )
            video_shape = VideoLatentShape.from_pixel_shape(pixel_shape, latent_channels=128)
            assert video_shape.batch == batch_size
            torch_shape = video_shape.to_torch_shape()
            assert torch_shape[0] == batch_size

    @pytest.mark.cpu_only
    def test_video_scale_factors_follow_tensor_axis_order(self):
        """Asymmetric scale factors map to time, height, and width axes."""
        from tensorrt_llm._torch.visual_gen.models.ltx2.ltx2_core.patchifier import get_pixel_coords
        from tensorrt_llm._torch.visual_gen.models.ltx2.ltx2_core.types import (
            SpatioTemporalScaleFactors,
            VideoLatentShape,
            VideoPixelShape,
        )

        scale_factors = SpatioTemporalScaleFactors(time=2, height=4, width=8)
        pixel_shape = VideoPixelShape(batch=1, frames=9, height=16, width=32, fps=24.0)
        latent_shape = VideoLatentShape.from_pixel_shape(
            pixel_shape, latent_channels=128, scale_factors=scale_factors
        )

        assert latent_shape[2:] == (5, 4, 4)
        assert latent_shape.upscale(scale_factors)[2:] == (9, 16, 32)

        latent_bounds = torch.tensor([[[[1, 2]], [[1, 2]], [[1, 2]]]])
        pixel_bounds = get_pixel_coords(latent_bounds, scale_factors)
        assert pixel_bounds.tolist() == [[[[2, 4]], [[4, 8]], [[8, 16]]]]

    @pytest.mark.cpu_only
    def test_prompt_normalization(self):
        """forward() normalizes str prompt to List[str] and computes batch_size."""
        # Simulate the normalization logic from forward()
        for prompt_input, expected_batch in [
            ("a cat", 1),
            (["a cat"], 1),
            (["a cat", "a dog"], 2),
        ]:
            prompt = prompt_input
            if isinstance(prompt, str):
                prompt = [prompt]
            assert len(prompt) == expected_batch

    @pytest.mark.cpu_only
    def test_negative_prompt_expansion(self):
        """Negative prompt is expanded to match batch_size."""
        # Simulate the negative prompt expansion logic from forward()
        for neg_input, batch_size, expected_len in [
            ("bad quality", 1, 1),
            ("bad quality", 3, 3),
            (["bad quality"], 3, 3),
            (["bad 1", "bad 2", "bad 3"], 3, 3),
        ]:
            negative_prompt = neg_input
            if isinstance(negative_prompt, str):
                neg_prompt_list = [negative_prompt] * batch_size
            else:
                neg_prompt_list = list(negative_prompt)
                if len(neg_prompt_list) == 1 and batch_size > 1:
                    neg_prompt_list = neg_prompt_list * batch_size
            assert len(neg_prompt_list) == expected_len

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_latent_shape_matches_batch(self):
        """Latents created from VideoLatentShape have correct batch dim."""
        from tensorrt_llm._torch.visual_gen.models.ltx2.ltx2_core.types import (
            VideoLatentShape,
            VideoPixelShape,
        )

        batch_size = 2
        pixel_shape = VideoPixelShape(batch=batch_size, frames=9, height=512, width=768, fps=24.0)
        video_shape = VideoLatentShape.from_pixel_shape(pixel_shape, latent_channels=128)
        latents = torch.randn(video_shape.to_torch_shape(), device="cuda", dtype=torch.float32)
        assert latents.shape[0] == batch_size


# ============================================================================
# Two-Stage Pipeline Unit Tests (no model loading required)
# ============================================================================


class TestTwoStageLoRAHelpers:
    """Test LoRA delta loading and application without checkpoints."""

    @pytest.mark.cpu_only
    def test_bf16_weight_snapshot_gate_uses_cuda_free_memory(self, monkeypatch):
        from tensorrt_llm._torch.visual_gen.models.ltx_common import _should_save_bf16_weights

        gib = 1024**3
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device=None: (116 * gib, 180 * gib))
        assert _should_save_bf16_weights()

        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device=None: (115 * gib, 180 * gib))
        assert not _should_save_bf16_weights()

        def _raise_mem_query_error(device=None):
            raise RuntimeError("mem_get_info failed")

        monkeypatch.setattr(torch.cuda, "mem_get_info", _raise_mem_query_error)
        assert not _should_save_bf16_weights()

        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        assert not _should_save_bf16_weights()

    @pytest.mark.cpu_only
    def test_bf16_weight_snapshot_saved_when_requested(self):
        from tensorrt_llm._torch.visual_gen.models.ltx_common import (
            _apply_lora_deltas,
            _restore_lora_state,
            _subtract_dense_lora_deltas,
        )

        linear = torch.nn.Linear(32, 32, bias=False).bfloat16()
        original_weight = linear.weight.data.clone()
        deltas = {"weight": torch.randn(32, 32) * 0.1}

        applied, saved_state, snapshot_required = _apply_lora_deltas(
            linear,
            deltas,
            sign=1.0,
            save_bf16_weights=True,
        )

        assert applied == 1
        assert snapshot_required == 1
        assert "weight" in saved_state
        assert torch.allclose(saved_state["weight"], original_weight)
        assert not torch.allclose(linear.weight.data, original_weight)

        removed = _subtract_dense_lora_deltas(linear, deltas, saved_state)
        assert removed == 0

        _restore_lora_state(linear, saved_state)
        assert torch.allclose(linear.weight.data, original_weight)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_apply_and_remove_deltas_bf16(self):
        """Merge then unmerge in BF16 should leave weights approximately unchanged."""
        from tensorrt_llm._torch.visual_gen.models.ltx_common import (
            _apply_lora_deltas,
            _subtract_dense_lora_deltas,
        )

        device = "cuda"
        linear = torch.nn.Linear(64, 64, bias=False).to(device).bfloat16()
        original_weight = linear.weight.data.clone()

        delta = torch.randn(64, 64, device=device) * 0.01
        deltas = {"weight": delta}

        applied, saved_state, snapshot_required = _apply_lora_deltas(linear, deltas, sign=1.0)
        assert applied == 1, "Expected one parameter to be modified"
        assert saved_state == {}, "BF16 weights should not be snapshotted by default"
        assert snapshot_required == 0
        assert not torch.allclose(linear.weight.data, original_weight), (
            "Weights should have changed after applying delta"
        )

        removed = _subtract_dense_lora_deltas(linear, deltas, saved_state)
        assert removed == 1, "Expected one dense parameter to be unmerged"
        drift = (linear.weight.data.float() - original_weight.float()).abs().max().item()
        assert drift < 0.05, f"bf16 merge/unmerge drift too large: {drift:.2e}"

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_apply_skips_missing_params(self):
        from tensorrt_llm._torch.visual_gen.models.ltx_common import _apply_lora_deltas

        device = "cuda"
        linear = torch.nn.Linear(8, 8, bias=False).to(device)
        original_weight = linear.weight.data.clone()

        deltas = {"nonexistent_param.weight": torch.randn(8, 8, device=device)}
        applied, _, snapshot_required = _apply_lora_deltas(linear, deltas, sign=1.0)
        assert applied == 0
        assert snapshot_required == 0
        assert torch.allclose(linear.weight.data, original_weight)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_multi_round_drift_bounded(self):
        """After N merge+unmerge rounds the drift stays bounded."""
        from tensorrt_llm._torch.visual_gen.models.ltx_common import (
            _apply_lora_deltas,
            _subtract_dense_lora_deltas,
        )

        device = "cuda"
        model = torch.nn.Linear(64, 64, bias=False).to(device).bfloat16()
        original = model.weight.data.clone()

        deltas = {"weight": torch.randn(64, 64, device=device) * 0.01}
        rounds = 10
        for _ in range(rounds):
            _, saved_state, snapshot_required = _apply_lora_deltas(model, deltas, sign=1.0)
            assert saved_state == {}, "BF16 weights should not be snapshotted by default"
            assert snapshot_required == 0
            _subtract_dense_lora_deltas(model, deltas, saved_state)

        drift = (model.weight.data.float() - original.float()).abs().max().item()
        assert drift < 0.1, f"bf16 drift after {rounds} rounds too large: {drift:.2e}"

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_fp32_state_not_saved_and_subtract_restores(self):
        """FP32 weights restore by subtraction, even when BF16 snapshots are enabled."""
        from tensorrt_llm._torch.visual_gen.models.ltx_common import (
            _apply_lora_deltas,
            _subtract_dense_lora_deltas,
        )

        device = "cuda"
        linear = torch.nn.Linear(32, 32, bias=False).to(device).float()
        original_weight = linear.weight.data.clone()

        deltas = {"weight": torch.randn(32, 32, device=device) * 0.1}
        _, saved_state, snapshot_required = _apply_lora_deltas(
            linear,
            deltas,
            sign=1.0,
            save_bf16_weights=True,
        )

        assert saved_state == {}, "FP32 weights should not use the BF16 snapshot path"
        assert snapshot_required == 0
        assert not torch.allclose(linear.weight.data, original_weight)

        removed = _subtract_dense_lora_deltas(linear, deltas, saved_state)
        assert removed == 1
        assert torch.allclose(linear.weight.data, original_weight), (
            "FP32 LoRA subtraction should restore weights"
        )


class TestTwoStageLoRAFileLoading:
    """Test LoRA loading from synthetic safetensors files."""

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_load_lora_deltas_shape(self):
        import tempfile

        import safetensors.torch

        from tensorrt_llm._torch.visual_gen.models.ltx_common import (
            load_lora_deltas as _load_lora_deltas,
        )

        device = "cuda"
        rank, in_f, out_f = 4, 16, 16
        tensors = {
            "model.diffusion_model.linear.weight.lora_A.weight": torch.randn(rank, in_f),
            "model.diffusion_model.linear.weight.lora_B.weight": torch.randn(out_f, rank),
        }
        with tempfile.NamedTemporaryFile(suffix=".safetensors", delete=False) as tmp:
            safetensors.torch.save_file(tensors, tmp.name)
            tmp_path = tmp.name

        try:
            module = torch.nn.Module()
            module.linear = torch.nn.Linear(in_f, out_f, bias=False)
            module = module.to(device)

            deltas = _load_lora_deltas(tmp_path, module, strength=1.0)
            assert "linear.weight" in deltas
            assert deltas["linear.weight"].shape == (out_f, in_f)
        finally:
            os.unlink(tmp_path)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_lora_alpha_scaling(self):
        """Verify alpha/rank scaling is applied correctly."""
        import tempfile

        import safetensors.torch

        from tensorrt_llm._torch.visual_gen.models.ltx_common import (
            load_lora_deltas as _load_lora_deltas,
        )

        rank, in_f, out_f = 4, 8, 8
        alpha_val = 8.0
        A = torch.randn(rank, in_f)
        B = torch.randn(out_f, rank)

        tensors = {
            "model.diffusion_model.w.lora_A.weight": A,
            "model.diffusion_model.w.lora_B.weight": B,
            "model.diffusion_model.w.alpha": torch.tensor(alpha_val),
        }
        with tempfile.NamedTemporaryFile(suffix=".safetensors", delete=False) as tmp:
            safetensors.torch.save_file(tensors, tmp.name)
            tmp_path = tmp.name

        try:
            module = torch.nn.Module()
            module.register_parameter("w", torch.nn.Parameter(torch.zeros(out_f, in_f)))

            deltas = _load_lora_deltas(tmp_path, module, strength=1.0)
            expected_scale = 1.0 * alpha_val / rank
            expected_delta = (B.float() @ A.float()) * expected_scale
            assert torch.allclose(deltas["w"], expected_delta, atol=1e-5), (
                "LoRA alpha scaling mismatch"
            )
        finally:
            os.unlink(tmp_path)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_lora_strength_scaling(self):
        """Verify strength parameter scales the delta correctly."""
        import tempfile

        import safetensors.torch

        from tensorrt_llm._torch.visual_gen.models.ltx_common import (
            load_lora_deltas as _load_lora_deltas,
        )

        rank, in_f, out_f = 4, 8, 8
        A = torch.randn(rank, in_f)
        B = torch.randn(out_f, rank)

        tensors = {
            "model.diffusion_model.w.lora_A.weight": A,
            "model.diffusion_model.w.lora_B.weight": B,
        }
        with tempfile.NamedTemporaryFile(suffix=".safetensors", delete=False) as tmp:
            safetensors.torch.save_file(tensors, tmp.name)
            tmp_path = tmp.name

        try:
            module = torch.nn.Module()
            module.register_parameter("w", torch.nn.Parameter(torch.zeros(out_f, in_f)))

            deltas_s1 = _load_lora_deltas(tmp_path, module, strength=1.0)
            deltas_s05 = _load_lora_deltas(tmp_path, module, strength=0.5)

            ratio = deltas_s1["w"] / deltas_s05["w"]
            assert torch.allclose(ratio, torch.full_like(ratio, 2.0), atol=1e-5), (
                "strength=1.0 should produce 2x the delta of strength=0.5"
            )
        finally:
            os.unlink(tmp_path)


@pytest.mark.cpu_only
class TestTwoStagePipelineVariantResolution:
    """Test that LTX2Pipeline.resolve_variant selects the correct class."""

    def test_resolve_variant_returns_two_stage_when_configured(self, monkeypatch):
        """When both upsampler and LoRA paths are set, resolve_variant returns TwoStages."""
        monkeypatch.delenv(LTX2_FORCE_ONE_STAGE_ENV, raising=False)
        from unittest.mock import MagicMock

        from tensorrt_llm._torch.visual_gen.models.ltx2.pipeline_ltx2 import LTX2Pipeline
        from tensorrt_llm._torch.visual_gen.models.ltx2.pipeline_ltx2_two_stages import (
            LTX2TwoStagesPipeline,
        )

        config = MagicMock()
        config.primary_pretrained_config._name_or_path = ""
        config.extra_attrs = {
            "spatial_upsampler_path": "/fake/upsampler.safetensors",
            "distilled_lora_path": "/fake/lora.safetensors",
        }

        result = LTX2Pipeline.resolve_variant(config)
        assert result is LTX2TwoStagesPipeline

    def test_resolve_variant_honors_force_one_stage_env(self, monkeypatch):
        """The env knob should prevent promotion even when two-stage paths exist."""
        from unittest.mock import MagicMock

        from tensorrt_llm._torch.visual_gen.models.ltx2.pipeline_ltx2 import LTX2Pipeline

        monkeypatch.setenv(LTX2_FORCE_ONE_STAGE_ENV, "1")
        config = MagicMock()
        config.primary_pretrained_config._name_or_path = ""
        config.extra_attrs = {
            "spatial_upsampler_path": "/fake/upsampler.safetensors",
            "distilled_lora_path": "/fake/lora.safetensors",
        }

        result = LTX2Pipeline.resolve_variant(config)
        assert result is LTX2Pipeline

    def test_resolve_variant_returns_base_without_two_stage_config(self):
        """Without upsampler/LoRA paths, resolve_variant returns base LTX2Pipeline."""
        from unittest.mock import MagicMock

        from tensorrt_llm._torch.visual_gen.models.ltx2.pipeline_ltx2 import LTX2Pipeline

        config = MagicMock()
        config.primary_pretrained_config._name_or_path = ""
        config.extra_attrs = {}

        result = LTX2Pipeline.resolve_variant(config)
        assert result is LTX2Pipeline

    def test_resolve_variant_requires_both_paths(self):
        """Only one of upsampler/LoRA paths should NOT trigger two-stage."""
        from unittest.mock import MagicMock

        from tensorrt_llm._torch.visual_gen.models.ltx2.pipeline_ltx2 import LTX2Pipeline

        config = MagicMock()
        config.primary_pretrained_config._name_or_path = ""
        config.extra_attrs = {"spatial_upsampler_path": "/fake/upsampler.safetensors"}

        result = LTX2Pipeline.resolve_variant(config)
        assert result is LTX2Pipeline


@pytest.mark.cpu_only
class TestLTX2ForceOneStageEnv:
    """Test force-one-stage env-var behavior during LTX2 variant selection."""

    def test_two_stage_auxiliary_paths_are_discovered_by_default(self, tmp_path, monkeypatch):
        from tensorrt_llm._torch.visual_gen.models.ltx2.pipeline_ltx2 import LTX2Pipeline
        from tensorrt_llm._torch.visual_gen.models.ltx2.pipeline_ltx2_two_stages import (
            LTX2TwoStagesPipeline,
        )

        monkeypatch.delenv(LTX2_FORCE_ONE_STAGE_ENV, raising=False)
        checkpoint_path = _write_minimal_ltx2_native_checkpoint(tmp_path)
        upsampler_path = checkpoint_path.parent / "ltx-2-spatial-upscaler-x2-1.0.safetensors"
        lora_path = checkpoint_path.parent / "ltx-2-19b-distilled-lora-384.safetensors"
        upsampler_path.touch()
        lora_path.touch()

        args = VisualGenArgs(model=str(checkpoint_path))
        config = DiffusionPipelineConfig.from_pretrained(str(checkpoint_path), args=args)

        assert LTX2Pipeline.resolve_variant(config) is LTX2TwoStagesPipeline
        assert config.extra_attrs["spatial_upsampler_path"] == str(upsampler_path)
        assert config.extra_attrs["distilled_lora_path"] == str(lora_path)

    def test_force_one_stage_env_skips_auto_discovery(self, tmp_path, monkeypatch):
        from tensorrt_llm._torch.visual_gen.models.ltx2.pipeline_ltx2 import LTX2Pipeline

        monkeypatch.setenv(LTX2_FORCE_ONE_STAGE_ENV, "1")
        checkpoint_path = _write_minimal_ltx2_native_checkpoint(tmp_path)
        upsampler_path = checkpoint_path.parent / "ltx-2-spatial-upscaler-x2-1.0.safetensors"
        lora_path = checkpoint_path.parent / "ltx-2-19b-distilled-lora-384.safetensors"
        upsampler_path.touch()
        lora_path.touch()

        args = VisualGenArgs(model=str(checkpoint_path))
        config = DiffusionPipelineConfig.from_pretrained(str(checkpoint_path), args=args)

        assert LTX2Pipeline.resolve_variant(config) is LTX2Pipeline
        assert "spatial_upsampler_path" not in config.extra_attrs
        assert "distilled_lora_path" not in config.extra_attrs

    def test_force_one_stage_env_prevents_promotion_with_explicit_auxiliary_paths(
        self, tmp_path, monkeypatch
    ):
        from tensorrt_llm._torch.visual_gen.models.ltx2.pipeline_ltx2 import LTX2Pipeline

        monkeypatch.setenv(LTX2_FORCE_ONE_STAGE_ENV, "1")
        checkpoint_path = _write_minimal_ltx2_native_checkpoint(tmp_path)

        args = VisualGenArgs(
            model=str(checkpoint_path),
            pipeline_config={
                "spatial_upsampler_path": "/fake/upsampler.safetensors",
                "distilled_lora_path": "/fake/lora.safetensors",
            },
        )
        config = DiffusionPipelineConfig.from_pretrained(str(checkpoint_path), args=args)

        assert config.extra_attrs["spatial_upsampler_path"] == "/fake/upsampler.safetensors"
        assert config.extra_attrs["distilled_lora_path"] == "/fake/lora.safetensors"
        assert LTX2Pipeline.resolve_variant(config) is LTX2Pipeline

    def test_cache_dit_config_prevents_promotion_with_explicit_auxiliary_paths(
        self, tmp_path, monkeypatch
    ):
        from tensorrt_llm._torch.visual_gen.models.ltx2.pipeline_ltx2 import LTX2Pipeline

        monkeypatch.delenv(LTX2_FORCE_ONE_STAGE_ENV, raising=False)
        checkpoint_path = _write_minimal_ltx2_native_checkpoint(tmp_path)

        args = VisualGenArgs(
            model=str(checkpoint_path),
            cache_config=CacheDiTConfig(),
            pipeline_config={
                "spatial_upsampler_path": "/fake/upsampler.safetensors",
                "distilled_lora_path": "/fake/lora.safetensors",
            },
        )
        config = DiffusionPipelineConfig.from_pretrained(str(checkpoint_path), args=args)

        assert config.cache_backend == "cache_dit"
        assert config.extra_attrs["spatial_upsampler_path"] == "/fake/upsampler.safetensors"
        assert config.extra_attrs["distilled_lora_path"] == "/fake/lora.safetensors"
        assert LTX2Pipeline.resolve_variant(config) is LTX2Pipeline


class TestTwoStageLoRALoadingOverlap:
    """Test two-stage LoRA load orchestration without loading checkpoints."""

    @pytest.mark.cpu_only
    def test_ltx2_publishes_only_complete_lora_cache(self) -> None:
        from concurrent.futures import Future
        from unittest.mock import patch

        from tensorrt_llm._torch.visual_gen.quantization.transformer_quant_dispatcher import (
            TransformerQuantDispatcher,
            TransformerQuantSchedule,
        )

        pipeline = object.__new__(ltx2_two_stages.LTX2TwoStagesPipeline)
        torch.nn.Module.__init__(pipeline)
        dispatcher = TransformerQuantDispatcher(TransformerQuantSchedule(linear=frozenset({0})))
        first = torch.nn.Linear(2, 2, bias=False)
        second = torch.nn.Linear(2, 2, bias=False)
        dispatcher.add(False, first)
        dispatcher.add(True, second)
        pipeline._transformer_quant_dispatchers = torch.nn.ModuleDict({"transformer": dispatcher})
        pipeline.transformer = first
        future = Future()
        future.set_result({"weight": torch.ones(2, 2)})
        args = (torch.device("cpu"), torch.float32, "", "lora", future)
        with (
            patch.object(second, "named_parameters", side_effect=torch.cuda.OutOfMemoryError),
            pytest.raises(torch.cuda.OutOfMemoryError),
        ):
            pipeline._load_two_stage_components(*args)
        assert pipeline._distilled_lora_weight_cache is None

        pipeline._load_two_stage_components(*args)
        cache = pipeline._distilled_lora_weight_cache
        assert cache is not None and cache.applied_count == 2
        originals = [model.weight.detach().clone() for model in (first, second)]
        cache.bind_merged()
        for model, original in zip((first, second), originals, strict=True):
            torch.testing.assert_close(model.weight, original + 1)
        cache.bind_original()
        for model, original in zip((first, second), originals, strict=True):
            torch.testing.assert_close(model.weight, original, rtol=0, atol=0)

    def test_load_standard_components_overlaps_lora_with_base_components(self, monkeypatch):
        from types import SimpleNamespace

        from tensorrt_llm._torch.visual_gen.models.ltx2 import pipeline_ltx2_two_stages
        from tensorrt_llm._torch.visual_gen.models.ltx2.pipeline_ltx2 import LTX2Pipeline
        from tensorrt_llm._torch.visual_gen.models.ltx2.pipeline_ltx2_two_stages import (
            LTX2TwoStagesPipeline,
        )

        events = []
        lora_deltas = {"linear.weight": torch.ones(1)}

        class FakeFuture:
            def result(self):
                events.append("lora_result")
                return lora_deltas

        class FakeExecutor:
            def __init__(self, max_workers):
                assert max_workers == 1

            def submit(self, fn, *args):
                events.append("lora_submit")
                assert fn is ltx_common.load_lora_deltas
                assert args == (
                    "/fake/lora.safetensors",
                    pipeline.transformer,
                    pipeline._TRANSFORMER_PREFIX,
                )
                return FakeFuture()

            def shutdown(self, wait=True):
                events.append(f"shutdown:{wait}")

        def fake_base_load(self, checkpoint_dir, device, skip_components=None, **kwargs):
            events.append("base_load")
            assert checkpoint_dir == "/fake/checkpoint"
            assert device == torch.device("cpu")

        monkeypatch.setattr(pipeline_ltx2_two_stages, "ThreadPoolExecutor", FakeExecutor)
        monkeypatch.setattr(
            pipeline_ltx2_two_stages,
            "_get_free_gpu_memory_gib",
            lambda device=None: None,
        )
        monkeypatch.setattr(LTX2Pipeline, "load_standard_components", fake_base_load)

        class FakeTransformer:
            def named_modules(self):
                return []

            def named_parameters(self):
                return []

        pipeline = LTX2TwoStagesPipeline.__new__(LTX2TwoStagesPipeline)
        pipeline.pipeline_config = SimpleNamespace(
            torch_dtype=torch.float32,
            extra_attrs={
                "distilled_lora_path": "/fake/lora.safetensors",
            },
        )
        pipeline.model_config = pipeline.pipeline_config
        pipeline.transformer = FakeTransformer()

        pipeline.load_standard_components("/fake/checkpoint", torch.device("cpu"))

        assert events == ["lora_submit", "base_load", "lora_result", "shutdown:True"]
        assert pipeline._distilled_lora_deltas is lora_deltas


class TestTwoStageUpsamplerBuildingBlocks:
    """Test upsampler components without checkpoints (random weights)."""

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_latent_upsampler_spatial_2x(self):
        """LatentUpsampler doubles spatial dims while preserving temporal."""
        from tensorrt_llm._torch.visual_gen.models.ltx2.ltx2_core.upsampler import LatentUpsampler

        device = "cuda"
        model = (
            LatentUpsampler(
                in_channels=16,
                mid_channels=32,
                num_blocks_per_stage=1,
                dims=3,
                spatial_upsample=True,
                temporal_upsample=False,
            )
            .to(device)
            .to(torch.bfloat16)
        )

        x = torch.randn(1, 16, 4, 8, 8, device=device, dtype=torch.bfloat16)
        with torch.no_grad():
            y = model(x)
        assert y.shape == (1, 16, 4, 16, 16), f"Expected (1,16,4,16,16), got {y.shape}"

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_latent_upsampler_configurator_default(self):
        """Default configurator creates 128-channel upsampler matching LTX-2 spec."""
        device = "cuda"
        model = LatentUpsamplerConfigurator.from_config({})
        model = model.to(device).to(torch.bfloat16)

        assert model.in_channels == 128
        assert model.mid_channels == 512

        x = torch.randn(1, 128, 2, 4, 4, device=device, dtype=torch.bfloat16)
        with torch.no_grad():
            y = model(x)
        assert y.shape == (1, 128, 2, 8, 8)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_upsample_video_helper(self):
        """upsample_video performs un-normalize → upsample → re-normalize."""
        from tensorrt_llm._torch.visual_gen.models.ltx2.ltx2_core.upsampler import (
            LatentUpsampler,
            upsample_video,
        )

        device = "cuda"
        ch = 16
        upsampler = (
            LatentUpsampler(
                in_channels=ch,
                mid_channels=32,
                num_blocks_per_stage=1,
                dims=3,
                spatial_upsample=True,
            )
            .to(device)
            .to(torch.bfloat16)
        )

        # Minimal mock of per-channel stats
        stats = torch.nn.Module()
        stats.register_buffer("std-of-means", torch.ones(ch, device=device))
        stats.register_buffer("mean-of-means", torch.zeros(ch, device=device))

        def _un_normalize(self, x):
            std = self.get_buffer("std-of-means").view(1, -1, 1, 1, 1).to(x)
            mean = self.get_buffer("mean-of-means").view(1, -1, 1, 1, 1).to(x)
            return x * std + mean

        def _normalize(self, x):
            std = self.get_buffer("std-of-means").view(1, -1, 1, 1, 1).to(x)
            mean = self.get_buffer("mean-of-means").view(1, -1, 1, 1, 1).to(x)
            return (x - mean) / std

        import types

        stats.un_normalize = types.MethodType(_un_normalize, stats)
        stats.normalize = types.MethodType(_normalize, stats)

        x = torch.randn(1, ch, 4, 8, 8, device=device, dtype=torch.bfloat16)
        with torch.no_grad():
            y = upsample_video(x, stats, upsampler)
        assert y.shape == (1, ch, 4, 16, 16), f"Expected (1,{ch},4,16,16), got {y.shape}"
        assert torch.isfinite(y).all(), "Output contains NaN/Inf"


class TestTwoStageFP4Helpers:
    """Test NVFP4 quantization helpers used in LoRA merge on quantized weights."""

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_pad_up(self):
        from tensorrt_llm._torch.visual_gen.models.ltx_common import _pad_up

        assert _pad_up(100, 128) == 128
        assert _pad_up(128, 128) == 128
        assert _pad_up(129, 128) == 256
        assert _pad_up(0, 128) == 0

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_fp8_scale_packed_detection(self):
        """_is_fp8_scale_packed distinguishes standard vs packed layouts."""
        from tensorrt_llm._torch.visual_gen.models.ltx_common import _is_fp8_scale_packed

        device = "cuda"
        # Standard float32 grid is NOT packed
        standard_scale = torch.randn(256, 4, device=device)
        assert not _is_fp8_scale_packed(standard_scale, 256, 512)

        # Wrong dtype is NOT packed
        wrong_dtype = torch.randn(256, 1, device=device, dtype=torch.float32)
        assert not _is_fp8_scale_packed(wrong_dtype, 256, 128)


# ============================================================================
# Two-Stage Pipeline Loading Tests (requires checkpoints)
# ============================================================================


@pytest.fixture
def ltx2_two_stage_assets_exist():
    """Resolve all two-stage assets (checkpoint + upsampler + LoRA), failing loudly if missing."""
    return SimpleNamespace(
        checkpoint=get_checkpoint(_LTX2_BF16_SUBDIR),
        upsampler=get_checkpoint(_LTX2_UPSAMPLER_SUBDIR),
        lora=get_checkpoint(_LTX2_LORA_SUBDIR),
    )


class TestLTX2CudaGraphSetup:
    def test_uses_pipeline_shared_pool(self):
        from tensorrt_llm._torch.visual_gen.models.ltx2.pipeline_ltx2 import LTX2Pipeline

        class TinyTransformer:
            def register_cuda_graph_extra_key_fns(self, runner):
                pass

            def forward(self, *args, **kwargs):
                return args, kwargs

        pipeline = object.__new__(LTX2Pipeline)
        pipeline.pipeline_config = DiffusionPipelineConfig(
            cuda_graph=CudaGraphConfig(enable=True),
            torch_compile=TorchCompileConfig(enable=False),
        )
        pipeline.transformer = TinyTransformer()
        pipeline._cuda_graph_runners = {}

        pipeline._setup_cuda_graphs()

        runner = pipeline._cuda_graph_runners["transformer"]
        assert runner._shared_pool is pipeline._cuda_graph_shared_pool


class TestLTX2TwoStageLoRAHelpers:
    """Test LTX-2 two-stage distilled LoRA helpers without model loading."""

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
    @pytest.mark.parametrize("use_cuda_graph", [False, True])
    def test_quant_refinement_keeps_native_nvfp4_lora_bf16_path(self, use_cuda_graph):
        from concurrent.futures import Future
        from unittest.mock import patch

        from test_common.visual_gen_quantization import (
            assert_quantization_routes,
            observe_quantization_paths,
        )

        from tensorrt_llm._torch.modules.linear import UnquantizedLinearMethod
        from tensorrt_llm._torch.visual_gen.config import DiffusionModelConfig
        from tensorrt_llm._torch.visual_gen.pipeline import BasePipeline
        from tensorrt_llm._torch.visual_gen.quantization import loader as weight_loader
        from tensorrt_llm._utils import get_sm_version
        from tensorrt_llm.visual_gen.args import LinearQuantConfig

        if get_sm_version() not in (100, 103):
            pytest.skip("Representative NVFP4 storage requires Blackwell")

        class Model(torch.nn.Module):
            def __init__(self, config):
                super().__init__()
                self.model_config = config
                self.proj = Linear(
                    128,
                    128,
                    bias=False,
                    dtype=torch.bfloat16,
                    quant_config=config.quant_config,
                    force_dynamic_quantization=config.force_dynamic_quantization,
                )

            def post_load_weights(self):
                self.proj.post_load_weights()

            def register_cuda_graph_extra_key_fns(self, runner):
                pass

            def forward(self, inputs):
                return self.proj(inputs)

        class Pipeline(BasePipeline):
            def _init_transformer(self):
                self.transformer = Model(self.pipeline_config.model_configs["transformer"])

            def load_weights(self, weights):
                assert isinstance(self.transformer, Model)
                weight_loader.DynamicLinearWeightLoader(
                    self.transformer.model_config
                ).load_linear_weights(
                    self.transformer.proj,
                    "proj",
                    [{"weight": weights}],
                )

        config = DiffusionPipelineConfig(
            cuda_graph=CudaGraphConfig(enable=use_cuda_graph),
            model_configs={
                "transformer": DiffusionModelConfig(
                    component_name="transformer",
                    quant_config=LinearQuantConfig(quant_algo="NVFP4", ignore_steps=[0]),
                    dynamic_weight_quant=True,
                    force_dynamic_quantization=True,
                )
            },
        )
        with torch.device("cuda"):
            pipeline = Pipeline(config)
            weights = torch.randn(128, 128, dtype=torch.bfloat16)
        pipeline.load_transformer_quant_weights(weights)
        pipeline._assert_cuda_graph_safe_lora_bindings = lambda: None
        assert isinstance(pipeline.transformer, Model)
        original = pipeline.transformer.proj.weight.detach().clone()
        original_method = pipeline.transformer.proj.quant_method
        future = Future()
        future.set_result({"proj.weight": torch.full_like(weights, 0.125)})
        with patch.object(
            weight_loader,
            "quantize_nvfp4",
            side_effect=AssertionError("LoRA must keep merged BF16"),
        ):
            ltx2_two_stages.LTX2TwoStagesPipeline._load_two_stage_components(
                pipeline, torch.device("cuda"), torch.bfloat16, "", "lora", future
            )
        dispatcher = pipeline._transformer_quant_dispatchers["transformer"]
        inputs = torch.randn(1, 128, dtype=torch.bfloat16, device="cuda")
        cache = pipeline._distilled_lora_weight_cache
        assert isinstance(cache, ltx_common.PersistentLoRAWeightCache)
        cache.bind_merged()
        try:
            with (
                torch.inference_mode(),
                observe_quantization_paths(dispatcher, device_only=use_cuda_graph) as trace,
            ):
                for _ in range(2):
                    with pipeline.transformer_quant_stage(ignore_steps_offset=0):
                        cache.bind_merged()
                        try:
                            for step in range(2):
                                pipeline._publish_denoise_step((step, 2))
                                trace.step = step
                                assert isinstance(pipeline.transformer, Model)
                                projection = pipeline.transformer.proj
                                assert type(projection.quant_method) is UnquantizedLinearMethod
                                assert projection.weight.dtype == torch.bfloat16
                                assert projection.weight.shape == weights.shape
                                if use_cuda_graph:
                                    for _ in range(4):
                                        pipeline.transformer(inputs)
                                    trace.reset()
                                pipeline.transformer(inputs)
                                if use_cuda_graph:
                                    assert trace.device_counts is not None
                                    assert trace.device_counts.cpu().tolist() == [1, 0, 0, 0]
                            pipeline._publish_denoise_step(None)
                        finally:
                            cache.bind_original()
                    assert pipeline.transformer.proj.quant_method is original_method
                    assert torch.equal(pipeline.transformer.proj.weight, original)
            if use_cuda_graph:
                runners = [
                    runner
                    for name, runner in pipeline._cuda_graph_runners.items()
                    if name.startswith("transformer_")
                ]
                assert len(runners) == 2 and all(runner.graphs for runner in runners)
            else:
                assert_quantization_routes(
                    trace, {(step, "proj", "linear"): "bf16" for step in range(2)}
                )
        finally:
            for runner in pipeline._cuda_graph_runners.values():
                runner.clear()

    @pytest.mark.cpu_only
    @pytest.mark.parametrize("with_lora", [False, True])
    def test_step_ignore_reuses_native_stage_weights_topology_and_request_inputs(
        self, with_lora, tmp_path
    ):
        from concurrent.futures import Future
        from unittest.mock import patch

        from safetensors.torch import save_file
        from test_common.visual_gen_quantization import ToyDiT, ToyDiTBlock

        from tensorrt_llm._torch.visual_gen.config import DiffusionModelConfig
        from tensorrt_llm._torch.visual_gen.mapping import VisualGenMapping
        from tensorrt_llm._torch.visual_gen.pipeline import BasePipeline
        from tensorrt_llm.visual_gen.args import QuantAttentionConfig, RuntimeLoRAConfig

        class Model(ToyDiT):
            def __init__(self, config):
                super().__init__(block_count=1, model_config=config)
                self._has_stage2 = True
                self._sharder_s2 = SimpleNamespace(size=1)
                self.topology = "base"

            def set_ulysses_topology(self, *, is_stage2):
                self.topology = "refinement" if is_stage2 else "base"

            def prepare_text_cache(self):
                return self.topology, id(self)

        class Pipeline(ltx2_two_stages.LTX2TwoStagesPipeline):
            def _init_transformer(self):
                self.transformer = Model(self.pipeline_config.model_configs["transformer"])

            def _get_per_channel_statistics(self):
                return None

        pipeline = object.__new__(Pipeline)
        BasePipeline.__init__(
            pipeline,
            DiffusionPipelineConfig(
                cuda_graph=CudaGraphConfig(enable=False),
                visual_gen_mapping=VisualGenMapping(world_size=1, rank=0),
                model_configs={
                    "transformer": DiffusionModelConfig(
                        component_name="transformer",
                        attention=AttentionConfig(
                            backend="CUTEDSL",
                            quant_attention_config=QuantAttentionConfig(
                                qk_dtype="nvfp4",
                                v_dtype="fp8",
                                ignore_steps=[0, 9],
                            ),
                        ),
                    )
                },
            ),
        )
        base_models = [model for _, model in pipeline.transformer_quant_models()]
        for model in base_models:
            model.eval()
        assert len(base_models) == 1
        adapter = tmp_path / "runtime-lora.safetensors"
        save_file(
            {
                "blocks.0.linear.lora_A.weight": torch.ones(1, 128),
                "blocks.0.linear.lora_B.weight": torch.full((128, 1), 0.0625),
            },
            str(adapter),
        )
        pipeline.pipeline_config.runtime_lora = RuntimeLoRAConfig(path=str(adapter))
        assert isinstance(pipeline.transformer, Model)
        runtime_block = pipeline.transformer.blocks[0]
        assert isinstance(runtime_block, ToyDiTBlock)
        before_runtime_lora = runtime_block.linear.weight.detach().clone()
        pipeline._setup_runtime_lora()
        original = runtime_block.linear.weight.detach().clone()
        assert not torch.equal(original, before_runtime_lora)
        delta = torch.full_like(original, 0.125)
        future = Future()
        future.set_result({"blocks.0.linear.weight": delta})
        ltx2_two_stages.LTX2TwoStagesPipeline._load_two_stage_components(
            pipeline,
            torch.device("cpu"),
            torch.bfloat16,
            "",
            "lora" if with_lora else "",
            future,
        )
        assert not pipeline._transformer_quant_dispatchers
        assert [model for _, model in pipeline.transformer_quant_models()] == base_models
        primary_model = base_models[0]
        assert isinstance(primary_model, Model)
        primary_block = primary_model.blocks[0]
        assert isinstance(primary_block, ToyDiTBlock)
        stage1_weight = primary_block.linear.weight
        cache = pipeline._distilled_lora_weight_cache
        assert (cache.applied_count if cache is not None else 0) == int(with_lora)
        pipeline.scheduler = SimpleNamespace(timesteps=torch.arange(8))
        pipeline.spatial_upsampler = torch.nn.Identity()
        latents = torch.zeros(1, 1, 1, 1, 1)

        def stage1(**kwargs):
            assert pipeline._quant_ignore_step_offset == 0
            assert all(model.topology == "base" for model in base_models)
            assert torch.equal(stage1_weight, original)
            return ltx2_two_stages.PipelineOutput(video=latents)

        def stage2(**kwargs):
            assert pipeline._quant_ignore_step_offset == 8
            assert pipeline._lora_cuda_graph_state == "merged"
            assert all(model.topology == "refinement" for model in base_models)
            caches = pipeline.prepare_transformer_inputs("prepare_text_cache")
            for _ in pipeline._profile_denoise_steps(range(3)):
                assert pipeline.resolve_transformer_inputs(caches) == (
                    "refinement",
                    id(pipeline.transformer),
                )
                assert isinstance(pipeline.transformer, Model)
                active_block = pipeline.transformer.blocks[0]
                assert isinstance(active_block, ToyDiTBlock)
                weight = active_block.linear.weight
                assert torch.equal(weight, original + delta if with_lora else original)
            if fail:
                raise RuntimeError("refinement failed")
            return latents, None

        with (
            patch.object(ltx2_two_stages.LTX2Pipeline, "forward", side_effect=stage1),
            patch.object(pipeline, "_refinement_denoise", side_effect=stage2),
            patch.object(ltx2_two_stages, "upsample_video", return_value=latents),
            patch.object(ltx2_two_stages, "_should_save_bf16_weights", return_value=False),
        ):
            for fail in (False, True, False):
                if fail:
                    with pytest.raises(RuntimeError, match="refinement failed"):
                        pipeline.forward(prompt="test", seed=0, output_type="latent")
                else:
                    pipeline.forward(prompt="test", seed=0, output_type="latent")
                if cache is not None:
                    assert cache._bound_state == "original"
                assert all(model.topology == "base" for model in base_models)
                assert pipeline._quant_ignore_step_offset == 0
                assert pipeline._lora_cuda_graph_state == "original"
                assert isinstance(pipeline.transformer, Model)
                restored_block = pipeline.transformer.blocks[0]
                assert isinstance(restored_block, ToyDiTBlock)
                assert torch.equal(restored_block.linear.weight, original)

    def test_bf16_snapshot_gate_uses_preload_memory(self, monkeypatch):
        """Pre-load memory is the whole-pipeline budget and wins over current memory."""
        queried_devices = []

        def fake_get_free_gpu_memory_gib(device=None):
            queried_devices.append(device)
            return 1.0

        monkeypatch.setattr(
            ltx_common,
            "_get_free_gpu_memory_gib",
            fake_get_free_gpu_memory_gib,
        )

        assert ltx_common._should_save_bf16_weights(
            device="cuda:1",
            preload_free_gib=120.0,
            threshold_gib=115.0,
        )
        assert not ltx_common._should_save_bf16_weights(
            device="cuda:1",
            preload_free_gib=110.0,
            threshold_gib=115.0,
        )
        assert queried_devices == []

    def test_bf16_snapshot_gate_fallback_passes_device(self, monkeypatch):
        """Fallback free-memory query must target the transformer's CUDA device."""
        queried_devices = []

        def fake_get_free_gpu_memory_gib(device=None):
            queried_devices.append(device)
            return 116.0

        monkeypatch.setattr(
            ltx_common,
            "_get_free_gpu_memory_gib",
            fake_get_free_gpu_memory_gib,
        )

        assert ltx_common._should_save_bf16_weights(
            device="cuda:1",
            preload_free_gib=None,
            threshold_gib=115.0,
        )
        assert queried_devices == ["cuda:1"]

    def test_two_stage_cuda_graph_key_includes_lora_state(self):
        """No (lora_state, topology) combination may share a CUDA graph key.

        Red/green matrix over the states production visits — (original,
        default) for stage 1 and (merged, stage2) for stage 2 — plus the
        off-diagonal combinations, proving both key dimensions isolate
        independently.
        """
        state = {"lora": "original", "topology": "default"}
        runner = ltx2_two_stages._LTX2TwoStageCUDAGraphRunner(
            ltx2_two_stages.CUDAGraphRunnerConfig(use_cuda_graph=True),
            lambda: state["lora"],
            lambda: state["topology"],
        )

        keys = {}
        for lora in ("original", "merged"):
            for topology in ("default", "stage2"):
                state["lora"], state["topology"] = lora, topology
                keys[(lora, topology)] = runner.get_graph_key(torch.empty(1, 2))

        assert len(set(keys.values())) == 4, "graph keys shared across states"
        for (lora, topology), key in keys.items():
            assert key[-2] == ("ltx2_two_stage_lora_state", lora)
            assert key[-1] == ("ltx2_two_stage_topology", topology)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_run_warmup_precaptures_both_topologies(self):
        """The production warmup entrypoint (_run_warmup) pre-captures one
        graph per topology; a repeat warmup-shaped request performs zero new
        captures. forward is stubbed to model the two-stage boundary, but the
        driver is the real inherited _run_warmup."""

        class TinyTransformer:
            def __init__(self):
                self.lin = torch.nn.Linear(8, 8, device="cuda")
                self.active_topology = "default"
                self.device = "cuda"

            def forward(self, x):
                return self.lin(x)

            def register_cuda_graph_extra_key_fns(self, runner):
                self.registered_runner = runner

        pipeline = object.__new__(ltx2_two_stages.LTX2TwoStagesPipeline)
        # __init__ is bypassed here; BasePipeline.device now reads self._device
        # (set in __init__), so initialize it explicitly for the warmup path.
        pipeline._device = torch.device("cuda")
        pipeline.pipeline_config = DiffusionPipelineConfig(
            cuda_graph=CudaGraphConfig(enable=True),
            torch_compile=TorchCompileConfig(enable=False),
        )
        pipeline.transformer = TinyTransformer()
        pipeline._cuda_graph_runners = {}
        pipeline._setup_cuda_graphs()
        runner = pipeline._cuda_graph_runners["transformer"]

        x = torch.randn(2, 8, device="cuda")

        def fake_forward(*args, **kwargs):
            assert isinstance(pipeline.transformer, TinyTransformer)
            for topology in ("default", "stage2"):
                pipeline.transformer.active_topology = topology
                pipeline.transformer.forward(x)

        pipeline.forward = fake_forward

        ltx2_two_stages.LTX2TwoStagesPipeline._run_warmup(pipeline, 512, 768, 121, 2)
        assert sorted(key[-1] for key in runner.graphs) == [
            ("ltx2_two_stage_topology", "default"),
            ("ltx2_two_stage_topology", "stage2"),
        ]

        captures = []
        original_capture = runner.capture
        runner.capture = lambda *a, **k: (captures.append(a), original_capture(*a, **k))
        ltx2_two_stages.LTX2TwoStagesPipeline._run_warmup(pipeline, 512, 768, 121, 2)
        assert not captures, "post-warmup request re-captured a graph"
        assert len(runner.graphs) == 2

    @pytest.mark.cpu_only
    @pytest.mark.parametrize(
        "pipeline_class", [ltx2_two_stages.LTX2TwoStagesPipeline, LTX23TwoStagesPipeline]
    )
    def test_two_stage_exclusions_preserve_local_step_metadata(
        self,
        pipeline_class: type[ltx2_two_stages.LTX2TwoStagesPipeline] | type[LTX23TwoStagesPipeline],
    ) -> None:
        from test_common.visual_gen_quantization import ToyDiT

        from tensorrt_llm._torch.visual_gen.config import DiffusionModelConfig
        from tensorrt_llm._torch.visual_gen.pipeline import BasePipeline
        from tensorrt_llm._torch.visual_gen.quantization.transformer_quant_dispatcher import (
            TransformerQuantSchedule,
        )
        from tensorrt_llm.visual_gen.args import LinearQuantConfig, QuantAttentionConfig

        class Pipeline(pipeline_class):
            def _init_transformer(self) -> None:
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
                        selected = pipeline.transformer
                        assert isinstance(selected, ToyDiT)
                        model_config = selected.model_config
                        assert model_config.attention_metadata_state is not None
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

    def test_two_stage_forward_rejects_indivisible_stage2_tokens(self):
        """forward() fails fast at request entry when the full-resolution token
        count does not divide the stage-2 seq-plane size."""
        lat = ltx2_two_stages.VideoLatentShape.from_pixel_shape(
            ltx2_two_stages.VideoPixelShape(batch=1, frames=121, height=512, width=768, fps=24.0)
        )
        tokens = lat.frames * lat.height * lat.width
        bad_size = next(s for s in (7, 11, 13) if tokens % s != 0)

        pipeline = object.__new__(ltx2_two_stages.LTX2TwoStagesPipeline)
        pipeline.transformer = SimpleNamespace(
            _has_stage2=True,
            _sharder_s2=SimpleNamespace(size=bad_size),
        )

        with pytest.raises(ValueError, match="not divisible by the stage-2"):
            pipeline.forward(prompt="x", seed=0, height=512, width=768, num_frames=121)

    def test_two_stage_cuda_graph_setup_uses_pipeline_config(self):
        """CUDA graph setup runs before the two-stage model_config is assigned."""

        class TinyTransformer:
            registered_runner = None

            def forward(self, *args, **kwargs):
                return args, kwargs

            def register_cuda_graph_extra_key_fns(self, runner):
                self.registered_runner = runner

        pipeline = object.__new__(ltx2_two_stages.LTX2TwoStagesPipeline)
        pipeline.pipeline_config = DiffusionPipelineConfig(
            cuda_graph=CudaGraphConfig(enable=True),
            torch_compile=TorchCompileConfig(enable=False),
        )
        pipeline.transformer = TinyTransformer()
        pipeline._cuda_graph_runners = {}

        assert not hasattr(pipeline, "model_config")

        pipeline._setup_cuda_graphs()

        runner = pipeline._cuda_graph_runners["transformer"]
        assert isinstance(runner, ltx2_two_stages._LTX2TwoStageCUDAGraphRunner)
        assert runner._shared_pool is pipeline._cuda_graph_shared_pool
        assert runner._lora_state_getter() == "original"
        # Same contract as the single-stage pipeline: the transformer's extra
        # CUDA-graph keys (skip-softmax / Sol-Attn phase) must be registered.
        assert isinstance(pipeline.transformer, TinyTransformer)
        assert pipeline.transformer.registered_runner is runner
        assert pipeline.transformer.forward.__wrapped__.__self__ is pipeline.transformer

    def test_two_stage_cuda_graph_setup_keys_sparse_phase(self):
        """Dense and sparse SOL phases must never reuse one CUDA graph."""
        from tensorrt_llm._torch.visual_gen.config import DiffusionModelConfig
        from tensorrt_llm._torch.visual_gen.models.ltx2.ltx2_core.modality import Modality
        from tensorrt_llm._torch.visual_gen.models.modeling import BaseDiffusionModel
        from tensorrt_llm.visual_gen.args import SolAttentionConfig

        class TinySolTransformer(BaseDiffusionModel):
            def __init__(self):
                super().__init__(
                    DiffusionModelConfig(
                        attention=AttentionConfig(
                            backend="TRTLLM",
                            sparse_attention_config=SolAttentionConfig(disabled_until_timestep=0.6),
                        )
                    )
                )
                self.active_topology = "default"

            def forward(self, video, audio, *, text_cache, timestep=None, step_index=None):
                del audio, text_cache, timestep, step_index
                return video.latent, None

        pipeline = object.__new__(ltx2_two_stages.LTX2TwoStagesPipeline)
        torch.nn.Module.__init__(pipeline)
        pipeline.pipeline_config = DiffusionPipelineConfig(
            cuda_graph=CudaGraphConfig(enable=True),
            torch_compile=TorchCompileConfig(enable=False),
        )
        pipeline.transformer = TinySolTransformer()
        pipeline._cuda_graph_runners = {}
        pipeline._setup_cuda_graphs()
        runner = pipeline._cuda_graph_runners["transformer"]

        captured_keys = []

        def fake_capture(key, fn, args, kwargs):
            del fn, args, kwargs
            captured_keys.append(key)
            runner.graphs[key] = object()

        runner.capture = fake_capture
        runner.replay = lambda key, args, kwargs: key

        video = Modality(
            latent=torch.empty(1, 2, 4),
            timesteps=torch.tensor([0.5]),
            positions=torch.empty(1, 3, 2),
            context=torch.empty(1, 3, 4),
        )

        def run(timestep, step_index):
            return pipeline.transformer(
                video=video,
                audio=None,
                text_cache=None,
                timestep=torch.tensor([timestep]),
                step_index=step_index,
            )

        dense_key = run(0.8, 0)
        sparse_key = run(0.2, 1)
        dense_replay_key = run(0.8, 2)

        assert "sparse_attn_phase" in runner._extra_key_fns
        assert ("sparse_attn_phase", 0) in dense_key
        assert ("sparse_attn_phase", 1) in sparse_key
        assert dense_key != sparse_key
        assert dense_replay_key == dense_key
        assert captured_keys == [dense_key, sparse_key]

    def test_cuda_graph_rejects_nonpersistent_lora_bindings(self):
        """CUDA graph is valid only when distilled LoRA uses persistent bindings."""
        pipeline = object.__new__(ltx2_two_stages.LTX2TwoStagesPipeline)
        pipeline.pipeline_config = SimpleNamespace(
            cuda_graph=SimpleNamespace(enable=True),
        )
        pipeline._distilled_lora_deltas = {"proj.weight": torch.ones(1)}
        pipeline._distilled_lora_weight_cache = None

        with pytest.raises(RuntimeError, match="requires persistent LoRA weights"):
            pipeline._assert_cuda_graph_safe_lora_bindings()

        pipeline._distilled_lora_weight_cache = object()
        pipeline._assert_cuda_graph_safe_lora_bindings()

        pipeline.pipeline_config.cuda_graph.enable = False
        pipeline._distilled_lora_weight_cache = None
        pipeline._assert_cuda_graph_safe_lora_bindings()

    def test_persistent_bf16_cache_reuses_weight_storage(self):
        """Persistent BF16 cache swaps between the same original and merged tensors."""

        class TinyModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(
                    torch.tensor(
                        [[1.0, 2.0], [3.0, 4.0]],
                        dtype=torch.bfloat16,
                    )
                )

        module = TinyModule()
        original = module.weight.detach().clone()
        delta = torch.full_like(module.weight, 0.5)

        cache = ltx_common.PersistentLoRAWeightCache.build(
            module,
            {"weight": delta},
        )
        assert cache.applied_count == 1
        assert cache.precision_counts() == {"bf16": 1}

        original_ptr = module.weight.data_ptr()
        cache.bind_merged()
        merged_ptr = module.weight.data_ptr()
        assert merged_ptr != original_ptr
        assert torch.allclose(module.weight, original + delta)

        cache.bind_original()
        assert module.weight.data_ptr() == original_ptr
        assert torch.equal(module.weight, original)

        cache.bind_merged()
        assert module.weight.data_ptr() == merged_ptr
        assert torch.allclose(module.weight, original + delta)

        cache.bind_original()
        assert module.weight.data_ptr() == original_ptr
        assert torch.equal(module.weight, original)

    def test_persistent_fp8_cache_reuses_weight_and_scale_storage(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Persistent FP8 cache swaps both quantized weight and scale storage."""

        class TinyModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.proj = torch.nn.Module()
                bf16_weight = torch.tensor(
                    [[1.0, 2.0], [3.0, 4.0]],
                    dtype=torch.bfloat16,
                )
                weight_scale = torch.tensor(0.25, dtype=torch.float32)
                self.proj.weight = torch.nn.Parameter(
                    (bf16_weight.float() / weight_scale).to(torch.float8_e4m3fn),
                    requires_grad=False,
                )
                self.proj.weight_scale = torch.nn.Parameter(
                    weight_scale,
                    requires_grad=False,
                )

        module = TinyModule()
        original_weight = module.proj.weight.detach().clone()
        original_scale = module.proj.weight_scale.detach().clone()
        original_bf16 = ltx_common._dequantize_fp8_weight(
            original_weight,
            original_scale,
        )
        delta = torch.full((2, 2), 0.5, dtype=torch.bfloat16)

        dequantize = ltx_common._dequantize_fp8_weight
        requantize = ltx_common._requantize_fp8_weight

        def verify_requantize(
            weight: torch.Tensor, **kwargs: bool
        ) -> tuple[torch.Tensor, torch.Tensor]:
            """Require LoRA addition to use the selected dtype before FP8 quantization."""
            assert weight.dtype == torch.float32
            return requantize(weight, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(
                ltx_common,
                "_dequantize_fp8_weight",
                lambda *args, **kwargs: dequantize(*args, **kwargs).float(),
            )
            patch.setattr(ltx_common, "_requantize_fp8_weight", verify_requantize)
            cache = ltx_common.PersistentLoRAWeightCache.build(
                module,
                {"proj.weight": delta},
            )
        assert cache.applied_count == 1
        assert cache.precision_counts() == {"fp8": 1}

        original_weight_ptr = module.proj.weight.data_ptr()
        original_scale_ptr = module.proj.weight_scale.data_ptr()
        cache.bind_merged()
        merged_weight_ptr = module.proj.weight.data_ptr()
        merged_scale_ptr = module.proj.weight_scale.data_ptr()
        assert merged_weight_ptr != original_weight_ptr
        assert merged_scale_ptr != original_scale_ptr
        assert module.proj.weight.dtype == torch.float8_e4m3fn
        merged_bf16 = ltx_common._dequantize_fp8_weight(
            module.proj.weight,
            module.proj.weight_scale,
        )
        assert torch.allclose(
            merged_bf16,
            original_bf16 + delta,
            atol=1e-1,
            rtol=1e-1,
        )

        cache.bind_original()
        assert module.proj.weight.data_ptr() == original_weight_ptr
        assert module.proj.weight_scale.data_ptr() == original_scale_ptr
        assert torch.equal(module.proj.weight, original_weight)
        assert torch.equal(module.proj.weight_scale, original_scale)

        cache.bind_merged()
        assert module.proj.weight.data_ptr() == merged_weight_ptr
        assert module.proj.weight_scale.data_ptr() == merged_scale_ptr

        cache.bind_original()
        assert module.proj.weight.data_ptr() == original_weight_ptr
        assert module.proj.weight_scale.data_ptr() == original_scale_ptr

    @pytest.mark.parametrize("requantize_fp4", [False, True])
    def test_persistent_fp4_cache_binds_merged_state_and_restores_storage(
        self, monkeypatch: pytest.MonkeyPatch, requantize_fp4: bool
    ) -> None:
        """FP4 cache preserves the default BF16 path and supports quantized merged state."""

        class TinyModule(torch.nn.Module):
            def __init__(self):
                """Create a packed NVFP4 Linear with independently tracked scale storage."""
                super().__init__()
                self.linear = Linear(
                    2,
                    2,
                    bias=False,
                    dtype=torch.bfloat16,
                    skip_create_weights_in_init=True,
                    reduce_output=False,
                )
                self.linear.weight = torch.nn.Parameter(
                    torch.zeros((2, 1), dtype=torch.uint8),
                    requires_grad=False,
                )
                self.linear.weight_scale = torch.nn.Parameter(
                    torch.ones((128, 4), dtype=torch.uint8),
                    requires_grad=False,
                )
                self.linear.weight_scale_2 = torch.nn.Parameter(
                    torch.ones((), dtype=torch.float32),
                    requires_grad=False,
                )
                self.linear.alpha = torch.nn.Parameter(torch.tensor(2.0), requires_grad=False)
                self.linear.quant_method = object()

        module = TinyModule()
        original_quant_method = module.linear.quant_method
        original_weight_ptr = module.linear.weight.data_ptr()
        original_weight = module.linear.weight.detach().clone()
        delta = torch.full((2, 2), 0.5, dtype=torch.bfloat16)
        original_scale_ptr = module.linear.weight_scale.data_ptr()
        original_scale_2_ptr = module.linear.weight_scale_2.data_ptr()
        original_alpha_ptr = module.linear.alpha.data_ptr()

        def fake_dequantize_fp4_weight(
            packed_weight,
            interleaved_scale,
            weight_scale_2,
            out_features,
            in_features,
        ):
            assert packed_weight.data_ptr() == original_weight_ptr
            assert out_features == 2
            assert in_features == 2
            return torch.ones((2, 2), dtype=torch.bfloat16)

        monkeypatch.setattr(
            ltx_common,
            "_dequantize_fp4_weight",
            fake_dequantize_fp4_weight,
        )

        def fake_requantize_fp4_weight(
            weight: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            """Check the BF16 LoRA merge before returning known NVFP4 weights and scales."""
            assert requantize_fp4
            assert weight.dtype == torch.bfloat16
            assert torch.equal(weight, torch.ones_like(delta) + delta)
            return (
                torch.full((2, 1), 3, dtype=torch.uint8),
                torch.full((128, 4), 2, dtype=torch.uint8),
                torch.tensor(0.25, dtype=torch.float32),
            )

        monkeypatch.setattr(ltx_common, "_requantize_fp4_weight", fake_requantize_fp4_weight)
        cache = ltx_common.PersistentLoRAWeightCache.build(
            module,
            {"linear.weight": delta},
            requantize_fp4=requantize_fp4,
        )
        assert cache.applied_count == 1
        assert cache.precision_counts() == {"fp4": 1}

        cache.bind_merged()
        merged_weight_ptr = module.linear.weight.data_ptr()
        assert merged_weight_ptr != original_weight_ptr
        if requantize_fp4:
            assert module.linear.weight.dtype == torch.uint8
            assert torch.equal(module.linear.weight, torch.full_like(original_weight, 3))
            assert module.linear.quant_method is original_quant_method
            assert torch.all(module.linear.weight_scale == 2)
            assert module.linear.weight_scale_2.item() == 0.25
            assert module.linear.alpha.item() == 0.5
            assert module.linear.weight_scale.data_ptr() != original_scale_ptr
            assert module.linear.weight_scale_2.data_ptr() != original_scale_2_ptr
            assert module.linear.alpha.data_ptr() != original_alpha_ptr
        else:
            assert module.linear.weight.dtype == torch.bfloat16
            assert torch.equal(module.linear.weight, torch.ones_like(delta) + delta)
            assert isinstance(module.linear.quant_method, ltx_common.UnquantizedLinearMethod)

        cache.bind_original()
        assert module.linear.weight.data_ptr() == original_weight_ptr
        assert torch.equal(module.linear.weight, original_weight)
        assert module.linear.quant_method is original_quant_method
        assert module.linear.weight_scale.data_ptr() == original_scale_ptr
        assert module.linear.weight_scale_2.data_ptr() == original_scale_2_ptr
        assert module.linear.alpha.data_ptr() == original_alpha_ptr
        assert module.linear.weight_scale_2.item() == 1.0
        assert module.linear.alpha.item() == 2.0

        cache.bind_merged()
        assert module.linear.weight.data_ptr() == merged_weight_ptr
        cache.bind_original()
        assert module.linear.weight.data_ptr() == original_weight_ptr

    def test_apply_lora_deltas_rolls_back_dense_weights_on_failure(self):
        """A later merge failure must not leave earlier dense weights LoRA-merged."""

        class TinyModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.good = torch.nn.Parameter(
                    torch.tensor(
                        [[1.0, 2.0], [3.0, 4.0]],
                        dtype=torch.bfloat16,
                    )
                )
                self.bad = torch.nn.Parameter(torch.zeros((2, 1), dtype=torch.bfloat16))

        module = TinyModule()
        original_good = module.good.detach().clone()
        deltas = {
            "good": torch.full_like(module.good, 0.5),
            "bad": torch.ones((2, 2), dtype=torch.bfloat16),
        }

        with pytest.raises(RuntimeError, match=r"missing bad\.weight_scale"):
            ltx_common._apply_lora_deltas(
                module,
                deltas,
                sign=1.0,
                save_bf16_weights=False,
            )

        assert torch.equal(module.good, original_good)

    @pytest.mark.cpu_only
    def test_persistent_cache_releases_cpu_deltas_and_cleanup_frees_merged_weights(self):
        """Building a non-empty persistent cache clears CPU deltas, and cleanup() frees merged weights."""
        from concurrent.futures import Future
        from unittest.mock import patch

        class TinyModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(
                    torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.bfloat16)
                )

        pipeline = object.__new__(ltx2_two_stages.LTX2TwoStagesPipeline)
        torch.nn.Module.__init__(pipeline)
        pipeline.pipeline_config = SimpleNamespace(cuda_graph=SimpleNamespace(enable=False))
        pipeline.model_config = pipeline.pipeline_config
        pipeline.transformer = TinyModule()
        pipeline._transformer_quant_dispatchers = {}

        original_weight = pipeline.transformer.weight.detach().clone()
        delta = torch.full((2, 2), 0.5, dtype=torch.float32)
        future = Future()
        future.set_result({"weight": delta})
        ltx2_two_stages.LTX2TwoStagesPipeline._load_two_stage_components(
            pipeline, torch.device("cpu"), torch.bfloat16, "", "lora", future
        )
        cache = pipeline._distilled_lora_weight_cache
        assert cache is not None and cache.applied_count == 1
        # Persistent cache succeeded -> CPU FP32 deltas are cleared to reclaim host RAM.
        assert pipeline._distilled_lora_deltas == {}

        cache.bind_merged()
        assert torch.allclose(
            pipeline.transformer.weight, original_weight + delta.to(torch.bfloat16)
        )
        merged_ref = weakref.ref(cache._entries[0].merged_weight)

        # cleanup() must run superclass cleanup (releasing CUDA graphs) BEFORE clearing the cache.
        super_cleanup_calls = 0

        def _spy_super_cleanup(self_pipe):
            nonlocal super_cleanup_calls
            super_cleanup_calls += 1
            active_cache = self_pipe._distilled_lora_weight_cache
            assert active_cache is not None and len(active_cache._entries) == 1
            assert torch.allclose(
                self_pipe.transformer.weight, original_weight + delta.to(torch.bfloat16)
            )

        with patch.object(ltx2_two_stages.LTX2Pipeline, "cleanup", _spy_super_cleanup):
            pipeline.cleanup()
        del cache
        gc.collect()
        assert super_cleanup_calls == 1
        assert pipeline._distilled_lora_weight_cache is None
        assert torch.equal(pipeline.transformer.weight, original_weight)
        assert merged_ref() is None

        # OOM during multi-variant dispatcher build clears partial entries, preserves originals
        # and deltas, and re-raises; non-dispatcher OOM falls back cleanly to deltas.
        m1, m2 = TinyModule(), TinyModule()
        orig_m1 = m1.weight.detach().clone()
        orig_m2 = m2.weight.detach().clone()
        built_refs: list[weakref.ref] = []
        orig_build = ltx_common.PersistentLoRAWeightCache.build
        build_calls = [0]

        def _oom_on_second(model, deltas_arg):
            build_calls[0] += 1
            if build_calls[0] == 1:
                built = orig_build(model, deltas_arg)
                built_refs.append(weakref.ref(built._entries[0].merged_weight))
                return built
            raise torch.cuda.OutOfMemoryError("injected OOM on second variant")

        pipe_disp = object.__new__(ltx2_two_stages.LTX2TwoStagesPipeline)
        torch.nn.Module.__init__(pipe_disp)
        pipe_disp.pipeline_config = SimpleNamespace(cuda_graph=SimpleNamespace(enable=False))
        pipe_disp.model_config = pipe_disp.pipeline_config
        pipe_disp.transformer = m1
        pipe_disp._transformer_quant_dispatchers = {"transformer": SimpleNamespace()}
        pipe_disp.transformer_quant_models = lambda name: [("v1", m1), ("v2", m2)]
        fut_disp = Future()
        fut_disp.set_result({"weight": delta})
        with patch.object(
            ltx_common.PersistentLoRAWeightCache,
            "build",
            staticmethod(_oom_on_second),
        ):
            with pytest.raises(torch.cuda.OutOfMemoryError, match="second variant") as exc_info:
                ltx2_two_stages.LTX2TwoStagesPipeline._load_two_stage_components(
                    pipe_disp, torch.device("cpu"), torch.bfloat16, "", "lora", fut_disp
                )
        gc.collect()
        assert built_refs and built_refs[0]() is None
        del exc_info
        assert torch.equal(m1.weight, orig_m1) and torch.equal(m2.weight, orig_m2)
        assert "weight" in pipe_disp._distilled_lora_deltas

        # Non-dispatcher fallback: OOM disables persistent cache, retains CPU deltas, and calls
        # torch.cuda.empty_cache() only after exc.__traceback__ has released build()'s local tensors.
        m3 = TinyModule()
        pipe_fb = object.__new__(ltx2_two_stages.LTX2TwoStagesPipeline)
        torch.nn.Module.__init__(pipe_fb)
        pipe_fb.pipeline_config = SimpleNamespace(cuda_graph=SimpleNamespace(enable=False))
        pipe_fb.model_config = pipe_fb.pipeline_config
        pipe_fb.transformer = m3
        pipe_fb._transformer_quant_dispatchers = {}
        fut_fb = Future()
        fut_fb.set_result({"weight": delta})
        partial_ref: list[weakref.ref] = []
        empty_cache_saw_released: list[bool] = []

        def _oom_mid_build(_m, _d):
            local_entries = [torch.ones((4, 4), dtype=torch.bfloat16)]
            partial_ref.append(weakref.ref(local_entries[0]))
            raise torch.cuda.OutOfMemoryError("oom")

        def _spy_empty_cache():
            gc.collect()
            empty_cache_saw_released.append(bool(partial_ref) and partial_ref[0]() is None)

        with (
            patch.object(
                ltx_common.PersistentLoRAWeightCache,
                "build",
                staticmethod(_oom_mid_build),
            ),
            patch.object(torch.cuda, "empty_cache", _spy_empty_cache),
        ):
            ltx2_two_stages.LTX2TwoStagesPipeline._load_two_stage_components(
                pipe_fb, torch.device("cpu"), torch.bfloat16, "", "lora", fut_fb
            )
        assert empty_cache_saw_released == [True]
        assert pipe_fb._distilled_lora_weight_cache is None
        assert "weight" in pipe_fb._distilled_lora_deltas

    @pytest.mark.cpu_only
    def test_dequantize_fp4_weight_chunked_matches_reference(self, monkeypatch):
        """Row-chunked NVFP4 dequantization matches exact E2M1 math with bounded per-chunk allocations."""
        out_features, in_features, block_size = 1040, 32, 16
        scale_cols = in_features // block_size
        padded_rows = ltx_common._pad_up(out_features, 128)
        padded_cols = ltx_common._pad_up(scale_cols, 4)

        rng = torch.Generator().manual_seed(17)
        packed = torch.randint(
            0, 256, (out_features, in_features // 2), dtype=torch.uint8, generator=rng
        )
        # Use valid positive E4M3 scale byte values (0x38 = 1.0, 0x3C = 1.5, 0x40 = 2.0).
        scale_choices = torch.tensor([0x38, 0x3C, 0x40], dtype=torch.uint8)
        linear_scale = scale_choices[torch.randint(0, 3, (padded_rows, padded_cols), generator=rng)]
        weight_scale_2 = torch.tensor(0.5, dtype=torch.float32)

        # Compute exact reference using the original E2M1 formula.
        table = torch.tensor(ltx_common._E2M1_VALUES, dtype=torch.float32)
        low = (packed & 0x0F).long()
        high = ((packed >> 4) & 0x0F).long()
        ref_idx = torch.empty((out_features, in_features), dtype=torch.long)
        ref_idx[:, 0::2] = low
        ref_idx[:, 1::2] = high
        scale_fp32 = linear_scale[:out_features, :scale_cols].view(torch.float8_e4m3fn).float()
        ref_vals = table[ref_idx].view(out_features, scale_cols, block_size) * (
            scale_fp32 * weight_scale_2
        ).view(out_features, scale_cols, 1)
        expected = ref_vals.view(out_features, in_features).to(torch.bfloat16)

        orig_empty = torch.empty

        def forbid_full_matrix_temp(shape, *args, **kwargs):
            dtype = kwargs.get("dtype")
            if dtype in (torch.long, torch.float32) and shape == (out_features, in_features):
                raise AssertionError(
                    f"_dequantize_fp4_weight must not allocate full-matrix {dtype} buffer"
                )
            return orig_empty(shape, *args, **kwargs)

        monkeypatch.setattr(
            torch.ops.trtllm,
            "block_scale_interleave_reverse",
            lambda t: t,
            raising=False,
        )
        monkeypatch.setattr(torch, "empty", forbid_full_matrix_temp)
        actual = ltx_common._dequantize_fp4_weight(
            packed, linear_scale, weight_scale_2, out_features, in_features, block_size
        )
        assert actual.dtype == torch.bfloat16
        assert torch.equal(actual, expected)


class TestLTX2TwoStagePipelineLoading:
    """Test two-stage pipeline loading via PipelineLoader."""

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_loads_as_two_stage_pipeline(self, ltx2_two_stage_assets_exist):
        """When upsampler + LoRA paths are set, PipelineLoader yields LTX2TwoStagesPipeline."""
        from tensorrt_llm._torch.visual_gen.models.ltx2.pipeline_ltx2_two_stages import (
            LTX2TwoStagesPipeline,
        )

        args = VisualGenArgs(
            model=ltx2_two_stage_assets_exist.checkpoint,
            pipeline_config=_ltx2_pipeline_config(
                spatial_upsampler_path=ltx2_two_stage_assets_exist.upsampler,
                distilled_lora_path=ltx2_two_stage_assets_exist.lora,
            ),
        )

        pipeline = PipelineLoader(args).load(skip_warmup=True, skip_components=SKIP_COMPONENTS)
        try:
            assert isinstance(pipeline, LTX2TwoStagesPipeline), (
                f"Expected LTX2TwoStagesPipeline, got {type(pipeline).__name__}"
            )
            assert pipeline.spatial_upsampler is not None, "Spatial upsampler should be loaded"
            assert len(pipeline._distilled_lora_deltas) > 0 or (
                pipeline._distilled_lora_weight_cache is not None
                and pipeline._distilled_lora_weight_cache.applied_count > 0
            ), "Distilled LoRA should be loaded into deltas or persistent cache"

            print(
                f"\n[Two-Stage] Loaded LoRA deltas={len(pipeline._distilled_lora_deltas)}, "
                f"persistent_cache={getattr(pipeline._distilled_lora_weight_cache, 'applied_count', 0)}"
            )
            print(f"[Two-Stage] Upsampler type: {type(pipeline.spatial_upsampler).__name__}")
        finally:
            del pipeline
            gc.collect()
            torch.cuda.empty_cache()

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_two_stage_lora_deltas_match_transformer(
        self, ltx2_two_stage_assets_exist, monkeypatch
    ):
        """Loaded LoRA deltas should match transformer parameter names."""
        from tensorrt_llm._torch.visual_gen.models.ltx_common import (
            _apply_lora_deltas,
            _subtract_dense_lora_deltas,
        )

        # Capture the deltas loaded before persistent-cache build clears _distilled_lora_deltas
        # (and before torch.compile wraps transformer_blocks in _orig_mod).
        captured_deltas: dict[str, torch.Tensor] = {}
        orig_load_lora_deltas = ltx2_two_stages.load_lora_deltas

        def _capturing_load_lora_deltas(*load_args, **load_kwargs):
            result = orig_load_lora_deltas(*load_args, **load_kwargs)
            captured_deltas.update(result)
            return result

        monkeypatch.setattr(ltx2_two_stages, "load_lora_deltas", _capturing_load_lora_deltas)

        args = VisualGenArgs(
            model=ltx2_two_stage_assets_exist.checkpoint,
            pipeline_config=_ltx2_pipeline_config(
                spatial_upsampler_path=ltx2_two_stage_assets_exist.upsampler,
                distilled_lora_path=ltx2_two_stage_assets_exist.lora,
            ),
        )

        pipeline = PipelineLoader(args).load(skip_warmup=True, skip_components=SKIP_COMPONENTS)
        try:
            deltas = pipeline._distilled_lora_deltas or captured_deltas
            assert deltas, "Expected distilled LoRA deltas to be loaded"
            applied, saved_state, snapshot_required = _apply_lora_deltas(
                pipeline.transformer,
                deltas,
                sign=1.0,
            )
            total = len(deltas)
            match_rate = applied / total * 100

            print(f"\n[Two-Stage] LoRA apply rate: {match_rate:.1f}% ({applied}/{total})")
            assert match_rate > 99.0, f"Expected >99% LoRA match rate, got {match_rate:.1f}%"

            assert saved_state == {}, "BF16 checkpoint should not snapshot weights by default"
            assert snapshot_required == 0

            # Verify dense unmerge by subtraction
            removed = _subtract_dense_lora_deltas(
                pipeline.transformer,
                deltas,
                saved_state,
            )
            assert removed == applied, (
                f"Unmerge applied {removed} deltas, but merge applied {applied}"
            )
        finally:
            del pipeline
            gc.collect()
            torch.cuda.empty_cache()

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    @pytest.mark.parametrize("quant_algo", ["FP8", "FP8_BLOCK_SCALES", "FP8_PER_CHANNEL_PER_TOKEN"])
    def test_two_stage_with_quantization(self, ltx2_two_stage_assets_exist, quant_algo: str):
        """Two-stage pipeline loads correctly with FP8 quantization."""
        from tensorrt_llm._torch.visual_gen.models.ltx2.pipeline_ltx2_two_stages import (
            LTX2TwoStagesPipeline,
        )

        args = VisualGenArgs(
            model=ltx2_two_stage_assets_exist.checkpoint,
            pipeline_config=_ltx2_pipeline_config(
                spatial_upsampler_path=ltx2_two_stage_assets_exist.upsampler,
                distilled_lora_path=ltx2_two_stage_assets_exist.lora,
            ),
            quant_config={"quant_algo": quant_algo, "dynamic": True},
        )

        pipeline = PipelineLoader(args).load(skip_warmup=True, skip_components=SKIP_COMPONENTS)
        try:
            assert isinstance(pipeline, LTX2TwoStagesPipeline)
            assert pipeline.pipeline_config.quant_config.quant_algo is not None
            assert pipeline.transformer is not None

            quant_count = sum(
                1
                for _, m in pipeline.transformer.named_modules()
                if isinstance(m, Linear) and m.quant_config and m.quant_config.quant_algo
            )
            print(f"\n[Two-Stage {quant_algo}] Quantized {quant_count} Linear layers")
            assert quant_count > 0, "No layers were quantized"
        finally:
            del pipeline
            gc.collect()
            torch.cuda.empty_cache()


@pytest.mark.cpu_only
class TestTwoStageCommonWarmupShapes:
    """Test LTX2TwoStagesPipeline.common_warmup_shapes property."""

    def test_warmup_shapes_defined(self):
        from tensorrt_llm._torch.visual_gen.models.ltx2.pipeline_ltx2_two_stages import (
            LTX2TwoStagesPipeline,
        )

        shapes = LTX2TwoStagesPipeline.common_warmup_shapes.fget(None)
        assert shapes is not None
        assert len(shapes) > 0
        for shape in shapes:
            assert len(shape) == 3, f"Warmup shape should be (H, W, F), got {shape}"
            h, w, f = shape
            assert h % 64 == 0, f"Warmup height {h} not divisible by 64"
            assert w % 64 == 0, f"Warmup width {w} not divisible by 64"


class TestLTX23TwoStagePipeline:
    @pytest.mark.cpu_only
    @pytest.mark.parametrize(
        "ignored_steps,skip_warmup",
        [([], True), ([0], False), ([8, 10], True), ([9], False), ([9], True)],
    )
    def test_ltx23_refinement_uses_model_local_lora_and_text_cache(
        self, ignored_steps: list[int], skip_warmup: bool, tmp_path: Path
    ) -> None:
        """Exercise dual-model ownership, actual refinement routing and failure cleanup."""
        from unittest.mock import Mock, patch

        from safetensors.torch import save_file

        from tensorrt_llm._torch.visual_gen.config import DiffusionModelConfig
        from tensorrt_llm._torch.visual_gen.models.ltx2.ltx2_core.patchifier import (
            AudioPatchifier,
            VideoLatentPatchifier,
        )
        from tensorrt_llm._torch.visual_gen.models.ltx23 import (
            pipeline_ltx23_two_stages as two_stage,
        )
        from tensorrt_llm._torch.visual_gen.models.ltx23.ltx23_core.modality import LTX23Modality
        from tensorrt_llm._torch.visual_gen.models.ltx23.pipeline_ltx23 import LTX23Pipeline
        from tensorrt_llm.visual_gen.args import LinearQuantConfig

        calls, prepared = [], []
        delta = torch.full((2, 2), 0.25, dtype=torch.bfloat16)

        class Transformer(torch.nn.Module):
            def __init__(self, model_config: DiffusionModelConfig) -> None:
                super().__init__()
                self.model_config: DiffusionModelConfig = model_config
                self.proj: torch.nn.Linear = torch.nn.Linear(2, 2, bias=False, dtype=torch.bfloat16)
                torch.nn.init.constant_(
                    self.proj.weight, 1.0 if model_config.quant_config.quant_algo else 2.0
                )

            def post_load_weights(self) -> None:
                # The merged cache must reference the final parameter, not the checkpoint layout.
                self.proj.weight = torch.nn.Parameter(self.proj.weight.detach().clone())

            def prepare_text_cache(self, **kwargs: object) -> torch.Tensor:
                prepared.append(self)
                return self.proj.weight.detach().clone()

            def forward(
                self,
                video: LTX23Modality,
                audio: LTX23Modality,
                *,
                text_cache: torch.Tensor,
                timestep: torch.Tensor,
            ) -> tuple[torch.Tensor, None]:
                torch.testing.assert_close(self.proj.weight, originals[id(self)] + delta)
                torch.testing.assert_close(text_cache, self.proj.weight)
                assert audio.latent is audio_latents
                calls.append(self)
                if fail and len(calls) == 2:
                    raise RuntimeError("refinement failed")
                return torch.zeros_like(video.latent), None

        class Pipeline(two_stage.LTX23TwoStagesPipeline):
            def _init_transformer(self) -> None:
                self.transformer = Transformer(self.pipeline_config.model_configs["transformer"])

        auxiliary = {}
        for key in ("spatial_upsampler_path", "distilled_lora_path"):
            path = tmp_path / f"{key}.safetensors"
            save_file({}, str(path))
            auxiliary[key] = str(path)
        config = DiffusionPipelineConfig(
            device="cpu",
            extra_attrs=auxiliary,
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
        models: list[Transformer] = []
        for _, model in pipeline.transformer_quant_models("transformer"):
            assert isinstance(model, Transformer)
            models.append(model)
        assert len(models) == (2 if ignored_steps else 1)
        originals = {id(model): model.proj.weight.detach().clone() for model in models}
        pipeline._distilled_lora_deltas = {"proj.weight": delta}
        pipeline.post_load_weights()
        original_ptrs = {id(model): model.proj.weight.data_ptr() for model in models}
        assert pipeline._lora_weights.applied_count == len(models)
        assert not pipeline._distilled_lora_deltas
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
            patch.object(
                two_stage,
                "upsample_video",
                side_effect=lambda value, *args: value.repeat_interleave(2, -2).repeat_interleave(
                    2, -1
                ),
            ),
            patch.object(LTX23Pipeline, "_decode_denoise_output", return_value=decoded) as decode,
            patch.object(two_stage, "load_lora_deltas", side_effect=AssertionError("LoRA reload")),
            patch.object(
                two_stage.PersistentLoRAWeightCache,
                "build",
                side_effect=AssertionError("LoRA rebuild"),
            ),
        ):
            # Warmup forces each variant. A failed request must not affect the next request.
            passes: list[tuple[tuple[bool, bool] | None, bool]] = []
            if not skip_warmup:
                passes.extend([((False, False), False), ((True, False), False)])
            passes.extend([(None, False), (None, True), (None, False)])
            for forced, fail in passes:
                pipeline._is_warmup = forced is not None
                pipeline._forced_quant_ignore_key = forced
                pipeline._publish_denoise_step(None)
                offset = pipeline.default_warmup_steps if pipeline._is_warmup else 8
                pipeline.scheduler = SimpleNamespace(timesteps=torch.arange(offset))
                expected = (
                    [models[int(forced[0])]] * 3
                    if forced is not None
                    else [models[int(step in ignored_steps)] for step in range(offset, offset + 3)]
                )
                calls.clear()
                prepared.clear()
                decode.reset_mock()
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
                    assert decode.call_args.kwargs["video_shape"].height == 4
                    assert decode.call_args.kwargs["video_shape"].width == 4
                    assert decode.call_args.kwargs["video_shape"].frames == video_shape.frames
                    assert decode.call_args.kwargs["latents"].shape[1] == 16
                assert prepared == models
                assert calls == (expected[:2] if fail else expected)
                assert pipeline._quant_ignore_step_offset == 0
                assert pipeline._lora_weights.bound_state == "original"
                assert pipeline._forced_quant_ignore_key == forced
                assert pipeline.transformer is models[int(forced[0]) if forced else 0]
                for model in models:
                    assert model.proj.weight.data_ptr() == original_ptrs[id(model)]
                    torch.testing.assert_close(model.proj.weight, originals[id(model)])
                    metadata_state = model.model_config.attention_metadata_state
                    assert metadata_state is not None
                    assert metadata_state["denoise_step"] is None
                torch.testing.assert_close(latents, original_latents)
                torch.testing.assert_close(audio_latents, original_audio)

        cache = pipeline._lora_weights
        cache.bind_merged()
        merged_refs = [weakref.ref(entry.merged_weight) for entry in cache._entries]
        states_at_graph_release: list[tuple[str, int]] = []

        def spy_cleanup(pipe: Pipeline) -> None:
            weights = pipe._lora_weights
            states_at_graph_release.append((weights.bound_state, weights.applied_count))

        with patch.object(LTX23Pipeline, "cleanup", spy_cleanup):
            for _ in range(2):
                pipeline.cleanup()
                assert pipeline._lora_weights is cache
                assert cache.bound_state == "original"
                assert cache.applied_count == 0
                assert all(ref() is None for ref in merged_refs)
                for model in models:
                    assert model.proj.weight.data_ptr() == original_ptrs[id(model)]
        assert states_at_graph_release == [("merged", len(models)), ("original", 0)]

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    @pytest.mark.parametrize(
        "quant_algo", ["FP8_BLOCK_SCALES", "FP8_PER_CHANNEL_PER_TOKEN", "NVFP4"]
    )
    def test_ltx23_quantized_cache_survives_post_load(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, quant_algo: str
    ) -> None:
        """Real quantization/post-load must preserve live LoRA bindings and GEMM scales."""
        import safetensors.torch

        from tensorrt_llm._torch.visual_gen.quantization.loader import DynamicLinearWeightLoader
        from tensorrt_llm.models.modeling_utils import QuantConfig

        if torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
            pytest.skip("LTX-2.3 quantized recipes require SM100/SM103")

        out_features, in_features = (112, 256) if quant_algo == "NVFP4" else (256, 256)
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
        # Build the merged state after the production Linear packs its weights.
        transformer.post_load_weights()
        cache = ltx_common.PersistentLoRAWeightCache.build(
            transformer,
            ltx_common.load_lora_deltas(str(lora_path), transformer, strict=True),
            requantize_fp4=True,
        )
        assert cache.applied_count == 1
        if quant_algo == "FP8_BLOCK_SCALES":
            assert transformer.proj.weight_scale.dtype == torch.int32
            original_dense = ltx_common._dequantize_fp8_weight(
                transformer.proj.weight, transformer.proj.weight_scale, packed=True
            )
        elif quant_algo == "FP8_PER_CHANNEL_PER_TOKEN":
            scales = transformer.proj.weight_scale
            assert scales.shape == (out_features,) and scales.dtype == torch.float32
            original_dense = transformer.proj.weight.float() * scales[:, None]
        else:
            assert transformer.proj.weight.shape[0] > out_features
            original_dense = ltx_common._dequantize_fp4_weight(
                transformer.proj.weight,
                transformer.proj.weight_scale,
                transformer.proj.weight_scale_2,
                transformer.proj.weight.shape[0],
                in_features,
            )[:out_features]
        # Match the shared merge contract: packed and rowwise FP8 dequantize to FP32,
        # whereas NVFP4 dequantizes to BF16. Do not add an extra BF16 rounding
        # boundary to the independent load-time-quantized reference.
        delta = (b.float() @ a.float()).to(device="cuda", dtype=original_dense.dtype)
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
                for name, expected in reference.named_parameters():
                    actual = transformer.get_parameter(name)
                    assert actual is original[name][0]
                    # FP8 equality uses byte views because torch comparison
                    # kernels do not support every float8 dtype.
                    assert actual.stride() == expected.stride()
                    if actual.dtype == torch.float8_e4m3fn:
                        actual, expected = actual.view(torch.uint8), expected.view(torch.uint8)
                    # NVFP4 derives alpha from the scale ratio instead of the load-time product.
                    rtol = 1e-6 if quant_algo == "NVFP4" and name == "proj.alpha" else 0
                    torch.testing.assert_close(actual, expected, rtol=rtol, atol=0)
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


@pytest.mark.cpu_only
@pytest.mark.parametrize("config", ["null", "[]", "{}", None])
def test_strict_upsampler_metadata(tmp_path: Path, config: str | None) -> None:
    from unittest.mock import patch

    from safetensors.torch import save_file

    path = tmp_path / "upsampler.safetensors"
    metadata = {"config": config} if config is not None else None
    save_file({"weight": torch.ones(2, 2)}, str(path), metadata=metadata)
    with patch.object(
        LatentUpsamplerConfigurator,
        "from_config",
        return_value=torch.nn.Linear(2, 2, bias=False),
    ) as build:
        if config in ("null", "[]"):
            with pytest.raises(ValueError, match="JSON object.*upsampler.safetensors"):
                ltx_common.load_spatial_upsampler(
                    str(path), torch.device("cpu"), torch.float32, strict=True
                )
            build.assert_not_called()
        else:
            ltx_common.load_spatial_upsampler(
                str(path), torch.device("cpu"), torch.float32, strict=True
            )
            build.assert_called_once_with({})


@pytest.mark.cpu_only
def test_strict_upsampler_shards_cannot_overwrite_weights(tmp_path: Path) -> None:
    from unittest.mock import patch

    from safetensors.torch import save_file

    save_file({"bias": torch.zeros(2)}, str(tmp_path / "b.safetensors"), metadata={"config": "[]"})
    save_file({"weight": torch.ones(2, 2)}, str(tmp_path / "a.safetensors"))
    args = str(tmp_path), torch.device("cpu"), torch.float32
    with patch.object(
        LatentUpsamplerConfigurator, "from_config", return_value=torch.nn.Linear(2, 2)
    ):
        loaded = ltx_common.load_spatial_upsampler(*args, strict=True)
        torch.testing.assert_close(loaded.weight, torch.ones(2, 2))
        save_file({"weight": torch.zeros(2, 2)}, str(tmp_path / "c.safetensors"))
        with pytest.raises(ValueError, match="Duplicate upsampler key 'weight'.*c.safetensors"):
            ltx_common.load_spatial_upsampler(*args, strict=True)
        loaded = ltx_common.load_spatial_upsampler(*args)
        torch.testing.assert_close(loaded.weight, torch.zeros(2, 2))


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "alias,error", [("A", r"key .*c\.safetensors"), ("down", "down factor"), ("up", "up factor")]
)
def test_strict_lora_shard_collisions(tmp_path: Path, alias: str, error: str) -> None:
    from safetensors.torch import save_file

    module = torch.nn.Linear(2, 2, bias=False)
    save_file({"weight.lora_A.weight": torch.ones(1, 2)}, str(tmp_path / "a.safetensors"))
    save_file({"weight.lora_B.weight": torch.ones(2, 1)}, str(tmp_path / "b.safetensors"))
    deltas = ltx_common.load_lora_deltas(str(tmp_path), module, strict=True)
    torch.testing.assert_close(deltas["weight"], torch.ones(2, 2))

    shape = (2, 1) if alias == "up" else (1, 2)
    save_file({f"weight.lora_{alias}.weight": torch.zeros(shape)}, str(tmp_path / "c.safetensors"))
    with pytest.raises(ValueError, match=f"Duplicate LoRA {error}"):
        ltx_common.load_lora_deltas(str(tmp_path), module, strict=True)
    if alias == "A":
        loose = ltx_common.load_lora_deltas(str(tmp_path), module)
        torch.testing.assert_close(loose["weight"], torch.zeros(2, 2))


@pytest.mark.cpu_only
@pytest.mark.parametrize("layout", ["fused", "split", "both"])
def test_strict_lora_qkv_targets(tmp_path: Path, layout: str) -> None:
    from safetensors.torch import save_file

    model = torch.nn.Module()
    model.attn = torch.nn.Module()
    model.attn.qkv_proj = torch.nn.Linear(2, 6, bias=False)
    factors = {}
    if layout != "fused":
        for i, name in enumerate(("to_q", "to_k", "to_v"), 1):
            factors[f"attn.{name}.lora_A.weight"] = torch.ones(1, 2)
            factors[f"attn.{name}.lora_B.weight"] = torch.full((2, 1), float(i))
    if layout != "split":
        factors["attn.qkv_proj.lora_A.weight"] = torch.ones(1, 2)
        factors["attn.qkv_proj.lora_B.weight"] = torch.ones(6, 1)
    save_file(factors, str(tmp_path / "adapter.safetensors"))
    if layout == "both":
        with pytest.raises(ValueError, match="Both fused and separate.*attn.qkv_proj"):
            ltx_common.load_lora_deltas(str(tmp_path), model, strict=True)
    else:
        result = ltx_common.load_lora_deltas(str(tmp_path), model, strict=True)
        assert list(result) == ["attn.qkv_proj"]
        values = [1, 2, 3] if layout == "split" else [1, 1, 1]
        expected = torch.tensor(values, dtype=torch.float32).repeat_interleave(2)
        torch.testing.assert_close(result["attn.qkv_proj"], expected[:, None].expand(6, 2))


@pytest.mark.cpu_only
def test_strict_lora_partial_qkv_requires_separate_targets(tmp_path: Path) -> None:
    from safetensors.torch import save_file

    model = torch.nn.Module()
    model.attn = torch.nn.Module()
    factors = {}
    for name in ("to_q", "to_v"):
        factors[f"attn.{name}.lora_down.weight"] = torch.ones(1, 2)
        factors[f"attn.{name}.lora_up.weight"] = torch.ones(2, 1)
    path = tmp_path / "adapter.safetensors"
    save_file(factors, str(path))
    model.attn.qkv_proj = torch.nn.Linear(2, 6, bias=False)
    with pytest.raises(ValueError, match="fused attention 'attn'.*missing.*to_k"):
        ltx_common.load_lora_deltas(str(path), model, strict=True)

    del model.attn.qkv_proj
    for name in ("to_q", "to_k", "to_v"):
        model.attn.add_module(name, torch.nn.Linear(2, 2, bias=False))
    deltas = ltx_common.load_lora_deltas(str(path), model, strict=True)
    assert set(deltas) == {"attn.to_q", "attn.to_v"}
    for delta in deltas.values():
        torch.testing.assert_close(delta, torch.ones(2, 2))


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "a,b", [((2,), (2, 2)), ((1, 2), (2,)), ((0, 2), (2, 0)), ((1, 2), (2, 2))]
)
def test_strict_lora_rejects_invalid_shapes(
    tmp_path: Path, a: tuple[int, ...], b: tuple[int, ...]
) -> None:
    from safetensors.torch import save_file

    path = tmp_path / "adapter.safetensors"
    save_file(
        {"weight.lora_A.weight": torch.ones(a), "weight.lora_B.weight": torch.ones(b)}, str(path)
    )
    with pytest.raises(ValueError, match="Invalid LoRA factors for 'weight'") as exc:
        ltx_common.load_lora_deltas(str(path), torch.nn.Linear(2, 2, bias=False), strict=True)
    assert f"A={a}, B={b}" in str(exc.value)


@pytest.mark.cpu_only
@pytest.mark.parametrize("invalid", ["orphan", "unknown", "duplicate"])
def test_strict_lora_rejects_invalid_factors_with_a_valid_pair(
    tmp_path: Path, invalid: str
) -> None:
    from safetensors.torch import save_file

    module = torch.nn.Linear(2, 2, bias=False)
    factors = {"weight.lora_A.weight": torch.ones(1, 2), "weight.lora_B.weight": torch.ones(2, 1)}
    if invalid == "orphan":
        factors["orphan.lora_A.weight"] = torch.ones(1, 2)
        error = "Unpaired LoRA factors"
    elif invalid == "unknown":
        factors.update(
            {"unknown.lora_A.weight": torch.ones(1, 2), "unknown.lora_B.weight": torch.ones(2, 1)}
        )
        error = "LoRA target does not match"
    else:
        factors.update(
            {
                "model.diffusion_model.weight.lora_A.weight": torch.ones(1, 2),
                "model.diffusion_model.weight.lora_B.weight": torch.ones(2, 1),
            }
        )
        error = "Duplicate LoRA target"
    path = tmp_path / "adapter.safetensors"
    save_file(factors, str(path))
    with pytest.raises(ValueError, match=error):
        ltx_common.load_lora_deltas(str(path), module, strict=True)


@pytest.mark.cpu_only
def test_strict_lora_rejects_checkpoints_without_factor_pairs(tmp_path: Path) -> None:
    """A safetensors file is not necessarily a LoRA adapter."""
    from safetensors.torch import save_file

    path = tmp_path / "not-an-adapter.safetensors"
    save_file({"weight": torch.ones(2, 2)}, str(path))
    with pytest.raises(ValueError, match="No LoRA factor pairs"):
        ltx_common.load_lora_deltas(str(path), torch.nn.Linear(2, 2, bias=False), strict=True)


@pytest.mark.cpu_only
@pytest.mark.parametrize("prefix", ["", "diffusion_model.", "model.diffusion_model."])
def test_strict_lora_accepts_one_supported_prefix(tmp_path: Path, prefix: str) -> None:
    from safetensors.torch import save_file

    path = tmp_path / "adapter.safetensors"
    save_file(
        {
            prefix + "weight.lora_A.weight": torch.ones(1, 2),
            prefix + "weight.lora_B.weight": torch.ones(2, 1),
        },
        str(path),
    )
    result = ltx_common.load_lora_deltas(str(path), torch.nn.Linear(2, 2, bias=False), strict=True)
    torch.testing.assert_close(result["weight"], torch.ones(2, 2))


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "parallel,frames", [({"ulysses_size": 2}, 49), ({"attn2d_size": (2, 2)}, 17)]
)
def test_ltx23_stage1_sequence_divisibility_is_checked_before_warmup(
    parallel: dict, frames: int
) -> None:
    from unittest.mock import patch

    from tensorrt_llm._torch.visual_gen.models.ltx23.pipeline_ltx23 import LTX23Pipeline
    from tensorrt_llm.visual_gen.args import ParallelConfig

    pipeline = object.__new__(LTX23TwoStagesPipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.pipeline_config = DiffusionPipelineConfig(parallel=ParallelConfig(**parallel))
    assert pipeline.resolution_multiple_of == (64, 64)
    pipeline.pipeline_config.compilation.resolutions = [(576, 832), (512, 768)]
    pipeline.pipeline_config.compilation.num_frames = [frames]
    shapes, _ = pipeline.resolve_warmup_plan()
    assert shapes == [(512, 768, frames)]

    with patch.object(LTX23Pipeline, "forward") as forward:
        with pytest.raises(ValueError, match="stage-1 video token count"):
            pipeline.forward(prompt="test", seed=42, height=576, width=832, num_frames=frames)
        forward.assert_not_called()
        pipeline.forward(prompt="test", seed=42, height=512, width=768, num_frames=frames)
        forward.assert_called_once()
        assert forward.call_args.kwargs["height"] == 256
        assert forward.call_args.kwargs["width"] == 384
        assert forward.call_args.kwargs["num_frames"] == frames


@pytest.mark.cpu_only
def test_shared_video_positions_preserve_the_original_causal_recipe() -> None:
    from tensorrt_llm._torch.visual_gen.models.ltx2.ltx2_core.patchifier import (
        VideoLatentPatchifier,
        prepare_video_positions,
    )
    from tensorrt_llm._torch.visual_gen.models.ltx2.ltx2_core.types import VideoLatentShape

    shape = VideoLatentShape(1, 128, 2, 2, 2)
    patchifier = VideoLatentPatchifier(patch_size=1)
    actual = prepare_video_positions(patchifier, shape, 24.0, torch.device("cpu"))
    assert actual.shape == (1, 3, 8, 2)
    # The first latent covers frame 0, the next covers frames 1–8. Each tile is 32×32.
    expected = torch.tensor(
        [
            [[0, 1 / 24], [0, 32], [0, 32]],
            [[0, 1 / 24], [0, 32], [32, 64]],
            [[1 / 24, 9 / 24], [32, 64], [0, 32]],
        ],
        dtype=torch.float32,
    )
    torch.testing.assert_close(actual[0].transpose(0, 1)[[0, 1, 6]], expected, rtol=0, atol=0)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "config,error",
    [
        (None, None),
        ("{}", None),
        ('{"spatial_scale": 2}', None),
        ('{"spatial_scale": 1.5}', "spatial x2"),
        ('{"spatial_upsample": false}', "spatial x2"),
        ('{"temporal_upsample": true}', "spatial x2"),
        ("[]", "JSON object"),
        ("invalid", "Expecting value"),
    ],
)
def test_ltx23_checks_upsampler_before_model_initialization(
    tmp_path: Path, config: str | None, error: str | None
) -> None:
    from unittest.mock import patch

    from safetensors.torch import save_file

    from tensorrt_llm._torch.visual_gen.models.ltx23.pipeline_ltx23 import LTX23Pipeline

    path = tmp_path / "upsampler"
    path.mkdir()
    save_file({}, str(path / "b.safetensors"), metadata={"config": '{"spatial_scale": 1.5}'})
    metadata = {"config": config} if config is not None else None
    save_file({}, str(path / "a.safetensors"), metadata=metadata)
    lora = tmp_path / "lora.safetensors"
    save_file({}, str(lora))
    pipeline_config = DiffusionPipelineConfig(
        extra_attrs={"spatial_upsampler_path": str(path), "distilled_lora_path": str(lora)}
    )
    with (
        patch.object(LTX23Pipeline, "__init__", return_value=None) as initialize,
        patch.object(ltx_common, "prefetch_ltx_safetensors_files") as prefetch,
        patch.object(LatentUpsamplerConfigurator, "from_config") as build,
    ):
        if error is not None:
            with pytest.raises(
                ValueError, match=rf"pipeline_config\.spatial_upsampler_path: .*{error}"
            ) as exc:
                LTX23TwoStagesPipeline(pipeline_config)
            assert str(path) in str(exc.value)
            initialize.assert_not_called()
        else:
            LTX23TwoStagesPipeline(pipeline_config)
            initialize.assert_called_once_with(pipeline_config)
        prefetch.assert_not_called()
        build.assert_not_called()


@pytest.mark.cpu_only
@pytest.mark.parametrize("broken", [None, "spatial_upsampler_path", "distilled_lora_path"])
def test_ltx23_loads_only_spatial_x2_upscalers(tmp_path: Path, broken: str | None) -> None:
    from unittest.mock import patch

    from safetensors.torch import save_file

    from tensorrt_llm._torch.visual_gen.models.ltx23.pipeline_ltx23 import LTX23Pipeline

    metadata = dict(in_channels=2, mid_channels=32, num_blocks_per_stage=0, spatial_scale=2.0)
    upsampler = LatentUpsamplerConfigurator.from_config(metadata)
    path = tmp_path / "upscaler.safetensors"
    save_file(upsampler.state_dict(), str(path), metadata={"config": json.dumps(metadata)})
    lora = tmp_path / "lora.safetensors"
    save_file(
        {"weight.lora_A.weight": torch.ones(1, 2), "weight.lora_B.weight": torch.ones(2, 1)},
        str(lora),
    )
    pipeline = object.__new__(LTX23TwoStagesPipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.pipeline_config = DiffusionPipelineConfig(
        extra_attrs={"spatial_upsampler_path": str(path), "distilled_lora_path": str(lora)}
    )
    pipeline.transformer = torch.nn.Linear(2, 2, bias=False)
    if broken is not None:
        Path(pipeline.pipeline_config.extra_attrs[broken]).write_bytes(b"invalid safetensors")
    with patch.object(LTX23Pipeline, "load_standard_components", return_value=None):
        if broken is not None:
            with pytest.raises(ValueError, match=rf"pipeline_config\.{broken}: .*safetensors"):
                pipeline.load_standard_components(str(tmp_path), torch.device("cpu"))
        else:
            pipeline.load_standard_components(str(tmp_path), torch.device("cpu"))
            assert pipeline.spatial_upsampler.spatial_scale == 2
            assert len(pipeline._distilled_lora_deltas) == 1


@pytest.mark.cpu_only
def test_ltx23_preserves_upsampler_oom_and_reports_weight_errors(tmp_path: Path) -> None:
    from unittest.mock import patch

    from safetensors.torch import save_file

    from tensorrt_llm._torch.visual_gen.models.ltx23 import pipeline_ltx23_two_stages as two_stage
    from tensorrt_llm._torch.visual_gen.models.ltx23.pipeline_ltx23 import LTX23Pipeline

    lora = tmp_path / "lora.safetensors"
    save_file(
        {"weight.lora_A.weight": torch.ones(1, 2), "weight.lora_B.weight": torch.ones(2, 2)},
        str(lora),
    )
    pipeline = object.__new__(LTX23TwoStagesPipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.pipeline_config = DiffusionPipelineConfig(
        extra_attrs={"spatial_upsampler_path": "up.safetensors", "distilled_lora_path": str(lora)}
    )
    pipeline.transformer = torch.nn.Linear(2, 2, bias=False)
    oom = torch.OutOfMemoryError("out of memory")
    with (
        patch.object(LTX23Pipeline, "load_standard_components"),
        patch.object(
            two_stage,
            "load_spatial_upsampler",
            side_effect=[oom, RuntimeError("missing weight"), torch.nn.Identity()],
        ),
    ):
        with pytest.raises(torch.OutOfMemoryError) as exc:
            pipeline.load_standard_components(str(tmp_path), torch.device("cpu"))
        assert exc.value is oom
        with pytest.raises(
            ValueError, match="spatial_upsampler_path: up.safetensors: missing weight"
        ):
            pipeline.load_standard_components(str(tmp_path), torch.device("cpu"))
        with pytest.raises(
            ValueError, match="distilled_lora_path: .*lora.safetensors: Invalid LoRA"
        ):
            pipeline.load_standard_components(str(tmp_path), torch.device("cpu"))


@pytest.mark.cpu_only
def test_ltx23_lora_merge_errors_identify_path_and_variant() -> None:
    from unittest.mock import patch

    from tensorrt_llm._torch.visual_gen.models.ltx23.pipeline_ltx23 import LTX23Pipeline

    pipeline = object.__new__(LTX23TwoStagesPipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.pipeline_config = DiffusionPipelineConfig(
        extra_attrs={"distilled_lora_path": "/models/refine.safetensors"}
    )
    model = torch.nn.Sequential(
        torch.nn.Linear(2, 2, bias=False), torch.nn.Linear(2, 2, bias=False)
    )
    pipeline._distilled_lora_deltas = {"0.weight": torch.ones(2, 2), "1.weight": torch.ones(3, 2)}
    variant = "_transformer_quant_dispatchers.transformer.variants.quantized"
    prefix = "pipeline_config.distilled_lora_path: /models/refine.safetensors:"
    with (
        patch.object(LTX23Pipeline, "post_load_weights"),
        patch.object(pipeline, "transformer_quant_models", return_value=[(variant, model)]),
    ):
        with pytest.raises(ValueError, match="Applied 1/2") as mismatch:
            pipeline.post_load_weights()
        assert str(mismatch.value).startswith(prefix)
        assert variant in str(mismatch.value)

        oom = torch.OutOfMemoryError("allocation failed")
        with (
            patch.object(ltx_common.PersistentLoRAWeightCache, "build", side_effect=oom),
            pytest.raises(torch.OutOfMemoryError) as failure,
        ):
            pipeline.post_load_weights()
        assert failure.value.__cause__ is oom
        message = str(failure.value)
        assert message.startswith(prefix)
        assert variant in message
        assert "each active precision keeps both original and merged weights" in message.lower()


@pytest.mark.cpu_only
def test_ltx23_cache_argument_hook_forwards_timesteps_and_rejects_perturbations() -> None:
    from tensorrt_llm._torch.visual_gen.models.ltx2.ltx2_core.perturbations import (
        BatchedPerturbationConfig,
        build_stg_perturbation_config,
    )
    from tensorrt_llm._torch.visual_gen.models.ltx23.transformer_ltx23 import LTX23Model

    model = object.__new__(LTX23Model)
    video = torch.ones(1, 1, 128)
    audio = torch.ones(1, 1, 64)
    result = model._cache_dit_block_kwargs(
        0, video_prompt_timestep=video, audio_prompt_timestep=audio
    )
    assert result["video_prompt_timestep"] is video
    assert result["audio_prompt_timestep"] is audio
    perturbations = BatchedPerturbationConfig([build_stg_perturbation_config([0])])
    with pytest.raises(NotImplementedError, match="Cache-DiT does not support perturbations"):
        model._cache_dit_block_kwargs(0, perturbations=perturbations)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "pattern,excluded",
    [
        ("transformer_blocks.0.proj", True),
        ("transformer_blocks.0.inner.proj", True),
        ("transformer_blocks.*.proj", True),
        ("transformer_blocks.0", True),
        ("transformer_blocks.0.inner", True),
        (r"re:transformer_blocks\.0\.proj", True),
        (r"re:transformer_blocks\.1", False),
        ("transformer_blocks.1", False),
        ("transformer_blocks.1.proj", False),
        ("transformer_blocks.0.projection", False),
        ("transformer_blocks.0.to_q", True),
    ],
)
def test_cache_dit_quant_exclusions_match_logical_and_wrapped_paths(
    pattern: str, excluded: bool
) -> None:
    from tensorrt_llm._torch.visual_gen.config import DiffusionModelConfig
    from tensorrt_llm._torch.visual_gen.models.ltx2.transformer_ltx2 import (
        LTX2CacheDiTPattern0BlockWrapper,
        LTXModel,
    )
    from tensorrt_llm.models.modeling_utils import QuantConfig

    model = object.__new__(LTXModel)
    torch.nn.Module.__init__(model)
    static = pattern.endswith(".to_q")
    quant = QuantConfig(
        quant_algo="FP8" if static else "FP8_BLOCK_SCALES", exclude_modules=[pattern]
    )
    model.model_config = DiffusionModelConfig(quant_config=quant)
    inner = torch.nn.Module()
    projection = Linear(128, 128, bias=False, dtype=torch.bfloat16, quant_config=quant)
    if static:
        inner.qkv_proj = projection
    else:
        inner.proj = projection
    model.transformer_blocks = torch.nn.ModuleList([LTX2CacheDiTPattern0BlockWrapper(inner, model)])
    model._apply_quant_config_exclude_modules()
    assert model.model_config.quant_config.exclude_modules == [pattern]
    assert projection.quant_config is not None
    assert (projection.quant_config.quant_algo is None) is excluded

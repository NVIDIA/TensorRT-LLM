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
"""Unit tests for TeaCache (CPU-only, no model weights needed)."""

from concurrent.futures import ThreadPoolExecutor
from threading import Event, local
from types import SimpleNamespace
from typing import Optional
from unittest.mock import MagicMock, patch

import pytest
import torch

from tensorrt_llm._torch.visual_gen.cache.teacache import (
    ExtractorConfig,
    TeaCacheBackend,
    register_extractor_from_config,
)
from tensorrt_llm._torch.visual_gen.config import DiffusionModelConfig
from tensorrt_llm._torch.visual_gen.pipeline import BasePipeline
from tensorrt_llm.visual_gen.args import TeaCacheConfig

pytestmark = pytest.mark.cpu_only


class _PipelineConfigShim:
    """Minimal pipeline_config shim that delegates all reads back to a DiffusionModelConfig.

    Shares the same TeaCacheConfig object so mutations from _apply_teacache_coefficients
    are visible via both pipeline_config.teacache and model_config.teacache.
    """

    def __init__(self, model_config: DiffusionModelConfig):
        self._mc = model_config

    @property
    def cache_backend(self):
        return self._mc.cache_backend

    @property
    def teacache(self):
        return self._mc.teacache

    @property
    def cache_dit(self):
        return self._mc.cache_dit

    @property
    def primary_pretrained_config(self):
        return self._mc.pretrained_config

    def model_copy(self, update=None):
        if update:
            for k, v in update.items():
                setattr(self._mc, k, v)
        return self


class _PipelineTeacacheTestDouble:
    """Minimal object for BasePipeline._setup_cache_acceleration / _apply_teacache_coefficients tests."""

    def __init__(self, model_config: DiffusionModelConfig):
        self.model_config = model_config
        self.cache_accelerator = None
        self.cache_backend = None
        self.pipeline_config = _PipelineConfigShim(model_config)

    def _apply_teacache_coefficients(self, coefficients: Optional[dict] = None):
        return BasePipeline._apply_teacache_coefficients(self, coefficients)


class TestSetupTeacache:
    """Tests for _setup_cache_acceleration TeaCache coefficient matching and fail-early behavior."""

    def _make_pipeline_mock(self, checkpoint_name, use_ret_steps=False):
        return _PipelineTeacacheTestDouble(
            DiffusionModelConfig(
                pretrained_config=SimpleNamespace(
                    _name_or_path=f"/path/to/{checkpoint_name}/snapshot"
                ),
                cache=TeaCacheConfig(
                    teacache_thresh=0.3,
                    use_ret_steps=use_ret_steps,
                    coefficients=None,
                ),
                skip_create_weights_in_init=True,
            )
        )

    def _make_pipeline_teacache_enable_only(self, checkpoint_name, use_ret_steps=False):
        """Only use_ret_steps (+ defaults) so teacache_thresh may be omitted from explicit set."""
        return _PipelineTeacacheTestDouble(
            DiffusionModelConfig(
                pretrained_config=SimpleNamespace(
                    _name_or_path=f"/path/to/{checkpoint_name}/snapshot"
                ),
                cache=TeaCacheConfig(
                    use_ret_steps=use_ret_steps,
                    coefficients=None,
                ),
                skip_create_weights_in_init=True,
            )
        )

    def test_setup_cache_acceleration_raises_when_no_table_and_no_user_coefficients(self):
        """Fails if TeaCache is on but the pipeline passes no coefficient table."""
        pipeline = self._make_pipeline_mock("FLUX.1-dev")
        with pytest.raises(ValueError, match="no polynomial coefficients were resolved"):
            BasePipeline._apply_teacache_coefficients(pipeline, None)
            BasePipeline._setup_cache_acceleration(pipeline)

    def test_setup_cache_acceleration_raises_when_empty_table(self):
        """Same as no table: nothing to resolve from."""
        pipeline = self._make_pipeline_mock("FLUX.1-dev")
        with pytest.raises(ValueError, match="no polynomial coefficients were resolved"):
            BasePipeline._apply_teacache_coefficients(pipeline, {})
            BasePipeline._setup_cache_acceleration(pipeline)

    def test_matching_variant_selects_ret_steps_mode(self):
        """Nested table: use_ret_steps=True selects ret_steps coefficients."""
        pipeline = self._make_pipeline_mock("FLUX.1-dev", use_ret_steps=True)
        coefficients = {
            "dev": {"standard": [1.0, 2.0, 3.0], "ret_steps": [4.0, 5.0]},
        }
        with patch.object(TeaCacheBackend, "enable"):
            BasePipeline._apply_teacache_coefficients(pipeline, coefficients)
            BasePipeline._setup_cache_acceleration(pipeline)

        assert pipeline.model_config.teacache.coefficients == [4.0, 5.0]

    def test_flat_list_table_entry(self):
        """Table value may be a plain list (no standard/ret_steps nesting)."""
        pipeline = self._make_pipeline_mock("FLUX.1-dev")
        coefficients = {"dev": [11.0, 22.0, 33.0]}
        with patch.object(TeaCacheBackend, "enable"):
            BasePipeline._apply_teacache_coefficients(pipeline, coefficients)
            BasePipeline._setup_cache_acceleration(pipeline)

        assert pipeline.model_config.teacache.coefficients == [11.0, 22.0, 33.0]

    def test_default_thresh_from_table_when_user_did_not_set_teacache_thresh(self):
        """default_thresh applies when teacache_thresh was not explicitly set (exclude_unset)."""
        pipeline = self._make_pipeline_teacache_enable_only("FLUX.1-dev")
        builtin = {
            "dev": {
                "standard": [1.0, 2.0],
                "ret_steps": [3.0, 4.0],
                "default_thresh": 0.42,
            },
        }
        with patch.object(TeaCacheBackend, "enable"):
            BasePipeline._apply_teacache_coefficients(pipeline, builtin)
            BasePipeline._setup_cache_acceleration(pipeline)

        assert pipeline.model_config.teacache.coefficients == [1.0, 2.0]
        assert pipeline.model_config.teacache.teacache_thresh == 0.42

    def test_explicit_identity_coefficients_still_skip_table(self):
        """[1.0, 0.0] is a user override: no variant lookup, no ValueError on unknown path."""
        pipeline = self._make_pipeline_mock("FLUX.1-unknown-variant")
        pipeline.model_config.cache = TeaCacheConfig(
            teacache_thresh=0.3,
            coefficients=[1.0, 0.0],
        )
        with patch.object(TeaCacheBackend, "enable"):
            BasePipeline._apply_teacache_coefficients(
                pipeline,
                {"dev": {"standard": [99.0, 99.0]}},
            )
            BasePipeline._setup_cache_acceleration(pipeline)

        assert pipeline.model_config.teacache.coefficients == [1.0, 0.0]

    def test_matching_variant_selects_coefficients(self):
        """Picks coefficients whose key appears in checkpoint path."""
        pipeline = self._make_pipeline_mock("FLUX.1-dev")
        coefficients = {
            "dev": {"standard": [1.0, 2.0, 3.0], "ret_steps": [4.0, 5.0]},
            "schnell": {"standard": [10.0, 20.0]},
        }
        with patch.object(TeaCacheBackend, "enable"):
            BasePipeline._apply_teacache_coefficients(pipeline, coefficients)
            BasePipeline._setup_cache_acceleration(pipeline)

        assert pipeline.pipeline_config.teacache.coefficients == [1.0, 2.0, 3.0]

    def test_no_match_raises_valueerror(self):
        """Raises ValueError (fail-early) when no variant matches checkpoint."""
        pipeline = self._make_pipeline_mock("FLUX.1-unknown-variant")
        coefficients = {
            "dev": {"standard": [1.0, 2.0]},
            "schnell": {"standard": [10.0, 20.0]},
        }
        with pytest.raises(ValueError, match="No coefficients found"):
            BasePipeline._apply_teacache_coefficients(pipeline, coefficients)

    def test_disabled_teacache_is_noop(self):
        """No-op when cache is None (TeaCache not selected)."""
        pipeline = self._make_pipeline_mock("FLUX.1-dev")
        pipeline.pipeline_config = pipeline.pipeline_config.model_copy(update={"cache": None})

        BasePipeline._setup_cache_acceleration(pipeline)
        assert pipeline.cache_accelerator is None

    def test_user_configured_coefficients_skip_variant_matching(self):
        """Explicit TeaCacheConfig.coefficients skips dict lookup (no ValueError)."""
        pipeline = self._make_pipeline_mock("FLUX.1-unknown-variant")
        pipeline.model_config.cache = TeaCacheConfig(
            teacache_thresh=0.3,
            coefficients=[0.25, 0.5, 0.75],
        )
        builtin = {
            "dev": {"standard": [1.0, 2.0, 3.0], "ret_steps": [4.0, 5.0]},
        }
        with patch.object(TeaCacheBackend, "enable"):
            BasePipeline._apply_teacache_coefficients(pipeline, builtin)
            BasePipeline._setup_cache_acceleration(pipeline)

        assert pipeline.model_config.teacache.coefficients == [0.25, 0.5, 0.75]

    def test_user_configured_coefficients_take_precedence_over_builtin_table(self):
        """User coefficients are not overwritten when a built-in variant would also match."""
        pipeline = self._make_pipeline_mock("FLUX.1-dev")
        pipeline.model_config.cache = TeaCacheConfig(
            teacache_thresh=0.3,
            coefficients=[9.0, 8.0, 7.0],
        )
        builtin = {
            "dev": {"standard": [1.0, 2.0, 3.0], "ret_steps": [4.0, 5.0]},
        }
        with patch.object(TeaCacheBackend, "enable"):
            BasePipeline._apply_teacache_coefficients(pipeline, builtin)
            BasePipeline._setup_cache_acceleration(pipeline)

        assert pipeline.model_config.teacache.coefficients == [9.0, 8.0, 7.0]

    def test_apply_teacache_coefficients_only(self):
        """_apply_teacache_coefficients updates config without enabling backend."""
        pipeline = self._make_pipeline_mock("FLUX.1-unknown-variant")
        pipeline.model_config.cache = TeaCacheConfig(
            coefficients=[0.1, 0.2],
        )
        BasePipeline._apply_teacache_coefficients(pipeline, {"dev": {"standard": [99.0]}})
        assert pipeline.model_config.teacache.coefficients == [0.1, 0.2]

    def test_nested_table_missing_requested_mode_warns_then_raises_if_no_fallback(self):
        """Variant matches path but nested dict lacks 'standard' / 'ret_steps' entry for mode."""
        pipeline = self._make_pipeline_mock("FLUX.1-dev")
        # Only ret_steps; standard mode requested (use_ret_steps=False)
        coefficients = {"dev": {"ret_steps": [9.0, 8.0]}}
        # tensorrt_llm.logger does not propagate to the root logger, so pytest caplog
        # does not see these records; assert via the pipeline module's logger.warning.
        with patch("tensorrt_llm._torch.visual_gen.pipeline.logger.warning") as mock_warning:
            with pytest.raises(ValueError, match="No coefficients found"):
                BasePipeline._apply_teacache_coefficients(pipeline, coefficients)
        mock_warning.assert_called_once()
        joined = " ".join(str(a) for a in mock_warning.call_args[0])
        assert "matched variant" in joined


class TestTeaCacheConfigValidation:
    """TeaCacheConfig validation (no pipeline)."""

    def test_empty_coefficients_rejected(self):
        with pytest.raises(ValueError, match="cannot be empty"):
            TeaCacheConfig(coefficients=[])

    def test_empty_coefficients_2_rejected(self):
        with pytest.raises(ValueError, match="coefficients_2"):
            TeaCacheConfig(coefficients_2=[])


class TestTeaCacheAcceleratorRefresh:
    """TeaCacheAccelerator.refresh delegates to all registered backends."""

    def _make_accelerator(self, backends):
        from tensorrt_llm._torch.visual_gen.cache.teacache_accelerator import TeaCacheAccelerator

        acc = TeaCacheAccelerator.__new__(TeaCacheAccelerator)
        acc._backends = backends
        return acc

    def test_single_backend_refresh(self):
        backend = MagicMock()
        acc = self._make_accelerator([(MagicMock(), backend)])
        acc.refresh(50)
        backend.refresh.assert_called_once_with(50)

    def test_refreshes_two_distinct_backends(self):
        b1, b2 = MagicMock(), MagicMock()
        acc = self._make_accelerator([(MagicMock(), b1), (MagicMock(), b2)])
        acc.refresh(30)
        b1.refresh.assert_called_once_with(30)
        b2.refresh.assert_called_once_with(30)

    def test_no_backends_is_noop(self):
        acc = self._make_accelerator([])
        acc.refresh(10)  # should not raise


class TestQwenImageTeacacheTable:
    """Qwen-Image built-in coefficient table resolves for any checkpoint path containing 'qwen'."""

    def test_qwen_image_variant_resolves_from_checkpoint_path(self):
        from tensorrt_llm._torch.visual_gen.models.qwen_image.pipeline_qwen_image import (
            QWEN_IMAGE_TEACACHE_COEFFICIENTS,
        )

        pipeline = _PipelineTeacacheTestDouble(
            DiffusionModelConfig(
                pretrained_config=SimpleNamespace(_name_or_path="/weights/qwen-image/transformer"),
                cache=TeaCacheConfig(teacache_thresh=0.2),
                skip_create_weights_in_init=True,
            )
        )
        with patch.object(TeaCacheBackend, "enable"):
            BasePipeline._apply_teacache_coefficients(pipeline, QWEN_IMAGE_TEACACHE_COEFFICIENTS)
            BasePipeline._setup_cache_acceleration(pipeline)
        assert pipeline.model_config.teacache.coefficients is not None
        assert len(pipeline.model_config.teacache.coefficients) == 5

    def test_qwen_image_unrelated_path_raises_valueerror(self):
        from tensorrt_llm._torch.visual_gen.models.qwen_image.pipeline_qwen_image import (
            QWEN_IMAGE_TEACACHE_COEFFICIENTS,
        )

        pipeline = _PipelineTeacacheTestDouble(
            DiffusionModelConfig(
                pretrained_config=SimpleNamespace(
                    _name_or_path="/weights/some-other-model/transformer"
                ),
                cache=TeaCacheConfig(teacache_thresh=0.2),
                skip_create_weights_in_init=True,
            )
        )
        with pytest.raises(ValueError, match="No coefficients found"):
            BasePipeline._apply_teacache_coefficients(pipeline, QWEN_IMAGE_TEACACHE_COEFFICIENTS)

    def test_user_coefficients_take_precedence_over_builtin_table(self):
        from tensorrt_llm._torch.visual_gen.models.qwen_image.pipeline_qwen_image import (
            QWEN_IMAGE_TEACACHE_COEFFICIENTS,
        )

        pipeline = _PipelineTeacacheTestDouble(
            DiffusionModelConfig(
                pretrained_config=SimpleNamespace(_name_or_path="/weights/qwen-image/transformer"),
                cache=TeaCacheConfig(teacache_thresh=0.2, coefficients=[1.0, 2.0, 3.0]),
                skip_create_weights_in_init=True,
            )
        )
        with patch.object(TeaCacheBackend, "enable"):
            BasePipeline._apply_teacache_coefficients(pipeline, QWEN_IMAGE_TEACACHE_COEFFICIENTS)
            BasePipeline._setup_cache_acceleration(pipeline)
        assert pipeline.model_config.teacache.coefficients == [1.0, 2.0, 3.0]


@torch.no_grad()
def test_wan_timestep_construction_preserves_default_dtype() -> None:
    """Overlapping timestep constructors keep FP32 weights and the caller's default dtype."""
    from diffusers.models.embeddings import TimestepEmbedding
    from transformers.modeling_utils import local_torch_dtype

    from tensorrt_llm._torch.models.modeling_utils import MetaInitMode
    from tensorrt_llm._torch.visual_gen.models.wan.transformer_wan import WanTimeTextImageEmbedding

    class BF16ModelConfig(DiffusionModelConfig):
        @property
        def torch_dtype(self) -> torch.dtype:
            return torch.bfloat16

    entered = [Event(), Event()]
    resume = [Event(), Event()]
    worker = local()
    with torch.device("cpu"), local_torch_dtype(torch.float32):
        reference = TimestepEmbedding(in_channels=8, time_embed_dim=16).eval()
    sample = torch.linspace(-1, 1, 24, dtype=torch.float32).reshape(3, 8)

    def pause_first_weight(module, name, parameter):
        slot = getattr(worker, "slot", None)
        if slot is None or getattr(worker, "paused", False):
            return
        if isinstance(module, torch.nn.Linear) and name == "weight":
            worker.paused = True
            entered[slot].set()
            assert resume[slot].wait(10), "Timestep constructor was not released"

    def construct(slot):
        worker.slot = slot
        with torch.device("cpu"), MetaInitMode():
            return WanTimeTextImageEmbedding(
                dim=16,
                time_freq_dim=8,
                time_proj_dim=96,
                text_embed_dim=8,
                model_config=BF16ModelConfig(device="cpu", skip_create_weights_in_init=True),
            )

    with local_torch_dtype(torch.bfloat16):
        handle = torch.nn.modules.module.register_module_parameter_registration_hook(
            pause_first_weight
        )
        try:
            with ThreadPoolExecutor(max_workers=2) as pool:
                try:
                    first = pool.submit(construct, 0)
                    assert entered[0].wait(10), "First timestep constructor did not start"
                    unrelated_dtype = torch.empty(1).dtype
                    second = pool.submit(construct, 1)
                    assert entered[1].wait(10), "Second timestep constructor did not start"
                    resume[0].set()
                    first_embedder = first.result(timeout=10)
                    dtype_after_first = torch.get_default_dtype()
                    resume[1].set()
                    second_embedder = second.result(timeout=10)
                    dtype_after_second = torch.get_default_dtype()
                finally:
                    for event in resume:
                        event.set()
        finally:
            handle.remove()

        assert unrelated_dtype == torch.bfloat16
        assert dtype_after_first == torch.bfloat16
        assert dtype_after_second == torch.bfloat16
        for embedder in (first_embedder, second_embedder):
            assert all(p.dtype == torch.float32 for p in embedder.time_embedder.parameters())
            embedder.time_embedder.to_empty(device="cpu")
            embedder.time_embedder.load_state_dict(reference.state_dict())
            torch.testing.assert_close(
                embedder.time_embedder(sample), reference(sample), rtol=0, atol=0
            )


@pytest.mark.parametrize("per_token", [False, True], ids=["t2v", "i2v"])
@pytest.mark.parametrize("use_ret_steps", [False, True], ids=["standard", "ret_steps"])
@torch.no_grad()
def test_wan_teacache_timestep_embedding_matches_condition_embedder(
    per_token: bool, use_ret_steps: bool
) -> None:
    """L1/T1: TeaCache timestep embeddings match Wan's normal condition embedder.

    Compare standard/ret_steps outputs against the same weights and timesteps,
    preserving batch and per-token dimensions for image-conditioned timesteps.
    """
    from tensorrt_llm._torch.visual_gen.models.wan.pipeline_wan import WanPipeline
    from tensorrt_llm._torch.visual_gen.models.wan.transformer_wan import WanTimeTextImageEmbedding

    class FP32ModelConfig(DiffusionModelConfig):
        @property
        def torch_dtype(self) -> torch.dtype:
            return torch.float32

    dim = 8
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.manual_seed(0)
        condition_embedder = WanTimeTextImageEmbedding(
            dim=dim,
            time_freq_dim=8,
            time_proj_dim=6 * dim,
            text_embed_dim=8,
            model_config=FP32ModelConfig(device="cpu"),
        ).eval()
        # TRT-LLM Linear allocates empty weights; initialize the real projection.
        torch.nn.init.normal_(condition_embedder.time_proj.weight, std=0.1)
        torch.nn.init.normal_(condition_embedder.time_proj.bias, std=0.1)
        encoder_hidden_states = torch.randn(2, 2, 8)
        raw_timestep = torch.tensor(
            [[0.0, 750.0, 500.0], [0.0, 250.0, 125.0]] if per_token else [750.0, 250.0],
            dtype=torch.float32,
        )

    pipeline = SimpleNamespace(
        scheduler=SimpleNamespace(config=SimpleNamespace(num_train_timesteps=1000)),
        pipeline_config=SimpleNamespace(teacache=TeaCacheConfig(use_ret_steps=use_ret_steps)),
    )
    actual = WanPipeline._compute_wan_timestep_embedding(
        pipeline,
        SimpleNamespace(condition_embedder=condition_embedder),
        timestep=raw_timestep / 1000,
        encoder_hidden_states=encoder_hidden_states,
    )
    temb, temb_proj, _, _ = condition_embedder(
        raw_timestep.flatten(),
        encoder_hidden_states,
        timestep_seq_len=raw_timestep.shape[1] if per_token else None,
    )
    expected = temb_proj if use_ret_steps else temb

    assert actual.shape == (*raw_timestep.shape, 6 * dim if use_ret_steps else dim)
    assert not torch.equal(actual[0], actual[1])
    if per_token:
        assert not torch.equal(actual[:, 0], actual[:, 1])
    reference_norm = torch.linalg.vector_norm(expected)
    assert reference_norm > 0
    relative_l2 = (torch.linalg.vector_norm(actual - expected) / reference_norm).item()
    cosine = torch.nn.functional.cosine_similarity(
        actual.flatten(), expected.flatten(), dim=0
    ).item()
    max_abs = (actual - expected).abs().max().item()
    diagnostic = (
        f"Wan TeaCache {use_ret_steps=}, dtype={actual.dtype}, shape={tuple(actual.shape)}, "
        f"relative_l2={relative_l2:.3e}, cosine={cosine:.8f}, max_abs={max_abs:.3e}"
    )
    print(diagnostic)
    assert relative_l2 <= 1e-2 and cosine >= 0.9999 and max_abs <= 1e-3, diagnostic


@pytest.mark.parametrize("pipeline_name", ["t2v", "i2v"])
@torch.no_grad()
def test_wan_teacache_bf16_standard_embedding_matches_forward(pipeline_name: str) -> None:
    """Both extractors return the same BF16-rounded embedding as the normal forward path."""
    from tensorrt_llm._torch.visual_gen.models.wan.pipeline_wan import WanPipeline
    from tensorrt_llm._torch.visual_gen.models.wan.pipeline_wan_i2v import WanImageToVideoPipeline
    from tensorrt_llm._torch.visual_gen.models.wan.transformer_wan import WanTimeTextImageEmbedding

    class BF16ModelConfig(DiffusionModelConfig):
        @property
        def torch_dtype(self) -> torch.dtype:
            return torch.bfloat16

    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.random.default_generator.manual_seed(123)
        embedder = WanTimeTextImageEmbedding(
            dim=8,
            time_freq_dim=8,
            time_proj_dim=48,
            text_embed_dim=8,
            model_config=BF16ModelConfig(device="cpu"),
        ).eval()
        assert all(p.dtype == torch.float32 for p in embedder.time_embedder.parameters())
        embedder.text_embedder.to(torch.bfloat16)
        torch.nn.init.normal_(embedder.time_proj.weight, std=0.1)
        torch.nn.init.normal_(embedder.time_proj.bias, std=0.1)
        encoder_hidden_states = torch.randn(2, 2, 8, dtype=torch.bfloat16)
        raw_timestep = torch.tensor([750.0, 250.0], dtype=torch.float32)
        expected = embedder(raw_timestep, encoder_hidden_states)[0].float()

    pipeline = SimpleNamespace(
        scheduler=SimpleNamespace(config=SimpleNamespace(num_train_timesteps=1000)),
        pipeline_config=SimpleNamespace(teacache=TeaCacheConfig(use_ret_steps=False)),
    )
    pipeline_cls = {"t2v": WanPipeline, "i2v": WanImageToVideoPipeline}[pipeline_name]
    actual = pipeline_cls._compute_wan_timestep_embedding(
        pipeline,
        SimpleNamespace(condition_embedder=embedder),
        timestep=raw_timestep / 1000,
        encoder_hidden_states=encoder_hidden_states,
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


class _TupleTransformer(torch.nn.Module):
    def forward(
        self,
        hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        return_dict: bool = False,
    ) -> tuple[torch.Tensor]:
        assert not return_dict
        return (hidden_states + 1,)


def _identity_timestep_embedding(
    _module: torch.nn.Module,
    timestep: torch.Tensor,
    **_kwargs,
) -> torch.Tensor:
    return timestep


def test_teacache_preserves_tuple_output_on_cache_miss_and_hit() -> None:
    transformer = _TupleTransformer()
    register_extractor_from_config(
        ExtractorConfig(
            model_class_name=transformer.__class__.__name__,
            timestep_embed_fn=_identity_timestep_embedding,
            forward_params=["hidden_states", "timestep", "return_dict"],
            return_dict_default=False,
            return_tuple_when_return_dict_false=True,
        )
    )
    backend = TeaCacheBackend(
        TeaCacheConfig(
            coefficients=[0.0, 0.0],
            teacache_thresh=0.2,
            use_ret_steps=False,
        )
    )
    backend.enable(transformer)
    backend.refresh(num_inference_steps=4)

    hidden_states = torch.zeros(1, 8, 4)
    timestep = torch.ones(1, 4)
    try:
        cache_miss = transformer(hidden_states, timestep, return_dict=False)
        cache_hit = transformer(hidden_states, timestep, return_dict=False)
        cache_stats = backend.get_stats()
    finally:
        backend.disable(transformer)

    assert isinstance(cache_miss, tuple)
    assert isinstance(cache_hit, tuple)
    torch.testing.assert_close(cache_miss[0], hidden_states + 1)
    torch.testing.assert_close(cache_hit[0], hidden_states + 1)
    assert cache_stats["cached"] == 1


class _TensorTransformer(torch.nn.Module):
    def forward(
        self,
        hidden_states: torch.Tensor,
        timestep: torch.Tensor,
    ) -> torch.Tensor:
        return hidden_states + timestep[:, :1].unsqueeze(-1)


def test_teacache_preserves_tensor_output_on_cache_miss_and_hit() -> None:
    transformer = _TensorTransformer()
    register_extractor_from_config(
        ExtractorConfig(
            model_class_name=transformer.__class__.__name__,
            timestep_embed_fn=_identity_timestep_embedding,
            forward_params=["hidden_states", "timestep"],
            return_dict_default=False,
        )
    )
    backend = TeaCacheBackend(
        TeaCacheConfig(
            coefficients=[0.0, 0.0],
            teacache_thresh=0.2,
            use_ret_steps=False,
        )
    )
    backend.enable(transformer)
    backend.refresh(num_inference_steps=4)

    hidden_states = torch.zeros(1, 8, 4)
    timestep = torch.ones(1, 4)
    try:
        cache_miss = transformer(hidden_states, timestep)
        cache_hit = transformer(hidden_states, timestep)
        cache_stats = backend.get_stats()
    finally:
        backend.disable(transformer)

    assert isinstance(cache_miss, torch.Tensor)
    assert isinstance(cache_hit, torch.Tensor)
    torch.testing.assert_close(cache_miss, hidden_states + 1)
    torch.testing.assert_close(cache_hit, hidden_states + 1)
    assert cache_stats["cached"] == 1


class TestFlux2TeacacheTable:
    """FLUX.2 built-in coefficient table (dev variant)."""

    def test_flux2_dev_variant_resolves_from_checkpoint_path(self):
        from tensorrt_llm._torch.visual_gen.models.flux.pipeline_flux2 import (
            FLUX2_TEACACHE_COEFFICIENTS,
        )

        pipeline = _PipelineTeacacheTestDouble(
            DiffusionModelConfig(
                pretrained_config=SimpleNamespace(
                    _name_or_path="/weights/black-forest-labs/FLUX.2-dev/snapshot"
                ),
                cache=TeaCacheConfig(teacache_thresh=0.2),
                skip_create_weights_in_init=True,
            )
        )
        with patch.object(TeaCacheBackend, "enable"):
            BasePipeline._apply_teacache_coefficients(pipeline, FLUX2_TEACACHE_COEFFICIENTS)
            BasePipeline._setup_cache_acceleration(pipeline)
        assert pipeline.model_config.teacache.coefficients is not None
        assert len(pipeline.model_config.teacache.coefficients) >= 2


class TestExplicitTeaCacheCoefficientsRequired:
    """LTX-2 and Wan 2.2 have no built-in TeaCache tables; teacache requires user coefficients."""

    def test_ltx2_raises_when_teacache_enabled_without_coefficients(self):
        from tensorrt_llm._torch.visual_gen.models.ltx2.pipeline_ltx2 import LTX2Pipeline

        pipe = object.__new__(LTX2Pipeline)
        pipe.transformer = MagicMock()
        pipe.model_config = DiffusionModelConfig(
            pretrained_config=SimpleNamespace(),
            cache=TeaCacheConfig(coefficients=None),
            skip_create_weights_in_init=True,
        )
        pipe.pipeline_config = _PipelineConfigShim(pipe.model_config)
        with patch.object(BasePipeline, "post_load_weights", lambda self: None):
            with pytest.raises(ValueError, match="LTX-2 requires explicit teacache.coefficients"):
                LTX2Pipeline.post_load_weights(pipe)

    def test_ltx2_succeeds_with_explicit_coefficients(self):
        from tensorrt_llm._torch.visual_gen.models.ltx2.pipeline_ltx2 import LTX2Pipeline

        pipe = object.__new__(LTX2Pipeline)
        pipe.transformer = MagicMock()
        pipe.model_config = DiffusionModelConfig(
            pretrained_config=SimpleNamespace(),
            cache=TeaCacheConfig(
                coefficients=[1.0, 2.0, 3.0],
            ),
            skip_create_weights_in_init=True,
        )
        pipe.pipeline_config = _PipelineConfigShim(pipe.model_config)
        with patch.object(BasePipeline, "post_load_weights", lambda self: None):
            with patch(
                "tensorrt_llm._torch.visual_gen.models.ltx2.pipeline_ltx2.register_extractor"
            ):
                with patch.object(TeaCacheBackend, "enable"):
                    LTX2Pipeline.post_load_weights(pipe)
                    BasePipeline._setup_cache_acceleration(pipe)
        assert pipe.cache_accelerator is not None

    def test_wan22_raises_when_teacache_enabled_without_both_coefficient_lists(self):
        from tensorrt_llm._torch.visual_gen.models.wan.pipeline_wan import WanPipeline

        pipe = object.__new__(WanPipeline)
        pipe.transformer = MagicMock()
        pipe.transformer_2 = MagicMock()
        pipe.is_wan22 = True
        pipe.is_wan22_14b = True
        pipe.model_config = DiffusionModelConfig(
            pretrained_config=SimpleNamespace(
                _name_or_path="/models/wan14b/snapshot", boundary_ratio=0.2
            ),
            cache=TeaCacheConfig(
                coefficients=None,
                coefficients_2=None,
            ),
            skip_create_weights_in_init=True,
        )
        pipe.pipeline_config = _PipelineConfigShim(pipe.model_config)
        with patch.object(BasePipeline, "post_load_weights", lambda self: None):
            with patch(
                "tensorrt_llm._torch.visual_gen.models.wan.pipeline_wan.register_extractor_from_config"
            ):
                with pytest.raises(ValueError, match="Wan 2.2 TeaCache requires explicit"):
                    WanPipeline.post_load_weights(pipe)

    def test_wan22_i2v_raises_when_teacache_enabled_without_both_coefficient_lists(self):
        from tensorrt_llm._torch.visual_gen.models.wan.pipeline_wan_i2v import (
            WanImageToVideoPipeline,
        )

        pipe = object.__new__(WanImageToVideoPipeline)
        pipe.transformer = MagicMock()
        pipe.transformer_2 = MagicMock()
        pipe.is_wan22 = True
        pipe.is_wan22_14b = True
        pipe.model_config = DiffusionModelConfig(
            pretrained_config=SimpleNamespace(
                _name_or_path="/models/wan720p/snapshot", boundary_ratio=0.2
            ),
            cache=TeaCacheConfig(
                coefficients=None,
                coefficients_2=None,
            ),
            skip_create_weights_in_init=True,
        )
        pipe.pipeline_config = _PipelineConfigShim(pipe.model_config)
        with patch.object(BasePipeline, "post_load_weights", lambda self: None):
            with patch(
                "tensorrt_llm._torch.visual_gen.models.wan.pipeline_wan_i2v.register_extractor_from_config"
            ):
                with pytest.raises(ValueError, match="Wan 2.2 TeaCache requires explicit"):
                    WanImageToVideoPipeline.post_load_weights(pipe)

    def test_wan22_t2v_installs_two_teacache_backends_when_coefficients_provided(self):
        from tensorrt_llm._torch.visual_gen.cache.teacache_accelerator import TeaCacheAccelerator
        from tensorrt_llm._torch.visual_gen.models.wan.pipeline_wan import WanPipeline

        pipe = object.__new__(WanPipeline)
        pipe.transformer = MagicMock()
        pipe.transformer_2 = MagicMock()
        pipe.is_wan22 = True
        pipe.is_wan22_14b = True
        pipe.model_config = DiffusionModelConfig(
            pretrained_config=SimpleNamespace(_name_or_path="/wan/snapshot", boundary_ratio=0.2),
            cache=TeaCacheConfig(
                coefficients=[1.0, 2.0],
                coefficients_2=[3.0, 4.0],
            ),
            skip_create_weights_in_init=True,
        )
        pipe.pipeline_config = _PipelineConfigShim(pipe.model_config)
        mock_enable = MagicMock()
        backend_a = MagicMock()
        backend_a.enable = mock_enable
        backend_b = MagicMock()
        backend_b.enable = mock_enable
        with patch.object(BasePipeline, "post_load_weights", lambda self: None):
            with patch(
                "tensorrt_llm._torch.visual_gen.models.wan.pipeline_wan.register_extractor_from_config"
            ):
                with patch(
                    "tensorrt_llm._torch.visual_gen.cache.teacache_accelerator.TeaCacheBackend"
                ) as TB:
                    TB.side_effect = [backend_a, backend_b]
                    WanPipeline.post_load_weights(pipe)
                    BasePipeline._setup_cache_acceleration(pipe)
        assert TB.call_count == 2
        assert mock_enable.call_count == 2
        assert isinstance(pipe.cache_accelerator, TeaCacheAccelerator)
        assert len(pipe.cache_accelerator.backends) == 2

    def test_wan22_t2v_transformer_gets_coefficients_and_transformer_2_gets_coefficients_2(self):
        from tensorrt_llm._torch.visual_gen.models.wan.pipeline_wan import WanPipeline

        pipe = object.__new__(WanPipeline)
        pipe.transformer = MagicMock()
        pipe.transformer_2 = MagicMock()
        pipe.is_wan22 = True
        pipe.is_wan22_14b = True
        pipe.model_config = DiffusionModelConfig(
            pretrained_config=SimpleNamespace(_name_or_path="/wan/snapshot", boundary_ratio=0.2),
            cache=TeaCacheConfig(
                coefficients=[1.0, 2.0],
                coefficients_2=[3.0, 4.0],
            ),
            skip_create_weights_in_init=True,
        )
        pipe.pipeline_config = _PipelineConfigShim(pipe.model_config)
        with patch.object(BasePipeline, "post_load_weights", lambda self: None):
            with patch(
                "tensorrt_llm._torch.visual_gen.models.wan.pipeline_wan.register_extractor_from_config"
            ):
                with patch(
                    "tensorrt_llm._torch.visual_gen.cache.teacache_accelerator.TeaCacheBackend"
                ) as TB:
                    TB.return_value = MagicMock()
                    WanPipeline.post_load_weights(pipe)
                    BasePipeline._setup_cache_acceleration(pipe)

        assert TB.call_count == 2
        cfg_high = TB.call_args_list[0][0][0]
        cfg_low = TB.call_args_list[1][0][0]
        assert cfg_high.coefficients == [1.0, 2.0]
        assert cfg_low.coefficients == [3.0, 4.0]

    def test_wan22_i2v_transformer_gets_coefficients_and_transformer_2_gets_coefficients_2(self):
        from tensorrt_llm._torch.visual_gen.models.wan.pipeline_wan_i2v import (
            WanImageToVideoPipeline,
        )

        pipe = object.__new__(WanImageToVideoPipeline)
        pipe.transformer = MagicMock()
        pipe.transformer_2 = MagicMock()
        pipe.is_wan22 = True
        pipe.is_wan22_14b = True
        pipe.model_config = DiffusionModelConfig(
            pretrained_config=SimpleNamespace(_name_or_path="/wan/snapshot", boundary_ratio=0.2),
            cache=TeaCacheConfig(
                coefficients=[5.0, 6.0],
                coefficients_2=[7.0, 8.0],
            ),
            skip_create_weights_in_init=True,
        )
        pipe.pipeline_config = _PipelineConfigShim(pipe.model_config)
        with patch.object(BasePipeline, "post_load_weights", lambda self: None):
            with patch(
                "tensorrt_llm._torch.visual_gen.models.wan.pipeline_wan_i2v.register_extractor_from_config"
            ):
                with patch(
                    "tensorrt_llm._torch.visual_gen.cache.teacache_accelerator.TeaCacheBackend"
                ) as TB:
                    TB.return_value = MagicMock()
                    WanImageToVideoPipeline.post_load_weights(pipe)
                    BasePipeline._setup_cache_acceleration(pipe)

        assert TB.call_count == 2
        cfg_high = TB.call_args_list[0][0][0]
        cfg_low = TB.call_args_list[1][0][0]
        assert cfg_high.coefficients == [5.0, 6.0]
        assert cfg_low.coefficients == [7.0, 8.0]

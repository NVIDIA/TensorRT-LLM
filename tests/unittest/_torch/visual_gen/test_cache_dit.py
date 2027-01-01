# SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for Cache-DiT in visual generation.

Wan 2.2 step-split logic is covered with small CPU-side tests. Wan, FLUX, and LTX-2
integration tests run on GPU when CUDA is available; cache-dit is a required dependency
(requirements.txt), so a missing install fails loudly rather than skipping. The checkpoints
they need are resolved under LLM_MODELS_ROOT and fail loudly when unavailable.
"""

from __future__ import annotations

import contextlib
import logging
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
import torch
from utils.llm_data import get_checkpoint

from tensorrt_llm._torch.visual_gen.cache.cache_dit_enablers import split_wan22_inference_steps

if TYPE_CHECKING:
    from tensorrt_llm._torch.visual_gen.models.ltx2.text_cache import TextCache
    from tensorrt_llm._torch.visual_gen.models.ltx23.ltx23_core.modality import LTX23Modality
    from tensorrt_llm._torch.visual_gen.models.ltx23.transformer_ltx23 import LTX23Model

    _TinyCacheModel = tuple[LTX23Model, dict, LTX23Modality, LTX23Modality, TextCache]

# ---------------------------------------------------------------------------
# Integration prerequisites
# ---------------------------------------------------------------------------

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA not available",
)

_WAN_SUBDIR = "Wan2.1-T2V-1.3B-Diffusers"
_FLUX_SUBDIR = "FLUX.1-dev"
_QWEN_IMAGE_SUBDIR = "qwen-image"
_LTX2_CHECKPOINT_SUBDIR = "LTX-2/ltx-2-19b-dev.safetensors"
_LTX2_TEXT_ENCODER_SUBDIR = "gemma/gemma-3-12b-it"


@pytest.mark.cpu_only
@pytest.mark.parametrize("blockwise", [False, True], ids=["wan", "flux"])
def test_cache_dit_graph_capture_policy(blockwise: bool) -> None:
    """Wan warns about whole-forward replay. FLUX installs per-block graphs."""
    from tensorrt_llm._torch.visual_gen import pipeline
    from tensorrt_llm._torch.visual_gen.models.flux.pipeline_flux import FluxPipeline
    from tensorrt_llm._torch.visual_gen.models.wan.pipeline_wan import WanPipeline
    from tensorrt_llm.visual_gen.args import CacheDiTConfig

    pipeline_class = FluxPipeline if blockwise else WanPipeline
    pipe = pipeline_class.__new__(pipeline_class)
    torch.nn.Module.__init__(pipe)
    pipe.pipeline_config = SimpleNamespace(
        cache_backend="cache_dit",
        cache_dit=CacheDiTConfig(max_warmup_steps=2),
        cuda_graph=SimpleNamespace(enable=True),
    )
    pipe._cuda_graph_runners = {} if blockwise else {"transformer": object()}
    with (
        patch.object(pipeline, "CacheDiTAccelerator", autospec=True) as accelerator,
        patch.object(pipe, "_setup_blockwise_cuda_graphs") as setup_blocks,
        patch.object(pipeline.logger, "warning") as warning,
    ):
        pipe._setup_cache_acceleration()
        accelerator.return_value.wrap.assert_called_once_with()
        if blockwise:
            setup_blocks.assert_called_once_with()
            warning.assert_not_called()
        else:
            setup_blocks.assert_not_called()
            warning.assert_called_once()
            assert "whole-forward CUDA graph" in warning.call_args.args[0]
            assert "Graph capture can fail when max_warmup_steps <= 2" in warning.call_args.args[0]


@pytest.fixture
def ltx23_tiny_cache_model() -> _TinyCacheModel:
    """Build real dual-stream blocks and nonzero conditions, without a checkpoint."""
    from _torch.visual_gen.test_ltx2_transformer import (
        _init_all_weights,
        _make_audio_positions,
        _make_video_positions,
    )

    from tensorrt_llm._torch.visual_gen.config import DiffusionModelConfig
    from tensorrt_llm._torch.visual_gen.models.ltx23.ltx23_core.modality import LTX23Modality
    from tensorrt_llm._torch.visual_gen.models.ltx23.transformer_ltx23 import LTX23Model
    from tensorrt_llm.visual_gen.args import AttentionConfig

    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.random.default_generator.manual_seed(42)
        torch.cuda.manual_seed(42)
        config = DiffusionModelConfig(attention=AttentionConfig(backend="VANILLA"))
        kwargs = dict(
            num_attention_heads=1,
            attention_head_dim=128,
            audio_num_attention_heads=1,
            audio_attention_head_dim=64,
            in_channels=16,
            out_channels=16,
            audio_in_channels=16,
            audio_out_channels=16,
            cross_attention_dim=128,
            audio_cross_attention_dim=64,
            caption_channels=128,
            num_layers=4,
            positional_embedding_max_pos=[4, 32, 32],
            audio_positional_embedding_max_pos=[4],
        )
        model = LTX23Model(model_config=config, **kwargs).to("cuda", torch.bfloat16).eval()
        _init_all_weights(model)
        video = LTX23Modality(
            latent=torch.randn(1, 8, 16, device="cuda", dtype=torch.bfloat16),
            timesteps=torch.tensor([0.8], device="cuda"),
            sigma=torch.tensor([0.8], device="cuda"),
            positions=_make_video_positions(1, 8, 2, 2, 2, torch.device("cuda")),
            context=torch.randn(1, 8, 128, device="cuda", dtype=torch.bfloat16),
        )
        audio = LTX23Modality(
            latent=torch.randn(1, 4, 16, device="cuda", dtype=torch.bfloat16),
            timesteps=torch.tensor([0.6], device="cuda"),
            sigma=torch.tensor([0.6], device="cuda"),
            positions=_make_audio_positions(1, 4, torch.device("cuda")),
            context=torch.randn(1, 8, 64, device="cuda", dtype=torch.bfloat16),
        )
        cache = model.prepare_text_cache(
            video_context=video.context,
            audio_context=audio.context,
            video_positions=video.positions,
            audio_positions=audio.positions,
            video_context_mask=None,
            audio_context_mask=None,
            dtype=torch.bfloat16,
        )
    return model, kwargs, video, audio, cache


@requires_cuda
@pytest.mark.parametrize("full_compute", [True, False])
def test_ltx23_cache_dit_numerics_and_real_hits(
    ltx23_tiny_cache_model: _TinyCacheModel, full_compute: bool
) -> None:
    """The adapter preserves full computation; an independently configured run really skips."""
    import cache_dit

    from tensorrt_llm._torch.visual_gen.cache.cache_dit_enablers import enable_cache_dit_for_ltx2
    from tensorrt_llm._torch.visual_gen.models.ltx23.transformer_ltx23 import LTX23Model
    from tensorrt_llm.visual_gen.args import CacheDiTConfig

    model, kwargs, video, audio, text_cache = ltx23_tiny_cache_model
    cfg = CacheDiTConfig(max_warmup_steps=8 if full_compute else 0, residual_diff_threshold=1e6)
    config = model.model_config.model_copy(update={"cache": cfg})
    cached = LTX23Model(model_config=config, **kwargs).to("cuda", torch.bfloat16).eval()
    # Recreate checkpoint keys, leaving block wrapping and QKV fusion to load_weights.
    checkpoint = {}
    for name, tensor in model.state_dict().items():
        if ".qkv_proj." in name:
            for proj, chunk in zip(("to_q", "to_k", "to_v"), tensor.chunk(3), strict=True):
                checkpoint[name.replace(".qkv_proj.", f".{proj}.")] = chunk
        else:
            key = name.replace("ff.up_proj.", "ff.net.0.proj.").replace(
                "ff.down_proj.", "ff.net.2."
            )
            key = key.replace(".norm_q.", ".q_norm.").replace(".norm_k.", ".k_norm.")
            checkpoint[key] = tensor
    cached.load_weights(checkpoint)
    for (name, reference), value in zip(model.named_parameters(), cached.parameters(), strict=True):
        assert torch.equal(value, reference), name
    with (
        torch.inference_mode(),
        patch.object(
            cached.transformer_blocks[0], "forward", side_effect=RuntimeError("block failed")
        ),
    ):
        with pytest.raises(RuntimeError, match="block failed"):
            cached(video, audio, text_cache=text_cache)
        assert cached._cache_dit_video_args is cached._cache_dit_audio_args is None
    enabled = enable_cache_dit_for_ltx2(SimpleNamespace(transformer=cached), cfg)
    cacheable_block_calls = 0

    def _count_cacheable_block(_module, _args) -> None:
        nonlocal cacheable_block_calls
        cacheable_block_calls += 1

    hook = cached.transformer_blocks[1].register_forward_pre_hook(_count_cacheable_block)
    try:
        enabled.refresh(4)
        with torch.inference_mode():
            expected = model(video, audio, text_cache=text_cache)
            for _ in range(4):
                actual = cached(video, audio, text_cache=text_cache)
                assert cached._cache_dit_video_args is cached._cache_dit_audio_args is None
                torch.testing.assert_close(actual, expected, rtol=1.6e-2, atol=1e-2)
                for stream, value, reference in zip(
                    ("video", "audio"), actual, expected, strict=True
                ):
                    assert value is not None and reference is not None
                    assert torch.isfinite(value).all() and value.shape == reference.shape
                    if full_compute:
                        assert torch.equal(value, reference), stream
        stats = {"transformer_0": cache_dit.summary(cached, details=False)}
        hits = _total_accumulated_cached_steps(stats)
        # With warmup disabled, the first call fills the cache and the next three hit.
        assert hits == (0 if full_compute else 3)
        assert cacheable_block_calls == (4 if full_compute else 1)
    finally:
        hook.remove()
        enabled.disable()


@requires_cuda
def test_ltx23_teacache_actually_skips(
    ltx23_tiny_cache_model: _TinyCacheModel, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Controlled coefficients exercise a cache hit, not a claimed model calibration."""
    from tensorrt_llm._torch.visual_gen.cache import teacache
    from tensorrt_llm._torch.visual_gen.models.ltx2.pipeline_ltx2 import (
        LTX2Pipeline,
        LTX2TeaCacheExtractor,
    )
    from tensorrt_llm.visual_gen.args import TeaCacheConfig

    model, _, video, audio, text_cache = ltx23_tiny_cache_model
    monkeypatch.setitem(
        teacache._EXTRACTORS,
        "LTX23Model",
        LTX2TeaCacheExtractor(LTX2Pipeline._compute_ltx2_timestep_embedding),
    )
    backend = teacache.TeaCacheBackend(TeaCacheConfig(coefficients=[0.0]))
    with torch.inference_mode():
        expected = model(video, audio, text_cache=text_cache)
    backend.enable(model)
    try:
        backend.refresh(4)
        with torch.inference_mode():
            for _ in range(4):
                output = model(video, audio, text_cache=text_cache)
                assert all(value is not None and torch.isfinite(value).all() for value in output)
                torch.testing.assert_close(output, expected, rtol=1.6e-2, atol=1e-2)
        # TeaCache always computes the first and last steps in the default mode.
        assert backend.get_stats()["cached"] == 2
    finally:
        backend.disable(model)


@contextlib.contextmanager
def _suppress_stdlib_logging_for_cache_dit():
    """Silence cache_dit's stdlib logging under pytest capture (closed stdout/stderr).

    Wrap the full Cache-DiT window: load (wrap), denoise (get_stats), and teardown
    (disable_cache)—not only right after forward.

    Do not nest this context manager: logging.disable(NOTSET) in finally resets the
    process-wide disable level and would undo an outer scope.
    """
    logging.disable(logging.CRITICAL + 1)
    try:
        yield
    finally:
        logging.disable(logging.NOTSET)


def _total_accumulated_cached_steps(stats: dict) -> int:
    """Sum cached steps across distinct Cache-DiT contexts in get_stats() values.

    ``cache_dit.summary(transformer)`` appends a transformer-level ``CacheStats``
    after the block-group entries for the same context. Count each named context
    once per transformer.

    Counts both accumulated_cached_steps (single-pass / batched-CFG models) and
    cfg_accumulated_cached_steps (models with has_separate_cfg=True, e.g. Qwen-Image
    which runs two separate forward passes per step for true CFG).
    """
    total = 0
    for _key, val in stats.items():
        entries = val if isinstance(val, list) else [val]
        seen_contexts: set[str] = set()
        for entry in entries:
            cache_options = getattr(entry, "cache_options", None)
            context_name = cache_options.get("name") if isinstance(cache_options, dict) else None
            if context_name is not None:
                if context_name in seen_contexts:
                    continue
                seen_contexts.add(context_name)
            if hasattr(entry, "accumulated_cached_steps"):
                total += int(entry.accumulated_cached_steps)
            if hasattr(entry, "cfg_accumulated_cached_steps"):
                total += int(entry.cfg_accumulated_cached_steps)
    return total


def _cache_dit_captured_blocks(transformer: torch.nn.Module) -> list[torch.nn.Module]:
    """Block modules cache_dit captured at enable time.

    cache_dit replaces ``transformer.forward`` with a ``functools.partial``
    whose closure holds the UnifiedBlocks mapping; each cached-blocks module
    keeps the block list it captured on ``.transformer_blocks``. Walk the
    closure graph to collect those blocks so tests can assert on the exact
    module references cache_dit drives at denoise time.
    """
    fwd = transformer.forward
    stack = [getattr(fwd, "func", fwd)]
    seen: set[int] = set()
    captured: list[torch.nn.Module] = []
    while stack:
        obj = stack.pop()
        if id(obj) in seen:
            continue
        seen.add(id(obj))
        closure = getattr(obj, "__closure__", None)
        if closure:
            for cell in closure:
                try:
                    stack.append(cell.cell_contents)
                except ValueError:
                    pass  # empty cell
        elif isinstance(obj, dict):
            stack.extend(obj.values())
        elif isinstance(obj, torch.nn.ModuleList):
            stack.extend(obj)
        elif isinstance(obj, torch.nn.Module) and hasattr(obj, "transformer_blocks"):
            captured.extend(obj.transformer_blocks)
    return captured


# ---------------------------------------------------------------------------
# 1) Wan 2.2 high/low step split (no mocks)
# ---------------------------------------------------------------------------


class _FixedTimestepScheduler:
    """Scheduler stub: set_timesteps is a no-op; timesteps stay fixed for the test."""

    def __init__(self, timesteps: torch.Tensor):
        self.timesteps = timesteps
        self.config = SimpleNamespace(num_train_timesteps=1000)

    def set_timesteps(self, n: int, device=None) -> None:
        del n, device


class _MiniWan22Pipeline:
    """Minimal object satisfying the split_wan22_inference_steps protocol."""

    def __init__(self, boundary_ratio: float | None, timestep_values: list[float]):
        self.boundary_ratio = boundary_ratio
        self.scheduler = _FixedTimestepScheduler(torch.tensor(timestep_values, dtype=torch.float32))
        self.transformer = torch.nn.Linear(1, 1)


@pytest.mark.cpu_only
class TestSplitWan22InferenceSteps:
    def test_counts_high_noise_at_default_boundary(self):
        pipeline = _MiniWan22Pipeline(
            0.42,
            [999.0, 800.0, 400.0, 200.0, 50.0, 10.0],
        )
        high, low = split_wan22_inference_steps(pipeline, 6)
        assert high == 2
        assert low == 4

    def test_boundary_ratio_none_counts_all_as_high(self):
        pipeline = _MiniWan22Pipeline(None, [500.0, 400.0, 300.0])
        high, low = split_wan22_inference_steps(pipeline, 3)
        assert high == 3
        assert low == 0

    def test_boundary_zero_all_timesteps_high(self):
        pipeline = _MiniWan22Pipeline(0.0, [999.0, 1.0])
        high, low = split_wan22_inference_steps(pipeline, 2)
        assert high == 2
        assert low == 0

    def test_boundary_one_all_timesteps_low(self):
        pipeline = _MiniWan22Pipeline(1.0, [999.0, 500.0])
        high, low = split_wan22_inference_steps(pipeline, 2)
        assert high == 0
        assert low == 2


@pytest.mark.cpu_only
class TestTotalAccumulatedCachedSteps:
    def test_deduplicates_block_and_transformer_summary_entries(self):
        from cache_dit.summary import CacheStats

        single_group = {
            "transformer_0": [
                CacheStats(
                    cache_options={"name": "transformer_blocks_1"},
                    accumulated_cached_steps=3,
                ),
                CacheStats(
                    cache_options={"name": "transformer_blocks_1"},
                    accumulated_cached_steps=3,
                ),
            ]
        }
        assert _total_accumulated_cached_steps(single_group) == 3

        two_groups = {
            "transformer_0": [
                CacheStats(
                    cache_options={"name": "single_transformer_blocks_1"},
                    accumulated_cached_steps=2,
                ),
                CacheStats(
                    cache_options={"name": "transformer_blocks_2"},
                    accumulated_cached_steps=4,
                ),
                CacheStats(
                    cache_options={"name": "single_transformer_blocks_1"},
                    accumulated_cached_steps=2,
                ),
            ]
        }
        assert _total_accumulated_cached_steps(two_groups) == 6

        separate_cfg = {
            "transformer_0": [
                CacheStats(
                    cache_options={"name": "transformer_blocks_3"},
                    accumulated_cached_steps=2,
                    cfg_accumulated_cached_steps=3,
                ),
                CacheStats(
                    cache_options={"name": "transformer_blocks_3"},
                    accumulated_cached_steps=2,
                    cfg_accumulated_cached_steps=3,
                ),
            ]
        }
        assert _total_accumulated_cached_steps(separate_cfg) == 5

    def test_sums_distinct_transformers(self):
        from cache_dit.summary import CacheStats

        stats = {
            "transformer_0": [
                CacheStats(cache_options={"name": "blocks_1"}, accumulated_cached_steps=2),
                CacheStats(cache_options={"name": "blocks_1"}, accumulated_cached_steps=2),
            ],
            "transformer_1": [
                CacheStats(cache_options={"name": "blocks_2"}, accumulated_cached_steps=4),
                CacheStats(cache_options={"name": "blocks_2"}, accumulated_cached_steps=4),
            ],
        }
        assert _total_accumulated_cached_steps(stats) == 6

    def test_preserves_unnamed_entries_and_ignores_error_strings(self):
        from cache_dit.summary import CacheStats

        stats = {
            "transformer_0": [
                CacheStats(cache_options={}, accumulated_cached_steps=1),
                CacheStats(cache_options={}, accumulated_cached_steps=2),
            ],
            "transformer_1": "(summary unavailable: none)",
        }
        assert _total_accumulated_cached_steps(stats) == 3


# ---------------------------------------------------------------------------
# 2) Real pipeline + real cache-dit
# ---------------------------------------------------------------------------


@requires_cuda
class TestCacheDiTRealPipelineForward:
    """Wan, FLUX.1, and LTX-2 use the CI llm-models tree when checkpoints are present.

    Each test calls _teardown_cache_dit in finally; cache_dit treats caching as
    process-global, so a second loaded pipeline would otherwise skip setup.
    """

    @staticmethod
    def _teardown_cache_dit(pipeline: object) -> None:
        """cache_dit keeps process-global state; unwrap so a later pipeline can enable_cache.

        Call only while _suppress_stdlib_logging_for_cache_dit is active (disable_cache
        also logs); do not add a nested suppress here.
        """
        acc = getattr(pipeline, "cache_accelerator", None)
        if acc is not None and acc.is_enabled():
            acc.unwrap()
        if hasattr(pipeline, "cache_accelerator"):
            pipeline.cache_accelerator = None

    @staticmethod
    def _load_visual_gen_pipeline(
        checkpoint_dir: str,
        *,
        text_encoder_path: str = "",
        enable_torch_compile: bool = False,
    ):
        from tensorrt_llm._torch.visual_gen.pipeline_loader import PipelineLoader
        from tensorrt_llm.visual_gen.args import (
            CacheDiTConfig,
            CompilationConfig,
            TorchCompileConfig,
            VisualGenArgs,
        )

        # text_encoder_path lives under pipeline_config and is only a
        # legal key for the LTX2 family. Strict validation rejects it
        # for Wan/Flux pipelines whose registry defaults are empty —
        # so only emit the key when the caller supplied a non-empty
        # value (LTX2 case).
        pipeline_config: dict = {}
        if text_encoder_path:
            pipeline_config["text_encoder_path"] = text_encoder_path

        args = VisualGenArgs(
            model=checkpoint_dir,
            pipeline_config=pipeline_config,
            cache_config=CacheDiTConfig(
                max_warmup_steps=0,
                Fn_compute_blocks=1,
                Bn_compute_blocks=0,
                residual_diff_threshold=0.25,
            ),
            torch_compile_config=TorchCompileConfig(
                enable=enable_torch_compile,
                enable_autotune=False,
            ),
            compilation_config=CompilationConfig(skip_warmup=True),
        )
        loader = PipelineLoader(args)
        return loader.load(skip_warmup=True)

    def test_wan_cache_dit_skips_blocks_after_forward(self):
        ckpt = get_checkpoint(_WAN_SUBDIR)

        pipeline = None
        with _suppress_stdlib_logging_for_cache_dit():
            try:
                pipeline = self._load_visual_gen_pipeline(ckpt)
                assert pipeline.cache_accelerator is not None
                assert pipeline.cache_accelerator.is_enabled()

                with torch.inference_mode():
                    pipeline.forward(
                        prompt="cache dit validation",
                        negative_prompt="",
                        height=480,
                        width=832,
                        num_frames=33,
                        num_inference_steps=16,
                        guidance_scale=5.0,
                        seed=0,
                        max_sequence_length=256,
                    )

                stats = pipeline.cache_accelerator.get_stats()
                cached = _total_accumulated_cached_steps(stats)
                assert cached > 0, (
                    "Expected Cache-DiT accumulated_cached_steps > 0 after forward; "
                    f"stats={stats!r}. Try more steps or a looser residual_diff_threshold."
                )
            finally:
                if pipeline is not None:
                    self._teardown_cache_dit(pipeline)

    def test_wan_cache_dit_enabled_after_torch_compile(self):
        """Locks the enable-after-compile ordering from PipelineLoader.load.

        Cache-DiT captures block-module references at enable time. If it were
        enabled before torch_compile() (which replaces the block lists with
        compiled copies), it would keep driving the stale eager blocks and
        torch.compile would contribute nothing — a perf-only regression that
        is invisible to the correctness assertions of the compile-off tests.
        """
        ckpt = get_checkpoint(_WAN_SUBDIR)

        pipeline = None
        with _suppress_stdlib_logging_for_cache_dit():
            try:
                pipeline = self._load_visual_gen_pipeline(ckpt, enable_torch_compile=True)
                assert pipeline.cache_accelerator is not None
                assert pipeline.cache_accelerator.is_enabled()

                # The blocks cache_dit holds must be the torch.compile wrappers,
                # and exactly the ones currently installed on the transformer —
                # not the eager blocks that torch_compile() replaced.
                captured = _cache_dit_captured_blocks(pipeline.transformer)
                assert captured, "no cache_dit-captured blocks found on the patched forward"
                assert all(isinstance(b, torch._dynamo.OptimizedModule) for b in captured), (
                    "cache_dit captured eager blocks; it was enabled before torch.compile"
                )
                assert {id(b) for b in captured} == {id(b) for b in pipeline.transformer.blocks}

                # OptimizedModule blocks can still silently fall back to eager
                # (LTX-2 does today): require dynamo to report compiled frames
                # after a real forward.
                counters = torch._dynamo.utils.counters
                counters.clear()
                with torch.inference_mode():
                    pipeline.forward(
                        prompt="cache dit compile ordering validation",
                        negative_prompt="",
                        height=480,
                        width=832,
                        num_frames=33,
                        num_inference_steps=8,
                        guidance_scale=5.0,
                        seed=0,
                        max_sequence_length=256,
                    )
                assert counters["frames"]["ok"] > 0, (
                    "torch.compile produced no compiled frames during forward; "
                    "compiled blocks fell back to eager"
                )
            finally:
                if pipeline is not None:
                    self._teardown_cache_dit(pipeline)
                torch._dynamo.reset()

    def test_flux_cache_dit_skips_blocks_after_forward(self):
        ckpt = get_checkpoint(_FLUX_SUBDIR)

        pipeline = None
        with _suppress_stdlib_logging_for_cache_dit():
            try:
                pipeline = self._load_visual_gen_pipeline(ckpt)
                name = pipeline.__class__.__name__
                if name not in ("FluxPipeline", "Flux2Pipeline"):
                    pytest.fail(f"Checkpoint resolved to {name}, not a FLUX visual_gen pipeline")

                assert pipeline.cache_accelerator is not None
                assert pipeline.cache_accelerator.is_enabled()

                with torch.inference_mode():
                    pipeline.forward(
                        prompt="cache dit validation",
                        height=512,
                        width=512,
                        num_inference_steps=16,
                        guidance_scale=3.5,
                        seed=0,
                        max_sequence_length=256,
                    )

                stats = pipeline.cache_accelerator.get_stats()
                cached = _total_accumulated_cached_steps(stats)
                assert cached > 0, (
                    "Expected Cache-DiT accumulated_cached_steps > 0 after forward; "
                    f"stats={stats!r}. Try more steps or a looser residual_diff_threshold."
                )
            finally:
                if pipeline is not None:
                    self._teardown_cache_dit(pipeline)

    def test_ltx2_cache_dit_skips_blocks_after_forward(self):
        ckpt = get_checkpoint(_LTX2_CHECKPOINT_SUBDIR)
        text_enc = get_checkpoint(_LTX2_TEXT_ENCODER_SUBDIR)

        pipeline = None
        with _suppress_stdlib_logging_for_cache_dit():
            try:
                pipeline = self._load_visual_gen_pipeline(ckpt, text_encoder_path=text_enc)
                name = pipeline.__class__.__name__
                if name != "LTX2Pipeline":
                    pytest.fail(f"Checkpoint resolved to {name}, not LTX2Pipeline")

                assert pipeline.cache_accelerator is not None
                assert pipeline.cache_accelerator.is_enabled()

                with torch.inference_mode():
                    pipeline.forward(
                        prompt="cache dit validation",
                        negative_prompt="",
                        height=512,
                        width=768,
                        num_frames=33,
                        num_inference_steps=16,
                        guidance_scale=4.0,
                        seed=0,
                        max_sequence_length=256,
                        frame_rate=24.0,
                    )

                stats = pipeline.cache_accelerator.get_stats()
                cached = _total_accumulated_cached_steps(stats)
                assert cached > 0, (
                    "Expected Cache-DiT accumulated_cached_steps > 0 after forward; "
                    f"stats={stats!r}. Try more steps or a looser residual_diff_threshold."
                )
            finally:
                if pipeline is not None:
                    self._teardown_cache_dit(pipeline)

    def test_qwen_image_cache_dit_skips_blocks_after_forward(self):
        ckpt = get_checkpoint(_QWEN_IMAGE_SUBDIR)

        pipeline = None
        with _suppress_stdlib_logging_for_cache_dit():
            try:
                pipeline = self._load_visual_gen_pipeline(ckpt)
                name = pipeline.__class__.__name__
                if name != "QwenImagePipeline":
                    pytest.fail(f"Checkpoint resolved to {name}, not QwenImagePipeline")

                assert pipeline.cache_accelerator is not None
                assert pipeline.cache_accelerator.is_enabled()

                with torch.inference_mode():
                    pipeline.forward(
                        prompt="cache dit validation",
                        negative_prompt="",
                        height=512,
                        width=512,
                        num_inference_steps=16,
                        negative_prompt_cfg_scale=4.0,
                        seed=0,
                        max_sequence_length=256,
                    )

                stats = pipeline.cache_accelerator.get_stats()
                cached = _total_accumulated_cached_steps(stats)
                assert cached > 0, (
                    "Expected Cache-DiT accumulated_cached_steps > 0 after forward; "
                    f"stats={stats!r}. Try more steps or a looser residual_diff_threshold."
                )
            finally:
                if pipeline is not None:
                    self._teardown_cache_dit(pipeline)


# ---------------------------------------------------------------------------
# 3) FLUX enabler check flags for compiled vs. eager blocks (CPU)
# ---------------------------------------------------------------------------


class _IdentityBlock(torch.nn.Module):
    def forward(self, hidden_states, encoder_hidden_states):
        return hidden_states, encoder_hidden_states


class TestFluxEnablerCompiledBlockCheckFlags:
    """The FLUX enablers must disable cache_dit's inspect-based
    forward-pattern checks exactly when blocks are torch.compile wrappers.

    Compiled blocks expose a ``(*args, **kwargs)`` forward, so cache_dit's
    checks would assert at enable time (server startup) if left on; eager
    blocks must keep them on. torch.compile here is lazy — no compilation
    happens, so this runs on CPU.
    """

    @staticmethod
    def _make_flux_like_pipeline(*, compiled: bool) -> SimpleNamespace:
        def _blocks() -> torch.nn.ModuleList:
            blocks = [_IdentityBlock(), _IdentityBlock()]
            if compiled:
                blocks = [torch.compile(b) for b in blocks]
            return torch.nn.ModuleList(blocks)

        return SimpleNamespace(
            transformer=SimpleNamespace(
                transformer_blocks=_blocks(),
                single_transformer_blocks=_blocks(),
            )
        )

    def _block_adapter_kwargs(self, *, compiled: bool, is_flux2: bool) -> dict:
        from tensorrt_llm._torch.visual_gen.cache import cache_dit_enablers
        from tensorrt_llm.visual_gen.args import CacheDiTConfig

        pipeline = self._make_flux_like_pipeline(compiled=compiled)
        with (
            patch.object(cache_dit_enablers, "BlockAdapter") as adapter_cls,
            patch.object(cache_dit_enablers, "cache_dit"),
        ):
            cache_dit_enablers.enable_cache_dit_for_flux(
                pipeline, CacheDiTConfig(), is_flux2=is_flux2
            )
        adapter_cls.assert_called_once()
        return adapter_cls.call_args.kwargs

    @pytest.mark.parametrize("is_flux2", [False, True])
    def test_compiled_blocks_disable_pattern_checks(self, is_flux2):
        kwargs = self._block_adapter_kwargs(compiled=True, is_flux2=is_flux2)
        assert kwargs["check_forward_pattern"] is False
        assert kwargs["check_num_outputs"] is False

    @pytest.mark.parametrize("is_flux2", [False, True])
    def test_eager_blocks_keep_pattern_checks(self, is_flux2):
        kwargs = self._block_adapter_kwargs(compiled=False, is_flux2=is_flux2)
        assert kwargs["check_forward_pattern"] is True
        assert kwargs["check_num_outputs"] is True

    @pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compiled"])
    def test_flux3_caches_only_the_joint_blocks(self, compiled):
        """FLUX 3 caches only its single-stream joint blocks, with one context for packed CFG."""
        from tensorrt_llm._torch.visual_gen.cache import cache_dit_enablers
        from tensorrt_llm.visual_gen.args import CacheDiTConfig

        pipeline = self._make_flux_like_pipeline(compiled=compiled)
        transformer = pipeline.transformer
        with (
            patch.object(cache_dit_enablers, "BlockAdapter") as adapter_cls,
            patch.object(cache_dit_enablers, "cache_dit") as cache_dit_mock,
        ):
            cache_dit_enablers.enable_cache_dit_for_flux3(pipeline, CacheDiTConfig())
        adapter_cls.assert_called_once()
        kwargs = adapter_cls.call_args.kwargs
        assert kwargs["transformer"] is transformer
        assert len(kwargs["blocks"]) == 1
        assert kwargs["blocks"][0] is transformer.single_transformer_blocks
        assert kwargs["forward_pattern"] == [cache_dit_enablers.ForwardPattern.Pattern_3]
        assert kwargs["check_forward_pattern"] is not compiled
        assert kwargs["check_num_outputs"] is not compiled
        cache_config = cache_dit_mock.enable_cache.call_args.kwargs["cache_config"]
        assert cache_config.enable_separate_cfg is False


# ---------------------------------------------------------------------------
# 4) Enabler registry declaration consistency (CPU)
# ---------------------------------------------------------------------------


class TestCacheDiTEnablerRegistry:
    def test_enabler_keys_name_registered_pipeline_classes(self):
        """Every CUSTOM_CACHE_DIT_ENABLERS key must name a real registered
        pipeline class; a typo or rename would otherwise turn every enable
        attempt for that pipeline into the 'no enabler registered' error."""
        import tensorrt_llm._torch.visual_gen.models  # noqa: F401  (populates the registry)
        from tensorrt_llm._torch.visual_gen.cache.cache_dit_enablers import (
            CUSTOM_CACHE_DIT_ENABLERS,
        )
        from tensorrt_llm._torch.visual_gen.pipeline_registry import PIPELINE_REGISTRY

        class_names = {entry.pipeline_cls.__name__ for entry in PIPELINE_REGISTRY.values()}
        unknown = sorted(set(CUSTOM_CACHE_DIT_ENABLERS) - class_names)
        assert not unknown, (
            f"CUSTOM_CACHE_DIT_ENABLERS keys not in the pipeline registry: {unknown}"
        )

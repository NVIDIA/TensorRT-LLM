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
"""Cosmos3 causal camera-rig generation (Cosmos3-Nano-Sim-Auto).

The rolling attention is checked against the replay visibility of the reference causal model,
restated here independently. In one forward of chunk ``k`` (frames ``[s, s + n)``), with the
memory holding chunk 0 and chunk ``k - 1``:

* every query reads its own camera's caption;
* a control query reads its own camera's control and target tokens of the memory and its own
  camera's control tokens of the current chunk, never a current target token;
* a target query reads the same plus its own camera's current target tokens;
* for ``k > 0`` a target query of frame ``f`` also reads the target tokens (memory and current)
  of every other camera at frames ``f'`` with ``0 <= (f - f') * 4 / fps <= 0.4`` s (1e-4
  tolerance, float32 capture times). Chunk 0's conditioning frame reads no other camera.
"""

import contextlib
import copy
import math
import pickle
from types import SimpleNamespace

import pytest
import torch
from cosmos3_sim_auto_test_config import SIM_AUTO_CAMERA_IDS as _CAMERA_IDS
from cosmos3_sim_auto_test_config import sim_auto_block
from feature_parity_test_utils import RELAXED, STRICT, ParityTolerance, assert_feature_parity

from tensorrt_llm._torch.visual_gen.models.cosmos3 import transformer_cosmos3
from tensorrt_llm._torch.visual_gen.models.cosmos3.multiview import (
    parse_multiview_attention_policy,
    parse_multiview_rig_config,
)
from tensorrt_llm._torch.visual_gen.models.cosmos3.multiview_attention import (
    CROSS_VIEW_WINDOW_EPS,
    Cosmos3RollingSegment,
    attention_with_lse,
    build_rolling_attention_plan,
    multiview_attention,
)
from tensorrt_llm._torch.visual_gen.models.cosmos3.multiview_request import (
    DEFAULT_FLOW_SHIFT,
    MULTIVIEW_EXTRA_PARAM,
)
from tensorrt_llm._torch.visual_gen.models.cosmos3.multiview_rolling import (
    Cosmos3RollingForward,
    Cosmos3RollingKVCache,
)
from tensorrt_llm._torch.visual_gen.models.cosmos3.pipeline_cosmos3_multiview import (
    MultiviewTextInputs,
)
from tensorrt_llm._torch.visual_gen.models.cosmos3.pipeline_cosmos3_sim_auto import (
    Cosmos3SimAutoPipeline,
    check_sim_auto_pipeline_config,
    check_sim_auto_request,
    validate_sim_auto_extra_param,
)
from tensorrt_llm._torch.visual_gen.models.cosmos3.sim_auto import (
    SIM_AUTO_CONFIG_KEY,
    FixedStepSDESampler,
    causal_chunks,
    chunk_initial_noise,
    parse_sim_auto_config,
    sde_step_noise,
    sim_auto_multiview_block,
)
from tensorrt_llm._torch.visual_gen.models.cosmos3.transformer_cosmos3 import (
    Cosmos3VFMTransformer,
    compute_mrope_position_ids_vision,
)
from tensorrt_llm._torch.visual_gen.pipeline import BasePipeline
from tensorrt_llm._torch.visual_gen.pipeline_registry import PIPELINE_REGISTRY, AutoPipeline
from tensorrt_llm.visual_gen.args import TorchCompileConfig

pytestmark = [pytest.mark.cosmos3]

SECONDS_PER_FRAME = 4 / 30.0
WINDOW = (-0.4, 0.0)


def _top_level(**overrides) -> SimpleNamespace:
    cfg = SimpleNamespace(
        latent_channel=48,
        latent_patch_size=2,
        temporal_compression_factor=4,
        base_fps=30,
        enable_fps_modulation=True,
        unified_3d_mrope_temporal_modality_margin=15000,
        unified_3d_mrope_reset_spatial_ids=True,
    )
    for key, value in overrides.items():
        setattr(cfg, key, value)
    return cfg


def _set(block: dict, path: str, value) -> dict:
    block = copy.deepcopy(block)
    *parents, leaf = path.split(".")
    node = block
    for name in parents:
        node = node[name]
    node[leaf] = value
    return block


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


@pytest.mark.cpu_only
class TestConfig:
    def test_released_block_parses(self):
        config = parse_sim_auto_config(sim_auto_block(), _top_level())
        assert config.frames_per_chunk == 3
        assert config.sigmas == (1.0, 0.9375, 0.8333333333333334, 0.625, 0.0)
        assert config.num_steps == 4
        assert config.num_train_timesteps == 1000
        assert config.text_sink_tokens == 4
        assert config.system_prompt_rgb == "av_multiview_transfer"
        assert config.emphasize_control_in_prompt is False
        assert (config.default_guidance, config.default_control_guidance) == (1.0, 1.0)

    def test_rig_adapter_is_a_multiview_block(self):
        rig = parse_multiview_rig_config(sim_auto_multiview_block(sim_auto_block()))
        assert rig.cameras == tuple(_CAMERA_IDS)
        assert dict(rig.camera_ids) == _CAMERA_IDS
        assert rig.cross_view_past_window_seconds == 0.4
        assert rig.num_embeddings == 12 and rig.declares_lidar

    @pytest.mark.parametrize(
        "path,value",
        [
            ("fixed_step_sampler_config.sample_type", "ode"),
            ("fixed_step_sampler_config.t_list", [1.0, 1.0]),
            ("fixed_step_sampler_config.t_list", [0.5, 0.9]),
            ("ring.cache_chunks", 3),
            ("ring.sink_chunks", 0),
            ("prompt.use_first_chunk_only", False),
            ("prompt.text_position_mode", "relative"),
            ("prompt.sink_age_cap_seconds", 10.0),
            ("prompt.media_rope_scale", 2.0),
            ("replay.attention_scope", "all_views"),
            ("replay.clean_pass_causality", "frame"),
            ("replay.control_visibility", "global"),
            ("replay.controls_read_strict_past_clean_rgb", False),
            ("replay.deduplicate_cross_view", False),
            ("chunk.frames_per_chunk", 0),
            ("video_temporal_causal", False),
            ("rgb.latent_patch_size", 1),
            ("mrope.temporal_modality_margin", 100),
            ("prompt.system_prompt_rgb", "av_unknown_task"),
            ("prompt.fractional_duration", True),
            ("inference_defaults.guidance", 3.0),
            ("inference_defaults.control_guidance", 2.0),
        ],
    )
    def test_unsupported_values_raise(self, path, value):
        with pytest.raises(ValueError, match="Sim-Auto config"):
            parse_sim_auto_config(_set(sim_auto_block(), path, value), _top_level())

    def test_mrope_must_agree_with_the_transformer(self):
        with pytest.raises(ValueError, match="base_fps"):
            parse_sim_auto_config(sim_auto_block(), _top_level(base_fps=24))


# ---------------------------------------------------------------------------
# Chunks and sampler
# ---------------------------------------------------------------------------


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "latent_frames,expected",
    [
        (1, [(0, 1)]),
        (2, [(0, 1), (1, 1)]),
        (4, [(0, 1), (1, 3)]),
        (6, [(0, 1), (1, 3), (4, 2)]),
        (24, [(0, 1)] + [(1 + 3 * i, 3) for i in range(7)] + [(22, 2)]),
    ],
)
def test_causal_chunks(latent_frames, expected):
    chunks = causal_chunks(latent_frames, 3)
    assert [(chunk.start, chunk.num_frames) for chunk in chunks] == expected
    assert [chunk.index for chunk in chunks] == list(range(len(expected)))


@pytest.mark.cpu_only
def test_noise_seeds_follow_the_chunk_and_step():
    shape = (1, 2, 3, 4, 5)
    noise = chunk_initial_noise(7, 4, shape, torch.device("cpu"))
    expected = torch.randn((1, 120), generator=torch.Generator().manual_seed(11)).view(shape)
    assert noise.dtype == torch.float32 and torch.equal(noise, expected)

    like = torch.empty(shape)
    step = sde_step_noise(7, 4, 2, like)
    # The reference sampler's seed of step index 2 (the third step) of the chunk at frame 4.
    seed = 7 + 4 * 1_000_003 + 3 * 9_176
    expected = torch.empty(shape).normal_(generator=torch.Generator().manual_seed(seed))
    assert torch.equal(step, expected)


@pytest.mark.cpu_only
def test_sde_sampler_steps():
    sampler = FixedStepSDESampler((1.0, 0.5, 0.0), 1000, torch.device("cpu"))
    assert sampler.num_steps == 2 and sampler.timestep(1) == 500.0
    x = torch.randn(1, 4, 2, 2, 2)
    velocity = torch.randn_like(x).to(torch.bfloat16)
    stepped = sampler.step(x, velocity, 0, seed=3, chunk_start=1)
    x0 = x - 1.0 * velocity.float()
    eps = sde_step_noise(3, 1, 0, x0)
    torch.testing.assert_close(stepped, 0.5 * x0 + 0.5 * eps, rtol=0, atol=0)
    # The last step returns the prediction itself.
    final = sampler.step(stepped, velocity, 1, seed=3, chunk_start=1)
    torch.testing.assert_close(final, stepped - 0.5 * velocity.float(), rtol=0, atol=0)


# ---------------------------------------------------------------------------
# Rolling memory and attention plan
# ---------------------------------------------------------------------------

CAPTION, CONTROL, TARGET = 2, 0, 1


def _segment_tags(segment: Cosmos3RollingSegment, views: int, patches: int) -> torch.Tensor:
    """``[N, 3]`` (item, camera, frame) of a segment's ``[control | target]`` token layout."""
    rows = [
        (item, view, segment.start + frame)
        for item in (CONTROL, TARGET)
        for view in range(views)
        for frame in range(segment.num_frames)
        for _ in range(patches)
    ]
    return torch.tensor(rows, dtype=torch.float64)


def _caption_tags(caption_lens) -> torch.Tensor:
    rows = [(CAPTION, view, -1) for view, length in enumerate(caption_lens) for _ in range(length)]
    return torch.tensor(rows, dtype=torch.float64)


def _in_window(query_frame: int, key_frame: int) -> bool:
    offset = (
        torch.tensor(float(key_frame), dtype=torch.float32) * SECONDS_PER_FRAME
        - torch.tensor(float(query_frame), dtype=torch.float32) * SECONDS_PER_FRAME
    )
    lower = torch.tensor(WINDOW[0] - CROSS_VIEW_WINDOW_EPS, dtype=torch.float32)
    upper = torch.tensor(WINDOW[1] + CROSS_VIEW_WINDOW_EPS, dtype=torch.float32)
    return bool(lower <= offset <= upper)


def _allowed(query, key, chunk: Cosmos3RollingSegment) -> bool:
    """The replay visibility of the module docstring, for one (query, key) tag pair."""
    q_item, q_view, q_frame = query
    k_item, k_view, k_frame = key
    if k_item == CAPTION:
        return k_view == q_view
    current = k_frame >= chunk.start
    if k_view == q_view:
        if k_item == CONTROL:
            return True
        return q_item == TARGET or not current
    if q_item == CONTROL or k_item == CONTROL or chunk.start == 0:
        return False
    return _in_window(q_frame, k_frame)


def _rollout_layouts():
    """``(views, caption_lens, chunk, memory)`` of every chunk position of a rollout."""
    for views, caption_lens in ((1, (5,)), (3, (6, 4, 7))):
        yield views, caption_lens, Cosmos3RollingSegment(0, 1), []
        yield views, caption_lens, Cosmos3RollingSegment(1, 3), [Cosmos3RollingSegment(0, 1)]
        for start, frames in ((4, 3), (7, 3), (7, 2), (10, 1)):
            memory = [Cosmos3RollingSegment(0, 1), Cosmos3RollingSegment(start - 3, 3)]
            yield views, caption_lens, Cosmos3RollingSegment(start, frames), memory


def _keys_through_the_cache(views, caption_lens, memory, patches):
    """Run the segments through a one-layer rolling cache whose keys are token tags."""
    caption_tags = _caption_tags(caption_lens)[None, :, None, :]  # [1, N, 1, 3]
    cache = Cosmos3RollingKVCache(
        [(caption_tags, caption_tags.clone())],
        caption_lens,
        num_views=views,
        tokens_per_frame=patches,
        frames_per_chunk=3,
        media_temporal_offset=0,
    )
    # Commit every chunk of the rollout up to the memory's newest one, in order.
    chain = []
    if memory:
        chain.append(memory[0])
        start = 1
        while start <= memory[-1].start:
            chain.append(Cosmos3RollingSegment(start, 3))
            start += 3
    for segment in chain:
        ((k_slot, v_slot),) = cache.destinations(segment)
        tags = _segment_tags(segment, views, patches)[None, :, None, :]
        k_slot.copy_(tags)
        v_slot.copy_(tags)
        cache.commit(segment)
    assert cache.memory == memory
    ((k_prefix, _),) = cache.prefix()
    return cache, k_prefix[0, :, 0]


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "layout",
    list(_rollout_layouts()),
    ids=lambda layout: f"v{layout[0]}-s{layout[2].start}n{layout[2].num_frames}",
)
def test_rolling_plan_through_the_cache_equals_the_replay_visibility(layout):
    views, caption_lens, chunk, memory = layout
    patches = 2
    cache, prefix_tags = _keys_through_the_cache(views, caption_lens, memory, patches)
    current = _segment_tags(chunk, views, patches)
    key_tags = torch.cat([prefix_tags, current])
    plan = build_rolling_attention_plan(
        num_views=views,
        tokens_per_frame=patches,
        caption_lens=cache.caption_lens,
        chunk=chunk,
        memory=cache.memory,
        seconds_per_frame=SECONDS_PER_FRAME,
        cross_view_window_bounds=WINDOW,
        cross_view=chunk.start > 0,
        device=torch.device("cpu"),
    )
    assert plan.num_prefix_tokens == prefix_tags.shape[0]
    assert plan.num_gen_tokens == current.shape[0]
    read = [set() for _ in range(current.shape[0])]
    for group in plan.groups:
        for queries, keys in zip(group.query_index.tolist(), group.key_index.tolist()):
            for query in queries:
                before = len(read[query])
                read[query].update(keys)
                assert len(read[query]) == before + len(keys), "a key is read twice"
    for query, keys in enumerate(read):
        q = tuple(current[query].tolist())
        expected = {
            key
            for key in range(key_tags.shape[0])
            if _allowed(q, tuple(key_tags[key].tolist()), chunk)
        }
        assert keys == expected, f"query {q}"


@pytest.mark.cpu_only
def test_rolling_attention_equals_dense_masked_attention():
    views, caption_lens, patches, heads, kv_heads, dim = 3, (3, 2, 4), 2, 4, 2, 8
    chunk, memory = (
        Cosmos3RollingSegment(4, 3),
        [Cosmos3RollingSegment(0, 1), Cosmos3RollingSegment(1, 3)],
    )
    plan = build_rolling_attention_plan(
        num_views=views,
        tokens_per_frame=patches,
        caption_lens=caption_lens,
        chunk=chunk,
        memory=memory,
        seconds_per_frame=SECONDS_PER_FRAME,
        cross_view_window_bounds=WINDOW,
        cross_view=True,
        device=torch.device("cpu"),
    )
    generator = torch.Generator().manual_seed(0)
    n_prefix, n_gen = plan.num_prefix_tokens, plan.num_gen_tokens
    q = torch.randn(1, n_gen, heads, dim, generator=generator)
    k = torch.randn(1, n_gen, kv_heads, dim, generator=generator)
    v = torch.randn(1, n_gen, kv_heads, dim, generator=generator)
    k_prefix = torch.randn(1, n_prefix, kv_heads, dim, generator=generator)
    v_prefix = torch.randn(1, n_prefix, kv_heads, dim, generator=generator)
    out = multiview_attention(q, k, v, k_prefix, v_prefix, plan, attention_with_lse)

    key_tags = torch.cat(
        [_caption_tags([s + 0 for s in caption_lens])]
        + [_segment_tags(segment, views, patches) for segment in memory]
        + [_segment_tags(chunk, views, patches)]
    )
    query_tags = _segment_tags(chunk, views, patches)
    mask = torch.tensor(
        [
            [_allowed(tuple(qt.tolist()), tuple(kt.tolist()), chunk) for kt in key_tags]
            for qt in query_tags
        ]
    )
    keys = torch.cat([k_prefix, k], 1)[0].double().repeat_interleave(heads // kv_heads, 1)
    values = torch.cat([v_prefix, v], 1)[0].double().repeat_interleave(heads // kv_heads, 1)
    scores = torch.einsum("qhd,khd->hqk", q[0].double(), keys) / math.sqrt(dim)
    scores = scores.masked_fill(~mask[None], float("-inf"))
    reference = torch.einsum("hqk,khd->qhd", scores.softmax(-1), values).reshape(
        1, n_gen, heads * dim
    )
    torch.testing.assert_close(out.double(), reference, rtol=1e-5, atol=1e-5)


@pytest.mark.cpu_only
class TestRollingCache:
    @staticmethod
    def _cache(views=2, patches=3):
        caption = torch.zeros(1, 5, 1, 4)
        return Cosmos3RollingKVCache(
            [(caption, caption.clone()), (caption, caption.clone())],
            (2, 3),
            num_views=views,
            tokens_per_frame=patches,
            frames_per_chunk=3,
            media_temporal_offset=15005,
        )

    def test_prefix_grows_with_the_sink_then_stays_at_two_chunks(self):
        cache = self._cache()
        assert [k.shape[1] for k, _ in cache.prefix()] == [5, 5]
        cache.commit(Cosmos3RollingSegment(0, 1))
        assert cache.prefix()[0][0].shape[1] == 5 + 2 * 2 * 3
        for start in (1, 4, 7):
            destinations = cache.destinations(Cosmos3RollingSegment(start, 3))
            assert all(k.shape[1] == 2 * 2 * 3 * 3 for k, _ in destinations)
            cache.commit(Cosmos3RollingSegment(start, 3))
            assert cache.prefix()[0][0].shape[1] == 5 + 12 + 36
            assert cache.memory == [Cosmos3RollingSegment(0, 1), Cosmos3RollingSegment(start, 3)]

    def test_destination_rows_are_the_slot_rows_of_the_prefix(self):
        cache = self._cache()
        cache.commit(Cosmos3RollingSegment(0, 1))
        (k_slot, _), _ = cache.destinations(Cosmos3RollingSegment(1, 3))
        k_slot.fill_(7.0)
        cache.commit(Cosmos3RollingSegment(1, 3))
        k_prefix = cache.prefix()[0][0]
        assert torch.all(k_prefix[:, 17:] == 7.0)
        assert not torch.any(cache.prefix()[1][0][:, 17:] == 7.0)

    def test_buffers_of_the_same_size_are_reused_and_cleared(self):
        first = self._cache()
        first.commit(Cosmos3RollingSegment(0, 1))
        for k, v in first.destinations(Cosmos3RollingSegment(1, 3)):
            k.fill_(7.0)
            v.fill_(7.0)
        caption = torch.ones(1, 5, 1, 4)
        second = Cosmos3RollingKVCache(
            [(caption, -caption), (caption, -caption)],
            (2, 3),
            num_views=2,
            tokens_per_frame=3,
            frames_per_chunk=3,
            media_temporal_offset=15005,
            buffers=first.layers,
        )
        for (k, v), (k_first, v_first) in zip(second.layers, first.layers):
            assert k is k_first and v is v_first
            assert torch.all(k[:, :5] == 1.0) and torch.all(v[:, :5] == -1.0)
            assert not torch.any(k[:, 5:]) and not torch.any(v[:, 5:])
        assert second.memory == []
        # Another size (three cameras) allocates its own buffers.
        third = Cosmos3RollingKVCache(
            [(caption, caption), (caption, caption)],
            (2, 3),
            num_views=3,
            tokens_per_frame=3,
            frames_per_chunk=3,
            media_temporal_offset=15005,
            buffers=first.layers,
        )
        assert all(k is not k_first for (k, _), (k_first, _) in zip(third.layers, first.layers))

    @pytest.mark.parametrize(
        "segments,match",
        [
            ([Cosmos3RollingSegment(1, 3)], "conditioning frame 0"),
            ([Cosmos3RollingSegment(0, 1), Cosmos3RollingSegment(1, 2)], "holds 3 frames"),
            ([Cosmos3RollingSegment(0, 1), Cosmos3RollingSegment(4, 3)], "does not follow"),
        ],
    )
    def test_out_of_order_or_partial_chunks_raise(self, segments, match):
        cache = self._cache()
        with pytest.raises(ValueError, match=match):
            for segment in segments:
                cache.commit(segment)


# ---------------------------------------------------------------------------
# Pipeline surface
# ---------------------------------------------------------------------------


@pytest.mark.cpu_only
def test_sim_auto_class_name_resolves_to_the_sim_auto_pipeline(tmp_path):
    (tmp_path / "model_index.json").write_text('{"_class_name": "Cosmos3NanoSimAutoPipeline"}')
    assert AutoPipeline._detect_from_checkpoint(str(tmp_path)) == "Cosmos3SimAutoPipeline"
    entry = PIPELINE_REGISTRY["Cosmos3SimAutoPipeline"]
    assert entry.pipeline_cls is Cosmos3SimAutoPipeline
    assert entry.hf_ids == ["nvidia/Cosmos3-Nano-Sim-Auto"]


def _request(**overrides):
    fields = dict(
        model_mode="image2video",
        has_control=True,
        num_inference_steps=4,
        guidance_scale=1.0,
        per_view_negative_prompt=None,
        flow_shift=DEFAULT_FLOW_SHIFT,
    )
    fields.update(overrides)
    return SimpleNamespace(**fields)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "overrides,match",
    [
        ({"model_mode": "text2video"}, "image2video"),
        ({"has_control": False}, "control video"),
        ({"num_inference_steps": 35}, "num_inference_steps must be 4"),
        ({"guidance_scale": 6.0}, "guidance_scale must be 1"),
        ({"per_view_negative_prompt": "blurry"}, "per_view_negative_prompt"),
        ({"flow_shift": 5.0}, "flow_shift"),
    ],
)
def test_requests_outside_the_checkpoint_sampling_are_refused(overrides, match):
    config = parse_sim_auto_config(sim_auto_block(), _top_level())
    check_sim_auto_request(_request(), config)
    with pytest.raises(ValueError, match=match):
        check_sim_auto_request(_request(**overrides), config)


@pytest.mark.cpu_only
def test_causal_checkpoint_refuses_a_forward_without_rolling_inputs():
    owner = SimpleNamespace(
        recipe=SimpleNamespace(multiview=True),
        _check_multiview_forward=lambda view_ids: 3,
        sim_auto=parse_sim_auto_config(sim_auto_block(), _top_level()),
    )
    with pytest.raises(ValueError, match="Cosmos3SimAutoPipeline"):
        Cosmos3VFMTransformer.forward(
            owner,
            torch.zeros(1, 48, 3, 2, 2),
            timestep=torch.ones(1),
            raw_timestep=torch.ones(1),
            view_ids=torch.tensor([0, 1, 5]),
        )


@pytest.mark.cpu_only
@pytest.mark.parametrize("enable", [False, True])
def test_torch_compile_follows_the_multiview_opt_in(monkeypatch, enable):
    calls = []
    monkeypatch.setattr(BasePipeline, "torch_compile", lambda self: calls.append(self))
    pipeline = object.__new__(Cosmos3SimAutoPipeline)
    pipeline.pipeline_config = SimpleNamespace(
        extra_attrs={"enable_torch_compile": enable},
        torch_compile=SimpleNamespace(enable_fullgraph=False),
    )
    pipeline.torch_compile()
    assert calls == ([pipeline] if enable else [])


@pytest.mark.cpu_only
def test_torch_compile_refuses_fullgraph(monkeypatch):
    calls = []
    monkeypatch.setattr(BasePipeline, "torch_compile", lambda self: calls.append(self))
    pipeline = object.__new__(Cosmos3SimAutoPipeline)
    pipeline.pipeline_config = SimpleNamespace(
        extra_attrs={"enable_torch_compile": True},
        torch_compile=SimpleNamespace(enable_fullgraph=True),
    )
    with pytest.raises(ValueError, match="enable_fullgraph"):
        pipeline.torch_compile()
    assert calls == []
    # Without the Sim-Auto compile opt-in the pipeline runs eager and fullgraph is moot.
    pipeline.pipeline_config.extra_attrs = {"enable_torch_compile": False}
    pipeline.torch_compile()
    assert calls == []


@pytest.mark.cpu_only
def test_cuda_graph_setup_keeps_every_graph_of_a_rollout():
    from tensorrt_llm._torch.visual_gen.models.cosmos3.multiview_cuda_graph import (
        Cosmos3MultiviewCUDAGraphRunner,
    )

    pipeline = object.__new__(Cosmos3SimAutoPipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.pipeline_config = SimpleNamespace(
        cuda_graph=SimpleNamespace(enable=True),
        torch_compile=SimpleNamespace(enable=False),
        extra_attrs={},
        visual_gen_mapping=None,
    )
    pipeline.offloader = SimpleNamespace(stages=lambda: ())
    pipeline._cuda_graph_runners = {}
    model = _sim_auto_transformer(cuda=False)
    pipeline.transformer = model
    pipeline._setup_cuda_graphs()
    runner = pipeline._cuda_graph_runners["transformer"]
    assert isinstance(runner, Cosmos3MultiviewCUDAGraphRunner)
    assert runner.MAX_GRAPHS == Cosmos3SimAutoPipeline.MAX_CUDA_GRAPHS == 8
    assert Cosmos3MultiviewCUDAGraphRunner.MAX_GRAPHS == 4  # the Transfer-Auto limit
    assert "multiview_rolling" in runner._extra_key_fns


def _spec_pipeline() -> Cosmos3SimAutoPipeline:
    pipeline = object.__new__(Cosmos3SimAutoPipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.transformer = SimpleNamespace(
        multiview_rig=SimpleNamespace(camera_ids={camera: 0 for camera in _CAMERA_IDS})
    )
    return pipeline


def _frame() -> torch.Tensor:
    return torch.zeros(1, 2, 2, 3, dtype=torch.uint8)


def _block(control=True, vision=True, **overrides) -> dict:
    """An ``extra_params['multiview']`` block on every test camera."""
    views = []
    for camera in _CAMERA_IDS:
        view = {"camera_key": camera, "caption": "A road."}
        if control:
            view["control"] = _frame()
        if vision:
            view["vision"] = _frame()
        views.append(view)
    block = {"model_mode": "image2video", "views": views}
    block.update(overrides)
    return block


@pytest.mark.cpu_only
def test_request_spec_describes_the_causal_request():
    specs = _spec_pipeline().extra_param_specs
    description = specs[MULTIVIEW_EXTRA_PARAM].description
    assert "'image2video'" in description and "text2video" not in description
    validator = specs[MULTIVIEW_EXTRA_PARAM].validator
    # The spec travels to the coordinator pickled, with the multiview rig bound.
    validator = pickle.loads(pickle.dumps(validator))
    assert validator.func is validate_sim_auto_extra_param
    assert validator.keywords["known_cameras"] == tuple(_CAMERA_IDS)
    validator(_block())


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "block,match",
    [
        (_block(vision=False, model_mode="text2video"), "model_mode must be 'image2video'"),
        (_block(model_mode="video2video"), "model_mode must be 'image2video'"),
        (_block(control=False), "every camera needs a control video"),
        (_block(flow_shift=5.0), "flow_shift"),
        (_block(per_view_negative_prompt="blurry"), "per_view_negative_prompt"),
        # The multiview checks still run first.
        (_block(vision=False), "image2video needs a vision input"),
    ],
)
def test_request_spec_refuses_blocks_the_causal_checkpoint_does_not_generate(block, match):
    validator = _spec_pipeline().extra_param_specs[MULTIVIEW_EXTRA_PARAM].validator
    with pytest.raises(ValueError, match=match):
        validator(block)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "overrides",
    [{}, {"flow_shift": None}, {"flow_shift": DEFAULT_FLOW_SHIFT}, {"control_guidance": 1.0}],
)
def test_request_spec_accepts_the_causal_request(overrides):
    validate_sim_auto_extra_param(_block(**overrides))


def _load_config(*, cfg_size=1, ulysses_size=1, linear_steps=(), attention_steps=()):
    recipe = SimpleNamespace(ignore_steps=list(attention_steps)) if attention_steps else None
    return SimpleNamespace(
        visual_gen_mapping=SimpleNamespace(cfg_size=cfg_size, ulysses_size=ulysses_size),
        model_configs={
            "transformer": SimpleNamespace(
                quant_config=SimpleNamespace(ignore_steps=list(linear_steps)),
                attention=SimpleNamespace(quant_attention_config=recipe),
            )
        },
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "overrides,error,match",
    [
        ({"linear_steps": (0,)}, NotImplementedError, r"quant_config\.ignore_steps"),
        ({"attention_steps": (3,)}, NotImplementedError, r"quant_attention_config\.ignore_steps"),
        ({"cfg_size": 2}, NotImplementedError, "no unconditional branch"),
        ({"ulysses_size": 4}, NotImplementedError, "ulysses_size 1 or 2, got 4"),
    ],
)
def test_unsupported_load_options_are_refused_before_the_model_is_built(overrides, error, match):
    check_sim_auto_pipeline_config(_load_config())
    check_sim_auto_pipeline_config(_load_config(ulysses_size=2))
    check_sim_auto_pipeline_config(SimpleNamespace())
    with pytest.raises(error, match=match):
        check_sim_auto_pipeline_config(_load_config(**overrides))
    # The constructor refuses it before BasePipeline builds any transformer.
    with pytest.raises(error, match=match):
        Cosmos3SimAutoPipeline(_load_config(**overrides))


# ---------------------------------------------------------------------------
# Transformer rollout inputs
# ---------------------------------------------------------------------------


@pytest.mark.cpu_only
def test_begin_rolling_puts_each_caption_after_its_sink(monkeypatch):
    lengths = [6, 9]
    text_ids = torch.ones(2, 11, dtype=torch.long)
    text_mask = torch.zeros_like(text_ids)
    for view, length in enumerate(lengths):
        text_mask[view, :length] = 1
    seen = []

    def language_model(ids, mask, freqs, timestep):
        seen.append(ids.shape)
        tags = torch.arange(2).view(2, 1) * 100 + torch.arange(ids.shape[1]).view(1, -1)
        tags = tags.float().view(2, ids.shape[1], 1, 1)
        return [(tags, -tags)]

    language_model.rotary_emb = None
    monkeypatch.setattr(transformer_cosmos3, "_multiview_text_rope_freqs", lambda *args: None)
    owner = SimpleNamespace(
        sim_auto=parse_sim_auto_config(sim_auto_block(), _top_level()),
        sharder=SimpleNamespace(is_active=False),
        language_model=language_model,
        unified_3d_mrope_temporal_modality_margin=15000,
    )
    cache = Cosmos3VFMTransformer.begin_rolling(
        owner,
        text_ids,
        text_mask,
        tokens_per_frame=3,
        timestep=torch.ones(1),
        dtype=torch.float32,
    )
    assert seen == [torch.Size([2, 9])]
    expected = [0, 1, 2, 3, *range(6), 100, 101, 102, 103, *range(100, 109)]
    k, v = cache.prefix()[0]
    assert k.flatten().tolist() == expected
    assert torch.equal(v, -k)
    assert cache.caption_lens == (10, 13)
    # Media positions start after the longest caption.
    assert cache.media_temporal_offset == 9 + 15000


@pytest.mark.cpu_only
def test_rolling_forward_positions_are_the_chunk_frames_of_the_whole_video(monkeypatch):
    num_views, latent_frames, Hp, Wp = 2, 7, 2, 3
    offset = 15009
    monkeypatch.setattr(
        transformer_cosmos3,
        "_vision_rope_freqs",
        lambda rotary, positions, device, dtype: positions,
    )
    owner = SimpleNamespace(
        multiview_attention=SimpleNamespace(cross_view_window_bounds=WINDOW),
        base_fps=30.0,
        temporal_compression_factor=4,
        enable_fps_modulation=True,
        language_model=SimpleNamespace(rotary_emb=None),
    )
    caption = torch.zeros(1, 5, 1, 4)
    cache = Cosmos3RollingKVCache(
        [(caption, caption.clone())],
        (2, 3),
        num_views=num_views,
        tokens_per_frame=Hp * Wp,
        frames_per_chunk=3,
        media_temporal_offset=offset,
    )
    whole, _ = compute_mrope_position_ids_vision(
        num_views * latent_frames,
        Hp,
        Wp,
        temporal_offset=offset,
        fps=30.0,
        base_fps=30.0,
        temporal_compression_factor=4,
        enable_fps_modulation=True,
        temporal_position_period=latent_frames,
    )
    whole = whole.view(3, num_views, latent_frames, Hp * Wp)
    for segment, write in (
        (Cosmos3RollingSegment(0, 1), True),
        (Cosmos3RollingSegment(1, 3), False),
    ):
        inputs = Cosmos3VFMTransformer.rolling_forward_inputs(
            owner,
            cache,
            segment,
            Hp=Hp,
            Wp=Wp,
            fps=30.0,
            write_memory=write,
            device=torch.device("cpu"),
            dtype=torch.float32,
        )
        target = whole[:, :, segment.start : segment.start + segment.num_frames].reshape(3, -1)
        # Controls take the positions of the target frames they govern.
        assert torch.equal(inputs.freqs_gen, torch.cat([target, target], dim=1))
        assert (inputs.kv_destinations is not None) == write
        if write:
            cache.commit(segment)


def _plan_signature(plan):
    """Host values and index tensors of a rolling attention plan."""
    tensors = [t for group in plan.groups for t in (group.query_index, group.key_index)]
    scalars = (
        plan.frames_per_view,
        plan.caption_lens,
        plan.num_memory_tokens,
        len(plan.same_view_groups),
        len(plan.cross_view_groups),
    )
    return scalars, tensors


@pytest.mark.cpu_only
def test_equal_rolling_layouts_have_equal_plans(monkeypatch):
    monkeypatch.setattr(
        transformer_cosmos3,
        "_vision_rope_freqs",
        lambda rotary, positions, device, dtype: positions,
    )
    owner = SimpleNamespace(
        multiview_attention=SimpleNamespace(cross_view_window_bounds=WINDOW),
        base_fps=30.0,
        temporal_compression_factor=4,
        enable_fps_modulation=True,
        language_model=SimpleNamespace(rotary_emb=None),
    )
    caption = torch.zeros(1, 5, 1, 4)
    cache = Cosmos3RollingKVCache(
        [(caption, caption.clone())],
        (2, 3),
        num_views=2,
        tokens_per_frame=6,
        frames_per_chunk=3,
        media_temporal_offset=15009,
    )
    plans = {}
    chunks = causal_chunks(12, 3)  # [0], [1-3], [4-6], [7-9], [10-11]
    for chunk in chunks:
        segment = Cosmos3RollingSegment(chunk.start, chunk.num_frames)
        inputs = Cosmos3VFMTransformer.rolling_forward_inputs(
            owner,
            cache,
            segment,
            Hp=2,
            Wp=3,
            fps=30.0,
            write_memory=chunk.index < len(chunks) - 1,
            device=torch.device("cpu"),
            dtype=torch.float32,
        )
        plans.setdefault(inputs.layout, []).append((segment, _plan_signature(inputs.plan)))
        if inputs.kv_destinations is not None:
            cache.commit(segment)
    # Chunk 0, chunk 1 (the memory holds the sink only), the steady state (frame 0 is outside
    # the cross-view window of chunk [4-6] and later), the clipped last chunk.
    assert [[segment.start for segment, _ in group] for group in plans.values()] == [
        [0],
        [1],
        [4, 7],
        [10],
    ]
    (_, (scalars, tensors)), (_, (other_scalars, other_tensors)) = plans[
        next(key for key in plans if len(plans[key]) == 2)
    ]
    assert scalars == other_scalars and len(tensors) == len(other_tensors)
    assert all(torch.equal(a, b) for a, b in zip(tensors, other_tensors))
    # Distinct layouts have distinct plans.
    signatures = [group[0][1] for group in plans.values()]
    for i, (scalars, tensors) in enumerate(signatures):
        for other_scalars, other_tensors in signatures[i + 1 :]:
            assert scalars != other_scalars or not all(
                torch.equal(a, b) for a, b in zip(tensors, other_tensors)
            )


# ---------------------------------------------------------------------------
# Rollout schedule
# ---------------------------------------------------------------------------


class _RecordingTransformer:
    """Records every forward of ``Cosmos3SimAutoPipeline._rollout`` and predicts zero velocity."""

    def __init__(self, config):
        self.sim_auto = config
        self.calls = []
        self.commits = []

    def _pad_to_patch_size(self, H, W):
        return H, W, H, W

    def begin_rolling(self, text_ids, text_mask, **kwargs):
        commits = self.commits
        return SimpleNamespace(commit=lambda segment: commits.append(segment))

    def rolling_forward_inputs(self, cache, segment, *, write_memory, **kwargs):
        return Cosmos3RollingForward(
            chunk=segment,
            prefix_kv=(),
            plan=None,
            freqs_gen=(None, None),
            kv_destinations=((None, None),) if write_memory else None,
        )

    def __call__(
        self, *, hidden_states, raw_timestep, noisy_frame_mask, control_latents, rolling, **kw
    ):
        assert control_latents.shape[2] == hidden_states.shape[2]
        self.calls.append(
            (
                (rolling.chunk.start, rolling.chunk.num_frames),
                round(float(raw_timestep), 3),
                noisy_frame_mask is None,
                rolling.kv_destinations is not None,
            )
        )
        return SimpleNamespace(video=torch.zeros_like(hidden_states))


@pytest.mark.cpu_only
def test_rollout_denoises_each_chunk_then_writes_it_into_the_memory():
    config = parse_sim_auto_config(sim_auto_block(), _top_level())
    transformer = _RecordingTransformer(config)
    pipeline = object.__new__(Cosmos3SimAutoPipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.pipeline_config = SimpleNamespace(torch_dtype=torch.float32)
    pipeline._device = torch.device("cpu")
    pipeline.offloader = SimpleNamespace(context_if_requested=None)
    pipeline.transformer = transformer
    num_views, frames = 2, 7
    target = torch.randn(1, 4, num_views * frames, 2, 2)
    latent = pipeline._rollout(
        SimpleNamespace(seed=0, fps=30.0),
        torch.zeros_like(target),
        target,
        MultiviewTextInputs(torch.ones(2, 3), torch.ones(2, 3), (3, 3)),
        view_ids=torch.tensor([0, 1]),
        num_views=num_views,
        frames_per_view=frames,
        latent_hw=(2, 2),
    )
    # (chunk, raw timestep, noisy, writes the memory): chunk 0 is only written into the memory;
    # every later chunk is denoised in 4 steps and then, unless it is the last, written clean.
    denoise = [
        (1000.0, True, False),
        (937.5, True, False),
        (833.333, True, False),
        (625.0, True, False),
    ]
    refresh = [(0.0, False, True)]
    expected = [((0, 1), *call) for call in refresh]
    expected += [((1, 3), *call) for call in denoise + refresh]
    expected += [((4, 3), *call) for call in denoise]
    assert transformer.calls == expected
    assert transformer.commits == [Cosmos3RollingSegment(0, 1), Cosmos3RollingSegment(1, 3)]
    latent = latent.view(1, 4, num_views, frames, 2, 2)
    target = target.view(1, 4, num_views, frames, 2, 2)
    assert torch.equal(latent[:, :, :, 0], target[:, :, :, 0])
    assert not torch.equal(latent[:, :, :, 1:], target[:, :, :, 1:])


# ---------------------------------------------------------------------------
# CUDA graphs and torch.compile on a random-weight rollout (GPU)
# ---------------------------------------------------------------------------


def _sim_auto_transformer(*, cuda: bool = True) -> Cosmos3VFMTransformer:
    """A two-layer three-camera causal transformer with checkpoint-like random weights."""
    from cosmos3_multiview_test_weights import checkpoint_like_multiview_weights
    from test_cosmos3_multiview import _model_config, _reduced_multiview_config, _root_config

    cfg = _reduced_multiview_config()
    del cfg.multiview
    setattr(cfg, SIM_AUTO_CONFIG_KEY, sim_auto_block())
    model = Cosmos3VFMTransformer(_model_config(cfg))
    model.multiview_attention = parse_multiview_attention_policy(
        _root_config(), model.multiview_rig
    )
    if not cuda:
        return model
    from test_cosmos3_multiview_pipeline import _to_cuda_bf16

    model = _to_cuda_bf16(model)
    weights_cfg = SimpleNamespace(**vars(cfg), multiview=sim_auto_multiview_block(sim_auto_block()))
    model.load_weights(checkpoint_like_multiview_weights(weights_cfg))
    model.post_load_weights()
    return model


_GPU_VIEW_IDS = (1, 0, 5)
_GPU_CAPTION_LENS = (9, 6, 7)
# Chunks [0], [1-3], [4-6], [7-9]: chunk [7-9] reads a memory where [4-6] replaced [1-3].
_GPU_FRAMES = 10


def _gpu_pipeline(model: Cosmos3VFMTransformer, *, cuda_graph: bool) -> Cosmos3SimAutoPipeline:
    pipeline = object.__new__(Cosmos3SimAutoPipeline)
    # BasePipeline is an nn.Module: set up its registries before assigning the transformer.
    torch.nn.Module.__init__(pipeline)
    pipeline.pipeline_config = SimpleNamespace(
        cuda_graph=SimpleNamespace(enable=cuda_graph),
        torch_compile=SimpleNamespace(enable=False),
        torch_dtype=torch.bfloat16,
        visual_gen_mapping=None,
        extra_attrs={},
    )
    pipeline.offloader = SimpleNamespace(
        stages=lambda: (), context_if_requested=lambda name: contextlib.nullcontext()
    )
    pipeline._device = torch.device("cuda")
    pipeline._cuda_graph_runners = {}
    pipeline.transformer = model
    # What BasePipeline.__init__ runs once the transformer exists.
    pipeline._setup_cuda_graphs()
    return pipeline


def _gpu_rollout(pipeline: Cosmos3SimAutoPipeline, seed: int, *, memory=None, teacher=None):
    """``_rollout`` of a three-camera sample drawn from ``seed`` (media, captions of the same
    lengths, noise): the final latent and the velocity of every forward, in call order.

    ``memory`` collects the rows that every memory-writing forward wrote. With ``teacher``
    (the velocities and ``memory`` of another rollout of the same sample), the sampler steps
    with the teacher's velocities and every memory write is replaced by the teacher's rows, so
    each forward reads the teacher rollout's latents and memory.
    """
    velocities, written = [], []

    def chunk_velocity(*args, **kwargs):
        velocity = Cosmos3SimAutoPipeline._chunk_velocity(pipeline, *args, **kwargs)
        velocities.append(velocity.clone())
        destinations = args[3].kv_destinations
        if destinations is not None:
            written.append([(k.clone(), v.clone()) for k, v in destinations])
            if teacher is not None:
                for (k, v), (k_teacher, v_teacher) in zip(
                    destinations, teacher[1][len(written) - 1], strict=True
                ):
                    k.copy_(k_teacher)
                    v.copy_(v_teacher)
        return velocity if teacher is None else teacher[0][len(velocities) - 1].clone()

    pipeline._chunk_velocity = chunk_velocity
    generator = torch.Generator(device="cuda").manual_seed(seed)
    views, frames = len(_GPU_VIEW_IDS), _GPU_FRAMES
    control = torch.randn(1, 48, views * frames, 4, 6, device="cuda", generator=generator)
    target = torch.randn(control.shape, device="cuda", generator=generator)
    text_ids = torch.randint(
        1, 64, (views, max(_GPU_CAPTION_LENS)), device="cuda", generator=generator
    )
    text_mask = torch.zeros_like(text_ids)
    for row, length in enumerate(_GPU_CAPTION_LENS):
        text_mask[row, :length] = 1
    with torch.inference_mode():
        latent = pipeline._rollout(
            SimpleNamespace(seed=seed, fps=30.0),
            control,
            target,
            MultiviewTextInputs(text_ids, text_mask, _GPU_CAPTION_LENS),
            view_ids=torch.tensor(_GPU_VIEW_IDS, device="cuda"),
            num_views=views,
            frames_per_view=frames,
            latent_hw=(4, 6),
        )
    pipeline.transformer.reset_cache()
    if memory is not None:
        memory.extend(written)
    return latent, velocities


# Forwards of a 10-frame rollout: a memory write, then 4 steps per chunk and a memory write
# after every chunk but the last.
_GPU_FORWARDS = 1 + 3 * 4 + 2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
class TestRolloutCudaGraph:
    """Rollouts with the pipeline's CUDA-graph runner equal the eager rollout bitwise."""

    @staticmethod
    def _assert_equal(got, expected, msg):
        latent, velocities = got
        expected_latent, expected_velocities = expected
        assert len(velocities) == len(expected_velocities) == _GPU_FORWARDS, msg
        for index, (velocity, want) in enumerate(zip(velocities, expected_velocities)):
            assert torch.equal(velocity, want), f"{msg}: forward {index}"
        assert torch.equal(latent, expected_latent), msg

    def test_replay_equals_eager(self):
        model = _sim_auto_transformer()
        eager = _gpu_pipeline(model, cuda_graph=False)
        expected = {seed: _gpu_rollout(eager, seed) for seed in (3, 4)}
        assert model._rolling_buffers is None  # eager rollouts keep no memory
        assert not torch.equal(expected[3][0], expected[4][0])

        graphed = _gpu_pipeline(model, cuda_graph=True)
        runner = graphed._cuda_graph_runners["transformer"]
        captured = _gpu_rollout(graphed, 3)
        # Chunk 0; the denoising and memory-write forwards of chunk [1-3] and of chunk
        # [4-6]; chunk [7-9] denoises on the graph of chunk [4-6].
        assert len(runner.graphs) == 5
        buffers = [k.data_ptr() for k, _ in model._rolling_buffers]
        # Other media, captions and noise: replays only, on the same memory buffers.
        replayed = _gpu_rollout(graphed, 4)
        assert len(runner.graphs) == 5
        assert [k.data_ptr() for k, _ in model._rolling_buffers] == buffers
        self._assert_equal(captured, expected[3], "capture rollout")
        self._assert_equal(replayed, expected[4], "replay rollout")

        # Two graphs at most: the rollout captures again as it goes and still equals eager.
        runner.clear()
        runner.MAX_GRAPHS = 2
        self._assert_equal(_gpu_rollout(graphed, 4), expected[4], "rollout with eviction")
        assert len(runner.graphs) == 2

    def test_a_stale_rotary_table_breaks_parity(self):
        # Negative control: a replay that keeps the rotary table of its capture (the chunk
        # positions of chunk [4-6]) must fail the gate on chunk [7-9].
        from tensorrt_llm._torch.visual_gen.cuda_graph_runner import CUDAGraphRunner

        model = _sim_auto_transformer()
        expected = _gpu_rollout(_gpu_pipeline(model, cuda_graph=False), 3)
        graphed = _gpu_pipeline(model, cuda_graph=True)
        runner = graphed._cuda_graph_runners["transformer"]

        def stale_replay(key, args, kwargs):
            runner._recent_keys.move_to_end(key)
            kwargs = {**kwargs, "rolling": runner.static_inputs[key][1]["rolling"]}
            video, image, audio, action = CUDAGraphRunner.replay(runner, key, args, kwargs)
            return transformer_cosmos3.TransformerOutput(
                video=video, image=image, audio=audio, action=action
            )

        runner.replay = stale_replay
        latent, velocities = _gpu_rollout(graphed, 3)
        # Chunks [0]-[4-6] capture and replay with their own table and still match.
        for velocity, want in zip(velocities[:11], expected[1][:11]):
            assert torch.equal(velocity, want)
        with pytest.raises(AssertionError):
            assert_feature_parity(latent, expected[0], STRICT, msg="stale rotary table")

    def test_torch_compile_matches_eager(self):
        from torch._dynamo.utils import counters

        model = _sim_auto_transformer()
        eager_memory = []
        eager_latent, eager_velocities = _gpu_rollout(
            _gpu_pipeline(model, cuda_graph=False), 3, memory=eager_memory
        )
        pipeline = _gpu_pipeline(model, cuda_graph=False)
        pipeline.pipeline_config.torch_compile = TorchCompileConfig(enable=True)
        pipeline.pipeline_config.extra_attrs = {"enable_torch_compile": True}
        torch._dynamo.reset()
        counters.clear()
        pipeline.torch_compile()
        # Each compiled forward reads the eager rollout's latents and memory, so a comparison
        # measures that forward alone, not the drift of a free-running bf16 rollout.
        memory = []
        latent, velocities = _gpu_rollout(
            pipeline, 3, memory=memory, teacher=(eager_velocities, eager_memory)
        )
        assert counters["stats"]["unique_graphs"] > 0, "torch.compile compiled no graph"
        print(f"[sim-auto compile] dynamo stats {dict(counters['stats'])}")
        assert len(velocities) == len(eager_velocities) == _GPU_FORWARDS
        assert torch.equal(latent, eager_latent)
        # The memory-write forwards (0, 5, 10): the pipeline uses the rows they write, not
        # their output.
        assert len(memory) == len(eager_memory) == 3
        for write, (layers, eager_layers) in enumerate(zip(memory, eager_memory)):
            for layer, (rows, eager_rows) in enumerate(zip(layers, eager_layers)):
                for name, got, want in zip("kv", rows, eager_rows):
                    assert_feature_parity(
                        got, want, RELAXED, msg=f"compiled memory write {write} {name}{layer}"
                    )
        # A bf16 velocity can hold a single element a few ulps further off than RELAXED's
        # max-abs bound (rel_l2 * max|expected|) allows; that bound is doubled, while rel_l2 and
        # cosine stay RELAXED.
        velocity_tol = ParityTolerance(rel_l2=2 * RELAXED.rel_l2, cosine=RELAXED.cosine)
        for index in sorted(set(range(_GPU_FORWARDS)) - {0, 5, 10}):
            msg = f"compiled denoising forward {index}"
            metrics = assert_feature_parity(
                velocities[index], eager_velocities[index], velocity_tol, msg=msg
            )
            print(f"[sim-auto compile] forward {index} {metrics}")
            assert metrics["rel_l2"] <= RELAXED.rel_l2, f"{msg}: {metrics}"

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
from types import SimpleNamespace

import pytest
import torch
from cosmos3_sim_auto_test_config import SIM_AUTO_CAMERA_IDS as _CAMERA_IDS
from cosmos3_sim_auto_test_config import sim_auto_block

from tensorrt_llm._torch.visual_gen.models.cosmos3 import transformer_cosmos3
from tensorrt_llm._torch.visual_gen.models.cosmos3.causal_vae import (
    CausalVideoDecoder,
    CausalVideoEncoder,
)
from tensorrt_llm._torch.visual_gen.models.cosmos3.multiview import parse_multiview_rig_config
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
    Cosmos3MultiviewRequest,
    Cosmos3MultiviewView,
)
from tensorrt_llm._torch.visual_gen.models.cosmos3.multiview_rolling import (
    Cosmos3RollingForward,
    Cosmos3RollingKVCache,
)
from tensorrt_llm._torch.visual_gen.models.cosmos3.pipeline_cosmos3_multiview import (
    Cosmos3MultiviewPipeline,
    MultiviewTextInputs,
)
from tensorrt_llm._torch.visual_gen.models.cosmos3.pipeline_cosmos3_sim_auto import (
    Cosmos3SimAutoPipeline,
    check_sim_auto_request,
)
from tensorrt_llm._torch.visual_gen.models.cosmos3.sim_auto import (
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
from tensorrt_llm._torch.visual_gen.models.wan.wan_vae import WanVAE, WanVAEConfig
from tensorrt_llm._torch.visual_gen.pipeline_registry import PIPELINE_REGISTRY, AutoPipeline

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
def test_torch_compile_is_refused():
    pipeline = object.__new__(Cosmos3SimAutoPipeline)
    pipeline.pipeline_config = SimpleNamespace(extra_attrs={"enable_torch_compile": True})
    with pytest.raises(NotImplementedError, match="enable_torch_compile"):
        pipeline.torch_compile()
    pipeline.pipeline_config = SimpleNamespace(extra_attrs={})
    pipeline.torch_compile()


@pytest.mark.cpu_only
def test_request_spec_describes_the_causal_request():
    pipeline = object.__new__(Cosmos3SimAutoPipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.transformer = SimpleNamespace(
        multiview_rig=SimpleNamespace(camera_ids={camera: 0 for camera in _CAMERA_IDS})
    )
    specs = pipeline.extra_param_specs
    description = specs[MULTIVIEW_EXTRA_PARAM].description
    assert "'image2video'" in description and "text2video" not in description
    assert specs[MULTIVIEW_EXTRA_PARAM].validator is not None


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


def _bare_pipeline(transformer) -> Cosmos3SimAutoPipeline:
    pipeline = object.__new__(Cosmos3SimAutoPipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.pipeline_config = SimpleNamespace(torch_dtype=torch.float32)
    pipeline._device = torch.device("cpu")
    pipeline.offloader = SimpleNamespace(
        context_if_requested=lambda *_: contextlib.nullcontext(), requested_components=set
    )
    pipeline.transformer = transformer
    return pipeline


@pytest.mark.cpu_only
def test_rollout_denoises_each_chunk_then_writes_it_into_the_memory():
    config = parse_sim_auto_config(sim_auto_block(), _top_level())
    transformer = _RecordingTransformer(config)
    pipeline = _bare_pipeline(transformer)
    num_views, frames = 2, 7
    condition = torch.randn(1, 4, num_views, 2, 2)
    controls, finished = [], []

    def control_chunk(chunk):
        controls.append(chunk.index)
        return torch.zeros(1, 4, num_views * chunk.num_frames, 2, 2)

    def on_chunk(chunk, latent):
        # A chunk is final before it is written into the memory.
        assert len(transformer.commits) == chunk.index
        finished.append((chunk.index, latent.clone()))

    pipeline._rollout(
        SimpleNamespace(seed=0, fps=30.0),
        control_chunk,
        condition,
        MultiviewTextInputs(torch.ones(2, 3), torch.ones(2, 3), (3, 3)),
        view_ids=torch.tensor([0, 1]),
        num_views=num_views,
        frames_per_view=frames,
        latent_hw=(2, 2),
        on_chunk=on_chunk,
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
    assert controls == [0, 1, 2]
    assert [index for index, _ in finished] == [0, 1, 2]
    assert torch.equal(finished[0][1], condition)
    assert [latent.shape[2] for _, latent in finished] == [num_views, 3 * num_views, 3 * num_views]


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "latent_frames,expected",
    [(1, [(0, 1)]), (6, [(0, 1), (1, 13), (13, 21)]), (5, [(0, 1), (1, 13), (13, 17)])],
)
def test_chunk_video_frames_tile_the_video(latent_frames, expected):
    chunks = causal_chunks(latent_frames, 3)
    rows = [chunk.video_frames(4) for chunk in chunks]
    assert [(r.start, r.stop) for r in rows] == expected
    assert rows[-1].stop == 4 * (latent_frames - 1) + 1


# ---------------------------------------------------------------------------
# Causal VAE encode/decode and chunked output
# ---------------------------------------------------------------------------

_TINY_VAE = dict(
    base_dim=8,
    decoder_base_dim=8,
    z_dim=4,
    dim_mult=[1, 2, 2, 2],
    num_res_blocks=1,
    attn_scales=[],
    temperal_downsample=[False, True, True],
    is_residual=True,
    in_channels=12,
    out_channels=12,
    patch_size=2,
    latents_mean=[0.1, -0.2, 0.3, 0.0],
    latents_std=[1.5, 0.5, 2.0, 1.0],
)


def _tiny_vae(kind: str) -> torch.nn.Module:
    torch.manual_seed(0)
    if kind == "native":
        vae = WanVAE(WanVAEConfig.from_dict(_TINY_VAE))
    else:
        from diffusers import AutoencoderKLWan

        vae = AutoencoderKLWan(**_TINY_VAE)
    return vae.eval()


@pytest.mark.cpu_only
@pytest.mark.parametrize("offload", [False, True], ids=["resident", "offload"])
@pytest.mark.parametrize("kind", ["native", "diffusers"])
def test_causal_vae_in_parts_equals_one_call(kind, offload):
    vae = _tiny_vae(kind)
    video = torch.rand(2, 3, 21, 32, 32) * 2 - 1
    with torch.no_grad():
        latent = vae.encode(video).latent_dist.mode()
        decoded = vae.decode(latent, return_dict=False)[0]
    encoder = CausalVideoEncoder(vae, offload=offload)
    parts = [encoder(video[:, :, :1]), encoder(video[:, :, 1:13]), encoder(video[:, :, 13:])]
    assert [p.shape[2] for p in parts] == [1, 3, 2]
    # Same ops in the same order; only the memory layout (channels-last) may differ.
    torch.testing.assert_close(torch.cat(parts, dim=2), latent, rtol=0, atol=1e-5)
    decoder = CausalVideoDecoder(vae, offload=offload)
    parts = [decoder(latent[:, :, :1]), decoder(latent[:, :, 1:4]), decoder(latent[:, :, 4:])]
    assert [p.shape[2] for p in parts] == [1, 12, 8]
    torch.testing.assert_close(torch.cat(parts, dim=2), decoded, rtol=0, atol=1e-5)


@pytest.mark.cpu_only
def test_causal_vae_cache_keeps_only_its_own_frames():
    vae = _tiny_vae("native")
    encoder, decoder = CausalVideoEncoder(vae), CausalVideoDecoder(vae)
    encoder(torch.zeros(1, 3, 9, 32, 32))
    decoder(torch.zeros(1, 4, 3, 2, 2))
    for coder in (encoder, decoder):
        entries = [e for e in coder._cache.entries if isinstance(e, torch.Tensor)]
        assert entries
        for entry in entries:
            assert entry.untyped_storage().nbytes() == entry.numel() * entry.element_size()


@pytest.mark.cpu_only
def test_causal_vae_encoder_refuses_frames_off_the_temporal_groups():
    encoder = CausalVideoEncoder(_tiny_vae("native"))
    with pytest.raises(ValueError, match="1 \\+ 4 \\* k"):
        encoder(torch.zeros(1, 3, 4, 32, 32))
    encoder(torch.zeros(1, 3, 1, 32, 32))
    with pytest.raises(ValueError, match="4 \\* k"):
        encoder(torch.zeros(1, 3, 5, 32, 32))


class _RolloutTransformer(_RecordingTransformer):
    def __init__(self, config):
        super().__init__(config)
        self.multiview_rig = SimpleNamespace(camera_ids=_CAMERA_IDS, num_embeddings=16)
        self.reset_calls = 0

    def reset_cache(self):
        self.reset_calls += 1

    def __call__(self, *, hidden_states, control_latents, **kwargs):
        # A velocity that depends on the input and the control, so the chunks differ.
        super().__call__(hidden_states=hidden_states, control_latents=control_latents, **kwargs)
        return SimpleNamespace(video=0.1 * hidden_states + 0.05 * control_latents)


def _forward_pipeline(num_views, frames):
    config = parse_sim_auto_config(sim_auto_block(), _top_level())
    pipeline = _bare_pipeline(_RolloutTransformer(config))
    pipeline.vae = _tiny_vae("native")
    pipeline.guardrails_disabled = True
    pipeline.safety_checker = None
    generator = torch.Generator().manual_seed(1)
    controls = [
        torch.randint(0, 256, (3, frames, 32, 32), dtype=torch.uint8, generator=generator)
        for _ in range(num_views)
    ]
    targets = [
        torch.randint(0, 256, (3, 1, 32, 32), dtype=torch.uint8, generator=generator).expand(
            -1, frames, -1, -1
        )
        for _ in range(num_views)
    ]
    pipeline.prepare_view_media = lambda request: (controls, targets)
    pipeline.build_prompts = lambda request: (None, [[1, 2, 3]] * num_views, [])
    pipeline._text_inputs = lambda ids: MultiviewTextInputs(
        torch.ones(num_views, 3), torch.ones(num_views, 3), (3,) * num_views
    )
    request = Cosmos3MultiviewRequest(
        views=tuple(
            Cosmos3MultiviewView(camera_key=camera, caption="c", control=b"x", vision=b"x")
            for camera in list(_CAMERA_IDS)[:num_views]
        ),
        model_mode="image2video",
        per_view_negative_prompt=None,
        flow_shift=DEFAULT_FLOW_SHIFT,
        height=32,
        width=32,
        num_frames=frames,
        fps=30.0,
        num_inference_steps=4,
        guidance_scale=1.0,
        seed=3,
        aspect_ratio="1,1",
    )
    return pipeline, request, controls, targets


@pytest.mark.cpu_only
def test_chunked_forward_equals_a_whole_video_encode_and_decode():
    """Per-chunk causal encode/decode gives the video of encoding the whole control video and
    decoding the whole latent (the camera-major layout of ``encode_views``/``decode_views``)."""
    num_views, frames = 2, 25
    pipeline, request, controls, targets = _forward_pipeline(num_views, frames)
    latents, control_latents = [], []
    rollout = pipeline._rollout

    def recording_rollout(request, control_chunk, condition, text, *, on_chunk, **kwargs):
        def control(chunk):
            value = control_chunk(chunk)
            control_latents.append(value)
            return value

        def finish(chunk, latent):
            latents.append(latent.clone())
            on_chunk(chunk, latent)

        return rollout(request, control, condition, text, on_chunk=finish, **kwargs)

    pipeline._rollout = recording_rollout
    output = pipeline.forward(request, use_guardrails=False)
    assert pipeline.transformer.reset_calls == 1
    assert output.video.shape == (1, num_views * frames, 32, 32, 3)

    def camera_major(parts):
        per_view = [p.chunk(num_views, dim=2) for p in parts]
        return torch.cat([torch.cat([p[v] for p in per_view], dim=2) for v in range(num_views)], 2)

    whole_control = pipeline.encode_views(controls)
    torch.testing.assert_close(camera_major(control_latents), whole_control, rtol=0, atol=1e-5)
    latent = camera_major(latents)
    condition = pipeline.encode_views([t[:, :1] for t in targets])
    torch.testing.assert_close(latent[:, :, :: latent.shape[2] // num_views], condition)
    expected = pipeline.decode_views(latent, num_views, frames)
    # uint8 truncation may move a value by one level where float32 rounding differs.
    assert (output.video.int() - expected.int()).abs().max() <= 1


@pytest.mark.cpu_only
@pytest.mark.parametrize("components", [set(), {"vae"}], ids=["resident", "vae-offloaded"])
def test_vae_caches_wait_on_the_host_when_the_vae_is_offloaded(monkeypatch, components):
    reference_pipeline, request, _, _ = _forward_pipeline(2, 9)
    reference = reference_pipeline.forward(request, use_guardrails=False).video
    pipeline = _forward_pipeline(2, 9)[0]
    pipeline.offloader.requested_components = lambda: components
    made = []
    for cls in (CausalVideoEncoder, CausalVideoDecoder):

        def record(vae, offload=False, _cls=cls):
            made.append(offload)
            return _cls(vae, offload=offload)

        monkeypatch.setattr(f"{Cosmos3SimAutoPipeline.__module__}.{cls.__name__}", record)
    output = pipeline.forward(request, use_guardrails=False)
    assert made == [bool(components)] * 4
    assert torch.equal(output.video, reference)


@pytest.mark.cpu_only
def test_streamed_chunks_concatenate_to_the_video():
    num_views, frames = 2, 25
    pipeline, request, _, _ = _forward_pipeline(num_views, frames)
    whole = pipeline.forward(request, use_guardrails=False).video
    chunks = []
    pipeline._partial_output_callback = chunks.append
    streamed = pipeline.forward(request, use_guardrails=False)
    assert streamed.video is None
    sizes = [chunk.video.shape[1] // num_views for chunk in chunks]
    assert sizes == [1, 12, 12]
    assert all(chunk.frame_rate == 30.0 for chunk in chunks)
    per_view = [chunk.video.view(num_views, -1, 32, 32, 3) for chunk in chunks]
    video = torch.cat(per_view, dim=1).reshape(1, num_views * frames, 32, 32, 3)
    assert torch.equal(video, whole)


@pytest.mark.cpu_only
def test_infer_installs_the_callback_only_for_the_request(monkeypatch):
    pipeline = object.__new__(Cosmos3SimAutoPipeline)
    seen = []
    monkeypatch.setattr(
        Cosmos3MultiviewPipeline,
        "infer",
        lambda self, req: seen.append(self._partial_output_callback) or "out",
    )
    callback = object()
    assert pipeline.infer(SimpleNamespace(partial_output_callback=callback)) == "out"
    assert pipeline.infer(SimpleNamespace()) == "out"
    assert seen == [callback, None]
    assert pipeline._partial_output_callback is None


@pytest.mark.cpu_only
def test_streaming_stops_at_a_chunk_the_guardrail_rejects():
    num_views, frames = 2, 25
    pipeline, request, _, _ = _forward_pipeline(num_views, frames)
    pipeline.guardrails_disabled = False
    pipeline._is_text_blocked = lambda request: False
    checked = []

    class Checker:
        def check_video_safety(self, frames):
            checked.append(frames.shape[0])
            return None if len(checked) == 3 else frames

    pipeline.safety_checker = Checker()
    chunks = []
    pipeline._partial_output_callback = chunks.append
    with pytest.raises(RuntimeError, match="rejected chunk 1"):
        pipeline.forward(request, use_guardrails=True)
    # Chunk 0 passed (both cameras), chunk 1's first camera was rejected; nothing after it.
    assert checked == [1, 1, 12]
    assert len(chunks) == 1

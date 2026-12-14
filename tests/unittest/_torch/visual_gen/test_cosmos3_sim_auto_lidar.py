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
"""Joint camera + LiDAR generation of Cosmos3-Nano-Sim-Auto.

The rolling attention of a joint chunk is checked against the reference causal model's
visibility, restated here independently: a role-based predicate, then the split of the allowed
keys into same-view and cross-view reads.

Every generation token has a chunk index (``step``) and a role: a control; a condition target
(the initial camera frame, and the measured LiDAR sweep 0 when the request gives one); or a
generated target, CURRENT in the denoising forwards of its own chunk and CLEAN otherwise (its
chunk's clean forward and the memory). For a query of chunk ``k`` a key is allowed when it is:

* a caption: a camera reads its own camera's caption, the LiDAR every caption (none when LiDAR
  does not attend captions);
* for a control query: a control of step ``<= k``, or a condition or CLEAN target of step ``< k``;
* for a condition target query: itself (same view and frame), a control;
* for a CURRENT target query: a CURRENT target, a CLEAN target of step ``< k``, a condition of
  step ``<= k``, a control;
* for a CLEAN target query: a CLEAN target of step ``<= k``, a condition, a control.

An allowed key of the query's own view is read. An allowed key of another view is read only when
both are targets and ``0 <= t_q - t_k <= 0.4`` s (1e-4 tolerance, float32 capture times: camera
frame ``f`` at ``4 f / 30`` s, LiDAR sweep ``s`` at ``s / 10`` s).
"""

import copy
import io
import math
import pickle
from types import SimpleNamespace

import pytest
import torch
from cosmos3_sim_auto_test_config import sim_auto_block
from safetensors.torch import save as save_safetensors

from tensorrt_llm._torch.visual_gen.models.cosmos3 import transformer_cosmos3
from tensorrt_llm._torch.visual_gen.models.cosmos3.lidar_inputs import (
    LIDAR_EXTRA_PARAM,
    WSM_EXTRA_PARAM,
)
from tensorrt_llm._torch.visual_gen.models.cosmos3.lidar_joint import Cosmos3LidarStreamConfig
from tensorrt_llm._torch.visual_gen.models.cosmos3.multiview_attention import (
    CROSS_VIEW_WINDOW_EPS,
    Cosmos3LidarAttentionSlot,
    Cosmos3RollingSegment,
    attention_with_lse,
    build_rolling_attention_plan,
    multiview_attention,
)
from tensorrt_llm._torch.visual_gen.models.cosmos3.multiview_inputs import SYSTEM_PROMPTS
from tensorrt_llm._torch.visual_gen.models.cosmos3.multiview_rolling import (
    Cosmos3RollingForward,
    Cosmos3RollingKVCache,
)
from tensorrt_llm._torch.visual_gen.models.cosmos3.pipeline_cosmos3_multiview import (
    MultiviewTextInputs,
)
from tensorrt_llm._torch.visual_gen.models.cosmos3.pipeline_cosmos3_sim_auto import (
    Cosmos3SimAutoPipeline,
    SimAutoLidarItems,
    validate_sim_auto_lidar_extra_param,
)
from tensorrt_llm._torch.visual_gen.models.cosmos3.sim_auto import (
    causal_chunks,
    joint_causal_chunks,
    parse_sim_auto_config,
    sim_auto_multiview_block,
)
from tensorrt_llm._torch.visual_gen.models.cosmos3.transformer_cosmos3 import (
    Cosmos3VFMTransformer,
    compute_mrope_position_ids_vision,
)

pytestmark = [pytest.mark.cosmos3]

CAMERA_SECONDS = 4 / 30.0
LIDAR_SECONDS = 1 / 10.0
WINDOW = (-0.4, 0.0)

# The released checkpoint's LiDAR stream (transformer/config.json, cosmos3_nano_sim_auto).
LIDAR_BLOCK = {
    "fps": 10.0,
    "latent_channels": 128,
    "range_projection": {"native_height": 128, "model_width": 1808},
    "spatial_compression": [16, 16],
    "temporal_compression_factor": 1,
}


def _top_level() -> SimpleNamespace:
    return SimpleNamespace(
        latent_channel=48,
        latent_patch_size=2,
        temporal_compression_factor=4,
        base_fps=30,
        enable_fps_modulation=True,
        unified_3d_mrope_temporal_modality_margin=15000,
        unified_3d_mrope_reset_spatial_ids=True,
    )


def _joint_block() -> dict:
    block = copy.deepcopy(sim_auto_block())
    block["lidar"] = copy.deepcopy(LIDAR_BLOCK)
    block["lidar_latent_patch_size_hw"] = [1, 1]
    return block


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


@pytest.mark.cpu_only
def test_joint_system_prompt_and_lidar_stream_parse():
    config = parse_sim_auto_config(_joint_block(), _top_level())
    assert config.system_prompt_joint == "av_joint_camera_lidar_transfer"
    assert config.system_prompt_joint in SYSTEM_PROMPTS
    stream = Cosmos3LidarStreamConfig.from_multiview_config(
        sim_auto_multiview_block(_joint_block())
    )
    assert (stream.latent_height, stream.latent_width, stream.tokens_per_frame) == (8, 113, 904)
    assert stream.seconds_per_frame == LIDAR_SECONDS


@pytest.mark.cpu_only
def test_joint_system_prompt_is_optional_but_must_be_known():
    block = _joint_block()
    del block["prompt"]["system_prompt_joint"]
    assert parse_sim_auto_config(block, _top_level()).system_prompt_joint is None
    block["prompt"]["system_prompt_joint"] = "av_lidar_only"
    with pytest.raises(ValueError, match="system_prompt_joint"):
        parse_sim_auto_config(block, _top_level())


def _lidar_request(**overrides) -> dict:
    """An ``extra_params['lidar']`` block with a control and a measured condition."""
    clip = torch.zeros(3, 1, 8, 8)
    condition = io.BytesIO()
    torch.save(clip, condition)
    return {
        "control": save_safetensors({"frames": clip}),
        "condition": condition.getvalue(),
        **overrides,
    }


@pytest.mark.cpu_only
def test_lidar_request_spec_refuses_more_than_one_condition_sweep_before_enqueue():
    pipeline = object.__new__(Cosmos3SimAutoPipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.transformer = SimpleNamespace(
        multiview_rig=SimpleNamespace(camera_ids={"front": 0}), lidar_proj_in=object()
    )
    specs = pipeline.extra_param_specs
    assert WSM_EXTRA_PARAM in specs and specs[LIDAR_EXTRA_PARAM].requires_tensor_output
    # The spec travels to the coordinator pickled.
    validator = pickle.loads(pickle.dumps(specs[LIDAR_EXTRA_PARAM].validator))
    assert validator is validate_sim_auto_lidar_extra_param
    validator(_lidar_request())
    validator(_lidar_request(num_conditional_sweeps=1))
    with pytest.raises(ValueError, match="num_conditional_sweeps must be 1 .* got 2"):
        validator(_lidar_request(num_conditional_sweeps=2))
    # The checks of the bidirectional pipeline still run first.
    with pytest.raises(ValueError, match="positive integer"):
        validator(_lidar_request(num_conditional_sweeps=0))
    # A checkpoint without the LiDAR stream declares no LiDAR request.
    pipeline.transformer.lidar_proj_in = None
    assert LIDAR_EXTRA_PARAM not in pipeline.extra_param_specs


@pytest.mark.cpu_only
def test_joint_prompts_use_the_joint_system_prompt(monkeypatch):
    from tensorrt_llm._torch.visual_gen.models.cosmos3 import pipeline_cosmos3_sim_auto

    seen = []
    monkeypatch.setattr(
        pipeline_cosmos3_sim_auto,
        "tokenize_per_view_prompts",
        lambda prompts, tokenizer: (seen.append(prompts) or [[1]], None),
    )
    pipeline = object.__new__(Cosmos3SimAutoPipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.transformer = SimpleNamespace(
        sim_auto=parse_sim_auto_config(_joint_block(), _top_level())
    )
    pipeline.tokenizer = None
    request = SimpleNamespace(
        views=[SimpleNamespace(caption=" a road ")],
        camera_keys=["camera_front_wide_120fov"],
        fps=30.0,
        num_frames=21,
        height=480,
        width=832,
        aspect_ratio="16,9",
    )
    prompts, _, uncond = pipeline.build_joint_prompts(request)
    assert prompts.system_prompt == SYSTEM_PROMPTS["av_joint_camera_lidar_transfer"]
    assert uncond == [] and seen == [prompts]
    camera_prompts, _, _ = pipeline.build_prompts(request)
    assert camera_prompts.system_prompt == SYSTEM_PROMPTS["av_multiview_transfer"]
    assert camera_prompts.cond == prompts.cond

    block = _joint_block()
    del block["prompt"]["system_prompt_joint"]
    pipeline.transformer = SimpleNamespace(sim_auto=parse_sim_auto_config(block, _top_level()))
    with pytest.raises(ValueError, match="system_prompt_joint"):
        pipeline.build_joint_prompts(request)


# ---------------------------------------------------------------------------
# Joint chunk schedule
# ---------------------------------------------------------------------------


def _reference_joint_chunks(vision_frames, lidar_frames, frames_per_chunk=3):
    """The reference's joint chunk boundaries: ``[(step, vision frames, lidar frames)]``."""
    chunk_seconds = frames_per_chunk * CAMERA_SECONDS
    vision = [math.ceil(f / frames_per_chunk - 1e-5) for f in range(vision_frames)]
    lidar = [math.ceil(s * LIDAR_SECONDS / chunk_seconds - 1e-5) for s in range(lidar_frames)]
    return [
        (
            step,
            [f for f, value in enumerate(vision) if value == step],
            [s for s, value in enumerate(lidar) if value == step],
        )
        for step in sorted(set(vision) | set(lidar))
    ]


def _chunk_table(chunks):
    return [
        (chunk.index, chunk.start, chunk.num_frames, chunk.lidar_start, chunk.lidar_num_sweeps)
        for chunk in chunks
    ]


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "frames,sweeps,expected",
    [
        # 21 video frames: 6 latent frames, 7 sweeps.
        (6, 7, [(0, 0, 1, 0, 1), (1, 1, 3, 1, 4), (2, 4, 2, 5, 2)]),
        # 93 video frames: 24 latent frames, 31 sweeps.
        (
            24,
            31,
            [(0, 0, 1, 0, 1)]
            + [(k, 1 + 3 * (k - 1), 3, 1 + 4 * (k - 1), 4) for k in range(1, 8)]
            + [(8, 22, 2, 29, 2)],
        ),
    ],
)
def test_joint_chunks(frames, sweeps, expected):
    chunks = joint_causal_chunks(
        frames,
        sweeps,
        3,
        camera_seconds_per_frame=CAMERA_SECONDS,
        lidar_seconds_per_frame=LIDAR_SECONDS,
    )
    assert _chunk_table(chunks) == expected
    assert [(c.start, c.num_frames) for c in chunks] == [
        (c.start, c.num_frames) for c in causal_chunks(frames, 3)
    ]


@pytest.mark.cpu_only
@pytest.mark.parametrize("video_frames", range(5, 302, 4))
def test_joint_chunks_equal_the_reference_boundaries(video_frames):
    frames = 1 + (video_frames - 1) // 4
    for sweeps in sorted({max(1, round(video_frames / 3)), max(1, round(video_frames / 3)) + 1}):
        reference = _reference_joint_chunks(frames, sweeps)
        aligned = all(vision and lidar for _, vision, lidar in reference)
        if not aligned:
            with pytest.raises(ValueError, match="do not align"):
                joint_causal_chunks(
                    frames,
                    sweeps,
                    3,
                    camera_seconds_per_frame=CAMERA_SECONDS,
                    lidar_seconds_per_frame=LIDAR_SECONDS,
                )
            continue
        chunks = joint_causal_chunks(
            frames,
            sweeps,
            3,
            camera_seconds_per_frame=CAMERA_SECONDS,
            lidar_seconds_per_frame=LIDAR_SECONDS,
        )
        assert [(c.index, list(c.frames), list(c.sweeps)) for c in chunks] == reference


@pytest.mark.cpu_only
def test_joint_chunks_refuse_misaligned_sensors():
    kwargs = dict(camera_seconds_per_frame=CAMERA_SECONDS, lidar_seconds_per_frame=LIDAR_SECONDS)
    with pytest.raises(ValueError, match="after the last camera chunk"):
        joint_causal_chunks(2, 9, 3, **kwargs)
    with pytest.raises(ValueError, match="holds no LiDAR sweep"):
        joint_causal_chunks(7, 5, 3, **kwargs)
    with pytest.raises(ValueError, match=">= 1 LiDAR sweep"):
        joint_causal_chunks(4, 0, 3, **kwargs)
    with pytest.raises(ValueError, match="periods"):
        joint_causal_chunks(4, 4, 3, camera_seconds_per_frame=0.0, lidar_seconds_per_frame=0.1)


# ---------------------------------------------------------------------------
# Rolling memory with LiDAR rows
# ---------------------------------------------------------------------------


@pytest.mark.cpu_only
class TestJointRollingCache:
    @staticmethod
    def _cache(lidar_tokens=2, sweeps_per_chunk=4):
        caption = torch.zeros(1, 5, 1, 4)
        return Cosmos3RollingKVCache(
            [(caption, caption.clone())],
            (2, 3),
            num_views=2,
            tokens_per_frame=3,
            frames_per_chunk=3,
            media_temporal_offset=15005,
            lidar_tokens_per_frame=lidar_tokens,
            lidar_sweeps_per_chunk=sweeps_per_chunk,
        )

    def test_slots_hold_the_lidar_rows_after_the_camera_rows(self):
        cache = self._cache()
        assert cache.has_lidar
        assert cache.sink_tokens == 2 * 2 * 3 + 2 * 2
        assert cache.rolling_tokens == 2 * 2 * 3 * 3 + 2 * 4 * 2
        cache.commit(Cosmos3RollingSegment(0, 1, 0, 1))
        assert cache.prefix()[0][0].shape[1] == 5 + 16
        ((k_slot, _),) = cache.destinations(Cosmos3RollingSegment(1, 3, 1, 4))
        assert k_slot.shape[1] == 52
        k_slot.fill_(7.0)
        cache.commit(Cosmos3RollingSegment(1, 3, 1, 4))
        assert cache.num_memory_tokens == 16 + 52
        k_prefix = cache.prefix()[0][0]
        assert k_prefix.shape[1] == 5 + 16 + 52 and torch.all(k_prefix[:, 21:] == 7.0)
        # A chunk with fewer sweeps fills the slot's leading rows; the prefix ends there.
        ((k_slot, _),) = cache.destinations(Cosmos3RollingSegment(4, 3, 5, 3))
        assert k_slot.shape[1] == 2 * (2 * 3 * 3 + 3 * 2)
        cache.commit(Cosmos3RollingSegment(4, 3, 5, 3))
        assert cache.prefix()[0][0].shape[1] == 5 + 16 + 48

    @pytest.mark.parametrize(
        "segments,match",
        [
            ([Cosmos3RollingSegment(0, 1)], "conditioning frame 0 and sweep 0"),
            ([Cosmos3RollingSegment(0, 1, 0, 2)], "conditioning frame 0 and sweep 0"),
            (
                [Cosmos3RollingSegment(0, 1, 0, 1), Cosmos3RollingSegment(1, 3, 1, 0)],
                "1 to 4 LiDAR sweeps",
            ),
            (
                [Cosmos3RollingSegment(0, 1, 0, 1), Cosmos3RollingSegment(1, 3, 1, 5)],
                "1 to 4 LiDAR sweeps",
            ),
            (
                [Cosmos3RollingSegment(0, 1, 0, 1), Cosmos3RollingSegment(1, 3, 2, 4)],
                "does not follow",
            ),
        ],
    )
    def test_out_of_order_or_oversized_sweeps_raise(self, segments, match):
        cache = self._cache()
        with pytest.raises(ValueError, match=match):
            for segment in segments:
                cache.commit(segment)

    def test_lidar_rows_need_a_lidar_stream(self):
        with pytest.raises(ValueError, match="needs both"):
            self._cache(lidar_tokens=2, sweeps_per_chunk=0)
        cache = self._cache(lidar_tokens=0, sweeps_per_chunk=0)
        cache.commit(Cosmos3RollingSegment(0, 1))
        with pytest.raises(ValueError, match="no LiDAR stream"):
            cache.commit(Cosmos3RollingSegment(1, 3, 1, 4))


# ---------------------------------------------------------------------------
# Rolling attention plan vs the reference visibility
# ---------------------------------------------------------------------------

CONTROL, TARGET, CAPTION = 0, 1, 2
LIDAR_TOKENS = 3


def _joint_tags(chunk, views, patches, lidar_tokens=LIDAR_TOKENS):
    """``[N, 4]`` (item, view, frame or sweep, step) of a chunk's generation tokens; the LiDAR's
    view is ``views``."""
    rows = [
        (item, view, chunk.start + frame, chunk.index)
        for item in (CONTROL, TARGET)
        for view in range(views)
        for frame in range(chunk.num_frames)
        for _ in range(patches)
    ]
    rows += [
        (item, views, sweep, chunk.index)
        for item in (CONTROL, TARGET)
        for sweep in chunk.sweeps
        for _ in range(lidar_tokens)
    ]
    return torch.tensor(rows, dtype=torch.float64)


def _caption_tags(caption_lens):
    rows = [(CAPTION, v, -1, -1) for v, n in enumerate(caption_lens) for _ in range(n)]
    return torch.tensor(rows, dtype=torch.float64)


def _time(view, index, views):
    period = LIDAR_SECONDS if view == views else CAMERA_SECONDS
    return torch.tensor(float(index), dtype=torch.float32) * period


def _role(tag, views, step, noisy, lidar_condition):
    item, view, index, token_step = tag
    if item != TARGET:
        return item
    if (view < views and index == 0) or (view == views and index == 0 and lidar_condition):
        return "condition"
    return "current" if noisy and token_step == step else "clean"


def _reads(query, key, *, views, step, noisy, lidar_condition, lidar_attends_captions=True):
    """The visibility of the module docstring for one (query, key) pair of chunk ``step``."""
    q_role = _role(query, views, step, noisy, lidar_condition)
    k_role = _role(key, views, step, noisy, lidar_condition)
    q_view, q_index = query[1], query[2]
    k_view, k_index, k_step = key[1], key[2], key[3]
    if k_role == CAPTION:
        if q_view == views:
            return lidar_attends_captions
        return k_view == q_view
    if q_role == CONTROL:
        allowed = (k_role == CONTROL and k_step <= step) or (
            k_role in ("condition", "clean") and k_step < step
        )
    elif q_role == "condition":
        allowed = k_role == CONTROL or (k_view == q_view and k_index == q_index)
    elif q_role == "current":
        allowed = k_role in ("current", CONTROL) or (
            (k_role == "clean" and k_step < step) or (k_role == "condition" and k_step <= step)
        )
    else:
        allowed = k_role in ("condition", CONTROL) or (k_role == "clean" and k_step <= step)
    if not allowed:
        return False
    if k_view == q_view:
        return True
    if CONTROL in (q_role, k_role):
        return False
    gap = _time(q_view, q_index, views) - _time(k_view, k_index, views)
    return bool(
        torch.tensor(-CROSS_VIEW_WINDOW_EPS, dtype=torch.float32)
        <= gap
        <= torch.tensor(0.4 + CROSS_VIEW_WINDOW_EPS, dtype=torch.float32)
    )


def _joint_layouts():
    """``(views, caption_lens, chunks, chunk index)`` of every chunk position of two rollouts."""
    for views, caption_lens in ((1, (5,)), (2, (6, 4))):
        for frames, sweeps in ((6, 7), (11, 14)):
            chunks = joint_causal_chunks(
                frames,
                sweeps,
                3,
                camera_seconds_per_frame=CAMERA_SECONDS,
                lidar_seconds_per_frame=LIDAR_SECONDS,
            )
            for index in range(len(chunks)):
                yield views, caption_lens, chunks, index


def _segment(chunk):
    return Cosmos3RollingSegment(
        chunk.start, chunk.num_frames, chunk.lidar_start, chunk.lidar_num_sweeps
    )


def _memory_tags(views, caption_lens, chunks, index, patches):
    """Commit chunks ``0..index-1`` into a one-layer cache whose keys are token tags."""
    caption_tags = _caption_tags(caption_lens)[None, :, None, :]
    cache = Cosmos3RollingKVCache(
        [(caption_tags, caption_tags.clone())],
        caption_lens,
        num_views=views,
        tokens_per_frame=patches,
        frames_per_chunk=3,
        media_temporal_offset=0,
        lidar_tokens_per_frame=LIDAR_TOKENS,
        lidar_sweeps_per_chunk=4,
    )
    for chunk in chunks[:index]:
        ((k_slot, v_slot),) = cache.destinations(_segment(chunk))
        tags = _joint_tags(chunk, views, patches)[None, :, None, :]
        k_slot.copy_(tags)
        v_slot.copy_(tags)
        cache.commit(_segment(chunk))
    ((k_prefix, _),) = cache.prefix()
    return cache, k_prefix[0, :, 0]


def _plan(cache, chunk, views, patches, lidar_condition, attends_captions=True):
    slot = Cosmos3LidarAttentionSlot(
        frames=chunk.lidar_num_sweeps,
        tokens_per_frame=LIDAR_TOKENS,
        seconds_per_frame=LIDAR_SECONDS,
        num_control_items=1,
        attends_captions=attends_captions,
    )
    return build_rolling_attention_plan(
        num_views=views,
        tokens_per_frame=patches,
        caption_lens=cache.caption_lens,
        chunk=_segment(chunk),
        memory=cache.memory,
        seconds_per_frame=CAMERA_SECONDS,
        cross_view_window_bounds=WINDOW,
        cross_view=chunk.start > 0,
        device=torch.device("cpu"),
        lidar=slot,
        lidar_cross_view=not (lidar_condition and chunk.lidar_start == 0),
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize("lidar_condition", [False, True], ids=["generated", "condition"])
@pytest.mark.parametrize(
    "layout",
    list(_joint_layouts()),
    ids=lambda layout: f"v{layout[0]}-T{layout[2][-1].stop}-k{layout[3]}",
)
def test_joint_rolling_plan_through_the_cache_equals_the_reference_visibility(
    layout, lidar_condition
):
    views, caption_lens, chunks, index = layout
    patches = 2
    chunk = chunks[index]
    cache, prefix_tags = _memory_tags(views, caption_lens, chunks, index, patches)
    current = _joint_tags(chunk, views, patches)
    key_tags = torch.cat([prefix_tags, current])
    plan = _plan(cache, chunk, views, patches, lidar_condition)
    assert plan.num_prefix_tokens == prefix_tags.shape[0]
    assert plan.num_gen_tokens == current.shape[0]
    read = [set() for _ in range(current.shape[0])]
    for group in plan.groups:
        for queries, keys in zip(group.query_index.tolist(), group.key_index.tolist()):
            for query in queries:
                before = len(read[query])
                read[query].update(keys)
                assert len(read[query]) == before + len(keys), "a key is read twice"
    # The denoising forwards and the clean forward of a chunk read the same keys.
    passes = [False] if index == 0 and lidar_condition else [True, False]
    for noisy in passes:
        for query, keys in enumerate(read):
            q = tuple(current[query].tolist())
            expected = {
                key
                for key in range(key_tags.shape[0])
                if _reads(
                    q,
                    tuple(key_tags[key].tolist()),
                    views=views,
                    step=chunk.index,
                    noisy=noisy,
                    lidar_condition=lidar_condition,
                )
            }
            assert keys == expected, f"query {q} noisy={noisy}"


@pytest.mark.cpu_only
def test_lidar_reads_no_caption_unless_it_attends_captions():
    views, caption_lens, patches = 2, (6, 4), 2
    chunks = joint_causal_chunks(
        6, 7, 3, camera_seconds_per_frame=CAMERA_SECONDS, lidar_seconds_per_frame=LIDAR_SECONDS
    )
    cache, prefix_tags = _memory_tags(views, caption_lens, chunks, 2, patches)
    current = _joint_tags(chunks[2], views, patches)
    plan = _plan(cache, chunks[2], views, patches, False, attends_captions=False)
    key_tags = torch.cat([prefix_tags, current])
    for group in plan.groups:
        for queries, keys in zip(group.query_index.tolist(), group.key_index.tolist()):
            lidar_query = any(current[q, 1] == views for q in queries)
            caption_keys = any(key_tags[k, 0] == CAPTION for k in keys)
            assert not (lidar_query and caption_keys)


@pytest.mark.cpu_only
def test_joint_rolling_attention_equals_dense_masked_attention():
    views, caption_lens, patches, heads, kv_heads, dim = 2, (3, 4), 2, 4, 2, 8
    chunks = joint_causal_chunks(
        11, 14, 3, camera_seconds_per_frame=CAMERA_SECONDS, lidar_seconds_per_frame=LIDAR_SECONDS
    )
    index = 3
    cache, prefix_tags = _memory_tags(views, caption_lens, chunks, index, patches)
    plan = _plan(cache, chunks[index], views, patches, False)
    generator = torch.Generator().manual_seed(0)
    n_prefix, n_gen = plan.num_prefix_tokens, plan.num_gen_tokens
    q = torch.randn(1, n_gen, heads, dim, generator=generator)
    k = torch.randn(1, n_gen, kv_heads, dim, generator=generator)
    v = torch.randn(1, n_gen, kv_heads, dim, generator=generator)
    k_prefix = torch.randn(1, n_prefix, kv_heads, dim, generator=generator)
    v_prefix = torch.randn(1, n_prefix, kv_heads, dim, generator=generator)
    out = multiview_attention(q, k, v, k_prefix, v_prefix, plan, attention_with_lse)

    query_tags = _joint_tags(chunks[index], views, patches)
    key_tags = torch.cat([prefix_tags, query_tags])
    mask = torch.tensor(
        [
            [
                _reads(
                    tuple(qt.tolist()),
                    tuple(kt.tolist()),
                    views=views,
                    step=index,
                    noisy=True,
                    lidar_condition=False,
                )
                for kt in key_tags
            ]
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
def test_plan_refuses_a_lidar_slot_that_does_not_match_the_chunk():
    kwargs = dict(
        num_views=1,
        tokens_per_frame=2,
        caption_lens=(5,),
        memory=[],
        seconds_per_frame=CAMERA_SECONDS,
        cross_view_window_bounds=WINDOW,
        cross_view=False,
        device=torch.device("cpu"),
    )
    slot = Cosmos3LidarAttentionSlot(frames=2, tokens_per_frame=3, seconds_per_frame=LIDAR_SECONDS)
    with pytest.raises(ValueError, match="must hold the chunk's 1 sweeps"):
        build_rolling_attention_plan(chunk=Cosmos3RollingSegment(0, 1, 0, 1), lidar=slot, **kwargs)
    with pytest.raises(ValueError, match="no LiDAR slot"):
        build_rolling_attention_plan(chunk=Cosmos3RollingSegment(0, 1, 0, 1), **kwargs)


# ---------------------------------------------------------------------------
# Transformer rollout inputs
# ---------------------------------------------------------------------------


@pytest.mark.cpu_only
def test_rolling_forward_lidar_positions_are_the_absolute_sweeps_on_the_camera_clock(
    monkeypatch,
):
    num_views, Hp, Wp, offset = 2, 2, 3, 15009
    stream = Cosmos3LidarStreamConfig(
        fps=10.0,
        temporal_compression_factor=1,
        latent_channels=4,
        latent_height=2,
        latent_width=3,
        patch_hw=(1, 1),
    )
    monkeypatch.setattr(
        transformer_cosmos3,
        "_vision_rope_freqs",
        lambda rotary, positions, device, dtype: positions,
    )
    owner = SimpleNamespace(
        multiview_attention=SimpleNamespace(
            cross_view_window_bounds=WINDOW, lidar_attends_captions=True
        ),
        base_fps=30.0,
        temporal_compression_factor=4,
        enable_fps_modulation=True,
        language_model=SimpleNamespace(rotary_emb=None),
        require_lidar_stream=lambda: stream,
    )
    caption = torch.zeros(1, 5, 1, 4)
    cache = Cosmos3RollingKVCache(
        [(caption, caption.clone())],
        (2, 3),
        num_views=num_views,
        tokens_per_frame=Hp * Wp,
        frames_per_chunk=3,
        media_temporal_offset=offset,
        lidar_tokens_per_frame=stream.tokens_per_frame,
        lidar_sweeps_per_chunk=4,
    )
    chunks = joint_causal_chunks(
        6, 7, 3, camera_seconds_per_frame=CAMERA_SECONDS, lidar_seconds_per_frame=LIDAR_SECONDS
    )
    for chunk in chunks:
        segment = _segment(chunk)
        write = chunk.index < len(chunks) - 1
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
        camera, _ = compute_mrope_position_ids_vision(
            num_views * chunk.num_frames,
            Hp,
            Wp,
            temporal_offset=offset,
            fps=30.0,
            base_fps=30.0,
            temporal_compression_factor=4,
            enable_fps_modulation=True,
            start_frame_offset=chunk.start,
            temporal_position_period=chunk.num_frames,
        )
        lidar = inputs.freqs_gen[:, 2 * camera.shape[1] :]
        assert torch.equal(inputs.freqs_gen[:, : 2 * camera.shape[1]], torch.cat([camera] * 2, 1))
        assert lidar.shape[1] == 2 * chunk.lidar_num_sweeps * 6
        # Sweep s sits at the vision start + 0.75 s (10 Hz sweeps on the 7.5 Hz latent clock).
        sweeps = torch.tensor(list(chunk.sweeps), dtype=torch.float32)
        expected_t = (offset + 0.75 * sweeps).repeat_interleave(6).repeat(2)
        assert torch.equal(lidar[0], expected_t)
        rows = torch.arange(2).repeat_interleave(3).repeat(2 * chunk.lidar_num_sweeps)
        cols = torch.arange(3).repeat(2 * 2 * chunk.lidar_num_sweeps)
        assert torch.equal(lidar[1], rows.to(lidar.dtype)) and torch.equal(
            lidar[2], cols.to(lidar.dtype)
        )
        assert inputs.plan.lidar.frames == chunk.lidar_num_sweeps
        if write:
            cache.commit(segment)


# ---------------------------------------------------------------------------
# Joint rollout schedule and sampler state
# ---------------------------------------------------------------------------

_LIDAR_C, _LIDAR_H, _LIDAR_W = 3, 2, 2


class _JointRecordingTransformer:
    """Records every forward of a joint ``_rollout``; predicts the velocity ``0.5 * x``."""

    temporal_compression_factor = 4

    def __init__(self, config):
        self.sim_auto = config
        self.calls = []
        self.commits = []
        self.begin_kwargs = None

    def _pad_to_patch_size(self, H, W):
        return H, W, H, W

    def require_lidar_stream(self):
        return SimpleNamespace(seconds_per_frame=LIDAR_SECONDS, fps=10.0)

    def begin_rolling(self, text_ids, text_mask, **kwargs):
        self.begin_kwargs = kwargs
        commits = self.commits
        return SimpleNamespace(commit=lambda segment: commits.append(segment))

    def rolling_forward_inputs(self, cache, segment, *, write_memory, lidar_condition, **kwargs):
        assert lidar_condition == self.lidar_condition
        return Cosmos3RollingForward(
            chunk=segment,
            prefix_kv=(),
            plan=None,
            freqs_gen=(None, None),
            kv_destinations=((None, None),) if write_memory else None,
        )

    def __call__(
        self,
        *,
        hidden_states,
        raw_timestep,
        noisy_frame_mask,
        control_latents,
        rolling,
        lidar_latents,
        lidar_num_condition_sweeps,
        **kw,
    ):
        assert control_latents.shape[2] == hidden_states.shape[2]
        assert lidar_latents.shape[:2] == (2, 1)
        assert lidar_latents.shape[3] == rolling.chunk.lidar_sweeps
        self.calls.append(
            (
                (rolling.chunk.start, rolling.chunk.lidar_start, rolling.chunk.lidar_sweeps),
                round(float(raw_timestep), 3),
                noisy_frame_mask is None,
                lidar_num_condition_sweeps,
                rolling.kv_destinations is not None,
            )
        )
        return SimpleNamespace(video=0.5 * hidden_states, lidar=0.5 * lidar_latents[-1])


def _joint_pipeline(lidar_condition):
    config = parse_sim_auto_config(_joint_block(), _top_level())
    transformer = _JointRecordingTransformer(config)
    transformer.lidar_condition = lidar_condition
    pipeline = object.__new__(Cosmos3SimAutoPipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.pipeline_config = SimpleNamespace(torch_dtype=torch.float32)
    pipeline._device = torch.device("cpu")
    pipeline.offloader = SimpleNamespace(context_if_requested=None)
    pipeline.transformer = transformer
    return pipeline, transformer, config


def _reference_rollout(config, seed, camera, lidar, num_views, frames, sweeps, condition):
    """The reference joint sampler (velocity ``0.5 * x``): per chunk one flat float32 state of
    the generated camera frames, then the generated sweeps, from ``seed + chunk``; step ``i``
    re-noised from ``seed + chunk * 1_000_003 + (i + 1) * 9_176``."""
    sigmas = torch.tensor(config.sigmas, dtype=torch.float32)
    camera = camera.clone().view(1, camera.shape[1], num_views, frames, *camera.shape[3:])
    lidar = lidar.clone()
    for step, vision, lidar_frames in _reference_joint_chunks(frames, sweeps):
        vision = [f for f in vision if f > 0]
        lidar_frames = [s for s in lidar_frames if s >= condition]
        camera_shape = (1, camera.shape[1], num_views, len(vision), *camera.shape[4:])
        lidar_shape = (1, lidar.shape[1], len(lidar_frames), *lidar.shape[3:])
        sizes = (math.prod(camera_shape), math.prod(lidar_shape))
        if sum(sizes) == 0:
            continue
        generator = torch.Generator().manual_seed(seed + step)
        x = torch.randn((1, sum(sizes)), dtype=torch.float32, generator=generator)
        for i in range(len(config.sigmas) - 1):
            x0 = x - sigmas[i] * (0.5 * x)
            if config.sigmas[i + 1] == 0.0:
                x = x0
                continue
            noise_seed = seed + step * 1_000_003 + (i + 1) * 9_176
            eps = torch.empty_like(x0).normal_(generator=torch.Generator().manual_seed(noise_seed))
            x = (1.0 - sigmas[i + 1]) * x0 + sigmas[i + 1] * eps
        if vision:
            camera[:, :, :, vision] = x[:, : sizes[0]].view(camera_shape)
        if lidar_frames:
            lidar[:, :, lidar_frames] = x[:, sizes[0] :].view(lidar_shape)
    return camera.view(1, camera.shape[1], num_views * frames, *camera.shape[4:]), lidar


@pytest.mark.cpu_only
@pytest.mark.parametrize("lidar_condition", [False, True], ids=["generated", "condition"])
def test_joint_rollout_schedule_and_flat_sampler_state(lidar_condition):
    pipeline, transformer, config = _joint_pipeline(lidar_condition)
    num_views, frames, sweeps, seed = 2, 6, 7, 5
    generator = torch.Generator().manual_seed(1)
    target = torch.randn(1, 4, num_views * frames, 2, 2, generator=generator)
    lidar_target = torch.zeros(1, _LIDAR_C, sweeps, _LIDAR_H, _LIDAR_W)
    condition = int(lidar_condition)
    lidar_target[:, :, :condition] = torch.randn(1, _LIDAR_C, condition, _LIDAR_H, _LIDAR_W)
    # A target value past the condition is never read: the rollout starts from zeros.
    lidar_target[:, :, condition:] = 99.0
    lidar = SimAutoLidarItems(
        control=torch.randn(1, _LIDAR_C, sweeps, _LIDAR_H, _LIDAR_W, generator=generator),
        target=lidar_target,
        num_condition_sweeps=condition,
    )
    latent, lidar_latent = pipeline._rollout(
        SimpleNamespace(seed=seed, fps=30.0),
        torch.zeros_like(target),
        target,
        MultiviewTextInputs(torch.ones(2, 3), torch.ones(2, 3), (3, 3)),
        view_ids=torch.tensor([0, 1]),
        num_views=num_views,
        frames_per_view=frames,
        latent_hw=(2, 2),
        lidar=lidar,
    )
    assert transformer.begin_kwargs["lidar_sweeps_per_chunk"] == 4
    # (chunk (frame, sweep, sweeps), raw timestep, camera noisy, clean LiDAR sweeps, writes).
    timesteps = (1000.0, 937.5, 833.333, 625.0)
    expected = []
    if not lidar_condition:
        # The first chunk's sweep is generated next to the clean initial frames.
        expected += [((0, 0, 1), t, False, 0, False) for t in timesteps]
    expected += [((0, 0, 1), 0.0, False, 1, True)]
    expected += [((1, 1, 4), t, True, 0, False) for t in timesteps]
    expected += [((1, 1, 4), 0.0, False, 4, True)]
    expected += [((4, 5, 2), t, True, 0, False) for t in timesteps]
    assert transformer.calls == expected
    assert transformer.commits == [
        Cosmos3RollingSegment(0, 1, 0, 1),
        Cosmos3RollingSegment(1, 3, 1, 4),
    ]
    reference_latent, reference_lidar = _reference_rollout(
        config,
        seed,
        target,
        torch.where(torch.arange(sweeps).view(1, 1, -1, 1, 1) < condition, lidar_target, 0.0),
        num_views,
        frames,
        sweeps,
        condition,
    )
    assert torch.equal(latent, reference_latent)
    assert torch.equal(lidar_latent, reference_lidar)
    if lidar_condition:
        assert torch.equal(lidar_latent[:, :, :1], lidar_target[:, :, :1])

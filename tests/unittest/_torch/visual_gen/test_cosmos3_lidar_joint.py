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
"""Joint camera + LiDAR generation of Cosmos3-Nano-Transfer-Auto.

Covers (CPU) the LiDAR stream layout, token packing, rig row and timestep embedding, initial
noise and sampler state, mRoPE positions, the joint attention plan (against a dense mask built
independently from the reference multiview mask rule), the joint captions, the joint request
routing of the multiview pipeline, the LiDAR projections, the LiDAR VAE load and offload, the joint
velocity masking and guidance (stub transformer), the CFG and Ulysses parallelism of the joint
path with the ranks simulated in one process, the CUDA-graph key and runner of the joint
forward; and (GPU) the strict load of the LiDAR projections and the joint transformer forward
of a reduced random-weight model, eager and under the multiview CUDA-graph runner.
"""

import contextlib
import gc
import io
import json
import os
import re
import tarfile
import weakref
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from test_cosmos3_lidar_vae import (
    _random_metric_clip,
    _record_tf32_flags,
    _tf32_enabled,
    _tf32_flags,
)
from test_cosmos3_lidar_vae import _tiny_model as _tiny_lidar_vae
from test_cosmos3_multiview import (
    _model_config,
    _multiview_block,
    _multiview_state_dict,
    _reduced_multiview_config,
    _root_config,
)
from test_cosmos3_multiview_attention import (
    _attend_fp64,
    _dense_attention,
    _plan_mask,
    _random_qkv,
    _simulated_ulysses_attention,
)
from test_cosmos3_multiview_pipeline import (
    _MP4_HEADER,
    _CharTokenizer,
    _cuda_bf16_model,
    _StubQuantDispatcher,
)
from utils.llm_data import get_checkpoint

from tensorrt_llm._torch.visual_gen.cuda_graph_runner import (
    CUDAGraphRunner,
    CUDAGraphRunnerConfig,
    _TensorKeyName,
)
from tensorrt_llm._torch.visual_gen.mapping import VisualGenMapping
from tensorrt_llm._torch.visual_gen.models.cosmos3.defaults import COSMOS3_EXTRA_SPECS
from tensorrt_llm._torch.visual_gen.models.cosmos3.guardrails import GUARDRAILS_DISABLED_ENV
from tensorrt_llm._torch.visual_gen.models.cosmos3.lidar_inputs import (
    LIDAR_EXTRA_PARAM,
    WSM_EXTRA_PARAM,
    Cosmos3JointRequest,
    LidarRangeProjection,
    resolve_joint_lidar_request,
    validate_lidar_extra_param,
    validate_wsm_extra_param,
)
from tensorrt_llm._torch.visual_gen.models.cosmos3.lidar_joint import (
    JOINT_LIDAR_CONTROL_EMPHASIS,
    LIDAR_NOISE_DOMAIN_TAG,
    Cosmos3LidarStreamConfig,
    build_joint_lidar_prompts,
    embed_lidar_tokens,
    lidar_condition_mask,
    lidar_initial_noise,
    lidar_initial_state,
    lidar_item_seed,
    pack_lidar_latent,
    unpack_lidar_tokens,
)
from tensorrt_llm._torch.visual_gen.models.cosmos3.multiview import parse_multiview_attention_policy
from tensorrt_llm._torch.visual_gen.models.cosmos3.multiview_attention import (
    CROSS_VIEW_WINDOW_EPS,
    Cosmos3LidarAttentionSlot,
    build_multiview_attention_plan,
    cross_stream_frame_window,
    cross_view_frame_window,
    multiview_attention,
)
from tensorrt_llm._torch.visual_gen.models.cosmos3.multiview_cuda_graph import (
    Cosmos3MultiviewCUDAGraphRunner,
)
from tensorrt_llm._torch.visual_gen.models.cosmos3.multiview_inputs import (
    SYSTEM_PROMPT_AV_JOINT_CAMERA_LIDAR_TRANSFER,
    SYSTEM_PROMPT_AV_MULTIVIEW_TRANSFER,
    build_per_view_prompts,
    decorate_caption,
    multiview_initial_noise,
    multiview_latent_shape,
    rig_view_ids,
    tokenize_per_view_prompts,
)
from tensorrt_llm._torch.visual_gen.models.cosmos3.multiview_request import (
    MAX_CAPTION_TOKENS,
    Cosmos3MultiviewRequest,
)
from tensorrt_llm._torch.visual_gen.models.cosmos3.pipeline_cosmos3_multiview import (
    Cosmos3LidarDenoiseLayout,
    Cosmos3MultiviewPipeline,
    MultiviewTextInputs,
)
from tensorrt_llm._torch.visual_gen.models.cosmos3.transformer_cosmos3 import (
    COSMOS3_MULTIVIEW_UNUSED_CHECKPOINT_KEYS,
    Cosmos3VFMTransformer,
    TransformerOutput,
    compute_mrope_position_ids_lidar,
    compute_mrope_position_ids_vision,
)
from tensorrt_llm._torch.visual_gen.offloading import OffloadPipeline
from tensorrt_llm._torch.visual_gen.pipeline_registry import PipelineComponent
from tensorrt_llm._torch.visual_gen.utils import SequenceSharder
from tensorrt_llm.visual_gen.params import VisualGenParams, validate_visual_gen_params

pytestmark = [pytest.mark.cosmos3]

TRANSFER_AUTO_CHECKPOINT = "Cosmos3-Nano-Transfer-Auto"
FRONT, LEFT, RIGHT = (
    "camera_front_wide_120fov",
    "camera_cross_left_120fov",
    "camera_cross_right_120fov",
)

# The fields of the checkpoint's transformer/config.json "multiview" block that set the
# LiDAR stream layout.
MULTIVIEW_CONFIG = {
    "lidar": {
        "fps": 10.0,
        "temporal_compression_factor": 1,
        "latent_channels": 128,
        "spatial_compression": [16, 16],
        "range_projection": {"native_height": 128, "model_width": 1808},
    },
    "lidar_latent_patch_size_hw": [1, 1],
}
# transformer/config.json "base_fps" and the camera VAE's temporal compression, which defines
# the mRoPE time unit of the camera latent frames.
BASE_FPS = 30.0
CAMERA_TEMPORAL_COMPRESSION = 4
CAMERA_SECONDS_PER_FRAME = CAMERA_TEMPORAL_COMPRESSION / BASE_FPS
WINDOW = (-0.4, 0.0)


def _stream(**lidar_overrides):
    config = json.loads(json.dumps(MULTIVIEW_CONFIG))
    config["lidar"].update(lidar_overrides)
    return Cosmos3LidarStreamConfig.from_multiview_config(config)


# ---------------------------------------------------------------------------
# Stream layout
# ---------------------------------------------------------------------------


@pytest.mark.cpu_only
def test_stream_layout_of_the_checkpoint_config():
    stream = _stream()
    assert (stream.latent_channels, stream.latent_height, stream.latent_width) == (128, 8, 113)
    assert stream.patch_hw == (1, 1)
    assert stream.tokens_per_frame == 8 * 113
    assert stream.temporal_compression_factor == 1
    # One latent sweep per raw sweep at 10 Hz.
    assert stream.seconds_per_frame == 1 / 10.0


def test_stream_layout_of_the_real_checkpoint():
    root = get_checkpoint(TRANSFER_AUTO_CHECKPOINT)
    with open(os.path.join(root, "transformer", "config.json")) as f:
        config = json.load(f)
    stream = Cosmos3LidarStreamConfig.from_multiview_config(config["multiview"])
    assert stream == _stream()
    assert config["base_fps"] == BASE_FPS and config["enable_fps_modulation"] is True
    rig = config["multiview"]["rig_view_embedding"]
    assert rig["lidar_id"] == rig["num_embeddings"] - 1


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "change, match",
    [
        (lambda c: c.pop("lidar"), "absent"),
        (lambda c: c["lidar"].update(fps=0), "lidar.fps must be positive"),
        (lambda c: c["lidar"].update(fps=True), "lidar.fps must be positive"),
        (lambda c: c["lidar"].update(fps=float("inf")), "finite"),
        (lambda c: c["lidar"].update(temporal_compression_factor=0), "temporal_compression"),
        (lambda c: c["lidar"].update(temporal_compression_factor=1.5), "temporal_compression"),
        (lambda c: c["lidar"].update(latent_channels=None), "latent_channels"),
        (lambda c: c["lidar"].update(spatial_compression=[16]), "spatial_compression"),
        (lambda c: c["lidar"].pop("range_projection"), "range_projection"),
        (
            lambda c: c["lidar"]["range_projection"].update(native_height=120),
            "not divisible",
        ),
        (lambda c: c.update(lidar_latent_patch_size_hw=[2, 2]), "one latent cell"),
        (lambda c: c.pop("lidar_latent_patch_size_hw"), "lidar_latent_patch_size_hw"),
    ],
)
def test_stream_layout_rejections(change, match):
    config = json.loads(json.dumps(MULTIVIEW_CONFIG))
    change(config)
    with pytest.raises(ValueError, match=match):
        Cosmos3LidarStreamConfig.from_multiview_config(config)


@pytest.mark.cpu_only
def test_attention_slot_of_the_stream():
    slot = _stream().attention_slot(20)
    assert slot == Cosmos3LidarAttentionSlot(
        frames=20, tokens_per_frame=904, seconds_per_frame=0.1, num_control_items=1
    )
    assert slot.attends_captions and slot.num_items == 2 and slot.item_len == 20 * 904


# ---------------------------------------------------------------------------
# Tokens
# ---------------------------------------------------------------------------


@pytest.mark.cpu_only
def test_pack_is_sweep_major_then_row_major():
    batch, channels, sweeps, rows, cols = 2, 3, 4, 2, 5
    latent = torch.randn(batch, channels, sweeps, rows, cols)
    tokens = pack_lidar_latent(latent)
    assert tokens.shape == (batch, sweeps * rows * cols, channels)
    for s in range(sweeps):
        for r in range(rows):
            for c in range(cols):
                index = (s * rows + r) * cols + c
                assert torch.equal(tokens[:, index], latent[:, :, s, r, c])
    assert torch.equal(unpack_lidar_tokens(tokens, latent.shape), latent)


@pytest.mark.cpu_only
def test_pack_rejections():
    with pytest.raises(ValueError, match="B, C, S, h, w"):
        pack_lidar_latent(torch.zeros(3, 4, 2, 2))
    with pytest.raises(ValueError, match="do not form"):
        unpack_lidar_tokens(torch.zeros(1, 7, 3), (1, 3, 2, 2, 2))


def _rig_table(rows=12, hidden=8, dtype=torch.bfloat16, seed=0):
    table = torch.nn.Embedding(rows, hidden)
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        table.weight.copy_(torch.randn(rows, hidden, generator=gen))
    return table.to(dtype).requires_grad_(False)


@pytest.mark.cpu_only
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_lidar_tokens_get_the_last_rig_row(dtype):
    table = _rig_table(dtype=dtype)
    gen = torch.Generator().manual_seed(1)
    sweeps, per_sweep, hidden = 3, 4, 8
    tokens = torch.randn(1, sweeps * per_sweep, hidden, generator=gen).to(dtype)
    original = tokens.clone()
    out = embed_lidar_tokens(tokens, table, 11, tokens_per_frame=per_sweep)
    assert torch.equal(tokens, original)  # the input is not modified
    assert out.dtype == dtype
    assert torch.equal(out, original + table.weight[-1])


@pytest.mark.cpu_only
def test_lidar_embedding_rejections():
    table = _rig_table()
    tokens = torch.zeros(1, 6, 8, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="last of 12 rows"):
        embed_lidar_tokens(tokens, table, 10, tokens_per_frame=3)
    with pytest.raises(ValueError, match="whole sweeps"):
        embed_lidar_tokens(tokens, table, 11, tokens_per_frame=4)
    with pytest.raises(ValueError, match="B, N, D"):
        embed_lidar_tokens(tokens[0], table, 11, tokens_per_frame=3)


# ---------------------------------------------------------------------------
# Initial noise and sampler state
# ---------------------------------------------------------------------------


def _reference_seed(seed, item):
    return int(np.random.SeedSequence([seed, 0x4C494441, item]).generate_state(1)[0])


@pytest.mark.cpu_only
@pytest.mark.parametrize("seed", [0, 1, 1234567, 2**32 - 1])
def test_item_seed_is_the_seed_sequence_of_seed_tag_and_item(seed):
    assert LIDAR_NOISE_DOMAIN_TAG == 0x4C494441
    for item in (0, 1, 2):
        assert lidar_item_seed(seed, item) == _reference_seed(seed, item)


@pytest.mark.cpu_only
def test_item_seeds_of_seed_zero():
    # The reference recorded these noise seeds for the LiDAR control and target at seed 0.
    assert (lidar_item_seed(0, 0), lidar_item_seed(0, 1)) == (1591684230, 2221053525)


@pytest.mark.cpu_only
def test_item_noise_is_one_random_state_draw():
    shape = (1, 4, 3, 2, 5)
    for item in (0, 1):
        noise = lidar_initial_noise(7, item, shape)
        expected = np.random.RandomState(_reference_seed(7, item)).standard_normal(shape)
        assert noise.dtype == torch.float32 and noise.device.type == "cpu"
        assert torch.equal(noise, torch.from_numpy(expected.astype(np.float32)))


@pytest.mark.cpu_only
def test_lidar_noise_streams_are_distinct_from_each_other_and_from_the_camera():
    shape = (1, 4, 3, 2, 5)
    control, target = lidar_initial_noise(0, 0, shape), lidar_initial_noise(0, 1, shape)
    camera = multiview_initial_noise(0, shape)
    assert not torch.equal(control, target)
    assert not torch.equal(control, camera) and not torch.equal(target, camera)


@pytest.mark.cpu_only
def test_condition_masks():
    assert torch.equal(lidar_condition_mask(4, 0, is_control=True), torch.ones(4, 1, 1))
    assert torch.equal(lidar_condition_mask(4, 2, is_control=True), torch.ones(4, 1, 1))
    assert torch.equal(lidar_condition_mask(4, 0, is_control=False), torch.zeros(4, 1, 1))
    target = lidar_condition_mask(4, 3, is_control=False)
    assert target.dtype == torch.float32
    assert target.flatten().tolist() == [1.0, 1.0, 1.0, 0.0]
    for bad in (4, 5, -1):
        with pytest.raises(ValueError, match="condition sweeps"):
            lidar_condition_mask(4, bad, is_control=False)


@pytest.mark.cpu_only
@pytest.mark.parametrize("prefix", [0, 2])
def test_lidar_initial_state_blends_each_item_with_its_own_noise(prefix):
    gen = torch.Generator().manual_seed(3)
    shape = (1, 4, 5, 2, 3)
    control_x0 = torch.randn(shape, generator=gen)
    target_x0 = torch.randn(shape, generator=gen)
    state = lidar_initial_state(11, [control_x0, target_x0], prefix)
    numel = control_x0.numel()
    assert state.shape == (2 * numel,)
    assert state.dtype == torch.float32
    # The control is clean on every sweep.
    assert torch.equal(state[:numel], control_x0.reshape(-1))
    # The target is clean on its prefix and noise elsewhere.
    target_state = state[numel:].view(shape)
    noise = lidar_initial_noise(11, 1, shape)
    assert torch.equal(target_state[:, :, :prefix], target_x0[:, :, :prefix])
    assert torch.equal(target_state[:, :, prefix:], noise[:, :, prefix:])


@pytest.mark.cpu_only
def test_lidar_initial_state_rejections():
    with pytest.raises(ValueError, match="at least one"):
        lidar_initial_state(0, [], 0)
    with pytest.raises(ValueError, match="float32"):
        lidar_initial_state(0, [torch.zeros(1, 2, 3, 2, 2, dtype=torch.bfloat16)], 0)
    with pytest.raises(ValueError, match="float32"):
        lidar_initial_state(0, [torch.zeros(2, 3, 2, 2)], 0)


@pytest.mark.cpu_only
def test_pipeline_initial_joint_state_is_the_camera_state_then_the_lidar_state():
    pipeline = object.__new__(Cosmos3MultiviewPipeline)
    gen = torch.Generator().manual_seed(5)
    camera_shape = (1, 4, 3, 2, 2)
    control_x0 = torch.randn(camera_shape, generator=gen)
    target_x0 = torch.randn(camera_shape, generator=gen)
    lidar_x0 = [torch.randn(1, 4, 5, 2, 3, generator=gen) for _ in range(2)]
    camera_items, camera_frames = [control_x0, target_x0], [None, [0]]
    state = pipeline.initial_joint_state(7, camera_items, camera_frames, lidar_x0, 2)
    # The camera part is exactly the camera-only initial state, the LiDAR part the LiDAR state.
    camera_state = pipeline.initial_state(7, camera_items, camera_frames)
    expected = torch.cat([camera_state, lidar_initial_state(7, lidar_x0, 2)])
    assert torch.equal(state.view(torch.int32), expected.view(torch.int32))


# ---------------------------------------------------------------------------
# mRoPE positions
# ---------------------------------------------------------------------------


def _reference_lidar_positions(num_sweeps, rows, cols, offset, fps, compression, base_fps, base):
    """mRoPE of one grid item with FPS modulation, reset spatial indices and no frame offset."""
    tokens_per_second = fps / compression
    base_tokens_per_second = base_fps / base
    sweep = torch.arange(num_sweeps, dtype=torch.float32)
    t = (sweep + 0) / tokens_per_second * base_tokens_per_second + offset
    t = t[:, None, None].expand(num_sweeps, rows, cols)
    h = torch.arange(rows)[None, :, None].expand(num_sweeps, rows, cols)
    w = torch.arange(cols)[None, None, :].expand(num_sweeps, rows, cols)
    return torch.stack([t.flatten(), h.flatten().float(), w.flatten().float()])


def _lidar_positions(stream, num_sweeps, offset, num_items=1):
    return compute_mrope_position_ids_lidar(
        num_sweeps,
        stream.latent_height,
        stream.latent_width,
        temporal_offset=offset,
        lidar_fps=stream.fps,
        base_fps=BASE_FPS,
        temporal_compression_factor=stream.temporal_compression_factor,
        base_temporal_compression_factor=CAMERA_TEMPORAL_COMPRESSION,
        enable_fps_modulation=True,
        num_items=num_items,
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize("offset", [0, 15501, 15501.5])
def test_lidar_positions_follow_the_reference_formula(offset):
    stream = _stream()
    ids = _lidar_positions(stream, 20, offset)
    assert ids.dtype == torch.float32 and ids.shape == (3, 20 * 904)
    expected = _reference_lidar_positions(20, 8, 113, offset, 10.0, 1, BASE_FPS, 4)
    assert torch.equal(ids, expected)
    # 10 Hz sweeps on the 7.5 Hz camera latent clock: 0.75 latent-frame units per sweep.
    sweeps = ids[0].view(20, 904)
    assert torch.equal(sweeps, sweeps[:, :1].expand(20, 904))
    torch.testing.assert_close(
        sweeps[:, 0], offset + 0.75 * torch.arange(20, dtype=torch.float32), rtol=0, atol=1e-3
    )
    assert sweeps[0, 0].item() == offset
    assert ids[1].view(20, 8, 113)[0, :, 0].tolist() == list(range(8))
    assert ids[2].view(20, 8, 113)[0, 0].tolist() == list(range(113))


@pytest.mark.cpu_only
def test_lidar_positions_scale_with_the_configured_clock():
    stream = _stream(fps=20.0)
    ids = _lidar_positions(stream, 4, 0)
    assert torch.equal(ids, _reference_lidar_positions(4, 8, 113, 0, 20.0, 1, BASE_FPS, 4))
    assert ids[0].view(4, 904)[:, 0].tolist() == [0.0, 0.375, 0.75, 1.125]


@pytest.mark.cpu_only
def test_lidar_items_share_positions_and_start_with_the_camera_items():
    stream = _stream()
    offset = 15501
    one = _lidar_positions(stream, 5, offset)
    both = _lidar_positions(stream, 5, offset, num_items=2)
    assert torch.equal(both, torch.cat([one, one], dim=1))
    camera, _ = compute_mrope_position_ids_vision(
        grid_t=3,
        grid_h=2,
        grid_w=2,
        temporal_offset=offset,
        fps=BASE_FPS,
        base_fps=BASE_FPS,
        temporal_compression_factor=CAMERA_TEMPORAL_COMPRESSION,
        enable_fps_modulation=True,
    )
    assert camera[0, 0].item() == one[0, 0].item() == offset
    with pytest.raises(ValueError, match="num_items"):
        _lidar_positions(stream, 5, offset, num_items=0)


@pytest.mark.cpu_only
def test_lidar_positions_without_fps_modulation_are_sweep_indexes():
    ids = compute_mrope_position_ids_lidar(
        3, 2, 2, 7, 10.0, BASE_FPS, 1, 4, enable_fps_modulation=False
    )
    assert ids[0].tolist() == [7] * 4 + [8] * 4 + [9] * 4


# ---------------------------------------------------------------------------
# Joint attention plan
# ---------------------------------------------------------------------------


def _joint_dense_mask(
    *,
    num_views,
    frames,
    patches,
    num_controls,
    caption_lens,
    lidar,
    control_attends_sensor=True,
    seconds_per_frame=CAMERA_SECONDS_PER_FRAME,
    bounds=WINDOW,
):
    """``[N_gen, N_captions + N_gen]`` bool from per-token fields and the pair rule.

    A camera token reads its own camera's caption, the LiDAR tokens read every caption (or
    none). A sensor query reads every sensor key of its own slot and the sensor keys of other
    slots whose capture-time offset (float32 frame starts, each stream on its own clock) is in
    the window; a sensor query reads its slot's control keys; a control query reads its slot's
    control keys, and its slot's sensor keys when ``control_attends_sensor``. The LiDAR slot is
    one more view past the cameras.
    """
    camera_times = torch.arange(frames, dtype=torch.float32) * seconds_per_frame
    lidar_times = torch.arange(lidar.frames, dtype=torch.float32) * lidar.seconds_per_frame
    slot, time, control, is_lidar = [], [], [], []
    for item in range(num_controls + 1):
        for view in range(num_views):
            for frame in range(frames):
                slot += [view] * patches
                time += [camera_times[frame]] * patches
                control += [item < num_controls] * patches
                is_lidar += [False] * patches
    for item in range(lidar.num_items):
        for sweep in range(lidar.frames):
            slot += [num_views] * lidar.tokens_per_frame
            time += [lidar_times[sweep]] * lidar.tokens_per_frame
            control += [item < lidar.num_control_items] * lidar.tokens_per_frame
            is_lidar += [True] * lidar.tokens_per_frame
    q_slot = torch.tensor(slot)
    q_time = torch.stack(time)
    q_control = torch.tensor(control)
    q_lidar = torch.tensor(is_lidar)

    caption_view = torch.cat(
        [torch.full((length,), v, dtype=torch.long) for v, length in enumerate(caption_lens)]
    )
    num_captions = caption_view.numel()
    k_slot = torch.cat([caption_view, q_slot])
    k_control = torch.cat([torch.zeros(num_captions, dtype=torch.bool), q_control])
    k_und = torch.cat(
        [torch.ones(num_captions, dtype=torch.bool), torch.zeros(q_slot.numel(), dtype=torch.bool)]
    )
    k_time = torch.cat([torch.zeros(num_captions), q_time])

    same_slot = q_slot[:, None] == k_slot[None, :]
    qc, kc, ku = q_control[:, None], k_control[None, :], k_und[None, :]
    offset = k_time[None, :] - q_time[:, None]
    lower = torch.tensor(bounds[0] - CROSS_VIEW_WINDOW_EPS, dtype=torch.float32)
    upper = torch.tensor(bounds[1] + CROSS_VIEW_WINDOW_EPS, dtype=torch.float32)
    in_window = (offset >= lower) & (offset <= upper)

    reads_caption = same_slot | (q_lidar[:, None] & lidar.attends_captions)
    gen_to_und = ku & reads_caption
    sensor_to_sensor = ~qc & ~kc & ~ku & (same_slot | in_window)
    sensor_to_control = ~qc & kc & same_slot
    control_to_control = qc & kc & same_slot
    control_to_sensor = control_attends_sensor & qc & ~kc & ~ku & same_slot
    return (
        gen_to_und | sensor_to_sensor | sensor_to_control | control_to_control | control_to_sensor
    )


def _joint_plan(device=torch.device("cpu"), max_keys_per_call=None, **layout):
    return build_multiview_attention_plan(
        num_views=layout["num_views"],
        frames_per_view=layout["frames"],
        tokens_per_frame=layout["patches"],
        num_control_items=layout["num_controls"],
        caption_lens=layout["caption_lens"],
        seconds_per_frame=layout.get("seconds_per_frame", CAMERA_SECONDS_PER_FRAME),
        cross_view_window_bounds=layout.get("bounds", WINDOW),
        control_attends_sensor=layout.get("control_attends_sensor", True),
        device=device,
        max_keys_per_call=max_keys_per_call,
        lidar=layout["lidar"],
    )


def _slot(frames, tokens=3, controls=1, attends_captions=True, seconds_per_frame=0.1):
    return Cosmos3LidarAttentionSlot(
        frames=frames,
        tokens_per_frame=tokens,
        seconds_per_frame=seconds_per_frame,
        num_control_items=controls,
        attends_captions=attends_captions,
    )


# Camera latent frames are 4/30 s apart, LiDAR sweeps 0.1 s: 6 camera frames span 0.67 s,
# 8 sweeps 0.7 s.
_JOINT_LAYOUTS = [
    dict(num_views=1, frames=6, patches=2, num_controls=1, caption_lens=(3,), lidar=_slot(8)),
    dict(num_views=3, frames=6, patches=2, num_controls=1, caption_lens=(3, 5, 4), lidar=_slot(8)),
    dict(
        num_views=3,
        frames=6,
        patches=2,
        num_controls=1,
        caption_lens=(3, 5, 4),
        lidar=_slot(8),
        control_attends_sensor=False,
    ),
    dict(
        num_views=2,
        frames=5,
        patches=1,
        num_controls=1,
        caption_lens=(2, 3),
        lidar=_slot(7, tokens=2, attends_captions=False),
    ),
    dict(
        num_views=2,
        frames=4,
        patches=2,
        num_controls=0,
        caption_lens=(1, 2),
        lidar=_slot(5, controls=0),
    ),
    dict(
        num_views=1,
        frames=16,
        patches=1,
        num_controls=1,
        caption_lens=(4,),
        lidar=_slot(20, tokens=2),
    ),
]
_LAYOUT_IDS = [
    "1cam",
    "3cam",
    "3cam-control-reads-controls",
    "lidar-no-captions",
    "no-controls",
    "1cam-61f",
]


@pytest.mark.cpu_only
@pytest.mark.parametrize("layout", _JOINT_LAYOUTS, ids=_LAYOUT_IDS)
def test_joint_key_sets_equal_the_dense_reference_mask(layout):
    plan = _joint_plan(**layout)
    expected = _joint_dense_mask(**layout)
    actual = _plan_mask(plan)  # also asserts the coverage invariants
    assert actual.shape == expected.shape
    assert torch.equal(actual, expected)


@pytest.mark.cpu_only
@pytest.mark.parametrize("layout", _JOINT_LAYOUTS, ids=_LAYOUT_IDS)
def test_joint_outputs_equal_dense_masked_attention(layout):
    plan = _joint_plan(**layout)
    q, k, v, kc, vc = (
        x.double() for x in _random_qkv(plan.num_gen_tokens, plan.num_caption_tokens, seed=7)
    )
    out = multiview_attention(q, k, v, kc, vc, plan, _attend_fp64)
    expected = _dense_attention(q, k, v, kc, vc, _joint_dense_mask(**layout))
    torch.testing.assert_close(out, expected, atol=1e-10, rtol=1e-10)


@pytest.mark.cpu_only
@pytest.mark.parametrize("layout", _JOINT_LAYOUTS[:2], ids=_LAYOUT_IDS[:2])
def test_splitting_joint_cross_view_calls_does_not_change_the_key_sets(layout):
    whole = _joint_plan(**layout)
    split = _joint_plan(max_keys_per_call=1, **layout)
    assert len(split.cross_view_groups) > len(whole.cross_view_groups)
    assert torch.equal(_plan_mask(split), _plan_mask(whole))


def _token_roles(plan):
    """Per generation token: (is_lidar, is_control)."""
    num_camera = plan.num_camera_tokens
    camera_item = num_camera // plan.num_items
    is_lidar = torch.zeros(plan.num_gen_tokens, dtype=torch.bool)
    is_lidar[num_camera:] = True
    is_control = torch.zeros(plan.num_gen_tokens, dtype=torch.bool)
    is_control[: (plan.num_items - 1) * camera_item] = True
    lidar = plan.lidar
    is_control[num_camera : num_camera + lidar.num_control_items * lidar.item_len] = True
    return is_lidar, is_control


@pytest.mark.cpu_only
@pytest.mark.parametrize("layout", _JOINT_LAYOUTS, ids=_LAYOUT_IDS)
def test_cross_view_pass_holds_target_tokens_only(layout):
    plan = _joint_plan(**layout)
    is_lidar, is_control = _token_roles(plan)
    for group in plan.cross_view_groups:
        queries = group.query_index.flatten()
        keys = group.key_index.flatten() - plan.num_caption_tokens
        assert bool((keys >= 0).all()), "no caption key in the cross-view pass"
        assert not bool(is_control[queries].any()) and not bool(is_control[keys].any())
        for row_queries, row_keys in zip(group.query_index, group.key_index):
            row_keys = row_keys - plan.num_caption_tokens
            # A LiDAR query keys cameras only; a camera query never keys its own camera.
            if bool(is_lidar[row_queries[0]]):
                assert not bool(is_lidar[row_keys].any())


@pytest.mark.cpu_only
def test_lidar_same_view_group_is_dense_over_control_target_and_every_caption():
    layout = _JOINT_LAYOUTS[1]
    plan = _joint_plan(**layout)
    lidar = plan.lidar
    lidar_tokens = torch.arange(plan.num_camera_tokens, plan.num_gen_tokens)
    group = plan.same_view_groups[-1]
    assert torch.equal(group.query_index[0], lidar_tokens)
    expected_keys = torch.cat(
        [torch.arange(plan.num_caption_tokens), lidar_tokens + plan.num_caption_tokens]
    )
    assert torch.equal(group.key_index[0], expected_keys)
    assert lidar.num_items * lidar.item_len == lidar_tokens.numel()
    assert len(plan.same_view_groups) == layout["num_views"] + 1


@pytest.mark.cpu_only
def test_camera_same_view_groups_are_those_of_the_camera_only_plan():
    layout = dict(_JOINT_LAYOUTS[1])
    joint = _joint_plan(**layout)
    layout["lidar"] = None
    camera_only = _joint_plan(**layout)
    assert camera_only.lidar is None
    assert camera_only.num_gen_tokens == joint.num_camera_tokens
    camera_groups = joint.same_view_groups[: len(camera_only.same_view_groups)]
    for ours, theirs in zip(camera_groups, camera_only.same_view_groups, strict=True):
        assert torch.equal(ours.query_index, theirs.query_index)
        assert torch.equal(ours.key_index, theirs.key_index)


def _window_mask(ranges, key_frames):
    """Per-query-frame ``[first, end)`` key ranges expanded to a ``[F_query, F_key]`` bool."""
    mask = torch.zeros(len(ranges), key_frames, dtype=torch.bool)
    for query_frame, (first, end) in enumerate(ranges):
        mask[query_frame, first:end] = True
    return mask


def _dense_window(query_times, key_times, bounds):
    """The window as a dense float32 offset comparison, for checking the ranges."""
    offsets = key_times[None, :] - query_times[:, None]
    lower, upper = torch.tensor(
        (bounds[0] - CROSS_VIEW_WINDOW_EPS, bounds[1] + CROSS_VIEW_WINDOW_EPS), dtype=torch.float32
    )
    return (offsets >= lower) & (offsets <= upper)


@pytest.mark.cpu_only
def test_window_boundary_at_exactly_0_4_seconds_across_the_two_clocks():
    bounds = WINDOW
    camera_to_lidar = _window_mask(
        cross_stream_frame_window(6, CAMERA_SECONDS_PER_FRAME, 8, 0.1, bounds), 8
    )
    lidar_to_camera = _window_mask(
        cross_stream_frame_window(8, 0.1, 6, CAMERA_SECONDS_PER_FRAME, bounds), 6
    )
    camera_times = torch.arange(6, dtype=torch.float32) * CAMERA_SECONDS_PER_FRAME
    lidar_times = torch.arange(8, dtype=torch.float32) * 0.1
    # Camera latent frame 3 (3 * 4/30 s) and LiDAR sweep 4 (4 * 0.1 s) are both captured at
    # 0.4 s, up to float32 rounding.
    for offset in (lidar_times[0] - camera_times[3], camera_times[0] - lidar_times[4]):
        assert abs(offset.item() + 0.4) < 1e-6
    assert bool(camera_to_lidar[3, 0]) and bool(lidar_to_camera[4, 0])
    assert bool(camera_to_lidar[3, 4]) and bool(lidar_to_camera[4, 3])
    # Past-only: a key captured after its query is out.
    assert not bool(camera_to_lidar[3, 5]) and not bool(lidar_to_camera[3, 3])
    # Older than 0.4 s is out: frame 4 (0.533 s) keys sweeps 2..5 (0.2..0.5 s).
    assert camera_to_lidar[4].nonzero().flatten().tolist() == [2, 3, 4, 5]
    assert lidar_to_camera[5].nonzero().flatten().tolist() == [1, 2, 3]
    # The ranges are exactly the dense float32 comparison on the two clocks.
    assert torch.equal(camera_to_lidar, _dense_window(camera_times, lidar_times, bounds))
    assert torch.equal(lidar_to_camera, _dense_window(lidar_times, camera_times, bounds))
    # On one clock the two-stream window is the camera window.
    assert cross_stream_frame_window(
        6, CAMERA_SECONDS_PER_FRAME, 6, CAMERA_SECONDS_PER_FRAME, bounds
    ) == cross_view_frame_window(6, CAMERA_SECONDS_PER_FRAME, bounds)


@pytest.mark.cpu_only
def test_two_clock_window_ranges_equal_the_dense_comparison_on_the_released_layout():
    # 16 camera latent frames (4/30 s) against 20 sweeps (0.1 s), both directions.
    camera_times = torch.arange(16, dtype=torch.float32) * CAMERA_SECONDS_PER_FRAME
    lidar_times = torch.arange(20, dtype=torch.float32) * 0.1
    for query, query_spf, query_times, key, key_spf, key_times in (
        (16, CAMERA_SECONDS_PER_FRAME, camera_times, 20, 0.1, lidar_times),
        (20, 0.1, lidar_times, 16, CAMERA_SECONDS_PER_FRAME, camera_times),
    ):
        ranges = cross_stream_frame_window(query, query_spf, key, key_spf, WINDOW)
        assert torch.equal(_window_mask(ranges, key), _dense_window(query_times, key_times, WINDOW))


@pytest.mark.cpu_only
def test_released_joint_layout_reads_the_lidar_sweeps_of_the_window():
    # 1 camera at 480p and 61 frames: 16 latent frames of 15 x 26 tokens, 20 sweeps of 904.
    stream = _stream()
    plan = build_multiview_attention_plan(
        num_views=1,
        frames_per_view=16,
        tokens_per_frame=390,
        num_control_items=1,
        caption_lens=(501,),
        seconds_per_frame=CAMERA_SECONDS_PER_FRAME,
        cross_view_window_bounds=WINDOW,
        control_attends_sensor=True,
        device=torch.device("cpu"),
        lidar=stream.attention_slot(20),
    )
    assert plan.num_camera_tokens == 2 * 16 * 390 and plan.num_gen_tokens == 48640
    camera_times = torch.arange(16, dtype=torch.float32) * CAMERA_SECONDS_PER_FRAME
    lidar_times = torch.arange(20, dtype=torch.float32) * 0.1
    lidar_start = plan.num_camera_tokens + plan.lidar.item_len  # first LiDAR target token
    camera_start = 16 * 390  # first camera target token
    seen = 0
    for group in plan.cross_view_groups:
        for queries, keys in zip(group.query_index, group.key_index):
            keys = keys - plan.num_caption_tokens
            first = int(queries[0])
            if first >= lidar_start:
                sweep = (first - lidar_start) // 904
                assert bool(((keys >= camera_start) & (keys < plan.num_camera_tokens)).all())
                key_frames = torch.unique((keys - camera_start) // 390)
                offsets = camera_times[key_frames] - lidar_times[sweep]
                all_offsets = camera_times - lidar_times[sweep]
            else:
                frame = (first - camera_start) // 390
                assert bool((keys >= lidar_start).all())
                key_frames = torch.unique((keys - lidar_start) // 904)
                offsets = lidar_times[key_frames] - camera_times[frame]
                all_offsets = lidar_times - camera_times[frame]
            assert bool((offsets >= -0.4 - 1e-4).all() and (offsets <= 1e-4).all())
            in_window = (all_offsets >= -0.4 - 1e-4) & (all_offsets <= 1e-4)
            assert int(in_window.sum()) == key_frames.numel()
            seen += queries.numel()
    # Every camera target frame and every LiDAR target sweep has a key in its window.
    assert seen == 16 * 390 + 20 * 904


@pytest.mark.cpu_only
def test_invalid_lidar_slot_raises():
    layout = dict(_JOINT_LAYOUTS[0])
    for slot in (_slot(0), _slot(4, tokens=0), _slot(4, controls=-1)):
        layout["lidar"] = slot
        with pytest.raises(ValueError, match="LiDAR slot"):
            _joint_plan(**layout)


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

_PROMPT_ARGS = dict(fps=30, num_frames=61, height=480, width=832, aspect_ratio="16,9")


@pytest.mark.cpu_only
def test_joint_emphasis_is_the_reference_sentence():
    assert JOINT_LIDAR_CONTROL_EMPHASIS == (
        " Follow the wsm and lidar control videos precisely: every camera view must align with"
        " its world-scenario map, and the LiDAR rangemap must align with the HD-map rangemap,"
        " at every frame."
    )


@pytest.mark.cpu_only
def test_joint_caption_of_one_camera():
    prompts = build_joint_lidar_prompts(
        ["A road."], [FRONT], negative_prompt="Blurry.", **_PROMPT_ARGS
    )
    assert prompts.system_prompt == SYSTEM_PROMPT_AV_JOINT_CAMERA_LIDAR_TRANSFER
    assert prompts.cond == (
        "This multiview driving sequence contains time-aligned recordings from 1 vehicle-mounted "
        "camera: front wide-angle camera (forward-facing, 120° FOV).\n\nThe description below is "
        "for the front wide-angle camera mounted on the vehicle. This camera is facing forward "
        "and has a 120° field of view:\n\nA road. The video is 2.0 seconds long and is of 30 FPS. "
        "This video is of 480x832 resolution. Follow the wsm and lidar control videos precisely: "
        "every camera view must align with its world-scenario map, and the LiDAR rangemap must "
        "align with the HD-map rangemap, at every frame.",
    )
    assert prompts.uncond == (
        "Blurry. The video is 2.0 seconds long and is of 30 FPS. This video is of 480x832 "
        "resolution.",
    )


@pytest.mark.cpu_only
def test_joint_captions_are_the_camera_captions_with_the_lidar_emphasis():
    cameras = [RIGHT, FRONT, LEFT]
    captions = ["Right side.", "Ahead.  ", "Left side."]
    joint = build_joint_lidar_prompts(captions, cameras, negative_prompt="Bad.", **_PROMPT_ARGS)
    camera_only = build_per_view_prompts(
        captions,
        cameras,
        caption_task="av_joint_camera_lidar_transfer",
        negative_prompt="Bad.",
        emphasize_control=False,
        **_PROMPT_ARGS,
    )
    assert joint.cond == tuple(c + JOINT_LIDAR_CONTROL_EMPHASIS for c in camera_only.cond)
    # Both branches use the joint system prompt; the negatives carry no emphasis.
    assert joint.system_prompt == SYSTEM_PROMPT_AV_JOINT_CAMERA_LIDAR_TRANSFER
    negative = decorate_caption("Bad.", **_PROMPT_ARGS)
    assert joint.uncond == (negative,) * 3
    assert all(JOINT_LIDAR_CONTROL_EMPHASIS not in text for text in joint.uncond)

    # Without a negative prompt the unconditional captions are empty; the emphasis stays.
    bare = build_joint_lidar_prompts(captions, cameras, negative_prompt=None, **_PROMPT_ARGS)
    assert bare.cond == joint.cond
    assert bare.uncond == ("", "", "")


class _RecordingTokenizer:
    def __init__(self):
        self.calls = []

    def apply_chat_template(self, conversation, **kwargs):
        self.calls.append(conversation)
        return [len(self.calls)]


@pytest.mark.cpu_only
def test_both_branches_are_tokenized_with_the_joint_system_prompt():
    prompts = build_joint_lidar_prompts(
        ["A.", "B."], [FRONT, LEFT], negative_prompt="N.", **_PROMPT_ARGS
    )
    tokenizer = _RecordingTokenizer()
    cond, uncond = tokenize_per_view_prompts(prompts, tokenizer)
    assert (cond, uncond) == ([[1], [2]], [[3], [4]])
    for conversation, text in zip(tokenizer.calls, prompts.cond + prompts.uncond):
        assert conversation == [
            {"role": "system", "content": SYSTEM_PROMPT_AV_JOINT_CAMERA_LIDAR_TRANSFER},
            {"role": "user", "content": text},
        ]


# ---------------------------------------------------------------------------
# Joint request parameters of the multiview pipeline
# ---------------------------------------------------------------------------


def _tar_bytes(name="clip.000000.lidar_range.npz", payload=b"range"):
    """The bytes of a one-member tar archive: a LiDAR control whose format the request checks
    identify; its members are only read by the (here replaced) LiDAR loaders."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as tar:
        info = tarfile.TarInfo(name)
        info.size = len(payload)
        tar.addfile(info, io.BytesIO(payload))
    return buffer.getvalue()


_CONTROL_TAR = _tar_bytes()


def _joint_params(**extra):
    view = {"camera_key": FRONT, "caption": "a road", "control": _MP4_HEADER}
    fields = {
        "lidar": {"control": _CONTROL_TAR},
        "wsm": {},
        "multiview": {"model_mode": "text2video", "views": [view]},
    }
    fields.update(extra)
    return SimpleNamespace(
        extra_params={k: v for k, v in fields.items() if v is not None},
        frame_rate=None,
        height=480,
        width=832,
        num_frames=61,
        num_inference_steps=35,
        guidance_scale=3.0,
        seed=0,
        negative_prompt=None,
        num_images_per_prompt=1,
        image_reference=None,
        video_reference=None,
        audio_reference=None,
    )


def _bare_pipeline():
    pipeline = object.__new__(Cosmos3MultiviewPipeline)
    pipeline.multiview_attention = object()
    # The rig the camera keys of a camera-only or joint request are checked against, and the
    # LiDAR stream rate a joint request is resolved for.
    pipeline.transformer = SimpleNamespace(
        multiview_rig=SimpleNamespace(camera_ids={FRONT: 0, LEFT: 1, RIGHT: 2}, num_embeddings=12),
        require_lidar_stream=lambda: SimpleNamespace(fps=10.0),
    )
    # The caption token check of infer: one token per character, no byte bound.
    pipeline.tokenizer = _CharTokenizer()
    pipeline.tokenizer_max_token_bytes = None
    pipeline.vlm_use_system_prompt = False
    return pipeline


_GENERATION_METHODS = (
    "forward_joint",
    "forward",
    "prepare_view_media",
    "encode_views",
    "decode_views",
    "load_lidar_inputs",
    "lidar_range_projection",
    "_require_lidar_vae",
    "encode_lidar_items",
    "decode_lidar",
    "_is_text_blocked",
)


def _fail_generation(pipeline, called):
    """Make every generation method of ``pipeline`` record its name in ``called`` and fail."""

    def fail(name):
        def method(*args, **kwargs):
            called.append(name)
            raise AssertionError(f"an invalid joint request must not call {name}")

        return method

    for name in _GENERATION_METHODS:
        setattr(pipeline, name, fail(name))


def _lidar_stream_pipeline():
    """A bare pipeline whose transformer holds the LiDAR stream projection."""
    pipeline = _bare_pipeline()
    pipeline.transformer.lidar_proj_in = torch.nn.Linear(2, 2)
    return pipeline


@pytest.mark.cpu_only
def test_joint_extra_params_are_registered():
    specs = _lidar_stream_pipeline().extra_param_specs
    assert set(specs) == {"multiview", "use_guardrails", LIDAR_EXTRA_PARAM, WSM_EXTRA_PARAM}
    # "bytes" in the type makes trtllm-serve decode lidar.control / lidar.condition from base64.
    assert specs[LIDAR_EXTRA_PARAM].type == "dict_with_bytes"
    assert specs[LIDAR_EXTRA_PARAM].default is None
    assert specs[LIDAR_EXTRA_PARAM].validator is validate_lidar_extra_param
    assert specs[LIDAR_EXTRA_PARAM].requires_tensor_output is True
    assert specs[WSM_EXTRA_PARAM].type == "dict" and specs[WSM_EXTRA_PARAM].default is None
    assert specs[WSM_EXTRA_PARAM].validator is validate_wsm_extra_param


def _camera_only_pipeline():
    """A bare pipeline whose transformer has no LiDAR stream projection."""
    pipeline = _bare_pipeline()
    pipeline.transformer.lidar_proj_in = None
    return pipeline


@pytest.mark.cpu_only
def test_joint_extra_params_are_not_declared_without_the_lidar_stream():
    specs = _camera_only_pipeline().extra_param_specs
    assert set(specs) == {"multiview", "use_guardrails"}


@pytest.mark.cpu_only
@pytest.mark.parametrize("key", [LIDAR_EXTRA_PARAM, WSM_EXTRA_PARAM])
def test_joint_extra_params_are_refused_before_queueing_without_the_lidar_stream(key):
    # validate_visual_gen_params is the pre-queue check of VisualGen.generate_async and of
    # the async video route: an undeclared key is a client error before a job exists.
    camera_only = _camera_only_pipeline()
    value = {"control": _CONTROL_TAR} if key == LIDAR_EXTRA_PARAM else {}
    params = VisualGenParams(extra_params={key: value})
    with pytest.raises(ValueError, match=f"Unknown extra_params \\['{key}'\\]"):
        validate_visual_gen_params(
            params, declared_defaults=None, extra_param_specs=camera_only.extra_param_specs
        )
    # The same key passes the pre-queue check of a checkpoint with the LiDAR stream.
    validate_visual_gen_params(
        params,
        declared_defaults=None,
        extra_param_specs=_lidar_stream_pipeline().extra_param_specs,
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize("use_guardrails", [True, False, None, "absent"])
def test_joint_request_returns_the_joint_pipeline_output(use_guardrails):
    params = _joint_params()
    if use_guardrails == "absent":
        params.extra_params.pop("use_guardrails", None)
    else:
        params.extra_params["use_guardrails"] = use_guardrails
    # A missing key and an explicit None both mean the spec default.
    expected = use_guardrails
    if use_guardrails in (None, "absent"):
        expected = COSMOS3_EXTRA_SPECS["use_guardrails"].default
    request = SimpleNamespace(prompt="", params=params)
    pipeline = _bare_pipeline()
    seen = []

    def forward_joint(joint, **kwargs):
        seen.append((joint, kwargs))
        return SimpleNamespace(pipeline_output=lambda: "joint output")

    def forward(*args, **kwargs):
        raise AssertionError("a joint request must not take the camera-only path")

    pipeline.forward_joint = forward_joint
    pipeline.forward = forward
    assert pipeline.infer(request) == "joint output"
    [(joint, kwargs)] = seen
    assert kwargs == {"use_guardrails": expected}
    # The request is resolved for the checkpoint's LiDAR stream rate.
    assert isinstance(joint, Cosmos3JointRequest)
    assert joint.lidar.lidar_fps == 10.0 and joint.camera.camera_keys == (FRONT,)


@pytest.mark.cpu_only
def test_joint_request_to_a_checkpoint_without_the_lidar_stream_is_rejected():
    pipeline = _bare_pipeline()

    def no_stream():
        raise ValueError("needs a checkpoint whose multiview config declares the LiDAR stream")

    pipeline.transformer.require_lidar_stream = no_stream
    called = []
    _fail_generation(pipeline, called)
    with pytest.raises(ValueError, match="declares the LiDAR stream"):
        pipeline.infer(SimpleNamespace(prompt="", params=_joint_params()))
    assert called == []


@pytest.mark.cpu_only
def test_joint_request_is_checked_against_the_rig_before_forward_joint():
    off_rig = "camera_rear_tele_30fov"
    view = {"camera_key": off_rig, "caption": "a road", "control": _MP4_HEADER}
    multiview = {"model_mode": "text2video", "views": [view]}
    pipeline = _bare_pipeline()
    called = []
    _fail_generation(pipeline, called)
    with pytest.raises(ValueError, match=f"\\['{off_rig}'\\] are not in the checkpoint rig"):
        pipeline.infer(SimpleNamespace(prompt="", params=_joint_params(multiview=multiview)))
    assert called == []


@pytest.mark.cpu_only
def test_forward_joint_rejects_a_request_resolved_for_another_lidar_rate():
    joint = resolve_joint_lidar_request("", _joint_params(), max_views=3, lidar_fps=20.0)
    pipeline = _bare_pipeline()
    called = []
    _fail_generation(pipeline, called)
    # infer resolves the request at the checkpoint's rate, so a mismatch is an internal fault
    # (RuntimeError, a server error), not a request error.
    with pytest.raises(RuntimeError, match="resolved for 20.0 LiDAR sweeps per second.*at 10.0"):
        Cosmos3MultiviewPipeline.forward_joint(pipeline, joint)
    assert called == []


def _joint_rig_pipeline(camera_ids):
    """A bare pipeline whose joint generation stops at the rig view IDs.

    ``forward_joint`` is the real one, which checks the camera keys against the rig; every
    method it must not reach before that check still fails.
    """
    pipeline = _bare_pipeline()
    pipeline.transformer.multiview_rig = SimpleNamespace(camera_ids=camera_ids, num_embeddings=12)
    called = []
    _fail_generation(pipeline, called)
    # nn.Module.__delattr__ needs the state __init__ sets, which the bare pipeline skips.
    object.__delattr__(pipeline, "forward_joint")
    pipeline.guardrails_disabled = True
    pipeline.lidar_range_projection = lambda: "projection"
    pipeline._device = torch.device("cpu")

    def build_joint_prompts(request):
        called.append("build_joint_prompts")
        raise AssertionError("stop after the rig view IDs")

    pipeline.build_joint_prompts = build_joint_prompts
    return pipeline, called


@pytest.mark.cpu_only
def test_joint_request_with_an_off_rig_camera_reports_the_rig_error():
    off_rig = "camera_rear_tele_30fov"
    view = {"camera_key": off_rig, "caption": "a road", "control": _MP4_HEADER}
    multiview = {"model_mode": "text2video", "views": [view]}
    request = SimpleNamespace(prompt="", params=_joint_params(multiview=multiview))
    pipeline, called = _joint_rig_pipeline({FRONT: 0, LEFT: 1, RIGHT: 2})
    with pytest.raises(ValueError, match=f"\\['{off_rig}'\\] are not in the checkpoint rig"):
        pipeline.infer(request)
    assert called == []


@pytest.mark.cpu_only
def test_joint_request_takes_as_many_cameras_as_the_rig_holds():
    # The joint path has no view limit of its own: a rig of four cameras takes all four.
    keys = [FRONT, LEFT, RIGHT, "camera_rear_tele_30fov"]
    views = [{"camera_key": key, "caption": "a road", "control": _MP4_HEADER} for key in keys]
    multiview = {"model_mode": "text2video", "views": views}
    request = SimpleNamespace(prompt="", params=_joint_params(multiview=multiview))
    pipeline, called = _joint_rig_pipeline({key: i for i, key in enumerate(keys)})
    with pytest.raises(AssertionError, match="stop after the rig view IDs"):
        pipeline.infer(request)
    assert called == ["build_joint_prompts"]
    # One camera more than the rig holds is a request error.
    pipeline, called = _joint_rig_pipeline({key: i for i, key in enumerate(keys[:3])})
    with pytest.raises(ValueError, match="up to 3"):
        pipeline.infer(request)
    assert called == []


@pytest.mark.cpu_only
def test_camera_only_request_takes_the_camera_path(monkeypatch):
    monkeypatch.setenv(GUARDRAILS_DISABLED_ENV, "1")
    request = SimpleNamespace(prompt="", params=_joint_params(lidar=None, wsm=None))
    pipeline = _bare_pipeline()
    seen = []

    def forward_joint(joint, **kwargs):
        raise AssertionError("a camera-only request must not take the joint path")

    pipeline.forward_joint = forward_joint
    pipeline.forward = lambda resolved, **kwargs: seen.append(resolved) or "camera output"
    assert pipeline.infer(request) == "camera output"
    assert len(seen) == 1 and isinstance(seen[0], Cosmos3MultiviewRequest)


_NO_CONTROL_VIEW = {"camera_key": FRONT, "caption": "a road"}
_V2V_VIEW = {
    "camera_key": FRONT,
    "caption": "a road",
    "control": _MP4_HEADER,
    "vision": _MP4_HEADER,
}


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "model_mode,view,match",
    [
        ("text2video", _NO_CONTROL_VIEW, "control video on every camera"),
        ("video2video", _V2V_VIEW, "supports model_mode"),
    ],
    ids=["no_control", "video2video"],
)
def test_joint_request_needs_controls_and_a_joint_model_mode(model_mode, view, match):
    multiview = {"model_mode": model_mode, "views": [view]}
    request = SimpleNamespace(prompt="", params=_joint_params(multiview=multiview))
    with pytest.raises(ValueError, match=match):
        _bare_pipeline().infer(request)


def _joint_at_cap(system_prompt=SYSTEM_PROMPT_AV_JOINT_CAMERA_LIDAR_TRANSFER):
    """A caption of MAX_CAPTION_TOKENS _CharTokenizer tokens after ``system_prompt``."""
    return "x" * (MAX_CAPTION_TOKENS - len(system_prompt))


def _joint_caption_request(captions, negative_prompt=None):
    views = [
        {"camera_key": camera, "caption": caption, "control": _MP4_HEADER}
        for camera, caption in zip((FRONT, LEFT, RIGHT), captions)
    ]
    multiview = {"model_mode": "text2video", "views": views}
    if negative_prompt is not None:
        multiview["per_view_negative_prompt"] = negative_prompt
    return SimpleNamespace(prompt="", params=_joint_params(multiview=multiview))


_JOINT_CAPTION_PREFIX = "Cosmos3 joint camera+LiDAR extra_params['multiview']: "


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "captions,negative_prompt,name",
    [
        (["a road", _joint_at_cap() + "y"], None, f"views[1] ({LEFT}) caption"),
        (["a road"], _joint_at_cap() + "y", "per_view_negative_prompt"),
    ],
    ids=["caption", "negative_prompt"],
)
def test_joint_request_over_the_caption_cap_is_rejected_before_generation(
    captions, negative_prompt, name
):
    pipeline = _bare_pipeline()
    called = []
    _fail_generation(pipeline, called)
    with pytest.raises(ValueError) as info:
        pipeline.infer(_joint_caption_request(captions, negative_prompt))
    assert str(info.value) == (
        f"{_JOINT_CAPTION_PREFIX}{name} is {MAX_CAPTION_TOKENS + 1} tokens; the limit is "
        f"{MAX_CAPTION_TOKENS}."
    )
    assert pipeline.classify_request_failure(info.value) == "client"
    assert called == []


@pytest.mark.cpu_only
def test_joint_caption_at_the_cap_counted_with_the_joint_system_prompt_is_accepted():
    # The joint system prompt is longer than the multiview transfer one, so a caption at the
    # camera-only cap is over the joint cap.
    camera_at_cap = _joint_at_cap(SYSTEM_PROMPT_AV_MULTIVIEW_TRANSFER)
    assert len(camera_at_cap) > len(_joint_at_cap())
    pipeline = _bare_pipeline()
    called = []
    _fail_generation(pipeline, called)
    with pytest.raises(ValueError) as info:
        pipeline.infer(_joint_caption_request([camera_at_cap]))
    count = len(SYSTEM_PROMPT_AV_JOINT_CAMERA_LIDAR_TRANSFER) + len(camera_at_cap)
    assert str(info.value) == (
        f"{_JOINT_CAPTION_PREFIX}views[0] ({FRONT}) caption is {count} tokens; the limit is "
        f"{MAX_CAPTION_TOKENS}."
    )
    assert called == []
    seen = []
    pipeline.forward_joint = lambda joint, **kwargs: (
        seen.append(joint) or SimpleNamespace(pipeline_output=lambda: "joint output")
    )
    # Surrounding whitespace is stripped before counting, as the joint captions strip it.
    request = _joint_caption_request(
        ["a road", f"  {_joint_at_cap()}\n", _joint_at_cap()], negative_prompt=_joint_at_cap()
    )
    assert pipeline.infer(request) == "joint output"
    assert len(seen) == 1 and seen[0].camera.camera_keys == (FRONT, LEFT, RIGHT)
    # The rejected caption, then the three captions and the negative prompt, once each.
    assert pipeline.tokenizer.tokenized == 1 + 4


def _joint_mode_stub():
    pipeline = object.__new__(Cosmos3MultiviewPipeline)
    pipeline.transformer = SimpleNamespace(require_lidar_stream=lambda: SimpleNamespace(fps=10.0))
    return pipeline


@pytest.mark.cpu_only
def test_text_guardrail_blocks_a_joint_request_before_generation():
    pipeline = _joint_mode_stub()
    pipeline.guardrails_disabled = False
    pipeline.lidar_range_projection = lambda: "projection"
    screened = []
    pipeline._is_text_blocked = lambda request: screened.append(request) or True

    def fail(*args, **kwargs):
        raise AssertionError("a blocked request must not generate")

    pipeline.prepare_view_media = fail
    pipeline.load_lidar_inputs = fail
    joint = resolve_joint_lidar_request("", _joint_params(), max_views=3, lidar_fps=10.0)
    out = pipeline.forward_joint(joint)
    assert screened == [joint.camera]
    assert out.output.video is None
    assert out.lidar is None and out.lidar_frame_ids is None
    with pytest.raises(RuntimeError, match="no LiDAR clip"):
        out.lidar_range_view()


@pytest.mark.cpu_only
def test_forward_joint_takes_a_resolved_joint_request():
    with pytest.raises(TypeError, match="Cosmos3JointRequest"):
        _bare_pipeline().forward_joint("x")


@pytest.mark.cpu_only
@pytest.mark.parametrize("failing", [None, "prepare_view_media", "load_lidar_inputs"])
def test_forward_joint_agrees_on_the_media_outcome(monkeypatch, failing):
    # Like a camera-only request: the camera media and LiDAR control reads and the VAE
    # encodes of every rank go through one all-rank agreement.
    agreed = []

    def synchronize(exc):
        agreed.append(exc)
        if exc is not None:
            raise exc

    monkeypatch.setattr(
        "tensorrt_llm._torch.visual_gen.models.cosmos3.pipeline_cosmos3_multiview."
        "synchronize_media_prepare_status",
        synchronize,
    )
    pipeline = _bare_pipeline()
    pipeline.guardrails_disabled = True
    pipeline._device = torch.device("cpu")
    pipeline.lidar_range_projection = lambda: "projection"
    pipeline.build_joint_prompts = lambda request: (None, [], [])
    pipeline.prepare_view_media = lambda request: ([], [])
    # No source frame IDs: the healthy case stops right after the camera encode.
    pipeline.load_lidar_inputs = lambda request: SimpleNamespace(frame_ids=None)
    error = OSError(f"{failing} failed")
    if failing is not None:

        def fail(request):
            raise error

        setattr(pipeline, failing, fail)
    encoded = []
    pipeline.encode_views = lambda levels: encoded.append(levels)
    joint = resolve_joint_lidar_request("", _joint_params(), max_views=3, lidar_fps=10.0)
    if failing is None:
        with pytest.raises(RuntimeError, match="no source frame IDs") as info:
            pipeline.forward_joint(joint)
        assert len(encoded) == 2
        # An encode step's error goes through the agreement.
        assert agreed == [info.value]
    else:
        with pytest.raises(OSError, match=f"{failing} failed"):
            pipeline.forward_joint(joint)
        assert agreed == [error] and encoded == []


@pytest.mark.cpu_only
def test_joint_request_with_a_wsm_weight_is_rejected(monkeypatch):
    monkeypatch.setenv(GUARDRAILS_DISABLED_ENV, "1")
    request = SimpleNamespace(prompt="", params=_joint_params(wsm={"weight": 0.5}))
    with pytest.raises(ValueError, match="wsm.weight"):
        _bare_pipeline().infer(request)


@pytest.mark.cpu_only
def test_wsm_without_lidar_is_rejected(monkeypatch):
    # Without the LiDAR stream, 'wsm' is refused before queueing
    # (test_joint_extra_params_are_refused_before_queueing_without_the_lidar_stream). With the
    # stream it is a declared key and the per-key validator cannot see that 'lidar' is
    # missing, so the worker rejects it.
    monkeypatch.setenv(GUARDRAILS_DISABLED_ENV, "1")
    # The camera control is a header-only MP4: skip the pre-queue demux probe, as when
    # PyNvVideoCodec cannot be loaded, so the result does not depend on this process.
    monkeypatch.setattr(
        "tensorrt_llm._torch.visual_gen.models.cosmos3.multiview_request."
        "_camera_video_probe_available",
        lambda: False,
    )
    request = SimpleNamespace(prompt="", params=_joint_params(lidar=None))
    pipeline = _lidar_stream_pipeline()
    called = []
    _fail_generation(pipeline, called)
    validate_visual_gen_params(
        VisualGenParams(extra_params=dict(request.params.extra_params)),
        declared_defaults=None,
        extra_param_specs=pipeline.extra_param_specs,
    )
    with pytest.raises(ValueError, match="read only by joint camera\\+LiDAR"):
        pipeline.infer(request)
    assert called == []


# ---------------------------------------------------------------------------
# LiDAR VAE load
# ---------------------------------------------------------------------------

_PIPELINE_MODULE = "tensorrt_llm._torch.visual_gen.models.cosmos3.pipeline_cosmos3_multiview"


class _NoOffloadRequests:
    def requested_components(self):
        return set()


def _component_load_pipeline(tmp_path, monkeypatch, lidar_proj_in):
    """A bare pipeline whose ``load_standard_components`` loads stub VAEs.

    Returns the pipeline, the recorded ``Cosmos3LidarVAE.from_pretrained`` calls and the stub
    LiDAR VAE they return.
    """
    monkeypatch.setenv(GUARDRAILS_DISABLED_ENV, "1")
    root = {"model": {"config": {"vlm_config": {"use_system_prompt": False}}}}
    (tmp_path / "config.json").write_text(json.dumps(root))
    camera_vae = SimpleNamespace(
        config=SimpleNamespace(scale_factor_temporal=4, scale_factor_spatial=16)
    )
    monkeypatch.setattr(f"{_PIPELINE_MODULE}.load_wan_vae", lambda path, device, dtype: camera_vae)
    loads = []
    lidar_vae = object()

    def from_pretrained(checkpoint_dir, device=None):
        loads.append((checkpoint_dir, device))
        return lidar_vae

    monkeypatch.setattr(f"{_PIPELINE_MODULE}.Cosmos3LidarVAE.from_pretrained", from_pretrained)
    # The LiDAR VAE config the range projection is read from (the default projection).
    (tmp_path / "lidar_vae").mkdir()
    (tmp_path / "lidar_vae" / "config.json").write_text(json.dumps({"range_projection": {}}))
    pipeline = object.__new__(Cosmos3MultiviewPipeline)
    pipeline.multiview_attention = object()
    pipeline.offloader = _NoOffloadRequests()
    pipeline.transformer = SimpleNamespace(
        lidar_proj_in=lidar_proj_in, temporal_compression_factor=4
    )
    pipeline.lidar_vae = None
    pipeline._lidar_range_projection = None
    return pipeline, loads, lidar_vae


def _no_config_read(*args, **kwargs):
    raise AssertionError("a joint request must not read the LiDAR VAE config")


@pytest.mark.cpu_only
def test_lidar_vae_loads_with_the_components_of_a_lidar_checkpoint(tmp_path, monkeypatch):
    pipeline, loads, lidar_vae = _component_load_pipeline(tmp_path, monkeypatch, object())
    pipeline.load_standard_components(
        str(tmp_path), torch.device("cpu"), skip_components=[PipelineComponent.TOKENIZER]
    )
    # Loaded once, at component-load time, on the load device; a joint request reuses it.
    assert loads == [(str(tmp_path), torch.device("cpu"))]
    assert pipeline.lidar_vae is lidar_vae
    assert pipeline._require_lidar_vae() is lidar_vae
    assert len(loads) == 1
    # Its range projection is read with it; afterwards no call reads the config again.
    expected = LidarRangeProjection.from_pretrained(str(tmp_path))
    monkeypatch.setattr(f"{_PIPELINE_MODULE}.LidarRangeProjection.from_pretrained", _no_config_read)
    projection = pipeline.lidar_range_projection()
    assert projection == expected
    assert pipeline.lidar_range_projection() is projection


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "lidar_proj_in,skip_components",
    [
        pytest.param(None, [PipelineComponent.TOKENIZER], id="camera_only_checkpoint"),
        pytest.param(
            object(), [PipelineComponent.TOKENIZER, PipelineComponent.VAE], id="vae_skipped"
        ),
    ],
)
def test_lidar_vae_is_not_loaded_without_the_stream_or_the_vae(
    tmp_path, monkeypatch, lidar_proj_in, skip_components
):
    pipeline, loads, _ = _component_load_pipeline(tmp_path, monkeypatch, lidar_proj_in)
    pipeline.load_standard_components(
        str(tmp_path), torch.device("cpu"), skip_components=skip_components
    )
    assert loads == [] and pipeline.lidar_vae is None
    assert pipeline._lidar_range_projection is None
    # A joint request then fails without loading the LiDAR VAE itself, and without reading the
    # range projection from the checkpoint.
    with pytest.raises(RuntimeError, match="needs the LiDAR VAE"):
        pipeline._require_lidar_vae()
    monkeypatch.setattr(f"{_PIPELINE_MODULE}.LidarRangeProjection.from_pretrained", _no_config_read)
    with pytest.raises(RuntimeError, match="needs the LiDAR range projection"):
        pipeline.lidar_range_projection()
    assert loads == []


class _VaeOffloadRequests:
    def requested_components(self):
        return {PipelineComponent.VAE.value}


@pytest.mark.cpu_only
@pytest.mark.parametrize("offload_vae", [False, True], ids=["no_offload", "vae_offload"])
def test_lidar_vae_is_placed_like_the_camera_vae(tmp_path, monkeypatch, offload_vae):
    pipeline, loads, _ = _component_load_pipeline(tmp_path, monkeypatch, object())
    camera_devices = []
    camera_vae = SimpleNamespace(
        config=SimpleNamespace(scale_factor_temporal=4, scale_factor_spatial=16)
    )
    monkeypatch.setattr(
        f"{_PIPELINE_MODULE}.load_wan_vae",
        lambda path, device, dtype: camera_devices.append(device) or camera_vae,
    )
    if offload_vae:
        pipeline.offloader = _VaeOffloadRequests()
    # Only a device name: both VAEs are stubs, so nothing is allocated on it.
    load_device = torch.device("cuda", 0)
    pipeline.load_standard_components(
        str(tmp_path), load_device, skip_components=[PipelineComponent.TOKENIZER]
    )
    # With VAE offload both VAEs start on the CPU (the offloader stages them); otherwise both
    # load on the load device.
    expected = torch.device("cpu") if offload_vae else load_device
    assert camera_devices == [expected]
    assert loads == [(str(tmp_path), expected)]


def _offload_vae_pipeline():
    pipeline = object.__new__(Cosmos3MultiviewPipeline)
    # BasePipeline is an nn.Module: set up its registries before assigning the VAEs.
    torch.nn.Module.__init__(pipeline)
    pipeline.transformer = None
    pipeline.vae = torch.nn.Linear(4, 4)
    return pipeline


@pytest.mark.cpu_only
def test_vae_offload_component_is_the_camera_vae_without_a_lidar_vae():
    pipeline = _offload_vae_pipeline()
    pipeline.lidar_vae = None
    components = pipeline.offload_pipeline_components()
    assert components[PipelineComponent.VAE.value] is pipeline.vae


@pytest.mark.cpu_only
def test_lidar_vae_is_offloaded_with_the_camera_vae():
    pipeline = _offload_vae_pipeline()
    pipeline.lidar_vae = torch.nn.Linear(3, 2)
    camera_weight = pipeline.vae.weight.detach().clone()
    lidar_weight = pipeline.lidar_vae.weight.detach().clone()
    components = pipeline.offload_pipeline_components()
    vae_component = components[PipelineComponent.VAE.value]
    assert isinstance(vae_component, torch.nn.ModuleList)
    assert list(vae_component) == [pipeline.vae, pipeline.lidar_vae]

    # The offload machinery of the pipeline, on the CPU: the stage arena stands in for the GPU.
    offload = OffloadPipeline(
        stages=[(PipelineComponent.VAE.value,)],
        components=components,
        device="cpu",
        pin_memory=False,
    )
    offload.initialize()
    manager = offload.manager
    cpu_storage = manager.layouts[PipelineComponent.VAE.value].cpu_storage

    def held_by(storage):
        start, end = storage.data_ptr(), storage.data_ptr() + storage.numel()
        return all(
            start <= weight.data_ptr() < end
            for weight in (pipeline.vae.weight, pipeline.lidar_vae.weight)
        )

    # Inactive, both VAEs live in the stage's packed host storage.
    assert held_by(cpu_storage) and not held_by(manager.gpu_arena)
    # Staging "vae" brings the LiDAR VAE onto the device together with the camera VAE.
    offload.context(PipelineComponent.VAE.value)
    assert held_by(manager.gpu_arena) and not held_by(cpu_storage)
    assert torch.equal(pipeline.vae.weight, camera_weight)
    assert torch.equal(pipeline.lidar_vae.weight, lidar_weight)
    offload.cleanup()
    assert held_by(cpu_storage)


class _RecordingOffloader:
    """Records the offload components whose contexts are open."""

    def __init__(self):
        self.active = []

    @contextlib.contextmanager
    def context_if_requested(self, name):
        self.active.append(name)
        try:
            yield
        finally:
            self.active.pop()


@pytest.mark.cpu_only
def test_lidar_vae_encode_and_decode_run_in_the_vae_offload_stage():
    pipeline = _joint_stub_pipeline()
    offloader = _RecordingOffloader()
    pipeline.offloader = offloader
    seen = []

    class _StubLidarVae:
        def encode(self, video):
            seen.append(("encode", tuple(offloader.active)))
            return video

        def decode(self, latent):
            seen.append(("decode", tuple(offloader.active)))
            return latent

    object.__setattr__(pipeline, "lidar_vae", _StubLidarVae())
    control = torch.ones(3, 2, 1, 1)
    items = pipeline.encode_lidar_items(SimpleNamespace(control=control, condition=None))
    decoded = pipeline.decode_lidar(items[-1])
    stage = (PipelineComponent.VAE.value,)
    assert seen == [("encode", stage), ("encode", stage), ("decode", stage)]
    assert offloader.active == []
    assert torch.equal(items[0][0], control) and torch.equal(decoded[0], torch.zeros_like(control))


# ---------------------------------------------------------------------------
# LiDAR projections of the transformer and their strict load
# ---------------------------------------------------------------------------

_LIDAR_PROJ_KEYS = (
    "lidar_proj_in.weight",
    "lidar_proj_in.bias",
    "lidar_proj_out.weight",
    "lidar_proj_out.bias",
)


def _lidar_multiview_block() -> dict:
    """The fixture multiview block with the LiDAR stream declared completely."""
    block = _multiview_block()
    block["lidar_latent_patch_size_hw"] = [1, 1]
    return block


def _lidar_config(**overrides) -> SimpleNamespace:
    return _reduced_multiview_config(**{"multiview": _lidar_multiview_block(), **overrides})


def _policy_transformer(**overrides) -> Cosmos3VFMTransformer:
    model = Cosmos3VFMTransformer(_model_config(_lidar_config(**overrides)))
    model.multiview_attention = parse_multiview_attention_policy(
        _root_config(), model.multiview_rig
    )
    return model


@pytest.mark.cpu_only
def test_lidar_projections_follow_the_multiview_lidar_block():
    cfg = _lidar_config()
    model = _policy_transformer()
    # One token per latent cell of the 128-channel LiDAR latent.
    assert isinstance(model.lidar_proj_in, torch.nn.Linear)
    assert isinstance(model.lidar_proj_out, torch.nn.Linear)
    assert tuple(model.lidar_proj_in.weight.shape) == (cfg.hidden_size, 128)
    assert tuple(model.lidar_proj_in.bias.shape) == (cfg.hidden_size,)
    assert tuple(model.lidar_proj_out.weight.shape) == (128, cfg.hidden_size)
    assert tuple(model.lidar_proj_out.bias.shape) == (128,)


# The tests that copy weights into the TRT-LLM linear layers need CUDA, so they are not
# cpu_only (like the camera load tests of test_cosmos3_multiview.py); the ones rejected before
# any weight is copied are.
def test_lidar_projections_load_strictly():
    sd = _multiview_state_dict(_lidar_config())
    model = _policy_transformer()
    model.load_weights(dict(sd))
    params = dict(model.named_parameters())
    for key in _LIDAR_PROJ_KEYS:
        assert torch.equal(params[key].detach().cpu(), sd[key].to(params[key].dtype)), key
    assert not any(key.startswith("lidar_proj") for key in COSMOS3_MULTIVIEW_UNUSED_CHECKPOINT_KEYS)


@pytest.mark.parametrize("key", _LIDAR_PROJ_KEYS)
def test_missing_lidar_projection_tensor_raises(key):
    sd = _multiview_state_dict(_lidar_config())
    del sd[key]
    with pytest.raises(ValueError, match=f"missing weights.*{re.escape(key)}"):
        _policy_transformer().load_weights(sd)


@pytest.mark.parametrize(
    "key,expected",
    [
        ("lidar_proj_in.weight", "(32, 128)"),
        ("lidar_proj_out.weight", "(128, 32)"),
        ("lidar_proj_out.bias", "(128,)"),
    ],
)
def test_wrong_shape_lidar_projection_tensor_raises(key, expected):
    sd = _multiview_state_dict(_lidar_config())
    sd[key] = sd[key][:1].clone()
    with pytest.raises(ValueError, match=rf"'{re.escape(key)}'.*expected {re.escape(expected)}"):
        _policy_transformer().load_weights(sd)


def _camera_only_multiview_block() -> dict:
    """The multiview block of a checkpoint that declares no LiDAR stream."""
    block = _multiview_block()
    del block["lidar"]
    return block


def _camera_only_state_dict() -> dict:
    sd = _multiview_state_dict(_reduced_multiview_config(multiview=_camera_only_multiview_block()))
    for key in _LIDAR_PROJ_KEYS:
        del sd[key]
    return sd


@pytest.mark.cpu_only
def test_camera_only_config_builds_no_lidar_projections():
    model = _policy_transformer(multiview=_camera_only_multiview_block())
    assert model.multiview_rig.declares_lidar is False
    assert model.lidar_proj_in is None and model.lidar_proj_out is None
    assert not any(name.startswith("lidar_proj") for name, _ in model.named_parameters())
    # A joint request to this checkpoint is a request error.
    with pytest.raises(ValueError, match="declares the LiDAR stream"):
        model.require_lidar_stream()


@pytest.mark.cpu_only
def test_lidar_stream_of_a_lidar_checkpoint():
    multiview = {**_lidar_multiview_block(), "lidar": MULTIVIEW_CONFIG["lidar"]}
    model = _policy_transformer(multiview=multiview)
    stream = model.require_lidar_stream()
    assert stream == Cosmos3LidarStreamConfig.from_multiview_config(MULTIVIEW_CONFIG)
    assert stream.fps == 10.0
    assert model.require_lidar_stream() is stream


def _seeded_transformer(multiview: dict) -> tuple:
    """A transformer built under seed 0, and the CPU RNG state right after its construction."""
    torch.manual_seed(0)
    model = Cosmos3VFMTransformer(_model_config(_reduced_multiview_config(multiview=multiview)))
    return model, torch.get_rng_state()


# Parameters whose initial values come from the torch RNG (torch.nn.Linear / Embedding), from
# the first camera module to the last, so a LiDAR module built between them shifts their values.
_RNG_INITIALIZED_CAMERA_PARAMS = (
    "vae2llm.weight",
    "llm2vae.weight",
    "rig_view_embed.weight",
    "time_embedder.mlp.linear_1.weight",
    "time_embedder.mlp.linear_2.weight",
)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "multiview",
    [
        pytest.param(_multiview_block(), id="lidar_channels_without_patch_size"),
        pytest.param(
            {**_lidar_multiview_block(), "lidar": {"fps": 10.0}}, id="patch_size_without_channels"
        ),
    ],
)
def test_incomplete_lidar_block_builds_the_camera_only_model(multiview):
    # A block that does not declare both the LiDAR latent channels and the patch size declares
    # no LiDAR stream: no projections, the same parameters and the same random initialization
    # as a block without any LiDAR fields.
    camera, camera_rng = _seeded_transformer(_camera_only_multiview_block())
    model, rng = _seeded_transformer(multiview)
    assert model.lidar_proj_in is None and model.lidar_proj_out is None
    camera_params = dict(camera.named_parameters())
    params = dict(model.named_parameters())
    assert [(n, p.shape) for n, p in params.items()] == [
        (n, p.shape) for n, p in camera_params.items()
    ]
    assert torch.equal(rng, camera_rng)
    for name in _RNG_INITIALIZED_CAMERA_PARAMS:
        assert torch.equal(params[name], camera_params[name]), name


@pytest.mark.cpu_only
def test_complete_lidar_block_appends_the_lidar_projections_after_the_camera_modules():
    camera, camera_rng = _seeded_transformer(_camera_only_multiview_block())
    model, rng = _seeded_transformer(_lidar_multiview_block())
    assert isinstance(model.lidar_proj_in, torch.nn.Linear)
    assert isinstance(model.lidar_proj_out, torch.nn.Linear)
    camera_params = dict(camera.named_parameters())
    params = dict(model.named_parameters())
    names = list(params)
    # The camera parameters keep their order and initial values; the LiDAR ones come last.
    assert names == list(camera_params) + list(_LIDAR_PROJ_KEYS)
    for name in _RNG_INITIALIZED_CAMERA_PARAMS:
        assert torch.equal(params[name], camera_params[name]), name
    assert not torch.equal(rng, camera_rng)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "patch, match",
    [([0, 1], "two positive"), ([1], "two positive"), ([1.0, 1.0], "two positive")],
)
def test_declared_lidar_block_with_an_invalid_patch_size_raises(patch, match):
    multiview = {**_lidar_multiview_block(), "lidar_latent_patch_size_hw": patch}
    with pytest.raises(ValueError, match=match):
        _policy_transformer(multiview=multiview)


def test_camera_only_checkpoint_loads_strictly():
    sd = _camera_only_state_dict()
    model = _policy_transformer(multiview=_camera_only_multiview_block())
    model.load_weights(dict(sd))
    params = dict(model.named_parameters())
    for dest, src in (("vae2llm.weight", "proj_in.weight"), ("rig_view_embed.weight",) * 2):
        assert torch.equal(params[dest].detach().cpu(), sd[src].to(params[dest].dtype)), dest


@pytest.mark.parametrize(
    "multiview",
    [
        pytest.param(_camera_only_multiview_block(), id="no_lidar_block"),
        pytest.param(_multiview_block(), id="lidar_channels_without_patch_size"),
    ],
)
@pytest.mark.parametrize("prefix", ["", "model."])
@pytest.mark.parametrize("key", _LIDAR_PROJ_KEYS)
def test_model_without_lidar_stream_skips_a_lidar_projection_tensor(
    key, prefix, multiview, monkeypatch
):
    # Without the LiDAR projections the tensor is an intentionally unused key, logged with its
    # reason; the other tensors still load strictly.
    import tensorrt_llm._torch.visual_gen.models.cosmos3.transformer_cosmos3 as tf_module

    infos = []
    monkeypatch.setattr(tf_module.logger, "info", infos.append)
    sd = _camera_only_state_dict()
    sd[prefix + key] = _multiview_state_dict(_lidar_config())[key]
    model = _policy_transformer(multiview=multiview)
    model.load_weights(dict(sd))
    assert not any(name.startswith("lidar_proj") for name, _ in model.named_parameters())
    reason = tf_module.COSMOS3_MULTIVIEW_LIDAR_PROJECTION_KEYS[key]
    assert any(key in m and reason in m for m in infos), infos
    params = dict(model.named_parameters())
    assert torch.equal(
        params["vae2llm.weight"].detach().cpu(),
        sd["proj_in.weight"].to(params["vae2llm.weight"].dtype),
    )


def test_model_with_lidar_stream_does_not_skip_its_projection_tensors(monkeypatch):
    import tensorrt_llm._torch.visual_gen.models.cosmos3.transformer_cosmos3 as tf_module

    infos = []
    monkeypatch.setattr(tf_module.logger, "info", infos.append)
    _policy_transformer().load_weights(_multiview_state_dict(_lidar_config()))
    assert not any("lidar_proj" in m for m in infos), infos


def test_model_prefixed_lidar_projections_load():
    sd = _multiview_state_dict(_lidar_config())
    prefixed = {("model." + k if k in _LIDAR_PROJ_KEYS else k): v for k, v in sd.items()}
    model = _policy_transformer()
    model.load_weights(prefixed)
    params = dict(model.named_parameters())
    for key in _LIDAR_PROJ_KEYS:
        assert torch.equal(params[key].detach().cpu(), sd[key].to(params[key].dtype)), key


@pytest.mark.cpu_only
@pytest.mark.parametrize("key", _LIDAR_PROJ_KEYS)
def test_bare_and_model_prefixed_lidar_projection_tensor_raise(key):
    sd = _multiview_state_dict(_lidar_config())
    sd["model." + key] = sd[key].clone()
    with pytest.raises(ValueError, match=rf"both map to '{re.escape(key)}'"):
        _policy_transformer().load_weights(sd)


# ---------------------------------------------------------------------------
# Joint velocity and guidance of the pipeline (CPU, stub transformer)
# ---------------------------------------------------------------------------

# [1, C, V*T, h, w] camera item and [1, C, S, h, w] LiDAR item of the stub layout.
_CAMERA_ITEM = (1, 4, 2, 1, 2)
_LIDAR_ITEM = (1, 3, 4, 1, 2)
_NUM_CAMERA = int(np.prod(_CAMERA_ITEM))
_NUM_LIDAR = int(np.prod(_LIDAR_ITEM))


class _JointStubTransformer:
    """Velocity = a caption-dependent level plus the item's own input, per stream."""

    def __init__(self):
        self.calls = []

    def reset_cache(self):
        pass

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        level = float(kwargs["text_ids"].float().mean())
        lidar = kwargs.get("lidar_latents")
        target = kwargs["hidden_states"]
        return SimpleNamespace(
            video=torch.full_like(target, level) + target,
            lidar=None if lidar is None else torch.full_like(lidar[-1], 2 * level) + lidar[-1],
        )


class _NullOffloader:
    def context_if_requested(self, name):
        return contextlib.nullcontext()


def _joint_stub_pipeline():
    pipeline = object.__new__(Cosmos3MultiviewPipeline)
    pipeline.multiview_attention = object()
    pipeline._device = torch.device("cpu")
    pipeline.pipeline_config = SimpleNamespace(torch_dtype=torch.float32, visual_gen_mapping=None)
    pipeline.offloader = _NullOffloader()
    pipeline.transformer = _JointStubTransformer()
    pipeline.num_train_timesteps = 1000
    return pipeline


def _lidar_layout(num_condition_sweeps):
    noisy = torch.ones(1, 1, _LIDAR_ITEM[2], 1, 1)
    noisy[:, :, :num_condition_sweeps] = 0
    return Cosmos3LidarDenoiseLayout(
        item_shape=_LIDAR_ITEM,
        num_items=2,
        num_condition_sweeps=num_condition_sweeps,
        noisy_sweeps=noisy,
    )


def _joint_state(seed=0):
    gen = torch.Generator().manual_seed(seed)
    return torch.randn(2 * _NUM_CAMERA + 2 * _NUM_LIDAR, generator=gen)


def _text(value, length=3):
    return MultiviewTextInputs(
        torch.full((1, length), value, dtype=torch.long),
        torch.ones(1, length, dtype=torch.long),
        (length,),
    )


def _velocity_kwargs(**extra):
    noisy_frames = torch.tensor([0.0, 1.0]).view(1, 1, 2, 1, 1)  # image2video
    return dict(
        item_shape=_CAMERA_ITEM,
        has_control=True,
        noisy_frame_mask=noisy_frames,
        view_ids=torch.tensor([0]),
        fps=30.0,
        host_view_ids=(0,),
        host_noisy_frames=(False, True),
        **extra,
    )


def _split_joint(velocity):
    return velocity.split([_NUM_CAMERA, _NUM_CAMERA, _NUM_LIDAR, _NUM_LIDAR])


@pytest.mark.cpu_only
@pytest.mark.parametrize("num_condition_sweeps", [0, 1, 3])
def test_lidar_velocity_is_zero_on_the_control_and_the_clean_sweeps(num_condition_sweeps):
    pipeline = _joint_stub_pipeline()
    state = _joint_state()
    velocity = pipeline.branch_velocity(
        state,
        torch.tensor([[500.0]]),
        _text(2),
        branch="cond",
        step_index=0,
        **_velocity_kwargs(lidar=_lidar_layout(num_condition_sweeps)),
    )
    assert velocity.shape == state.shape and velocity.dtype == torch.float32
    camera_control, camera_target, lidar_control, lidar_target = _split_joint(velocity)
    assert torch.equal(camera_control, torch.zeros(_NUM_CAMERA))
    assert torch.equal(lidar_control, torch.zeros(_NUM_LIDAR))
    lidar_target = lidar_target.view(_LIDAR_ITEM)
    p = num_condition_sweeps
    assert torch.equal(lidar_target[:, :, :p], torch.zeros_like(lidar_target[:, :, :p]))
    lidar_x = _split_joint(state)[3].view(_LIDAR_ITEM)
    prediction = torch.full_like(lidar_x, 4.0) + lidar_x
    assert torch.equal(lidar_target[:, :, p:], prediction[:, :, p:])
    # The camera part is masked exactly as for a camera-only request.
    camera_target = camera_target.view(_CAMERA_ITEM)
    assert torch.equal(camera_target[:, :, :1], torch.zeros_like(camera_target[:, :, :1]))
    camera_x = _split_joint(state)[1].view(_CAMERA_ITEM)
    assert torch.equal(
        camera_target[:, :, 1:], (torch.full_like(camera_x, 2.0) + camera_x)[:, :, 1:]
    )
    # The transformer reads every LiDAR item (control first), stacked into one tensor, and the
    # clean-prefix length.
    (call,) = pipeline.transformer.calls
    lidar_latents = call["lidar_latents"]
    assert isinstance(lidar_latents, torch.Tensor)
    assert lidar_latents.shape == (2, *_LIDAR_ITEM)
    for item, expected in zip(lidar_latents, _split_joint(state)[2:], strict=True):
        assert torch.equal(item, expected.view(_LIDAR_ITEM))
    assert call["lidar_num_condition_sweeps"] == num_condition_sweeps


@pytest.mark.cpu_only
def test_guidance_runs_over_the_whole_joint_vector():
    pipeline = _joint_stub_pipeline()
    state = _joint_state(1)
    kwargs = _velocity_kwargs(lidar=_lidar_layout(1))
    timestep = torch.tensor([[500.0]])
    guided = pipeline.guided_velocity(
        state,
        timestep,
        [("cond", _text(2)), ("uncond", _text(5))],
        guidance=3.0,
        step_index=0,
        **kwargs,
    )
    cond = pipeline.branch_velocity(state, timestep, _text(2), branch="c", step_index=0, **kwargs)
    uncond = pipeline.branch_velocity(state, timestep, _text(5), branch="u", step_index=0, **kwargs)
    assert torch.equal(guided, uncond + 3.0 * (cond - uncond))
    # Both streams are guided: the LiDAR target's noisy sweeps are neither branch.
    lidar_target = _split_joint(guided)[3].view(_LIDAR_ITEM)[:, :, 1:]
    for branch in (cond, uncond):
        assert not torch.equal(lidar_target, _split_joint(branch)[3].view(_LIDAR_ITEM)[:, :, 1:])
    # The unconditional branch changes only the captions: same LiDAR inputs.
    cond_call, uncond_call = pipeline.transformer.calls[:2]
    assert not torch.equal(cond_call["text_ids"], uncond_call["text_ids"])
    assert torch.equal(cond_call["lidar_latents"], uncond_call["lidar_latents"])
    assert cond_call["lidar_num_condition_sweeps"] == uncond_call["lidar_num_condition_sweeps"]


@pytest.mark.cpu_only
def test_camera_only_velocity_passes_no_lidar_inputs():
    pipeline = _joint_stub_pipeline()
    state = _joint_state()[: 2 * _NUM_CAMERA]
    velocity = pipeline.branch_velocity(
        state, torch.tensor([[500.0]]), _text(2), branch="cond", step_index=0, **_velocity_kwargs()
    )
    assert velocity.shape == state.shape
    (call,) = pipeline.transformer.calls
    assert "lidar_latents" not in call and "lidar_num_condition_sweeps" not in call


def _lidar_check_stub():
    # The LiDAR stream `_check_lidar_forward` reads, for the 3-channel 1 x 2 stub LiDAR item.
    stream = SimpleNamespace(latent_channels=3, latent_height=1, latent_width=2)
    return SimpleNamespace(require_lidar_stream=lambda: stream)


@pytest.mark.cpu_only
def test_lidar_input_projection_reads_contiguous_tokens():
    hidden, channels = 8, 3
    proj = torch.nn.Linear(channels, hidden)
    contiguous = []
    proj.register_forward_hook(lambda module, args, out: contiguous.append(args[0].is_contiguous()))
    stub = SimpleNamespace(
        lidar_stream=SimpleNamespace(tokens_per_frame=2),
        lidar_proj_in=proj,
        rig_view_embed=_rig_table(hidden=hidden, dtype=torch.float32),
        multiview_rig=SimpleNamespace(lidar_id=11),
    )
    lidar_latents = torch.randn(2, 1, channels, 3, 1, 2)  # a control and the target
    # The packed tokens alone are a strided view, so the hook tests the projection's input.
    assert not pack_lidar_latent(lidar_latents[0]).is_contiguous()
    with torch.no_grad():
        out = Cosmos3VFMTransformer._embed_lidar_items(
            stub, lidar_latents, torch.zeros(1, hidden), 1, torch.float32
        )
    assert contiguous == [True, True]
    assert out.shape == (1, 2 * 3 * 2, hidden)


@pytest.mark.cpu_only
def test_transformer_accepts_the_stacked_lidar_items():
    stacked = torch.zeros(2, *_LIDAR_ITEM)
    items = Cosmos3VFMTransformer._check_lidar_forward(_lidar_check_stub(), stacked, 1)
    assert items == (2, _LIDAR_ITEM[2], 1, 2)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "lidar_latents,match",
    [
        ([torch.zeros(_LIDAR_ITEM)] * 2, "one \\[num_items, 1, C, S, h, w\\] tensor"),
        (torch.zeros(_LIDAR_ITEM), "one \\[num_items, 1, C, S, h, w\\] tensor"),
        (torch.zeros(0, *_LIDAR_ITEM), "at least the LiDAR target item"),
        (torch.zeros(2, 1, 5, 4, 1, 2), "must all be \\[1, C, S, h, w\\]"),
    ],
)
def test_transformer_rejects_malformed_lidar_items(lidar_latents, match):
    with pytest.raises(ValueError, match=match):
        Cosmos3VFMTransformer._check_lidar_forward(_lidar_check_stub(), lidar_latents, 0)


@pytest.mark.cpu_only
def test_joint_state_of_the_wrong_length_is_rejected():
    pipeline = _joint_stub_pipeline()
    state = _joint_state()[:-1]
    # The pipeline builds the joint state itself: a wrong length is an internal fault.
    with pytest.raises(RuntimeError, match="LiDAR values"):
        pipeline.branch_velocity(
            state,
            torch.tensor([[500.0]]),
            _text(2),
            branch="cond",
            step_index=0,
            **_velocity_kwargs(lidar=_lidar_layout(0)),
        )


@pytest.mark.cpu_only
def test_pipeline_lidar_vae_runs_in_full_fp32_like_the_reference(monkeypatch):
    # The reference runs its LiDAR VAE in fp32 with TF32 off for matmuls and cuDNN
    # (omni_mot_model.py:376, :380; lidar_tokenizer_v1.py:221); the pipeline's LiDAR encode and
    # decode must do the same whatever the process TF32 settings are, and leave them unchanged.
    pipeline = _joint_stub_pipeline()
    vae = _tiny_lidar_vae()
    object.__setattr__(pipeline, "lidar_vae", vae)
    seen = _record_tf32_flags(monkeypatch, vae)
    control = _random_metric_clip(2)[0]
    condition = _random_metric_clip(1, seed=1)[0]
    with _tf32_enabled():
        items = pipeline.encode_lidar_items(SimpleNamespace(control=control, condition=condition))
        assert _tf32_flags() == (True, True)
        decoded = pipeline.decode_lidar(items[-1])
        assert _tf32_flags() == (True, True)
    assert seen == [(False, False)] * 3  # control encode, target encode, decode
    assert all(p.dtype == torch.float32 for p in vae.parameters())
    assert [item.dtype for item in items] == [torch.float32, torch.float32]
    assert decoded.dtype == torch.float32


# ---------------------------------------------------------------------------
# CFG and Ulysses parallelism of the joint path (CPU, ranks simulated in one process)
# ---------------------------------------------------------------------------

# Simulated Ulysses degrees; the joint layouts include generation lengths that none, some or all
# of them divide.
_JOINT_ULYSSES_WORLD_SIZES = (2, 4, 8)


def _joint_ulysses_inputs(layout):
    """float64 queries of 32 query / 8 KV heads (the checkpoint's) for the joint ``layout``."""
    plan = _joint_plan(**layout)
    qkv = _random_qkv(
        plan.num_gen_tokens, plan.num_caption_tokens, heads=32, kv_heads=8, dim=4, seed=13
    )
    return plan, [x.double() for x in qkv]


# Per-head float64 attention: sharding the heads changes no reduction, so the parallel result
# matches the single-process one to float64 rounding.
_JOINT_ULYSSES_TOL = dict(rtol=1e-12, atol=1e-12)


@pytest.mark.cpu_only
@pytest.mark.parametrize("world_size", _JOINT_ULYSSES_WORLD_SIZES)
@pytest.mark.parametrize("layout", _JOINT_LAYOUTS, ids=_LAYOUT_IDS)
def test_joint_ulysses_local_heads_equal_the_single_process_attention(layout, world_size):
    # Every rank runs the global joint plan (LiDAR slot included) on its head block of all
    # tokens; padding rows past the joint stream are never keys.
    plan, (q, k, v, kc, vc) = _joint_ulysses_inputs(layout)
    expected = multiview_attention(q, k, v, kc, vc, plan, _attend_fp64)
    actual = _simulated_ulysses_attention(
        q, k, v, kc, vc, plan, world_size, pad_seed=5, attend=_attend_fp64
    )
    assert actual.shape == expected.shape
    torch.testing.assert_close(actual, expected, **_JOINT_ULYSSES_TOL)
    # The single-process joint attention is the dense masked reference.
    dense = _dense_attention(q, k, v, kc, vc, _joint_dense_mask(**layout))
    torch.testing.assert_close(expected, dense, atol=1e-10, rtol=1e-10)


@pytest.mark.cpu_only
@pytest.mark.parametrize("world_size", _JOINT_ULYSSES_WORLD_SIZES)
@pytest.mark.parametrize("layout", _JOINT_LAYOUTS, ids=_LAYOUT_IDS)
def test_joint_ulysses_tolerance_catches_a_wrong_caption_head_block(layout, world_size):
    plan, (q, k, v, kc, vc) = _joint_ulysses_inputs(layout)
    expected = multiview_attention(q, k, v, kc, vc, plan, _attend_fp64)
    actual = _simulated_ulysses_attention(
        q, k, v, kc, vc, plan, world_size, pad_seed=5, caption_rank_shift=1, attend=_attend_fp64
    )
    with pytest.raises(AssertionError, match="Tensor-likes are not close"):
        torch.testing.assert_close(actual, expected, **_JOINT_ULYSSES_TOL)


@pytest.mark.cpu_only
def test_joint_ulysses_padding_case_is_exercised():
    lengths = [_joint_plan(**layout).num_gen_tokens for layout in _JOINT_LAYOUTS]
    padded = [n % p != 0 for n in lengths for p in _JOINT_ULYSSES_WORLD_SIZES]
    assert any(padded) and not all(padded)
    # Odd: padded under every simulated degree.
    assert any(n % 2 for n in lengths)


@pytest.mark.cpu_only
@pytest.mark.parametrize("world_size", _JOINT_ULYSSES_WORLD_SIZES)
@pytest.mark.parametrize("layout", _JOINT_LAYOUTS, ids=_LAYOUT_IDS)
def test_joint_stream_shard_gather_round_trip(monkeypatch, layout, world_size):
    # The transformer shards [camera items | LiDAR items] and its rotary rows with one
    # SequenceSharder (pad at the end) and gathers before the output projections.
    import tensorrt_llm._torch.visual_gen.utils as visual_gen_utils

    num_gen = _joint_plan(**layout).num_gen_tokens
    gen = torch.Generator().manual_seed(3)
    stream = torch.randn(1, num_gen, 6, generator=gen)
    # Rotary rows carrying their own global token index.
    rows = torch.arange(num_gen, dtype=torch.float32).view(1, num_gen, 1, 1).expand(-1, -1, 1, 4)
    sharders = [SequenceSharder(size=world_size, rank=r, group=None) for r in range(world_size)]
    shards = [s.shard(stream, dim=1, pad_to_multiple=True) for s in sharders]
    row_shards = [s.shard(rows, dim=1, pad_to_multiple=True) for s in sharders]
    padded_len = num_gen + (-num_gen % world_size)
    for rank, (shard, row_shard) in enumerate(zip(shards, row_shards, strict=True)):
        local = padded_len // world_size
        assert shard.shape == (1, local, 6) and row_shard.shape[1] == local
        start = rank * local
        real = max(0, min(local, num_gen - start))
        # Each rank's token rows and rotary rows are the same global tokens.
        assert torch.equal(shard[:, :real], stream[:, start : start + real])
        assert torch.equal(
            row_shard[0, :real, 0, 0], torch.arange(start, start + real, dtype=torch.float32)
        )
        assert torch.count_nonzero(shard[:, real:]) == 0

    def all_gather(parts, tensor, group=None):
        assert group is None
        for part, shard in zip(parts, shards, strict=True):
            part.copy_(shard)

    monkeypatch.setattr(visual_gen_utils.dist, "all_gather", all_gather)
    for rank, sharder in enumerate(sharders):
        gathered = sharder.gather(shards[rank], dim=1, unpad_to=num_gen)
        assert torch.equal(gathered, stream)


def _joint_cpu_model():
    """Reduced CPU joint transformer (4 query / 2 KV heads) with the validated policy."""
    torch.manual_seed(0)
    model = Cosmos3VFMTransformer(
        _model_config(_reduced_multiview_config(multiview=_joint_multiview_block()))
    )
    model.multiview_attention = parse_multiview_attention_policy(
        _root_config(), model.multiview_rig
    )
    return model


class _FakeTextTower:
    """Per-layer caption K/V ``[V, S, H_kv, D]`` of the reduced model, input independent."""

    def __init__(self, num_layers, kv_heads, head_dim):
        self.shape = (num_layers, kv_heads, head_dim)

    def __call__(self, text_ids, text_mask, freqs, timestep=None):
        num_layers, kv_heads, head_dim = self.shape
        k = torch.ones(text_ids.shape[0], text_ids.shape[1], kv_heads, head_dim)
        return [(k, k.clone()) for _ in range(num_layers)]


def _cache_joint_sample(model, sharder):
    """Validate the LiDAR items and cache the joint plan and rotary table under ``sharder``."""
    model.sharder = sharder
    model.reset_cache()
    lidar_latents = torch.zeros(2, 1, 128, 3, 2, 3)  # control, target: 3 sweeps of 2 x 3 cells
    lidar_items = model._check_lidar_forward(lidar_latents, 1)
    caption_lens = (6, 4)
    text_ids = torch.ones(2, 6, dtype=torch.long)
    text_mask = torch.zeros_like(text_ids)
    for row, length in enumerate(caption_lens):
        text_mask[row, :length] = 1
    num_views, frames, hp, wp = 2, 2, 1, 2
    model._cache_multiview_text(
        text_ids,
        text_mask,
        num_views=num_views,
        T=num_views * frames,
        Hp=hp,
        Wp=wp,
        fps=30.0,
        num_control_items=1,
        share_vision_temporal_positions=True,
        hidden_states=torch.zeros(1, 48, num_views * frames, 2 * hp, 2 * wp),
        offload_context=lambda name: contextlib.nullcontext(),
        timestep=torch.tensor([0.5]),
        lidar_items=lidar_items,
    )
    return lidar_items, model.cached_multiview_plan, model.cached_freqs_gen


@pytest.mark.cpu_only
@pytest.mark.parametrize("world_size", [2, 4])
def test_joint_lidar_items_are_accepted_and_cached_alike_under_an_active_sharder(
    monkeypatch, world_size
):
    # The LiDAR check accepts the items with an active sharder, and the cached plan and rotary
    # table cover the whole joint stream. The cache does not read the sharder; that the forward
    # hands this global plan and the matching rotary rows to the layers of every rank is
    # TestJointForward's simulated-rank forward test.
    model = _joint_cpu_model()
    # The reduced config's 2 KV heads of dimension 8; the caption K/V do not enter the plan.
    monkeypatch.setattr(
        model.language_model, "forward", _FakeTextTower(len(model.gen_layers), 2, 8)
    )
    single_items, single_plan, single_freqs = _cache_joint_sample(
        model, SequenceSharder(size=1, rank=0, group=None)
    )
    # 2 cameras x 2 frames x 2 tokens x (control, target), then 2 LiDAR items of 3 x 6 tokens.
    assert single_plan.num_camera_tokens == 16
    assert single_plan.num_gen_tokens == 16 + 2 * 3 * 6
    assert single_plan.lidar is not None and single_plan.lidar.num_items == 2
    # The rotary table covers the whole joint stream, LiDAR rows last.
    assert single_freqs[0].shape[1] == single_plan.num_gen_tokens
    single_mask = _plan_mask(single_plan)
    for rank in range(world_size):
        items, plan, freqs = _cache_joint_sample(
            model, SequenceSharder(size=world_size, rank=rank, group=None)
        )
        assert items == single_items
        assert plan.num_gen_tokens == single_plan.num_gen_tokens
        assert plan.num_caption_tokens == single_plan.num_caption_tokens
        assert plan.lidar == single_plan.lidar
        assert torch.equal(_plan_mask(plan), single_mask)
        for actual, expected in zip(freqs, single_freqs, strict=True):
            assert torch.equal(actual, expected)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "mapping_kwargs,error,match",
    [
        # The reduced config has 4 query and 2 KV heads.
        (dict(world_size=4, ulysses_size=4), ValueError, "divisible by ulysses_size"),
        (dict(world_size=8, cfg_size=2, ulysses_size=4), ValueError, "divisible by ulysses_size"),
        (dict(world_size=2, tp_size=2), NotImplementedError, "tensor parallelism"),
        (dict(world_size=2, ring_size=2), NotImplementedError, "context parallelism"),
        (dict(world_size=2, attn2d_row_size=2), NotImplementedError, "context parallelism"),
        (dict(world_size=3, cfg_size=3), ValueError, "cfg_size 1 or 2"),
        (dict(world_size=4, cfg_size=4), ValueError, "cfg_size 1 or 2"),
    ],
)
def test_joint_transformer_rejects_the_unsupported_parallel_layouts(mapping_kwargs, error, match):
    model_config = _model_config(_reduced_multiview_config(multiview=_joint_multiview_block()))
    # No process group: the mapping only carries the sizes.
    model_config.visual_gen_mapping = VisualGenMapping(rank=0, **mapping_kwargs)
    with pytest.raises(error, match=match):
        Cosmos3VFMTransformer(model_config)


@pytest.mark.cpu_only
@pytest.mark.parametrize("conditional", [True, False])
def test_joint_cfg_parallel_runs_one_branch_and_combines_like_one_gpu(monkeypatch, conditional):
    import tensorrt_llm._torch.visual_gen.pipeline as pipeline_module

    state = _joint_state(2)
    kwargs = _velocity_kwargs(lidar=_lidar_layout(1))
    timestep = torch.tensor([[500.0]])
    branches = [("cond", _text(2)), ("uncond", _text(5))]
    single_pipeline = _joint_stub_pipeline()
    single = single_pipeline.guided_velocity(
        state, timestep, branches, guidance=3.0, step_index=4, **kwargs
    )
    reference = {
        name: _joint_stub_pipeline().branch_velocity(
            state, timestep, text, branch=name, step_index=4, **kwargs
        )
        for name, text in branches
    }
    own = "cond" if conditional else "uncond"
    gathers = []

    def all_gather(outputs, tensor, group=None):
        # CFG rank 0 holds the conditional velocity, rank 1 the unconditional one.
        assert torch.equal(tensor, reference[own])
        gathers.append(group)
        for output, name in zip(outputs, ("cond", "uncond"), strict=True):
            output.copy_(tensor if name == own else reference[name])

    monkeypatch.setattr(pipeline_module.dist, "all_gather", all_gather)
    pipeline = _joint_stub_pipeline()
    pipeline.pipeline_config.visual_gen_mapping = SimpleNamespace(
        cfg_size=2, is_cfg_conditional=conditional, cfg_group="cfg-group", seq_size=1
    )
    out = pipeline.guided_velocity(state, timestep, branches, guidance=3.0, step_index=4, **kwargs)
    assert gathers == ["cfg-group"]
    # The rank runs only its own caption branch, with the LiDAR inputs of the single-GPU call.
    (call,) = pipeline.transformer.calls
    assert torch.equal(call["text_ids"], dict(branches)[own].text_ids)
    single_call = single_pipeline.transformer.calls[0]
    assert torch.equal(call["lidar_latents"], single_call["lidar_latents"])
    assert call["lidar_num_condition_sweeps"] == single_call["lidar_num_condition_sweeps"] == 1
    # Same combine expression over the whole joint vector, bitwise.
    assert torch.equal(out, single)
    cond, uncond = reference["cond"], reference["uncond"]
    assert torch.equal(out, uncond + 3.0 * (cond - uncond))
    # LiDAR control and clean sweep still get zero velocity.
    lidar_control, lidar_target = _split_joint(out)[2:]
    assert torch.equal(lidar_control, torch.zeros(_NUM_LIDAR))
    assert torch.count_nonzero(lidar_target.view(_LIDAR_ITEM)[:, :, :1]) == 0


def _joint_forward_stub(joint):
    """A pipeline whose ``forward_joint`` runs the real orchestration on stubbed components."""
    pipeline = _joint_stub_pipeline()
    pipeline._is_warmup = True
    pipeline._parallel_vae_enabled = False
    pipeline.guardrails_disabled = True
    pipeline.safety_checker = None
    pipeline.config_flow_shift = 1.0
    record = dict(guided=0, decode_views=[], decode_lidar=[], reset_cache=0)

    def reset_cache():
        record["reset_cache"] += 1

    pipeline.transformer = SimpleNamespace(
        multiview_rig=SimpleNamespace(camera_ids={FRONT: 0, LEFT: 1, RIGHT: 2}, num_embeddings=12),
        reset_cache=reset_cache,
        require_lidar_stream=lambda: SimpleNamespace(fps=joint.lidar.lidar_fps),
    )
    camera = joint.camera
    latent = (
        1,
        *multiview_latent_shape(len(camera.views), camera.num_frames, camera.height, camera.width),
    )
    sweeps = joint.lidar.num_lidar_sweeps

    def guided_velocity(state, timestep, branches, **kwargs):
        record["guided"] += 1
        return torch.zeros_like(state)

    def decode_views(latent_in, num_views, num_frames):
        record["decode_views"].append(latent_in.shape)
        return torch.zeros(1, num_views * num_frames, 2, 2, 3, dtype=torch.uint8)

    def decode_lidar(latent_in):
        record["decode_lidar"].append(latent_in.shape)
        return torch.ones(1, 3, latent_in.shape[2], 2, 2)

    stubs = dict(
        lidar_range_projection=lambda: "projection",
        build_joint_prompts=lambda request: (None, [[1, 2]], [[3]]),
        prepare_view_media=lambda request: (None, None),
        encode_views=lambda levels: torch.zeros(latent),
        load_lidar_inputs=lambda request: SimpleNamespace(
            frame_ids=torch.arange(sweeps), num_condition_sweeps=0
        ),
        encode_lidar_items=lambda inputs: [torch.zeros(1, 3, sweeps, 1, 2)] * 2,
        _text_inputs=lambda ids: ids,
        guided_velocity=guided_velocity,
        decode_views=decode_views,
        decode_lidar=decode_lidar,
    )
    for name, fn in stubs.items():
        object.__setattr__(pipeline, name, fn)
    return pipeline, record


@pytest.mark.cpu_only
@pytest.mark.parametrize("rank,decodes", [(0, True), (1, False)])
def test_only_the_decoding_ranks_decode_the_joint_sample(monkeypatch, rank, decodes):
    monkeypatch.setattr(Cosmos3MultiviewPipeline, "rank", property(lambda self: rank))
    params = _joint_params()
    params.num_inference_steps = 2
    joint = resolve_joint_lidar_request("", params, max_views=3, lidar_fps=10.0)
    pipeline, record = _joint_forward_stub(joint)
    out = pipeline.forward_joint(joint)
    # Every rank runs the whole denoise loop, then drops the caption cache.
    assert record["guided"] == 2 and record["reset_cache"] == 1
    if decodes:
        assert len(record["decode_views"]) == 1 and len(record["decode_lidar"]) == 1
        assert out.output.video is not None and out.lidar is not None
        sweeps = joint.lidar.num_lidar_sweeps
        # The LiDAR VAE decodes the final LiDAR target latent.
        assert record["decode_lidar"] == [(1, 3, sweeps, 1, 2)]
        assert tuple(out.lidar.shape) == (1, 3, sweeps, 2, 2)
        assert torch.equal(out.lidar_frame_ids, torch.arange(joint.lidar.num_lidar_sweeps))
    else:
        # A rank that does not decode runs neither VAE and returns no sample.
        assert record["decode_views"] == [] and record["decode_lidar"] == []
        assert out.output.video is None
        assert out.lidar is None and out.lidar_frame_ids is None
        with pytest.raises(RuntimeError, match="no LiDAR clip"):
            out.lidar_range_view()


class _StopDenoise(Exception):
    pass


def _joint_prepare_stub(monkeypatch):
    """``_joint_forward_stub`` that logs, in order, the media agreement, the camera and LiDAR
    encodes and the caption inputs, and stops at the first denoise step."""
    params = _joint_params()
    params.num_inference_steps = 2
    joint = resolve_joint_lidar_request("", params, max_views=3, lidar_fps=10.0)
    pipeline, record = _joint_forward_stub(joint)
    events = []

    def synchronize(exc):
        # No process group: the helper re-raises a local error.
        events.append(("agree", exc))
        if exc is not None:
            raise exc

    monkeypatch.setattr(f"{_PIPELINE_MODULE}.synchronize_media_prepare_status", synchronize)
    for name in ("encode_views", "encode_lidar_items", "_text_inputs"):

        def logged(arg, name=name, inner=getattr(pipeline, name)):
            events.append(name)
            return inner(arg)

        object.__setattr__(pipeline, name, logged)

    def stop(*args, **kwargs):
        raise _StopDenoise()

    object.__setattr__(pipeline, "guided_velocity", stop)
    return joint, pipeline, record, events


_JOINT_ENCODE_EVENTS = [
    "encode_views",
    "encode_views",
    "encode_lidar_items",
    "_text_inputs",
    "_text_inputs",
]


@pytest.mark.cpu_only
def test_forward_joint_encodes_inside_the_agreement(monkeypatch):
    joint, pipeline, record, events = _joint_prepare_stub(monkeypatch)
    with pytest.raises(_StopDenoise):
        pipeline.forward_joint(joint)
    # The camera, then LiDAR, encodes and both caption inputs run before the agreement.
    assert events == [*_JOINT_ENCODE_EVENTS, ("agree", None)]
    assert record["reset_cache"] == 1


@pytest.mark.cpu_only
@pytest.mark.parametrize("failing", ["encode_views", "encode_lidar_items", "_text_inputs"])
def test_forward_joint_local_encode_failure_goes_through_the_agreement(monkeypatch, failing):
    joint, pipeline, record, events = _joint_prepare_stub(monkeypatch)
    error = torch.cuda.OutOfMemoryError(f"{failing} OOM")

    def fail(arg):
        raise error

    object.__setattr__(pipeline, failing, fail)
    with pytest.raises(torch.cuda.OutOfMemoryError) as info:
        pipeline.forward_joint(joint)
    assert info.value is error
    # Every rank learns of the failure before the transformer collectives.
    assert [event for event in events if isinstance(event, tuple)] == [("agree", error)]
    assert record["guided"] == 0


@pytest.mark.cpu_only
@pytest.mark.parametrize("fail_at", [0, 1])
def test_forward_joint_drops_the_caption_cache_when_denoising_fails(fail_at):
    params = _joint_params()
    params.num_inference_steps = 2
    joint = resolve_joint_lidar_request("", params, max_views=3, lidar_fps=10.0)
    pipeline, record = _joint_forward_stub(joint)
    calls = []

    def guided_velocity(state, timestep, branches, **kwargs):
        calls.append(timestep)
        if len(calls) > fail_at:
            raise RuntimeError("velocity failed")
        return torch.zeros_like(state)

    object.__setattr__(pipeline, "guided_velocity", guided_velocity)
    with pytest.raises(RuntimeError, match="velocity failed"):
        pipeline.forward_joint(joint)
    assert len(calls) == fail_at + 1
    assert record["reset_cache"] == 1


@pytest.mark.cpu_only
@pytest.mark.parametrize("failing", ["build_joint_prompts", "view_ids"])
def test_forward_joint_prompt_and_view_id_failures_go_through_the_agreement(monkeypatch, failing):
    joint, pipeline, record, events = _joint_prepare_stub(monkeypatch)
    error = torch.cuda.OutOfMemoryError(f"{failing} OOM")

    def fail(*args, **kwargs):
        raise error

    if failing == "build_joint_prompts":
        # Caption tokenization fails on this rank only.
        object.__setattr__(pipeline, "build_joint_prompts", fail)
    else:
        # The host rig view ids (readable on the host) whose device copy fails.
        monkeypatch.setattr(
            f"{_PIPELINE_MODULE}.rig_view_ids",
            lambda *args: SimpleNamespace(tolist=rig_view_ids(*args).tolist, to=fail),
        )
    with pytest.raises(torch.cuda.OutOfMemoryError) as info:
        pipeline.forward_joint(joint)
    assert info.value is error
    # Every rank learns of the failure before any encode or transformer collective.
    assert events == [("agree", error)]
    assert record["guided"] == 0


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "failing", ["initial_joint_state", "flow_unipc_schedule", "lidar_condition_mask"]
)
def test_forward_joint_initial_state_failure_goes_through_the_agreement(monkeypatch, failing):
    joint, pipeline, record, events = _joint_prepare_stub(monkeypatch)
    error = torch.cuda.OutOfMemoryError(f"{failing} OOM")

    def fail(*args, **kwargs):
        raise error

    if failing == "initial_joint_state":
        # The camera + LiDAR initial state (noise and device copies) fails on this rank only.
        object.__setattr__(pipeline, failing, fail)
    else:
        # The schedule, or the LiDAR denoise layout, fails on this rank only.
        monkeypatch.setattr(f"{_PIPELINE_MODULE}.{failing}", fail)
    with pytest.raises(torch.cuda.OutOfMemoryError) as info:
        pipeline.forward_joint(joint)
    assert info.value is error
    # Every rank learns of the failure, after the encodes, before any denoise step.
    assert events == [*_JOINT_ENCODE_EVENTS, ("agree", error)]
    assert record["guided"] == 0 and record["reset_cache"] == 0


@pytest.mark.cpu_only
def test_forward_joint_releases_the_host_inputs_before_denoising(monkeypatch):
    # As for a camera-only request, the per-camera pixels and the LiDAR range clips (host
    # memory) are freed before the first denoise step, and so are the LiDAR VAE latents (device
    # memory), whose values the joint state holds; the source frame IDs are kept.
    monkeypatch.setattr(Cosmos3MultiviewPipeline, "rank", property(lambda self: 0))
    params = _joint_params()
    params.num_inference_steps = 1
    joint = resolve_joint_lidar_request("", params, max_views=3, lidar_fps=10.0)
    pipeline, record = _joint_forward_stub(joint)
    frame_ids = torch.arange(joint.lidar.num_lidar_sweeps)
    host = []
    latents = []

    def prepare_view_media(request):
        control, target = torch.zeros(4), torch.zeros(4)
        host.extend([weakref.ref(control), weakref.ref(target)])
        return [control], [target]

    def load_lidar_inputs(request):
        control = torch.zeros(4)
        host.append(weakref.ref(control))
        return SimpleNamespace(control=control, frame_ids=frame_ids, num_condition_sweeps=0)

    def encode_lidar_items(lidar_inputs):
        items = [torch.zeros(1, 3, joint.lidar.num_lidar_sweeps, 1, 2) for _ in range(2)]
        latents.extend(weakref.ref(item) for item in items)
        return items

    alive = []

    def guided_velocity(state, timestep, branches, **kwargs):
        alive.append([ref() is not None for ref in host + latents])
        return torch.zeros_like(state)

    for name, fn in [
        ("prepare_view_media", prepare_view_media),
        ("load_lidar_inputs", load_lidar_inputs),
        ("encode_lidar_items", encode_lidar_items),
        ("guided_velocity", guided_velocity),
    ]:
        object.__setattr__(pipeline, name, fn)
    gc.collect()
    gc.disable()
    try:
        out = pipeline.forward_joint(joint)
    finally:
        gc.enable()
    assert len(host) == 3 and len(latents) == 2
    assert alive == [[False] * 5]
    assert out.lidar_frame_ids is frame_ids


@pytest.mark.cpu_only
def test_forward_joint_reads_no_checkpoint_file(monkeypatch):
    # The LiDAR inputs and the output take the range projection read with the LiDAR VAE at
    # load time: no rank reads the LiDAR VAE config during a request.
    monkeypatch.setattr(Cosmos3MultiviewPipeline, "rank", property(lambda self: 0))
    params = _joint_params()
    params.num_inference_steps = 1
    joint = resolve_joint_lidar_request("", params, max_views=3, lidar_fps=10.0)
    pipeline, record = _joint_forward_stub(joint)
    # The real projection accessor and LiDAR input load, on the projection loaded with the VAE.
    for name in ("lidar_range_projection", "load_lidar_inputs"):
        object.__delattr__(pipeline, name)
    projection = LidarRangeProjection.from_config({})
    pipeline._lidar_range_projection = projection
    monkeypatch.setattr(f"{_PIPELINE_MODULE}.LidarRangeProjection.from_pretrained", _no_config_read)
    loaded = []

    def load_joint_lidar_inputs(request, range_projection):
        loaded.append(range_projection)
        frame_ids = torch.arange(joint.lidar.num_lidar_sweeps)
        return SimpleNamespace(frame_ids=frame_ids, num_condition_sweeps=0)

    monkeypatch.setattr(f"{_PIPELINE_MODULE}.load_joint_lidar_inputs", load_joint_lidar_inputs)
    out = pipeline.forward_joint(joint)
    assert len(loaded) == 1 and loaded[0] is projection
    assert out.lidar_range_projection is projection
    assert record["guided"] == 1 and out.lidar is not None


@pytest.mark.cpu_only
def test_forward_joint_failed_encode_frees_its_tensors_without_the_cycle_collector():
    # Once the caller drops the raised error, the tensors held by the frames of its traceback
    # are freed by reference counting alone: no frame of forward_joint or of the agreement
    # keeps the error in a reference cycle.
    joint = resolve_joint_lidar_request("", _joint_params(), max_views=3, lidar_fps=10.0)
    pipeline, record = _joint_forward_stub(joint)
    workspaces = []

    def encode_views(levels):
        workspace = torch.empty(16)
        workspaces.append(weakref.ref(workspace))
        raise torch.cuda.OutOfMemoryError("encode OOM")

    object.__setattr__(pipeline, "encode_views", encode_views)
    gc.collect()
    gc.disable()
    try:
        try:
            pipeline.forward_joint(joint)
        except torch.cuda.OutOfMemoryError:
            pass
        assert len(workspaces) == 1
        assert workspaces[0]() is None
    finally:
        gc.enable()
    assert record["guided"] == 0


@pytest.mark.cpu_only
@pytest.mark.parametrize("denoise_fails", [False, True], ids=["completes", "denoise_fails"])
def test_forward_joint_drops_the_caption_cache_of_every_transformer_instance(
    monkeypatch, denoise_fails
):
    # With quant_config.ignore_steps the BF16 instance runs the ignored steps (here step 0)
    # and the quantized one the others; both hold a caption cache that the request drops.
    monkeypatch.setattr(Cosmos3MultiviewPipeline, "rank", property(lambda self: 0))
    params = _joint_params()
    params.num_inference_steps = 2
    joint = resolve_joint_lidar_request("", params, max_views=3, lidar_fps=10.0)
    pipeline, record = _joint_forward_stub(joint)
    resets = {"quantized": 0, "bf16": 0}

    def variant(name):
        def reset_cache():
            resets[name] += 1

        return SimpleNamespace(**{**vars(pipeline.transformer), "reset_cache": reset_cache})

    quantized, bf16 = variant("quantized"), variant("bf16")
    pipeline.transformer = quantized
    pipeline._transformer_quant_dispatchers = {
        "transformer": _StubQuantDispatcher({"quantized": quantized, "bf16": bf16}, {0})
    }
    if denoise_fails:
        # Fails at step 1, on the quantized instance, after the BF16 one ran step 0.
        def guided_velocity(state, timestep, branches, **kwargs):
            record["guided"] += 1
            if record["guided"] == 2:
                raise RuntimeError("velocity failed")
            return torch.zeros_like(state)

        object.__setattr__(pipeline, "guided_velocity", guided_velocity)
        with pytest.raises(RuntimeError, match="velocity failed"):
            pipeline.forward_joint(joint)
    else:
        pipeline.forward_joint(joint)
    assert record["guided"] == 2
    assert resets == {"quantized": 1, "bf16": 1}


# ---------------------------------------------------------------------------
# CUDA-graph key and runner of the joint forward (CPU)
# ---------------------------------------------------------------------------

_LIDAR_SWEEPS_KEY = "lidar_num_condition_sweeps"


def _graph_key_runner(model):
    runner = CUDAGraphRunner(CUDAGraphRunnerConfig(use_cuda_graph=True))
    model.register_cuda_graph_extra_key_fns(runner)
    return runner


def _graph_key_inputs(lidar_items=2, **extra):
    """One camera with its control, as the multiview pipeline calls the joint forward."""
    hidden = torch.zeros(1, 48, 2, 4, 6)
    mask = torch.ones(1, 1, 2, 1, 1)
    mask[:, :, 0] = 0
    text_ids = torch.ones(1, 9, dtype=torch.long)
    inputs = dict(
        hidden_states=hidden,
        timestep=torch.tensor([0.993]),
        raw_timestep=torch.tensor([993]),
        text_ids=text_ids,
        text_mask=torch.ones_like(text_ids),
        video_shape=(2, 4, 6),
        fps=30.0,
        noisy_frame_mask=mask,
        control_latents=torch.zeros_like(hidden),
        view_ids=torch.tensor([0]),
    )
    if lidar_items:
        inputs["lidar_latents"] = torch.zeros(lidar_items, *_GPU_LIDAR_ITEM)
    return {**inputs, **extra}


def test_condition_sweeps_change_the_joint_graph_key():
    runner = _graph_key_runner(_joint_cpu_model())
    inputs = {p: _graph_key_inputs(**{_LIDAR_SWEEPS_KEY: p}) for p in (0, 1, 3)}
    keys = {p: runner.get_graph_key(**call) for p, call in inputs.items()}
    shapes = {runner._get_tensor_shape_key(**call) for call in inputs.values()}
    assert len(shapes) == 1  # equal tensor shapes ...
    assert len(set(keys.values())) == 3  # ... three graphs
    for p, key in keys.items():
        assert dict(key)[_LIDAR_SWEEPS_KEY] == p
    # The forward's default (no clean sweep) keys like an explicit 0.
    assert runner.get_graph_key(**_graph_key_inputs()) == keys[0]
    # The LiDAR item count is in the key through the lidar_latents shape.
    assert runner.get_graph_key(**_graph_key_inputs(lidar_items=3)) != keys[0]


@pytest.mark.parametrize(
    "value", [[1], torch.tensor(1), 1.0, True], ids=["list", "tensor", "float", "bool"]
)
def test_non_int_condition_sweeps_are_rejected_by_the_graph_key(value):
    runner = _graph_key_runner(_joint_cpu_model())
    with pytest.raises(ValueError, match="lidar_num_condition_sweeps must be an int"):
        runner.get_graph_key(**_graph_key_inputs(**{_LIDAR_SWEEPS_KEY: value}))


def test_without_the_condition_sweeps_key_two_prefixes_would_share_one_graph():
    # Negative control: the clean prefix changes no tensor shape, so without its key part the
    # two requests below get one key, while the computation they need differs (the timestep
    # embedding skips the clean sweeps; replay == eager on the GPU is TestJointCudaGraph).
    runner = _graph_key_runner(_joint_cpu_model())
    runner._extra_key_fns.pop(_LIDAR_SWEEPS_KEY)
    first, second = (_graph_key_inputs(**{_LIDAR_SWEEPS_KEY: p}) for p in (0, 1))
    assert runner.get_graph_key(**first) == runner.get_graph_key(**second)
    hidden = 8
    stub = SimpleNamespace(
        lidar_stream=SimpleNamespace(tokens_per_frame=2),
        lidar_proj_in=torch.nn.Linear(3, hidden),
        rig_view_embed=_rig_table(hidden=hidden, dtype=torch.float32),
        multiview_rig=SimpleNamespace(lidar_id=11),
    )
    lidar_latents = torch.randn(2, *_LIDAR_ITEM)
    time_embed = torch.ones(1, hidden)
    embed = Cosmos3VFMTransformer._embed_lidar_items
    with torch.no_grad():
        tokens = [embed(stub, lidar_latents, time_embed, p, torch.float32) for p in (0, 1)]
    assert tokens[0].shape == tokens[1].shape
    assert not torch.equal(tokens[0], tokens[1])


@pytest.mark.parametrize("passed_sweeps", [False, True], ids=["default", "explicit_0"])
def test_camera_only_graph_key_is_unchanged_by_the_lidar_key(passed_sweeps):
    # Without LiDAR items the key has no LiDAR part: it is the key of the camera-only
    # registration, i.e. that of a runner without the condition-sweeps key function.
    model = _joint_cpu_model()
    inputs = _graph_key_inputs(lidar_items=0)
    if passed_sweeps:
        inputs[_LIDAR_SWEEPS_KEY] = 0
    key = _graph_key_runner(model).get_graph_key(**inputs)
    camera_only = _graph_key_runner(model)
    camera_only._extra_key_fns.pop(_LIDAR_SWEEPS_KEY)
    assert key == camera_only.get_graph_key(**inputs)
    # Key parts are named by a str (key callbacks) or a _TensorKeyName (tensor shapes).
    names = [part.name if isinstance(part, _TensorKeyName) else part for part, _ in key]
    assert all(isinstance(name, str) for name in names)
    assert not any(name.startswith("lidar") for name in names)
    # A checkpoint without the LiDAR stream keys camera requests alike.
    camera_model = Cosmos3VFMTransformer(_model_config(_reduced_multiview_config()))
    camera_model.multiview_attention = model.multiview_attention
    assert _graph_key_runner(camera_model).get_graph_key(**inputs) == key


def test_multiview_runner_returns_the_lidar_velocity_on_capture_and_replay(monkeypatch):
    model = _joint_cpu_model()
    runner = Cosmos3MultiviewCUDAGraphRunner(
        CUDAGraphRunnerConfig(use_cuda_graph=True), transformer=model
    )
    model.register_cuda_graph_extra_key_fns(runner)
    captures, replays = [], []

    # Stand-ins for the base runner's graph: the capture keeps the output tuple of the wrapped
    # forward as the graph outputs, and a replay returns them.
    def fake_capture(self, key, fn, args, kwargs):
        captures.append(key)
        self.graphs[key] = SimpleNamespace(reset=lambda: None)
        self.graph_outputs[key] = fn(*args, **kwargs)

    def fake_replay(self, key, args, kwargs):
        replays.append(key)
        return self.graph_outputs[key]

    monkeypatch.setattr(CUDAGraphRunner, "capture", fake_capture)
    monkeypatch.setattr(CUDAGraphRunner, "replay", fake_replay)
    video = torch.randn(1, 48, 2, 4, 6)
    lidar = torch.randn(*_GPU_LIDAR_ITEM)

    def forward(**kwargs):
        joint = kwargs.get("lidar_latents") is not None
        return TransformerOutput(video=video, image=video, lidar=lidar if joint else None)

    graphed = runner.wrap(forward)
    joint_inputs = _graph_key_inputs(**{_LIDAR_SWEEPS_KEY: 1})
    for _ in range(2):  # capture (then replay), then replay only
        out = graphed(**joint_inputs)
        assert isinstance(out, TransformerOutput)
        assert out.video is video and out.image is video and out.lidar is lidar
        assert out.audio is None and out.action is None
    assert len(captures) == 1 and len(replays) == 2
    # A camera-only call: its own graph, no LiDAR velocity.
    out = graphed(**_graph_key_inputs(lidar_items=0))
    assert out.video is video and out.lidar is None
    assert len(captures) == 2 and len(set(captures)) == 2


# ---------------------------------------------------------------------------
# Joint transformer forward (GPU, reduced random-weight model)
# ---------------------------------------------------------------------------

# Reduced LiDAR stream: a 32 x 48 range view -> 2 x 3 latent cells per sweep, 4 sweeps.
_GPU_SWEEPS = 4
_GPU_LIDAR_ITEM = (1, 128, _GPU_SWEEPS, 2, 3)


def _joint_multiview_block():
    block = _lidar_multiview_block()
    block["lidar"] = {
        "fps": 10.0,
        "temporal_compression_factor": 1,
        "latent_channels": 128,
        "spatial_compression": [16, 16],
        "range_projection": {"native_height": 32, "model_width": 48},
    }
    return block


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
class TestJointForward:
    @staticmethod
    def _model(num_hidden_layers=2):
        torch.manual_seed(0)
        model = _cuda_bf16_model(
            _reduced_multiview_config(
                multiview=_joint_multiview_block(), num_hidden_layers=num_hidden_layers
            )
        )
        model.multiview_attention = parse_multiview_attention_policy(
            _root_config(), model.multiview_rig
        )
        with torch.no_grad():
            for name, param in model.named_parameters():
                if "norm" in name and name.endswith(".weight"):
                    param.fill_(1.0)
                else:
                    param.normal_(0.0, 0.05)
        model.post_load_weights()
        return model

    @staticmethod
    def _inputs():
        torch.manual_seed(1)
        hs = torch.randn(1, 48, 2, 4, 6, device="cuda", dtype=torch.bfloat16)
        mask = torch.ones(1, 1, 2, 1, 1, device="cuda", dtype=torch.bfloat16)
        mask[:, :, 0] = 0
        text_ids = torch.randint(1, 64, (1, 9), device="cuda")
        raw_timestep = torch.tensor([993], device="cuda")
        lidar = torch.randn(2, *_GPU_LIDAR_ITEM, device="cuda", dtype=torch.bfloat16)
        return dict(
            hidden_states=hs,
            timestep=raw_timestep / 1000,
            raw_timestep=raw_timestep,
            text_ids=text_ids,
            text_mask=torch.ones_like(text_ids),
            video_shape=(2, 4, 6),
            fps=30.0,
            noisy_frame_mask=mask,
            control_latents=[torch.randn_like(hs)],
            view_ids=torch.tensor([0]),
            lidar_latents=lidar,
            lidar_num_condition_sweeps=0,
        )

    @staticmethod
    def _run(model, inputs):
        model.reset_cache()
        with torch.inference_mode():
            return model(**inputs)

    def test_forward_rejects_listed_lidar_items(self):
        model = self._model(num_hidden_layers=1)
        inputs = self._inputs()
        listed = list(inputs["lidar_latents"])
        with pytest.raises(ValueError, match="one \\[num_items, 1, C, S, h, w\\] tensor"):
            self._run(model, {**inputs, "lidar_latents": listed})

    def test_forward_returns_the_lidar_target_velocity(self):
        model = self._model()
        inputs = self._inputs()
        out = self._run(model, inputs)
        assert out.video.shape == inputs["hidden_states"].shape
        assert out.lidar.shape == _GPU_LIDAR_ITEM
        assert torch.isfinite(out.lidar.float()).all()
        # One camera with LiDAR runs the decomposed multiview attention.
        assert model.cached_multiview_plan is not None
        # The clean prefix changes the timestep embedding of the target's first sweep.
        prefixed = self._run(model, {**inputs, "lidar_num_condition_sweeps": 1})
        assert not torch.equal(prefixed.lidar, out.lidar)

    def test_lidar_projections_round_like_one_2d_gemm(self):
        # The reference projects its packed [N, C] tokens with one 2D GEMM; both LiDAR
        # projections must read contiguous tokens and give that 2D GEMM's bits.
        model = self._model(num_hidden_layers=1)
        calls = []

        def record(module, args, out):
            # Checked on the input itself: a clone of a non-dense view is contiguous.
            assert args[0].is_contiguous()
            calls.append((module, args[0].clone(), out.clone()))

        hooks = [
            model.lidar_proj_in.register_forward_hook(record),
            model.lidar_proj_out.register_forward_hook(record),
        ]
        try:
            self._run(model, self._inputs())
        finally:
            for hook in hooks:
                hook.remove()
        modules = [module for module, _, _ in calls]
        assert modules == [model.lidar_proj_in] * 2 + [model.lidar_proj_out]
        for module, tokens, out in calls:
            assert tokens.is_contiguous()
            with torch.inference_mode():
                flat = torch.nn.functional.linear(
                    tokens.reshape(-1, tokens.shape[-1]), module.weight, module.bias
                )
            assert torch.equal(out, flat.view_as(out))

    def test_one_layer_reach_of_the_controls_is_their_own_stream(self):
        # One layer: an output token depends only on its own token and the keys it reads; the
        # controls are excluded from the cross-view pass.
        model = self._model(num_hidden_layers=1)
        inputs = self._inputs()
        reference = self._run(model, inputs)
        lidar = inputs["lidar_latents"].clone()
        lidar[0, :, :, 2] += 4.0  # the control's third sweep
        perturbed = self._run(model, {**inputs, "lidar_latents": lidar})
        assert torch.equal(perturbed.video, reference.video)
        assert not torch.equal(perturbed.lidar, reference.lidar)
        camera_control = inputs["control_latents"][0].clone()
        camera_control[:, :, 1] += 4.0
        perturbed = self._run(model, {**inputs, "control_latents": [camera_control]})
        assert torch.equal(perturbed.lidar, reference.lidar)
        assert not torch.equal(perturbed.video, reference.video)

    def test_lidar_target_and_camera_target_read_each_other(self):
        model = self._model(num_hidden_layers=1)
        inputs = self._inputs()
        reference = self._run(model, inputs)
        lidar = inputs["lidar_latents"].clone()
        lidar[1] += 4.0  # the target
        perturbed = self._run(model, {**inputs, "lidar_latents": lidar})
        assert not torch.equal(perturbed.video, reference.video)
        hs = inputs["hidden_states"].clone()
        hs += 4.0
        perturbed = self._run(model, {**inputs, "hidden_states": hs})
        assert not torch.equal(perturbed.lidar, reference.lidar)

    @pytest.mark.parametrize("world_size", [2, 4, 5])
    def test_ulysses_ranks_shard_the_whole_joint_stream_and_slice_lidar_globally(
        self, monkeypatch, world_size
    ):
        # Ulysses ranks simulated in one process. The generation layers are replaced by a
        # token-local stand-in (its output row is a function of the input row and the rotary
        # row only), so a rank's layer output depends on its own shard alone and the
        # all-gather can be served from the shards of the other simulated ranks. Each rank's
        # layers must see the block of the single-process joint stream [camera | LiDAR] and of
        # its rotary rows, the global plan and length; the gathered outputs must equal the
        # single-process camera and LiDAR velocities. 24 camera + 48 LiDAR tokens: world size 5
        # pads the stream, and the LiDAR items straddle rank boundaries for every world size.
        import tensorrt_llm._torch.visual_gen.utils as visual_gen_utils

        model = self._model()
        inputs = self._inputs()
        seen = []

        class TokenLocalLayer(torch.nn.Module):
            def forward(
                self,
                hidden,
                k_und,
                v_und,
                freqs,
                *,
                timestep=None,
                real_text_lens=None,
                global_generated_seq_len=None,
                multiview_plan=None,
                kv_destination=None,
            ):
                cos, sin = freqs
                seen.append(
                    dict(
                        hidden=hidden.clone(),
                        cos=cos.clone(),
                        sin=sin.clone(),
                        plan=multiview_plan,
                        global_len=global_generated_seq_len,
                    )
                )
                # Elementwise only (no reduction), so a row rounds alike in any shard shape.
                rows = (cos - 2 * sin)[:, :, 0, :].to(hidden.dtype)  # [1, S, D]
                return hidden + rows.repeat(1, 1, hidden.shape[-1] // rows.shape[-1])

        model.gen_layers = torch.nn.ModuleList(TokenLocalLayer() for _ in model.gen_layers)

        model.sharder = SequenceSharder(size=1, rank=0, group=None)
        single = self._run(model, inputs)
        single_plan = model.cached_multiview_plan
        stream, cos, sin = (seen[0][key] for key in ("hidden", "cos", "sin"))
        num_gen = stream.shape[1]
        assert num_gen == single_plan.num_gen_tokens == 24 + 48
        assert cos.shape[1] == num_gen
        assert num_gen % 5 != 0  # the padding case is exercised
        local = -(-num_gen // world_size)

        def block(tensor, rank):
            padded = torch.cat(
                [tensor, tensor.new_zeros(1, local * world_size - num_gen, *tensor.shape[2:])],
                dim=1,
            )
            return padded[:, rank * local : (rank + 1) * local]

        class Gathered(Exception):
            pass

        state = {}
        shards = {}

        def stop_at_gather(parts, tensor, group=None):
            shards[state["rank"]] = tensor.clone()
            raise Gathered

        def serve_gather(parts, tensor, group=None):
            assert group is None and len(parts) == world_size
            assert tensor.shape == shards[state["rank"]].shape
            for part, rank in zip(parts, range(world_size), strict=True):
                part.copy_(shards[rank])

        # Each rank up to its gather: what its layers see, and its output shard.
        monkeypatch.setattr(visual_gen_utils.dist, "all_gather", stop_at_gather)
        for rank in range(world_size):
            seen.clear()
            state["rank"] = rank
            model.sharder = SequenceSharder(size=world_size, rank=rank, group=None)
            with pytest.raises(Gathered):
                self._run(model, inputs)
            first = seen[0]
            assert torch.equal(first["hidden"], block(stream, rank))
            assert torch.equal(first["cos"], block(cos, rank))
            assert torch.equal(first["sin"], block(sin, rank))
            for layer in seen:
                assert layer["global_len"] == num_gen
                plan = layer["plan"]
                assert plan.num_gen_tokens == num_gen and plan.lidar == single_plan.lidar
                assert plan.caption_lens == single_plan.caption_lens
                groups = plan.same_view_groups + plan.cross_view_groups
                single_groups = single_plan.same_view_groups + single_plan.cross_view_groups
                assert len(groups) == len(single_groups)
                for group, single_group in zip(groups, single_groups, strict=True):
                    assert torch.equal(group.query_index, single_group.query_index)
                    assert torch.equal(group.key_index, single_group.key_index)
            assert shards[rank].shape[1] == local

        # Each rank after the gather: the camera and LiDAR target velocities of one process.
        monkeypatch.setattr(visual_gen_utils.dist, "all_gather", serve_gather)
        for rank in range(world_size):
            state["rank"] = rank
            model.sharder = SequenceSharder(size=world_size, rank=rank, group=None)
            out = self._run(model, inputs)
            assert torch.equal(out.video, single.video)
            assert torch.equal(out.lidar, single.lidar)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
class TestJointCudaGraph:
    """The joint forward under the multiview CUDA-graph runner equals eager, bit for bit.

    The forward is called the way the multiview pipeline calls it: the text cache is reset
    before every call, the camera control and the LiDAR items are one tensor each and the rig
    ids are on the device.
    """

    @staticmethod
    def _inputs():
        inputs = TestJointForward._inputs()
        inputs["control_latents"] = inputs["control_latents"][0]
        inputs["view_ids"] = torch.tensor([0], device="cuda")
        return inputs

    @staticmethod
    def _graphed(model):
        runner = Cosmos3MultiviewCUDAGraphRunner(
            CUDAGraphRunnerConfig(use_cuda_graph=True), transformer=model
        )
        model.register_cuda_graph_extra_key_fns(runner)
        return runner, runner.wrap(model.forward)

    @staticmethod
    def _call(model, forward, inputs):
        model.reset_cache()
        with torch.inference_mode():
            out = forward(**inputs)
            return out.video.clone(), out.lidar.clone()

    @staticmethod
    def _equal(got, expected):
        return all(torch.equal(g, e) for g, e in zip(got, expected, strict=True))

    def test_replay_equals_eager_and_condition_sweeps_capture_anew(self):
        model = TestJointForward._model()
        inputs = self._inputs()
        prefixed = {**inputs, "lidar_num_condition_sweeps": 1}
        eager = self._call(model, model.forward, inputs)
        eager_prefixed = self._call(model, model.forward, prefixed)
        # Negative control: one graph for both prefixes would replay a wrong LiDAR velocity.
        assert not torch.equal(eager[1], eager_prefixed[1])

        runner, graphed = self._graphed(model)
        assert self._equal(self._call(model, graphed, inputs), eager)  # capture, then replay
        assert self._equal(self._call(model, graphed, inputs), eager)  # replay
        assert len(runner.graphs) == 1
        # Equal shapes, another clean prefix: a graph of its own, not a stale replay.
        assert self._equal(self._call(model, graphed, prefixed), eager_prefixed)
        assert len(runner.graphs) == 2
        assert self._equal(self._call(model, graphed, inputs), eager)
        assert len(runner.graphs) == 2

        # New values at the same key replay the graph and follow the new inputs: the camera
        # latents and control, the LiDAR items and the caption ids are read at replay time.
        torch.manual_seed(2)
        changed = {
            **inputs,
            "hidden_states": torch.randn_like(inputs["hidden_states"]),
            "control_latents": torch.randn_like(inputs["control_latents"]),
            "lidar_latents": torch.randn_like(inputs["lidar_latents"]),
            "text_ids": torch.randint_like(inputs["text_ids"], 1, 64),
        }
        replayed = self._call(model, graphed, changed)
        assert len(runner.graphs) == 2
        assert not torch.equal(replayed[1], eager[1])
        assert self._equal(replayed, self._call(model, model.forward, changed))

    def test_a_graph_shared_across_condition_sweeps_would_replay_the_wrong_lidar(self):
        # Negative control of the graph key: without its condition-sweeps part, the second
        # prefix replays the first one's graph and differs from eager.
        model = TestJointForward._model(num_hidden_layers=1)
        inputs = self._inputs()
        prefixed = {**inputs, "lidar_num_condition_sweeps": 1}
        eager = self._call(model, model.forward, inputs)
        eager_prefixed = self._call(model, model.forward, prefixed)
        runner, graphed = self._graphed(model)
        runner._extra_key_fns.pop("lidar_num_condition_sweeps")
        assert self._equal(self._call(model, graphed, inputs), eager)
        shared = self._call(model, graphed, prefixed)
        assert len(runner.graphs) == 1
        assert not torch.equal(shared[1], eager_prefixed[1])
        assert self._equal(shared, eager)

    def test_camera_only_call_after_a_joint_capture_equals_eager(self):
        # A camera-only forward of the joint checkpoint keys and replays its own graph.
        model = TestJointForward._model(num_hidden_layers=1)
        joint = self._inputs()
        camera = {k: v for k, v in joint.items() if not k.startswith("lidar")}
        model.reset_cache()
        with torch.inference_mode():
            eager_camera = model(**camera)
            assert eager_camera.lidar is None
            eager_camera = eager_camera.video.clone()
        eager_joint = self._call(model, model.forward, joint)
        runner, graphed = self._graphed(model)
        assert self._equal(self._call(model, graphed, joint), eager_joint)
        for _ in range(2):
            model.reset_cache()
            with torch.inference_mode():
                out = graphed(**camera)
                assert out.lidar is None
                assert torch.equal(out.video, eager_camera)
        assert len(runner.graphs) == 2

    @staticmethod
    def _pipeline(model, cuda_graph):
        pipeline = object.__new__(Cosmos3MultiviewPipeline)
        # BasePipeline is an nn.Module: set up its registries before assigning the transformer.
        torch.nn.Module.__init__(pipeline)
        pipeline.pipeline_config = SimpleNamespace(
            cuda_graph=SimpleNamespace(enable=cuda_graph),
            torch_compile=SimpleNamespace(enable=False),
            torch_dtype=torch.bfloat16,
            visual_gen_mapping=None,
        )
        pipeline.offloader = SimpleNamespace(
            stages=lambda: (), context_if_requested=lambda name: contextlib.nullcontext()
        )
        pipeline._cuda_graph_runners = {}
        pipeline.transformer = model
        pipeline.num_train_timesteps = 1000
        # What BasePipeline.__init__ runs once the transformer exists.
        pipeline._setup_cuda_graphs()
        return pipeline

    def test_joint_branch_velocities_with_cuda_graphs_equal_eager(self):
        model = TestJointForward._model()
        inputs = self._inputs()
        control, target = inputs["control_latents"], inputs["hidden_states"]
        lidar_items = inputs["lidar_latents"]
        uncond_mask = torch.zeros_like(inputs["text_mask"])
        uncond_mask[:, :6] = 1
        branches = {
            "cond": MultiviewTextInputs(inputs["text_ids"], inputs["text_mask"], (9,)),
            "uncond": MultiviewTextInputs(
                torch.randint_like(inputs["text_ids"], 1, 64), uncond_mask, (6,)
            ),
        }
        state = torch.cat([t.float().reshape(-1) for t in (control, target, lidar_items)])
        layouts = []
        for num_condition_sweeps in (0, 1):
            noisy = torch.ones(1, 1, _GPU_SWEEPS, 1, 1, device="cuda", dtype=torch.bfloat16)
            noisy[:, :, :num_condition_sweeps] = 0
            layouts.append(
                Cosmos3LidarDenoiseLayout(
                    item_shape=_GPU_LIDAR_ITEM,
                    num_items=2,
                    num_condition_sweeps=num_condition_sweeps,
                    noisy_sweeps=noisy,
                )
            )
        common = dict(
            item_shape=tuple(target.shape),
            has_control=True,
            noisy_frame_mask=inputs["noisy_frame_mask"],
            view_ids=inputs["view_ids"],
            fps=30.0,
            step_index=0,
            host_view_ids=(0,),
            host_noisy_frames=(False, True),
        )
        timestep = torch.tensor([[993.0]], device="cuda")

        def velocities(pipeline):
            with torch.inference_mode():
                return [
                    pipeline.branch_velocity(
                        state, timestep, text, branch=name, lidar=layout, **common
                    ).clone()
                    for layout in layouts
                    for name, text in branches.items()
                ]

        eager = velocities(self._pipeline(model, cuda_graph=False))
        assert "forward" not in vars(model)
        assert all(v.numel() == state.numel() and torch.isfinite(v).all() for v in eager)
        # The clean prefix changes the joint velocity.
        assert not torch.equal(eager[0], eager[2])
        graphed = self._pipeline(model, cuda_graph=True)
        runner = graphed._cuda_graph_runners["transformer"]
        # Captures cond and uncond graphs for each clean prefix, then replays.
        first = velocities(graphed)
        assert len(runner.graphs) == 4
        second = velocities(graphed)  # replays only
        assert len(runner.graphs) == 4
        for got in (first, second):
            assert all(torch.equal(g, e) for g, e in zip(got, eager, strict=True))

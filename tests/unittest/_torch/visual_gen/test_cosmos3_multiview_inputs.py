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
"""CPU tests of the Cosmos3 multiview generation inputs (prompts, noise, schedule, embeddings).

Expected values are written out from the reference framework's formulas rather than
recomputed with the code under test.
"""

import json

import numpy as np
import pytest
import torch
from cosmos3_multiview_test_weights import checkpoint_like_weights

from tensorrt_llm._torch.visual_gen.models.cosmos3.multiview_inputs import (
    SYSTEM_PROMPTS,
    build_per_view_prompts,
    control_emphasis,
    decorate_caption,
    embed_multiview_vision_tokens,
    flow_unipc_schedule,
    format_per_view_captions,
    multiview_initial_noise,
    multiview_latent_shape,
    multiview_system_prompt,
    rig_view_ids,
    tokenize_caption,
    tokenize_per_view_prompts,
)

pytestmark = pytest.mark.cosmos3

# M1 request order and the released rig's physical ids.
M1_CAMERAS = ["camera_cross_right_120fov", "camera_front_wide_120fov", "camera_cross_left_120fov"]
RIG_CAMERA_IDS = {
    "camera_front_wide_120fov": 0,
    "camera_cross_right_120fov": 1,
    "camera_rear_right_70fov": 2,
    "camera_rear_tele_30fov": 3,
    "camera_rear_left_70fov": 4,
    "camera_cross_left_120fov": 5,
    "camera_front_tele_30fov": 6,
    "camera_front_fisheye_200fov": 7,
    "camera_left_fisheye_200fov": 8,
    "camera_right_fisheye_200fov": 9,
    "camera_rear_fisheye_200fov": 10,
}
NUM_RIG_EMBEDDINGS = 12

RIG_HEADER_3 = (
    "This multiview driving sequence contains time-aligned recordings from 3 vehicle-mounted "
    "cameras: right-side wide-angle camera (right-facing, 120° FOV); front wide-angle camera "
    "(forward-facing, 120° FOV); left-side wide-angle camera (left-facing, 120° FOV)."
)
RIG_HEADER_1 = (
    "This multiview driving sequence contains time-aligned recordings from 1 vehicle-mounted "
    "camera: front wide-angle camera (forward-facing, 120° FOV)."
)
FRONT_HEADER = (
    "The description below is for the front wide-angle camera mounted on the vehicle. This "
    "camera is facing forward and has a 120° field of view:"
)
RIGHT_HEADER = (
    "The description below is for the right-side wide-angle camera mounted on the vehicle. "
    "This camera is facing right and has a 120° field of view:"
)
LEFT_HEADER = (
    "The description below is for the left-side wide-angle camera mounted on the vehicle. This "
    "camera is facing left and has a 120° field of view:"
)
METADATA_61F_480P = (
    ". The video is 2.0 seconds long and is of 30 FPS. This video is of 480x832 resolution."
)
WSM_EMPHASIS = (
    " Follow the wsm control videos precisely for every camera view: shape, contour, position,"
    " and motion must align with the wsm signal at every frame."
)

# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------


@pytest.mark.cpu_only
def test_system_prompt_selection():
    joint = multiview_system_prompt("av_joint_camera_lidar_transfer")
    assert joint.startswith(
        "You are a helpful assistant that jointly generates temporally synchronized, "
        "geometrically consistent autonomous-driving camera videos and LiDAR range-view sequences"
    )
    assert joint.endswith(
        "cross-view consistency, and camera-LiDAR alignment.\n\nFollow WSM controls for vehicles "
        "(including trucks), cyclists, pedestrians, traffic lights, traffic signs, road markings, "
        "lane boundaries, and road boundaries. Do not add objects or road features in these "
        "categories that are absent from WSM. Use captions for appearance and unconstrained "
        "background details; WSM takes precedence in any conflict."
    )
    av = multiview_system_prompt(None)
    assert av == SYSTEM_PROMPTS["av_multiview_transfer"]
    assert av.startswith(
        "You are a helpful assistant that generates temporally synchronized, geometrically "
        "consistent autonomous-driving videos from per-camera scene descriptions and World "
        "Scenario Map (WSM) control videos depicting the controlled objects and road layout. "
    )
    assert av.endswith("and cross-view consistency.\n\n" + joint.split("\n\n", 1)[1])
    # An unknown task is not guessed.
    assert multiview_system_prompt("unknown_task") == av
    assert multiview_system_prompt("") == av


@pytest.mark.cpu_only
def test_rig_and_camera_headers_three_views():
    captions = ["Right text.", "Front text.", "Left text."]
    out = format_per_view_captions(captions, M1_CAMERAS)
    assert out == [
        f"{RIG_HEADER_3}\n\n{RIGHT_HEADER}\n\nRight text.",
        f"{RIG_HEADER_3}\n\n{FRONT_HEADER}\n\nFront text.",
        f"{RIG_HEADER_3}\n\n{LEFT_HEADER}\n\nLeft text.",
    ]


@pytest.mark.cpu_only
def test_rig_header_singular_and_standard_lens():
    assert format_per_view_captions(["x"], ["camera_front_wide_120fov"]) == [
        f"{RIG_HEADER_1}\n\n{FRONT_HEADER}\n\nx"
    ]
    # "standard" lenses carry no lens word; underscores become hyphens.
    (rear,) = format_per_view_captions(["y"], ["camera_rear_right_70fov"])
    assert "1 vehicle-mounted camera: rear-right camera (rear-right-facing, 70° FOV)." in rear
    assert "for the rear-right camera mounted on the vehicle. This camera is facing rear-right" in (
        rear
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "captions,cameras,match",
    [
        ([], [], "must not be empty"),
        (["a"], M1_CAMERAS, "one caption per camera"),
        (["a"], ["camera_unknown"], "no camera attributes for 'camera_unknown'"),
    ],
)
def test_per_view_caption_errors(captions, cameras, match):
    with pytest.raises(ValueError, match=match):
        format_per_view_captions(captions, cameras)


@pytest.mark.cpu_only
def test_decorate_caption_text():
    kwargs = dict(fps=30, height=480, width=832, aspect_ratio="16,9")
    assert decorate_caption("  A car.  ", num_frames=61, **kwargs) == "A car" + METADATA_61F_480P
    # Whole seconds: 297 / 30 = 9.9 -> "9.0".
    assert decorate_caption("A car", num_frames=297, **kwargs) == (
        "A car. The video is 9.0 seconds long and is of 30 FPS. This video is of 480x832 "
        "resolution."
    )
    # A single frame has no duration sentence.
    assert decorate_caption("A car.", num_frames=1, **kwargs) == (
        "A car. This video is of 480x832 resolution."
    )
    assert decorate_caption(
        "A car.", num_frames=61, duration_template=None, resolution_template=None, **kwargs
    ) == ("A car.")


@pytest.mark.cpu_only
def test_decorate_caption_json_object():
    kwargs = dict(fps=30, height=480, width=832, aspect_ratio="16,9")
    assert decorate_caption('{"scene": "road", "fps": 5}', num_frames=61, **kwargs) == json.dumps(
        {
            "scene": "road",
            "fps": 30.0,
            "duration": "2s",
            "resolution": {"H": 480, "W": 832},
            "aspect_ratio": "16,9",
        }
    )
    assert decorate_caption('{"duration": "9s", "a": 1}', num_frames=1, **kwargs) == json.dumps(
        {"a": 1, "resolution": {"H": 480, "W": 832}, "aspect_ratio": "16,9"}
    )
    # A JSON array is not a JSON-object prompt.
    assert decorate_caption("[1]", num_frames=1, **kwargs) == (
        "[1]. This video is of 480x832 resolution."
    )
    # Nesting deeper than the JSON decoder handles (RecursionError) is plain text too.
    deep = "[" * 100_000
    assert decorate_caption(deep, num_frames=1, **kwargs) == (
        f"{deep}. This video is of 480x832 resolution."
    )


@pytest.mark.cpu_only
def test_control_emphasis():
    assert control_emphasis(["wsm"]) == WSM_EMPHASIS
    assert control_emphasis([]).startswith(" Follow the transfer control videos")


def _m1_prompts(negative_prompt, cameras=M1_CAMERAS, captions=None, **overrides):
    kwargs = dict(
        caption_task=None,
        negative_prompt=negative_prompt,
        fps=30,
        num_frames=61,
        height=480,
        width=832,
        aspect_ratio="16,9",
    )
    kwargs.update(overrides)
    if captions is None:
        captions = [f"Caption {i}." for i in range(len(cameras))]
    return build_per_view_prompts(captions, cameras, **kwargs)


@pytest.mark.cpu_only
def test_build_per_view_prompts_with_negative():
    prompts = _m1_prompts("Bad video.\n")
    assert prompts.cond == (
        f"{RIG_HEADER_3}\n\n{RIGHT_HEADER}\n\nCaption 0{METADATA_61F_480P}{WSM_EMPHASIS}",
        f"{RIG_HEADER_3}\n\n{FRONT_HEADER}\n\nCaption 1{METADATA_61F_480P}{WSM_EMPHASIS}",
        f"{RIG_HEADER_3}\n\n{LEFT_HEADER}\n\nCaption 2{METADATA_61F_480P}{WSM_EMPHASIS}",
    )
    # The shared negative is decorated (no headers, no emphasis) and repeated per camera.
    assert prompts.uncond == (f"Bad video{METADATA_61F_480P}",) * 3
    assert prompts.system_prompt == SYSTEM_PROMPTS["av_multiview_transfer"]


@pytest.mark.cpu_only
def test_build_per_view_prompts_without_negative():
    prompts = _m1_prompts(None, caption_task="av_joint_camera_lidar_transfer")
    assert prompts.uncond == ("", "", "")
    assert _m1_prompts("").uncond == ("", "", "")
    assert prompts.system_prompt == SYSTEM_PROMPTS["av_joint_camera_lidar_transfer"]


@pytest.mark.cpu_only
def test_build_per_view_prompts_follows_request_order():
    reordered = list(reversed(M1_CAMERAS))
    prompts = _m1_prompts(None, cameras=reordered, captions=["L.", "F.", "R."])
    header = (
        "This multiview driving sequence contains time-aligned recordings from 3 vehicle-mounted "
        "cameras: left-side wide-angle camera (left-facing, 120° FOV); front wide-angle camera "
        "(forward-facing, 120° FOV); right-side wide-angle camera (right-facing, 120° FOV)."
    )
    assert prompts.cond[0] == f"{header}\n\n{LEFT_HEADER}\n\nL{METADATA_61F_480P}{WSM_EMPHASIS}"
    assert prompts.cond[2] == f"{header}\n\n{RIGHT_HEADER}\n\nR{METADATA_61F_480P}{WSM_EMPHASIS}"
    no_emphasis = _m1_prompts(None, emphasize_control=False)
    assert no_emphasis.cond[1].endswith(f"Caption 1{METADATA_61F_480P}")


class _RecordingTokenizer:
    def __init__(self):
        self.calls = []

    def apply_chat_template(self, conversation, **kwargs):
        self.calls.append((conversation, kwargs))
        return [len(self.calls), 7, 8]


@pytest.mark.cpu_only
def test_tokenize_caption_chat_template_contract():
    tokenizer = _RecordingTokenizer()
    assert tokenize_caption("hello", tokenizer, "SYS") == [1, 7, 8]
    conversation, kwargs = tokenizer.calls[0]
    assert conversation == [
        {"role": "system", "content": "SYS"},
        {"role": "user", "content": "hello"},
    ]
    assert kwargs == dict(
        tokenize=True, add_generation_prompt=True, add_vision_id=False, return_dict=False
    )
    tokenize_caption("hi", tokenizer, None)
    assert tokenizer.calls[1][0] == [{"role": "user", "content": "hi"}]


@pytest.mark.cpu_only
def test_tokenize_per_view_prompts_order():
    tokenizer = _RecordingTokenizer()
    prompts = _m1_prompts("Bad.")
    cond, uncond = tokenize_per_view_prompts(prompts, tokenizer)
    # All conditional captions first, in camera order, then all unconditional ones.
    assert [ids[0] for ids in cond] == [1, 2, 3]
    assert [ids[0] for ids in uncond] == [4, 5, 6]
    contents = [call[0][1]["content"] for call in tokenizer.calls]
    assert contents == list(prompts.cond) + list(prompts.uncond)
    assert all(call[0][0]["content"] == prompts.system_prompt for call in tokenizer.calls)


# ---------------------------------------------------------------------------
# Noise
# ---------------------------------------------------------------------------


@pytest.mark.cpu_only
def test_latent_shape():
    assert multiview_latent_shape(3, 61, 480, 832) == (48, 48, 30, 52)
    assert multiview_latent_shape(1, 61, 480, 832) == (48, 16, 30, 52)
    for args, match in [
        ((0, 61, 480, 832), "num_views must be >= 1"),
        ((1, 60, 480, 832), r"num_frames must be 1 \+ 4\*k"),
        ((1, 61, 480, 830), "multiples of 16, got 480x830"),
    ]:
        with pytest.raises(ValueError, match=match):
            multiview_latent_shape(*args)


@pytest.mark.cpu_only
def test_initial_noise_is_one_host_numpy_draw():
    shape = (48, 3 * 2, 4, 5)
    noise = multiview_initial_noise(0, shape)
    assert noise.dtype == torch.float32 and noise.device.type == "cpu"
    assert tuple(noise.shape) == shape
    expected = np.random.RandomState(0).standard_normal(shape).astype(np.float32)
    assert np.array_equal(noise.numpy(), expected)
    # First standard-normal values of RandomState(0), in C order.
    np.testing.assert_allclose(
        noise.flatten()[:4].numpy(),
        np.array([1.764052345967664, 0.4001572083672233, 0.9787379841057392, 2.240893199201458]),
        rtol=1e-7,
    )
    # Deterministic per seed; seeds differ.
    assert torch.equal(noise, multiview_initial_noise(0, shape))
    assert not torch.equal(noise, multiview_initial_noise(1, shape))


@pytest.mark.cpu_only
def test_initial_noise_seed_range():
    shape = (2, 3, 4, 5)
    # Seeds below 2**32 seed RandomState as given.
    for seed in (7, 2**32 - 1):
        expected = np.random.RandomState(seed).standard_normal(shape).astype(np.float32)
        assert np.array_equal(multiview_initial_noise(seed, shape).numpy(), expected)
    # A 63-bit seed (VisualGen's default when the request has none) is reduced modulo 2**32.
    seed = 2**63 - 1 - 12345
    expected = np.random.RandomState(seed % 2**32).standard_normal(shape).astype(np.float32)
    assert np.array_equal(multiview_initial_noise(seed, shape).numpy(), expected)
    assert torch.equal(multiview_initial_noise(2**32 + 7, shape), multiview_initial_noise(7, shape))
    with pytest.raises(ValueError, match="seed must be >= 0"):
        multiview_initial_noise(-1, shape)


@pytest.mark.cpu_only
def test_noise_is_one_draw_over_all_cameras():
    shape = (2, 3 * 4, 2, 3)
    noise = multiview_initial_noise(0, shape)
    views = noise.split(4, dim=1)  # camera-major: 4 latent frames per camera
    # A later camera's slice is not a separate single-camera draw with the same seed.
    assert not torch.equal(views[1], multiview_initial_noise(0, (2, 4, 2, 3)))


# ---------------------------------------------------------------------------
# Schedule
# ---------------------------------------------------------------------------


@pytest.mark.cpu_only
def test_flow_unipc_schedule_35_steps_shift_10():
    sigmas, timesteps = flow_unipc_schedule(35, 10.0)
    assert sigmas.dtype == torch.float32 and tuple(sigmas.shape) == (36,)
    assert timesteps.dtype == torch.int64 and tuple(timesteps.shape) == (35,)
    # The grid spans [float32(0.999), 0) before shifting, the float32 training sigma range.
    base = np.linspace(float(np.float32(0.999)), 0.0, 36)[:-1]
    shifted = 10.0 * base / (1 + 9.0 * base)
    assert np.array_equal(sigmas.numpy(), np.concatenate([shifted, [0]]).astype(np.float32))
    assert np.array_equal(timesteps.numpy(), (shifted * 1000).astype(np.int64))
    assert sigmas[-1].item() == 0.0
    assert timesteps[0].item() == 999 and timesteps[-1].item() == 227
    assert bool((timesteps[1:] < timesteps[:-1]).all())


@pytest.mark.cpu_only
def test_flow_unipc_schedule_config_shift_sets_range():
    sigmas_1, _ = flow_unipc_schedule(4, 1.0)
    s_max = float(np.float32(0.999))
    assert np.array_equal(
        sigmas_1.numpy(), np.concatenate([np.linspace(s_max, 0.0, 5)[:-1], [0]]).astype(np.float32)
    )
    sigmas_2, _ = flow_unipc_schedule(4, 1.0, config_shift=2.0)
    # The float32 training sigma 0.999 shifted by 2 (in float32) is the top of the grid.
    train_sigma = torch.tensor([s_max], dtype=torch.float32)
    s_max_2 = (2.0 * train_sigma / (1 + (2.0 - 1) * train_sigma)).item()
    assert s_max < s_max_2 < 1.0
    assert np.array_equal(
        sigmas_2.numpy(),
        np.concatenate([np.linspace(s_max_2, 0.0, 5)[:-1], [0]]).astype(np.float32),
    )
    # With 10 training timesteps, the training sigmas span [0.9, 0]. Shift 2 moves the top to
    # 1.8 / 1.9 = 0.9474, so the grid is 0.9474 * [1, 0.75, 0.5, 0.25].
    # The timesteps 9.47, 7.11, 4.74, 2.37 truncate to [9, 7, 4, 2].
    # The unshifted top 0.9 would give 8.99..., 6.75, 4.5, 2.25, which truncate to [8, 6, 4, 2].
    _, timesteps_10 = flow_unipc_schedule(4, 1.0, num_train_timesteps=10, config_shift=2.0)
    assert timesteps_10.tolist() == [9, 7, 4, 2]
    with pytest.raises(ValueError, match="num_steps must be >= 1"):
        flow_unipc_schedule(0, 10.0)


@pytest.mark.cpu_only
def test_flow_unipc_schedule_rejects_a_collapsed_float32_grid():
    # The default grid is finite, strictly decreasing and inside (0, 1) before the final 0.
    sigmas, _ = flow_unipc_schedule(35, 10.0)
    assert bool((sigmas[:-1] > 0).all()) and bool((sigmas[:-1] < 1).all())
    assert bool((sigmas[1:] < sigmas[:-1]).all())
    # An extreme shift rounds every sigma before the final 0 to 1.0 in float32.
    with pytest.raises(ValueError, match="unusable float32 sigma grid"):
        flow_unipc_schedule(35, 1e10)
    # Here every sigma before the final 0 stays inside (0, 1), but the first two both round
    # to 0.99999988 in float32: only the strict-decrease check rejects the grid.
    with pytest.raises(ValueError, match=r"first sigmas \[0\.99999988\d*, 0\.99999988\d*, "):
        flow_unipc_schedule(4000, 1e4)


# ---------------------------------------------------------------------------
# Embeddings
# ---------------------------------------------------------------------------


@pytest.mark.cpu_only
def test_rig_view_ids_are_physical():
    assert rig_view_ids(M1_CAMERAS, RIG_CAMERA_IDS, NUM_RIG_EMBEDDINGS).tolist() == [1, 0, 5]
    assert rig_view_ids(
        list(reversed(M1_CAMERAS)), RIG_CAMERA_IDS, NUM_RIG_EMBEDDINGS
    ).tolist() == [5, 0, 1]
    for cameras, match in [
        ([], "at least one camera is required"),
        (["camera_unknown"], r"cameras \['camera_unknown'\] are not in the checkpoint rig"),
        ([M1_CAMERAS[0], M1_CAMERAS[0]], "duplicate cameras"),
    ]:
        with pytest.raises(ValueError, match=match):
            rig_view_ids(cameras, RIG_CAMERA_IDS, NUM_RIG_EMBEDDINGS)
    with pytest.raises(ValueError, match=r"must be in \[0, 10\]; row 11 is reserved for LiDAR"):
        rig_view_ids(["a"], {"a": 11}, NUM_RIG_EMBEDDINGS)


@pytest.mark.cpu_only
def test_rig_view_ids_of_the_whole_rig_in_any_order():
    cameras = sorted(RIG_CAMERA_IDS, reverse=True)
    ids = rig_view_ids(cameras, RIG_CAMERA_IDS, NUM_RIG_EMBEDDINGS)
    assert ids.tolist() == [RIG_CAMERA_IDS[name] for name in cameras]
    assert sorted(ids.tolist()) == list(range(11))
    with pytest.raises(ValueError, match="LiDAR generation is not supported"):
        rig_view_ids(["camera_front_wide_120fov", "LiDAR_top"], RIG_CAMERA_IDS, NUM_RIG_EMBEDDINGS)


def _embedding_case(dtype, batch=2, views=3, frames=2, patches=4, hidden=8):
    gen = torch.Generator().manual_seed(0)
    tokens = torch.randn(batch, views * frames * patches, hidden, generator=gen).to(dtype)
    table = torch.nn.Embedding(NUM_RIG_EMBEDDINGS, hidden)
    rows = checkpoint_like_weights({"rig_view_embed.weight": (NUM_RIG_EMBEDDINGS, hidden)})
    with torch.no_grad():
        table.weight.copy_(rows["rig_view_embed.weight"])
    temb = torch.randn(batch, hidden, generator=gen)
    return tokens, table, temb


@pytest.mark.cpu_only
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_embedding_order_rig_row_then_timestep_on_noisy_frames(dtype):
    views, frames, patches = 3, 2, 4
    tokens, table, temb = _embedding_case(dtype)
    ids = rig_view_ids(M1_CAMERAS, RIG_CAMERA_IDS, NUM_RIG_EMBEDDINGS)
    # A different noisy-frame mask on every camera: (clean, noisy), (noisy, noisy),
    # (clean, clean).
    noisy = torch.tensor([False, True, True, True, False, False])
    assert noisy.numel() == views * frames
    # Built before the call, so an in-place update of ``tokens`` cannot leak into it.
    expected = tokens.clone()
    for v, rig_id in enumerate(ids.tolist()):
        row = table.weight[rig_id].detach().to(dtype)
        for f in range(frames):
            start = (v * frames + f) * patches
            block = expected[:, start : start + patches] + row
            if noisy[v * frames + f]:
                block = block + temb.to(dtype)[:, None, :]
            expected[:, start : start + patches] = block
    tokens_before = tokens.clone()
    out = embed_multiview_vision_tokens(
        tokens,
        ids,
        table,
        tokens_per_frame=patches,
        timestep_embed=temb,
        noisy_frames=noisy,
    )
    assert out.dtype == dtype and out.shape == tokens.shape
    assert torch.equal(out, expected)
    assert torch.equal(tokens, tokens_before)
    # The input is not modified.
    assert not torch.equal(out, tokens)


@pytest.mark.cpu_only
def test_embedding_uses_physical_id_not_list_position():
    tokens, table, _ = _embedding_case(torch.float32, batch=1, views=1, frames=1, patches=2)
    out = embed_multiview_vision_tokens(tokens, torch.tensor([5]), table, tokens_per_frame=2)
    assert torch.equal(out, tokens + table.weight[5].detach())
    assert not torch.equal(out, tokens + table.weight[0].detach())


@pytest.mark.cpu_only
def test_control_item_gets_rig_row_and_no_timestep():
    tokens, table, temb = _embedding_case(torch.float32)
    ids = torch.tensor([1, 0, 5])
    no_temb = embed_multiview_vision_tokens(tokens, ids, table, tokens_per_frame=4)
    all_clean = embed_multiview_vision_tokens(
        tokens,
        ids,
        table,
        tokens_per_frame=4,
        timestep_embed=temb,
        noisy_frames=torch.zeros(6, dtype=torch.bool),
    )
    assert torch.equal(no_temb, all_clean)


def _canonical_reference(tokens_2d, token_shape, ids, table, temb_row, noisy_frame_indexes):
    """Mirror of the reference code on one item, [N, D] layout.

    rig_view_embedding.py:61-69 (add_view_embeddings), then cosmos3_vfm_network.py:2810-2845
    (_apply_timestep_embeds_to_noisy_tokens) with one shared timestep row
    (cosmos3_vfm_network.py:922-929).
    """
    tokens = tokens_2d.clone()
    count = tokens.shape[0]
    per_view = (table(ids.clamp_min(0)) * (ids >= 0).unsqueeze(-1)).to(tokens.dtype)
    tokens.view(ids.numel(), count // ids.numel(), tokens.shape[1]).add_(per_view.unsqueeze(1))
    spatial = token_shape[1] * token_shape[2]
    idx = (noisy_frame_indexes * spatial).unsqueeze(-1).expand(-1, spatial)
    idx = (idx.clone() + torch.arange(spatial)).flatten()
    src = temb_row.to(tokens.dtype).expand(idx.numel(), -1).contiguous()
    return tokens.scatter_add_(0, idx.unsqueeze(-1).expand(-1, tokens.shape[1]), src)


@pytest.mark.cpu_only
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_embedding_matches_reference_scatter_formulation(dtype):
    tokens, table, temb = _embedding_case(dtype, batch=1, views=3, frames=3, patches=4)
    ids = torch.tensor([1, 0, 5])
    noisy = torch.tensor([False, True, True] * 3)
    with torch.no_grad():
        ours = embed_multiview_vision_tokens(
            tokens, ids, table, tokens_per_frame=4, timestep_embed=temb[0], noisy_frames=noisy
        )
        ref = _canonical_reference(
            tokens[0], (9, 2, 2), ids, table, temb[0:1], torch.nonzero(noisy).flatten()
        )
    assert torch.equal(ours[0], ref)


@pytest.mark.cpu_only
def test_embedding_validation():
    tokens, table, temb = _embedding_case(torch.float32)
    ids = torch.tensor([1, 0, 5])
    with pytest.raises(ValueError, match=r"projected tokens must be \[B, N, D\]"):
        embed_multiview_vision_tokens(tokens[0], ids, table, tokens_per_frame=4)
    with pytest.raises(ValueError, match="do not split into 3 cameras"):
        embed_multiview_vision_tokens(tokens, ids, table, tokens_per_frame=5)
    with pytest.raises(ValueError, match=r"rig ids \[1, 0, 11\] must be in"):
        embed_multiview_vision_tokens(tokens, torch.tensor([1, 0, 11]), table, tokens_per_frame=4)
    with pytest.raises(ValueError, match="needs the noisy-frame mask"):
        embed_multiview_vision_tokens(tokens, ids, table, tokens_per_frame=4, timestep_embed=temb)
    with pytest.raises(ValueError, match=r"noisy-frame mask must be \[6\]"):
        embed_multiview_vision_tokens(
            tokens,
            ids,
            table,
            tokens_per_frame=4,
            timestep_embed=temb,
            noisy_frames=torch.ones(5, dtype=torch.bool),
        )
    with pytest.raises(ValueError, match="noisy frames need a timestep embedding"):
        embed_multiview_vision_tokens(
            tokens, ids, table, tokens_per_frame=4, noisy_frames=torch.ones(6, dtype=torch.bool)
        )


@pytest.mark.cpu_only
def test_embedding_rig_id_validation_message():
    tokens, table, _ = _embedding_case(torch.float32)
    with pytest.raises(ValueError, match=r"rig ids \[1, 0, 11\] must be in \[0, 10\]"):
        embed_multiview_vision_tokens(tokens, torch.tensor([1, 0, 11]), table, tokens_per_frame=4)
    with pytest.raises(ValueError, match=r"rig ids \[1, -1, 5\] must be in \[0, 10\]"):
        embed_multiview_vision_tokens(tokens, torch.tensor([1, -1, 5]), table, tokens_per_frame=4)


@pytest.mark.cpu_only
def test_embedding_checks_the_host_rig_ids_when_given():
    tokens, table, temb = _embedding_case(torch.float32)
    ids = torch.tensor([1, 0, 5])
    # The host ids are the ones checked, with the same message.
    with pytest.raises(ValueError, match=r"rig ids \[1, 0, 11\] must be in \[0, 10\]"):
        embed_multiview_vision_tokens(
            tokens, ids, table, tokens_per_frame=4, host_view_ids=(1, 0, 11)
        )
    with pytest.raises(ValueError, match="2 host rig ids for 3 view ids"):
        embed_multiview_vision_tokens(tokens, ids, table, tokens_per_frame=4, host_view_ids=(1, 0))
    noisy = torch.tensor([False, True] * 3)
    kwargs = dict(tokens_per_frame=4, timestep_embed=temb, noisy_frames=noisy)
    with torch.no_grad():
        read_back = embed_multiview_vision_tokens(tokens, ids, table, **kwargs)
        host = embed_multiview_vision_tokens(tokens, ids, table, host_view_ids=[1, 0, 5], **kwargs)
    assert torch.equal(read_back, host)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_embedding_with_host_ids_does_not_sync_the_device():
    tokens, table, temb = _embedding_case(torch.bfloat16)
    tokens, table, temb = tokens.cuda(), table.cuda(), temb.cuda()
    ids = torch.tensor([1, 0, 5], device="cuda")
    noisy = torch.tensor([False, True] * 3, device="cuda")
    with torch.no_grad():
        expected = embed_multiview_vision_tokens(
            tokens, ids, table, tokens_per_frame=4, timestep_embed=temb, noisy_frames=noisy
        )
        torch.cuda.synchronize()
        previous_sync_debug_mode = torch.cuda.get_sync_debug_mode()
        torch.cuda.set_sync_debug_mode("error")
        try:
            out = embed_multiview_vision_tokens(
                tokens,
                ids,
                table,
                tokens_per_frame=4,
                timestep_embed=temb,
                noisy_frames=noisy,
                host_view_ids=(1, 0, 5),
            )
        finally:
            torch.cuda.set_sync_debug_mode(previous_sync_debug_mode)
    assert torch.equal(out, expected)


@pytest.mark.cpu_only
def test_clean_mask_without_timestep_is_shape_checked():
    tokens, table, _ = _embedding_case(torch.float32, batch=1, views=1, frames=2, patches=2)
    with pytest.raises(ValueError, match="noisy-frame mask must be"):
        embed_multiview_vision_tokens(
            tokens,
            torch.tensor([0]),
            table,
            tokens_per_frame=2,
            noisy_frames=torch.zeros(27, dtype=torch.bool),
        )


@pytest.mark.cpu_only
def test_clean_mask_without_timestep_adds_rig_row_only():
    tokens, table, _ = _embedding_case(torch.float32)
    ids = torch.tensor([1, 0, 5])
    out = embed_multiview_vision_tokens(
        tokens, ids, table, tokens_per_frame=4, noisy_frames=torch.zeros(6, dtype=torch.bool)
    )
    rows = table.weight.detach()[ids].repeat_interleave(2 * 4, dim=0)
    assert torch.equal(out, tokens + rows)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_host_clean_mask_without_timestep_does_not_sync_the_device():
    tokens, table, _ = _embedding_case(torch.bfloat16)
    tokens, table = tokens.cuda(), table.cuda()
    ids = torch.tensor([1, 0, 5], device="cuda")
    clean = torch.zeros(6, dtype=torch.bool)  # on the host
    with torch.no_grad():
        expected = embed_multiview_vision_tokens(tokens, ids, table, tokens_per_frame=4)
        torch.cuda.synchronize()
        previous_sync_debug_mode = torch.cuda.get_sync_debug_mode()
        torch.cuda.set_sync_debug_mode("error")
        try:
            out = embed_multiview_vision_tokens(
                tokens, ids, table, tokens_per_frame=4, noisy_frames=clean, host_view_ids=(1, 0, 5)
            )
        finally:
            torch.cuda.set_sync_debug_mode(previous_sync_debug_mode)
        # A host mask that marks noisy frames without a timestep is rejected.
        noisy = torch.ones(6, dtype=torch.bool)
        with pytest.raises(ValueError, match="noisy frames need a timestep embedding"):
            embed_multiview_vision_tokens(
                tokens, ids, table, tokens_per_frame=4, noisy_frames=noisy
            )
    assert torch.equal(out, expected)

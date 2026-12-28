# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Adapted from runwayml/praxis-1-oss via sgl-project/sglang PR 49872 (Apache-2.0).
"""The bimanual (YAM) rig of Praxis-1: config, canvas, proprio, actions and session.

CPU only, no weights. A small encoder stands in for the VAE. The golden action rows were computed with
the sglang PR 49872 implementation of the reference.
"""

import json

import numpy as np
import pytest
import torch

from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.policy import rig_yam as bm
from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.policy.episode import PraxisSession
from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.policy.geometry import (
    NormStats,
    pose8_to_10d,
    rot6d,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.policy.settings import (
    RIGS,
    PolicyLayout,
    praxis_settings,
)

pytestmark = pytest.mark.cpu_only

# fmt: off
_YAM_NORMALIZATION = {
    "domain": "yam",
    "action_q01": [
        -0.1886110007762909, -0.20701800286769867, -0.1853650063276291, 0.46403300762176514,
        -0.6509090065956116, -0.5104100108146667, -0.6505290269851685, 0.45507800579071045,
        -0.5614719986915588, 0.0, -0.1999340057373047, -0.2358579933643341,
        -0.19992700219154358, 0.4093570113182068, -0.6830520033836365, -0.5568550229072571,
        -0.6869149804115295, 0.386911004781723, -0.5972689986228943, 2.6584199730450564e-08,
    ],
    "action_q99": [
        0.18301700055599213, 0.21209199726581573, 0.24737399816513062, 0.9999740123748779,
        0.6522240042686462, 0.6246020197868347, 0.6568049788475037, 0.9999849796295166,
        0.5758579969406128, 1.0, 0.19842800498008728, 0.23249000310897827,
        0.264055997133255, 0.9999549984931946, 0.6877639889717102, 0.6456959843635559,
        0.7018439769744873, 0.9999679923057556, 0.6033779978752136, 1.0,
    ],
    "q99_normed_dims": [
        0, 1, 2, 9,
        10, 11, 12, 19,
    ],
    "proprio_mean": [
        0.6068599820137024, 0.11715299636125565, 0.5181000232696533, -0.5109819769859314,
        -0.09493310004472733, -0.626579999923706, 0.28054600954055786, 0.6581140160560608,
        -0.32249701023101807, 0.5067939758300781, 0.6114770174026489, -0.0875713974237442,
        0.5070589780807495, -0.5247989892959595, -0.0035038399510085583, -0.6334450244903564,
        -0.34640300273895264, 0.6654509902000427, 0.26510700583457947, 0.5514330267906189,
    ],
    "proprio_std": [
        0.1022690013051033, 0.12186499685049057, 0.12526200711727142, 0.34149599075317383,
        0.3882420063018799, 0.2644459903240204, 0.422432005405426, 0.29476499557495117,
        0.34473198652267456, 0.3757230043411255, 0.1051969975233078, 0.12511099874973297,
        0.12934400141239166, 0.34685298800468445, 0.37283799052238464, 0.25299400091171265,
        0.3947789967060089, 0.30974599719047546, 0.33927100896835327, 0.3449360132217407,
    ],
    "action_formula": (
        "clip(2 * (a - q01) / (q99 - q01 + 1e-8) - 1, -1, 1) on q99_normed_dims, identity on the other dims"
    ),
    "proprio_formula": '(p - mean) / max(std, 1e-6) on all dims',
}
# fmt: on

# Native config of runwayml/praxis-1-yam (model_type "praxis"), reduced to the keys the policy reads.
YAM = {
    "model_type": "praxis",
    "format_version": 2,
    "embodiment": "bimanual",
    "action_expert": {"action_patch_dim": 80, "proprio_patch_dim": 20},
    "chunking": {
        "n_chunks": 4,
        "action_chunk": 24,
        "action_frames_per_token": 4,
        "latents_per_chunk": 6,
        "chunk_geometry": [[0, 21], [21, 24], [45, 24], [69, 24]],
        "grid_hz": 15.0,
    },
    "video": {
        "height": 256,
        "width": 1248,
        "views": ["top_left", "wrist_left", "wrist_right"],
        "canvas": "tiles",
        "antialias": True,
        "tile_height": 256,
        "tile_width": 416,
        "aspect_tol": 0.03,
    },
    "text_encoder": {"blank_caption": " "},
    "action_space": {"dim": 20},
    "normalization": _YAM_NORMALIZATION,
    "pose_frame": "rig",
}

# The outer LeRobot config of the same checkpoint, reduced to the keys the code reads.
YAM_LEROBOT = {
    "type": "praxis",
    "camera_keys": [
        "observation.images.top_left",
        "observation.images.wrist_left",
        "observation.images.wrist_right",
    ],
    "chunk_size": 24,
    "n_action_steps": 24,
    "max_context_chunks": 1,
    "num_steps": 2,
    "t_shift": 1.0,
    "cfg_scale": 1.0,
    "cfg_video_scale": 1.0,
    "seed": 0,
    "vae_id": "Wan-AI/Wan2.2-TI2V-5B:Wan2.2_VAE.pth",
    "text_encoder_id": "Qwen/Qwen3.5-2B",
    "model_config": {key: value for key, value in YAM.items() if key != "model_type"},
}


def _stats() -> NormStats:
    return NormStats.from_config(YAM["normalization"])


def _quat(axis: np.ndarray, angle: float) -> np.ndarray:
    axis = axis / np.linalg.norm(axis)
    return np.concatenate([[np.cos(angle / 2)], np.sin(angle / 2) * axis])


def _pose8(xyz: list[float], quat: np.ndarray, grip: float) -> np.ndarray:
    return np.concatenate([xyz, quat, [grip]]).astype(np.float32)


LEFT = _pose8([0.4, 0.2, 0.3], _quat(np.array([0.0, 1.0, 0.2]), 0.7), 0.25)
RIGHT = _pose8([0.5, -0.2, 0.35], _quat(np.array([1.0, 0.0, 0.3]), -0.4), 1.2)


def _views(h: int, w: int, t: int = 1, seed: int = 0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    return {v: rng.integers(0, 256, (t, h, w, 3), dtype=np.uint8) for v in bm.VIEWS}


def _obs(t: int = 1) -> dict:
    obs: dict = {}
    for side, pose in (("left", LEFT), ("right", RIGHT)):
        obs[f"robot_state.{side}.ee_pose"] = np.tile(pose[:7], (t, 1))
        obs[f"grip.{side}"] = np.full(t, pose[7], np.float32)
    for view, frames in _views(260, 416, t=t).items():
        obs[bm.VIEW_KEY_CANDIDATES[view][0]] = frames
    return obs


@pytest.mark.parametrize("config", [YAM, YAM_LEROBOT], ids=["native", "lerobot"])
def test_yam_config_selects_the_bimanual_rig(config: dict) -> None:
    settings = praxis_settings(config)
    assert settings.embodiment == "bimanual"
    layout = PolicyLayout.from_config(config)
    assert layout.embodiment == "bimanual" and layout.tile_size == (256, 416)
    assert (layout.num_chunks, layout.chunk_latents, layout.action_dim) == (4, 6, 80)
    assert bm.canvas_size(YAM) == (256, 1248)
    assert list(bm.q99_dims(YAM)) == list(bm.Q99_DIMS) == list(layout.dims)


def test_published_yam_config_sets_its_own_sampler() -> None:
    settings = praxis_settings(YAM_LEROBOT)
    assert settings.embodiment == "bimanual"
    assert (settings.num_steps, settings.t_shift) == (2, 1.0)
    assert (settings.cfg_scale, settings.cfg_video_scale) == (1.0, 1.0)
    assert settings.chunk_size == 24 and settings.max_context_chunks == 1


def test_published_yam_config_matches_the_rig() -> None:
    model = YAM_LEROBOT["model_config"]
    assert bm.canvas_size(model) == (256, 1248)
    assert model["action_space"]["dim"] == bm.ACTION_DIM
    assert list(bm.q99_dims(model)) == list(bm.Q99_DIMS)
    cameras = [key.removeprefix("observation.images.") for key in YAM_LEROBOT["camera_keys"]]
    assert tuple(cameras) == bm.VIEWS == tuple(model["video"]["views"])
    # The request names the top camera "exterior"; every request view reaches one camera.
    for view in RIGS["bimanual"].image_keys:
        assert any(f"image.{view}" in candidates for candidates in bm.VIEW_KEY_CANDIDATES.values())


def test_missing_sampler_keys_fall_back_to_the_embodiment() -> None:
    config = json.loads(json.dumps(YAM_LEROBOT))
    for key in ("num_steps", "t_shift", "cfg_scale", "cfg_video_scale"):
        del config[key]
    yam = praxis_settings(config)
    assert (yam.t_shift, yam.cfg_video_scale) == (1.0, 1.0)
    config["model_config"]["embodiment"] = "single_arm"
    droid = praxis_settings(config)
    assert (droid.t_shift, droid.cfg_video_scale) == (12.5, 4.0)


def test_a_config_with_another_canvas_is_refused() -> None:
    other = json.loads(json.dumps(YAM))
    other["video"]["views"] = ["exterior", "wrist"]
    with pytest.raises(ValueError, match="tile canvas"):
        bm.canvas_size(other)
    other = json.loads(json.dumps(YAM))
    other["video"]["antialias"] = False
    with pytest.raises(ValueError, match="antialiased"):
        PolicyLayout.from_model_config(other)


def test_fit_rule_sizes() -> None:
    assert bm.fit_resize_size(1200, 1920) == (260, 416)
    resize, trimmed = bm.fit_row_sizes([(1200, 1920)] * 3)
    assert resize == [(260, 416)] * 3 and trimmed == [(256, 416)] * 3
    # The size the client sends is already the resize size.
    assert bm.fit_row_sizes([(260, 416)] * 3) == (resize, trimmed)


def test_canvas_of_native_and_restricted_views() -> None:
    native = _views(1200, 1920, t=2)
    clip = bm.canvas_clip(native)
    assert clip.shape == (1, 3, 2, 256, 1248) and clip.dtype == torch.uint8
    # The antialiased float32 resize rounded back to uint8, then the centre trim.
    frames = torch.from_numpy(native["wrist_left"]).permute(0, 3, 1, 2).float()
    resized = torch.nn.functional.interpolate(
        frames, size=(260, 416), mode="bilinear", align_corners=False, antialias=True
    )
    want = resized.round().clamp(0, 255).to(torch.uint8)[:, :, 2:258]
    assert torch.equal(clip[0, :, :, :, 416:832], want.permute(1, 0, 2, 3))
    small = _views(260, 416)
    clip = bm.canvas_clip(small)
    # A 260x416 view is not resized: the tile is its centre trim, the views side by side.
    for i, view in enumerate(bm.VIEWS):
        want = torch.from_numpy(small[view][0, 2:258]).permute(2, 0, 1)
        assert torch.equal(clip[0, :, 0, :, 416 * i : 416 * (i + 1)], want)


def test_canvas_refuses_views_at_another_aspect() -> None:
    with pytest.raises(ValueError, match="native aspect"):
        bm.canvas_clip(_views(234, 416))


def test_canvas_needs_equal_frame_counts() -> None:
    views = _views(260, 416, t=2)
    views["wrist_right"] = views["wrist_right"][:1]
    with pytest.raises(ValueError, match="frame counts"):
        bm.canvas_clip(views)


def test_views_must_be_uint8() -> None:
    obs = _obs()
    obs["image.wrist_left"] = obs["image.wrist_left"].astype(np.float32) / 255
    with pytest.raises(ValueError, match="uint8"):
        bm.view_stacks(obs)


def test_pose16_and_proprio_per_arm() -> None:
    pose16 = bm.extract_pose16(_obs(3))
    assert np.array_equal(pose16, np.concatenate([LEFT, RIGHT]))
    p20 = bm.pose16_to_20d(pose16)
    assert np.array_equal(p20[:10], pose8_to_10d(LEFT))
    assert np.array_equal(p20[10:], pose8_to_10d(RIGHT))
    # The proprio keeps the gripper of the rig (1.2): no clip.
    assert p20[19] == pytest.approx(1.2)
    proprio, every = bm.proprio_tensors(pose16[None], _stats(), "cpu")
    assert proprio.shape == (1, 1, 20) and every.shape == (1, 1, 20)


def test_pose16_history_needs_real_rows() -> None:
    obs = _obs(25)
    assert bm.pose16_history(obs, 24).shape == (24, 16)
    obs["grip.left"] = obs["grip.left"][-1:]
    assert bm.pose16_history(obs, 24) is None


def test_bad_quaternion_is_refused() -> None:
    obs = _obs()
    obs["robot_state.left.ee_pose"] = obs["robot_state.left.ee_pose"] * 2
    with pytest.raises(ValueError, match="quaternion"):
        bm.extract_pose16(obs)


def test_rel20_to_wire_recovers_each_arm_target() -> None:
    pose16 = np.concatenate([LEFT, RIGHT])
    target = np.concatenate(
        [
            _pose8([0.45, 0.1, 0.32], _quat(np.array([0.3, 1.0, 0.0]), 0.9), 0.8),
            _pose8([0.55, -0.3, 0.3], _quat(np.array([1.0, 0.2, 0.0]), -0.1), 0.0),
        ]
    )
    rel = bm.pose16_to_20d(target[None], pose16[None])
    wire = bm.rel20_to_wire(rel, pose16, dt=0.1)
    for i, side in enumerate(bm.SIDES):
        pose = np.asarray(wire[0][f"robot_command.{side}"]["pose"])
        arm = target[8 * i : 8 * i + 8]
        assert np.allclose(pose[:3], arm[:3], atol=1e-6)
        rotation = pose[3:].reshape(3, 3).astype(np.float64)
        assert np.allclose(rot6d(rotation), pose8_to_10d(arm)[3:9], atol=1e-5)
        assert wire[0][f"target_grip.{side}"] == pytest.approx(arm[7])
    assert set(wire[0]) == {
        "robot_command.left",
        "robot_command.right",
        "target_grip.left",
        "target_grip.right",
        "timestamp",
    }


def test_decode_actions_clips_and_unpacks() -> None:
    stats = _stats()
    tokens = torch.full((1, 6, 80), 3.0)  # far outside [-1, 1]
    rows, rel = bm.decode_actions(tokens, stats, depth=0)
    assert rows.shape == (21, 20) and rows.max() == 3.0
    q99 = stats.action_q99
    assert np.allclose(rel[:, [0, 1, 2, 10, 11, 12]], q99[[0, 1, 2, 10, 11, 12]])
    assert np.all(rel[:, bm.GRIP_DIMS] <= 1.0)
    rows, _ = bm.decode_actions(tokens, stats, depth=1)
    assert rows.shape == (24, 20)


def test_decode_actions_matches_the_reference_bits() -> None:
    """Golden row 5 of a depth-1 chunk: q99 map on the xyz and grip dims, grips clipped to [0, 1]."""
    stats = NormStats(
        action_q01=np.full(20, -0.2, np.float32),
        action_q99=np.full(20, 0.3, np.float32),
        proprio_mean=np.full(20, 0.1, np.float32),
        proprio_std=np.full(20, 0.5, np.float32),
    )
    tokens = torch.linspace(-1.5, 1.5, 6 * 80).reshape(1, 6, 80)
    rows, rel = bm.decode_actions(tokens, stats, depth=1)
    golden_rows = [float(v) for v in tokens[0, 1, 20:40]]
    golden_rel = [
        "-0x1.58ee94p-3", "-0x1.55b9acp-3", "-0x1.5284c2p-3", "-0x1.b5b64p-1", "-0x1.b28156p-1",
        "-0x1.af4c6ep-1", "-0x1.ac1784p-1", "-0x1.a8e29cp-1", "-0x1.a5adb2p-1", "0x0.0p+0",
        "-0x1.38dd7ap-3", "-0x1.35a892p-3", "-0x1.3273a8p-3", "-0x1.95a526p-1", "-0x1.92703cp-1",
        "-0x1.8f3b54p-1", "-0x1.8c066ap-1", "-0x1.88d182p-1", "-0x1.859c98p-1", "0x0.0p+0",
    ]  # fmt: skip
    assert rows.dtype == rel.dtype == np.float32
    assert rows[5].tolist() == golden_rows
    assert rel[5].tolist() == [float.fromhex(v) for v in golden_rel]


def _encode(clip: torch.Tensor) -> torch.Tensor:
    """A causal stand-in for the VAE: 1 + (T - 1) // 4 latent frames."""
    latents = 1 + (clip.shape[2] - 1) // 4
    return torch.zeros(1, 48, latents, clip.shape[3] // 16, clip.shape[4] // 16)


def _session(**kwargs) -> PraxisSession:
    rig = bm.YamRig(stats=_stats(), dims=bm.q99_dims(YAM))
    return PraxisSession(rig=rig, encode=_encode, device="cpu", max_context_chunks=1, **kwargs)


def test_session_builds_context_from_the_executed_frames() -> None:
    session = _session()
    first = session.prepare(_obs(25))
    assert first.depth == 0 and first.proprio_all.shape == (1, 1, 20)
    assert first.anchor.shape == (1, 48, 1, 16, 78)
    commands, _ = session.finish(first, torch.zeros(1, 6, 80))
    assert len(commands) == 21
    second = session.prepare(_obs(25))
    assert second.depth == 1 and second.clean.shape == (1, 48, 6, 16, 78)
    assert second.proprio_all.shape == (1, 2, 20)
    commands, _ = session.finish(second, torch.zeros(1, 6, 80))
    assert len(commands) == 24


def test_session_restarts_on_a_short_stack() -> None:
    session = _session()
    session.finish(session.prepare(_obs(25)), torch.zeros(1, 6, 80))
    again = session.prepare(_obs(3))
    assert again.depth == 0 and session.restart_count == 1


def test_session_takes_a_prompt_override() -> None:
    session = _session(prompt="old")
    inputs = session.prepare({**_obs(), "prompt": "  Pick up the pen.  "})
    assert inputs.prompt == "Pick up the pen." and session.prompt == "Pick up the pen."


def test_warmup_obs_runs_through_the_session() -> None:
    session = _session()
    for step, stack in enumerate((1, 25)):
        inputs = session.prepare(bm.warmup_obs(step=step, stack=stack))
        session.finish(inputs, torch.zeros(1, 6, 80))
    assert inputs.depth == 1

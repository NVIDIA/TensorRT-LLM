# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Adapted from runwayml/praxis-1-oss via sgl-project/sglang PR 49872 (Apache-2.0).
"""The single-arm (DROID) rig of Praxis-1: canvas, pose frames, flange check, commands and session.

CPU only, no weights. The golden values were computed with the sglang PR 49872 implementation of the
reference, whose rotation conversions reproduce the bits of ``scipy.spatial.transform.Rotation``.
"""

import numpy as np
import pytest
import torch

from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.policy import rig_droid as rig
from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.policy.episode import PraxisSession
from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.policy.geometry import (
    NormStats,
    aspect_crop_box,
    pose8_to_10d,
)

pytestmark = pytest.mark.cpu_only

# Client pose8 [x, y, z, qw, qx, qy, qz, grip]; the quaternion is not normalized and the grip is above 1.
POSE8 = np.array([0.45, -0.1, 0.32, 0.3, 0.9, -0.2, 0.25, 1.3], np.float32)


def _bits(values: list[str]) -> np.ndarray:
    return np.array([float.fromhex(v) for v in values])


def _stats() -> NormStats:
    rng = np.random.default_rng(0)
    return NormStats(
        action_q01=(rng.normal(size=10) - 1).astype(np.float32),
        action_q99=(rng.normal(size=10) + 1).astype(np.float32),
        proprio_mean=rng.normal(size=10).astype(np.float32),
        proprio_std=np.abs(rng.normal(size=10)).astype(np.float32),
    )


def _views(h: int, w: int, t: int = 1, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    return tuple(rng.integers(0, 256, (t, h, w, 3), dtype=np.uint8) for _ in range(2))


def test_canvas_size_needs_the_two_view_tile_canvas() -> None:
    video = {"views": ["exterior", "wrist"], "canvas": "tiles", "tile_height": 224}
    assert rig.canvas_size({"video": video}) == (224, 832)
    with pytest.raises(ValueError, match="single-arm"):
        rig.canvas_size({"video": {**video, "views": ["top_left", "wrist_left", "wrist_right"]}})


def test_client_views_are_trimmed_to_the_tile() -> None:
    """Views at the fit size (234x416 for 416-wide tiles) are not resized, only trimmed."""
    assert rig.fit_resize_size(416) == (234, 416)
    exterior, wrist = _views(234, 416, t=2)
    clip = rig.tile_clip(exterior, wrist, 224, 416, antialias=True)
    assert clip.shape == (1, 3, 2, 224, 832) and clip.dtype == torch.uint8
    for i, view in enumerate((exterior, wrist)):
        want = torch.from_numpy(view[:, 5:229]).permute(3, 0, 1, 2)
        assert torch.equal(clip[0, :, :, :, 416 * i : 416 * (i + 1)], want)


def _resize(frames: np.ndarray, size: tuple[int, int], antialias: bool) -> torch.Tensor:
    x = torch.from_numpy(frames).permute(0, 3, 1, 2).float()
    x = torch.nn.functional.interpolate(
        x, size=size, mode="bilinear", align_corners=False, antialias=antialias
    )
    return x.round().clamp(0, 255).to(torch.uint8)


def test_native_views_are_resized_once_with_antialiasing() -> None:
    exterior, wrist = _views(720, 1280)
    clip = rig.tile_clip(exterior, wrist, 224, 416, antialias=True)
    want = _resize(wrist, (234, 416), antialias=True)[:, :, 5:229]
    assert torch.equal(clip[0, :, :, :, 416:], want.permute(1, 0, 2, 3))


def test_views_of_another_aspect_are_cropped_without_antialiasing() -> None:
    exterior, wrist = _views(480, 640)
    # 4:3 into 416x256 tiles: crop rows 43..437 to the tile aspect, then a plain bilinear resize.
    assert aspect_crop_box(480, 640, 256, 416) == (43, 437, 0, 640)
    clip = rig.tile_clip(exterior, wrist, 256, 416, antialias=False)
    want = _resize(exterior[:, 43:437], (256, 416), antialias=False)
    assert torch.equal(clip[0, :, :, :, :416], want.permute(1, 0, 2, 3))


def test_tile_canvas_refusals() -> None:
    exterior, wrist = _views(234, 416)
    with pytest.raises(ValueError, match="below the tile"):
        rig.tile_clip(exterior, wrist, 256, 416, antialias=True)
    with pytest.raises(ValueError, match="exterior and the wrist"):
        rig.current_clip({"image.exterior": exterior}, (224, 416), antialias=True)


def test_quaternion_conversions_keep_the_scipy_bits() -> None:
    m = rig.quat_xyzw_to_matrix(np.array([0.5, -1.0, 0.25, 2.0]))
    golden = [
        "0x1.3333333333333p-1", "-0x1.8181818181818p-2", "-0x1.6969696969696p-1",
        "0x0.0p+0", "0x1.c3c3c3c3c3c3cp-1", "-0x1.e1e1e1e1e1e1ep-2",
        "0x1.999999999999ap-1", "0x1.2121212121212p-2", "0x1.0f0f0f0f0f0f1p-1",
    ]  # fmt: skip
    assert np.array_equal(m.ravel(), _bits(golden))
    q = rig.matrix_to_quat_xyzw(rig.quat_xyzw_to_matrix(np.array([0.1, 0.7, -0.2, 0.3])))
    golden = [
        "0x1.02061446ffa9bp-3",
        "0x1.c38aa37c3f68dp-1",
        "-0x1.02061446ffa9bp-2",
        "0x1.83091e6a7f7e8p-2",
    ]
    assert np.array_equal(q, _bits(golden))


@pytest.mark.parametrize(
    "descriptor, golden",
    [
        (
            "",
            ["0x1.a9f23ap-2", "-0x1.167028p-5", "0x1.915926p-2", "0x1.733be4p-3",
             "0x1.820dfcp-1", "-0x1.0e9b96p-1", "0x1.61a1bap-2", "0x1p+0"],
        ),
        (
            "remote.molmo_spaces.droid",
            ["0x1.988d92p-2", "-0x1.12905ep-10", "-0x1.379e26p-3", "0x1.32d116p-2",
             "0x1.cc399ep-1", "-0x1.9916c6p-3", "0x1.ff5c78p-3", "0x1p+0"],
        ),
        (
            "praxis.sim",
            ["0x1.ccccccp-2", "-0x1.99999ap-4", "0x1.47ae14p-2", "0x1.733be4p-3",
             "0x1.820dfcp-1", "-0x1.0e9b96p-1", "0x1.61a1bap-2", "0x1p+0"],
        ),
    ],
)  # fmt: skip
def test_client_poses_convert_to_the_flange_frame(descriptor: str, golden: list[str]) -> None:
    frame = rig.rig_frame({"descriptor": descriptor})
    model = rig.pose8_to_model(POSE8, frame)
    assert model.dtype == np.float32 and np.array_equal(model, _bits(golden))
    # Back to the client frame: the same position and rotation (the grip is clipped to [0, 1]).
    xyz, rot = rig.pose_to_rig(
        model[:3].astype(np.float64), rig.quat_xyzw_to_matrix(model[[4, 5, 6, 3]]), frame
    )
    assert np.allclose(xyz, POSE8[:3], atol=1e-6)
    assert np.allclose(rot, rig.quat_xyzw_to_matrix(POSE8[[4, 5, 6, 3]]), atol=1e-6)


def test_rig_frames_by_descriptor() -> None:
    assert rig.rig_frame({}) is rig.FR3_HAND
    assert rig.rig_frame({"descriptor": ""}) is rig.FR3_HAND
    assert rig.rig_frame({"descriptor": b"praxis.sim"}) is rig.TURNED_FLANGE
    with pytest.raises(ValueError, match="unknown frame"):
        rig.rig_frame({"descriptor": "other.robot"})


def test_flange_clients_report_the_model_frame() -> None:
    """The ``flange`` descriptor leaves the position and the rotation unchanged both ways."""
    frame = rig.rig_frame({"descriptor": "flange"})
    rot = rig.quat_xyzw_to_matrix(POSE8[[4, 5, 6, 3]])
    model = rig.pose8_to_model(POSE8, frame)
    assert np.array_equal(model[:3], POSE8[:3])
    assert np.allclose(rig.quat_xyzw_to_matrix(model[[4, 5, 6, 3]]), rot, atol=1e-6)
    xyz, back = rig.pose_to_rig(POSE8[:3].astype(np.float64), rot, frame)
    assert np.array_equal(xyz, POSE8[:3]) and np.array_equal(back, rot)


def _fr3_client_pose(q: np.ndarray) -> np.ndarray:
    """The pose an FR3 client reports for the joints ``q``: the hand frame, 0.1034 m past the flange."""
    flange = rig.franka_flange_pose(q)
    rotation = flange[:3, :3] @ np.asarray(rig.FR3_HAND.turn)
    xyz = flange[:3, 3] + rig.FR3_HAND.tool_offset * flange[:3, 2]
    quat = rig.matrix_to_quat_xyzw(rotation)[[3, 0, 1, 2]]
    return np.concatenate([xyz, quat, [0.5]]).astype(np.float32)


def test_flange_check_against_the_forward_kinematics() -> None:
    q = np.array([0.1, -0.3, 0.05, -2.2, 0.02, 2.0, 0.8])
    stats = _stats()
    droid = rig.DroidRig(stats=stats, tile_size=(224, 416), antialias=True)
    exterior, wrist = _views(234, 416)
    obs = {
        "image.exterior": exterior,
        "image.wrist": wrist,
        "robot_state.ee_pose": _fr3_client_pose(q)[None, :7],
        "grip": np.array([0.5], np.float32),
        "robot_state.q": q[None],
    }
    view = droid.observe(obs)
    assert np.allclose(view.pose[:3], rig.franka_flange_pose(q)[:3, 3], atol=1e-5)
    # The same pose read as a sim client (no tool offset) is 10 cm off the flange.
    with pytest.raises(ValueError, match="forward kinematics"):
        droid.observe({**obs, "descriptor": "praxis.sim"})
    with pytest.raises(ValueError, match="7 joint angles"):
        droid.observe({**obs, "robot_state.q": q[:6]})


def test_control_modes() -> None:
    assert rig.control_mode_payload("none") is None
    payload = rig.control_mode_payload("droid_impedance")
    assert payload == rig.DROID_IMPEDANCE and payload is not rig.DROID_IMPEDANCE
    with pytest.raises(ValueError, match="control_mode"):
        rig.control_mode_payload("torque")


def test_commands_reach_the_target_in_the_client_frame() -> None:
    anchor = rig.pose8_to_model(POSE8, rig.FR3_HAND)
    target = rig.pose8_to_model(
        np.array([0.5, -0.05, 0.3, 0.2, 0.8, -0.3, 0.4, 0.6], np.float32), rig.FR3_HAND
    )
    rel = pose8_to_10d(target[None], anchor[None])
    mode = rig.control_mode_payload("droid_impedance")
    wire = rig.rel10_to_wire(rel, anchor, dt=0.1, mode=mode, frame=rig.FR3_HAND)
    command = wire[0]["robot_command"]
    xyz, rot = rig.pose_to_rig(
        target[:3].astype(np.float64), rig.quat_xyzw_to_matrix(target[[4, 5, 6, 3]]), rig.FR3_HAND
    )
    assert np.allclose(command["pose"][:3], xyz, atol=1e-5)
    assert np.allclose(command["pose"][3:].reshape(3, 3), rot, atol=1e-5)
    assert command["mode"] is mode and command["type"] == "cartesian_pos"
    assert wire[0]["target_grip"] == pytest.approx(target[7])
    assert set(wire[0]) == {"robot_command", "target_grip", "timestamp"}


def test_command_pose_matches_the_reference_bits() -> None:
    anchor = rig.pose8_to_model(POSE8, rig.FR3_HAND)
    rel = np.array([[0.01, -0.02, 0.03, 0.9, 0.1, -0.05, -0.1, 0.95, 0.2, 0.7]], np.float32)
    wire = rig.rel10_to_wire(rel, anchor, 1 / 15, None, rig.FR3_HAND)
    golden = [
        "0x1.d7b406p-2", "-0x1.9addb2p-4", "0x1.585204p-2", "0x1.b4c8bap-1",
        "-0x1.993a9ep-2", "0x1.577dc8p-2", "-0x1.d47588p-3", "-0x1.ba8488p-1",
        "-0x1.cab88cp-2", "0x1.e032f8p-2", "0x1.38c308p-2", "-0x1.a85008p-1",
    ]  # fmt: skip
    pose = wire[0]["robot_command"]["pose"]
    assert pose.dtype == np.float32 and np.array_equal(pose, _bits(golden))
    assert "mode" not in wire[0]["robot_command"]


def test_decode_actions_clips_and_unpacks() -> None:
    stats = _stats()
    rows, rel = rig.decode_actions(torch.full((1, 6, 40), 3.0), stats, depth=0)
    assert rows.shape == (21, 10) and rows.max() == 3.0
    assert np.allclose(rel[:, :3], stats.action_q99[:3])
    assert np.all(rel[:, 9] <= 1.0) and np.all(rel[:, 3:9] == 3.0)
    rows, _ = rig.decode_actions(torch.full((1, 6, 40), 3.0), stats, depth=1)
    assert rows.shape == (24, 10)


def test_proprio_of_the_window_and_its_current_pose() -> None:
    stats = _stats()
    poses = np.stack([POSE8 * 0.5, POSE8 * 0.75, POSE8])
    current, every = rig.proprio_tensors(poses, stats, "cpu")
    want = torch.from_numpy(rig.proprio_rows(poses, stats))
    assert current.shape == (1, 1, 10) and every.shape == (1, 3, 10)
    assert current.dtype == every.dtype == torch.float32
    assert torch.equal(every[0], want) and torch.equal(current[0], want[-1:])
    # The current pose is a view of the window rows: the poses go to the device once.
    assert current.untyped_storage().data_ptr() == every.untyped_storage().data_ptr()


def test_pose_stacks() -> None:
    stack = np.arange(25 * 7, dtype=np.float32).reshape(25, 7)
    obs = {"robot_state.ee_pose": stack, "grip": np.arange(25, dtype=np.float32)}
    assert np.array_equal(rig.extract_pose8(obs), np.append(stack[-1], 24.0))
    history = rig.pose8_history(obs, 21)
    assert np.array_equal(history[:, :7], stack[3:24]) and np.array_equal(
        history[:, 7], range(3, 24)
    )
    assert rig.pose8_history(obs, 24).shape == (24, 8)
    assert rig.pose8_history(obs, 25) is None
    assert rig.pose8_history({**obs, "grip": np.float32(0.5)}, 21) is None
    assert rig.pose8_history({"robot_state.ee_pose": stack}, 21) is None
    assert np.array_equal(rig.extract_pose8({**obs, "grip": np.float32(0.5)})[7:], [0.5])


def test_warmup_obs_runs_through_the_session() -> None:
    session = PraxisSession(
        rig=rig.DroidRig(stats=_stats(), tile_size=(224, 416), antialias=True),
        encode=lambda clip: torch.zeros(1, 48, 1 + (clip.shape[2] - 1) // 4, 14, 52),
        device="cpu",
        max_context_chunks=1,
    )
    depths = []
    for step, stack in enumerate((1, 25)):
        inputs = session.prepare(rig.warmup_obs(step=step, stack=stack))
        commands, _ = session.finish(inputs, torch.zeros(1, 6, 40))
        depths.append((inputs.depth, len(commands)))
    assert depths == [(0, 21), (1, 24)]

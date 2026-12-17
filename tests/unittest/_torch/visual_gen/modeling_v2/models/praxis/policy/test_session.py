# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Adapted from runwayml/praxis-1-oss via sgl-project/sglang PR 49872 (Apache-2.0).
"""The Praxis-1 context stream and session state against a port of the reference's own state machine.

The reference keeps every retained frame (float32) and encodes the current frame, the context clip and the
anchor frame separately on a later call. The port keeps only what later calls read and encodes once per call.
Both must give the same model inputs and commands on every call, at every context depth. CPU only, no
weights: a causal stand-in replaces the video encoder.
"""

import numpy as np
import pytest
import torch

from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.policy import (
    geometry,
    rig_droid,
    rig_yam,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.policy.episode import PraxisSession
from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.policy.stream import ContextStream

pytestmark = pytest.mark.cpu_only


class _CausalEncoder:
    """Causal stand-in for the video encoder: the first frame alone, then groups of 4 frames.

    Latent ``k`` mixes every frame up to the last frame of its group, weighted by the position in the clip,
    so it changes when the clip starts elsewhere. Every operation is an exactly rounded elementwise add,
    multiply or divide, or a sequential cumsum, so a prefix of a clip encodes to the same bits as the
    prefix of the clip's encode whatever the vector width.
    """

    WEIGHTS = ((0.5, -0.25, 0.125), (-0.75, 0.5, 0.25), (0.3, 0.6, -0.9), (1.1, -0.4, 0.2))

    def __init__(self) -> None:
        self.frames: list[int] = []

    def __call__(self, clip: torch.Tensor) -> torch.Tensor:
        assert clip.dtype == torch.float32 and clip.dim() == 5
        self.frames.append(int(clip.shape[2]))
        x = clip[0, :, :, ::16, ::16] / 255.0
        t = x.shape[1]
        feat = torch.stack([w[0] * x[0] + w[1] * x[1] + w[2] * x[2] for w in self.WEIGHTS])
        running = torch.cumsum(
            feat * torch.arange(1, t + 1, dtype=torch.float32).view(1, t, 1, 1), 1
        )
        ends = [4 * k for k in range((t - 1) // 4 + 1)]
        return (running[:, ends] * 0.01).unsqueeze(0).to(torch.bfloat16)


# ---------------------------------------------------------------------------------------------------------
# The reference: sglang's ContiguousStreamContext, PraxisSession and BimanualSession. Canvases come from
# the port's pure rig functions and are converted to float32, as the reference builds them.


class _RefStream:
    def __init__(self, action_chunk: int = 24, max_context_chunks: int = 3):
        geometry_ = geometry.contiguous_chunk_geometry(action_chunk, max_context_chunks + 1)
        self.first_len = geometry_[0][1]
        self.cont_len = geometry_[1][1] if len(geometry_) > 1 else 0
        self.lat_per_chunk = (action_chunk - 1) // 4 + 1
        self.max_context_chunks = int(max_context_chunks)
        self.max_raws = self.first_len + self.cont_len * (self.max_context_chunks - 1)
        self._clip = None
        self._poses = None

    def reset(self):
        self._clip = None
        self._poses = None

    @property
    def n_raws(self):
        return 0 if self._clip is None else int(self._clip.shape[2])

    @property
    def depth(self):
        raws = self.n_raws
        if raws < self.first_len:
            return 0
        return min(1 + (raws - self.first_len) // self.cont_len, self.max_context_chunks)

    @property
    def expected_next_rows(self):
        return self.first_len if self.n_raws == 0 else self.cont_len

    def boundary_offsets(self):
        offsets = [
            o for o, _ in geometry.contiguous_chunk_geometry(self.cont_len, self.max_context_chunks)
        ]
        return offsets[: self.depth]

    def append_executed(self, clip, poses=None):
        raws = int(clip.shape[2])
        if raws != self.expected_next_rows:
            raise ValueError("bad chunk")
        was_empty = self._clip is None
        self._clip = clip if self._clip is None else torch.cat([self._clip, clip], dim=2)
        aligned = self._poses is not None or was_empty
        if poses is not None and len(poses) == raws and aligned:
            rows = np.asarray(poses, dtype=np.float32)
            self._poses = rows if self._poses is None else np.concatenate([self._poses, rows], 0)
        else:
            self._poses = None
        if self.n_raws > self.max_raws:
            drop = self.n_raws - self.max_raws
            self._clip = self._clip[:, :, drop:]
            if self._poses is not None:
                self._poses = self._poses[drop:]

    def cleans(self, encode):
        depth = self.depth
        if depth == 0:
            return []
        n_raws = self.first_len + self.cont_len * (depth - 1)
        latents = encode(self._clip[:, :, :n_raws])
        n = self.lat_per_chunk
        return [latents.narrow(-3, k * n, n).contiguous() for k in range(depth)]

    def anchor_frame(self):
        return None if self._clip is None else self._clip[:, :, :1]

    def boundary_poses(self):
        if self._poses is None or self.depth == 0:
            return None
        if len(self._poses) != self.n_raws:
            return None
        offsets = self.boundary_offsets()
        if not offsets or offsets[-1] >= len(self._poses):
            return None
        return np.stack([self._poses[o] for o in offsets], axis=0)


class _RefSession:
    """The state machine shared by sglang's PraxisSession and BimanualSession."""

    def __init__(self, *, encode, stats, max_context_chunks, exec_horizon=None, n_chunks=4):
        self.encode = encode
        self.stats = stats
        self.prompt = ""
        self.exec_horizon = exec_horizon
        self.max_context_chunks = max(0, min(int(max_context_chunks), int(n_chunks) - 1))
        self.stateless = self.max_context_chunks == 0 or (
            self.exec_horizon is not None and self.exec_horizon < 24
        )
        self.stream = _RefStream(24, max(self.max_context_chunks, 1))
        self.chunk_index = 0
        self.restart_count = 0
        self._boundary_latents = []
        self._boundary_poses = []
        self._cap = self.max_context_chunks + 1

    def restart(self):
        self.restart_count += 1
        self._boundary_latents = []
        self._boundary_poses = []
        self.stream.reset()

    def _append_executed(self, obs, **append):
        raise NotImplementedError("each rig's session appends its own executed frames")

    def _override(self, obs):
        if bool(obs.get("reset_context") or obs.get("__reset_context__")):
            self.restart()
        override = obs.get("task") or obs.get("prompt")
        if override:
            if isinstance(override, bytes):
                override = override.decode("utf-8", "replace")
            new = str(override).strip()
            if new and new != self.prompt:
                self.prompt = new

    def _window(self, current, pose_now, obs, **append):
        if self.stateless:
            self.restart()
        elif self._boundary_latents:
            self._append_executed(obs, **append)
        latent = self.encode(current)
        self._boundary_latents = [*self._boundary_latents, latent.detach()][-self._cap :]
        pose = np.asarray(pose_now, dtype=np.float32)
        self._boundary_poses = [*self._boundary_poses, pose][-self._cap :]
        cleans = self.stream.cleans(self.encode)
        depth = len(cleans)
        anchor_frame = self.stream.anchor_frame()
        anchor = self._boundary_latents[-1] if anchor_frame is None else self.encode(anchor_frame)
        if depth == 0:
            poses = pose_now[None].astype(np.float32)
        elif self.stream.boundary_poses() is not None:
            poses = np.concatenate([self.stream.boundary_poses(), pose_now[None]], 0)
            poses = poses.astype(np.float32)
        else:
            n = min(depth + 1, len(self._boundary_poses))
            poses = np.stack(self._boundary_poses[-n:], axis=0).astype(np.float32)
        return anchor, cleans, depth, poses


class _RefDroidSession(_RefSession):
    """sglang's PraxisSession."""

    def __init__(self, *, tile_size, antialias, **kwargs):
        super().__init__(**kwargs)
        self.tile_size, self.antialias = tile_size, antialias
        self.mode = rig_droid.control_mode_payload("droid_impedance")
        self.frame = rig_droid.TURNED_FLANGE

    def prepare(self, obs):
        self._override(obs)
        frame = rig_droid.rig_frame(obs)
        pose8 = rig_droid.pose8_to_model(rig_droid.extract_pose8(obs), frame)
        rig_droid.check_flange(obs, pose8)
        current = rig_droid.current_clip(obs, self.tile_size, None, self.antialias).float()
        anchor, cleans, depth, poses = self._window(current, pose8, obs, frame=frame)
        proprio, proprio_all = rig_droid.proprio_tensors(poses, self.stats, "cpu")
        self.frame = frame
        return dict(
            anchor=anchor,
            cleans=cleans,
            boundary_poses=poses,
            proprio=proprio,
            proprio_all=proprio_all,
            depth=depth,
            pose_now=pose8,
            chunk_index=self.chunk_index,
            prompt=geometry.text_encoder_prompt(self.prompt),
        )

    def _append_executed(self, obs, *, frame):
        need = self.stream.expected_next_rows
        executed = rig_droid.executed_clip(obs, need, self.tile_size, None, self.antialias)
        if executed is None:
            self.restart()
            return
        clip, rows = executed
        if rows is not None:
            rows = rig_droid.pose8_to_model(rows, frame)
        self.stream.append_executed(clip.float(), rows)

    def finish(self, inputs, pred_action):
        _, rel = rig_droid.decode_actions(pred_action, self.stats, inputs["depth"])
        wire = rig_droid.rel10_to_wire(rel, inputs["pose_now"], 1 / 15, self.mode, self.frame)
        self.chunk_index += 1
        return wire if self.exec_horizon is None else wire[: self.exec_horizon]


class _RefYamSession(_RefSession):
    """sglang's BimanualSession."""

    def __init__(self, *, tile_size, **kwargs):
        super().__init__(**kwargs)
        self.tile_size = tile_size

    def prepare(self, obs):
        self._override(obs)
        pose16 = rig_yam.extract_pose16(obs)
        stacks = rig_yam.view_stacks(obs)
        current = rig_yam.canvas_clip({v: s[-1:] for v, s in stacks.items()}, *self.tile_size)
        anchor, cleans, depth, poses = self._window(current.float(), pose16, obs, stacks=stacks)
        proprio, proprio_all = rig_yam.proprio_tensors(poses, self.stats, "cpu")
        return dict(
            anchor=anchor,
            cleans=cleans,
            boundary_poses=poses,
            proprio=proprio,
            proprio_all=proprio_all,
            depth=depth,
            pose_now=pose16,
            chunk_index=self.chunk_index,
            prompt=geometry.text_encoder_prompt(self.prompt),
        )

    def _append_executed(self, obs, *, stacks):
        need = self.stream.expected_next_rows
        if any(s.shape[0] < need + 1 for s in stacks.values()):
            self.restart()
            return
        clip = rig_yam.canvas_clip(
            {v: s[-(need + 1) : -1] for v, s in stacks.items()}, *self.tile_size
        )
        self.stream.append_executed(clip.float(), rig_yam.pose16_history(obs, need))

    def finish(self, inputs, pred_action):
        _, rel = rig_yam.decode_actions(pred_action, self.stats, inputs["depth"])
        wire = rig_yam.rel20_to_wire(rel, inputs["pose_now"], 1 / 15)
        self.chunk_index += 1
        return wire if self.exec_horizon is None else wire[: self.exec_horizon]


# ---------------------------------------------------------------------------------------------------------
# Observations and call sequences.

_TILE = (32, 64)
_DROID_VIEW = (72, 128)  # 16:9: crop-free, resized to the 36x64 fit size, trimmed to the tile
_YAM_VIEW = (40, 64)  # 16:10: fits a 32x64 tile without a resize


def _quats(rng: np.random.Generator, n: int) -> np.ndarray:
    q = rng.normal(size=(n, 4))
    return q / np.linalg.norm(q, axis=1, keepdims=True)


def _stats(rng: np.random.Generator, dim: int) -> geometry.NormStats:
    return geometry.NormStats.from_config(
        {
            "action_q01": (rng.normal(size=dim) - 1).tolist(),
            "action_q99": (rng.normal(size=dim) + 1).tolist(),
            "proprio_mean": rng.normal(size=dim).tolist(),
            "proprio_std": np.abs(rng.normal(size=dim)).tolist(),
        }
    )


def _droid_obs(rng: np.random.Generator, frames: int, pose_rows: int, **extra) -> dict:
    ee = np.concatenate([rng.normal(size=(pose_rows, 3)) * 0.3, _quats(rng, pose_rows)], 1)
    obs = {
        "image.exterior": rng.integers(0, 256, (frames, *_DROID_VIEW, 3), dtype=np.uint8),
        "image.wrist": rng.integers(0, 256, (frames, *_DROID_VIEW, 3), dtype=np.uint8),
        "robot_state.ee_pose": ee.astype(np.float32),
        "grip": (rng.random(pose_rows) * 1.2).astype(np.float32),
    }
    obs.update(extra)
    return obs


def _yam_obs(rng: np.random.Generator, frames: int, pose_rows: int, **extra) -> dict:
    obs: dict = {}
    for side in rig_yam.SIDES:
        ee = np.concatenate([rng.normal(size=(pose_rows, 3)) * 0.3, _quats(rng, pose_rows)], 1)
        obs[f"robot_state.{side}.ee_pose"] = ee.astype(np.float32)
        obs[f"grip.{side}"] = (rng.random(pose_rows) * 1.2).astype(np.float32)
    for view in rig_yam.VIEWS:
        obs[rig_yam.VIEW_KEY_CANDIDATES[view][0]] = rng.integers(
            0, 256, (frames, *_YAM_VIEW, 3), dtype=np.uint8
        )
    obs.update(extra)
    return obs


# (frames per view, pose rows, extra observation keys) of each call.
_CALLS = (
    (1, 1, {"task": "pick the cube"}),  # first call: no context
    (25, 25, {}),  # the first chunk of the window takes the last 21 executed frames
    (25, 25, {}),
    (25, 25, {"descriptor": "praxis.sim"}),  # another pose frame (single arm)
    (25, 25, {}),
    (25, 1, {}),  # no pose history: the pose stream breaks until the next restart
    (25, 25, {}),
    (25, 25, {"task": "  place it  "}),
    (23, 23, {}),  # a stack too short for 24 executed frames: cold start
    (22, 22, {}),  # exactly the 21 executed frames of a first chunk and the current one
    (25, 25, {}),
    (25, 25, {"reset_context": True}),
    (25, 25, {}),
    (25, 25, {"prompt": b"bytes prompt"}),
    (25, 25, {}),
    (25, 25, {}),
)


def _sessions(embodiment: str, rng: np.random.Generator, **kwargs):
    encoders = (_CausalEncoder(), _CausalEncoder())
    if embodiment == "droid":
        stats = _stats(rng, rig_droid.ACTION_DIM)
        reference = _RefDroidSession(
            encode=encoders[0], stats=stats, tile_size=_TILE, antialias=True, **kwargs
        )
        rig = rig_droid.DroidRig(
            stats=stats, control_mode="droid_impedance", tile_size=_TILE, antialias=True
        )
    else:
        stats = _stats(rng, rig_yam.ACTION_DIM)
        reference = _RefYamSession(encode=encoders[0], stats=stats, tile_size=_TILE, **kwargs)
        rig = rig_yam.YamRig(stats=stats, tile_size=_TILE)
    port = PraxisSession(rig=rig, encode=encoders[1], device="cpu", **kwargs)
    return reference, port, encoders


def _assert_same_inputs(ref: dict, inputs) -> None:
    assert torch.equal(ref["anchor"], inputs.anchor)
    if ref["cleans"]:
        assert torch.equal(torch.cat(ref["cleans"], dim=2), inputs.clean)
    else:
        assert inputs.clean is None
    assert ref["depth"] == inputs.depth
    assert np.array_equal(ref["boundary_poses"], inputs.boundary_poses)
    assert torch.equal(ref["proprio"], inputs.proprio)
    assert torch.equal(ref["proprio_all"], inputs.proprio_all)
    assert np.array_equal(ref["pose_now"], inputs.pose_now)
    assert ref["chunk_index"] == inputs.chunk_index
    assert ref["prompt"] == inputs.prompt


def _assert_same_commands(ref: list, port: list) -> None:
    assert len(ref) == len(port)
    for a, b in zip(ref, port, strict=True):
        assert list(a) == list(b)
        for key in a:
            x, y = a[key], b[key]
            if isinstance(x, dict):
                assert list(x) == list(y)
                assert np.array_equal(x["pose"], y["pose"]) and x.get("mode") == y.get("mode")
            else:
                assert x == y


def _run(embodiment: str, calls, **kwargs) -> tuple[PraxisSession, list[int], list[int]]:
    rng = np.random.default_rng(7)
    reference, port, (ref_encoder, port_encoder) = _sessions(embodiment, rng, **kwargs)
    make_obs = _droid_obs if embodiment == "droid" else _yam_obs
    packed = 4 * (rig_droid.ACTION_DIM if embodiment == "droid" else rig_yam.ACTION_DIM)
    for frames, pose_rows, extra in calls:
        obs = make_obs(rng, frames, pose_rows, **extra)
        encodes = len(port_encoder.frames)
        ref_inputs = reference.prepare(obs)
        inputs = port.prepare(obs)
        _assert_same_inputs(ref_inputs, inputs)
        assert len(port_encoder.frames) == encodes + 1
        tokens = torch.from_numpy(rng.normal(size=(1, 6, packed)).astype(np.float32))
        commands, rows = port.finish(inputs, tokens)
        _assert_same_commands(reference.finish(ref_inputs, tokens), commands)
        assert len(rows) == (21 if inputs.depth == 0 else 24)
        assert reference.restart_count == port.restart_count
        assert reference.stream.n_raws == port.stream.n_raws
        # Between calls only the raws a later window reads stay, as uint8; none at one context chunk.
        kept = port.stream.retained_frames
        expected = min(port.stream.n_raws, port.stream.retained_raws)
        if port.max_context_chunks <= 1 or expected == 0:
            assert kept is None
        else:
            assert kept.dtype == torch.uint8 and kept.shape[2] == expected
    return port, ref_encoder.frames, port_encoder.frames


@pytest.mark.parametrize("max_context_chunks", [1, 3])
@pytest.mark.parametrize("embodiment", ["droid", "yam"])
def test_session_matches_the_reference(embodiment: str, max_context_chunks: int) -> None:
    """Same inputs and commands on every call, with restarts, short stacks and a broken pose stream."""
    port, ref_frames, port_frames = _run(
        embodiment, _CALLS, max_context_chunks=max_context_chunks, exec_horizon=24
    )
    assert port.restart_count == 2 and port.chunk_index == len(_CALLS)
    # One encode per call: the current frame on a cold start, the context window otherwise.
    cold = {0, 8, 11}
    windows = {1: {21}, 3: {21, 45, 69}}[max_context_chunks]
    assert len(port_frames) == len(_CALLS)
    for i, frames in enumerate(port_frames):
        assert frames == 1 if i in cold else frames in windows
    # The reference encodes the current frame, the context clip and the anchor frame of a later call.
    assert len(ref_frames) == 3 * len(_CALLS) - 2 * len(cold)


@pytest.mark.parametrize(
    "max_context_chunks, exec_horizon", [(0, 24), (3, 12)], ids=["no_context", "short_horizon"]
)
@pytest.mark.parametrize("embodiment", ["droid", "yam"])
def test_stateless_session_matches_the_reference(
    embodiment: str, max_context_chunks: int, exec_horizon: int
) -> None:
    port, _, port_frames = _run(
        embodiment, _CALLS[:6], max_context_chunks=max_context_chunks, exec_horizon=exec_horizon
    )
    assert port.stateless and port_frames == [1] * 6 and port.restart_count == 6


def test_depth_one_reads_no_frame_of_an_earlier_call() -> None:
    """At one context chunk a later window holds only frames that arrived with its call."""
    later = _droid_obs(np.random.default_rng(1), 25, 25)
    inputs = []
    for seed in (2, 3):
        rng = np.random.default_rng(seed)
        _, port, _ = _sessions("droid", np.random.default_rng(0), max_context_chunks=1)
        for frames in (1, 25, 25):
            port.finish(port.prepare(_droid_obs(rng, frames, frames)), torch.zeros(1, 6, 40))
        assert port.stream.retained_frames is None
        inputs.append(port.prepare(later))
    assert inputs[0].depth == inputs[1].depth == 1
    assert torch.equal(inputs[0].anchor, inputs[1].anchor)
    assert torch.equal(inputs[0].clean, inputs[1].clean)


def test_depth_three_keeps_the_raws_of_later_windows_as_uint8() -> None:
    rng = np.random.default_rng(4)
    _, port, _ = _sessions("droid", np.random.default_rng(0), max_context_chunks=3)
    retained = []
    for frames in (1, 25, 25, 25, 25):
        port.finish(port.prepare(_droid_obs(rng, frames, frames)), torch.zeros(1, 6, 40))
        kept = port.stream.retained_frames
        retained.append(None if kept is None else (kept.dtype, int(kept.shape[2])))
    assert retained == [
        None,
        (torch.uint8, 21),
        (torch.uint8, 45),
        (torch.uint8, 45),
        (torch.uint8, 45),
    ]


@pytest.mark.parametrize("max_context_chunks", [1, 2, 3])
def test_stream_matches_the_reference_stream(max_context_chunks: int) -> None:
    rng = np.random.default_rng(max_context_chunks)
    reference = _RefStream(24, max_context_chunks)
    stream = ContextStream(24, max_context_chunks)
    for step in range(14):
        if step == 9:
            reference.reset()
            stream.reset()
        raws = stream.expected_next_rows
        assert raws == reference.expected_next_rows
        clip = torch.from_numpy(rng.integers(0, 256, (1, 3, raws, 4, 4), dtype=np.uint8))
        pose_rows = 1 if step == 5 else raws
        poses = None if step == 11 else rng.normal(size=(pose_rows, 8)).astype(np.float32)
        reference.append_executed(clip.float(), poses)
        window = stream.append(clip, poses)
        assert (stream.n_raws, stream.depth) == (reference.n_raws, reference.depth)
        assert window.depth == reference.depth
        assert torch.equal(window.clip.float(), reference._clip[:, :, : stream.n_raws])
        ref_poses = reference.boundary_poses()
        if ref_poses is None:
            assert window.boundary_poses is None
        else:
            assert np.array_equal(window.boundary_poses, ref_poses)
        kept = stream.retained_frames
        assert (0 if kept is None else kept.shape[2]) == min(stream.n_raws, stream.retained_raws)
    with pytest.raises(ValueError, match="raws"):
        stream.append(torch.zeros(1, 3, 5, 4, 4, dtype=torch.uint8))

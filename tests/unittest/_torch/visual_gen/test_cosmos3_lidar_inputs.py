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
"""Tests for the LiDAR request validation and input loaders of joint camera + LiDAR Cosmos3.

CPU tests use the bytes of small synthetic range-map archives, safetensors files and tensor
clips, whose expected range views are computed independently in the test.
"""

import bz2
import gzip
import io
import json
import lzma
import math
import tarfile
import traceback
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from safetensors.torch import save as save_safetensors
from test_cosmos3_multiview_pipeline import _MP4_HEADER

import tensorrt_llm._torch.visual_gen.models.cosmos3.lidar_inputs as lidar_inputs_module
from tensorrt_llm._torch.visual_gen.models.cosmos3.lidar_inputs import (
    Cosmos3JointRequest,
    Cosmos3LidarRequest,
    LidarRangeProjection,
    circular_pad_range_view,
    joint_lidar_num_sweeps,
    list_rangemap_sweep_ids,
    load_joint_lidar_inputs,
    load_lidar_condition_clip,
    load_lidar_control_clip,
    normalize_intensity_values,
    pad_sweeps,
    require_joint_control_frame_ids,
    resolve_joint_lidar_request,
    synthesize_lidar_frame_ids,
    validate_lidar_extra_param,
    validate_wsm_extra_param,
)
from tensorrt_llm._torch.visual_gen.models.cosmos3.multiview_request import round_up_num_frames
from tensorrt_llm._torch.visual_gen.models.cosmos3.transfer import TRANSFER_HINT_KEYS

# The checkpoint's lidar_vae/config.json range_projection.
RANGE_PROJECTION_CONFIG = {
    "azimuth_end_degrees": -180.0,
    "azimuth_endpoint": False,
    "azimuth_start_degrees": 180.0,
    "coordinate_system": "x_forward_y_left_z_up",
    "intensity_encoding": "unit",
    "invalid_range_m": 0.0,
    "max_range_m": 100.0,
    "min_range_m": 5.0,
    "model_width": 1808,
    "model_width_transform": "circular_pad",
    "native_height": 128,
    "native_width": 3600,
    "return_selection": "nearest",
    "semantic_height": 128,
    "semantic_width": 1800,
    "sensor": "pandar128",
    "validity_threshold": 0.5,
}
PROJECTION = LidarRangeProjection.from_config(RANGE_PROJECTION_CONFIG)
H, W_NATIVE, W_SEM, W_MODEL = 128, 3600, 1800, 1808
PAD = (W_MODEL - W_SEM) // 2


# ------------------------------------------------------------------------------------------
# Synthetic fixtures
# ------------------------------------------------------------------------------------------


def _sweep_points(k):
    """Sparse returns of sweep ``k``: (row, native col, range m, intensity); all fp16-exact."""
    return [
        (0, 0, 10.0 + k, 0.25),
        (0, 1, 7.0 + k, 0.75),  # nearer return of the same semantic ray (0, 0)
        (5, 3599, 20.5, 0.5),  # last semantic column: wraps into the left padding
        (2, 4, 9.0, 0.125),  # equal ranges: the first column's return wins
        (2, 5, 9.0, 1.0),
        (127, 10, 0.0, 0.5),  # zero range: empty ray
        (64, 1000, 50.0, 0.0),  # valid ray with zero measured intensity
        (3, 3, 30.0 + k, 0.375),  # only the odd column of semantic ray (3, 1) returns
        (100, 2, 99.5, 0.625),  # first semantic columns: wrap into the right padding
    ]


def _sparse_arrays(points, with_intensity):
    arrays = {
        "row": np.array([p[0] for p in points], dtype=np.uint8),
        "col": np.array([p[1] for p in points], dtype=np.uint16),
        "range": np.array([p[2] for p in points], dtype=np.float16),
    }
    if with_intensity:
        arrays["intensity"] = np.array([p[3] for p in points], dtype=np.float16)
    return arrays


def _npz_bytes(array):
    buffer = io.BytesIO()
    np.savez(buffer, array)
    return buffer.getvalue()


def _add_member(tar, name, payload):
    info = tarfile.TarInfo(name)
    info.size = len(payload)
    tar.addfile(info, io.BytesIO(payload))


def _tar(sweeps, *, clip="clip0", metadata=None, extra_members=()):
    """Bytes of a range-map tar archive.

    ``sweeps``: {source_frame_id: {kind: array}}; ``extra_members``: (name, bytes).
    """
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as tar:
        for frame_id, arrays in sweeps.items():
            for kind, array in arrays.items():
                _add_member(tar, f"{clip}.{frame_id:06d}.lidar_{kind}.npz", _npz_bytes(array))
        if metadata is not None:
            _add_member(tar, f"{clip}.lidar_metadata.json", json.dumps(metadata).encode())
        for name, payload in extra_members:
            _add_member(tar, name, payload)
    return buffer.getvalue()


def _sweeps_tar(frame_ids, *, with_intensity):
    sweeps = {
        frame_id: _sparse_arrays(_sweep_points(index), with_intensity)
        for index, frame_id in enumerate(frame_ids)
    }
    return _tar(sweeps)


def _safetensors(tensors):
    return save_safetensors(tensors)


def _torch_file(obj):
    buffer = io.BytesIO()
    torch.save(obj, buffer)
    return buffer.getvalue()


def _expected_view(points, *, with_intensity, native_width=W_NATIVE):
    """Independent reference: per semantic ray, the nearest non-empty native return."""
    factor = native_width // W_SEM
    semantic = torch.zeros(3, H, W_SEM)
    best = {}
    for row, col, rng, intensity in points:
        rng = float(np.float16(rng))
        if rng <= 0:
            continue
        key = (row, col // factor)
        # Ties keep the lower native column, which comes first in the pooled group.
        if key not in best or rng < best[key][0] or (rng == best[key][0] and col < best[key][2]):
            best[key] = (rng, float(np.float16(intensity)), col)
    for (row, sem_col), (rng, intensity, _) in best.items():
        semantic[0, row, sem_col] = rng
        semantic[1, row, sem_col] = intensity if with_intensity else 1.0
        semantic[2, row, sem_col] = 1.0
    model_cols = [(j - PAD) % W_SEM for j in range(W_MODEL)]
    return semantic[:, :, model_cols]


def _expected_clip(num_sweeps, *, with_intensity):
    views = [
        _expected_view(_sweep_points(k), with_intensity=with_intensity) for k in range(num_sweeps)
    ]
    return torch.stack(views, dim=1)


def _random_metric_clip(num_sweeps, width, seed=0, height=H):
    gen = torch.Generator().manual_seed(seed)
    valid = (torch.rand(num_sweeps, height, width, generator=gen) > 0.3).float()
    rng = (5 + 95 * torch.rand(num_sweeps, height, width, generator=gen)) * valid
    intensity = torch.rand(num_sweeps, height, width, generator=gen) * valid
    return torch.stack([rng, intensity, valid])


# Request inputs. The request checks read only the header bytes, so these two-sweep inputs
# stand in for the inputs of any sweep count.
CONTROL_TAR = _sweeps_tar([0, 3], with_intensity=False)
TARGET_TAR = _sweeps_tar([0, 3], with_intensity=True)
CONTROL_SAFETENSORS = _safetensors({"frames": _random_metric_clip(2, W_SEM)})
TENSOR_CLIP = _torch_file(_random_metric_clip(1, W_MODEL))


# ------------------------------------------------------------------------------------------
# Frame counts and canvas
# ------------------------------------------------------------------------------------------


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "num_frames, snapped, sweeps",
    [(61, 61, 20), (93, 93, 31), (297, 297, 99), (60, 61, 20), (62, 65, 22), (1, 1, 1), (5, 5, 2)],
)
def test_frame_counts(num_frames, snapped, sweeps):
    # Joint requests use the camera request's rounding of the frame count.
    assert round_up_num_frames(num_frames) == snapped
    assert joint_lidar_num_sweeps(snapped, camera_fps=30.0, lidar_fps=10.0) == sweeps


@pytest.mark.cpu_only
def test_frame_counts_reject_invalid():
    with pytest.raises(ValueError):
        joint_lidar_num_sweeps(0, camera_fps=30.0, lidar_fps=10.0)
    with pytest.raises(ValueError):
        joint_lidar_num_sweeps(61, camera_fps=0.0, lidar_fps=10.0)


@pytest.mark.cpu_only
def test_synthesized_frame_ids():
    ids = synthesize_lidar_frame_ids(4, camera_fps=30.0, lidar_fps=10.0)
    assert ids.dtype == torch.int64 and ids.tolist() == [0, 3, 6, 9]
    with pytest.raises(ValueError):
        synthesize_lidar_frame_ids(4, camera_fps=30.0, lidar_fps=7.0)
    with pytest.raises(ValueError):
        synthesize_lidar_frame_ids(0, camera_fps=30.0, lidar_fps=10.0)
    with pytest.raises(ValueError):
        synthesize_lidar_frame_ids(4, camera_fps=10.0, lidar_fps=30.0)


@pytest.mark.cpu_only
def test_projection_from_config():
    assert (PROJECTION.native_height, PROJECTION.native_width) == (128, 3600)
    assert (PROJECTION.semantic_width, PROJECTION.model_width) == (1800, 1808)
    assert PROJECTION.column_pool_factor == 2
    assert PROJECTION.with_native_width(1800).column_pool_factor == 1
    with pytest.raises(ValueError):
        PROJECTION.with_native_width(2700)
    with pytest.raises(ValueError):
        LidarRangeProjection.from_config(dict(RANGE_PROJECTION_CONFIG, semantic_width=1700))
    with pytest.raises(ValueError):
        LidarRangeProjection.from_config(dict(RANGE_PROJECTION_CONFIG, model_width=1807))


@pytest.mark.cpu_only
def test_circular_pad_wraps_azimuth():
    video = torch.arange(W_SEM, dtype=torch.float32).view(1, 1, 1, W_SEM)
    padded = circular_pad_range_view(video, model_width=W_MODEL)
    expected = [(j - PAD) % W_SEM for j in range(W_MODEL)]
    assert padded.flatten().tolist() == [float(v) for v in expected]
    assert circular_pad_range_view(video, model_width=W_SEM) is video
    with pytest.raises(ValueError):
        circular_pad_range_view(video, model_width=W_SEM + 1)


@pytest.mark.cpu_only
def test_pad_sweeps_mirrors_in_time():
    clip = torch.arange(3, dtype=torch.float32).view(1, 3, 1, 1)
    assert pad_sweeps(clip, 7).flatten().tolist() == [0, 1, 2, 2, 1, 1, 2]
    assert pad_sweeps(clip, 2) is clip
    single = torch.full((1, 1, 1, 1), 5.0)
    assert pad_sweeps(single, 3).flatten().tolist() == [5.0, 5.0, 5.0]


@pytest.mark.cpu_only
def test_normalize_intensity_values():
    assert np.array_equal(
        normalize_intensity_values(np.array([0, 51, 255], dtype=np.uint8)),
        np.array([0, 51, 255], dtype=np.float32) / 255.0,
    )
    clipped = normalize_intensity_values(np.array([-5e-4, 0.5, 1.0005], dtype=np.float32))
    assert clipped.tolist() == [0.0, 0.5, 1.0]
    for bad in (np.array([1.01]), np.array([np.nan]), np.array([-1], dtype=np.int16)):
        with pytest.raises(ValueError):
            normalize_intensity_values(bad)


# ------------------------------------------------------------------------------------------
# Range-map archives
# ------------------------------------------------------------------------------------------


@pytest.mark.cpu_only
def test_tar_control_matches_independent_reference():
    data = _sweeps_tar([0, 3, 6, 9], with_intensity=False)
    assert list_rangemap_sweep_ids(data) == [0, 3, 6, 9]
    clip, frame_ids = load_lidar_control_clip(data, max_sweeps=3, projection=PROJECTION)
    assert clip.dtype == torch.float32 and tuple(clip.shape) == (3, 3, H, W_MODEL)
    assert clip.is_contiguous()
    assert frame_ids.dtype == torch.int64 and frame_ids.tolist() == [0, 3, 6]
    assert torch.equal(clip, _expected_clip(3, with_intensity=False))
    # HD-map control: unit intensity exactly on the valid rays.
    assert torch.equal(clip[1], clip[2])


@pytest.mark.cpu_only
def test_tar_control_spanning_several_chunks():
    ids = list(range(0, 33, 3))  # 11 sweeps: more than one rasterization chunk
    data = _sweeps_tar(ids, with_intensity=True)
    clip, frame_ids = load_lidar_control_clip(data, max_sweeps=None, projection=PROJECTION)
    assert frame_ids.tolist() == ids
    # An archive with intensity members is still read as an HD-map control.
    assert torch.equal(clip, _expected_clip(len(ids), with_intensity=False))


@pytest.mark.cpu_only
def test_tar_read_from_bytes_matches_the_same_archive_on_disk(tmp_path):
    # The loaders take the file contents: the bytes a client reads from the archive's file.
    path = tmp_path / "control.tar"
    with tarfile.open(path, "w") as tar:
        for kind, array in _sparse_arrays(_sweep_points(0), False).items():
            _add_member(tar, f"clip0.000000.lidar_{kind}.npz", _npz_bytes(array))
    clip, frame_ids = load_lidar_control_clip(
        path.read_bytes(), max_sweeps=1, projection=PROJECTION
    )
    assert frame_ids.tolist() == [0]
    assert torch.equal(clip, _expected_clip(1, with_intensity=False))


@pytest.mark.cpu_only
def test_tar_condition_keeps_measured_intensity():
    data = _sweeps_tar([0, 3, 6, 9], with_intensity=True)
    control_ids = torch.tensor([0, 3, 6, 9], dtype=torch.int64)
    clip = load_lidar_condition_clip(
        data,
        num_conditional_sweeps=2,
        num_lidar_sweeps=4,
        control_frame_ids=control_ids,
        projection=PROJECTION,
    )
    assert clip.dtype == torch.float32 and tuple(clip.shape) == (3, 2, H, W_MODEL)
    assert torch.equal(clip, _expected_clip(2, with_intensity=True))
    # Without recorded control IDs the archive's own first sweeps are read.
    same = load_lidar_condition_clip(
        data,
        num_conditional_sweeps=2,
        num_lidar_sweeps=4,
        control_frame_ids=None,
        projection=PROJECTION,
    )
    assert torch.equal(same, clip)


@pytest.mark.cpu_only
def test_tar_condition_integer_intensity():
    points = [(1, 2, 12.0, 0), (1, 6, 13.0, 0)]
    arrays = _sparse_arrays(points, with_intensity=False)
    arrays["intensity"] = np.array([51, 255], dtype=np.uint8)
    data = _tar({0: arrays, 3: arrays})
    clip = load_lidar_condition_clip(
        data,
        num_conditional_sweeps=1,
        num_lidar_sweeps=2,
        control_frame_ids=None,
        projection=PROJECTION,
    )
    # 8-bit intensities are divided by 255 in float32.
    assert clip[1, 0, 1, PAD + 1].item() == float(np.float32(51) / np.float32(255))
    assert clip[1, 0, 1, PAD + 3].item() == 1.0


def _condition(data, count=2, num_sweeps=4, ids=(0, 3, 6, 9)):
    control_ids = None if ids is None else torch.tensor(ids, dtype=torch.int64)
    return load_lidar_condition_clip(
        data,
        num_conditional_sweeps=count,
        num_lidar_sweeps=num_sweeps,
        control_frame_ids=control_ids,
        projection=PROJECTION,
    )


@pytest.mark.cpu_only
def test_tar_condition_rejections():
    full = _sweeps_tar([0, 3, 6, 9], with_intensity=True)
    # Prefix sweep 3 is missing from the condition archive.
    gap = _sweeps_tar([0, 6, 9], with_intensity=True)
    with pytest.raises(ValueError, match="do not match control prefix"):
        _condition(gap)
    # Measured targets need intensity members.
    no_intensity = _sweeps_tar([0, 3], with_intensity=False)
    with pytest.raises(ValueError, match="missing"):
        _condition(no_intensity)
    # Out-of-range and length-mismatched intensities.
    arrays = _sparse_arrays(_sweep_points(0), with_intensity=True)
    bad_value = dict(arrays, intensity=np.full(arrays["range"].shape, 1.5, dtype=np.float16))
    with pytest.raises(ValueError, match="intensity"):
        _condition(_tar({0: bad_value, 3: arrays}), count=1)
    bad_len = dict(arrays, intensity=arrays["intensity"][:-1])
    with pytest.raises(ValueError, match="share one length"):
        _condition(_tar({0: bad_len, 3: arrays}), count=1)
    # Sweep count must leave at least one sweep to generate.
    for count in (0, 4, 5):
        with pytest.raises(ValueError, match="at least one sweep"):
            _condition(full, count=count)
    # Archive shorter than the prefix when the control recorded no IDs.
    with pytest.raises(ValueError, match="needs 3 sweeps"):
        _condition(_sweeps_tar([0, 3], with_intensity=True), count=3, ids=None)
    # Unsupported condition formats: safetensors, unknown bytes, a path string.
    frames = _safetensors({"frames": _random_metric_clip(2, W_SEM)})
    with pytest.raises(ValueError, match="lidar.condition must be"):
        _condition(frames, ids=None)
    with pytest.raises(ValueError, match="lidar.condition must be"):
        _condition(b"not a lidar clip", ids=None)
    with pytest.raises(ValueError, match="lidar.condition must be bytes, got str"):
        _condition("/data/target.tar", ids=None)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "case",
    [
        "empty",
        "malformed_name",
        "duplicate_member",
        "inconsistent_clip",
        "missing_range",
        "row_out_of_range",
        "col_out_of_range",
        "bad_metadata",
        "length_mismatch",
    ],
)
def test_tar_parse_rejections(case):
    arrays = _sparse_arrays(_sweep_points(0), with_intensity=False)
    if case == "empty":
        data = _tar({}, extra_members=[("readme.txt", b"x")])
    elif case == "malformed_name":
        data = _tar({0: arrays}, extra_members=[("clip0.abc.lidar_row.npz", b"")])
    elif case == "duplicate_member":
        dup = _npz_bytes(arrays["row"])
        data = _tar({0: arrays}, extra_members=[("clip0.000000.lidar_row.npz", dup)])
    elif case == "inconsistent_clip":
        dup = _npz_bytes(arrays["row"])
        data = _tar({0: arrays}, extra_members=[("clip1.000000.lidar_intensity.npz", dup)])
    elif case == "missing_range":
        data = _tar({0: {k: v for k, v in arrays.items() if k != "range"}})
    elif case == "row_out_of_range":
        data = _tar({0: dict(arrays, row=np.full_like(arrays["row"], 128))})
    elif case == "col_out_of_range":
        data = _tar({0: dict(arrays, col=np.full_like(arrays["col"], 3600))})
    elif case == "bad_metadata":
        metadata = {"format_version": 2, "n_rows": 128, "n_columns": 1200}
        data = _tar({0: arrays}, metadata=metadata)
    elif case == "length_mismatch":
        data = _tar({0: dict(arrays, col=arrays["col"][:-1])})
    with pytest.raises(ValueError):
        load_lidar_control_clip(data, max_sweeps=1, projection=PROJECTION)


@pytest.mark.cpu_only
def test_tar_metadata_declares_semantic_width():
    points = [(7, 5, 15.0, 0.5), (7, 1799, 25.0, 0.5)]
    metadata = {"format_version": 2, "n_rows": 128, "n_columns": 1800}
    data = _tar({0: _sparse_arrays(points, False)}, metadata=metadata)
    clip, frame_ids = load_lidar_control_clip(data, max_sweeps=1, projection=PROJECTION)
    assert frame_ids.tolist() == [0]
    expected = _expected_view(points, with_intensity=False, native_width=1800)
    assert torch.equal(clip[:, 0], expected)


# ------------------------------------------------------------------------------------------
# Safetensors and tensor clips
# ------------------------------------------------------------------------------------------


@pytest.mark.cpu_only
@pytest.mark.parametrize("width", [W_SEM, W_MODEL])
def test_safetensors_control(width):
    frames = _random_metric_clip(5, width)
    clip, frame_ids = load_lidar_control_clip(
        _safetensors({"frames": frames}), max_sweeps=3, projection=PROJECTION
    )
    assert frame_ids is None and clip.dtype == torch.float32
    expected = frames[:, :3]
    if width == W_SEM:
        expected = circular_pad_range_view(expected, model_width=W_MODEL)
    assert torch.equal(clip, expected)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "case", ["extra_key", "fp16", "rows", "width", "too_few", "negative", "intensity", "nan"]
)
def test_safetensors_control_rejections(case):
    frames = _random_metric_clip(3, W_SEM)
    tensors = {"frames": frames}
    if case == "extra_key":
        tensors["meta"] = torch.zeros(1)
    elif case == "fp16":
        tensors = {"frames": frames.half()}
    elif case == "rows":
        tensors = {"frames": _random_metric_clip(3, W_SEM, height=64)}
    elif case == "width":
        tensors = {"frames": _random_metric_clip(3, 1700)}
    elif case == "negative":
        frames[0, 0, 0, 0] = -1.0
    elif case == "intensity":
        frames[1, 0, 0, 0] = 1.5
    elif case == "nan":
        frames[0, 0, 0, 0] = float("nan")
    max_sweeps = 4 if case == "too_few" else 3
    with pytest.raises(ValueError):
        load_lidar_control_clip(_safetensors(tensors), max_sweeps=max_sweeps, projection=PROJECTION)


@pytest.mark.cpu_only
@pytest.mark.parametrize("layout", ["cthw", "tchw", "batched"])
def test_tensor_control_layouts(layout):
    clip = _random_metric_clip(4, W_MODEL)
    stored = {"cthw": clip, "tchw": clip.permute(1, 0, 2, 3), "batched": clip[None]}[layout]
    loaded, frame_ids = load_lidar_control_clip(
        _torch_file(stored.double()), max_sweeps=3, projection=PROJECTION
    )
    assert frame_ids is None and loaded.dtype == torch.float32 and loaded.is_contiguous()
    assert torch.equal(loaded, clip[:, :3])


@pytest.mark.cpu_only
def test_tensor_control_rejections():
    data = _torch_file(_random_metric_clip(2, 1700))
    with pytest.raises(ValueError, match="columns wide"):
        load_lidar_control_clip(data, max_sweeps=2, projection=PROJECTION)
    data = _torch_file(torch.zeros(2, 5, H, W_MODEL))
    with pytest.raises(ValueError, match="1- or 3-channel"):
        load_lidar_control_clip(data, max_sweeps=2, projection=PROJECTION)
    data = _torch_file({"frames": torch.zeros(3, 2, H, W_MODEL)})
    with pytest.raises(ValueError, match="must contain a tensor, got dict"):
        load_lidar_control_clip(data, max_sweeps=2, projection=PROJECTION)
    # A zip archive that is not a torch.save file (here: an .npz array file).
    with pytest.raises(ValueError, match="not a readable tensor file"):
        load_lidar_control_clip(_npz_bytes(np.zeros(3)), max_sweeps=2, projection=PROJECTION)


@pytest.mark.cpu_only
def test_unsupported_control_bytes():
    for data in (b"\x00\x00\x00\x18ftypmp42" + bytes(64), b"x" * 1024):
        with pytest.raises(ValueError, match="Unsupported LiDAR control .*tar archive or a safet"):
            load_lidar_control_clip(data, max_sweeps=1, projection=PROJECTION)
    # Inputs are bytes: a path is refused, never opened.
    for value in ("/data/control.tar", Path("/data/control.tar"), bytearray(CONTROL_TAR)):
        with pytest.raises(ValueError, match="LiDAR control must be bytes"):
            load_lidar_control_clip(value, max_sweeps=1, projection=PROJECTION)
    with pytest.raises(ValueError, match="non-empty bytes"):
        load_lidar_control_clip(b"", max_sweeps=1, projection=PROJECTION)


# ------------------------------------------------------------------------------------------
# Joint inputs
# ------------------------------------------------------------------------------------------


def _lidar_request(control, *, num_sweeps, condition=None, count=1):
    return Cosmos3LidarRequest(
        control=control,
        condition=condition,
        num_conditional_sweeps=count,
        num_lidar_sweeps=num_sweeps,
        camera_fps=30.0,
        lidar_fps=10.0,
    )


@pytest.mark.cpu_only
def test_joint_inputs_from_tar():
    control = _sweeps_tar([0, 3, 6, 9, 12], with_intensity=False)
    target = _sweeps_tar([0, 3, 6, 9, 12], with_intensity=True)
    request = _lidar_request(control, num_sweeps=4, condition=target, count=2)
    inputs = load_joint_lidar_inputs(request, PROJECTION)
    assert inputs.frame_ids.tolist() == [0, 3, 6, 9]
    assert torch.equal(inputs.control, _expected_clip(4, with_intensity=False))
    assert inputs.num_condition_sweeps == 2
    assert torch.equal(inputs.condition, _expected_clip(2, with_intensity=True))
    no_condition = load_joint_lidar_inputs(_lidar_request(control, num_sweeps=4), PROJECTION)
    assert no_condition.condition is None and no_condition.num_condition_sweeps == 0


@pytest.mark.cpu_only
def test_joint_inputs_reject_short_tar_control():
    control = _sweeps_tar([0, 3, 6], with_intensity=False)
    with pytest.raises(ValueError, match="needs 4 sweeps but selected 3"):
        load_joint_lidar_inputs(_lidar_request(control, num_sweeps=4), PROJECTION)


@pytest.mark.cpu_only
def test_joint_inputs_from_safetensors_synthesize_frame_ids():
    frames = _random_metric_clip(6, W_SEM)
    data = _safetensors({"frames": frames})
    inputs = load_joint_lidar_inputs(_lidar_request(data, num_sweeps=5), PROJECTION)
    assert inputs.frame_ids.tolist() == [0, 3, 6, 9, 12]
    assert torch.equal(inputs.control, circular_pad_range_view(frames[:, :5], model_width=W_MODEL))
    with pytest.raises(ValueError, match="needs 7 sweeps but has 6"):
        load_joint_lidar_inputs(_lidar_request(data, num_sweeps=7), PROJECTION)


@pytest.mark.cpu_only
def test_joint_inputs_pad_short_tensor_control():
    clip = _random_metric_clip(3, W_MODEL)
    inputs = load_joint_lidar_inputs(_lidar_request(_torch_file(clip), num_sweeps=7), PROJECTION)
    assert inputs.frame_ids is None
    assert torch.equal(inputs.control, clip[:, [0, 1, 2, 2, 1, 1, 2]])
    with pytest.raises(ValueError, match="must be \\[3,T,128,W\\]"):
        load_joint_lidar_inputs(_lidar_request(_torch_file(clip[:1]), num_sweeps=3), PROJECTION)


@pytest.mark.cpu_only
def test_joint_inputs_tensor_condition():
    control_tar = _sweeps_tar([0, 3, 6], with_intensity=False)
    condition = _random_metric_clip(2, W_MODEL, seed=1)
    cond = _torch_file(condition)
    # A tensor prefix records no source IDs, so it cannot be matched to a tar control.
    with pytest.raises(ValueError, match="records no source frame IDs"):
        load_joint_lidar_inputs(
            _lidar_request(control_tar, num_sweeps=3, condition=cond, count=2), PROJECTION
        )
    control_st = _safetensors({"frames": _random_metric_clip(3, W_MODEL)})
    inputs = load_joint_lidar_inputs(
        _lidar_request(control_st, num_sweeps=3, condition=cond, count=2), PROJECTION
    )
    assert torch.equal(inputs.condition, condition)
    # The prefix must sit on the control's grid.
    cond = _torch_file(_random_metric_clip(2, W_MODEL, height=64))
    with pytest.raises(ValueError, match="match control channels/grid"):
        load_joint_lidar_inputs(
            _lidar_request(control_st, num_sweeps=3, condition=cond, count=2), PROJECTION
        )
    cond = _torch_file(condition[:1])
    with pytest.raises(ValueError, match="must contain \\[3,2,H,W\\]"):
        load_joint_lidar_inputs(
            _lidar_request(control_st, num_sweeps=3, condition=cond, count=2), PROJECTION
        )


def _unreadable(case):
    """LiDAR input bytes that cannot be decoded: unknown, truncated or corrupt."""
    if case == "not_a_tar":
        return b"not a tar archive"
    if case == "truncated_tar":
        data = _sweeps_tar([0, 3, 6], with_intensity=False)
        return data[: len(data) // 3]
    if case == "not_safetensors":
        return b"\x08\x00\x00\x00\x00\x00\x00\x00not json"
    if case == "corrupt_safetensors":
        # The header length and its leading '{' identify safetensors; the JSON is broken.
        return b"\x08\x00\x00\x00\x00\x00\x00\x00{not js}"
    if case == "corrupt_zip":
        return b"PK\x03\x04" + bytes(64)
    raise AssertionError(case)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "case", ["not_a_tar", "truncated_tar", "not_safetensors", "corrupt_safetensors", "corrupt_zip"]
)
def test_joint_inputs_report_an_unreadable_control_as_a_request_error(case):
    # A request error (ValueError, a 400 when served), not an archive error (a 500).
    request = _lidar_request(_unreadable(case), num_sweeps=3)
    with pytest.raises(ValueError):
        load_joint_lidar_inputs(request, PROJECTION)


@pytest.mark.cpu_only
@pytest.mark.parametrize("case", ["not_a_tar", "truncated_tar", "corrupt_zip"])
def test_joint_inputs_report_an_unreadable_condition_as_a_request_error(case):
    control = _safetensors({"frames": _random_metric_clip(3, W_MODEL)})
    request = _lidar_request(control, num_sweeps=3, condition=_unreadable(case), count=1)
    with pytest.raises(ValueError):
        load_joint_lidar_inputs(request, PROJECTION)


def _link_member_tar(link_type, *, target_present=False, linkname="data/row.bin"):
    """A one-sweep range-map tar whose row member is a link to ``linkname``.

    With ``target_present`` the archive holds the row array under ``linkname`` (before the
    link, as tar writes a hard link's target first).
    """
    arrays = _sparse_arrays(_sweep_points(0), with_intensity=False)
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as tar:
        if target_present:
            _add_member(tar, linkname, _npz_bytes(arrays["row"]))
        for kind in ("col", "range"):
            _add_member(tar, f"clip0.000000.lidar_{kind}.npz", _npz_bytes(arrays[kind]))
        info = tarfile.TarInfo("clip0.000000.lidar_row.npz")
        info.type = link_type
        info.linkname = linkname
        tar.addfile(info)
    return buffer.getvalue()


@pytest.mark.cpu_only
@pytest.mark.parametrize("link_type", [tarfile.SYMTYPE, tarfile.LNKTYPE], ids=["sym", "hard"])
def test_link_members_resolved_in_the_archive_read_like_the_reference(link_type):
    # The reference reads members with extractfile, which follows a link to a member of the
    # archive: the clip equals the one read from a regular member.
    control = _link_member_tar(link_type, target_present=True)
    expected, expected_ids = load_lidar_control_clip(
        _sweeps_tar([0], with_intensity=False), max_sweeps=1, projection=PROJECTION
    )
    clip, frame_ids = load_lidar_control_clip(control, max_sweeps=1, projection=PROJECTION)
    assert torch.equal(clip, expected) and torch.equal(frame_ids, expected_ids)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "case,message",
    [
        ("npy_member", "row member is not an .npz archive"),
        ("dangling_symlink", "Could not read a LiDAR range-map row member"),
        ("dangling_hardlink", "Could not read a LiDAR range-map row member"),
        ("directory_member", "Could not read a LiDAR range-map row member"),
    ],
)
def test_joint_inputs_report_malformed_control_members_as_request_errors(case, message):
    # Malformed archive members are request errors (a 400 when served), not a KeyError from
    # tarfile (a 500).
    arrays = _sparse_arrays(_sweep_points(0), with_intensity=False)
    if case == "npy_member":
        npy = io.BytesIO()
        np.save(npy, arrays["row"])
        control = _tar(
            {0: {"col": arrays["col"], "range": arrays["range"]}},
            extra_members=[("clip0.000000.lidar_row.npz", npy.getvalue())],
        )
    elif case == "directory_member":
        control = _link_member_tar(tarfile.DIRTYPE)
    else:
        link_type = tarfile.SYMTYPE if case == "dangling_symlink" else tarfile.LNKTYPE
        control = _link_member_tar(link_type, linkname=f"{_MARKER}.npz")
    with pytest.raises(ValueError, match=message) as excinfo:
        load_joint_lidar_inputs(_lidar_request(control, num_sweeps=1), PROJECTION)
    _assert_no_marker_in_log(excinfo.value)


@pytest.mark.cpu_only
def test_joint_inputs_report_a_non_numeric_condition_as_a_request_error():
    arrays = _sparse_arrays(_sweep_points(0), with_intensity=True)
    strings = dict(arrays, intensity=np.array(["x"] * arrays["range"].size))
    condition = _tar({0: strings, 3: arrays})
    control = _safetensors({"frames": _random_metric_clip(3, W_MODEL)})
    request = _lidar_request(control, num_sweeps=3, condition=condition, count=1)
    with pytest.raises(ValueError, match="intensity member must hold a numeric array"):
        load_joint_lidar_inputs(request, PROJECTION)
    with pytest.raises(ValueError, match="must be numeric"):
        normalize_intensity_values(np.array(["x", "y"]))


@pytest.mark.cpu_only
@pytest.mark.parametrize("error_type", [TypeError, KeyError])
def test_joint_inputs_keep_internal_errors_outside_the_decoders(monkeypatch, error_type):
    # Only failures of the third-party decoders are request errors: a TypeError or KeyError
    # from this module's own code (here the sweep padding) stays a server error.
    def fail(*args, **kwargs):
        raise error_type("internal")

    monkeypatch.setattr(lidar_inputs_module, "pad_sweeps", fail)
    with pytest.raises(error_type, match="internal"):
        load_joint_lidar_inputs(_lidar_request(CONTROL_TAR, num_sweeps=2), PROJECTION)


_MARKER = "SECRET-MARKER"
_ROW_MEMBER = "clip0.000000.lidar_row.npz"


def _assert_no_marker_in_log(error):
    """The request error and the traceback a worker logs for it carry no request content."""
    assert _MARKER not in str(error)
    assert _MARKER not in "".join(traceback.format_exception(error))
    # Decoder errors are dropped from the chain rather than kept as its cause.
    assert error.__cause__ is None
    assert error.__context__ is None or error.__suppress_context__


def _patched_npz(*, flag_bits=0, compression=None):
    """``.npz`` bytes whose one member has extra zip flag bits or another compression method.

    Patches the local file header (offset 0) and the central directory header: flags at
    offsets 6 and 8, the compression method at 8 and 10.
    """
    data = bytearray(_npz_bytes(np.zeros(3, dtype=np.uint8)))
    central = data.index(b"PK\x01\x02")
    for flags_at, method_at in ((6, 8), (central + 8, central + 10)):
        data[flags_at] |= flag_bits
        if compression is not None:
            data[method_at : method_at + 2] = compression.to_bytes(2, "little")
    return bytes(data)


def _pax_sparse_map_tar():
    """A range-map tar with a pax header whose GNU.sparse.map value tarfile parses with int()."""
    arrays = _sparse_arrays(_sweep_points(0), with_intensity=False)
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w", format=tarfile.PAX_FORMAT) as tar:
        for kind, array in arrays.items():
            payload = _npz_bytes(array)
            info = tarfile.TarInfo(f"clip0.000000.lidar_{kind}.npz")
            info.size = len(payload)
            if kind == "col":
                info.pax_headers = {"GNU.sparse.map": _MARKER}
            tar.addfile(info, io.BytesIO(payload))
    return buffer.getvalue()


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "case,message",
    [
        # zipfile under np.load: RuntimeError (encrypted), NotImplementedError (compression).
        ("encrypted_npz_member", "row member is not a readable .npz array"),
        ("unknown_compression_npz_member", "row member is not a readable .npz array"),
        # tarfile parses the pax value with int(): a third-party ValueError naming the value.
        ("pax_sparse_map", "not a readable tar archive"),
        # A symbolic-link loop: tarfile recurses until RecursionError.
        ("symlink_loop", "Could not read a LiDAR range-map row member"),
    ],
)
def test_decoder_failures_are_request_errors(case, message):
    arrays = _sparse_arrays(_sweep_points(0), with_intensity=False)
    sweep = {0: {"col": arrays["col"], "range": arrays["range"]}}
    if case == "encrypted_npz_member":
        control = _tar(sweep, extra_members=[(_ROW_MEMBER, _patched_npz(flag_bits=0x1))])
    elif case == "unknown_compression_npz_member":
        control = _tar(sweep, extra_members=[(_ROW_MEMBER, _patched_npz(compression=99))])
    elif case == "pax_sparse_map":
        control = _pax_sparse_map_tar()
    else:
        buffer = io.BytesIO()
        with tarfile.open(fileobj=buffer, mode="w") as tar:
            for kind in ("col", "range"):
                _add_member(tar, f"clip0.000000.lidar_{kind}.npz", _npz_bytes(arrays[kind]))
            for name, linkname in ((_ROW_MEMBER, "loop.npz"), ("loop.npz", _ROW_MEMBER)):
                info = tarfile.TarInfo(name)
                info.type = tarfile.SYMTYPE
                info.linkname = linkname
                tar.addfile(info)
        control = buffer.getvalue()
    with pytest.raises(ValueError, match=message) as excinfo:
        load_joint_lidar_inputs(_lidar_request(control, num_sweeps=1), PROJECTION)
    _assert_no_marker_in_log(excinfo.value)


def _npz_with_npy_member(npy):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("arr_0.npy", npy)
    return buffer.getvalue()


@pytest.mark.cpu_only
def test_npy_header_declaring_more_data_than_the_member_holds_is_a_request_error():
    # numpy allocates a zip member's declared array before reading it: a forged 8 TiB shape
    # would be a MemoryError (a capacity error) whose message repeats the shape.
    header = io.BytesIO()
    np.lib.format.write_array_header_1_0(
        header, {"descr": "<f8", "fortran_order": False, "shape": (2**40,)}
    )
    row = _npz_with_npy_member(header.getvalue() + bytes(16))
    arrays = _sparse_arrays(_sweep_points(0), with_intensity=False)
    control = _tar(
        {0: {"col": arrays["col"], "range": arrays["range"]}}, extra_members=[(_ROW_MEMBER, row)]
    )
    with pytest.raises(ValueError, match="row member is not a readable .npz array") as excinfo:
        load_joint_lidar_inputs(_lidar_request(control, num_sweeps=1), PROJECTION)
    _assert_no_marker_in_log(excinfo.value)
    assert str(2**40) not in "".join(traceback.format_exception(excinfo.value))


@pytest.mark.cpu_only
def test_bare_npy_member_with_a_forged_shape_is_refused_before_np_load(monkeypatch):
    # np.load reads a bare .npy file at once and allocates its declared array first: a forged
    # 8 TiB shape would be a MemoryError (a capacity error) whose message repeats the shape.
    header = io.BytesIO()
    np.lib.format.write_array_header_1_0(
        header, {"descr": "<f8", "fortran_order": False, "shape": (2**40,)}
    )
    arrays = _sparse_arrays(_sweep_points(0), with_intensity=False)
    control = _tar(
        {0: {"col": arrays["col"], "range": arrays["range"]}},
        extra_members=[(_ROW_MEMBER, header.getvalue() + bytes(16))],
    )
    real_load = np.load
    loaded_prefixes = []

    def spy(file, *args, **kwargs):
        loaded_prefixes.append(file.getvalue()[: len(np.lib.format.MAGIC_PREFIX)])
        return real_load(file, *args, **kwargs)

    monkeypatch.setattr(lidar_inputs_module.np, "load", spy)
    with pytest.raises(ValueError, match="row member is not an .npz archive") as excinfo:
        load_joint_lidar_inputs(_lidar_request(control, num_sweeps=1), PROJECTION)
    _assert_no_marker_in_log(excinfo.value)
    assert str(2**40) not in "".join(traceback.format_exception(excinfo.value))
    assert np.lib.format.MAGIC_PREFIX not in loaded_prefixes


@pytest.mark.cpu_only
def test_npz_memory_error_is_a_request_error(monkeypatch):
    # A zip directory can also forge the member size the header is checked against.
    def fail(self, key):
        raise MemoryError(f"Unable to allocate {_MARKER}")

    monkeypatch.setattr(np.lib.npyio.NpzFile, "__getitem__", fail)
    with pytest.raises(ValueError, match="member is not a readable .npz array") as excinfo:
        load_joint_lidar_inputs(_lidar_request(CONTROL_TAR, num_sweeps=2), PROJECTION)
    _assert_no_marker_in_log(excinfo.value)


def _negative_size_tar(position):
    """``CONTROL_TAR`` whose ``position``-th member header declares a base-256 size of -1024."""
    data = bytearray(CONTROL_TAR)
    with tarfile.open(fileobj=io.BytesIO(CONTROL_TAR), mode="r") as tar:
        offset = tar.getmembers()[position].offset
    header = data[offset : offset + 512]
    header[124:136] = b"\xff" + (256**11 - 1024).to_bytes(11, "big")
    header[148:156] = b" " * 8
    header[148:156] = b"%06o\x00 " % sum(header)
    data[offset : offset + 512] = header
    return bytes(data)


@pytest.mark.cpu_only
@pytest.mark.parametrize("position", [0, 1])
def test_negative_tar_member_size_is_a_request_error(monkeypatch, position):
    # A negative size moves tarfile's read offset backwards; without the CVE-2025-8194 fix
    # tarfile would read the same headers forever.
    control = _negative_size_tar(position)
    # An interpreter with the fix refuses the archive itself, so also check that every archive
    # is opened with the guarded member headers.
    real_open = tarfile.open
    tarinfo_classes = []

    def spy(*args, **kwargs):
        tarinfo_classes.append(kwargs.get("tarinfo"))
        return real_open(*args, **kwargs)

    monkeypatch.setattr(lidar_inputs_module.tarfile, "open", spy)
    refused = "not a readable tar archive"
    # Both outcomes are accepted: the fixed tarfile rejects the bad header before the guard
    # sees it, and then refuses the archive when the header is the first one but ends the
    # archive at a later one, as the reference's tarfile.open(..., "r") does on the same
    # interpreter. Either way the read terminates and the request fails.
    try:
        sweep_ids = list_rangemap_sweep_ids(control)
    except ValueError as exc:
        assert refused in str(exc)
        expected = refused
    else:
        # Only the row member of source frame 0 precedes the bad header.
        assert position > 0 and sweep_ids == [0]
        expected = r"Incomplete sparse LiDAR frame: missing \['col', 'range'\]"
    with pytest.raises(ValueError, match=expected) as excinfo:
        load_joint_lidar_inputs(_lidar_request(control, num_sweeps=2), PROJECTION)
    assert "clip0" not in str(excinfo.value)
    assert tarinfo_classes
    assert all(cls is lidar_inputs_module._ForwardTarInfo for cls in tarinfo_classes)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "size,offset,next_offset,refused",
    [(-1024, 0, 512, True), (0, 512, 512, True), (0, 0, 512, False)],
    ids=["negative_size", "offset_not_advanced", "forward"],
)
def test_forward_tar_info_refuses_headers_that_do_not_move_forward(
    monkeypatch, size, offset, next_offset, refused
):
    # Exercises the guard itself, whatever the interpreter's tarfile does with such headers.
    def parsed_header(cls, archive):
        info = cls("member")
        info.size, info.offset = size, offset
        return info

    monkeypatch.setattr(tarfile.TarInfo, "fromtarfile", classmethod(parsed_header))
    archive = SimpleNamespace(offset=next_offset)
    if refused:
        with pytest.raises(tarfile.HeaderError):
            lidar_inputs_module._ForwardTarInfo.fromtarfile(archive)
    else:
        assert lidar_inputs_module._ForwardTarInfo.fromtarfile(archive).size == size


@pytest.mark.cpu_only
def test_truncated_legacy_pickle_condition_is_a_request_error():
    # PROTO 2 then a BINPUT opcode with no argument: the bytes identify as a torch.save pickle,
    # and the weights-only unpickler fails on the missing byte.
    control = _safetensors({"frames": _random_metric_clip(3, W_MODEL)})
    request = _lidar_request(control, num_sweeps=3, condition=b"\x80\x02q", count=1)
    with pytest.raises(ValueError, match="LiDAR condition is not a readable tensor file") as exc:
        load_joint_lidar_inputs(request, PROJECTION)
    _assert_no_marker_in_log(exc.value)


def _npy_with_marker_header():
    """``.npy`` bytes whose header numpy cannot parse; numpy's error quotes the header."""
    header = ("{'descr': SECRET " + _MARKER + "}").encode("latin1")
    header += b" " * (63 - (10 + len(header)) % 64) + b"\n"
    return b"\x93NUMPY\x01\x00" + len(header).to_bytes(2, "little") + header


def _npz_with_marker_npy_header():
    """``.npz`` bytes whose ``arr_0.npy`` member has the header numpy cannot parse."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("arr_0.npy", _npy_with_marker_header())
    return buffer.getvalue()


def _npz_with_marker_member_name():
    """``.npz`` bytes whose local header names its member after the marker (a corrupt zip)."""
    payload = _npz_bytes(np.zeros(3, dtype=np.uint8))
    marker = b"SECRET123"  # the length of "arr_0.npy", so every offset is kept
    return payload.replace(b"arr_0.npy", marker, 1)


def _marker_input(case):
    arrays = _sparse_arrays(_sweep_points(0), with_intensity=False)
    sweeps = {0: arrays}
    if case == "metadata_value":
        return _tar(sweeps, metadata={"format_version": 1, "blob": _MARKER})
    if case == "metadata_width":
        return _tar(sweeps, metadata={"format_version": 2, "n_rows": 128, "n_columns": _MARKER})
    if case == "metadata_not_json":
        member = ("clip0.lidar_metadata.json", b'{"blob": "' + _MARKER.encode())
        return _tar(sweeps, extra_members=[member])
    if case == "member_name":
        return _tar(sweeps, extra_members=[(f"{_MARKER}.abc.lidar_row.npz", b"")])
    if case == "clip_key":
        member = (f"{_MARKER}.000000.lidar_intensity.npz", _npz_bytes(arrays["row"]))
        return _tar(sweeps, extra_members=[member])
    if case == "npy_header":
        npy = _npy_with_marker_header()
        sweeps = {0: {"col": arrays["col"], "range": arrays["range"]}}
        return _tar(sweeps, extra_members=[("clip0.000000.lidar_row.npz", npy)])
    if case == "npz_npy_header":
        npz = _npz_with_marker_npy_header()
        sweeps = {0: {"col": arrays["col"], "range": arrays["range"]}}
        return _tar(sweeps, extra_members=[("clip0.000000.lidar_row.npz", npz)])
    if case == "zip_member_name":
        npz = _npz_with_marker_member_name()
        sweeps = {0: {"col": arrays["col"], "range": arrays["range"]}}
        return _tar(sweeps, extra_members=[("clip0.000000.lidar_row.npz", npz)])
    raise AssertionError(case)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "case,message",
    [
        ("metadata_value", "format_version must be 2"),
        ("metadata_width", "n_columns must be one of"),
        ("metadata_not_json", "not valid JSON"),
        ("member_name", "Malformed LiDAR range-map row member name"),
        ("clip_key", "more than one clip key"),
        ("npy_header", "row member is not an .npz archive"),
        ("npz_npy_header", "row member is not a readable .npz array"),
        ("zip_member_name", "row member is not a readable .npz array"),
    ],
)
def test_worker_lidar_errors_do_not_echo_the_archive_content(case, message):
    # The archive comes from the client: a loader error names the failed check only, never
    # metadata values, member names, clip keys or a decoder's message, and the worker log's
    # traceback carries no chained decoder error.
    request = _lidar_request(_marker_input(case), num_sweeps=1)
    with pytest.raises(ValueError, match=message) as excinfo:
        load_joint_lidar_inputs(request, PROJECTION)
    assert "SECRET" not in str(excinfo.value)
    _assert_no_marker_in_log(excinfo.value)


@pytest.mark.cpu_only
def test_worker_tensor_errors_do_not_echo_the_pickle():
    # A legacy pickle condition naming a global the weights-only loader refuses: torch's
    # message names the global, the request error does not.
    condition = b"\x80\x02c" + _MARKER.encode() + b"\nthing\n."
    control = _safetensors({"frames": _random_metric_clip(3, W_MODEL)})
    request = _lidar_request(control, num_sweeps=3, condition=condition, count=1)
    with pytest.raises(ValueError, match="not a readable tensor file") as excinfo:
        load_joint_lidar_inputs(request, PROJECTION)
    assert "SECRET" not in str(excinfo.value)
    _assert_no_marker_in_log(excinfo.value)


@pytest.mark.cpu_only
def test_lidar_request_repr_shows_no_input_bytes():
    request = _lidar_request(CONTROL_TAR, num_sweeps=3, condition=TARGET_TAR)
    text = repr(request)
    assert "control=" not in text and "condition=" not in text
    assert "num_lidar_sweeps=3" in text


# ------------------------------------------------------------------------------------------
# Request validation
# ------------------------------------------------------------------------------------------


def _views(num=1, vision=False):
    views = []
    for index in range(num):
        view = {"camera_key": f"camera_{index}", "caption": "a road", "control": _MP4_HEADER}
        if vision:
            view["vision"] = _MP4_HEADER
        views.append(view)
    return views


def _params(**overrides):
    extra = {
        "lidar": {"control": CONTROL_TAR},
        "wsm": {},
        "multiview": {"model_mode": "text2video", "views": _views()},
    }
    extra.update(overrides.pop("extra", {}))
    fields = dict(
        extra_params={k: v for k, v in extra.items() if v is not None},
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
    fields.update(overrides)
    return SimpleNamespace(**fields)


def _resolve(params, prompt="", max_views=3):
    return resolve_joint_lidar_request(prompt, params, max_views=max_views, lidar_fps=10.0)


def _lidar_part(params):
    return _resolve(params).lidar


@pytest.mark.cpu_only
def test_request_accepts_joint_defaults():
    joint = _resolve(_params())
    assert isinstance(joint, Cosmos3JointRequest)
    request = joint.lidar
    assert request == Cosmos3LidarRequest(
        control=CONTROL_TAR,
        condition=None,
        num_conditional_sweeps=1,
        num_lidar_sweeps=20,
        camera_fps=30.0,
        lidar_fps=10.0,
    )
    camera = joint.camera
    assert camera.camera_keys == ("camera_0",)
    assert camera.model_mode == "text2video"
    assert (camera.num_frames, camera.fps, camera.height, camera.width) == (61, 30.0, 480, 832)
    assert (camera.num_inference_steps, camera.guidance_scale, camera.seed) == (35, 3.0, 0)


@pytest.mark.cpu_only
def test_request_is_resolved_for_the_given_lidar_rate():
    # The sweep count follows the checkpoint's LiDAR rate, which the caller passes in.
    request = resolve_joint_lidar_request("", _params(), max_views=3, lidar_fps=15.0).lidar
    assert request.lidar_fps == 15.0
    assert request.num_lidar_sweeps == joint_lidar_num_sweeps(61, camera_fps=30.0, lidar_fps=15.0)
    assert request.num_lidar_sweeps != _lidar_part(_params()).num_lidar_sweeps


@pytest.mark.cpu_only
def test_request_rejects_a_camera_outside_the_known_rig():
    # The camera part follows the camera-only rule (check_rig_cameras) when the rig is known.
    params = _params(extra={"multiview": {"model_mode": "text2video", "views": _views(2)}})
    with pytest.raises(ValueError, match=r"cameras \['camera_1'\] are not in the checkpoint rig"):
        resolve_joint_lidar_request(
            "", params, max_views=3, lidar_fps=10.0, known_cameras={"camera_0": 0}
        )
    joint = resolve_joint_lidar_request(
        "", params, max_views=3, lidar_fps=10.0, known_cameras={"camera_0": 0, "camera_1": 1}
    )
    assert joint.camera.camera_keys == ("camera_0", "camera_1")


@pytest.mark.cpu_only
def test_request_without_known_cameras_does_not_check_the_rig():
    params = _params(extra={"multiview": {"model_mode": "text2video", "views": _views(2)}})
    assert _resolve(params).camera.camera_keys == ("camera_0", "camera_1")


@pytest.mark.cpu_only
def test_request_accepts_full_lidar_block():
    lidar = {
        "control": CONTROL_TAR,
        "condition": TARGET_TAR,
        "num_conditional_sweeps": 3,
        "weight": 1.0,  # the only LiDAR control weight the model runs
    }
    multiview = {"model_mode": "image2video", "views": _views(3, vision=True)}
    joint = _resolve(
        _params(
            extra={"lidar": lidar, "wsm": {"weight": 1}, "multiview": multiview},
            frame_rate=30.0,
            num_frames=93,
            height=720,
            width=1280,
        )
    )
    request = joint.lidar
    assert request.control is CONTROL_TAR and request.condition is TARGET_TAR
    assert request.num_conditional_sweeps == 3
    assert (joint.camera.num_frames, request.num_lidar_sweeps) == (93, 31)
    assert (joint.camera.height, joint.camera.width) == (720, 1280)


@pytest.mark.cpu_only
def test_request_snaps_frames_and_counts_sweeps():
    # The camera part carries the snapped frame count the sweeps are counted for.
    joint = _resolve(_params(num_frames=62))
    assert (joint.camera.num_frames, joint.lidar.num_lidar_sweeps) == (65, 22)
    joint = _resolve(_params(num_frames=297))
    assert (joint.camera.num_frames, joint.lidar.num_lidar_sweeps) == (297, 99)


@pytest.mark.cpu_only
def test_request_accepts_sample_shaped_joint_request():
    # Shape of the checkpoint's sample input-transfer-auto.jsonl: seven cameras, image2video,
    # 720p 16:9, 297 frames at 30 fps, guidance 3, seed 0, empty prompt, wsm {} and a LiDAR
    # control; captions and media are inlined per camera.
    keys = [
        "camera_cross_left_120fov",
        "camera_front_wide_120fov",
        "camera_front_tele_30fov",
        "camera_cross_right_120fov",
        "camera_rear_left_70fov",
        "camera_rear_right_70fov",
        "camera_rear_tele_30fov",
    ]
    views = [
        {
            "camera_key": key,
            "caption": f"{key} caption",
            "control": _MP4_HEADER,
            "vision": _MP4_HEADER,
        }
        for key in keys
    ]
    multiview = {
        "model_mode": "image2video",
        "views": views,
        "per_view_negative_prompt": "blurry",
        "control_guidance": 1,
    }
    params = _params(
        extra={"lidar": {"control": CONTROL_TAR}, "multiview": multiview},
        frame_rate=30,
        num_frames=297,
        height=720,
        width=1280,
        guidance_scale=3,
        seed=0,
    )
    joint = _resolve(params, max_views=len(keys))
    assert joint.camera.camera_keys == tuple(keys)
    assert joint.camera.model_mode == "image2video"
    assert joint.camera.per_view_negative_prompt == "blurry"
    assert (joint.camera.num_frames, joint.lidar.num_lidar_sweeps) == (297, 99)
    # The camera view limit applies to joint requests as well.
    with pytest.raises(ValueError, match="up to 3 camera"):
        _resolve(params, max_views=3)


@pytest.mark.cpu_only
def test_request_without_lidar_is_not_joint():
    assert _resolve(_params(extra={"lidar": None})) is None
    assert _resolve(SimpleNamespace(extra_params=None)) is None


@pytest.mark.cpu_only
def test_request_condition_sweep_bounds():
    def lidar(count):
        return {"control": CONTROL_TAR, "condition": TARGET_TAR, "num_conditional_sweeps": count}

    request = _lidar_part(_params(extra={"lidar": lidar(19)}))
    assert request.num_conditional_sweeps == 19
    with pytest.raises(ValueError, match="at least one sweep"):
        _resolve(_params(extra={"lidar": lidar(20)}))
    # Without a condition no sweep is read, so a count is refused, not ignored.
    request = _lidar_part(_params(extra={"lidar": {"control": CONTROL_TAR}}))
    assert request.condition is None
    for count in (1, 50):
        unused = {"control": CONTROL_TAR, "num_conditional_sweeps": count}
        with pytest.raises(ValueError, match="set lidar.condition or omit it"):
            _resolve(_params(extra={"lidar": unused}))


@pytest.mark.cpu_only
@pytest.mark.parametrize("weight", [0.25, 0, 2])
def test_request_refuses_a_lidar_weight_other_than_one(weight):
    # The model reads no LiDAR control weight: only 1.0 is accepted, like wsm.weight.
    lidar = {"control": CONTROL_TAR, "weight": weight}
    with pytest.raises(ValueError, match=r"lidar\.weight must be 1\.0"):
        _resolve(_params(extra={"lidar": lidar}))
    for one in (1, 1.0):
        lidar = {"control": CONTROL_TAR, "weight": one}
        assert _lidar_part(_params(extra={"lidar": lidar})).control is CONTROL_TAR


_BAD_REQUESTS = {
    "lidar_not_mapping": dict(extra={"lidar": CONTROL_TAR}),
    "lidar_unknown_key": dict(extra={"lidar": {"control": CONTROL_TAR, "return_output": True}}),
    "lidar_control_path": dict(extra={"lidar": {"control_path": "c.tar"}}),
    "lidar_no_control": dict(extra={"lidar": {"condition": TARGET_TAR}}),
    "lidar_empty_control": dict(extra={"lidar": {"control": b""}}),
    "lidar_str_control": dict(extra={"lidar": {"control": "c.tar"}}),
    "lidar_bad_condition": dict(extra={"lidar": {"control": CONTROL_TAR, "condition": 5}}),
    "lidar_zero_sweeps": dict(
        extra={
            "lidar": {"control": CONTROL_TAR, "condition": TARGET_TAR, "num_conditional_sweeps": 0}
        }
    ),
    "lidar_bool_sweeps": dict(
        extra={"lidar": {"control": CONTROL_TAR, "num_conditional_sweeps": True}}
    ),
    "lidar_float_sweeps": dict(
        extra={"lidar": {"control": CONTROL_TAR, "num_conditional_sweeps": 1.0}}
    ),
    "lidar_bad_weight": dict(extra={"lidar": {"control": CONTROL_TAR, "weight": "high"}}),
    "no_wsm_with_multiview": dict(extra={"wsm": None}),
    "lidar_only": dict(extra={"wsm": None, "multiview": None}),
    "no_multiview": dict(extra={"multiview": None}),
    "wsm_not_mapping": dict(extra={"wsm": True}),
    "wsm_control_path": dict(extra={"wsm": {"control_path": "wsm.mp4"}}),
    "wsm_unknown_key": dict(extra={"wsm": {"preset": 1}}),
    "wsm_nan_weight": dict(extra={"wsm": {"weight": math.nan}}),
    # A single WSM control's weight is not read by the model.
    "wsm_weight_not_one": dict(extra={"wsm": {"weight": 0.5}}),
    "wsm_weight_two": dict(extra={"wsm": {"weight": 2}}),
    "no_height": dict(height=None),
    "no_width": dict(width=None),
    "zero_height": dict(height=0),
    "negative_width": dict(width=-832),
    "float_height": dict(height=480.0),
    "bool_width": dict(width=True),
    "str_width": dict(width="832"),
    "no_num_frames": dict(num_frames=None),
    "float_num_frames": dict(num_frames=61.0),
    "zero_num_frames": dict(num_frames=0),
}


@pytest.mark.cpu_only
@pytest.mark.parametrize("case", sorted(_BAD_REQUESTS))
def test_request_rejections(case):
    with pytest.raises(ValueError):
        _resolve(_params(**_BAD_REQUESTS[case]))


def _multiview(views=None, model_mode="text2video", **block):
    views = _views() if views is None else views
    return {"multiview": {"model_mode": model_mode, "views": views, **block}}


def _view(**fields):
    view = {"camera_key": "camera_0", "caption": "a road", "control": _MP4_HEADER}
    view.update(fields)
    return [{k: v for k, v in view.items() if v is not None}]


# Camera rules a joint request inherits from the camera-only path: (request, expected message).
_BAD_CAMERA_PARTS = {
    "duplicate_camera_key": (
        dict(extra=_multiview([*_view(), *_view(caption="another road")])),
        "duplicate camera_key",
    ),
    "missing_caption": (dict(extra=_multiview(_view(caption=None))), "non-empty caption"),
    "blank_caption": (dict(extra=_multiview(_view(caption="  "))), "non-empty caption"),
    "integer_control": (dict(extra=_multiview(_view(control=7))), "control must be encoded"),
    "unsupported_model_mode": (
        dict(extra=_multiview(model_mode="video2world")),
        "model_mode must be one of",
    ),
    "image2video_without_vision": (
        dict(extra=_multiview(model_mode="image2video")),
        "image2video needs a vision input",
    ),
    "text2video_with_vision": (
        dict(extra=_multiview(_views(1, vision=True))),
        "text2video does not use vision",
    ),
    "unknown_multiview_key": (dict(extra=_multiview(fps=30)), "unknown keys"),
    "unknown_view_key": (dict(extra=_multiview(_view(depth=b"d"))), "unknown keys"),
    "control_guidance_2": (dict(extra=_multiview(control_guidance=2.0)), "control_guidance"),
    "negative_flow_shift": (dict(extra=_multiview(flow_shift=-1)), "flow_shift"),
    "empty_views": (dict(extra=_multiview([])), "non-empty list"),
    "view_not_mapping": (dict(extra=_multiview(["c"])), "must be an object"),
    "multiview_not_mapping": (dict(extra={"multiview": ["c"]}), "must be an object"),
    "view_without_control": (dict(extra=_multiview(_view(control=None))), "control video"),
    "partial_control": (
        dict(extra=_multiview([*_views(1), {"camera_key": "c1", "caption": "a"}])),
        "every camera or for none",
    ),
    "partial_vision": (
        dict(extra=_multiview(_views(1, True) + _view(camera_key="c1"), model_mode="image2video")),
        "every camera or for none",
    ),
    # Request-level rules of the camera path.
    "prompt_list": (dict(), "prompt list"),
    "nonempty_prompt": (dict(), "prompt must be empty"),
    "batch_size_2": (dict(num_images_per_prompt=2), "batch size 1"),
    "negative_prompt": (dict(negative_prompt="blurry"), "per_view_negative_prompt"),
    "image_reference": (dict(image_reference=b"img"), "image_reference is not used"),
    "video_reference": (dict(video_reference=b"vid"), "video_reference is not used"),
    "audio_reference": (dict(audio_reference=b"wav"), "audio_reference is not used"),
    "fps_24": (dict(frame_rate=24.0), "30 fps"),
    "fps_10": (dict(frame_rate=10.0), "30 fps"),
    "guidance_above_range": (dict(guidance_scale=7.5), "guidance_scale must be in"),
    "guidance_negative": (dict(guidance_scale=-1.0), "guidance_scale must be in"),
    "zero_steps": (dict(num_inference_steps=0), "num_inference_steps"),
    "no_steps": (dict(num_inference_steps=None), "num_inference_steps"),
    "no_seed": (dict(seed=None), "requires a seed"),
}
_BAD_CAMERA_PROMPTS = {"prompt_list": ["a", "b"], "nonempty_prompt": "a road"}


@pytest.mark.cpu_only
@pytest.mark.parametrize("case", sorted(_BAD_CAMERA_PARTS))
def test_request_rejects_invalid_camera_part(case):
    overrides, message = _BAD_CAMERA_PARTS[case]
    prompt = _BAD_CAMERA_PROMPTS.get(case, "")
    with pytest.raises(ValueError, match=message):
        _resolve(_params(**overrides), prompt=prompt)


@pytest.mark.cpu_only
@pytest.mark.parametrize("hint", [key for key in TRANSFER_HINT_KEYS if key != "wsm"])
def test_request_rejects_other_control_hints(hint):
    with pytest.raises(ValueError, match="cannot be combined with other control hints"):
        _resolve(_params(extra={hint: b"control"}))


@pytest.mark.cpu_only
def test_request_rejection_covers_every_non_wsm_hint():
    # Every transfer hint except WSM is rejected next to LiDAR; this guards the list above.
    assert "wsm" in TRANSFER_HINT_KEYS
    assert {"edge", "blur", "depth", "seg"} <= set(TRANSFER_HINT_KEYS)


@pytest.mark.cpu_only
def test_extra_param_validators():
    validate_lidar_extra_param({"control": CONTROL_TAR})
    validate_lidar_extra_param({"control": CONTROL_SAFETENSORS, "weight": 1.0})
    validate_lidar_extra_param(
        {"control": CONTROL_TAR, "condition": TARGET_TAR, "num_conditional_sweeps": 2, "weight": 1}
    )
    # A tensor-clip condition records no frame IDs: accepted next to a safetensors control.
    validate_lidar_extra_param({"control": CONTROL_SAFETENSORS, "condition": TENSOR_CLIP})
    validate_wsm_extra_param({})
    validate_wsm_extra_param({"weight": 1})
    validate_wsm_extra_param({"weight": 1.0, "control_path": None})
    with pytest.raises(ValueError):
        validate_lidar_extra_param({"control": None})
    with pytest.raises(ValueError):
        validate_wsm_extra_param({"weight": True})


@pytest.mark.cpu_only
def test_format_is_identified_from_the_bytes():
    # Tar (ustar magic at byte 257) and safetensors (header length + JSON) controls carry
    # source frame IDs; a torch.save zip does not; anything else is refused.
    require_joint_control_frame_ids(CONTROL_TAR)
    require_joint_control_frame_ids(CONTROL_SAFETENSORS)
    with pytest.raises(ValueError, match="records no source frame IDs"):
        require_joint_control_frame_ids(TENSOR_CLIP)
    for garbage in (b"\x00" * 1024, b"{}", CONTROL_TAR[:256], b"\x02" + bytes(7) + b"[]"):
        with pytest.raises(ValueError, match="Unsupported joint camera\\+LiDAR control"):
            require_joint_control_frame_ids(garbage)
    # Any zip is classed as a tensor file, so the message does not assert torch.save.
    with pytest.raises(ValueError, match="zip archive or pickle \\(for example a torch.save"):
        require_joint_control_frame_ids(_npz_bytes(np.zeros(2)))


@pytest.mark.cpu_only
def test_safetensors_with_ustar_at_the_tar_magic_offset_is_identified_as_safetensors():
    # The leading safetensors header length + '{' wins over "ustar" at byte 257, which here
    # lies inside the header's __metadata__ string.
    frames = {"frames": _random_metric_clip(2, W_SEM)}
    probe = save_safetensors(frames, metadata={"pad": "ustar"})
    pad = "a" * (257 - probe.index(b"ustar")) + "ustar"
    data = save_safetensors(frames, metadata={"pad": pad})
    assert len(data) >= 512 and data[257:262] == b"ustar"
    assert lidar_inputs_module._lidar_format(data, "lidar.control") == "safetensors"
    expected, expected_ids = load_lidar_control_clip(
        _safetensors(frames), max_sweeps=2, projection=PROJECTION
    )
    clip, frame_ids = load_lidar_control_clip(data, max_sweeps=2, projection=PROJECTION)
    assert torch.equal(clip, expected)
    # A safetensors control records no source frame IDs.
    assert frame_ids is None and expected_ids is None


def _v7_tar(data):
    """The same archive with pre-POSIX (v7) headers: no ustar magic or version."""
    buffer = bytearray(data)
    with tarfile.open(fileobj=io.BytesIO(data), mode="r") as tar:
        offsets = [member.offset for member in tar.getmembers()]
    for offset in offsets:
        header = buffer[offset : offset + 512]
        header[257:265] = bytes(8)
        header[148:156] = b" " * 8
        header[148:156] = b"%06o\x00 " % sum(header)
        buffer[offset : offset + 512] = header
    return bytes(buffer)


def _legacy_torch_file(obj):
    buffer = io.BytesIO()
    torch.save(obj, buffer, _use_new_zipfile_serialization=False)
    return buffer.getvalue()


@pytest.mark.cpu_only
@pytest.mark.parametrize("encoding", ["gzip", "bzip2", "xz", "v7"])
def test_tar_variants_read_like_the_reference(encoding):
    # The reference opens range-map archives with tarfile.open(..., "r"), which also reads
    # compressed and pre-POSIX archives.
    encode = {
        "gzip": lambda data: gzip.compress(data, mtime=0),
        "bzip2": bz2.compress,
        "xz": lzma.compress,
        "v7": _v7_tar,
    }[encoding]
    control = encode(CONTROL_TAR)
    assert control[257:262] != b"ustar"
    target = encode(TARGET_TAR)
    validate_lidar_extra_param({"control": control, "condition": target})
    expected, expected_ids = load_lidar_control_clip(
        CONTROL_TAR, max_sweeps=2, projection=PROJECTION
    )
    clip, frame_ids = load_lidar_control_clip(control, max_sweeps=2, projection=PROJECTION)
    assert torch.equal(clip, expected) and torch.equal(frame_ids, expected_ids)
    inputs = load_joint_lidar_inputs(
        _lidar_request(control, num_sweeps=2, condition=target, count=1), PROJECTION
    )
    assert torch.equal(inputs.condition, _expected_clip(1, with_intensity=True))


@pytest.mark.cpu_only
@pytest.mark.parametrize("magic", [b"\x1f\x8b", b"BZh", b"\xfd7zXZ\x00"])
def test_corrupt_compressed_tar_is_a_request_error(magic):
    # The compression magic alone passes the enqueue check; the worker's tarfile decides.
    data = magic + b"\x00not a compressed tar archive"
    validate_lidar_extra_param({"control": data})
    with pytest.raises(ValueError):
        load_joint_lidar_inputs(_lidar_request(data, num_sweeps=2), PROJECTION)


@pytest.mark.cpu_only
def test_legacy_torch_save_condition_reads_like_the_reference():
    # The reference reads .pt files with torch.load, which also reads the non-zip format.
    condition = _random_metric_clip(2, W_MODEL, seed=1)
    legacy = _legacy_torch_file(condition)
    assert not legacy.startswith(b"PK")
    validate_lidar_extra_param({"control": CONTROL_SAFETENSORS, "condition": legacy})
    with pytest.raises(ValueError, match="records no source frame IDs"):
        validate_lidar_extra_param({"control": legacy})
    control = _safetensors({"frames": _random_metric_clip(3, W_MODEL)})
    inputs = load_joint_lidar_inputs(
        _lidar_request(control, num_sweeps=3, condition=legacy, count=2), PROJECTION
    )
    assert torch.equal(inputs.condition, condition)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "value,message",
    [
        # File paths are refused in favour of the file contents.
        ({"control_path": "/data/control.tar"}, "no longer accepts 'control_path'.*'control'"),
        (
            {"control": CONTROL_TAR, "condition_path": "/data/target.tar"},
            "no longer accepts 'condition_path'.*'condition'",
        ),
        ({"control": "/data/control.tar"}, "lidar.control must be bytes, got str; file paths"),
        ({"control": Path("control.tar")}, "lidar.control must be bytes, got PosixPath"),
        ({"control": bytearray(CONTROL_TAR)}, "lidar.control must be bytes, got bytearray"),
        ({"control": CONTROL_TAR, "condition": "t.tar"}, "lidar.condition must be bytes, got str"),
        ({"control": b""}, "lidar.control must be non-empty bytes"),
        ({"control": CONTROL_TAR, "condition": b""}, "lidar.condition must be non-empty bytes"),
        ({}, "requires lidar.control"),
        ({"control": TENSOR_CLIP}, "records no source frame IDs"),
        # Bytes of no accepted format (here an .npz array file is a zip, read as torch).
        ({"control": b"not a lidar file"}, "Unsupported joint camera\\+LiDAR control \\(16 byt"),
        ({"control": _npz_bytes(np.zeros(2))}, "records no source frame IDs"),
        ({"control": CONTROL_TAR, "condition": b"garbage"}, "lidar.condition must be a metric"),
        (
            {"control": CONTROL_TAR, "condition": CONTROL_SAFETENSORS},
            "lidar.condition must be a metric",
        ),
        # A tensor-clip condition cannot be matched to the frame IDs a tar control records.
        ({"control": CONTROL_TAR, "condition": TENSOR_CLIP}, "records no source frame IDs"),
        ({"control": CONTROL_TAR, "num_conditional_sweeps": 0}, "positive integer"),
        ({"control": CONTROL_TAR, "num_conditional_sweeps": True}, "positive integer"),
        # Without a condition no sweep is read, so a count is refused, not ignored.
        ({"control": CONTROL_TAR, "num_conditional_sweeps": 2}, "set lidar.condition or omit"),
        ({"control": CONTROL_TAR, "weight": float("nan")}, "finite number"),
        ({"control": CONTROL_TAR, "weight": 0.3}, "lidar\\.weight must be 1\\.0"),
        ({"control": CONTROL_TAR, "weight": 0}, "lidar\\.weight must be 1\\.0"),
        ({"control": CONTROL_TAR, "weight": 2}, "lidar\\.weight must be 1\\.0"),
        # An int too large for float() is a request error, not an OverflowError.
        ({"control": CONTROL_TAR, "weight": 10**400}, "lidar\\.weight must be 1\\.0"),
        ({"control": CONTROL_TAR, "colour": 1}, "unknown keys"),
        # Keys of mixed types (Python API) are counted, not sorted (no TypeError).
        ({1: 0, "x": 0, "control": CONTROL_TAR}, "unknown keys \\(2\\)"),
        ([("control", CONTROL_TAR)], "must be an object"),
    ],
)
def test_lidar_extra_param_validator_rejects_at_enqueue(value, message):
    # Every check that needs no decoding runs when the request is enqueued; a failure there is
    # a request error before the request reaches the worker.
    with pytest.raises(ValueError, match=message):
        validate_lidar_extra_param(value)


@pytest.mark.cpu_only
def test_lidar_extra_param_errors_do_not_echo_the_input():
    secret = b"SECRET-PAYLOAD" * 8
    for value in ({"control": secret}, {"control": CONTROL_TAR, "condition": secret}):
        with pytest.raises(ValueError) as excinfo:
            validate_lidar_extra_param(value)
        assert "SECRET" not in str(excinfo.value)
        assert f"{len(secret)} bytes" in str(excinfo.value)
    # Scalar fields name the type of a bad value, never the value.
    for key in ("num_conditional_sweeps", "weight"):
        for bad in (secret, secret.decode()):
            value = {"control": CONTROL_TAR, "condition": TARGET_TAR, key: bad}
            with pytest.raises(ValueError, match=f"got {type(bad).__name__}") as excinfo:
                validate_lidar_extra_param(value)
            assert "SECRET" not in str(excinfo.value)
    with pytest.raises(ValueError, match="got str") as excinfo:
        validate_wsm_extra_param({"weight": secret.decode()})
    assert "SECRET" not in str(excinfo.value)
    # Unknown keys are counted, never named.
    for validate, value in (
        (validate_lidar_extra_param, {"control": CONTROL_TAR, secret.decode(): 1}),
        (validate_wsm_extra_param, {secret.decode(): 1}),
    ):
        with pytest.raises(ValueError, match="unknown keys \\(1\\)") as excinfo:
            validate(value)
        assert "SECRET" not in str(excinfo.value)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "value,message",
    [
        ({"control_path": "wsm.mp4"}, "do not also set wsm\\.control_path"),
        ({"control_path": ""}, "do not also set wsm\\.control_path"),
        ({"weight": 0.5}, "wsm\\.weight must be 1\\.0"),
        ({"weight": 2}, "wsm\\.weight must be 1\\.0"),
        ({"weight": 10**400}, "wsm\\.weight must be 1\\.0"),
        ({"weight": math.inf}, "finite number"),
        ({"preset": 1}, "unknown keys"),
        ({1: 0, "preset": 1}, "unknown keys \\(2\\)"),
        (True, "must be an object"),
    ],
)
def test_wsm_extra_param_validator_rejects_at_enqueue(value, message):
    with pytest.raises(ValueError, match=message):
        validate_wsm_extra_param(value)


@pytest.mark.cpu_only
def test_lidar_extra_param_validator_reads_only_the_header():
    # Archives that identify as tar / safetensors but cannot be decoded pass the enqueue
    # checks; the worker decodes them and reports the failure.
    truncated_tar = CONTROL_TAR[:512]
    broken_safetensors = _unreadable("corrupt_safetensors")
    validate_lidar_extra_param({"control": truncated_tar, "condition": truncated_tar})
    validate_lidar_extra_param({"control": broken_safetensors})
    for control in (truncated_tar, broken_safetensors):
        with pytest.raises(ValueError):
            load_joint_lidar_inputs(_lidar_request(control, num_sweeps=2), PROJECTION)

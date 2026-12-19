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
"""Range-view output (the ``lidar`` output field) of joint camera + LiDAR Cosmos3.

CPU tests on small synthetic decoded clips: the width crop, the validity rules, the range filter
against a per-ray loop written independently here (azimuth wrap, neighbour support), clamps,
zeroing, dtypes and shapes, frame-ID validation, the joint output helpers, and the up-front
rejection of joint controls without source frame IDs. One GPU test checks that the filter runs
on CUDA and agrees with the CPU result.
"""

import math
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from test_cosmos3_lidar_inputs import (
    CONTROL_SAFETENSORS,
    CONTROL_TAR,
    RANGE_PROJECTION_CONFIG,
    TENSOR_CLIP,
    _params,
)

from tensorrt_llm._torch.visual_gen.models.cosmos3 import lidar_output
from tensorrt_llm._torch.visual_gen.models.cosmos3.guardrails import GUARDRAILS_DISABLED_ENV
from tensorrt_llm._torch.visual_gen.models.cosmos3.lidar_inputs import (
    LidarRangeProjection,
    require_joint_control_frame_ids,
    resolve_joint_lidar_request,
)
from tensorrt_llm._torch.visual_gen.models.cosmos3.lidar_output import (
    DEFAULT_RANGE_SMOOTHING,
    LidarRangeSmoothing,
    crop_to_semantic_width,
    lidar_range_view_tensors,
    smooth_metric_range,
)
from tensorrt_llm._torch.visual_gen.models.cosmos3.pipeline_cosmos3_multiview import (
    Cosmos3JointOutput,
    Cosmos3MultiviewPipeline,
)
from tensorrt_llm._torch.visual_gen.output import PipelineOutput

pytestmark = [pytest.mark.cosmos3]

# A small canvas: 8 semantic columns padded by 2 on each side.
H, W_SEM, W_MODEL = 3, 8, 12
PAD = (W_MODEL - W_SEM) // 2
PROJECTION = LidarRangeProjection(
    native_height=H,
    native_width=W_SEM,
    semantic_width=W_SEM,
    model_width=W_MODEL,
    min_range_m=5.0,
    max_range_m=100.0,
    validity_threshold=0.5,
)
# exp(-k^2 / (2 * 1.5^2)): spatial weight of the neighbour k columns away (default sigma 1.5).
NEIGHBOUR_1 = math.exp(-1.0 / 4.5)
NEIGHBOUR_2 = math.exp(-4.0 / 4.5)


def _pad(semantic: torch.Tensor) -> torch.Tensor:
    """Circular pad ``[..., W_SEM]`` to ``W_MODEL`` (column j reads semantic (j - PAD) % W_SEM)."""
    return semantic[..., [(j - PAD) % W_SEM for j in range(W_MODEL)]]


def _clip(range_m, intensity=None, validity=None) -> torch.Tensor:
    """``[1, 3, S, H, W_MODEL]`` decoded clip from semantic ``[S, H, W_SEM]`` channels."""
    range_m = torch.as_tensor(range_m, dtype=torch.float32)
    intensity = torch.full_like(range_m, 0.5) if intensity is None else intensity
    validity = torch.ones_like(range_m) if validity is None else validity
    return _pad(torch.stack([range_m, intensity.float(), validity.float()]))[None]


def _ids(num_sweeps):
    return torch.arange(num_sweeps, dtype=torch.int64) * 3


def _reference_filter(ranges, keep, *, support_cut=0.45):
    """Per-ray loop of the default 1 x 5 window, in float64.

    Returns the filtered ranges, the kept mask and each ray's neighbour support.
    """
    ranges = ranges.double()
    out = ranges.clone()
    kept = torch.zeros_like(keep)
    support = torch.zeros_like(ranges)
    num_sweeps, height, width = ranges.shape
    for t in range(num_sweeps):
        for r in range(height):
            for c in range(width):
                if not keep[t, r, c]:
                    continue
                center = float(ranges[t, r, c])
                sigma = 0.2 + 0.03 * abs(center)
                total, weighted, own = 0.0, 0.0, 0.0
                for k in range(-2, 3):
                    j = (c + k) % width  # the azimuth wraps
                    if not keep[t, r, j]:
                        continue
                    value = float(ranges[t, r, j])
                    w = math.exp(-(k * k) / 4.5) * math.exp(-0.5 * ((value - center) / sigma) ** 2)
                    total += w
                    weighted += w * value
                    if k == 0:
                        own = w
                support[t, r, c] = total - own
                if total - own >= support_cut:
                    kept[t, r, c] = True
                    out[t, r, c] = weighted / total
    return out, kept, support


def _surface_sweeps(seed=0, num_sweeps=2, width=16):
    """Per-row smooth surfaces with jitter, a few flying pixels and dropped rays."""
    gen = torch.Generator().manual_seed(seed)
    base = torch.tensor([8.0, 30.0, 90.0]).view(1, H, 1)
    ranges = base + 0.15 * torch.randn(num_sweeps, H, width, generator=gen)
    ranges[0, 1, 5] = 70.0  # flying pixel
    ranges[1, 2, 0] = 20.0  # flying pixel on the seam column
    keep = torch.rand(num_sweeps, H, width, generator=gen) > 0.2
    keep[0, 1, 5] = keep[1, 2, 0] = True
    return ranges, keep


# ---------------------------------------------------------------------------
# Projection and crop
# ---------------------------------------------------------------------------


@pytest.mark.cpu_only
def test_projection_carries_range_span_and_validity_threshold():
    config = dict(
        RANGE_PROJECTION_CONFIG, min_range_m=2.0, max_range_m=50.0, validity_threshold=0.3
    )
    projection = LidarRangeProjection.from_config(config)
    assert (projection.min_range_m, projection.max_range_m) == (2.0, 50.0)
    assert projection.validity_threshold == 0.3
    narrow = projection.with_native_width(1800)
    assert (narrow.native_width, narrow.min_range_m, narrow.validity_threshold) == (1800, 2.0, 0.3)
    with pytest.raises(ValueError, match="validity_threshold"):
        LidarRangeProjection.from_config(dict(RANGE_PROJECTION_CONFIG, validity_threshold=1.0))
    with pytest.raises(ValueError, match="max_range_m"):
        LidarRangeProjection.from_config(dict(RANGE_PROJECTION_CONFIG, max_range_m=5.0))


@pytest.mark.cpu_only
def test_crop_to_semantic_width():
    video = torch.arange(W_MODEL, dtype=torch.float32).view(1, 1, W_MODEL)
    assert crop_to_semantic_width(video, semantic_width=W_SEM).flatten().tolist() == list(
        map(float, range(PAD, PAD + W_SEM))
    )
    # The checkpoint canvas: 1808 columns, 4 padding columns on each side.
    wide = torch.arange(1808).view(1, 1808)
    assert crop_to_semantic_width(wide, semantic_width=1800).flatten().tolist() == list(
        range(4, 1804)
    )
    assert crop_to_semantic_width(video, semantic_width=W_MODEL) is video
    with pytest.raises(ValueError, match="even circular padding"):
        crop_to_semantic_width(video, semantic_width=W_SEM + 1)
    with pytest.raises(ValueError, match="even circular padding"):
        crop_to_semantic_width(video, semantic_width=W_MODEL + 2)


@pytest.mark.cpu_only
def test_crop_undoes_circular_padding():
    gen = torch.Generator().manual_seed(3)
    semantic = torch.rand(3, 2, H, W_SEM, generator=gen)
    assert torch.equal(crop_to_semantic_width(_pad(semantic), semantic_width=W_SEM), semantic)


# ---------------------------------------------------------------------------
# Range filter
# ---------------------------------------------------------------------------


@pytest.mark.cpu_only
def test_default_smoothing_is_the_reference_default():
    # Reference RangeSmoothing() field defaults.
    assert DEFAULT_RANGE_SMOOTHING == LidarRangeSmoothing(
        azimuth_kernel_size=5,
        elevation_kernel_size=1,
        spatial_sigma=1.5,
        range_sigma_m=0.2,
        range_sigma_ratio=0.03,
        min_neighbor_support=0.45,
        strength=1.0,
    )
    assert DEFAULT_RANGE_SMOOTHING.window_size == 5


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "field, value",
    [
        ("azimuth_kernel_size", 4),
        ("azimuth_kernel_size", 1),
        ("elevation_kernel_size", 2),
        ("elevation_kernel_size", 0),
        ("spatial_sigma", 0.0),
        ("range_sigma_m", -1.0),
        ("range_sigma_ratio", -0.1),
        ("min_neighbor_support", 4.5),
        ("min_neighbor_support", -0.1),
        ("strength", 1.5),
    ],
)
def test_smoothing_config_rejects_invalid_values(field, value):
    with pytest.raises(ValueError, match=field):
        LidarRangeSmoothing(**{field: value})


@pytest.mark.cpu_only
def test_filter_matches_a_per_ray_loop():
    ranges, keep = _surface_sweeps()
    smoothed, kept = smooth_metric_range(ranges, keep)
    expected, expected_kept, support = _reference_filter(ranges, keep)
    assert smoothed.dtype == torch.float32 and kept.dtype == torch.bool
    assert smoothed.shape == ranges.shape and kept.shape == keep.shape
    # Rays whose support sits on the cut may round either way in float32.
    decided = (support - 0.45).abs() > 1e-4
    assert torch.equal(kept[decided], expected_kept[decided])
    assert int(kept.sum()) > int(keep.sum()) // 2  # the surfaces corroborate most rays
    torch.testing.assert_close(smoothed.double()[decided], expected[decided], rtol=1e-5, atol=1e-5)
    # Dropped rays keep their input range.
    assert torch.equal(smoothed[~kept], ranges[~kept])
    # Both flying pixels are dropped.
    assert not kept[0, 1, 5] and not kept[1, 2, 0]


@pytest.mark.cpu_only
def test_filter_wraps_in_azimuth():
    width = W_SEM
    ranges = torch.full((1, 1, width), 10.0)
    keep = torch.zeros(1, 1, width, dtype=torch.bool)
    keep[0, 0, [0, width - 1]] = True  # neighbours only across the seam
    keep[0, 0, 3] = True  # no valid neighbour
    _, kept = smooth_metric_range(ranges, keep)
    assert kept[0, 0].tolist() == [c in (0, width - 1) for c in range(width)]


@pytest.mark.cpu_only
def test_min_neighbor_support_drops_uncorroborated_rays():
    # Columns 1 and 2 corroborate each other with one neighbour at distance 1 (weight 0.8007).
    ranges = torch.full((1, 1, W_SEM), 10.0)
    keep = torch.zeros(1, 1, W_SEM, dtype=torch.bool)
    keep[0, 0, [1, 2]] = True
    for cut, survives in ((NEIGHBOUR_1 - 1e-3, True), (NEIGHBOUR_1 + 1e-3, False)):
        smoothing = LidarRangeSmoothing(min_neighbor_support=cut)
        _, kept = smooth_metric_range(ranges, keep, smoothing=smoothing)
        assert kept[0, 0, 1].item() is survives and kept[0, 0, 2].item() is survives
    # A neighbour two columns away weighs NEIGHBOUR_2 (0.411) < 0.45: dropped by default.
    keep = torch.zeros(1, 1, W_SEM, dtype=torch.bool)
    keep[0, 0, [1, 3]] = True
    _, kept = smooth_metric_range(ranges, keep)
    assert not kept.any()
    # A neighbour many range bandwidths away weighs nothing: a flying pixel is dropped.
    ranges[0, 0, 2] = 60.0
    keep[0, 0, :] = True
    _, kept = smooth_metric_range(ranges, keep)
    assert not kept[0, 0, 2] and kept[0, 0, [0, 1, 3, 4, 5, 6, 7]].all()


@pytest.mark.cpu_only
def test_filter_averages_with_the_bilateral_weights():
    ranges = torch.tensor([[[10.0, 10.0, 10.4, 10.0, 10.0, 10.0, 10.0, 10.0]]])
    keep = torch.ones_like(ranges, dtype=torch.bool)
    smoothed, _ = smooth_metric_range(ranges, keep)
    sigma = 0.2 + 0.03 * 10.4
    w = [NEIGHBOUR_2, NEIGHBOUR_1, 1.0, NEIGHBOUR_1, NEIGHBOUR_2]
    w = [wk * (1.0 if k == 2 else math.exp(-0.5 * (0.4 / sigma) ** 2)) for k, wk in enumerate(w)]
    expected = (10.4 * w[2] + 10.0 * (sum(w) - w[2])) / sum(w)
    assert smoothed[0, 0, 2].item() == pytest.approx(expected, rel=1e-6)


@pytest.mark.cpu_only
def test_filter_strength_and_shape_checks():
    ranges, keep = _surface_sweeps()
    smoothed, kept = smooth_metric_range(ranges, keep, smoothing=LidarRangeSmoothing(strength=0.0))
    assert torch.equal(smoothed, ranges)
    with pytest.raises(ValueError, match="matching range and validity shapes"):
        smooth_metric_range(ranges, keep[:1])
    with pytest.raises(ValueError, match="H,W"):
        smooth_metric_range(ranges[0, 0, :], keep[0, 0, :])
    with pytest.raises(ValueError, match="narrower"):
        smooth_metric_range(ranges[..., :4], keep[..., :4])


@pytest.mark.cpu_only
def test_filter_blocks_do_not_change_the_result(monkeypatch):
    ranges, keep = _surface_sweeps(num_sweeps=5)
    whole = smooth_metric_range(ranges, keep)
    # One sweep per block.
    monkeypatch.setattr(lidar_output, "_WINDOW_ELEMENT_BUDGET", H * 16 * 5)
    blocked = smooth_metric_range(ranges, keep)
    assert torch.equal(whole[1], blocked[1])
    torch.testing.assert_close(whole[0], blocked[0], rtol=0.0, atol=1e-5)


# ---------------------------------------------------------------------------
# Range view
# ---------------------------------------------------------------------------


@pytest.mark.cpu_only
def test_validity_rules_and_zeroing():
    # One row per rule; columns 0..7. Smoothing off so values are exact.
    range_m = torch.full((1, H, W_SEM), 20.0)
    validity = torch.ones(1, H, W_SEM)
    intensity = torch.full((1, H, W_SEM), 0.25)
    validity[0, 0, 1] = 0.49  # below the 0.5 cut
    validity[0, 0, 2] = 0.5  # on the cut: kept
    range_m[0, 1, :6] = torch.tensor([4.99, 5.0, 100.0, 100.01, float("nan"), float("inf")])
    intensity[0, 2, :4] = torch.tensor([1.5, -0.25, float("nan"), 0.625])
    validity[0, 2, 3] = 0.0  # a dropped ray with a finite intensity
    clip = _clip(range_m, intensity, validity)
    out = lidar_range_view_tensors(clip, PROJECTION, _ids(1), smoothing=None)
    rng, inten = out["range_m"][0], out["intensity"][0].float()
    assert rng[0].tolist() == [20.0, 0.0, 20.0, 20.0, 20.0, 20.0, 20.0, 20.0]
    assert rng[1, :6].tolist() == [0.0, 5.0, 100.0, 0.0, 0.0, 0.0]
    assert inten[0, 1] == 0.0 and inten[0, 2] == 0.25
    assert inten[1, :6].tolist() == [0.0, 0.25, 0.25, 0.0, 0.0, 0.0]
    # Intensity clamped to [0, 1], 0 when non-finite or dropped.
    assert inten[2, :4].tolist() == [1.0, 0.0, 0.0, 0.0]
    assert rng[2, 3] == 0.0


@pytest.mark.cpu_only
def test_validity_threshold_and_span_come_from_the_projection():
    range_m = torch.tensor([[[3.0, 10.0, 60.0, 20.0, 20.0, 20.0, 20.0, 20.0]] * H])
    projection = replace(PROJECTION, min_range_m=2.0, max_range_m=50.0, validity_threshold=0.8)

    def range_view(validity):
        clip = _clip(range_m, None, torch.full_like(range_m, validity))
        return lidar_range_view_tensors(clip, projection, _ids(1), smoothing=None)["range_m"]

    assert not range_view(0.7).any()
    assert range_view(0.9)[0, 0, :3].tolist() == [3.0, 10.0, 0.0]


@pytest.mark.cpu_only
def test_range_is_clamped_after_the_filter(monkeypatch):
    range_m = torch.tensor([[[5.0, 100.0, 50.0, 20.0, 20.0, 20.0, 20.0, 20.0]] * H])

    def drifting_filter(ranges, valid, *, smoothing):
        drift = torch.tensor([-1.0, 1.0, 0.0] + [0.0] * (W_SEM - 3))
        return ranges + drift, valid

    monkeypatch.setattr(lidar_output, "smooth_metric_range", drifting_filter)
    out = lidar_range_view_tensors(_clip(range_m), PROJECTION, _ids(1))
    assert out["range_m"][0, 0, :3].tolist() == [5.0, 100.0, 50.0]


@pytest.mark.cpu_only
def test_default_filter_runs_on_the_semantic_grid():
    # Semantic columns 0 and W-1 are each other's only valid neighbours (across the seam). The
    # model-width clip carries invalid padding columns: a filter on the padded canvas would see
    # no neighbours there and drop both rays.
    range_m = torch.full((1, H, W_SEM), 10.0)
    validity = torch.zeros(1, H, W_SEM)
    validity[..., [0, W_SEM - 1]] = 1.0
    clip = _clip(range_m, None, validity)
    clip[:, 2, :, :, :PAD] = 0.0
    clip[:, 2, :, :, PAD + W_SEM :] = 0.0
    out = lidar_range_view_tensors(clip, PROJECTION, _ids(1))
    kept = out["range_m"][0] > 0
    assert kept.tolist() == [[c in (0, W_SEM - 1) for c in range(W_SEM)]] * H
    torch.testing.assert_close(out["range_m"][0][kept], torch.full((2 * H,), 10.0))


@pytest.mark.cpu_only
def test_default_filter_matches_the_per_ray_loop_through_the_range_view():
    ranges, keep = _surface_sweeps(seed=1, width=W_SEM)
    out = lidar_range_view_tensors(_clip(ranges, None, keep.float()), PROJECTION, _ids(2))
    expected, expected_kept, support = _reference_filter(ranges, keep)
    decided = (support - 0.45).abs() > 1e-4
    got_kept = out["range_m"] > 0
    assert torch.equal(got_kept[decided], expected_kept[decided])
    both = got_kept & expected_kept
    torch.testing.assert_close(out["range_m"][both].double(), expected[both], rtol=1e-5, atol=1e-5)
    assert torch.equal(out["intensity"][got_kept], torch.full_like(out["intensity"][got_kept], 0.5))
    assert not out["intensity"][~got_kept].any()


@pytest.mark.cpu_only
def test_output_dtypes_and_shapes():
    gen = torch.Generator().manual_seed(0)
    clip = torch.rand(1, 3, 4, H, W_MODEL, generator=gen, dtype=torch.float64)
    clip[:, 0] = 5 + 95 * clip[:, 0]
    out = lidar_range_view_tensors(clip, PROJECTION, torch.tensor([0, 3, 6, 9], dtype=torch.int32))
    assert list(out) == ["range_m", "intensity", "frame_ids"]
    assert out["range_m"].dtype == torch.float32 and out["range_m"].shape == (4, H, W_SEM)
    assert out["intensity"].dtype == torch.float16 and out["intensity"].shape == (4, H, W_SEM)
    assert out["frame_ids"].dtype == torch.int64 and out["frame_ids"].tolist() == [0, 3, 6, 9]
    for tensor in out.values():
        assert tensor.device.type == "cpu" and tensor.is_contiguous()


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "frame_ids, message",
    [
        (None, "frame_ids are required"),
        (torch.tensor([0, 3]), r"frame_ids must have shape \[3\]"),
        (torch.tensor([[0, 3, 6]]), r"frame_ids must have shape \[3\]"),
        (torch.tensor([0, 3, 3]), "strictly increasing"),
        (torch.tensor([6, 3, 0]), "strictly increasing"),
    ],
)
def test_frame_id_validation(frame_ids, message):
    clip = _clip(torch.full((3, H, W_SEM), 10.0))
    with pytest.raises(ValueError, match=message):
        lidar_range_view_tensors(clip, PROJECTION, frame_ids)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "shape", [(3, 2, H, W_MODEL), (2, 3, 2, H, W_MODEL), (1, 2, 2, H, W_MODEL)]
)
def test_clip_shape_validation(shape):
    with pytest.raises(ValueError, match=r"Expected decoded LiDAR \[1,3,T,H,W\]"):
        lidar_range_view_tensors(torch.zeros(shape), PROJECTION, _ids(2))


# ---------------------------------------------------------------------------
# Joint output helpers and the frame-ID requirement of joint requests
# ---------------------------------------------------------------------------


@pytest.mark.cpu_only
def test_joint_output_builds_the_range_view():
    ranges, keep = _surface_sweeps(seed=4, width=W_SEM)
    clip = _clip(ranges, None, keep.float())
    output = Cosmos3JointOutput(
        output=None,
        lidar=clip,
        lidar_frame_ids=_ids(2),
        lidar_range_projection=PROJECTION,
    )
    expected = lidar_range_view_tensors(clip, PROJECTION, _ids(2))
    tensors = output.lidar_range_view()
    assert list(tensors) == list(expected)
    assert all(torch.equal(tensors[k], expected[k]) for k in expected)


@pytest.mark.cpu_only
def test_joint_pipeline_output_carries_the_range_view_with_a_batch_axis():
    ranges, keep = _surface_sweeps(seed=4, width=W_SEM)
    clip = _clip(ranges, None, keep.float())
    video = torch.zeros(1, 2, H, W_SEM, 3, dtype=torch.uint8)
    camera = PipelineOutput(video=video, frame_rate=30.0)
    joint = Cosmos3JointOutput(
        output=camera,
        lidar=clip,
        lidar_frame_ids=_ids(2),
        lidar_range_projection=PROJECTION,
    )
    out = joint.pipeline_output()
    expected = lidar_range_view_tensors(clip, PROJECTION, _ids(2))
    assert out.video is video and out.frame_rate == 30.0
    assert list(out.lidar) == ["range_m", "intensity", "frame_ids"]
    for name, tensor in expected.items():
        assert out.lidar[name].shape == (1, *tensor.shape)
        assert torch.equal(out.lidar[name][0], tensor), name
    assert camera.lidar is None  # the camera output is not modified
    # No LiDAR clip (blocked, or a rank that does not decode): the camera output as is.
    blocked = replace(joint, lidar=None, lidar_frame_ids=None)
    assert blocked.pipeline_output() is camera


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "control,message",
    [
        (TENSOR_CLIP, "records no source frame IDs"),
        (b"\x1a\x45\xdf\xa3" + bytes(1020), "Unsupported joint camera\\+LiDAR control"),
    ],
    ids=["torch_tensor_file", "unknown_format"],
)
def test_joint_request_without_source_frame_ids_is_rejected(control, message):
    lidar = {"control": control}
    with pytest.raises(ValueError, match=message):
        resolve_joint_lidar_request(
            "", _params(extra={"lidar": lidar}), max_views=3, lidar_fps=10.0
        )
    with pytest.raises(ValueError, match=message):
        require_joint_control_frame_ids(control)


@pytest.mark.cpu_only
@pytest.mark.parametrize("control", [CONTROL_TAR, CONTROL_SAFETENSORS], ids=["tar", "safetensors"])
def test_joint_request_with_source_frame_ids_is_accepted(control):
    lidar = {"control": control}
    joint = resolve_joint_lidar_request(
        "", _params(extra={"lidar": lidar}), max_views=3, lidar_fps=10.0
    )
    assert joint.lidar.control is control
    require_joint_control_frame_ids(control)


@pytest.mark.cpu_only
def test_pipeline_rejects_a_control_without_frame_ids_before_generating(monkeypatch):
    monkeypatch.setenv(GUARDRAILS_DISABLED_ENV, "1")
    pipeline = object.__new__(Cosmos3MultiviewPipeline)
    pipeline.multiview_attention = object()
    # "camera_0" is the camera _params() requests.
    pipeline.transformer = SimpleNamespace(
        multiview_rig=SimpleNamespace(camera_ids={"camera_0": 0}, num_embeddings=12),
        require_lidar_stream=lambda: SimpleNamespace(fps=10.0),
    )

    def fail(*args, **kwargs):
        raise AssertionError("generation must not start")

    pipeline.prepare_view_media = fail
    pipeline.load_lidar_inputs = fail
    pipeline.lidar_range_projection = fail
    pipeline.forward = fail
    pipeline.forward_joint = fail
    params = _params(extra={"lidar": {"control": TENSOR_CLIP}})
    request = SimpleNamespace(prompt="", params=params)
    # infer validates a joint request before generating it.
    with pytest.raises(ValueError, match="records no source frame IDs"):
        pipeline.infer(request)
    # A resolved request built by hand is checked by forward_joint itself.
    joint = resolve_joint_lidar_request("", _params(), max_views=3, lidar_fps=10.0)
    joint = replace(joint, lidar=replace(joint.lidar, control=TENSOR_CLIP))
    with pytest.raises(ValueError, match="records no source frame IDs"):
        Cosmos3MultiviewPipeline.forward_joint(pipeline, joint)


# ---------------------------------------------------------------------------
# GPU
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_filter_on_cuda_agrees_with_cpu():
    ranges, keep = _surface_sweeps(seed=6, num_sweeps=3, width=64)
    cpu = smooth_metric_range(ranges, keep)
    cuda = smooth_metric_range(ranges.cuda(), keep.cuda())
    assert cuda[0].device.type == "cuda" and cuda[1].device.type == "cuda"
    _, _, support = _reference_filter(ranges, keep)
    decided = (support - 0.45).abs() > 1e-4
    assert torch.equal(cuda[1].cpu()[decided], cpu[1][decided])
    torch.testing.assert_close(cuda[0].cpu(), cpu[0], rtol=1e-6, atol=1e-5)
    clip = _clip(ranges[..., :W_SEM], None, keep[..., :W_SEM].float())
    out = lidar_range_view_tensors(clip.cuda(), PROJECTION, _ids(3).cuda())
    assert all(t.device.type == "cpu" for t in out.values())

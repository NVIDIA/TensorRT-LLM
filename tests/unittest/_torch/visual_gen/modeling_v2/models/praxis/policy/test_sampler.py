# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Adapted from runwayml/praxis-1-oss via sgl-project/sglang PR 49872 (Apache-2.0).
"""The Praxis-1 window sampler: time grid, seeded noise, guidance and the Euler loop (CPU).

The time grid values were computed with the sglang PR 49872 implementation of the reference.
"""

import math
from collections.abc import Iterator

import pytest
import torch

from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.policy import sampler

pytestmark = pytest.mark.cpu_only


def test_time_grid_is_the_shifted_float64_grid() -> None:
    assert sampler.window_time_grid(num_steps=2, shift=12.5) == [1.0, 0.9259259259259259, 0.0]
    assert sampler.window_time_grid(num_steps=4, shift=12.5) == [
        1.0,
        0.974025974025974,
        0.9259259259259259,
        0.8064516129032258,
        0.0,
    ]
    assert sampler.window_time_grid(num_steps=2, shift=1.0) == [1.0, 0.5, 0.0]
    with pytest.raises(ValueError, match="num_steps"):
        sampler.window_time_grid(num_steps=0)


@pytest.mark.parametrize("shift", [0.0, -1.0, float("nan"), float("inf")])
def test_a_time_shift_must_be_finite_and_positive(shift: float) -> None:
    with pytest.raises(ValueError, match="t_shift"):
        sampler.SamplerSettings(t_shift=shift)
    with pytest.raises(ValueError, match="t_shift"):
        sampler.window_time_grid(num_steps=2, shift=shift)


@pytest.mark.parametrize("shift", [2.0**-60, 1.0, 12.5, 2.0**53 + 2])
def test_the_time_grid_stays_finite_and_non_increasing(shift: float) -> None:
    """Also at extreme shifts, where ``s * u / (1 + (s - 1) * u)`` gives inf or a knot above 1."""
    assert sampler.SamplerSettings(t_shift=shift).t_shift == shift
    grid = sampler.window_time_grid(num_steps=8, shift=shift)
    assert len(grid) == 9 and grid[0] == 1.0 and grid[-1] == 0.0
    assert all(math.isfinite(t) for t in grid)
    assert all(earlier >= later for earlier, later in zip(grid, grid[1:])), grid


@pytest.mark.parametrize(
    "seed, salt, expected",
    [
        (0, 0, 0),
        (0, 1, 1),
        (5, 1, 5000016),
        (-1, 0, 2**63 - 1000003),
        (2**62, 1, (2**62 * 1000003 + 1) & (2**63 - 1)),
    ],
)
def test_noise_seed(seed: int, salt: int, expected: int) -> None:
    assert sampler.noise_seed(seed, salt) == expected


def test_noise_is_float32_cpu_noise_of_the_salted_generator() -> None:
    assert (sampler.VIDEO_SALT, sampler.ACTION_SALT) == (0, 1)
    noise = sampler.seeded_normal(shape=(2, 3), seed=7, salt=sampler.ACTION_SALT)
    want = torch.randn((2, 3), generator=torch.Generator().manual_seed(7 * 1000003 + 1))
    assert noise.dtype == torch.float32 and noise.device.type == "cpu"
    assert torch.equal(noise, want)
    video = sampler.seeded_normal(shape=(2, 3), seed=7, salt=sampler.VIDEO_SALT)
    assert not torch.equal(video, noise)


def test_guidance_combine_keeps_the_conditional_bits_at_scale_one() -> None:
    cond = torch.randn(3, 4).to(torch.bfloat16)
    uncond = torch.randn(3, 4).to(torch.bfloat16)
    assert sampler.guidance_combine(cond=cond, uncond=uncond, scale=1.0) is cond
    out = sampler.guidance_combine(cond=cond, uncond=uncond, scale=4.0)
    assert out.dtype == torch.float32
    assert torch.equal(out, uncond.float() + 4.0 * (cond.float() - uncond.float()))


def test_sampler_settings() -> None:
    assert sampler.SamplerSettings().guided
    assert not sampler.SamplerSettings(cfg_video_scale=1.0).guided
    assert sampler.SamplerSettings(cfg_scale=2.0, cfg_video_scale=1.0).guided
    for bad in ({"num_steps": 0}, {"cfg_scale": -1.0}, {"cfg_video_scale": float("nan")}):
        with pytest.raises(ValueError):
            sampler.SamplerSettings(**bad)


class _Velocity:
    """A deterministic velocity that records its calls; the text decides the pass."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, float, bool, bool]] = []

    def __call__(self, text, x_video, x_action, t_cur, decode, act=True):
        kind = "guided" if text.shape[1] == 5 else "unguided"
        self.calls.append((kind, t_cur, decode, act))
        shift = text.float().mean()
        video = x_video * 0.7 + t_cur + shift if decode else None
        action = x_action * -0.3 + 2 * t_cur + shift if act else None
        return video, action


def _inputs() -> dict:
    g = torch.Generator().manual_seed(0)
    return dict(
        noise_video=torch.randn(1, 4, 12, 2, 3, generator=g),
        noise_action=torch.randn(12, 40, generator=g),
        text=torch.randn(1, 5, 8, generator=g),
        text_uncond=torch.randn(1, 3, 8, generator=g),
    )


def _euler(settings: sampler.SamplerSettings, inputs: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """The reference loop written out: Python-float steps, guidance only where the scale is not 1."""
    velocity = _Velocity()
    grid = sampler.window_time_grid(num_steps=settings.num_steps, shift=settings.t_shift)
    xv, xa = inputs["noise_video"], inputs["noise_action"]
    for t_cur, t_next in zip(grid[:-1], grid[1:]):
        v, a = velocity(inputs["text"], xv, xa, t_cur, True)
        if settings.guided:
            v_u, a_u = velocity(
                inputs["text_uncond"],
                xv,
                xa,
                t_cur,
                settings.cfg_video_scale != 1.0,
                act=settings.cfg_scale != 1.0,
            )
            if v_u is not None:
                v = v_u.float() + settings.cfg_video_scale * (v.float() - v_u.float())
            if a_u is not None:
                a = a_u.float() + settings.cfg_scale * (a.float() - a_u.float())
        xv = xv + (t_next - t_cur) * v
        xa = xa + (t_next - t_cur) * a
    return xv, xa


@pytest.mark.parametrize(
    "cfg_scale, cfg_video_scale", [(1.0, 1.0), (1.0, 4.0), (2.0, 1.0), (2.0, 4.0)]
)
def test_euler_loop_and_the_unguided_pass(cfg_scale: float, cfg_video_scale: float) -> None:
    settings = sampler.SamplerSettings(
        num_steps=3, t_shift=12.5, cfg_scale=cfg_scale, cfg_video_scale=cfg_video_scale
    )
    inputs = _inputs()
    velocity = _Velocity()
    video, action = sampler.sample_window_joint(velocity=velocity, settings=settings, **inputs)
    want_video, want_action = _euler(settings, inputs)
    assert torch.equal(video, want_video) and torch.equal(action, want_action)
    # The unguided pass computes only the parts a guidance scale reads.
    unguided = [(decode, act) for kind, _, decode, act in velocity.calls if kind == "unguided"]
    if settings.guided:
        assert unguided == [(cfg_video_scale != 1.0, cfg_scale != 1.0)] * 3
    else:
        assert unguided == []


@pytest.mark.parametrize("shift", [2.0**-20, 0.1, 12.5, 333.0, 2.0**20])
@pytest.mark.parametrize("num_steps", [2, 3, 5, 7, 16, 64])
def test_the_time_grid_is_the_reference_formula_in_its_range(shift: float, num_steps: int) -> None:
    """Inside [2**-20, 2**20] the interior knots are ``s * u / (1 + (s - 1) * u)`` bit for bit."""
    u = torch.linspace(1.0, 0.0, num_steps + 1, dtype=torch.float64)
    reference = [float(t) for t in shift * u / (1.0 + (shift - 1.0) * u)]
    grid = sampler.window_time_grid(num_steps=num_steps, shift=shift)
    assert grid[1:-1] == reference[1:-1]
    assert grid[0] == 1.0 and grid[-1] == 0.0
    assert all(earlier >= later for earlier, later in zip(grid, grid[1:])), grid


def test_trace_tensors_are_built_only_while_tracing(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without a trace the loop builds no marker or grid tensors; with one, their order is kept."""
    built: list = []
    make_tensor = torch.tensor

    def recording_tensor(data, *args, **kwargs) -> torch.Tensor:
        built.append(data)
        return make_tensor(data, *args, **kwargs)

    monkeypatch.setattr(torch, "tensor", recording_tensor)
    settings = sampler.SamplerSettings(num_steps=2, t_shift=1.0, cfg_scale=2.0, cfg_video_scale=4.0)
    sampler.sample_window_joint(velocity=_Velocity(), settings=settings, **_inputs())
    assert built == []
    names: list[str] = []
    sampler.sample_window_joint(
        velocity=_Velocity(),
        settings=settings,
        trace=lambda name, tensor: names.append(name),
        **_inputs(),
    )
    step = ["pass.marker", "pass.marker"] + [
        f"cfg_combine.{kind}.{part}"
        for kind in ("video", "action")
        for part in ("cond", "uncond", "out")
    ]
    assert names == ["sampler.time_grid", *step, *step]
    assert built == [[1.0, 0.5, 0.0], [0, 0], [0, 1], [1, 0], [1, 1]]


def test_a_step_iterator_paces_the_euler_updates() -> None:
    """The iterator yields each update before its passes and ends after the last one."""
    settings = sampler.SamplerSettings(num_steps=3)
    velocity = _Velocity()
    events: list[tuple] = []

    def steps() -> Iterator[int]:
        for step in range(settings.num_steps):
            events.append(("step", step, len(velocity.calls)))
            yield step
        events.append(("end", len(velocity.calls)))

    video, action = sampler.sample_window_joint(
        velocity=velocity, settings=settings, steps=steps(), **_inputs()
    )
    plain = sampler.sample_window_joint(velocity=_Velocity(), settings=settings, **_inputs())
    assert torch.equal(video, plain[0]) and torch.equal(action, plain[1])
    # A guided step makes two passes; the iterator enumerates updates, not passes or grid points.
    assert events == [("step", 0, 0), ("step", 1, 2), ("step", 2, 4), ("end", 6)]
    for wrong in (range(2), range(4), [0, 2, 1]):
        with pytest.raises(ValueError, match="steps"):
            sampler.sample_window_joint(
                velocity=_Velocity(), settings=settings, steps=iter(wrong), **_inputs()
            )


def test_trace_sees_both_parts_of_the_unguided_pass() -> None:
    settings = sampler.SamplerSettings(num_steps=2, cfg_scale=1.0, cfg_video_scale=4.0)
    velocity = _Velocity()
    names: list[str] = []
    traced = sampler.sample_window_joint(
        velocity=velocity,
        settings=settings,
        trace=lambda name, tensor: names.append(name),
        **_inputs(),
    )
    plain = sampler.sample_window_joint(velocity=_Velocity(), settings=settings, **_inputs())
    assert torch.equal(traced[0], plain[0]) and torch.equal(traced[1], plain[1])
    assert [c[2:] for c in velocity.calls if c[0] == "unguided"] == [(True, True)] * 2
    assert names[0] == "sampler.time_grid" and "cfg_combine.action.out" in names


def test_guidance_needs_the_blank_caption() -> None:
    with pytest.raises(ValueError, match="blank caption"):
        sampler.sample_window_joint(
            velocity=_Velocity(),
            settings=sampler.SamplerSettings(),
            **{**_inputs(), "text_uncond": None},
        )

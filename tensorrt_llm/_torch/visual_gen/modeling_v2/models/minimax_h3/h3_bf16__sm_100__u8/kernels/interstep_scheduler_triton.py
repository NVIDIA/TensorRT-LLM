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

# Target-local kernel: u8 sharded-sequence fused inter-step Euler update and finite/nonzero flag reduction.
# Target-local kernel: specialized for 8-GPU (Ulysses=8) SM100 BF16 ragged-delegation / direct-P2P path.

"""Fused MiniMax-H3 inter-step FP32 scheduler update and finite/nonzero checks (Triton).

Replaces the per-step chain of PyTorch elementwise/reduction kernels on each rank:
  - Velocity finite check: ``~torch.isfinite(vel).all()`` (4 kernels + memset per stream)
  - Velocity nonzero check: ``vel.any()`` (1 kernel + memset per stream)
  - Per-step flag packing: ``torch.stack([v_not_fin, a_not_fin, v_nz, a_nz])``
  - Step-0 ``MiniMaxH3Scheduler.index_for_timestep()`` host-blocking D2H syncs (2 per scheduler)
  - Per-step ``MiniMaxH3Scheduler.step()`` scalar + vector kernels (8 kernels per stream)

with a single Triton launch covering both video and audio streams in FP32 and writing the
per-step validity flags ``[v_not_fin, a_not_fin, v_nz, a_nz]`` directly into a pre-allocated
``[total_steps, 4]`` ``int32`` device buffer.

Exact FP32 schedule semantics:
  - ``sigma_t = float32(1.0) - float32(timestep)`` is kept distinct from ``sigma`` (matching
    ``MiniMaxH3Scheduler.step`` because ``1 - (1 - sigma)`` differs from ``sigma`` in float32
    for ``sigma < 0.5``).
  - ``blend`` form:
        ``denoised = sample + sigma_t * vel``
        ``prev_sample = ratio * sample + one_minus_ratio * denoised``
    where ``ratio = float32(sigma_next) / float32(sigma)`` and ``one_minus_ratio = 1.0 - ratio``.
  - ``velocity`` form:
        ``prev_sample = sample + (sigma - sigma_next) * vel``.
  - Bit-exact IEEE-754 float32 validity predicates:
        ``not_fin = (bits & 0x7F800000) == 0x7F800000``  (true iff ``NaN`` or ``+-Inf``)
        ``nonzero = (bits & 0x7FFFFFFF) != 0``           (false iff ``+0.0`` or ``-0.0``;
                                                          true for subnormals, normals, Inf, NaN)
"""

import inspect as _triton_inspect
from dataclasses import dataclass
from typing import Any, Optional

import torch
import triton
import triton.language as tl


def _triton_jit_symbolic(no_spec_names: tuple[str, ...]):
    """Disable Triton scalar specialization on runtime shape/step args."""
    params = _triton_inspect.signature(triton.jit).parameters
    if "do_not_specialize" in params:
        return triton.jit(do_not_specialize=list(no_spec_names))
    return triton.jit


try:
    from diffusers import MiniMaxH3Scheduler
except ImportError:  # pragma: no cover - lightweight unit test environments
    MiniMaxH3Scheduler = None  # type: ignore[assignment,misc]

# 1024 FP32 elements per CTA with 4 warps (8 floats = two 128-bit vector loads/stores per thread):
# Rank 6 (453,120 floats) -> 443 CTAs (~3.0 waves across 148 GB200 SMs);
# Rank 0 (408,864 + 13,248 floats) -> 400 + 13 = 413 CTAs in one wave-balanced launch.
_BLOCK_SIZE = 1024
_NUM_WARPS = 4


@dataclass(frozen=True)
class H3InterstepSchedule:
    """Precomputed FP32 per-step scalar coefficients for ``MiniMaxH3Scheduler``."""

    timesteps_id: int
    sigmas_id: int
    num_steps: int
    is_velocity_form: bool
    sigma_t: tuple[float, ...]
    ratio: tuple[float, ...]
    one_minus_ratio: tuple[float, ...]


def is_fused_scheduler_eligible(scheduler: Any) -> bool:
    """Return True when ``scheduler`` matches the deterministic MiniMaxH3Scheduler Euler contract."""
    if scheduler is None:
        return False
    if MiniMaxH3Scheduler is not None and not isinstance(scheduler, MiniMaxH3Scheduler):
        return False
    config = getattr(scheduler, "config", None)
    if config is None:
        return False
    if getattr(config, "stochastic_sampling", False):
        return False
    euler_form = getattr(config, "euler_update_form", "blend")
    if euler_form not in ("blend", "velocity"):
        return False
    timesteps = getattr(scheduler, "timesteps", None)
    sigmas = getattr(scheduler, "sigmas", None)
    if not isinstance(timesteps, torch.Tensor) or not isinstance(sigmas, torch.Tensor):
        return False
    if timesteps.ndim != 1 or sigmas.ndim != 1:
        return False
    return int(sigmas.numel()) == int(timesteps.numel()) + 1


def build_interstep_schedule(
    scheduler: Any,
    *,
    timesteps_cpu: Optional[torch.Tensor] = None,
    sigmas_cpu: Optional[torch.Tensor] = None,
) -> Optional[H3InterstepSchedule]:
    """Precompute exact FP32 scalar schedule tables on CPU (zero GPU kernels or D2H syncs).

    Pass ``timesteps_cpu`` and ``sigmas_cpu`` captured before ``.to(device)`` in
    ``_set_timesteps`` to avoid any device-to-host synchronization.
    """
    if not is_fused_scheduler_eligible(scheduler):
        return None
    ts_ref: torch.Tensor = scheduler.timesteps
    sig_ref: torch.Tensor = scheduler.sigmas
    t_f32 = (
        timesteps_cpu.detach().to(device="cpu", dtype=torch.float32)
        if timesteps_cpu is not None
        else ts_ref.detach().to(device="cpu", dtype=torch.float32)
    )
    s_f32 = (
        sigmas_cpu.detach().to(device="cpu", dtype=torch.float32)
        if sigmas_cpu is not None
        else sig_ref.detach().to(device="cpu", dtype=torch.float32)
    )
    num_steps = int(t_f32.numel())
    if int(s_f32.numel()) != num_steps + 1:
        return None

    euler_form = getattr(scheduler.config, "euler_update_form", "blend")
    if euler_form == "velocity":
        dt_f32 = s_f32[:-1] - s_f32[1:]
        return H3InterstepSchedule(
            timesteps_id=id(ts_ref),
            sigmas_id=id(sig_ref),
            num_steps=num_steps,
            is_velocity_form=True,
            sigma_t=tuple(dt_f32.tolist()),
            ratio=(1.0,) * num_steps,
            one_minus_ratio=(0.0,) * num_steps,
        )

    # Blend form divides by sigma[i]; fall back cleanly if any sigma[:-1] is zero.
    if num_steps > 0 and not bool((s_f32[:-1] != 0.0).all().item()):
        return None

    # Exact FP32 arithmetic matching MiniMaxH3Scheduler.step():
    #   sigma_from_timestep = 1.0 - timestep
    #   ratio = sigma_next / sigma
    #   one_minus_ratio = 1.0 - ratio
    sigma_t_f32 = 1.0 - t_f32
    ratio_f32 = s_f32[1:] / s_f32[:-1]
    one_minus_ratio_f32 = 1.0 - ratio_f32
    return H3InterstepSchedule(
        timesteps_id=id(ts_ref),
        sigmas_id=id(sig_ref),
        num_steps=num_steps,
        is_velocity_form=False,
        sigma_t=tuple(sigma_t_f32.tolist()),
        ratio=tuple(ratio_f32.tolist()),
        one_minus_ratio=tuple(one_minus_ratio_f32.tolist()),
    )


def schedule_matches_scheduler(
    schedule: Optional[H3InterstepSchedule],
    scheduler: Any,
) -> bool:
    """Return True when ``schedule`` still corresponds to ``scheduler``'s live tensors."""
    if schedule is None or not is_fused_scheduler_eligible(scheduler):
        return False
    return (
        schedule.timesteps_id == id(scheduler.timesteps)
        and schedule.sigmas_id == id(scheduler.sigmas)
        and schedule.num_steps == int(scheduler.timesteps.numel())
    )


@triton.jit
def _update_stream_block(
    sample_ptr,
    vel_ptr,
    out_ptr,
    n_elements,
    block_idx,
    sigma_t,
    ratio,
    one_minus_ratio,
    flags_ptr,
    flag_nf_off,
    flag_nz_off,
    IS_VELOCITY_FORM: tl.constexpr,
    RECORD_FLAGS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Update one contiguous FP32 chunk and reduce its finite/nonzero velocity predicates."""
    base = block_idx.to(tl.int64) * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    full_block = (base + BLOCK_SIZE) <= n_elements
    if full_block:
        vel = tl.load(vel_ptr + offs).to(tl.float32)
        sample = tl.load(sample_ptr + offs).to(tl.float32)
    else:
        mask = offs < n_elements
        vel = tl.load(vel_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        sample = tl.load(sample_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    sigma_t_f32 = sigma_t.to(tl.float32)
    ratio_f32 = ratio.to(tl.float32)
    omr_f32 = one_minus_ratio.to(tl.float32)

    if IS_VELOCITY_FORM:
        prev = sample + sigma_t_f32 * vel
    else:
        denoised = sample + sigma_t_f32 * vel
        prev = ratio_f32 * sample + omr_f32 * denoised

    if full_block:
        tl.store(out_ptr + offs, prev.to(tl.float32))
    else:
        mask = offs < n_elements
        tl.store(out_ptr + offs, prev.to(tl.float32), mask=mask)

    if RECORD_FLAGS:
        # Masked-out lanes carry other=0.0 (bits=0x00000000) -> not_fin=False, nz=False.
        bits = vel.to(tl.int32, bitcast=True)
        not_fin = (bits & 0x7F800000) == 0x7F800000
        nz = (bits & 0x7FFFFFFF) != 0
        has_not_fin = tl.sum(not_fin.to(tl.int32), axis=0)
        has_nz = tl.sum(nz.to(tl.int32), axis=0)
        if has_not_fin != 0:
            tl.atomic_or(flags_ptr + flag_nf_off, 1)
        if has_nz != 0:
            tl.atomic_or(flags_ptr + flag_nz_off, 1)


@_triton_jit_symbolic(("n_video", "n_audio", "flag_row_offset", "n_v_blocks"))
def _minimax_h3_interstep_scheduler_checks_kernel(
    v_sample_ptr,
    v_vel_ptr,
    v_out_ptr,
    n_video,
    v_sigma_t,
    v_ratio,
    v_one_minus_ratio,
    a_sample_ptr,
    a_vel_ptr,
    a_out_ptr,
    n_audio,
    a_sigma_t,
    a_ratio,
    a_one_minus_ratio,
    flags_ptr,
    flag_row_offset,
    n_v_blocks,
    HAS_VIDEO: tl.constexpr,
    HAS_AUDIO: tl.constexpr,
    IS_VELOCITY_FORM_V: tl.constexpr,
    IS_VELOCITY_FORM_A: tl.constexpr,
    RECORD_FLAGS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Single-launch fused FP32 scheduler update + finite/nonzero checks for video & audio."""
    pid = tl.program_id(0)
    if HAS_VIDEO and HAS_AUDIO:
        if pid < n_v_blocks:
            _update_stream_block(
                v_sample_ptr,
                v_vel_ptr,
                v_out_ptr,
                n_video,
                pid,
                v_sigma_t,
                v_ratio,
                v_one_minus_ratio,
                flags_ptr,
                flag_row_offset + 0,
                flag_row_offset + 2,
                IS_VELOCITY_FORM_V,
                RECORD_FLAGS,
                BLOCK_SIZE,
            )
        else:
            _update_stream_block(
                a_sample_ptr,
                a_vel_ptr,
                a_out_ptr,
                n_audio,
                pid - n_v_blocks,
                a_sigma_t,
                a_ratio,
                a_one_minus_ratio,
                flags_ptr,
                flag_row_offset + 1,
                flag_row_offset + 3,
                IS_VELOCITY_FORM_A,
                RECORD_FLAGS,
                BLOCK_SIZE,
            )
    elif HAS_VIDEO:
        _update_stream_block(
            v_sample_ptr,
            v_vel_ptr,
            v_out_ptr,
            n_video,
            pid,
            v_sigma_t,
            v_ratio,
            v_one_minus_ratio,
            flags_ptr,
            flag_row_offset + 0,
            flag_row_offset + 2,
            IS_VELOCITY_FORM_V,
            RECORD_FLAGS,
            BLOCK_SIZE,
        )
    elif HAS_AUDIO:
        _update_stream_block(
            a_sample_ptr,
            a_vel_ptr,
            a_out_ptr,
            n_audio,
            pid,
            a_sigma_t,
            a_ratio,
            a_one_minus_ratio,
            flags_ptr,
            flag_row_offset + 1,
            flag_row_offset + 3,
            IS_VELOCITY_FORM_A,
            RECORD_FLAGS,
            BLOCK_SIZE,
        )


def fused_interstep_scheduler_step(
    video_sample: torch.Tensor,
    video_velocity: torch.Tensor,
    video_schedule: H3InterstepSchedule,
    step_idx: int,
    *,
    audio_sample: Optional[torch.Tensor] = None,
    audio_velocity: Optional[torch.Tensor] = None,
    audio_schedule: Optional[H3InterstepSchedule] = None,
    step_flags: Optional[torch.Tensor] = None,
    inplace: bool = False,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Run one fused FP32 MiniMax-H3 inter-step scheduler update + validity check launch.

    Args:
        video_sample: Contiguous FP32 CUDA tensor of local video latents.
        video_velocity: Contiguous FP32 CUDA tensor of local video model output.
        video_schedule: Precomputed ``H3InterstepSchedule`` for the video scheduler.
        step_idx: Zero-based ordinal denoising step index ``0 <= step_idx < num_steps``.
        audio_sample: Optional contiguous FP32 CUDA tensor of local audio latents.
        audio_velocity: Optional contiguous FP32 CUDA tensor of local audio model output.
        audio_schedule: Precomputed ``H3InterstepSchedule`` for the audio scheduler.
        step_flags: Optional zero-initialized ``[total_steps, 4]`` contiguous ``torch.int32``
            CUDA tensor recording ``[v_not_fin, a_not_fin, v_nz, a_nz]`` per step.
        inplace: When True (and grad is disabled on contiguous inputs), writes the updated
            latents directly into ``video_sample`` / ``audio_sample`` without temporary
            allocations.

    Returns:
        ``(next_video_sample, next_audio_sample)`` preserving exact input shapes and FP32 dtype.
    """
    if video_sample.device.type != "cuda":
        raise ValueError("fused_interstep_scheduler_step requires CUDA tensors.")
    if video_sample.dtype != torch.float32 or video_velocity.dtype != torch.float32:
        raise ValueError("fused_interstep_scheduler_step requires torch.float32 video tensors.")
    if video_sample.shape != video_velocity.shape:
        raise ValueError(
            f"Video sample shape {tuple(video_sample.shape)} != velocity shape "
            f"{tuple(video_velocity.shape)}."
        )

    v_sample = video_sample if video_sample.is_contiguous() else video_sample.contiguous()
    v_vel = video_velocity if video_velocity.is_contiguous() else video_velocity.contiguous()
    n_video = int(v_sample.numel())

    has_audio_tensors = audio_sample is not None and audio_velocity is not None
    if has_audio_tensors:
        assert audio_sample is not None and audio_velocity is not None
        if audio_schedule is None:
            raise ValueError("audio_schedule is required when audio tensors are provided.")
        if audio_sample.device != v_sample.device or audio_velocity.device != v_sample.device:
            raise ValueError("Audio tensors must reside on the same CUDA device as video.")
        if audio_sample.dtype != torch.float32 or audio_velocity.dtype != torch.float32:
            raise ValueError("fused_interstep_scheduler_step requires torch.float32 audio tensors.")
        if audio_sample.shape != audio_velocity.shape:
            raise ValueError(
                f"Audio sample shape {tuple(audio_sample.shape)} != velocity shape "
                f"{tuple(audio_velocity.shape)}."
            )
        a_sample = audio_sample if audio_sample.is_contiguous() else audio_sample.contiguous()
        a_vel = audio_velocity if audio_velocity.is_contiguous() else audio_velocity.contiguous()
        n_audio = int(a_sample.numel())
    else:
        a_sample = None
        a_vel = None
        n_audio = 0

    record_flags = step_flags is not None
    if record_flags:
        assert step_flags is not None
        if (
            step_flags.device != v_sample.device
            or step_flags.dtype != torch.int32
            or not step_flags.is_contiguous()
            or step_flags.ndim != 2
            or step_flags.shape[1] != 4
            or step_idx < 0
            or step_idx >= step_flags.shape[0]
        ):
            raise ValueError(
                "step_flags must be a contiguous [total_steps, 4] int32 CUDA tensor covering step_idx."
            )

    can_inplace = inplace and (not torch.is_grad_enabled())
    if n_video > 0:
        v_out = (
            v_sample
            if (can_inplace and v_sample is video_sample and not v_sample.requires_grad)
            else torch.empty_like(v_sample)
        )
    else:
        v_out = video_sample

    if has_audio_tensors:
        assert a_sample is not None
        if n_audio > 0:
            a_out: Optional[torch.Tensor] = (
                a_sample
                if (can_inplace and a_sample is audio_sample and not a_sample.requires_grad)
                else torch.empty_like(a_sample)
            )
        else:
            a_out = audio_sample
    else:
        a_out = None

    has_video = n_video > 0
    has_audio = n_audio > 0
    if not has_video and not has_audio:
        return v_out, a_out

    n_v_blocks = triton.cdiv(n_video, _BLOCK_SIZE) if has_video else 0
    n_a_blocks = triton.cdiv(n_audio, _BLOCK_SIZE) if has_audio else 0
    total_blocks = n_v_blocks + n_a_blocks

    v_sigma_t = video_schedule.sigma_t[step_idx] if has_video else 0.0
    v_ratio = video_schedule.ratio[step_idx] if has_video else 1.0
    v_omr = video_schedule.one_minus_ratio[step_idx] if has_video else 0.0
    v_vel_form = video_schedule.is_velocity_form if has_video else False

    if has_audio:
        assert audio_schedule is not None
        a_sigma_t = audio_schedule.sigma_t[step_idx]
        a_ratio = audio_schedule.ratio[step_idx]
        a_omr = audio_schedule.one_minus_ratio[step_idx]
        a_vel_form = audio_schedule.is_velocity_form
    else:
        a_sigma_t = 0.0
        a_ratio = 1.0
        a_omr = 0.0
        a_vel_form = False

    # Provide valid non-empty dummy pointers for unused streams so Triton argument marshaling
    # never inspects a zero-byte storage base pointer.
    dummy_ptr = v_out if has_video else a_out
    assert dummy_ptr is not None
    v_s_arg = v_sample if has_video else dummy_ptr
    v_v_arg = v_vel if has_video else dummy_ptr
    v_o_arg = v_out if has_video else dummy_ptr
    a_s_arg = a_sample if has_audio else dummy_ptr
    a_v_arg = a_vel if has_audio else dummy_ptr
    a_o_arg = a_out if has_audio else dummy_ptr
    flags_arg = step_flags if record_flags else dummy_ptr

    _minimax_h3_interstep_scheduler_checks_kernel[(total_blocks,)](
        v_s_arg,
        v_v_arg,
        v_o_arg,
        n_video,
        v_sigma_t,
        v_ratio,
        v_omr,
        a_s_arg,
        a_v_arg,
        a_o_arg,
        n_audio,
        a_sigma_t,
        a_ratio,
        a_omr,
        flags_arg,
        step_idx * 4,
        n_v_blocks,
        HAS_VIDEO=has_video,
        HAS_AUDIO=has_audio,
        IS_VELOCITY_FORM_V=v_vel_form,
        IS_VELOCITY_FORM_A=a_vel_form,
        RECORD_FLAGS=record_flags,
        BLOCK_SIZE=_BLOCK_SIZE,
        num_warps=_NUM_WARPS,
    )
    return v_out, a_out

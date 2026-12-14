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

from __future__ import annotations

import os
from typing import Any, Callable, ContextManager, Optional, Sequence

import torch
import torch.nn as nn

from tensorrt_llm.logger import logger

GUARDRAIL_HF_REPO = "nvidia/Cosmos-1.0-Guardrail"
GUARDRAIL_REVISION = "cf03c0395fac8c4de386c0bdab12cc4fc8d66362"

# The guardrail repo carries ~17 GB of Cosmos 1.0-era checkpoints that
# CosmosSafetyChecker no longer instantiates; fetch only what it loads.
GUARDRAIL_ALLOW_PATTERNS = ["blocklist/*", "face_blur_filter/*"]

# Setting this environment variable to "1" disables the Cosmos3 guardrails.
GUARDRAILS_DISABLED_ENV = "TRTLLM_DISABLE_COSMOS3_GUARDRAILS"

# Opt-in guardrail offload components (rank 0 only): the Qwen3Guard text checker and
# the RetinaFace video face-blur model.
COSMOS3_TEXT_GUARDRAIL_OFFLOAD_COMPONENT = "text_guardrail"
COSMOS3_VIDEO_GUARDRAIL_OFFLOAD_COMPONENT = "video_guardrail"

# Text guardrail decision broadcast from rank 0.
_TEXT_ALLOWED = 0
_TEXT_BLOCKED = 1
_TEXT_CHECK_FAILED = 2


def guardrails_disabled() -> bool:
    """Whether the environment opts out of the Cosmos3 guardrails."""
    return os.environ.get(GUARDRAILS_DISABLED_ENV, "0") == "1"


def agree_guardrails_disabled(disabled: bool) -> bool:
    """Rank 0's guardrail opt-out, broadcast to every rank.

    Every rank must call this when torch.distributed is initialized with more than one rank
    (it broadcasts a CPU tensor on the default group). A rank whose own ``disabled`` differs
    from rank 0's logs a warning and follows rank 0, so every rank takes the same guardrail
    branch and reaches the same collectives. Returns ``disabled`` unchanged on one rank.
    """
    dist = torch.distributed
    if not (dist.is_available() and dist.is_initialized()) or dist.get_world_size() == 1:
        return disabled
    flag = torch.tensor([int(disabled)], dtype=torch.int32)
    dist.broadcast(flag, src=0)
    agreed = bool(flag.item())
    if agreed != disabled:
        logger.warning(
            f"{GUARDRAILS_DISABLED_ENV} differs from rank 0 on rank {dist.get_rank()}; "
            f"following rank 0 (guardrails {'disabled' if agreed else 'enabled'})."
        )
    return agreed


def load_safety_checker(rank: int, device: torch.device) -> Optional[Any]:
    """Load the Cosmos safety checker on rank 0; other ranks get ``None``.

    Raises:
        ValueError: if the ``cosmos_guardrail`` package is not installed (on every rank).
    """
    try:
        from cosmos_guardrail import CosmosSafetyChecker
    except (ImportError, ModuleNotFoundError):
        raise ValueError(
            "Cosmos Guardrail is not installed. This is in violation of the "
            "[NVIDIA Open Model License Agreement]"
            "(https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license). "
            "Please run the following installation commands or "
            f"explicitly disable guardrails by setting {GUARDRAILS_DISABLED_ENV}=1 "
            "(user is responsible for deploying the model without guardrails). "
            "- `pip install cosmos_guardrail==0.3.2 && pip uninstall opencv-python "
            "&& pip install opencv-python-headless`"
        )
    # Guardrails are only evaluated on rank 0; load them only there to avoid
    # dead model weights occupying GPU memory on every other rank.
    if rank != 0:
        return None
    # The download guardrail checkpoint will bypass CosmosSafetyChecker's checkpoint
    # download. Both will use HF_HOME as the cache directory.
    download_guardrail_checkpoint()
    safety_checker = CosmosSafetyChecker()
    safety_checker.to(device)
    return safety_checker


def guardrail_offload_components(safety_checker: Optional[Any]) -> dict[str, nn.Module]:
    """The text and video guardrail offload components of ``safety_checker``.

    CosmosSafetyChecker is an nn.Module but its GuardrailRunner children are plain
    objects, so expose the real safety nn.Modules (Qwen3Guard, RetinaFaceFilter)
    wrapped in a ModuleList. Runners without nn.Module members expose nothing.
    """
    components: dict[str, nn.Module] = {}
    if safety_checker is None:
        return components
    for component_name, runner in (
        (COSMOS3_TEXT_GUARDRAIL_OFFLOAD_COMPONENT, safety_checker.text_guardrail),
        (COSMOS3_VIDEO_GUARDRAIL_OFFLOAD_COMPONENT, safety_checker.video_guardrail),
    ):
        modules = [m for m in runner.models if isinstance(m, nn.Module)]
        if modules:
            components[component_name] = nn.ModuleList(modules)
    return components


def is_text_blocked(
    texts: Sequence[str],
    safety_checker: Optional[Any],
    *,
    device: torch.device,
    offload_context: Callable[[], ContextManager[Any]],
) -> bool:
    """Run the text guardrail on ``texts`` and broadcast the decision from rank 0.

    Pass ``safety_checker=None`` on every rank but rank 0, and to skip the check. When
    torch.distributed is initialized every rank must call this (it broadcasts).

    Raises:
        Exception: the error of a failed check, re-raised on rank 0 after the broadcast.
        RuntimeError: on the other ranks when the check failed on rank 0.
    """
    decision = torch.full((), _TEXT_ALLOWED, device=device, dtype=torch.int32)
    error: Optional[Exception] = None
    if safety_checker is not None:
        try:
            with offload_context():
                for value in texts:
                    if not safety_checker.check_text_safety(value):
                        logger.warning("Text guardrail blocked prompt")
                        decision.fill_(_TEXT_BLOCKED)
                        break
        except Exception as e:
            # Re-raised below, once every rank has reached the broadcast.
            error = e
            decision.fill_(_TEXT_CHECK_FAILED)

    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.broadcast(decision, src=0)
    if error is not None:
        raise error
    decision_value = int(decision.item())
    if decision_value == _TEXT_CHECK_FAILED:
        raise RuntimeError("The Cosmos3 text guardrail failed on rank 0; see rank 0's error.")
    return decision_value == _TEXT_BLOCKED


def download_guardrail_checkpoint() -> str:
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import GatedRepoError

    kwargs = dict(
        repo_id=GUARDRAIL_HF_REPO,
        revision=GUARDRAIL_REVISION,
        allow_patterns=GUARDRAIL_ALLOW_PATTERNS,
    )
    try:
        snapshot = snapshot_download(local_files_only=True, **kwargs)
    except FileNotFoundError:
        snapshot = None

    if snapshot is None:
        logger.warning(f"Guardrail checkpoint not found, downloading from {GUARDRAIL_HF_REPO}")
        try:
            snapshot = snapshot_download(**kwargs)
        except GatedRepoError as e:
            raise ValueError(
                "Cosmos Guardrail checkpoint not found. "
                "Please ensure "
                "a) you have accepted the terms of use (https://huggingface.co/nvidia/Cosmos-1.0-Guardrail) "
                "b) you have set a valid HF_TOKEN environment variable"
            ) from e

    return snapshot


def check_video_safety(video_tensor: torch.Tensor, safety_checker: Any) -> torch.Tensor | None:
    v = video_tensor.detach().cpu()
    was_batched = v.dim() == 5
    if was_batched:
        v = v[0]
    frames_np = v.numpy()
    frames_np = safety_checker.check_video_safety(frames_np)
    if frames_np is None:
        return None

    result = torch.from_numpy(frames_np)
    if was_batched:
        result = result.unsqueeze(0)
    return result.to(video_tensor.device)


def check_multiview_video_safety(
    video_tensor: torch.Tensor, num_views: int, safety_checker: Any
) -> torch.Tensor | None:
    """Run the video guardrail on every camera's clip of a camera-major video.

    ``video_tensor`` is uint8 ``[1, V * T, H, W, 3]`` with ``V = num_views`` clips of ``T``
    frames in camera order. Each clip is checked on its own, in camera order, stopping at
    the first rejected clip. Each clip is copied to the host for the checker and the checker's
    output is written back over the clip in ``video_tensor``, so ``video_tensor`` is modified
    in place, also when a later clip is rejected.

    Returns:
        ``video_tensor`` holding the processed clips, or ``None`` if any clip is rejected.

    Raises:
        ValueError: if ``video_tensor`` is not a ``[1, V * T, H, W, 3]`` video.
        RuntimeError: if the checker returns frames of another shape or dtype than the clip.
    """
    if (
        video_tensor.dim() != 5
        or video_tensor.shape[0] != 1
        or video_tensor.shape[1] % num_views != 0
    ):
        raise ValueError(
            f"Expected a [1, {num_views} * T, H, W, 3] multiview video, got "
            f"{tuple(video_tensor.shape)}."
        )
    for clip in video_tensor.chunk(num_views, dim=1):
        frames = clip[0]
        checked = safety_checker.check_video_safety(frames.detach().cpu().numpy())
        if checked is None:
            return None
        checked = torch.from_numpy(checked)
        if checked.shape != frames.shape or checked.dtype != frames.dtype:
            raise RuntimeError(
                f"The video guardrail returned {checked.dtype} {tuple(checked.shape)} frames for "
                f"a {frames.dtype} {tuple(frames.shape)} clip."
            )
        frames.copy_(checked)
    return video_tensor

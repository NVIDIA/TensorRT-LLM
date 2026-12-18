# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Praxis-1 policy calls through the public VisualGen API on the released checkpoints."""

import hashlib
import time

import numpy as np
import pytest
import torch

from defs.visual_gen.modeling_v2.praxis.praxis1.praxis1_cases import (
    FIRST_CALL_ROWS,
    LATER_CALL_ROWS,
    MIN_DEVICE_MEMORY_MIB,
    PROMPT,
    RIGS,
    Rig,
    check_chunk,
    check_video,
    observation,
    requires_praxis_gpu,
    visual_gen_args,
)
from tensorrt_llm import VisualGen, VisualGenOutput, VisualGenParams


def _call(
    visual_gen: VisualGen,
    rig: Rig,
    *,
    seed: int,
    return_video: bool = False,
) -> tuple[VisualGenOutput, np.ndarray]:
    """One call on the first synthetic frame, timed."""
    obs = observation(rig, count=1, start=0)
    params = VisualGenParams(seed=seed, extra_params={**obs, "return_video": return_video})
    begin = time.perf_counter()
    output = visual_gen.generate(inputs=PROMPT, params=params)
    print(
        f"seed {seed} call (video: {return_video}): action {list(output.action.shape)} in "
        f"{1e3 * (time.perf_counter() - begin):.0f} ms"
    )
    return output, obs["state"]


@requires_praxis_gpu
@pytest.mark.skip_less_device_memory(MIN_DEVICE_MEMORY_MIB)
@pytest.mark.parametrize("embodiment", ["yam", "droid"])
def test_policy_calls(llm_root: str, embodiment: str) -> None:
    """A call, its same-seed replay with the predicted video, and a call with another seed."""
    rig = RIGS[embodiment]
    begin = time.perf_counter()
    with VisualGen(model=rig.path, args=visual_gen_args(llm_root)) as visual_gen:
        print(f"{embodiment}: loaded and warmed up in {time.perf_counter() - begin:.0f} s")
        spec = visual_gen.action_policy_spec
        assert spec is not None
        assert spec.policy_family == "praxis"
        assert tuple(spec.camera_keys) == rig.camera_keys
        assert spec.state_dim == rig.state_dim
        assert (spec.action_horizon, spec.action_dim) == (LATER_CALL_ROWS, rig.action_dim)
        assert spec.predicted_video
        assert {"images", "state", "return_video"} <= set(visual_gen.extra_param_specs)

        # A call is the first call of an episode of its own: one frame per camera in, a first
        # chunk out.
        first, state = _call(visual_gen, rig, seed=0)
        check_chunk(
            first.action,
            rig=rig,
            rows=FIRST_CALL_ROWS,
            commands=first.extras["commands"],
            state=state,
        )
        assert first.video is None
        digest = hashlib.sha256(first.action.numpy().tobytes()).hexdigest()[:16]
        print(f"{embodiment} seed 0 actions sha256 {digest}")

        # The same seed and observation replay the same actions; asking for the predicted video
        # does not change them.
        replay, _ = _call(visual_gen, rig, seed=0, return_video=True)
        torch.testing.assert_close(replay.action, first.action, rtol=0, atol=0)
        check_video(replay.video, replay.frame_rate, rig=rig, rows=FIRST_CALL_ROWS)

        # Another seed draws other noise.
        other, _ = _call(visual_gen, rig, seed=1)
        change = (other.action - first.action).abs().max().item()
        print(f"{embodiment}: seed 1 moves the first chunk by up to {change:.4f}")
        assert change > 0

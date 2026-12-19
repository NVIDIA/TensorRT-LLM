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
"""CFG and Ulysses parallelism of the joint camera + LiDAR Cosmos3 transformer forward.

A reduced random-weight multiview transformer with the LiDAR stream; each parallel forward is
compared with the single-GPU forward of the same weights on the same rank (the pattern of
test_cosmos3_transformer_parallel.py, whose helpers this file reuses). CFG parallelism is
checked through the multiview pipeline's guidance step on the real CFG process group. No
checkpoint loading.

Run with:
    pytest tests/unittest/_torch/visual_gen/multi_gpu/test_cosmos3_lidar_parallel.py -v -s
"""

import contextlib
import math
import os
from types import SimpleNamespace

os.environ["TLLM_DISABLE_MPI"] = "1"
os.environ["TRTLLM_DISABLE_COSMOS3_GUARDRAILS"] = "1"

import pytest
import torch

from tensorrt_llm._torch.visual_gen.models.cosmos3 import transformer_cosmos3
from tensorrt_llm._torch.visual_gen.models.cosmos3.pipeline_cosmos3_multiview import (
    Cosmos3LidarDenoiseLayout,
    Cosmos3MultiviewPipeline,
    MultiviewTextInputs,
)
from tensorrt_llm._torch.visual_gen.models.cosmos3.transformer_cosmos3 import Cosmos3VFMTransformer

from .test_cosmos3_transformer_parallel import (
    _COSMOS3_MULTIVIEW_CONFIG,
    _MV_CAPTION_LENS,
    _MV_FRAMES_PER_VIEW,
    _MV_VIEW_IDS,
    ATOL,
    RTOL,
    SEED_COND_TEXT,
    SEED_INPUT,
    SEED_UNCOND_TEXT,
    _assert_parity,
    _build_multiview_ref_and_parallel,
    _cfg_text_seed,
    run_test_in_distributed,
)

pytestmark = pytest.mark.cosmos3

# The multiview recipe of the parallel tests with the LiDAR stream declared: a 16 x 32 range
# view -> 1 x 2 latent cells per sweep, one token per cell.
_COSMOS3_JOINT_CONFIG = dict(
    _COSMOS3_MULTIVIEW_CONFIG,
    multiview={
        **_COSMOS3_MULTIVIEW_CONFIG["multiview"],
        "lidar": {
            "fps": 10.0,
            "temporal_compression_factor": 1,
            "latent_channels": 128,
            "spatial_compression": [16, 16],
            "range_projection": {"native_height": 16, "model_width": 32},
        },
        "lidar_latent_patch_size_hw": [1, 1],
    },
)
# 3 cameras x 5 frames x 1 token x (control, target) = 30 camera tokens, then 2 LiDAR items x
# 3 sweeps x 2 tokens = 12: 42 generation tokens, padded to 44 under Ulysses 4.
# Without the controls (camera target and LiDAR target only): 15 + 6 = 21 tokens, padded to 22
# under Ulysses 2. With one control per stream the joint token count is always even.
_LIDAR_SWEEPS = 3
_LIDAR_ITEM = (1, 128, _LIDAR_SWEEPS, 1, 2)
_NUM_GEN_TOKENS = 42
_NUM_GEN_TOKENS_WITHOUT_CONTROLS = 21
SEED_LIDAR = 789
SEED_STATE = 321
_GUIDANCE = 3.0
# Optional file the rank-0 ``[joint ...]`` comparison lines are appended to.
_REPORT_ENV = "COSMOS3_LIDAR_PARALLEL_REPORT"
# Ulysses sizes gated bitwise against the single-GPU forward; the other sizes are checked to a
# tolerance.
_BITWISE_ULYSSES_SIZES = (2,)


@pytest.fixture(autouse=True, scope="module")
def _cleanup_mpi_env():
    yield
    os.environ.pop("TLLM_DISABLE_MPI", None)


def _caption_inputs(device: torch.device, text_seed: int) -> MultiviewTextInputs:
    """One caption row per camera, ``_MV_CAPTION_LENS`` real tokens each."""
    torch.manual_seed(text_seed)
    text_ids = torch.randint(1, 64, (3, max(_MV_CAPTION_LENS)), device=device)
    text_mask = torch.zeros_like(text_ids)
    for row, length in enumerate(_MV_CAPTION_LENS):
        text_mask[row, :length] = 1
    return MultiviewTextInputs(text_ids, text_mask, _MV_CAPTION_LENS)


def _noisy_frame_mask(device: torch.device) -> torch.Tensor:
    """image2video: the first latent frame of every camera is clean."""
    frames = 3 * _MV_FRAMES_PER_VIEW
    mask = torch.ones(1, 1, frames, 1, 1, device=device, dtype=torch.bfloat16)
    mask[:, :, [0, _MV_FRAMES_PER_VIEW, 2 * _MV_FRAMES_PER_VIEW]] = 0
    return mask


def _joint_forward(
    model: Cosmos3VFMTransformer,
    device: torch.device,
    text_seed: int,
    *,
    with_controls: bool = True,
):
    """Three-camera image2video transfer forward with the LiDAR control and target.

    Without ``with_controls`` the camera and the LiDAR stream carry their target only (an odd
    joint token count). Returns the camera velocity ``[1, 48, 3 * T, 2, 2]`` and the LiDAR
    target velocity.
    """
    frames = 3 * _MV_FRAMES_PER_VIEW
    torch.manual_seed(SEED_INPUT)
    hs = torch.randn(1, 48, frames, 2, 2, device=device, dtype=torch.bfloat16)
    control = torch.randn_like(hs)
    torch.manual_seed(SEED_LIDAR)
    lidar = torch.randn(2, *_LIDAR_ITEM, device=device, dtype=torch.bfloat16)
    if not with_controls:
        lidar = lidar[1:]
    text_ids, text_mask, _ = _caption_inputs(device, text_seed)
    raw_timestep = torch.tensor([993.0], device=device)
    model.reset_cache()
    with torch.inference_mode():
        out = model(
            hidden_states=hs,
            timestep=raw_timestep / 1000,
            raw_timestep=raw_timestep,
            text_ids=text_ids,
            text_mask=text_mask,
            video_shape=(frames, 2, 2),
            fps=30.0,
            noisy_frame_mask=_noisy_frame_mask(device),
            control_latents=[control] if with_controls else None,
            view_ids=torch.tensor(_MV_VIEW_IDS, device=device),
            lidar_latents=lidar,
            lidar_num_condition_sweeps=1,
        )
    plan = model.cached_multiview_plan
    assert plan is not None and plan.lidar is not None, "the joint plan did not run"
    expected_tokens = _NUM_GEN_TOKENS if with_controls else _NUM_GEN_TOKENS_WITHOUT_CONTROLS
    assert plan.num_gen_tokens == expected_tokens
    assert out.lidar is not None and tuple(out.lidar.shape) == _LIDAR_ITEM
    return out.video, out.lidar


def _diff_line(label, name, actual, expected):
    diff = (actual.float() - expected.float()).abs()
    return (
        f"[joint {label}] {name} max_abs_diff={diff.max().item():.6e} "
        f"mean_abs_diff={diff.mean().item():.6e} bitwise={torch.equal(actual, expected)}"
    )


def _report(rank, label, names, parallel, reference):
    """Print one ``[joint ...]`` line per stream on rank 0.

    When ``COSMOS3_LIDAR_PARALLEL_REPORT`` names a file, the lines are also appended to it, so
    the comparison is recorded even when a pooled worker's stdout is not captured.
    """
    if rank != 0:
        return
    lines = [
        _diff_line(label, name, actual, expected)
        for name, actual, expected in zip(names, parallel, reference, strict=True)
    ]
    for line in lines:
        print(line, flush=True)
    report_path = os.environ.get(_REPORT_ENV)
    if report_path:
        with open(report_path, "a") as report_file:
            report_file.writelines(f"{line}\n" for line in lines)


def _assert_stream_parity(rank, label, parallel, reference):
    for name, actual, expected in zip(("video", "lidar"), parallel, reference, strict=True):
        _assert_parity(
            actual,
            expected,
            msg=f"Rank {rank}: joint {label} {name} velocity differs from single-GPU: "
            f"{_diff_line(label, name, actual, expected)}",
        )


def _assert_bitwise(rank, label, names, parallel, reference):
    # Bitwise holds for these test shapes on the attention kernel used. A mismatch means either
    # a sharding defect or a head-count-dependent kernel rounding (rank-local heads can round
    # differently for some group shapes); investigate it, do not loosen this to a tolerance.
    for name, actual, expected in zip(names, parallel, reference, strict=True):
        assert actual.shape == expected.shape, (
            f"Rank {rank}: joint {label} {name}: shape {actual.shape} vs {expected.shape}"
        )
        assert torch.equal(actual, expected), (
            f"Rank {rank}: joint {label} {name} velocity is not bitwise equal to single-GPU: "
            f"{_diff_line(label, name, actual, expected)}"
        )


def _logic_joint_ulysses_vs_single_gpu(rank, world_size):
    ref_model, parallel_model, device = _build_multiview_ref_and_parallel(
        ulysses_size=world_size, pretrained_dict=_COSMOS3_JOINT_CONFIG
    )
    assert parallel_model.sharder.is_active
    reference = _joint_forward(ref_model, device, SEED_COND_TEXT)
    parallel = _joint_forward(parallel_model, device, SEED_COND_TEXT)

    # Negative control: the caption K/V head block of the next rank must break parity of each
    # stream, so the tolerance can tell a wrong rank -> caption head wiring from bf16 noise in
    # the LiDAR velocity as well as in the camera velocity.
    local_heads = transformer_cosmos3.multiview_attention_local_heads

    def next_rank_heads(*args, rank, world_size, **kwargs):
        return local_heads(*args, rank=(rank + 1) % world_size, world_size=world_size, **kwargs)

    transformer_cosmos3.multiview_attention_local_heads = next_rank_heads
    try:
        wrong = _joint_forward(parallel_model, device, SEED_COND_TEXT)
    finally:
        transformer_cosmos3.multiview_attention_local_heads = local_heads

    _report(rank, f"ulysses={world_size}", ("video", "lidar"), parallel, reference)
    _report(rank, f"ulysses={world_size} wrong caption heads", ("video", "lidar"), wrong, reference)
    if world_size in _BITWISE_ULYSSES_SIZES:
        _assert_bitwise(rank, f"Ulysses-{world_size}", ("video", "lidar"), parallel, reference)
    else:
        _assert_stream_parity(rank, f"Ulysses-{world_size}", parallel, reference)
    for name, actual, expected in zip(("video", "lidar"), wrong, reference, strict=True):
        assert not torch.allclose(actual.float(), expected.float(), rtol=RTOL, atol=ATOL), (
            f"Rank {rank}: the parity tolerance does not detect a wrong caption head slice in "
            f"the {name} velocity"
        )


def _logic_joint_ulysses_padded_vs_single_gpu(rank, world_size):
    # 21 joint tokens: the sharder pads the stream, and the last rank's padding rows go through
    # the layers and the all-to-alls but never enter the attention.
    ref_model, parallel_model, device = _build_multiview_ref_and_parallel(
        ulysses_size=world_size, pretrained_dict=_COSMOS3_JOINT_CONFIG
    )
    assert parallel_model.sharder.is_active
    assert _NUM_GEN_TOKENS_WITHOUT_CONTROLS % world_size != 0
    reference = _joint_forward(ref_model, device, SEED_COND_TEXT, with_controls=False)
    parallel = _joint_forward(parallel_model, device, SEED_COND_TEXT, with_controls=False)
    _report(rank, f"ulysses={world_size} padded", ("video", "lidar"), parallel, reference)
    assert world_size in _BITWISE_ULYSSES_SIZES
    _assert_bitwise(rank, f"padded Ulysses-{world_size}", ("video", "lidar"), parallel, reference)


class _NullOffloader:
    def context_if_requested(self, name):
        return contextlib.nullcontext()


def _joint_pipeline(transformer: Cosmos3VFMTransformer, mapping) -> Cosmos3MultiviewPipeline:
    """The multiview pipeline's guidance step on ``transformer`` (no checkpoint, no VAE).

    ``guided_velocity`` and ``branch_velocity`` read ``pipeline_config`` (``torch_dtype``,
    ``visual_gen_mapping``), ``offloader``, ``transformer`` and ``num_train_timesteps``.
    """
    pipeline = object.__new__(Cosmos3MultiviewPipeline)
    # __new__ skips __init__; the module state is needed to register the transformer.
    torch.nn.Module.__init__(pipeline)
    pipeline.pipeline_config = SimpleNamespace(
        torch_dtype=torch.bfloat16, visual_gen_mapping=mapping
    )
    pipeline.offloader = _NullOffloader()
    pipeline.transformer = transformer
    pipeline.num_train_timesteps = 1000
    return pipeline


def _joint_guided_velocity(pipeline: Cosmos3MultiviewPipeline, device: torch.device):
    """Guided velocity of one step over the flat joint state ``[control | target | LiDAR]``."""
    item_shape = (1, 48, 3 * _MV_FRAMES_PER_VIEW, 2, 2)
    torch.manual_seed(SEED_STATE)
    state = torch.randn(2 * math.prod(item_shape) + 2 * math.prod(_LIDAR_ITEM), device=device)
    noisy_sweeps = torch.ones(1, 1, _LIDAR_SWEEPS, 1, 1, device=device, dtype=torch.bfloat16)
    noisy_sweeps[:, :, :1] = 0
    mask = _noisy_frame_mask(device)
    branches = [
        ("cond", _caption_inputs(device, SEED_COND_TEXT)),
        ("uncond", _caption_inputs(device, SEED_UNCOND_TEXT)),
    ]
    with torch.inference_mode():
        return pipeline.guided_velocity(
            state,
            torch.tensor([[993.0]], device=device),
            branches,
            guidance=_GUIDANCE,
            step_index=0,
            item_shape=item_shape,
            has_control=True,
            noisy_frame_mask=mask,
            view_ids=torch.tensor(_MV_VIEW_IDS, device=device),
            fps=30.0,
            host_view_ids=_MV_VIEW_IDS,
            host_noisy_frames=tuple(bool(x) for x in mask.flatten().tolist()),
            lidar=Cosmos3LidarDenoiseLayout(
                item_shape=_LIDAR_ITEM,
                num_items=2,
                num_condition_sweeps=1,
                noisy_sweeps=noisy_sweeps,
            ),
        )


def _cfg_parallel_guided_velocity(rank, ref_model, parallel_model, device):
    """1-GPU and CFG-parallel guided velocity of the same step; checks the rank's branch.

    The reference runs both caption branches on one GPU and combines them; the parallel
    pipeline runs only the branch of its CFG rank on the real mapping and all-gathers the
    branch velocities over the real CFG group before the same combine.
    """
    mapping = parallel_model.model_config.visual_gen_mapping
    assert mapping.cfg_size == 2
    reference = _joint_guided_velocity(_joint_pipeline(ref_model, None), device)
    calls = []

    def record_caption(_module, _args, kwargs):
        calls.append(kwargs["text_ids"].clone())

    handle = parallel_model.register_forward_pre_hook(record_caption, with_kwargs=True)
    try:
        parallel = _joint_guided_velocity(_joint_pipeline(parallel_model, mapping), device)
    finally:
        handle.remove()
    own_seed = SEED_COND_TEXT if mapping.is_cfg_conditional else SEED_UNCOND_TEXT
    # One transformer call per rank and step, on the caption of the rank's branch.
    assert len(calls) == 1, f"Rank {rank}: {len(calls)} transformer calls, expected 1"
    assert torch.equal(calls[0], _caption_inputs(device, own_seed).text_ids), (
        f"Rank {rank}: the CFG rank ran the wrong caption branch"
    )
    # Each rank gathers both branches: the combined velocity is the same on every rank.
    assert parallel.shape == reference.shape
    return parallel, reference


def _logic_joint_cfg_vs_single_gpu(rank, world_size):
    # CFG only: each rank runs its caption branch on the full sequence with the kernels of one
    # GPU, so the gathered combine is bitwise the single-GPU combine.
    ref_model, parallel_model, device = _build_multiview_ref_and_parallel(
        cfg_size=world_size, pretrained_dict=_COSMOS3_JOINT_CONFIG
    )
    assert not parallel_model.sharder.is_active
    parallel, reference = _cfg_parallel_guided_velocity(rank, ref_model, parallel_model, device)
    _report(rank, f"cfg={world_size} guided", ("joint state",), (parallel,), (reference,))
    assert torch.equal(parallel, reference), (
        f"Rank {rank}: joint CFG-parallel guided velocity is not bitwise equal to single-GPU"
    )


def _logic_joint_cfg_ulysses_vs_single_gpu(rank, world_size):
    cfg_size = 2
    ulysses_size = world_size // cfg_size
    ref_model, parallel_model, device = _build_multiview_ref_and_parallel(
        cfg_size=cfg_size, ulysses_size=ulysses_size, pretrained_dict=_COSMOS3_JOINT_CONFIG
    )
    label = f"cfg={cfg_size},ulysses={ulysses_size}"
    text_seed = _cfg_text_seed(rank, tp_size=1, ulysses_size=ulysses_size, cfg_size=cfg_size)
    reference = _joint_forward(ref_model, device, text_seed)
    parallel = _joint_forward(parallel_model, device, text_seed)
    _report(rank, label, ("video", "lidar"), parallel, reference)
    assert ulysses_size in _BITWISE_ULYSSES_SIZES
    _assert_bitwise(rank, "CFG+Ulysses", ("video", "lidar"), parallel, reference)
    guided, guided_reference = _cfg_parallel_guided_velocity(
        rank, ref_model, parallel_model, device
    )
    _report(rank, f"{label} guided", ("joint state",), (guided,), (guided_reference,))
    _assert_bitwise(rank, "CFG+Ulysses guided", ("joint state",), (guided,), (guided_reference,))


@pytest.mark.gpu2
class TestCosmos3JointParallel:
    """Joint camera + LiDAR forward under CFG / Ulysses vs single GPU (synthetic weights)."""

    def test_joint_ulysses2_vs_single_gpu(self):
        """42 joint tokens over 2 ranks; LiDAR tokens are part of the sharded stream."""
        run_test_in_distributed(world_size=2, test_fn=_logic_joint_ulysses_vs_single_gpu)

    def test_joint_ulysses2_padded_vs_single_gpu(self):
        """21 joint tokens padded to 22 over 2 ranks."""
        run_test_in_distributed(world_size=2, test_fn=_logic_joint_ulysses_padded_vs_single_gpu)

    @pytest.mark.gpu4
    def test_joint_ulysses4_vs_single_gpu(self):
        """42 joint tokens padded to 44 over 4 ranks: the padding rows are never keys."""
        run_test_in_distributed(world_size=4, test_fn=_logic_joint_ulysses_vs_single_gpu)

    def test_joint_cfg2_vs_single_gpu(self):
        run_test_in_distributed(world_size=2, test_fn=_logic_joint_cfg_vs_single_gpu)

    @pytest.mark.gpu4
    def test_joint_cfg2_ulysses2_vs_single_gpu(self):
        run_test_in_distributed(world_size=4, test_fn=_logic_joint_cfg_ulysses_vs_single_gpu)

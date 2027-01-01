# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Multimodal declarations, grouped tower check, and `vision_rope_2d_packed_qk` reference test."""

from __future__ import annotations

import zlib
from typing import List, Sequence, Tuple
from unittest.mock import MagicMock

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.qwen4_exp import _vision
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.qwen3_8_flash_next_fp8__sm_10x__default import (  # noqa: E501
    modeling as M,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.qwen3_8_flash_next_fp8__sm_10x__default import (  # noqa: E501
    vision as V,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.qwen3_8_flash_next_fp8__sm_10x__default.ops.attention.vision_rope_2d_packed_qk import (  # noqa: E501
    HEAD_DIM,
    NUM_HEADS,
    vision_rope_2d_packed_qk,
)
from tensorrt_llm.llmapi.llm_args import MultimodalEncoderCudaGraphConfig

__extra_import_path__ = ["../../..", ".."]
from _multimodal import (  # noqa: E402
    check_declarations,
    check_grouped_tower,
    one_block_tower,
    requires_blackwell,
)
from _validating import certifying  # noqa: E402,F401 — path above; fixture by name

MERGE = 2
THETA = 10000.0
_needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")


@pytest.mark.cpu_only
def test_the_class_declares_what_the_shared_base_needs() -> None:
    check_declarations(
        M.Qwen38FlashNextFp8Sm10xDefaultForConditionalGenerationV2,
        M.ModelingV2Qwen38FlashNextFp8Sm10xDefault,
        M.Qwen4ExpDefaultModelingV2,
        V.VisionTower,
    )


@requires_blackwell
def test_qwen4_exp_grouped_tower_matches_independent_items(monkeypatch: pytest.MonkeyPatch) -> None:
    check_grouped_tower(V, monkeypatch)


@pytest.mark.cpu_only
def test_vision_graph_hit_uses_frame_lengths() -> None:
    tower = _vision.VisionInputs()
    runner = tower._blocks_graph_runner = MagicMock()
    x, cos, sin, result = torch.arange(4).unbind()
    runner.maybe_run.return_value = {"x": result}
    assert tower._run_blocks(x, [16, 32], cos, sin) is result
    runner.maybe_run.assert_called_once_with(
        seq_lengths=[16, 32], inputs={"x": x, "cos": cos, "sin": sin}
    )


@requires_blackwell
@torch.inference_mode()
def test_flash_next_fp8_vision_cuda_graph_replay_matches_eager(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tower = one_block_tower(V)
    # Unit gains keep errors in frame boundaries visible after the merger.
    for norm in ("l0_vis_n1", "l0_vis_n2", "vis_m_n"):
        tower.w[f"{norm}_w"].fill_(1)
        tower.w[f"{norm}_b"].zero_()
    two_frames = torch.tensor([[1, 4, 4], [1, 4, 8]])
    three_frames = torch.tensor([[3, 4, 4]])
    grids = [two_frames, three_frames, two_frames, two_frames.flip(0)]
    pixels = torch.randn(48, tower.pixel_width, dtype=tower.dtype, device="cuda")
    expected = [tower(pixels, grid) for grid in grids]
    monkeypatch.setattr(_vision, "VISION_CALL_MAX_PATCHES", 65)
    with pytest.raises(ValueError, match="at most 64 real patches"):
        tower.enable_blocks_cuda_graph(MultimodalEncoderCudaGraphConfig(buckets=[(65, 2)]))
    tower.enable_blocks_cuda_graph(
        MultimodalEncoderCudaGraphConfig(max_batch_size=2), max_num_tokens=128
    )
    try:
        eager = MagicMock(wraps=tower._run_blocks_eager)
        monkeypatch.setattr(tower, "_run_blocks_eager", eager)
        for grid, reference, calls in zip(grids, expected, (0, 1, 1, 1), strict=True):
            actual = tower(pixels, grid)
            assert eager.call_count == calls
            torch.testing.assert_close(actual, reference, rtol=5e-2, atol=5e-2)
        captured = tower._blocks_graph_runner._captured[(65, 3)]
        assert captured.metadata.lengths.tolist() == [32, 16, 17]
    finally:
        tower.clear_blocks_cuda_graph()


def _mismatch(got: torch.Tensor, want: torch.Tensor) -> Tuple[int, float]:
    differing = (got.reshape(-1).view(torch.int16) != want.reshape(-1).view(torch.int16)).sum()
    return int(differing.item()), (got.float() - want.float()).abs().max().item()


def _num_tokens(grid) -> int:
    return sum(t * h * w for t, h, w in grid)


def _spatial_merge_positions(grid: Sequence[Sequence[int]], merge: int) -> List[Tuple[int, int]]:
    positions: List[Tuple[int, int]] = []
    for frames, height, width in grid:
        frame = [
            (block_row * merge + r, block_col * merge + c)
            for block_row in range(height // merge)
            for block_col in range(width // merge)
            for r in range(merge)
            for c in range(merge)
        ]
        positions.extend(frame * frames)
    return positions


def _angle_table(grid_thw: torch.Tensor, merge: int, theta: float, head_dim: int, device="cuda"):
    rope_dim = head_dim // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, rope_dim, 2, dtype=torch.float64) / rope_dim))
    pos = torch.tensor(_spatial_merge_positions(grid_thw.tolist(), merge), dtype=torch.float64)
    angles = (pos[:, :, None] * inv_freq).flatten(1).to(device=device, dtype=torch.float32)
    return angles.cos().contiguous(), angles.sin().contiguous()


def _whole_op_reference(q, k, grid_thw, spatial_merge_size, theta=THETA):
    rope_dim = q.shape[-1] // 2
    axis_dim = rope_dim // 2
    positions = _spatial_merge_positions(grid_thw.tolist(), spatial_merge_size)
    inverse = torch.tensor(
        [theta ** (-(2.0 * j) / rope_dim) for j in range(axis_dim)], dtype=torch.float64
    )
    pos = torch.tensor(positions, dtype=torch.float64).reshape(-1, 2)
    angles = (pos[:, :, None] * inverse).flatten(1).to(device=q.device, dtype=torch.float32)
    rotor = torch.polar(torch.ones_like(angles), angles).unsqueeze(-2)

    def rotate(x: torch.Tensor) -> torch.Tensor:
        fp32 = x.float()
        rotated = torch.complex(fp32[..., :rope_dim], fp32[..., rope_dim:]) * rotor
        return torch.cat((rotated.real, rotated.imag), dim=-1).to(x.dtype)

    return rotate(q), rotate(k)


def _packed_qkv(tokens: int, dtype: torch.dtype, seed: int) -> torch.Tensor:
    g = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randn(tokens, 3 * NUM_HEADS, HEAD_DIM, generator=g, device="cuda").to(dtype)


def _qk(qkv: torch.Tensor) -> torch.Tensor:
    qk = qkv[:, : 2 * NUM_HEADS]
    assert qk.stride() == (3 * NUM_HEADS * HEAD_DIM, HEAD_DIM, 1) and not qk.is_contiguous()
    return qk


@_needs_gpu
@pytest.mark.parametrize("cell", vision_rope_2d_packed_qk.CELLS, ids=lambda cell: cell.why)
def test_certified_cells(cell, certifying) -> None:  # noqa: F811 — fixture by name
    """Every certified cell of the tower's rotary entry against its reference."""
    certifying(vision_rope_2d_packed_qk)
    spec = cell.spec
    grid_thw = torch.tensor([list(row) for row in spec["grid"]], dtype=spec["grid_dtype"])
    tokens = _num_tokens(spec["grid"])
    qkv = _packed_qkv(tokens, spec["dtype"], seed=zlib.crc32(cell.why.encode()) % 2**31)
    before = qkv.clone()
    cos, sin = _angle_table(grid_thw, MERGE, THETA, HEAD_DIM)
    qk = _qk(qkv)

    want = vision_rope_2d_packed_qk.reference(qk, cos, sin)
    assert torch.equal(qkv, before), "reference must not mutate its input"
    out = vision_rope_2d_packed_qk(qk, cos, sin)
    torch.cuda.synchronize()

    assert out is qk, "the op returns the view it rotated"
    assert torch.equal(qkv[:, 2 * NUM_HEADS :], before[:, 2 * NUM_HEADS :]), "v was written"
    assert not torch.equal(qk, before[:, : 2 * NUM_HEADS]), "q|k was not rotated"

    differing, max_dev = _mismatch(qk, want)
    assert differing == 0, f"{differing} elements differ from reference (max {max_dev:.3e})"

    q_whole, k_whole = _whole_op_reference(
        before[:, :NUM_HEADS], before[:, NUM_HEADS : 2 * NUM_HEADS], grid_thw, MERGE, THETA
    )
    for name, got, ref in (
        ("q", qkv[:, :NUM_HEADS], q_whole),
        ("k", qkv[:, NUM_HEADS : 2 * NUM_HEADS], k_whole),
    ):
        differing, max_dev = _mismatch(got, ref)
        assert differing == 0, (
            f"{name}: {differing} elements differ from the whole op (max {max_dev:.3e})"
        )

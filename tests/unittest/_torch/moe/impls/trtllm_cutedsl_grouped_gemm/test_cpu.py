# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CuTe DSL FC1 gate/up interleaving and FC2 tile selection.

The FC1 tests compare the Rubin gate16 layout with MegaMoE packing and the kernel reference.
The FC2 tests check the N tile size override, its caching and invalid values.
"""

from collections.abc import Generator
from types import SimpleNamespace

import pytest
import torch
from _torch.moe.impls.trtllm_cutedsl_grouped_gemm._fc1 import (
    FC1_ROWS,
    HIDDEN,
    INTERMEDIATE,
    SF_VEC,
    _raw_fc1,
)

import tensorrt_llm._torch.custom_ops.cute_dsl_custom_ops as cute_dsl_custom_ops
from tensorrt_llm._torch.autotuner import OptimizationProfile
from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE
from tensorrt_llm._torch.moe.fused_moe.quantization import (
    interleave_gate_and_linear,
    interleave_linear_and_gate,
)

pytestmark = pytest.mark.cpu_only


def test_gate16_helper_matches_megamoe_inline_packing():
    raw = _raw_fc1(num_experts=3)
    ours = interleave_gate_and_linear(raw, group_size=16, dim=1)

    # The MegaMoE weight method packs the same layout inline
    # (NVFP4MegaMoECuteDslMethod._build_mega_format_buffers): gate and up are
    # split into 16-row atoms and stacked gate-first.
    num_slots = raw.shape[0]
    n_pairs = INTERMEDIATE // 16
    up_part = raw[:, :INTERMEDIATE, :]
    gate_part = raw[:, INTERMEDIATE:, :]
    gate_p = gate_part.reshape(num_slots, n_pairs, 16, -1)
    up_p = up_part.reshape(num_slots, n_pairs, 16, -1)
    theirs = torch.stack([gate_p, up_p], dim=2).reshape(num_slots, FC1_ROWS, -1)

    assert torch.equal(ours, theirs)


def test_gate16_helper_matches_kernel_reference_permutation():
    # The kernel author's host packer starts from the older [up64, gate64]
    # interleave and reorders every 128-row block through the index map
    # (N/128, [up, gate], 4, 16) -> flip(up/gate) -> transpose(groups, up/gate).
    raw = _raw_fc1()[0]
    assert FC1_ROWS % 128 == 0
    canonical = interleave_linear_and_gate(raw, group_size=64, dim=0)
    canonical_n = (
        torch.arange(FC1_ROWS)
        .reshape(FC1_ROWS // 128, 2, 4, 16)
        .flip(1)
        .transpose(1, 2)
        .reshape(FC1_ROWS)
    )
    expected = canonical.index_select(0, canonical_n)

    assert torch.equal(interleave_gate_and_linear(raw, group_size=16, dim=0), expected)


def test_gate16_helper_is_one_row_permutation_for_weights_and_scales():
    perm = interleave_gate_and_linear(
        torch.arange(FC1_ROWS).view(FC1_ROWS, 1), group_size=16, dim=0
    )
    perm = perm.view(FC1_ROWS)
    assert torch.equal(perm.sort().values, torch.arange(FC1_ROWS))
    # First 32 rows: gate rows 0..15 (offset INTERMEDIATE) then up rows 0..15.
    assert perm[:16].tolist() == list(range(INTERMEDIATE, INTERMEDIATE + 16))
    assert perm[16:32].tolist() == list(range(0, 16))

    weights = _raw_fc1()[0]
    scales = torch.randint(0, 256, (FC1_ROWS, HIDDEN // SF_VEC), dtype=torch.uint8)
    assert torch.equal(interleave_gate_and_linear(weights, group_size=16, dim=0), weights[perm])
    assert torch.equal(interleave_gate_and_linear(scales, group_size=16, dim=0), scales[perm])


def test_gate16_helper_dim_argument_is_per_expert():
    raw = _raw_fc1(num_experts=2)
    batched = interleave_gate_and_linear(raw, group_size=16, dim=1)
    per_expert = torch.stack(
        [interleave_gate_and_linear(raw[e], group_size=16, dim=0) for e in range(raw.shape[0])]
    )
    assert torch.equal(batched, per_expert)


if IS_CUTLASS_DSL_AVAILABLE:
    from tensorrt_llm._torch.custom_ops.cute_dsl_custom_ops import (
        Sm100BlockScaledContiguousGroupedGemmFinalizeFusionRunner,
    )


_CUTEDSL_FC2_N_TILE_SIZE_ENV = "TRTLLM_CUTEDSL_FC2_N_TILE_SIZE"


@pytest.fixture
def _clear_fc2_n_tile_size_override_cache() -> Generator[None, None, None]:
    cute_dsl_custom_ops._get_cutedsl_fc2_n_tile_size_override.cache_clear()
    yield
    cute_dsl_custom_ops._get_cutedsl_fc2_n_tile_size_override.cache_clear()


def _make_runner(
    monkeypatch: pytest.MonkeyPatch,
) -> "Sm100BlockScaledContiguousGroupedGemmFinalizeFusionRunner":
    monkeypatch.setattr(cute_dsl_custom_ops, "get_sm_version", lambda: 100)
    monkeypatch.setattr(
        Sm100BlockScaledContiguousGroupedGemmFinalizeFusionRunner,
        "kernel_class",
        SimpleNamespace(can_implement=lambda **kwargs: True),
    )
    return Sm100BlockScaledContiguousGroupedGemmFinalizeFusionRunner(
        num_experts=256,
        top_k=8,
        num_local_experts=8,
        local_expert_offset=0,
        tile_size=128,
        output_dtype=torch.bfloat16,
    )


@pytest.mark.usefixtures("_clear_fc2_n_tile_size_override_cache")
@pytest.mark.skipif(not IS_CUTLASS_DSL_AVAILABLE, reason="Requires CUTLASS DSL")
@pytest.mark.parametrize(
    ("env_value", "expected_tactics"),
    [
        (
            None,
            [
                ((128, 128), (1, 1), False),
                ((128, 128), (1, 2), False),
                ((128, 256), (1, 1), False),
            ],
        ),
        (
            "0",
            [
                ((128, 128), (1, 1), False),
                ((128, 128), (1, 2), False),
                ((128, 256), (1, 1), False),
            ],
        ),
        (
            "128",
            [
                ((128, 128), (1, 1), False),
                ((128, 128), (1, 2), False),
            ],
        ),
        ("256", [((128, 256), (1, 1), False)]),
    ],
)
def test_fc2_n_tile_size_override(
    monkeypatch: pytest.MonkeyPatch,
    env_value: str | None,
    expected_tactics: list[tuple[tuple[int, int], tuple[int, int], bool]],
) -> None:
    if env_value is None:
        monkeypatch.delenv(_CUTEDSL_FC2_N_TILE_SIZE_ENV, raising=False)
    else:
        monkeypatch.setenv(_CUTEDSL_FC2_N_TILE_SIZE_ENV, env_value)

    runner = _make_runner(monkeypatch)
    inputs = [torch.empty(256, 64), torch.empty(8, 256)]

    tactics = runner.get_valid_tactics(inputs, OptimizationProfile())

    assert tactics == expected_tactics
    expected_override = None if env_value in (None, "0") else int(env_value)
    assert runner._get_default_tactic()[0][1] == (expected_override or 128)
    if expected_override is None:
        assert "fc2_n_tile_size_override" not in runner.unique_id()
    else:
        assert runner.unique_id()[-2:] == (
            "fc2_n_tile_size_override",
            expected_override,
        )


@pytest.mark.usefixtures("_clear_fc2_n_tile_size_override_cache")
@pytest.mark.skipif(not IS_CUTLASS_DSL_AVAILABLE, reason="Requires CUTLASS DSL")
def test_fc2_n_tile_size_override_is_cached(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(_CUTEDSL_FC2_N_TILE_SIZE_ENV, "128")
    assert cute_dsl_custom_ops._get_cutedsl_fc2_n_tile_size_override() == 128

    monkeypatch.setenv(_CUTEDSL_FC2_N_TILE_SIZE_ENV, "256")
    assert cute_dsl_custom_ops._get_cutedsl_fc2_n_tile_size_override() == 128


@pytest.mark.usefixtures("_clear_fc2_n_tile_size_override_cache")
@pytest.mark.skipif(not IS_CUTLASS_DSL_AVAILABLE, reason="Requires CUTLASS DSL")
@pytest.mark.parametrize("env_value", ["", "64", "128,256", " 128", "invalid"])
def test_fc2_n_tile_size_override_rejects_invalid_values(
    monkeypatch: pytest.MonkeyPatch,
    env_value: str,
) -> None:
    monkeypatch.setenv(_CUTEDSL_FC2_N_TILE_SIZE_ENV, env_value)

    with pytest.raises(ValueError, match=f"{_CUTEDSL_FC2_N_TILE_SIZE_ENV} must be 0"):
        _make_runner(monkeypatch)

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
"""CPU checks of the SM107 fused shared expert's key mapping, refusals and sizing.

Execute the MegaMoE op's host definitions with CUDA imports replaced by metadata
stubs: the SM107 kernels get the upstream MXFP8 shared-expert keys, SM100/SM103 keep
TensorRT-LLM's in-kernel join keys, the combinations the SM107 kernel cannot run
are refused before any kernel is built, and the kernel-properties query sizes the
fused kernels.
"""

from __future__ import annotations

import types
from types import SimpleNamespace

import pytest
from _torch.moe.megamoe_host_defs import SM107_CLUSTER_OCCUPANCY, load_megamoe_host_definitions

pytestmark = pytest.mark.cpu_only

_HIDDEN = 7168
_INTERMEDIATE = 3072
# Stub tmp-buffer bytes: the shared expert's FC1 output adds its own (the real kernels place it there).
_TMP_BYTES = 1 << 20
_SHARED_TMP_BYTES = 1 << 16


class _KernelMetadata:
    def __init__(self, problem: dict, implementation: dict) -> None:
        self.problem = problem
        self.implementation = implementation

    @classmethod
    def problem_desc_require(cls) -> dict:
        return {}

    def get_workspace_sizes(self) -> tuple[int, int]:
        return 384, 6 * 128


class _GenphaseMetadata(_KernelMetadata):
    @property
    def token_comm(self) -> SimpleNamespace:
        # Compact rows, as the backend stages them; the construction check compares these.
        hidden = int(self.problem["hidden_size"])
        return SimpleNamespace(
            plain_activation_row_elements=hidden,
            plain_activation_sf_row_elements=-(-hidden // 64) * 4,
        )


class _GenericMetadata(_KernelMetadata):
    def get_tmp_buffer_bytes(self) -> int:
        return _TMP_BYTES + (_SHARED_TMP_BYTES if self.problem.get("shared_expert") else 0)


@pytest.fixture
def op(monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    """Load host definitions without importing TRT-LLM or any CUDA package."""
    for name in (
        "MEGAMOE_SHARED_WORK_ID_MODE",
        "MEGAMOE_SHARED_L2_POSITION",
        "MEGAMOE_SHARED_FC1_SWIZZLE",
    ):
        monkeypatch.delenv(name, raising=False)
    return load_megamoe_host_definitions(
        monkeypatch,
        "_megamoe_sm107_shared_cpu",
        generic_kernel=_GenericMetadata,
        genphase_kernel=_GenphaseMetadata,
        max_active_clusters=lambda size, *args: SM107_CLUSTER_OCCUPANCY[size],
    )


def _problem(**overrides: object) -> dict:
    values = dict(
        world_size=4,
        num_topk=6,
        num_experts_per_rank=96,
        hidden_size=_HIDDEN,
        intermediate_size_per_partition=_INTERMEDIATE,
        expand_intermediate_size_per_partition=2 * _INTERMEDIATE,
        max_tokens_per_rank=128,
        gate_up_clamp=10.0,
    )
    values.update(overrides)
    return values


def _runner(op: types.ModuleType, **overrides: object):
    values = dict(
        _problem(),
        local_rank=0,
        output_dtype="torch.bfloat16",
        shared_intermediate_size=_INTERMEDIATE,
        shared_gate_up_clamp=10.0,
        reduce_shared_output=True,
    )
    values.update(overrides)
    return op.Sm100MegaMoENvfp4Runner(**values)


def _gen_tactic(op: types.ModuleType) -> tuple:
    return op._unpack_tactic(op._SM107_GENPHASE_TACTICS[128])


# The generic kernel's default tactic shape: preferred and fallback clusters with atomic work ids.
_MIXED_ATOMIC_TACTIC = (
    [256, 256, 256], [4, 1, 1], [2, 1, 1], ("phase_interleave", None), "atomic_counter",
    "standalone_warps", True, 1, 1, (1, 1), "expert", True, 1,
)  # fmt: skip


def test_sm107_gen_kernel_gets_the_upstream_shared_keys(op: types.ModuleType) -> None:
    kernel = _runner(op)._build_kernel_once(_gen_tactic(op))
    assert isinstance(kernel, _GenphaseMetadata)
    assert {key: kernel.problem[key] for key in kernel.problem if "shared" in key} == {
        "shared_expert": True,
        "shared_quant_kind": "mxfp8_e4m3",
        "shared_hidden_size": _HIDDEN,
        "shared_intermediate_gateup_size": 2 * _INTERMEDIATE,
        "shared_output_size": _HIDDEN,
        "reduce_shared_output": True,
        "round_routed_before_shared": True,
    }
    # The Blackwell join keys never reach a Rubin kernel.
    assert "shared_intermediate_size" not in kernel.problem
    assert "shared_live_rows" not in kernel.implementation
    assert kernel.implementation["shared_work_id_mode"] == "grid_stride"
    # Standard (not die-local) shared weights.
    assert kernel.implementation["shared_die_aware"] == "off"


def test_sm107_mixed_cluster_atomic_launches_take_atomic_shared_ids(op: types.ModuleType) -> None:
    """A launch of preferred and fallback clusters with atomic work ids (the generic kernel's default
    tactics) refuses grid-stride shared ids: the fused kernel keeps that tactic with atomic ones
    instead of falling back. One cluster shape keeps grid-stride ids."""
    runner = _runner(op, max_tokens_per_rank=8192)
    one_shape = (
        [256, 256, 256], [2, 1, 1], None, ("grouped", 512), "grid_stride",
        "standalone_warps", False, None, 1, (2, 4), "expert", False, 1,
    )  # fmt: skip
    kernel = runner._build_kernel_once(op._unpack_tactic(_MIXED_ATOMIC_TACTIC))
    assert isinstance(kernel, _GenericMetadata)
    assert kernel.implementation["fallback_cluster_shape_mn"] == (2, 1)
    assert "shared_work_id_mode" not in kernel.implementation
    kernel = runner._build_kernel_once(op._unpack_tactic(one_shape))
    assert kernel.implementation["shared_work_id_mode"] == "grid_stride"


def test_sm107_fused_kernels_cover_the_launch_rows_only(op: types.ModuleType) -> None:
    """Both Rubin kernels bound the shared tiles by the launch's rows (shared_runtime_rows; the op
    passes them as shared_num_tokens), so a launch that fills part of its bucket skips the rest."""
    gen = _runner(op)._build_kernel_once(_gen_tactic(op))
    assert isinstance(gen, _GenphaseMetadata)
    generic = _runner(op, max_tokens_per_rank=8192)._build_kernel_once(
        op._unpack_tactic(_MIXED_ATOMIC_TACTIC)
    )
    assert isinstance(generic, _GenericMetadata)
    for kernel in (gen, generic):
        assert kernel.implementation["shared_runtime_rows"] is True


def test_sm100_keeps_the_in_kernel_join_keys(op: types.ModuleType) -> None:
    common = dict(
        shared_intermediate_size=_INTERMEDIATE,
        shared_gate_up_clamp=7.0,
        gate_up_clamp=10.0,
        static_expert_shape=(96, 2 * _INTERMEDIATE, _HIDDEN),
    )
    assert op._megamoe_shared_problem_fields(100, common) == {
        "shared_intermediate_size": _INTERMEDIATE,
        "shared_gate_up_clamp": 7.0,
    }
    assert op._megamoe_shared_problem_fields(107, dict(common, shared_intermediate_size=None)) == {}


@pytest.mark.parametrize(
    "overrides, reason",
    [
        (dict(shared_gate_up_clamp=7.0), "applies the routed gate_up_clamp"),
        (dict(swiglu_alpha=1.702, swiglu_beta=1.0), "plain routed SwiGLU"),
    ],
)
def test_sm107_refuses_what_the_shared_epilogue_cannot_run(
    op: types.ModuleType, overrides: dict, reason: str
) -> None:
    with pytest.raises(ValueError, match=reason):
        _runner(op, **overrides)._build_kernel_once(_gen_tactic(op))


def test_reduce_shared_output_needs_the_standalone_reduce(op: types.ModuleType) -> None:
    with pytest.raises(ValueError, match="reduce_shared_output"):
        _runner(op, in_kernel_fc2_reduce=True)
    with pytest.raises(ValueError, match="reduce_shared_output"):
        _runner(op, shared_intermediate_size=None, shared_gate_up_clamp=None)
    # The in-kernel reduce keeps the shared term in its own output for the caller to add.
    kernel = _runner(op, in_kernel_fc2_reduce=True, reduce_shared_output=False)._build_kernel_once(
        _gen_tactic(op)
    )
    assert kernel.problem["reduce_shared_output"] is False


def test_sm107_shared_expert_refuses_localized_weights(
    op: types.ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(op, "_megamoe_ugpu_die_smid_mask", lambda: None)
    with pytest.raises(ValueError, match="localized weights"):
        _runner(op, ugpu_weight_layout="n_split")._build_kernel_once(op._megamoe_ugpu_tactic())


def test_shared_codegen_knobs_are_part_of_the_cache_key(
    op: types.ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    base = _runner(op)
    keys = {
        base.unique_id(),
        _runner(op, reduce_shared_output=False).unique_id(),
        _runner(
            op, shared_intermediate_size=None, shared_gate_up_clamp=None, reduce_shared_output=False
        ).unique_id(),
    }
    monkeypatch.setenv("MEGAMOE_SHARED_L2_POSITION", "early")
    early = _runner(op)
    keys.add(early.unique_id())
    assert len(keys) == 4
    assert early._build_kernel_once(_gen_tactic(op)).implementation["shared_l2_position"] == "early"
    # The default tactic tables stay keyed by the routed problem alone.
    assert early._tactic_lookup_key() == base._tactic_lookup_key()


def test_runner_cache_tracks_shared_codegen_settings(op, monkeypatch):
    kwargs = dict(
        _problem(),
        local_rank=0,
        output_dtype="torch.bfloat16",
        apply_topk_in_fc1=True,
        swiglu_alpha=None,
        swiglu_beta=None,
        situ_beta=None,
        situ_linear_beta=None,
        in_kernel_fc2_reduce=False,
        combine_format="bf16",
        tactic_autotune=False,
        helper_expert_count=0,
        shared_intermediate_size=_INTERMEDIATE,
        shared_gate_up_clamp=10.0,
        reduce_shared_output=True,
    )
    original = op._megamoe_get_runner(**kwargs)
    monkeypatch.setenv("MEGAMOE_SHARED_L2_POSITION", "early")
    updated = op._megamoe_get_runner(**kwargs)
    assert updated is not original
    assert dict(updated.shared_impl)["shared_l2_position"] == "early"
    assert op._megamoe_get_runner(**kwargs) is updated


def test_the_properties_query_sizes_the_fused_kernel(
    op: types.ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A rung's sizing covers the kernel its launches run: the fused shared expert's tmp bytes, and a
    default only the fused kernel refuses, resolved again although the plain query warmed the cache."""
    monkeypatch.setattr(op, "_MEGAMOE_OFFERED_TACTICS_CACHE", {})
    builds, refused = [], set()
    init = _GenericMetadata.__init__

    def recording_init(self, problem: dict, implementation: dict) -> None:
        fused = bool(problem.get("shared_expert"))
        schedule = tuple(implementation["schedule_policy"])
        builds.append((fused, schedule))
        if fused and schedule in refused:
            raise ValueError("refused with the shared expert")
        init(self, problem, implementation)

    monkeypatch.setattr(_GenericMetadata, "__init__", recording_init)
    problem = _problem(max_tokens_per_rank=4096)
    plain = op.query_megamoe_kernel_properties(**problem)
    assert plain.tmp_buffer_bytes == _TMP_BYTES
    default_schedule = builds[0][1]
    refused.add(default_schedule)
    builds.clear()
    fused = op.query_megamoe_kernel_properties(
        **problem,
        shared_intermediate_size=_INTERMEDIATE,
        shared_gate_up_clamp=10.0,
        reduce_shared_output=True,
    )
    assert fused.tmp_buffer_bytes == _TMP_BYTES + _SHARED_TMP_BYTES
    assert fused.shared_workspace_bytes == plain.shared_workspace_bytes
    # The fused query tried the plain default, then fell back, instead of reusing the plain
    # resolution from the warm cache.
    assert all(is_fused for is_fused, _ in builds)
    assert builds[0][1] == default_schedule
    assert any(schedule != default_schedule for _, schedule in builds)
    assert len(op._MEGAMOE_OFFERED_TACTICS_CACHE) >= 2


def test_the_runner_and_the_query_build_the_same_fused_kernel(
    op: types.ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The query passes the runner's shared inputs, so it sizes the kernel the launch builds."""
    problem = _problem(max_tokens_per_rank=4096)
    runner = _runner(op, max_tokens_per_rank=4096)
    seen = []
    construct = op._construct_megamoe_kernel

    def recording(**kwargs):
        seen.append({key: v for key, v in kwargs["common"].items() if "shared" in key})
        return construct(**kwargs)

    monkeypatch.setattr(op, "_construct_megamoe_kernel", recording)
    tactic = runner._default_tactic(4096)
    runner._build_kernel_once(tactic)
    op.query_megamoe_kernel_properties(
        **problem,
        tactic=tactic,
        shared_intermediate_size=_INTERMEDIATE,
        shared_gate_up_clamp=10.0,
        reduce_shared_output=True,
    )
    assert len(seen) == 2 and seen[0] == seen[1]
    assert seen[0]["reduce_shared_output"] is True
    assert seen[0]["shared_work_id_mode"] == "grid_stride"

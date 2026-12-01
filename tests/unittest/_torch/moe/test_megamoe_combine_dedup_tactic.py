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
"""CPU checks of the MegaMoE ``combine_dedup`` and ``epilogue_warpgroups`` tactic fields.

Execute production host definitions with CUDA imports replaced by metadata
stubs. These checks establish the tactic format, validation, consumer
selection, cache keys and the default rule; the kernel enforces the
problem-level preconditions (top-k at FC1, BF16 combine, world size) itself.
"""

from __future__ import annotations

import types
from types import SimpleNamespace

import pytest
from _torch.moe.megamoe_host_defs import load_megamoe_host_definitions

pytestmark = pytest.mark.cpu_only


# A generic-bucket tactic that meets every tactic-local dedup condition.
_DEDUP = (
    [256, 256, 256],
    [4, 1, 1],
    None,
    ("phase_interleave", 4),
    "atomic_counter",
    "reuse_dispatch_warps",
    True,
    2,
    1,
    (1, 4),
    "expert",
    True,
    1,
)


class _KernelMetadata:
    def __init__(self, problem: dict | None = None, implementation: dict | None = None) -> None:
        self.problem = problem
        self.implementation = implementation

    def get_workspace_sizes(self) -> tuple[int, int]:
        return 384, 1024 if self.implementation.get("combine_dedup") else 768


class _GenphaseMetadata(_KernelMetadata):
    @classmethod
    def problem_desc_require(cls) -> dict:
        return {}


class _GenericMetadata(_KernelMetadata):
    @classmethod
    def problem_desc_require(cls) -> dict:
        return {}


@pytest.fixture
def op(monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    """Load host definitions without importing TRT-LLM or any CUDA package."""
    return load_megamoe_host_definitions(
        monkeypatch,
        "_megamoe_combine_dedup_cpu",
        generic_kernel=_GenericMetadata,
        genphase_kernel=_GenphaseMetadata,
        max_active_clusters=lambda *args: 46,
    )


def _problem(**overrides: object) -> dict:
    values = dict(
        world_size=4,
        local_rank=0,
        num_topk=6,
        num_experts_per_rank=96,
        hidden_size=7168,
        intermediate_size_per_partition=3072,
        expand_intermediate_size_per_partition=6144,
        max_tokens_per_rank=8192,
        output_dtype="torch.bfloat16",
    )
    values.update(overrides)
    return values


def test_unpack_defaults_legacy_tactics_to_no_dedup(op: types.ModuleType) -> None:
    assert op._unpack_tactic(_DEDUP) == _DEDUP
    for length in (11, 10):
        assert op._unpack_tactic(_DEDUP[:length])[11] is False
    assert op._unpack_tactic(_DEDUP[:12]) == _DEDUP
    legacy = ([256, 128, 256], [2, 1, 1], 512, "static", "epi_warps", True, 1, (1, 1))
    assert op._unpack_tactic(legacy)[11] is False
    for tokens in (64, 4096, 16384):
        assert op.default_megamoe_tactic(tokens)[11] is False


def test_validation_rejects_tactics_dedup_cannot_run(op: types.ModuleType) -> None:
    op.validate_megamoe_tactic(_DEDUP, sm_version=107)
    for index, value, reason in (
        (5, "epi_warps", "token_back_mode='epi_warps'"),
        (10, "token_tile", "token_back_ready_granularity='token_tile'"),
        (11, 1, "combine_dedup must be bool"),
    ):
        tactic = list(_DEDUP)
        tactic[index] = value
        with pytest.raises(ValueError, match=reason):
            op.validate_megamoe_tactic(tuple(tactic), sm_version=107)
    no_bulk = list(_DEDUP)
    no_bulk[6], no_bulk[7] = False, None
    with pytest.raises(ValueError, match="use_bulk_fc2_store=False"):
        op.validate_megamoe_tactic(tuple(no_bulk), sm_version=107)
    for sm_version in (100, 103):
        op.validate_megamoe_tactic(_DEDUP, sm_version=sm_version)
    with pytest.raises(ValueError, match="SM120"):
        op.validate_megamoe_tactic(_DEDUP, sm_version=120)
    # hybrid_warps is a dedup-only token-back mode; dedup's token comm batches token-in flags
    # with standalone_warps too, which the plain standalone path does not.
    hybrid = (*_DEDUP[:5], "hybrid_warps", *_DEDUP[6:])
    op.validate_megamoe_tactic(hybrid, sm_version=100)
    with pytest.raises(ValueError, match="hybrid_warps"):
        op.validate_megamoe_tactic((*hybrid[:11], False, 1), sm_version=100)
    standalone = (*_DEDUP[:5], "standalone_warps", *_DEDUP[6:8], 4, *_DEDUP[9:])
    op.validate_megamoe_tactic(standalone, sm_version=100)
    with pytest.raises(ValueError, match="flag_batch == 1"):
        op.validate_megamoe_tactic((*standalone[:11], False, 1), sm_version=100)


def test_shape_defaults_and_autotune_space_never_select_dedup(op: types.ModuleType) -> None:
    for tokens in (32, 256, 1024, 4096, 8192, 16384):
        for in_kernel in (False, True):
            tactic = op._default_megamoe_tactic_for_problem(
                sm_version=107,
                max_tokens_per_rank=tokens,
                num_tokens=tokens,
                apply_topk_in_fc1=True,
                in_kernel_fc2_reduce=in_kernel,
                combine_format="bf16",
            )
            assert len(tactic) == 13 and tactic[11] is False
    assert all(op._unpack_tactic(t)[11] is False for t in op._SM107_GENPHASE_TACTICS.values())
    # The curated enumeration (quantized combines, in-kernel FC2 reduce) never proposes dedup or
    # two epilogue warpgroups.
    for sm_version in (100, 107):
        for tokens in (64, 4096, 16384):
            for load_balance in (False, True):
                candidates = op.enumerate_megamoe_candidate_tactics(
                    tokens, sm_version, load_balance=load_balance
                )
                assert candidates and all(
                    len(t) == 13 and t[11] is False and t[12] == 1 for t in candidates
                )


def _dsv4_pro_key(op: types.ModuleType, world: int, experts: int, tokens: int) -> tuple:
    return op._megamoe_problem_key(
        sm_version=107,
        world_size=world,
        num_topk=6,
        num_experts_per_rank=experts,
        hidden_size=7168,
        intermediate_size_per_partition=3072,
        expand_intermediate_size_per_partition=6144,
        max_tokens_per_rank=tokens,
        output_dtype="torch.bfloat16",
        apply_topk_in_fc1=True,
        gate_up_clamp=10.0,
        situ_beta=None,
        situ_linear_beta=None,
        in_kernel_fc2_reduce=False,
        combine_format="bf16",
    )


# (world size, experts per rank, tokens per rank) of SM107 prefill keys the dedup rule covers.
_DEDUP_CELLS = [
    (world, experts, tokens)
    for world, experts in ((4, 96), (8, 48))
    for tokens in (2048, 8192, 32768)
]


def test_default_dedups_top_k_at_fc1_prefill_keys_up_to_the_world_size_cap(
    op: types.ModuleType,
) -> None:
    for world, experts in ((4, 96), (8, 48), (16, 24), (32, 12)):
        for tokens in (256, 1024, 2048, 4096, 8192, 16384, 32768):
            key = _dsv4_pro_key(op, world, experts, tokens)
            tactic = op._default_megamoe_tactic_for_key(key, num_tokens=tokens)
            # Gen-phase buckets never dedup; DSv4-Pro past EP8 keeps the rule until its dedup is
            # measured (world_size combine rows per token instead of top-k).
            dedup = tokens > 1024 and world <= 8
            assert tactic[11] is dedup
            if dedup:
                assert tactic == op._SM107_PREFILL_COMBINE_DEDUP_TACTIC
                op.validate_megamoe_tactic(tactic, sm_version=107)
    assert op._MEGAMOE_COMBINE_DEDUP_MAX_WORLD_SIZE == 8


@pytest.mark.parametrize(
    "index, value",
    [
        (0, 100),  # SM100 kernel
        (1, 32),  # world size past the cap
        (9, False),  # top-k at FC2
        (13, True),  # in-kernel FC2 reduce
        (14, "32e4m3xe8m0"),  # quantized combine
        (17, 2),  # helper experts
    ],
)
def test_default_keeps_dedup_off_outside_the_rule(
    op: types.ModuleType, index: int, value: object
) -> None:
    for world, experts, tokens in _DEDUP_CELLS:
        key = list(_dsv4_pro_key(op, world, experts, tokens))
        key[index] = value
        assert op._default_megamoe_tactic_for_key(tuple(key), num_tokens=tokens)[11] is False


def test_quantized_combine_defaults_to_the_fixed_non_dedup_tactic(op: types.ModuleType) -> None:
    # An MXFP8 combine on DSv4-Pro (any rung under MEGAMOE_COMBINE_FORMAT, rungs from 4096 under
    # use_low_precision_moe_combine): no rule, shortlist or BF16-only kernel option applies, so every
    # SM107 rung takes the fixed non-bulk tactic and tunes the curated enumeration.
    fixed = op._unpack_tactic(op._MEGAMOE_NONBULK_STANDALONE_TACTIC)
    for world, experts in ((4, 96), (8, 48)):
        for tokens in (32, 128, 1024, 2048, 8192, 16384, 32768):
            key = list(_dsv4_pro_key(op, world, experts, tokens))
            key[14] = "32e4m3xe8m0"
            key = tuple(key)
            tactic = op._default_megamoe_tactic_for_key(key, num_tokens=tokens)
            assert tactic == fixed and tactic[11] is False and tactic[12] == 1
            assert not op._sm107_combine_dedup_allowed(key)
            assert op._megamoe_tuned_members(key) == ()


def test_query_sizes_the_provider_for_dedup_and_its_base(
    op: types.ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    def sizes(kernel: _KernelMetadata) -> tuple[int, int]:
        rows = kernel.problem["world_size"] if kernel.implementation.get("combine_dedup") else 6
        return 384, rows * 128

    monkeypatch.setattr(_KernelMetadata, "get_workspace_sizes", sizes)
    # The shape defaults launch [4, 1, 1] clusters with a [2, 1, 1] fallback.
    monkeypatch.setattr(op, "_max_active_clusters", lambda size, *args: 184 // size)
    for world, experts, tokens in _DEDUP_CELLS:
        query = dict(
            world_size=world,
            num_topk=6,
            num_experts_per_rank=experts,
            hidden_size=7168,
            intermediate_size_per_partition=3072,
            expand_intermediate_size_per_partition=6144,
            max_tokens_per_rank=tokens,
            gate_up_clamp=10.0,
        )
        properties = op.query_megamoe_kernel_properties(**query)
        assert properties.shared_workspace_bytes == max(world, 6) * 128
        assert not properties.supports_direct_inputs
        key = _dsv4_pro_key(op, world, experts, tokens)
        runner = op.Sm100MegaMoENvfp4Runner(**_problem(**query, output_dtype="torch.bfloat16"))
        assert runner.unique_id() == key
        default = op._default_megamoe_tactic_for_key(key, num_tokens=tokens)
        assert runner._build_kernel_once(default).implementation["combine_dedup"] is True
        inputs = [SimpleNamespace(shape=(tokens, 7168))]
        tactics = runner.get_valid_tactics(inputs, None)
        # The SM107 prefill shortlist adds no dedup tactic of its own.
        assert [t for t in tactics if op._unpack_tactic(t)[11]] == [default]


def _workspace(properties) -> tuple:
    """The shared workspace bytes and direct-input support of a kernel-properties record."""
    return properties.shared_workspace_bytes, properties.supports_direct_inputs


def test_query_sizes_the_provider_for_the_shortlist_only_when_autotuning(
    op: types.ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    def sizes(kernel: _KernelMetadata) -> tuple[int, int]:
        rows = kernel.problem["world_size"] if kernel.implementation.get("combine_dedup") else 6
        return 384, rows * 128

    monkeypatch.setattr(_KernelMetadata, "get_workspace_sizes", sizes)
    monkeypatch.setattr(op, "_max_active_clusters", lambda size, *args: 184 // size)
    query = dict(
        world_size=8,
        num_topk=6,
        num_experts_per_rank=48,
        hidden_size=7168,
        intermediate_size_per_partition=3072,
        expand_intermediate_size_per_partition=6144,
        max_tokens_per_rank=8192,
        apply_topk_in_fc1=False,
        gate_up_clamp=10.0,
    )
    # A plain default; a dedup member in the shortlist needs world_size combine rows per token.
    monkeypatch.setattr(op, "_megamoe_shortlist_for_key", lambda key: (_DEDUP,))
    assert _workspace(op.query_megamoe_kernel_properties(**query)) == (6 * 128, False)
    assert _workspace(op.query_megamoe_kernel_properties(**query, tactic_autotune=True)) == (
        8 * 128,
        False,
    )
    # A member this op refuses is neither sized nor offered.
    op._MEGAMOE_OFFERED_TACTICS_CACHE.clear()
    monkeypatch.setattr(
        op, "_megamoe_shortlist_for_key", lambda key: ((*_DEDUP[:5], "epi_warps", *_DEDUP[6:]),)
    )
    assert _workspace(op.query_megamoe_kernel_properties(**query, tactic_autotune=True)) == (
        6 * 128,
        False,
    )


# A generic-bucket tactic that meets every tactic-local two-warpgroup condition.
_WG2 = (
    [256, 256, 256],
    [4, 1, 1],
    [2, 1, 1],
    ("phase_interleave", 4),
    "atomic_counter",
    "epi_warps",
    True,
    2,
    1,
    (1, 4),
    "expert",
    False,
    2,
)


def test_unpack_defaults_legacy_tactics_to_one_epilogue_warpgroup(op: types.ModuleType) -> None:
    assert op._unpack_tactic(_WG2) == _WG2
    for length in (12, 11, 10):
        assert op._unpack_tactic(_WG2[:length])[12] == 1
    legacy = ([256, 128, 256], [2, 1, 1], 512, "static", "epi_warps", True, 1, (1, 1))
    assert op._unpack_tactic(legacy)[12] == 1
    for tokens in (64, 4096, 16384):
        assert op.default_megamoe_tactic(tokens)[12] == 1


def test_validation_rejects_tactics_two_warpgroups_cannot_run(op: types.ModuleType) -> None:
    op.validate_megamoe_tactic(_WG2, sm_version=107)
    op.validate_megamoe_tactic((*_WG2[:12], 1), sm_version=100)
    for index, value, reason in (
        (5, "reuse_dispatch_warps", "token_back_mode='reuse_dispatch_warps'"),
        (12, 3, "epilogue_warpgroups must be 1 or 2"),
        (12, 0, "epilogue_warpgroups must be 1 or 2"),
        (12, True, "epilogue_warpgroups must be 1 or 2"),
    ):
        tactic = list(_WG2)
        tactic[index] = value
        with pytest.raises(ValueError, match=reason):
            op.validate_megamoe_tactic(tuple(tactic), sm_version=107)
    no_bulk = list(_WG2)
    no_bulk[6], no_bulk[7] = False, None
    with pytest.raises(ValueError, match="use_bulk_fc2_store=False"):
        op.validate_megamoe_tactic(tuple(no_bulk), sm_version=107)
    with_dedup = list(_DEDUP)
    with_dedup[12] = 2
    with pytest.raises(ValueError, match="combine_dedup=True"):
        op.validate_megamoe_tactic(tuple(with_dedup), sm_version=107)
    with pytest.raises(ValueError, match="SM100"):
        op.validate_megamoe_tactic(_WG2, sm_version=100)
    # The dedup default runs one warpgroup: the dedup push and two warpgroups exclude each other.
    assert op._SM107_PREFILL_COMBINE_DEDUP_TACTIC[11:] == (True, 1)


@pytest.mark.parametrize(
    "tactic, option, plain, shared_bytes",
    [
        (_DEDUP, {"combine_dedup": True}, (*_DEDUP[:11], False), 1024),
        (_WG2, {"epilogue_warpgroups": 2}, _WG2[:12], 768),
    ],
)
def test_query_and_runner_build_the_same_kernel_option(
    op: types.ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tactic: tuple,
    option: dict,
    plain: tuple,
    shared_bytes: int,
) -> None:
    """The workspace query (which sizes the shared workspace from the tactic's own kernel) and the
    runner build the same kernel for a tactic that sets a kernel option; the tactic without it leaves
    the option out of the kernel, under another cache key."""
    calls = []
    original = op._construct_megamoe_kernel

    def construct(**kwargs: object) -> tuple:
        calls.append(kwargs)
        return original(**kwargs)

    monkeypatch.setattr(op, "_construct_megamoe_kernel", construct)
    monkeypatch.setattr(op, "_max_active_clusters", lambda size, *args: 184 // size)
    problem = _problem()
    query = {
        key: value for key, value in problem.items() if key not in {"local_rank", "output_dtype"}
    }
    properties = op.query_megamoe_kernel_properties(**query, tactic=tactic)
    assert properties.shared_workspace_bytes == shared_bytes
    assert not properties.supports_direct_inputs
    runner = op.Sm100MegaMoENvfp4Runner(**problem)
    kernel = runner._build_kernel_once(tactic)
    ((name, value),) = option.items()
    assert isinstance(kernel, _GenericMetadata) and kernel.implementation[name] == value
    # The query leaves helper_expert_count and the fused shared expert to the constructor defaults.
    for call in calls:
        call["common"].setdefault("helper_expert_count", 0)
        call["common"].setdefault("shared_intermediate_size", None)
        call["common"].setdefault("shared_gate_up_clamp", None)
    assert len(calls) == 2 and calls[0] == calls[1]
    assert name not in runner._build_kernel_once(plain).implementation
    assert runner._tactic_cache_key(tactic) != runner._tactic_cache_key(plain)
    # A tactic from before the epilogue_warpgroups field runs one warpgroup.
    assert runner._tactic_cache_key(plain[:12]) == runner._tactic_cache_key((*plain[:12], 1))


def _kernel_common(capacity: int, **option: object) -> dict:
    common = dict(
        static_expert_shape=(96, 6144, 7168),
        world_size=4,
        num_topk=6,
        max_tokens_per_rank=capacity,
        apply_topk_in_fc1=True,
        gate_up_clamp=None,
        swiglu_alpha=None,
        swiglu_beta=None,
        situ_beta=None,
        situ_linear_beta=None,
        mma_tiler_mnk=(256, 256, 256),
        cluster_shape_mnk=(4, 1, 1),
        use_2cta_instrs=True,
        schedule_policy=("phase_interleave", 4),
        token_padding_block=64,
        sf_padding_block=128,
        work_id_mode="atomic_counter",
        non_ubulk_fc2_store=False,
        epi_flag_batch=(1, 4),
        launch_cluster_count=46,
        fallback_cluster_shape_mn=(2, 1),
        preferred_cluster_count=44,
        fallback_cluster_count=4,
        flag_batch=1,
        token_back_mode="reuse_dispatch_warps",
        in_kernel_fc2_reduce=False,
        fc2_tma_stages=2,
        weight_evict_first=False,
    )
    common.update(option)
    return common


@pytest.mark.parametrize(
    "option, sm_version, capacity, message",
    [
        # The SM107 gen-phase kernel would drop the undeclared option.
        ({"combine_dedup": True}, 107, 256, "generic MegaMoE kernels only"),
        # A gen-phase bucket and the Blackwell kernel would drop the undeclared option.
        ({"epilogue_warpgroups": 2}, 107, 256, "SM107 generic MegaMoE kernel only"),
        ({"epilogue_warpgroups": 2}, 100, 8192, "SM107 generic MegaMoE kernel only"),
    ],
)
def test_kernel_options_never_reach_a_kernel_without_them(
    op: types.ModuleType, option: dict, sm_version: int, capacity: int, message: str
) -> None:
    common = _kernel_common(capacity, **option)
    with pytest.raises(ValueError, match=message):
        op._construct_megamoe_kernel(sm_version=sm_version, common=common, combine_format="bf16")


@pytest.mark.parametrize("sm_version", [100, 103])
def test_blackwell_kernel_takes_dedup_and_hybrid_warps(
    op: types.ModuleType, sm_version: int
) -> None:
    for capacity in (256, 8192):
        for mode in ("reuse_dispatch_warps", "standalone_warps", "hybrid_warps"):
            common = _kernel_common(capacity, combine_dedup=True, token_back_mode=mode)
            kernel = op._construct_megamoe_kernel(
                sm_version=sm_version, common=common, combine_format="bf16"
            )
            assert kernel.implementation["combine_dedup"] is True
            assert kernel.implementation["token_back_mode"] == mode


def _blackwell_key(op: types.ModuleType, sm_version: int, world: int, **overrides: object) -> tuple:
    values = dict(
        sm_version=sm_version,
        world_size=world,
        num_topk=6,
        num_experts_per_rank=384 // world,
        hidden_size=7168,
        intermediate_size_per_partition=3072,
        expand_intermediate_size_per_partition=6144,
        max_tokens_per_rank=8192,
        output_dtype="torch.bfloat16",
        apply_topk_in_fc1=True,
        gate_up_clamp=10.0,
        situ_beta=None,
        situ_linear_beta=None,
        in_kernel_fc2_reduce=False,
        combine_format="bf16",
    )
    values.update(overrides)
    return op._megamoe_problem_key(**values)


@pytest.mark.parametrize("sm_version", [100, 103])
def test_blackwell_shortlist_offers_dedup_within_the_rule(
    op: types.ModuleType, monkeypatch: pytest.MonkeyPatch, sm_version: int
) -> None:
    def sizes(kernel: _KernelMetadata) -> tuple[int, int]:
        rows = kernel.problem["world_size"] if kernel.implementation.get("combine_dedup") else 6
        return 384, rows * 128

    monkeypatch.setattr(_KernelMetadata, "get_workspace_sizes", sizes)
    monkeypatch.setattr(op, "get_sm_version", lambda: sm_version)
    monkeypatch.setattr(op, "_max_active_clusters", lambda size, *args: 148 // size)
    dedup_members = [
        op._unpack_tactic(t) for t in op._BLACKWELL_SHORTLIST if op._unpack_tactic(t)[11]
    ]
    assert len(dedup_members) == 2
    for tactic in dedup_members:
        op.validate_megamoe_tactic(tactic, sm_version=sm_version)
    for world in (4, 8, 16):
        key = _blackwell_key(op, sm_version, world)
        allowed = world <= op._MEGAMOE_COMBINE_DEDUP_MAX_WORLD_SIZE
        assert op._blackwell_combine_dedup_allowed(key) is allowed
        # Off the SM100 shape rows (test_megamoe_heuristic_v2.py) the default does not dedup.
        default = op._default_megamoe_tactic_for_key(key, num_tokens=8192)
        assert default == op._unpack_tactic(op._BLACKWELL_TACTIC) and default[11] is False
        query = dict(
            world_size=world,
            num_topk=6,
            num_experts_per_rank=384 // world,
            hidden_size=7168,
            intermediate_size_per_partition=3072,
            expand_intermediate_size_per_partition=6144,
            max_tokens_per_rank=8192,
            gate_up_clamp=10.0,
        )
        runner = op.Sm100MegaMoENvfp4Runner(**_problem(**query, output_dtype="torch.bfloat16"))
        assert runner.unique_id() == key
        tactics = runner.get_valid_tactics([SimpleNamespace(shape=(8192, 7168))], None)
        assert tactics[0] == default
        assert [t for t in tactics if t[11]] == (dedup_members if allowed else [])
        # Only a tuned key sizes the shared workspace for the dedup members.
        op._MEGAMOE_OFFERED_TACTICS_CACHE.clear()
        assert op.query_megamoe_kernel_properties(**query).shared_workspace_bytes == 6 * 128
        tuned = op.query_megamoe_kernel_properties(**query, tactic_autotune=True)
        assert tuned.shared_workspace_bytes == (max(world, 6) if allowed else 6) * 128
    # Outside the rule the shortlist keeps only its plain members.
    for overrides in (
        dict(apply_topk_in_fc1=False),
        dict(helper_expert_count=2),
        dict(combine_format="32e4m3xe8m0"),
    ):
        key = _blackwell_key(op, sm_version, 4, **overrides)
        assert not op._blackwell_combine_dedup_allowed(key)
        assert not any(op._unpack_tactic(t)[11] for t in op._megamoe_shortlist_for_key(key))


def test_default_fallbacks_try_one_warpgroup_before_the_nonbulk_tactic(
    op: types.ModuleType,
) -> None:
    candidates = op._megamoe_default_tactic_candidates(_WG2)
    auto_hint = (*_WG2[:3], ("phase_interleave", None), *_WG2[4:])
    assert candidates == (
        _WG2,
        auto_hint,
        (*_WG2[:12], 1),
        op._unpack_tactic(op._MEGAMOE_NONBULK_STANDALONE_TACTIC),
    )
    assert len(op._megamoe_default_tactic_candidates(_WG2[:12])) == 3

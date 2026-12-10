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
"""CPU coverage of the MegaMoE heuristic-v2 default tactics and autotune shortlists.

Execute production host definitions with CUDA imports replaced by metadata stubs (as in
test_megamoe_combine_dedup_tactic.py). For every priority (model, EP, capacity) the BF16-combine default
must come from the keyed rule (never the token-bucket or non-bulk fallback), pass the tactic
validator, build the intended kernel class without falling back, and keep one epilogue warpgroup on
the SM107 gen-phase buckets; the shortlist the autotuner gets must hold the default first and only
tactics the op accepts.
"""

from __future__ import annotations

import types
from types import SimpleNamespace

import pytest
from _torch.moe.megamoe_host_defs import SM107_CLUSTER_OCCUPANCY, load_megamoe_host_definitions

pytestmark = pytest.mark.cpu_only


# Priority MoE shapes: (experts, top-k, hidden, intermediate, top-k at FC1, gate/up clamp,
# SiTU beta, SiTU linear beta, SwiGLU alpha, SwiGLU beta).
_MODELS = {
    "deepseek_v4_pro": (384, 6, 7168, 3072, True, 10.0, None, None, None, None),
    "deepseek_v4_1_flash": (384, 6, 5120, 2304, True, 10.0, None, None, None, None),
    "kimi_k3_1_pro": (896, 16, 3584, 3072, False, None, 4.0, 25.0, None, None),
    "glm_5_3_flash": (288, 8, 4096, 2048, False, 10.0, None, None, None, None),
    "glm_5_3": (256, 8, 6144, 2048, False, None, None, None, None, None),
    "minimax_m3_1_flash": (128, 4, 6144, 3072, False, 7.0, None, None, 1.702, 1.0),
    "inkling_2_small": (384, 8, 4608, 2304, False, None, 4.0, 25.0, None, None),
    "mistral_large_4": (128, 4, 6144, 6144, False, None, None, None, None, None),
    "reflection_beam": (256, 8, 5120, 2560, False, None, None, None, None, None),
    "glm_5_2": (256, 8, 6144, 2048, True, None, None, None, None, None),
}
_SM107_CAPACITIES = (32, 64, 128, 192, 256, 384, 512, 1024, 2048, 4096, 8192, 16384, 32768)
_BLACKWELL_CAPACITIES = (256, 1024, 2048, 4096, 8192, 16384, 32768)


class _Kernel:
    """Kernel metadata stub: records the problem and implementation it was built with."""

    def __init__(self, problem: dict, implementation: dict) -> None:
        self.problem = problem
        self.implementation = implementation

    @classmethod
    def problem_desc_require(cls) -> dict:
        return {"swiglu_alpha": True}

    def get_workspace_sizes(self) -> tuple[int, int]:
        rows = self.problem["world_size"] if self.implementation.get("combine_dedup") else 6
        return 384, rows * 128


class _GenericKernel(_Kernel):
    pass


class _GenphaseKernel(_Kernel):
    def __init__(self, problem: dict, implementation: dict) -> None:
        super().__init__(problem, implementation)
        hidden = problem["hidden_size"]
        self.token_comm = SimpleNamespace(
            plain_activation_row_elements=hidden,
            plain_activation_sf_row_elements=_GenphaseKernel.sf_row_bytes(hidden),
        )

    sf_row_bytes = staticmethod(lambda hidden: hidden)


@pytest.fixture
def op(monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    """Load host definitions without importing TRT-LLM or any CUDA package."""
    module = load_megamoe_host_definitions(
        monkeypatch,
        "_megamoe_heuristic_v2_cpu",
        generic_kernel=_GenericKernel,
        genphase_kernel=_GenphaseKernel,
        max_active_clusters=lambda size, *args: SM107_CLUSTER_OCCUPANCY[size],
    )
    monkeypatch.setattr(_GenphaseKernel, "sf_row_bytes", module.megamoe_activation_sf_bytes_per_row)
    return module


def _problem(op: types.ModuleType, sm: int, model: str, ep: int, capacity: int) -> dict:
    experts, topk, hidden, inter, fc1_topk, clamp, situ, situ_lin, alpha, beta = _MODELS[model]
    in_kernel = sm == 107 and op._sm107_use_in_kernel_fc2_reduce(capacity, fc1_topk)
    return dict(
        world_size=ep,
        num_topk=topk,
        num_experts_per_rank=experts // ep,
        hidden_size=hidden,
        intermediate_size_per_partition=inter,
        expand_intermediate_size_per_partition=2 * inter,
        max_tokens_per_rank=capacity,
        apply_topk_in_fc1=fc1_topk,
        gate_up_clamp=clamp,
        situ_beta=situ,
        situ_linear_beta=situ_lin,
        swiglu_alpha=alpha,
        swiglu_beta=beta,
        in_kernel_fc2_reduce=in_kernel,
    )


def _priority_keys():
    for model in _MODELS:
        for ep in (4, 8, 16):
            for capacity in _SM107_CAPACITIES:
                yield 107, model, ep, capacity
            for sm in (100, 103):
                for capacity in _BLACKWELL_CAPACITIES:
                    yield sm, model, ep, capacity


def _runner(op: types.ModuleType, monkeypatch: pytest.MonkeyPatch, problem: dict, sm: int):
    monkeypatch.setattr(op, "get_sm_version", lambda: sm)
    return op.Sm100MegaMoENvfp4Runner(local_rank=0, output_dtype="torch.bfloat16", **problem)


def test_every_priority_key_gets_a_keyed_tactic_that_builds_its_kernel(
    op: types.ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    checked = 0
    for sm, model, ep, capacity in _priority_keys():
        problem = _problem(op, sm, model, ep, capacity)
        runner = _runner(op, monkeypatch, problem, sm)
        key = runner._tactic_lookup_key()
        default = op._default_megamoe_tactic_for_key(key, num_tokens=capacity)
        bucket = op._sm107_tactic_bucket(capacity) if sm == 107 else None
        # Tuned, never the token-bucket or non-bulk fallback.
        keyed = (
            op._sm107_genphase_shape_tactic(key) or op._SM107_GENPHASE_TACTICS[bucket]
            if bucket is not None
            else op._heuristic_megamoe_tactic(key)
        )
        assert default == op._unpack_tactic(keyed), (sm, model, ep, capacity)
        # A measured prefill shape row may coincide with the non-bulk fallback (GLM 5.2 at EP16).
        shape_row = op._megamoe_shape_row_tactic(key)
        assert shape_row is not None or default != op._unpack_tactic(
            op._MEGAMOE_NONBULK_STANDALONE_TACTIC
        )
        op.validate_megamoe_tactic(default, sm_version=sm)
        # The default builds without falling back, on the intended kernel class.
        kernel, resolved = op._resolve_megamoe_kernel_tactic(
            default, allow_fallback=True, build=runner._build_kernel_once
        )
        assert resolved == default, (sm, model, ep, capacity)
        genphase = bucket is not None and default[3][0] == "decode"
        assert isinstance(kernel, _GenphaseKernel if genphase else _GenericKernel)
        assert genphase is (bucket is not None), (sm, model, ep, capacity)
        # Two epilogue warpgroups only on the SM107 generic kernel, never on a gen-phase bucket.
        assert default[12] == 1 or (sm == 107 and bucket is None)
        checked += 1
    assert checked == len(_MODELS) * 3 * (len(_SM107_CAPACITIES) + 2 * len(_BLACKWELL_CAPACITIES))


def test_shortlists_offer_the_default_first_and_only_accepted_tactics(
    op: types.ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    for sm, model, ep, capacity in _priority_keys():
        problem = _problem(op, sm, model, ep, capacity)
        runner = _runner(op, monkeypatch, problem, sm)
        key = runner._tactic_lookup_key()
        default = op._default_megamoe_tactic_for_key(key, num_tokens=capacity)
        tactics = runner.get_valid_tactics(
            [SimpleNamespace(shape=(capacity, problem["hidden_size"]))], None
        )
        assert len(set(map(repr, tactics))) == len(tactics)
        if problem["in_kernel_fc2_reduce"]:
            # The curated enumeration covers the in-kernel FC2 reduce, with the default appended.
            assert default in tactics
            continue
        assert tactics[0] == default
        shortlist = op._megamoe_shortlist_for_key(key)
        assert len(tactics) <= 1 + len(shortlist)
        bucket = op._sm107_tactic_bucket(capacity) if sm == 107 else None
        for tactic in tactics[1:]:
            assert tactic in [op._unpack_tactic(t) for t in shortlist]
            op.validate_megamoe_tactic(tactic, sm_version=sm)
            assert tactic[12] == 1 or (sm == 107 and bucket is None)
            runner._build_kernel_once(tactic)
        if sm == 107:
            # Every SM107 member builds here, so none is dropped.
            assert len(tactics) == 1 + len(
                [t for t in shortlist if op._unpack_tactic(t) != default]
            )
        else:
            # SM100 / SM103 offer the two dedup members only within the Blackwell dedup rule; the
            # default dedups only at an SM100 shape row, which keeps that rule.
            dedup = [op._unpack_tactic(t) for t in shortlist if op._unpack_tactic(t)[11]]
            assert len(dedup) == (2 if op._blackwell_combine_dedup_allowed(key) else 0)
            assert [t for t in tactics[1:] if t[11]] == dedup, (sm, model, ep, capacity)
            row = op._megamoe_shape_row_tactic(key)
            assert default[11] is (row is not None and op._unpack_tactic(row)[11])
            assert not default[11] or (sm == 100 and op._blackwell_combine_dedup_allowed(key))


def test_rule_regions_follow_the_runner_key(op: types.ModuleType) -> None:
    def key(sm: int, model: str, ep: int, capacity: int, **overrides: object) -> tuple:
        values = dict(
            _problem(op, sm, model, ep, capacity), sm_version=sm, output_dtype="torch.bfloat16"
        )
        values.update(overrides)
        return op._megamoe_problem_key(combine_format="bf16", **values)

    # Top-k at FC1 dedups up to the world-size cap (past EP8 up to 16384 tokens per rank, measured
    # shapes only); rows per rank picks the epilogue otherwise.
    for ep, capacity in ((8, 16384), (8, 32768)):
        assert op._heuristic_megamoe_tactic(key(107, "deepseek_v4_pro", ep, capacity)) == (
            op._SM107_PREFILL_COMBINE_DEDUP_TACTIC
        ), (ep, capacity)
    for model, ep, capacity, expected in (
        ("deepseek_v4_pro", 16, 4096, op._SM107_PREFILL_TACTIC),  # 24576 rows per rank
        ("deepseek_v4_pro", 16, 16384, op._SM107_PREFILL_TWO_WARPGROUP_TACTIC),  # 98304
        ("deepseek_v4_pro", 16, 32768, op._SM107_PREFILL_TWO_WARPGROUP_TACTIC),  # 196608
        ("deepseek_v4_1_flash", 32, 4096, op._SM107_PREFILL_TACTIC),  # 24576
        ("glm_5_3_flash", 8, 4096, op._SM107_PREFILL_TACTIC),  # 32768
        ("kimi_k3_1_pro", 4, 4096, op._SM107_PREFILL_TWO_WARPGROUP_TACTIC),  # 65536
        ("mistral_large_4", 4, 16384, op._SM107_PREFILL_TWO_WARPGROUP_TACTIC),  # 65536
    ):
        assert op._heuristic_megamoe_tactic(key(107, model, ep, capacity)) == expected, (
            model,
            ep,
            capacity,
        )
    assert op._heuristic_megamoe_tactic(
        key(107, "deepseek_v4_pro", 4, 8192, helper_expert_count=2)
    ) == (op._SM107_PREFILL_TACTIC)
    for sm in (100, 103):
        assert (
            op._heuristic_megamoe_tactic(key(sm, "kimi_k3_1_pro", 4, 4096)) == op._BLACKWELL_TACTIC
        )
    # SM103 DSv4.1-Flash keeps the grouped schedule up to 32 routed rows per local expert, at
    # EP 2-16, with one copy per expert or one extra slot per rank.
    flash = "deepseek_v4_1_flash"
    for ep, capacity, extra in ((2, 1024, 0), (4, 256, 1), (4, 512, 0), (8, 256, 1), (16, 128, 0)):
        grouped = key(103, flash, ep, capacity, num_experts_per_rank=384 // ep + extra)
        assert op._heuristic_megamoe_tactic(grouped) == op._SM103_GROUPED_SMALL_RUNG_TACTIC
    for ep, capacity in ((2, 4096), (4, 1024), (8, 1024), (16, 256)):
        assert op._heuristic_megamoe_tactic(key(103, flash, ep, capacity)) == op._BLACKWELL_TACTIC
    # Another shape at the same rows per expert takes the rule.
    assert (
        op._heuristic_megamoe_tactic(key(103, flash, 4, 256, num_experts_per_rank=98))
        == op._BLACKWELL_TACTIC
    )


def test_sm100_flash_ep4_dedups_at_a_32768_cap(
    op: types.ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SM100 DeepSeek-V4.1-Flash at EP4 (96 experts per rank) dedups the combine at a 32768 cap only,
    with and without explicit SwiGLU alpha / beta. The default keeps the Blackwell dedup rule and sizes
    a load-balanced launch (the rule); a runner whose kernel refuses dedup (the fused shared expert)
    runs, and the query sizes, the same tile and schedule with the epilogue warps and no dedup."""
    flash = "deepseek_v4_1_flash"
    row = op._SM100_DSV41_FLASH_EP4_COMBINE_DEDUP_TACTIC
    # #22885's GB200 tactic as measured against the rule.
    measured = (
        [256, 256, 256],
        [4, 1, 1],
        [2, 1, 1],
        ("phase_interleave", 3),
        "atomic_counter",
        "standalone_warps",
        True,
        1,
        4,
        (1, 2),
        "expert",
        True,
        1,
    )
    assert op._unpack_tactic(row) == measured
    rows = list(op._SM100_SHAPE_TACTICS.values())
    assert len(rows) == 2 and all(r == (row, ((32768, 32768),)) for r in rows)

    def key(capacity: int, ep: int = 4, sm: int = 100, **overrides: object) -> tuple:
        values = dict(
            _problem(op, sm, flash, ep, capacity), sm_version=sm, output_dtype="torch.bfloat16"
        )
        values.update(overrides)
        return op._megamoe_problem_key(combine_format="bf16", **values)

    for alpha, beta in ((None, None), (1.0, 0.0)):
        k = key(32768, swiglu_alpha=alpha, swiglu_beta=beta)
        assert op._heuristic_megamoe_tactic(k) == row
        default = op._default_megamoe_tactic_for_key(k, num_tokens=32768)
        assert default == measured
        op.validate_megamoe_tactic(default, sm_version=100)
        assert op._blackwell_combine_dedup_allowed(k) and op._megamoe_default_combine_dedup(k)
        assert op._megamoe_launch_variant_keys(k) == (k, k[:17] + (1,))
    # Every other cap (16384 measured slower), EP8, SM103, a load-balanced launch and one extra expert
    # slot per rank take the rule.
    for k in (
        key(16384),
        key(32767),
        key(65536),
        key(32768, ep=8),
        key(32768, sm=103),
        key(32768, helper_expert_count=1),
        key(32768, num_experts_per_rank=97),
    ):
        assert op._heuristic_megamoe_tactic(k) == op._BLACKWELL_TACTIC, k
        assert not op._megamoe_default_combine_dedup(k), k

    # Without dedup the row keeps its tile and schedule with the epilogue warps (standalone_warps
    # batches token-in flags only with dedup), before the non-bulk fallback; the SM107 dedup default
    # keeps its standalone warps.
    plain = op._megamoe_without_combine_dedup(row)
    assert plain == (*measured[:5], "epi_warps", *measured[6:11], False, 1)
    op.validate_megamoe_tactic(plain, sm_version=100)
    candidates = op._megamoe_default_tactic_candidates(row)
    nonbulk = op._unpack_tactic(op._MEGAMOE_NONBULK_STANDALONE_TACTIC)
    assert plain in candidates and candidates.index(plain) < candidates.index(nonbulk)
    sm107 = op._unpack_tactic(op._SM107_PREFILL_COMBINE_DEDUP_TACTIC)
    assert op._megamoe_without_combine_dedup(sm107) == (*sm107[:11], False, 1)

    # The query, which builds no shared expert, fits the dedup default, the load-balanced launch's
    # rule and the no-dedup form, here the largest in both the shared workspace and the tmp buffer.
    def plain_form(kernel: _Kernel) -> bool:
        merged = {**kernel.problem, **kernel.implementation}
        return not merged.get("combine_dedup") and merged.get("token_in_flag_batch") == 4

    def sizes(kernel: _Kernel) -> tuple[int, int]:
        if kernel.implementation.get("combine_dedup"):
            return 384, 128
        return 384, 3 * 128 if plain_form(kernel) else 2 * 128

    monkeypatch.setattr(_Kernel, "get_workspace_sizes", sizes)
    monkeypatch.setattr(
        _Kernel,
        "get_tmp_buffer_bytes",
        lambda kernel: 4096 if plain_form(kernel) else 1024,
        raising=False,
    )
    monkeypatch.setattr(op, "get_sm_version", lambda: 100)
    op._MEGAMOE_OFFERED_TACTICS_CACHE.clear()
    properties = op.query_megamoe_kernel_properties(**_problem(op, 100, flash, 4, 32768))
    assert (properties.shared_workspace_bytes, properties.tmp_buffer_bytes) == (3 * 128, 4096)
    # A cap without the row sizes its rule default only.
    op._MEGAMOE_OFFERED_TACTICS_CACHE.clear()
    properties = op.query_megamoe_kernel_properties(**_problem(op, 100, flash, 4, 16384))
    assert (properties.shared_workspace_bytes, properties.tmp_buffer_bytes) == (2 * 128, 1024)

    # A runner with the fused shared expert, whose kernel refuses dedup, offers no dedup tactic and
    # runs the no-dedup form as its default; the runner without it keeps the dedup default.
    init = _Kernel.__init__

    def refusing_init(self: _Kernel, problem: dict, implementation: dict) -> None:
        if problem.get("shared_intermediate_size") is not None and implementation.get(
            "combine_dedup"
        ):
            raise ValueError("The fused shared expert does not support combine_dedup.")
        init(self, problem, implementation)

    warnings = []
    monkeypatch.setattr(_Kernel, "__init__", refusing_init)
    monkeypatch.setattr(op.logger, "warning_once", lambda msg, *, key: warnings.append(msg))
    problem = _problem(op, 100, flash, 4, 32768)
    inputs = [SimpleNamespace(shape=(32768, problem["hidden_size"]))]
    fused = op.Sm100MegaMoENvfp4Runner(
        local_rank=0,
        output_dtype="torch.bfloat16",
        shared_intermediate_size=2048,
        shared_gate_up_clamp=10.0,
        **problem,
    )
    offered = fused.get_valid_tactics(inputs, None)
    assert offered[0] == plain and not any(t[11] for t in offered)
    assert fused.fallback_tactic(inputs, None) == plain
    assert warnings and all("does not support combine_dedup" in w for w in warnings)
    separate = op.Sm100MegaMoENvfp4Runner(local_rank=0, output_dtype="torch.bfloat16", **problem)
    assert separate.get_valid_tactics(inputs, None)[0] == measured
    assert fused.unique_id() != separate.unique_id()


def _key(op: types.ModuleType, model: str, ep: int, capacity: int, **overrides: object) -> tuple:
    values = dict(
        _problem(op, 107, model, ep, capacity), sm_version=107, output_dtype="torch.bfloat16"
    )
    values.update(overrides)
    return op._megamoe_problem_key(combine_format="bf16", **values)


def _rows_rule(op: types.ModuleType, topk: int, capacity: int) -> tuple:
    """The rows-per-rank rule's non-dedup prefill tactic."""
    if capacity * topk <= op._SM107_PREFILL_TWO_WARPGROUP_MIN_ROWS_PER_RANK:
        return op._SM107_PREFILL_TACTIC
    return op._SM107_PREFILL_TWO_WARPGROUP_TACTIC


def test_query_sizes_exactly_the_offered_tactics(
    op: types.ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Tuning and workspace sizing share one offered list per runner configuration: the query sizes
    the maximum over exactly the tactics get_valid_tactics offers to a helper-free launch and to a
    load-balanced one (whose default differs where combine dedup needs a helper-free launch, and
    whose SM107 candidates also take token_tile READY granularity when tuned), plus an SM100 / SM103
    dedup default's no-dedup form."""
    fields = ("mma_tiler_mnk", "cluster_shape_mnk", "schedule_policy", "token_back_mode")
    fields += ("combine_dedup", "epilogue_warpgroups", "non_ubulk_fc2_store", "flag_batch")

    def sizes(kernel: _Kernel) -> tuple[int, int]:
        merged = {**kernel.problem, **kernel.implementation}
        text = repr([merged.get(name) for name in fields])
        return 384, 64 * (sum(map(ord, text)) % 9973)

    monkeypatch.setattr(_Kernel, "get_workspace_sizes", sizes)
    cases = (
        (107, "deepseek_v4_1_flash", 16, 4096),  # dedup default past EP8: two launch variants
        (107, "glm_5_2", 4, 8192),  # dedup default at EP4
        (107, "kimi_k3_1_pro", 8, 4096),  # plain default
        (107, "glm_5_2", 16, 16384),  # shape row
        (103, "deepseek_v4_1_flash", 4, 4096),  # Blackwell, dedup members offered
        (100, "deepseek_v4_pro", 16, 8192),  # Blackwell past EP8, no dedup member
        (107, "deepseek_v4_1_flash", 4, 32),  # in-kernel FC2 reduce: curated non-bulk members
        (107, "deepseek_v4_pro", 4, 128),  # generation phase, no dedup: token_tile when tuned
        (103, "deepseek_v4_1_flash", 4, 256),  # helper-free shape row; the rule under load balance
        (100, "deepseek_v4_1_flash", 4, 32768),  # SM100 dedup shape row and its no-dedup form
    )
    for sm, model, ep, capacity in cases:
        op._MEGAMOE_OFFERED_TACTICS_CACHE.clear()
        problem = _problem(op, sm, model, ep, capacity)
        runner = _runner(op, monkeypatch, problem, sm)
        key = runner._tactic_lookup_key()
        offered = runner.get_valid_tactics(
            [SimpleNamespace(shape=(capacity, problem["hidden_size"]))], None
        )
        assert tuple(offered) == op._megamoe_offered_tactics(key, build=runner._build_kernel_once)
        assert offered[0] == op._default_megamoe_tactic_for_key(key, num_tokens=capacity)
        variants = op._megamoe_launch_variant_keys(key)
        assert len(variants) == (2 if offered[0][11] else 1), (sm, model, ep, capacity)
        tuned_variants = op._megamoe_launch_variant_keys(key, tuning=True)
        assert len(tuned_variants) == 2
        tactics = [
            t
            for k in tuned_variants
            for t in op._megamoe_offered_tactics(k, build=runner._build_kernel_once)
        ]
        # Whatever the variant rule, a load-balanced launch tunes nothing the query did not size.
        helper_runner = op.Sm100MegaMoENvfp4Runner(
            local_rank=0, output_dtype="torch.bfloat16", helper_expert_count=1, **problem
        )
        helper_offered = helper_runner.get_valid_tactics(
            [SimpleNamespace(shape=(capacity, problem["hidden_size"]))], None
        )
        assert {repr(t) for t in (*offered, *helper_offered)} <= {repr(t) for t in tactics}, (
            sm,
            model,
            ep,
            capacity,
        )
        # An SM100 / SM103 dedup default also sizes its no-dedup form, which a runner with the fused
        # shared expert (refused dedup) runs.
        plain = []
        if offered[0][11] and sm in (100, 103):
            plain = [op._megamoe_without_combine_dedup(offered[0])]
        expected = max(sizes(runner._build_kernel_once(t))[1] for t in (*tactics, *plain))
        query = {k: v for k, v in problem.items() if k != "in_kernel_fc2_reduce"}
        query["in_kernel_fc2_reduce"] = problem["in_kernel_fc2_reduce"]
        assert (
            op.query_megamoe_kernel_properties(**query, tactic_autotune=True).shared_workspace_bytes
            == expected
        )
        defaults = [
            op._megamoe_offered_tactics(k, build=runner._build_kernel_once)[0] for k in variants
        ]
        untuned = max(sizes(runner._build_kernel_once(t))[1] for t in (*defaults, *plain))
        assert op.query_megamoe_kernel_properties(**query).shared_workspace_bytes == untuned


def test_query_tries_each_tactic_once(
    op: types.ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The workspace query tries each tactic once: the offered list resolves a refused default and
    the probe is that resolution, a shortlist member refused for one launch variant is not tried
    again for the other, and a query on a warm offered-list cache does not retry a refused default."""
    tried, warnings = [], []
    refused = {("decode", 22), ("grouped", 512)}
    init = _Kernel.__init__

    def counting_init(self, problem: dict, implementation: dict) -> None:
        schedule = tuple(implementation["schedule_policy"])
        tried.append((type(self).__name__, repr(sorted(implementation.items(), key=str))))
        if schedule in refused:
            raise ValueError(f"{schedule} refused here")
        init(self, problem, implementation)

    monkeypatch.setattr(_Kernel, "__init__", counting_init)
    monkeypatch.setattr(op.logger, "warning_once", lambda msg, *, key: warnings.append(msg))
    monkeypatch.setattr(op, "_MEGAMOE_OFFERED_TACTICS_CACHE", {})

    # A refused decode default (the generation-phase kernel) runs its generic-kernel twin.
    problem = _problem(op, 107, "deepseek_v4_pro", 4, 128)
    for tactic_autotune, warm in ((False, False), (True, False), (False, True)):
        tried.clear()
        warnings.clear()
        direct = op.query_megamoe_kernel_properties(
            **problem, tactic_autotune=tactic_autotune
        ).supports_direct_inputs
        assert not direct
        assert len(tried) == len(set(tried)), tried
        genphase_default = sum(
            1 for kind, impl in tried if kind == "_GenphaseKernel" and "'decode', 22" in impl
        )
        assert genphase_default == (0 if warm else 1)
        # A tuned query also resolves the load-balanced launch's default, under its own key.
        assert len(warnings) == (0 if warm else 2 if tactic_autotune else 1)
    # A dedup key past EP8 sizes two launch variants; the grouped shortlist member of both is tried
    # once and dropped from both (the load-balanced variant also tries token_tile candidates).
    problem = _problem(op, 107, "deepseek_v4_1_flash", 16, 4096)
    tried.clear()
    op.query_megamoe_kernel_properties(**problem, tactic_autotune=True)
    assert len(tried) == len(set(tried)), tried
    expert_grouped = [
        impl for _, impl in tried if "'grouped', 512" in impl and "'token_tile'" not in impl
    ]
    assert len(expert_grouped) == 1


def test_glm52_prefill_defaults(op: types.ModuleType) -> None:
    """GLM 5.2 high throughput (top-k weights at FC1) runs its prefill buckets on the shared runner:
    combine dedup at DEP4, and at DEP16 its shape row inside the row's spans (4096-32768 tokens per
    rank), the rule outside them."""

    def default(ep: int, capacity: int) -> tuple:
        return op._default_megamoe_tactic_for_key(
            _key(op, "glm_5_2", ep, capacity), num_tokens=capacity
        )

    ((ep16_row, spans),) = op._SM107_PREFILL_SHAPE_TACTICS.values()
    assert spans == ((4096, 32768),)
    for capacity in (2048, 4096, 8192, 16384, 32768):
        assert default(4, capacity) == op._SM107_PREFILL_COMBINE_DEDUP_TACTIC, capacity
        expected = ep16_row if capacity >= 4096 else _rows_rule(op, 8, capacity)
        assert default(16, capacity) == expected, capacity
    for capacity in (4095, 32769):
        assert default(16, capacity) == _rows_rule(op, 8, capacity), capacity
    for capacity in (4096, 4097, 32768):
        assert default(16, capacity) == ep16_row, capacity
    # The row is keyed on the whole shape: EP8 (32 experts per rank) keeps the rule.
    assert default(8, 4096) == op._SM107_PREFILL_COMBINE_DEDUP_TACTIC


def test_ep16_dedup_takes_the_allowlisted_shapes_only(op: types.ModuleType) -> None:
    """Past EP8 combine dedup is an allowlist: DSv4.1-Flash at EP16 from 4096 to 16384 tokens per
    rank; not at 32768, and not DSv4-Pro. Default, shortlist and workspace sizing share one
    predicate, so nothing else sizes a dedup workspace."""
    dedup = op._SM107_PREFILL_COMBINE_DEDUP_TACTIC
    flash = "deepseek_v4_1_flash"

    def check(key: tuple, capacity: int, wanted: bool) -> None:
        assert op._sm107_combine_dedup_allowed(key) is wanted, (key, capacity)
        default = op._default_megamoe_tactic_for_key(key, num_tokens=capacity)
        assert default[11] is wanted, (key, capacity)
        assert (dedup in op._megamoe_shortlist_for_key(key)) is (wanted and key[1] > 8)

    for capacity in (4096, 8192, 16384):
        check(_key(op, flash, 16, capacity), capacity, True)
        check(_key(op, flash, 16, capacity, swiglu_alpha=1.0, swiglu_beta=0.0), capacity, True)
    # Outside the measured span: below 4096 and just above 16384.
    for capacity in (2048, 4095, 16385, 20000, 32768):
        check(_key(op, flash, 16, capacity), capacity, False)
    for capacity in (4096, 16384):
        # A changed clamp, helper experts, another FC1-top-k shape, DSv4-Pro and GLM 5.2 at EP16.
        check(_key(op, flash, 16, capacity, gate_up_clamp=7.0), capacity, False)
        check(_key(op, flash, 16, capacity, helper_expert_count=2), capacity, False)
        check(_key(op, flash, 16, capacity, hidden_size=4096), capacity, False)
        check(_key(op, "deepseek_v4_pro", 16, capacity), capacity, False)
        check(_key(op, "glm_5_2", 16, capacity), capacity, False)
        # EP8 and below keep dedup for every top-k-at-FC1 shape without helpers.
        check(_key(op, "deepseek_v4_pro", 8, capacity), capacity, True)
        check(_key(op, flash, 8, capacity, hidden_size=4096), capacity, True)
        check(_key(op, flash, 8, capacity, helper_expert_count=2), capacity, False)
    pro = _key(op, "deepseek_v4_pro", 16, 16384)
    assert op._default_megamoe_tactic_for_key(pro, num_tokens=16384) == _rows_rule(op, 6, 16384)


_SM107_BELOW_4096 = [32, 64, 128, 192, 256, 384, 512, 1024]


@pytest.mark.parametrize(
    "sm_version,cap,ladder",
    [
        (107, 0, _SM107_BELOW_4096 + [4096]),
        (107, 8192, _SM107_BELOW_4096 + [4096, 8192]),
        (107, 16384, _SM107_BELOW_4096 + [4096, 16384]),
        (107, 16385, _SM107_BELOW_4096 + [4096, 16385]),
        (107, 20000, _SM107_BELOW_4096 + [4096, 20000]),
        (107, 32767, _SM107_BELOW_4096 + [4096, 32767]),
        (107, 32768, _SM107_BELOW_4096 + [4096, 16384, 32768]),
        (107, 65536, _SM107_BELOW_4096 + [4096, 16384, 65536]),
        (100, 65536, [256, 1024, 4096, 65536]),
        (103, 32768, [256, 1024, 4096, 32768]),
    ],
)
def test_the_16384_rung_joins_caps_of_32768_and_above(
    op: types.ModuleType, sm_version: int, cap: int, ladder: list
) -> None:
    """The ladder is the architecture's rungs below the cap, then the cap; only SM107 caps of at
    least 32768 (the cap the rung was measured with) take the 16384 prefill rung. The partial-fill
    workload lies in the window above the cap's lower rung."""
    assert op.megamoe_ladder(sm_version, cap) == ladder
    tokens = op.megamoe_partial_fill_tokens(sm_version, ladder[-1])
    assert ladder[-2] < tokens <= ladder[-1]


def test_the_ladder_plan_drops_rungs_that_would_grow_the_tmp_buffer(
    op: types.ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every MegaMoE ladder allocator plans its buckets here: a rung whose launches take more tmp
    buffer than the cap's leaves the ladder, the cap always stays, the order is the ladder's, the
    kept buckets carry their kernels' properties, and the largest kept bucket's tmp size is noted
    for the device."""
    noted = []
    monkeypatch.setattr(op, "note_megamoe_tmp_arena_bytes", lambda *args: noted.append(args))
    ladder = op.megamoe_ladder(107, 32768)
    tmp = {bucket: 0 for bucket in ladder} | {4096: 5, 16384: 21, 32768: 12}
    queried = []

    def query(bucket: int):
        queried.append(bucket)
        return op.MegaMoeKernelProperties(100 + bucket, bucket <= 1024, bucket >= 4096, tmp[bucket])

    plan = op.plan_megamoe_ladder(ladder, query, "cuda:0")
    kept = [bucket for bucket in ladder if bucket != 16384]
    assert queried == ladder
    assert plan.buckets == kept and plan.dropped == [16384]
    assert plan.shared_workspace_bytes == {bucket: 100 + bucket for bucket in kept}
    assert plan.direct_input_buckets == [bucket for bucket in kept if bucket <= 1024]
    assert plan.padding_drop_buckets == [bucket for bucket in kept if bucket >= 4096]
    assert plan.tmp_bytes == 12 and noted == [(12, "cuda:0")]
    # Without tmp buffers nothing is noted and every rung stays.
    noted.clear()
    plan = op.plan_megamoe_ladder(
        ladder, lambda bucket: op.MegaMoeKernelProperties(1, False, False), "cuda:0"
    )
    assert plan.buckets == ladder and plan.tmp_bytes == 0 and not noted


def test_unmeasured_prefill_shapes_take_the_rule(op: types.ModuleType) -> None:
    """An SM107 prefill shape outside the measured models (192 experts, top-8, hidden 4096,
    intermediate 1536) takes the region rule from its runner key alone: combine dedup for top-k
    weights at FC1 up to EP8, otherwise the rows-per-rank rule; past EP8 the dedup allowlist does
    not name it. Gen-phase buckets keep the gen-phase table."""

    def key(fc1_topk: bool, ep: int, capacity: int) -> tuple:
        return op._megamoe_problem_key(
            sm_version=107,
            world_size=ep,
            num_topk=8,
            num_experts_per_rank=192 // ep,
            hidden_size=4096,
            intermediate_size_per_partition=1536,
            expand_intermediate_size_per_partition=3072,
            max_tokens_per_rank=capacity,
            output_dtype="torch.bfloat16",
            apply_topk_in_fc1=fc1_topk,
            gate_up_clamp=None,
            situ_beta=None,
            situ_linear_beta=None,
            in_kernel_fc2_reduce=False,
            combine_format="bf16",
        )

    def default(fc1_topk: bool, ep: int, capacity: int) -> tuple:
        return op._default_megamoe_tactic_for_key(key(fc1_topk, ep, capacity), num_tokens=capacity)

    for ep in (4, 8, 16):
        for capacity in (2048, 4096, 8192, 16384, 32768):
            rule = _rows_rule(op, 8, capacity)
            assert default(False, ep, capacity) == rule, (ep, capacity)
            dedup = op._SM107_PREFILL_COMBINE_DEDUP_TACTIC if ep <= 8 else rule
            assert default(True, ep, capacity) == dedup, (ep, capacity)
            op.validate_megamoe_tactic(default(True, ep, capacity), sm_version=107)
    # Gen-phase buckets keep the gen-phase table.
    assert default(False, 8, 512)[3][0] == "decode"


def test_genphase_decode_shortlist_offers_the_n256_tile(
    op: types.ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Up to 6144 rows per rank the gen-phase shortlist offers decode tactics only: its N128 lead-14
    member and the N256 lead-14 tile, which was the best tactic of a 288-expert top-8 shape at EP4 and
    384 tokens per rank. Above 6144 rows the shortlist is unchanged; where the default already is the
    N256 tile, the offered list holds it once."""
    n256 = op._unpack_tactic(op._SM107_N256_LEAD14)
    small = [
        op._unpack_tactic(t)
        for t in op._megamoe_shortlist_for_key(_key(op, "glm_5_3_flash", 4, 384))
    ]
    assert [t[3] for t in small] == [("decode", 14), ("decode", 14)] and small[-1] == n256
    # 512 tokens x top-16 = 8192 rows per rank: the full gen-phase shortlist.
    assert (
        op._megamoe_shortlist_for_key(_key(op, "kimi_k3_1_pro", 4, 512))
        == op._SM107_GENPHASE_SHORTLIST
    )
    for model, ep, capacity in (("glm_5_3_flash", 4, 384), ("deepseek_v4_1_flash", 4, 1024)):
        problem = _problem(op, 107, model, ep, capacity)
        runner = _runner(op, monkeypatch, problem, 107)
        offered = runner.get_valid_tactics(
            [SimpleNamespace(shape=(capacity, problem["hidden_size"]))], None
        )
        assert offered.count(n256) == 1, (model, ep, capacity, offered)
        assert all(t[3][0] == "decode" for t in offered), (model, ep, capacity)


@pytest.mark.parametrize("sm", [107, 100, 103])
@pytest.mark.parametrize("load_balance", [False, True])
def test_load_balanced_keys_also_tune_token_tile_readiness(
    op: types.ModuleType, sm: int, load_balance: bool
) -> None:
    """A load-balanced (helper-expert) key also tunes token_tile READY granularity. On SM107 every
    tuning candidate comes with token_tile too, plus the curated token_tile bases; on SM100 / SM103
    the key adds what load balancing adds to the curated candidates (atomic-counter work ids,
    token_tile READY), each token_tile tactic with its expert-READY twin."""
    key = _key(op, "deepseek_v4_pro", 4, 4096, sm_version=sm, helper_expert_count=int(load_balance))
    members = op._megamoe_tuned_members(key)
    token_tile = [t for t in members if t[10] == "token_tile"]
    assert bool(token_tile) == load_balance
    for tactic in token_tile:
        op.validate_megamoe_tactic(tactic, sm_version=sm)
    if sm == 107 or not load_balance:
        return
    for tactic in token_tile:
        assert (*tactic[:10], "expert", *tactic[11:]) in members
    plain = {repr(op._unpack_tactic(t)) for t in op.enumerate_megamoe_candidate_tactics(4096, sm)}
    added = [
        op._unpack_tactic(t)
        for t in op.enumerate_megamoe_candidate_tactics(4096, sm, load_balance=True)
        if repr(op._unpack_tactic(t)) not in plain
    ]
    assert added and all(t in members for t in added)


def test_in_kernel_reduce_keys_tune_and_size_the_curated_non_bulk_candidates(
    op: types.ModuleType,
) -> None:
    """Under the in-kernel FC2 reduce the tuning candidates are the curated non-bulk tactics, so the
    workspace query sizes over exactly what get_valid_tactics tunes."""
    key = _key(op, "deepseek_v4_1_flash", 4, 32, in_kernel_fc2_reduce=True)
    members = op._megamoe_tuned_members(key)
    assert members and all(not t[6] for t in members)

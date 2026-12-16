# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The construction checks, the load-time plan and the generation worker's step-cost admission planner of the
MiniMax-M3.1-Flash sm_103 DEP ModelCore, CPU only."""

from types import SimpleNamespace

import pytest

from tensorrt_llm._torch.modeling_v2._router_index import NoTarget

try:
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_103__dep import (  # noqa: E501
        admission,
        deployment,
    )
except NoTarget as exc:
    pytest.skip(str(exc), allow_module_level=True)

pytestmark = pytest.mark.cpu_only


def _mapping(world=16, **overrides):
    fields = dict(
        world_size=world,
        tp_size=world,
        moe_ep_size=world,
        moe_tp_size=1,
        pp_size=1,
        cp_size=1,
        enable_attention_dp=True,
        enable_lm_head_tp_in_adp=False,
        rank=3,
    )
    fields.update(overrides)
    return SimpleNamespace(**fields)


class _Mode:
    name = "DSPARK"

    def use_one_engine(self):
        return True

    def is_dspark(self):
        return True


def _sparse(**overrides):
    fields = dict(implementation="msa", indexer_kv_dtype="nvfp4", fuse_qkv_index_projection=True)
    fields.update(overrides)
    return SimpleNamespace(**fields)


def _mismatch(
    mapping=None,
    backend="MEGAMOE_CUTEDSL",
    draft_len=7,
    kv="NVFP4",
    sparse=None,
    capability=(10, 3),
):
    spec = SimpleNamespace(spec_dec_mode=_Mode(), max_draft_len=draft_len)
    return deployment.deployment_mismatch(
        capability, mapping or _mapping(), backend, spec, kv, sparse or _sparse()
    )


@pytest.mark.parametrize("world", [16, 32])
def test_dep16_and_dep32_are_served(world):
    assert deployment.is_dep(_mapping(world))
    assert _mismatch(_mapping(world)) is None


@pytest.mark.parametrize(
    "kwargs, reason",
    [
        (dict(capability=(10, 7)), "compute capability (10, 7)"),
        (dict(mapping=_mapping(8)), "is not DEP16 or DEP32"),
        (dict(mapping=_mapping(16, enable_lm_head_tp_in_adp=True)), "enable_lm_head_tp_in_adp"),
        (dict(backend="CUTLASS"), "moe_backend CUTLASS"),
        (dict(draft_len=3), "max_draft_len 3"),
        (dict(kv="FP8"), "KV cache FP8"),
        (dict(sparse=_sparse(indexer_kv_dtype="fp8")), "indexer_kv_dtype fp8"),
        (dict(sparse=_sparse(fuse_qkv_index_projection=False)), "fuse_qkv_index_projection"),
        (dict(sparse=_sparse(implementation="triton")), "implementation triton"),
    ],
)
def test_other_deployments_name_the_unmet_requirement(kwargs, reason):
    mismatch = _mismatch(**kwargs)
    assert mismatch is not None and reason in mismatch


def _layer(identity=None, scheduler="FUSED_COMM"):
    if identity is None:
        return SimpleNamespace(block_sparse_moe=None)

    class _Impl:
        descriptor = SimpleNamespace(identity=identity)

    backend = _Impl()
    backend.scheduler_kind = scheduler
    return SimpleNamespace(
        block_sparse_moe=SimpleNamespace(experts=SimpleNamespace(backend=backend))
    )


def test_every_moe_layer_must_run_megamoe_with_fused_communication():
    layers = [_layer(deployment.MOE_IDENTITY), _layer(deployment.MOE_IDENTITY)]
    assert deployment.moe_identity_refusals(layers, [0, 1], "FUSED_COMM") == []
    layers[1] = _layer("trtllm.cutlass.nvfp4")
    refused = deployment.moe_identity_refusals(layers, [0, 1], "FUSED_COMM")
    assert len(refused) == 1 and refused[0].startswith("layer 1:")
    assert deployment.moe_identity_refusals([_layer()], [0], "FUSED_COMM") == [
        "layer 0: no MoE on a layer the config makes MoE"
    ]
    layers[1] = _layer(deployment.MOE_IDENTITY, scheduler="CHUNKED")
    refused = deployment.moe_identity_refusals(layers, [0, 1], "FUSED_COMM")
    assert len(refused) == 1 and "scheduler CHUNKED" in refused[0]


@pytest.mark.parametrize(
    "world, batch, moe_tokens, max_tokens, rows, experts, cap",
    [
        (16, 24, 201, 2048, 192, 8, 201),
        (32, 8, 64, 2048, 64, 4, 64),
        (16, 8, 201, 64, 64, 8, 64),
        (16, 8, 0, 64, 64, 8, 64),
    ],
)
def test_plan_derives_the_step_sizes(world, batch, moe_tokens, max_tokens, rows, experts, cap):
    plan = deployment.DepPlan(
        world_size=world,
        rank=0,
        max_batch_size=batch,
        max_draft_len=7,
        max_num_tokens=max_tokens,
        moe_max_num_tokens=moe_tokens,
        cuda_graph_batch_sizes=tuple(range(1, batch + 1)),
    )
    assert plan.rows_per_step == rows
    assert plan.experts_per_rank == experts
    assert plan.megamoe_per_rank_cap == cap


@pytest.mark.parametrize("cap, refused", [(2048, False), (2049, True), (0, True)])
def test_the_megamoe_cap_fits_one_router_data_cta(cap, refused):
    reason = deployment.megamoe_cap_refusal(cap, 8)
    assert (reason is not None) is refused
    if refused:
        assert "at most 2048" in reason


# -- step-cost admission -----------------------------------------------------------------------------------------------

T = admission.STEP_COST_ROW_TOKENS


def _plan(tokens, rank_tokens, rank_requests, *, forced=None, slots=24, max_new=64, groups=None):
    return admission.DepStepCostPlanner().plan(
        candidate_tokens=tokens,
        candidate_forced=forced or [False] * len(tokens),
        rank_tokens=rank_tokens,
        rank_num_requests=rank_requests,
        max_requests_per_rank=slots,
        max_new_requests=max_new,
        candidate_groups=groups or [0] * len(tokens),
    )


def test_a_request_avoids_raising_the_busiest_rank():
    # Rank 0 holds the most requests and rank 1 the most KV: a small request goes to rank 2, which raises neither.
    assert _plan([1000], [10_000, 900_000, 20_000], [5, 3, 3]) == [(0, 2)]


def test_a_large_request_prefers_a_count_rise_over_a_larger_kv_rise():
    # Every rank holds 2 requests. Rank 0 is at the KV maximum; adding 2T tokens to rank 1 raises the maximum by
    # about 2T, adding them to rank 0 raises it by 2T too, so the tie goes to the lower tokens + T x requests.
    plan = _plan([2 * T], [3 * T, 0], [2, 2])
    assert plan == [(0, 1)]


def test_requests_are_placed_largest_first_and_spread():
    plan = _plan([10, 30_000, 20_000, 40_000], [0, 0], [0, 0])
    assert [idx for idx, _ in plan] == [3, 1, 2, 0]
    ranks = [rank for _, rank in plan]
    assert sorted(ranks.count(r) for r in (0, 1)) == [2, 2]


def test_the_soft_cap_bounds_each_rank_and_forced_requests_come_first():
    plan = _plan([5, 6, 7], [0, 0], [3, 0], forced=[False, False, True], max_new=2)
    assert {idx for idx, _ in plan} == {2, 0}
    assert all(rank == 1 for _, rank in plan)
    # A rank with no free slot takes nothing.
    assert _plan([5], [0], [24]) == []


def _request(request_id, prompt, generated):
    return SimpleNamespace(
        py_request_id=request_id,
        py_orig_prompt_len=prompt,
        max_beam_num_tokens=prompt + generated,
    )


def _ready_planner(completion_tokens=1):
    planner = admission.DepStepCostPlanner()
    bucket = admission.length_bucket(completion_tokens)
    planner._prior.add([bucket] * admission.LIFE_MIN_COMPLETIONS)
    planner._prior.refresh()
    return planner


def _payloads(num_ranks, valid=1):
    projection = [0] * (2 * len(admission.LIFE_HORIZONS))
    left = [0] * (len(admission.LIFE_EDGES) + 1)
    return [projection + [valid] + left for _ in range(num_ranks)]


def test_the_rank_payload_has_a_fixed_width_and_counts_finished_requests_per_length_bucket():
    planner = admission.DepStepCostPlanner()
    first = planner.rank_payload([_request(1, 100, 10), _request(2, 200, 3000)])
    second = planner.rank_payload([_request(2, 200, 3001)])
    assert len(first) == len(second) == admission.PAYLOAD_INTS
    left = second[2 * len(admission.LIFE_HORIZONS) + 1 :]
    assert left[admission.length_bucket(10)] == 1 and sum(left) == 1
    # Before the prior is ready the projection is zeros and flagged invalid.
    assert second[: 2 * len(admission.LIFE_HORIZONS) + 1] == [0] * (
        2 * len(admission.LIFE_HORIZONS) + 1
    )


def test_the_prior_learns_from_every_ranks_completions_once():
    planner = admission.DepStepCostPlanner()
    left = [0] * (len(admission.LIFE_EDGES) + 1)
    left[admission.length_bucket(500)] = admission.LIFE_MIN_COMPLETIONS
    payload = [0] * (2 * len(admission.LIFE_HORIZONS)) + [0] + left
    kwargs = dict(
        candidate_tokens=[5],
        candidate_forced=[False],
        rank_tokens=[0, 0],
        rank_num_requests=[0, 0],
        max_requests_per_rank=8,
        max_new_requests=1,
        candidate_groups=[0],
    )
    planner.plan(rank_payloads=[payload, _payloads(1, 0)[0]], **kwargs)
    assert planner._prior.completions == admission.LIFE_MIN_COMPLETIONS
    assert planner._prior.table is not None
    # The same cumulative counts again add nothing.
    planner.plan(rank_payloads=[payload, _payloads(1, 0)[0]], **kwargs)
    assert planner._prior.completions == admission.LIFE_MIN_COMPLETIONS
    # Every completion was 432..512 tokens long: a new request surely outlives 64 more tokens and surely not 512.
    assert planner._prior.table[0][0] == admission.LIFE_UNIT
    assert planner._prior.table[0][admission.LIFE_HORIZONS.index(512)] == 0
    projection = planner.rank_payload([_request(7, 1000, 1)])
    assert projection[2 * len(admission.LIFE_HORIZONS)] == 1


def test_without_a_ready_prior_the_plan_is_the_step_cost_plan():
    planner = admission.DepStepCostPlanner()
    args = dict(
        candidate_tokens=[1000, 30_000, 7],
        candidate_forced=[False] * 3,
        rank_tokens=[10_000, 900_000, 20_000],
        rank_num_requests=[5, 3, 3],
        max_requests_per_rank=24,
        max_new_requests=64,
        candidate_groups=[0] * 3,
    )
    assert planner.plan(rank_payloads=_payloads(3, 0), **args) == _plan(
        [1000, 30_000, 7], [10_000, 900_000, 20_000], [5, 3, 3]
    )


def test_the_age_rule_weighs_the_ranks_expected_life():
    # Two ranks equal now; rank 0 expects more requests at every horizon, so the new request goes to rank 1.
    survival = (512,) * len(admission.LIFE_HORIZONS)
    k = len(admission.LIFE_HORIZONS)
    life_requests = [[4 * admission.LIFE_UNIT] * k, [admission.LIFE_UNIT] * k]
    life_tokens = [[0] * k, [0] * k]
    rank = admission.step_cost_age_rank(
        [0, 1], [4, 4], [0, 0], 10, survival, life_requests, life_tokens
    )
    assert rank == 1


def test_age_best_fit_breaks_ties_by_fewest_requests_at_32_ranks_only():
    # All completions were 1 token long: no request outlives any horizon, so only the rise now counts. Ranks 0 and 1
    # both stay under the maxima (rank 2's requests, rank 3's KV); the step cost's tie-break picks rank 0 (least
    # tokens + T x requests), best fit picks rank 1 (fewest requests).
    def run(num_ranks):
        rank_requests = [3, 2, 5, 0] + [5] * (num_ranks - 4)
        rank_tokens = [0, 2 * T, 0, 10 * T] + [10 * T] * (num_ranks - 4)
        return _ready_planner().plan(
            candidate_tokens=[1000],
            candidate_forced=[False],
            rank_tokens=rank_tokens,
            rank_num_requests=rank_requests,
            max_requests_per_rank=24,
            max_new_requests=1,
            candidate_groups=[0],
            rank_payloads=_payloads(num_ranks),
        )

    assert run(16) == [(0, 0)]
    assert run(32) == [(0, 1)]

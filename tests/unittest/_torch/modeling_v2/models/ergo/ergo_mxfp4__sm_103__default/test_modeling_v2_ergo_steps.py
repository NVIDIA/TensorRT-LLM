# SPDX-FileCopyrightText: Copyright (c) 2026-2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests of the host-side steps of the Ergo ModelCore.

The kernels of the forward need a GPU. The bookkeeping around them does not, and a mistake in
it computes a plausible wrong answer instead of failing:

* `_rows_per_generation`: the query rows of a generation request, which the attention op is
  told;
* `_dp_sizes`: the row count of every rank that the attention-DP round trip is told;
* `_moe_feed_forward`: the split of a step's rows into expert calls of at most
  `_MOE_MAX_ROWS` rows, and how the calls are joined again;
* `_build_dspark`: the drafter's config is completed before the engine builds the drafter.

The ModelCore is built on CPU at a small config. Its ops, its collectives and the engine's
DSpark builders are replaced by stand-ins. No GPU, no checkpoint.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

import tensorrt_llm._torch.speculative as speculative
from tensorrt_llm._torch.configs import ErgoConfig
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modeling_v2.models.ergo import core as modeling
from tensorrt_llm._torch.modeling_v2.models.ergo.context_plan import Limits, plan_context
from tensorrt_llm._torch.modeling_v2.models.ergo.ops.attention.context_scratch import (
    PreparedScratchGroup,
    plan_groups,
)
from tensorrt_llm._torch.modeling_v2.models.ergo.ops.attention.mixed_kv_append import ContextRows
from tensorrt_llm.mapping import Mapping

pytestmark = pytest.mark.cpu_only

# Attention TP over four and eight ranks, the experts over an EP group of every rank.
_TEP4 = dict(world_size=4, tp_size=4, moe_ep_size=4, moe_tp_size=1)
_TEP8 = dict(world_size=8, tp_size=8, moe_ep_size=8, moe_tp_size=1)
# Attention DP: every rank holds its own requests.
_DEP4 = dict(_TEP4, enable_attention_dp=True)
_DEP8 = dict(_TEP8, enable_attention_dp=True)
_DEP16 = dict(world_size=16, tp_size=16, moe_ep_size=16, moe_tp_size=1, enable_attention_dp=True)


def test_context_page_tables_use_allocated_capacity():
    """Both planners pack two calls into six live pages of an eight-page scratch plane."""
    limits = Limits(
        query_heads=16,
        sms=32,
        scratch_pages=8,
        max_sequence=70,
        max_requests=3,
        max_query_tokens=15,
    )
    rows = (ContextRows(0, 5, 70), ContextRows(5, 9, 15), ContextRows(14, 1, 33))
    plan = plan_context(limits, [r.count for r in rows], [r.kv_length for r in rows])
    arena = torch.empty(plan.table_words, dtype=torch.int32)
    tables = plan.pack_tables(arena, torch.arange(limits.scratch_pages, dtype=torch.int32))
    (group,) = plan_groups(rows, frozenset(), limits.scratch_pages, limits.sms)
    scratch = PreparedScratchGroup.prepare(group, torch.device("cpu"))
    expected = [
        [[[0, 1, 2, 2], [8, 9, 10, 10]], [[3, 3, 3, 3], [11, 11, 11, 11]]],
        [[[4, 5, 5, 5], [12, 13, 13, 13]]],
    ]
    for table, call, ids in zip(tables, scratch.calls, expected, strict=True):
        assert table.tolist() == call.table.tolist() == ids
        assert table.untyped_storage().data_ptr() == arena.data_ptr()
        assert call.table.untyped_storage().data_ptr() == scratch.gather.data_ptr()

    (oversized,) = plan_groups(rows, frozenset(), 2**31 - 2, limits.sms)
    with pytest.raises(ValueError, match="int32"):
        PreparedScratchGroup.prepare(oversized, torch.device("cpu"))


def _config() -> ErgoConfig:
    """One dense layer and two MoE layers, with widths that split over 4, 8 and 16 ranks."""
    return ErgoConfig(
        architectures=["ErgoForCausalLM"],
        num_hidden_layers=3,
        num_dense_blocks=1,
        hidden_size=64,
        head_dim=8,
        num_attention_heads=24,
        num_key_value_heads=8,
        global_attention_every_n_layers=4,
        local_attention_window=512,
        rope_theta=1000000.0,
        rms_norm_eps=1e-12,
        num_experts=16,
        num_experts_per_tok=2,
        moe_intermediate_size=96,
        shared_intermediate_size=24,
        first_dense_intermediate_size=40,
        moe_routed_scaling_factor=2.8284271247461903,
        vocab_size=43,
    )


def _model_config(layout: dict, rank: int = 0) -> ModelConfig:
    return ModelConfig(pretrained_config=_config(), mapping=Mapping(**dict(layout, rank=rank)))


def _core(layout: dict, rank: int = 0) -> modeling.ErgoDecoder:
    """The ModelCore of rank `rank` of `layout`, its weights declared and left unset."""
    return modeling.ErgoDecoder(_model_config(layout, rank))


# --- rows of a generation request


def _step(contexts=(), generations=()) -> SimpleNamespace:
    """The host integers of a step's attention metadata that `_rows_per_generation` reads.

    `contexts` and `generations` are the query rows of each context request and of each
    generation request of the step.
    """
    return SimpleNamespace(
        num_seqs=len(contexts) + len(generations),
        num_contexts=len(contexts),
        num_tokens=sum(contexts) + sum(generations),
        num_ctx_tokens=sum(contexts),
    )


# A step under speculative decoding carries spec metadata. Only its presence is read.
_SPEC_METADATA = object()


@pytest.mark.parametrize(
    "contexts, generations",
    [((), (1, 1, 1)), ((40,), (1, 1)), ((7, 300), ()), ((), ())],
    ids=["generation", "mixed", "context", "no-requests"],
)
def test_a_generation_request_is_one_row_without_speculative_decoding(contexts, generations):
    """The rows of the context requests of a mixed step are not counted."""
    assert modeling._rows_per_generation(_step(contexts, generations), None) == 1


@pytest.mark.parametrize(
    "contexts, generations, rows",
    [((), (9, 9, 9), 9), ((120, 33), (9, 9), 9), ((), (1, 1), 1), ((50,), (), 1)],
    ids=["generation", "mixed", "nothing-drafted", "context"],
)
def test_speculative_decoding_adds_the_draft_tokens_of_a_request(contexts, generations, rows):
    """A request verifies its anchor and its draft tokens: nine rows at eight draft tokens."""
    assert modeling._rows_per_generation(_step(contexts, generations), _SPEC_METADATA) == rows


def test_generation_rows_that_do_not_divide_over_the_requests_are_refused():
    """The attention op takes one row count for every generation request of the step."""
    with pytest.raises(AssertionError, match="do not divide"):
        modeling._rows_per_generation(_step(generations=(9, 4)), _SPEC_METADATA)


def test_several_rows_a_request_without_speculative_decoding_are_refused():
    with pytest.raises(AssertionError, match="without speculative decoding"):
        modeling._rows_per_generation(_step(contexts=(12,), generations=(9, 9)), None)


def test_target_setup_reports_peer_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    from tensorrt_llm._torch.distributed.mnnvl_memory import TpMnnvlMemory

    comm = MagicMock()
    comm.allgather.return_value = [None, "MemoryError: workspace", None, None]
    monkeypatch.setattr(TpMnnvlMemory, "get_comm", lambda mapping: comm)
    core = MagicMock(model_config=_model_config(_TEP4))
    core.w["final_norm"].is_cuda = True
    with pytest.raises(RuntimeError, match="rank 1: MemoryError: workspace"):
        with modeling._TargetSetup(core):
            pass
    comm.allgather.assert_called_once_with(None)


# --- the row counts of the ranks under attention DP


def _counts(counts) -> SimpleNamespace:
    """The metadata field `_dp_sizes` reads: the token count of every rank."""
    return SimpleNamespace(all_rank_num_tokens=counts)


@pytest.mark.parametrize(
    "layout, counts, uniform",
    [
        (_DEP4, [6, 6, 6, 6], True),
        (_DEP4, [5, 9, 0, 7], False),
        (_DEP4, [0, 0, 0, 0], True),
        (_DEP8, [3, 1, 4, 1, 5, 9, 2, 6], False),
        (_DEP16, [20] + [0] * 15, False),
    ],
    ids=["equal", "uneven", "no-tokens", "eight-ranks", "one-busy-rank-of-sixteen"],
)
def test_attention_dp_names_the_counts_only_when_they_differ(layout, counts, uniform):
    """Equal counts take the collectives' uniform form, as every captured decode step does."""
    for rank, count in enumerate(counts):
        sizes = _core(layout, rank)._dp_sizes(_counts(counts), count)
        assert sizes == (None if uniform else counts), rank


@pytest.mark.parametrize("layout", [_TEP4, _TEP8], ids=["tep4", "tep8"])
def test_attention_tp_has_no_counts(layout):
    """Every rank holds every token, and the metadata carries no per-rank counts."""
    assert _core(layout, 1)._dp_sizes(_counts(None), 37) is None


@pytest.mark.parametrize("counts", [[4, 4, 4], [4, 4, 4, 4, 4]], ids=["three", "five"])
def test_counts_for_another_number_of_ranks_are_refused(counts):
    with pytest.raises(AssertionError, match="entries for 4 ranks"):
        _core(_DEP4, 2)._dp_sizes(_counts(counts), 4)


def test_a_count_that_is_not_this_ranks_rows_is_refused():
    """The collectives would gather a split the ranks do not agree on."""
    with pytest.raises(AssertionError, match="all_rank_num_tokens says 7"):
        _core(_DEP4, 2)._dp_sizes(_counts([4, 4, 7, 4]), 4)


# --- the split of a step's rows into expert calls

# A row is `[row number, rank that holds it, kind]` in fp32, which is exact for these integers.
# The stand-ins carry the first two through and set the kind, so the outputs say which input
# rows they are and which path they took.
_INPUT, _SHARED, _ROUTED = 0.0, 1.0, 2.0
_BOUND = modeling._MOE_MAX_ROWS


def _rows(count: int, rank: int, kind: float = _INPUT) -> torch.Tensor:
    rows = torch.empty(count, 3)
    rows[:, 0] = torch.arange(count)
    rows[:, 1] = rank
    rows[:, 2] = kind
    return rows


def _as(kind: float, rows: torch.Tensor) -> torch.Tensor:
    out = rows.clone()
    out[:, 2] = kind
    return out


class _MoeStandIns:
    """Stand-ins for every op and collective of `_moe_feed_forward`, on rank `rank`.

    `calls` lists the rows of each expert call. `gathered` is what the all-gather returned.
    """

    def __init__(self, monkeypatch, rank: int):
        self.rank = rank
        self.calls: list[torch.Tensor] = []
        self.gathered: torch.Tensor | None = None
        # The projections keep their rows; the activation marks the shared expert's path.
        monkeypatch.setattr(
            modeling, "ergo_mm", lambda x, weight, small_rows, captured, enable_pdl: x
        )
        monkeypatch.setattr(modeling, "ergo_relu2", lambda x: _as(_SHARED, x))
        # The router's logits, ids and weights are the rows themselves.
        monkeypatch.setattr(modeling, "ergo_router_logits", lambda x, weight, dot_rows: x)
        monkeypatch.setattr(modeling, "ergo_router", lambda logits, *args: (logits.long(), logits))
        monkeypatch.setattr(modeling, "ergo_mxfp4_experts", self._experts)
        monkeypatch.setattr(modeling, "allgather", self._allgather)
        monkeypatch.setattr(modeling, "reducescatter", self._reducescatter)
        monkeypatch.setattr(
            modeling, "ergo_feed_forward_join", lambda routed, shared, *args: (routed, shared)
        )
        # The sum over the TP group, as a rank sees it when the other ranks add nothing.
        monkeypatch.setattr(modeling, "_tp_sum", lambda core: lambda x: x)

    def _experts(self, x, ids, weights, *operands):
        assert torch.equal(ids, x.long()), "a call's ids are not those of its rows"
        assert torch.equal(weights, x), "a call's weights are not those of its rows"
        self.calls.append(x)
        out = _as(_ROUTED, x)
        append, _enable_pdl = operands[-2:]
        if append is None:
            return out
        # The entry writes `append` behind its sums, a row for each of its tokens.
        assert append.shape[0] == x.shape[0]
        return torch.cat([out, append])

    def _allgather(self, x, sizes, group, process_group):
        """Every rank's block in rank order: this rank's is `x`, the others carry their rank."""
        counts = [x.shape[0]] * len(group) if sizes is None else sizes
        assert counts[self.rank] == x.shape[0]
        blocks = [x if rank == self.rank else _rows(counts[rank], rank) for rank in group]
        self.gathered = torch.cat(blocks)
        return self.gathered

    def _reducescatter(self, x, sizes, group, process_group):
        """This rank's block of the summed rows."""
        counts = [x.shape[0] // len(group)] * len(group) if sizes is None else sizes
        assert sum(counts) == x.shape[0]
        start = sum(counts[: self.rank])
        return x[start : start + counts[self.rank]]


def _moe_feed_forward(core, tokens: int, dp_sizes: list[int] | None):
    """Run the first MoE layer's feed-forward on `tokens` rows of this rank.

    Returns the input rows and the routed and shared rows the residual join is given.
    """
    core.prepare_targets()
    target = core._prefill
    x = _rows(tokens, core.rank)
    routed, shared = target._moe_feed_forward(
        target._layers[1], x, torch.zeros(tokens, 3), target._next_norm[1], tokens, dp_sizes, False
    )
    return x, routed, shared


@pytest.mark.parametrize(
    "tokens, calls",
    [
        (9, [9]),
        (_BOUND, [_BOUND]),
        (_BOUND + 1, [_BOUND, 1]),
        (2 * _BOUND, [_BOUND, _BOUND]),
        (2 * _BOUND + 3, [_BOUND, _BOUND, 3]),
    ],
    ids=["few", "at", "one-above", "twice", "above-twice"],
)
def test_attention_tp_runs_every_row_through_the_experts_once(monkeypatch, tokens, calls):
    """The calls take the step's rows in order, at most the bound a call.

    The join gets the routed sum of every row and, behind them, the shared expert's output of
    every row, each once: whether the step is one call or several.
    """
    stand_ins = _MoeStandIns(monkeypatch, rank=1)
    x, routed, shared = _moe_feed_forward(_core(_TEP4, 1), tokens, None)
    assert [call.shape[0] for call in stand_ins.calls] == calls
    assert torch.equal(torch.cat(stand_ins.calls), x)
    assert torch.equal(routed, _rows(tokens, 1, _ROUTED))
    assert torch.equal(shared, _rows(tokens, 1, _SHARED))


@pytest.mark.parametrize(
    "layout, tokens, others, calls",
    [
        (_DEP4, 3, 5, [18]),
        (_DEP4, _BOUND // 4, _BOUND // 4, [_BOUND]),
        (_DEP4, _BOUND // 4 + 1, _BOUND // 4 + 1, [_BOUND, 4]),
        (_DEP4, _BOUND // 4 - 2, _BOUND // 4 + 1, [_BOUND, 1]),
        (_DEP16, _BOUND // 16 + 1, _BOUND // 16 + 1, [_BOUND, 16]),
    ],
    ids=["few-uneven", "at", "above", "above-uneven", "sixteen-ranks-above"],
)
def test_attention_dp_runs_every_gathered_row_through_the_experts_once(
    monkeypatch, layout, tokens, others, calls
):
    """The experts run over every rank's block: this rank's `tokens` rows and `others` rows
    of each other rank, with no padding between them.

    The calls take the gathered rows in order, at most the bound a call. The join gets this
    rank's own rows, and the shared expert's output, which stays local.
    """
    rank = 2
    stand_ins = _MoeStandIns(monkeypatch, rank)
    core = _core(layout, rank)
    counts = [others] * layout["world_size"]
    counts[rank] = tokens
    x, routed, shared = _moe_feed_forward(core, tokens, core._dp_sizes(_counts(counts), tokens))
    assert stand_ins.gathered.shape[0] == sum(counts)
    assert [call.shape[0] for call in stand_ins.calls] == calls
    assert torch.equal(torch.cat(stand_ins.calls), stand_ins.gathered)
    assert torch.equal(routed, _rows(tokens, rank, _ROUTED))
    assert torch.equal(shared, _rows(tokens, rank, _SHARED))


# --- the drafter's config


def _drafter_config_as_built(monkeypatch, **declared) -> tuple:
    """Run `_build_dspark` on a drafter checkpoint whose config declares `declared`.

    Returns `(is_causal, sliding_window_non_causal)` as the drafter's config has them when the
    engine's drafter builder is called, None for a field it does not have.
    """
    # Only the two fields are read, so any config class stands for the drafter's: a field the
    # checkpoint does not declare is absent from it.
    draft_config = SimpleNamespace(
        pretrained_config=ErgoConfig(**declared),
        quant_config=SimpleNamespace(kv_cache_quant_algo=None),
        extra_attrs=None,
    )
    built = []

    def get_draft_model(model_config, draft_config, lm_head, model):
        config = draft_config.pretrained_config
        built.append(
            (
                getattr(config, "is_causal", None),
                getattr(config, "sliding_window_non_causal", None),
            )
        )
        return MagicMock()

    # The drafter's checkpoint, and the engine's builders of the drafter and of its worker.
    monkeypatch.setattr(
        modeling,
        "ModelConfig",
        SimpleNamespace(from_pretrained=lambda path, **kwargs: draft_config),
    )
    monkeypatch.setattr(modeling, "external_drafter_config_kwargs", lambda *args: {})
    monkeypatch.setattr(modeling, "get_draft_model", get_draft_model)
    monkeypatch.setattr(speculative, "get_spec_worker", lambda *args, **kwargs: MagicMock())
    monkeypatch.setattr(speculative, "should_use_separate_draft_kv_cache", lambda spec_config: True)

    # Standalone DSpark: a drafter checkpoint of its own.
    spec_config = SimpleNamespace(
        spec_dec_mode=SimpleNamespace(is_dspark=lambda: True),
        draft_is_embedded_in_target=False,
        speculative_model="dummy_drafter",
    )
    # The parts of the shell the method reads; the shell's constructor needs the LM head.
    shell = SimpleNamespace(
        lm_head=object(),
        model=object(),
        logits_processor=object(),
        epilogue=[],
        _enable_vocab_parallel_argmax=lambda *args: None,
    )
    modeling.ErgoModel._build_dspark(shell, _model_config(_TEP4), spec_config)
    assert len(built) == 1, "the drafter is built once"
    return built[0]


def test_a_drafter_that_declares_no_causality_is_built_causal(monkeypatch):
    """The engine's drafter reads an undeclared config as non-causal; the checkpoint was
    trained causal inside the draft block."""
    assert _drafter_config_as_built(monkeypatch) == (True, None)


@pytest.mark.parametrize(
    "declared",
    [
        dict(is_causal=False),
        dict(sliding_window_non_causal=True),
        dict(sliding_window_non_causal=False),
        dict(is_causal=False, sliding_window_non_causal=True),
    ],
    ids=["not-causal", "non-causal-window", "causal-window", "both"],
)
def test_a_drafter_that_declares_its_causality_is_built_as_declared(monkeypatch, declared):
    built = _drafter_config_as_built(monkeypatch, **declared)
    assert built == (declared.get("is_causal"), declared.get("sliding_window_non_causal"))

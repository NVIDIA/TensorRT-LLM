# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

import weakref
from contextlib import nullcontext
from functools import partial
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

import tensorrt_llm._torch.speculative as speculative
from tensorrt_llm._torch.configs import ErgoConfig
from tensorrt_llm._torch.distributed import ops
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modeling_v2.models.ergo.ergo_mxfp4__sm_103__default import modeling
from tensorrt_llm._torch.speculative.dspark import DSparkWorker
from tensorrt_llm._torch.speculative.interface import SpecMetadata
from tensorrt_llm.llmapi.llm_args import AdvancedSamplingMode
from tensorrt_llm.mapping import Mapping

pytestmark = pytest.mark.cpu_only

# Attention TP over four and eight ranks, the experts over an EP group of every rank.
_TEP4 = dict(world_size=4, tp_size=4, moe_ep_size=4, moe_tp_size=1)
_TEP8 = dict(world_size=8, tp_size=8, moe_ep_size=8, moe_tp_size=1)
# Attention DP: every rank holds its own requests.
_DEP4 = dict(_TEP4, enable_attention_dp=True)
_DEP8 = dict(_TEP8, enable_attention_dp=True)
_DEP16 = dict(world_size=16, tp_size=16, moe_ep_size=16, moe_tp_size=1, enable_attention_dp=True)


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


def _core(layout: dict, rank: int = 0) -> modeling.ErgoMxfp4DefaultModelingV2:
    """The ModelCore of rank `rank` of `layout`, its weights declared and left unset."""
    return modeling.ErgoMxfp4DefaultModelingV2(_model_config(layout, rank))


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
            modeling,
            "ergo_feed_forward_join",
            lambda routed, shared, *args, prefill_sms: (routed, shared),
        )
        # The sum over the TP group, as a rank sees it when the other ranks add nothing.
        monkeypatch.setattr(modeling, "_tp_sum", lambda core: lambda x: x)

    def _experts(self, x, ids, weights, *operands, decode_plan):
        assert decode_plan is None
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
    core.post_load_weights()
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


@pytest.mark.parametrize(
    "layout, counts, decode",
    [
        (_DEP16, [9] * 16, True),
        (_DEP8, [_BOUND // 8] * 8, False),
        (_DEP8, [_BOUND // 2, _BOUND // 2 - 5] + [1] * 6, False),
    ],
    ids=["decode", "prefill-full-chunk", "prefill-one-above"],
)
def test_attention_dp_join_reads_the_completed_shared_rows(monkeypatch, layout, counts, decode):
    """A stream sees the producer's rows only after it waits for the producer."""
    rank = 2
    tokens = counts[rank]
    _MoeStandIns(monkeypatch, rank)
    core = _core(layout, rank)
    core.post_load_weights()
    target = core._decode if decode else core._prefill
    x = _rows(tokens, rank)
    ready = torch.zeros_like(x)
    pending = torch.zeros_like(x)
    shared = torch.zeros_like(x)
    target._shared_stream = SimpleNamespace(wait_stream=lambda _: ready.copy_(x))
    main = SimpleNamespace(wait_stream=lambda _: shared.copy_(pending))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _: main)
    monkeypatch.setattr(torch.cuda, "stream", lambda _: nullcontext())

    def activate(_):
        pending.copy_(_as(_SHARED, ready))
        return shared

    monkeypatch.setattr(modeling, "ergo_relu2", activate)
    routed, result = target._moe_feed_forward(
        target._layers[1],
        x,
        torch.zeros_like(x),
        target._next_norm[1],
        tokens,
        core._dp_sizes(_counts(counts), tokens),
        decode,
    )
    assert torch.equal(routed, _rows(tokens, rank, _ROUTED))
    assert torch.equal(result, _rows(tokens, rank, _SHARED))


@pytest.mark.parametrize("tokens", [9, 36, 45], ids=["fold", "reduce", "append"])
def test_attention_tp_join_reads_the_completed_shared_rows(monkeypatch, tokens):
    """Each consumer must read the shared result after both streams exchange their inputs."""
    import sys

    from tensorrt_llm._torch.modeling_v2.models.ergo.ops.comm import ergo_collective_join
    from tensorrt_llm._torch.modeling_v2.models.ergo.ops.moe import ergo_mxfp4_experts

    rank = 1
    _MoeStandIns(monkeypatch, rank)
    core = _core(_TEP8, rank)
    core.post_load_weights()
    target = core._decode
    x = _rows(tokens, rank)
    ready = torch.zeros_like(x)
    pending = torch.zeros_like(x)
    shared = torch.zeros_like(x)
    target._shared_stream = SimpleNamespace(wait_stream=lambda _: ready.copy_(x))
    main = SimpleNamespace(wait_stream=lambda _: shared.copy_(pending))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _: main)
    monkeypatch.setattr(torch.cuda, "stream", lambda _: nullcontext())

    def activate(_):
        pending.copy_(_as(_SHARED, ready))
        return shared

    def combine(rows, *args, append, **kwargs):
        return rows if append is None else torch.cat((rows, append))

    def join(routed, shared, *args, fold):
        return (routed if fold is None else fold[0]), shared.clone()

    # Run the real expert ops. Only the GPU kernels and the collective use stand-ins.
    monkeypatch.setattr(modeling, "ergo_relu2", activate)
    monkeypatch.setattr(modeling, "ergo_mxfp4_experts", ergo_mxfp4_experts.ergo_mxfp4_experts)
    for module in (ergo_collective_join, ergo_mxfp4_experts):
        monkeypatch.setattr(module, "combine_routes", combine)
    quantizer = SimpleNamespace(mxfp8_quantize=lambda data, *args, **kwargs: (data, None))
    monkeypatch.setitem(sys.modules, "flashinfer", quantizer)
    target._decode_expert_plan = SimpleNamespace(
        routed_rows=lambda data, *args: (_as(_ROUTED, data), None)
    )
    plan = SimpleNamespace(local_offset=0, fold_limit=27, eps=1e-6, moe=join, routed_counters=None)
    collective = plan if tokens <= 36 else None
    routed, result = target._moe_feed_forward(
        target._layers[1],
        x,
        torch.zeros_like(x),
        target._next_norm[1],
        tokens,
        None,
        True,
        (x, None) if collective is not None else None,
        collective,
    )
    assert torch.equal(routed, _rows(tokens, rank, _ROUTED))
    assert torch.equal(result, _rows(tokens, rank, _SHARED))


def test_route_and_shared_projections_join_at_their_consumers(monkeypatch):
    """The routed experts may start while the shared projection is outstanding."""
    _MoeStandIns(monkeypatch, 1)
    core = _core(_TEP8, 1)
    core.post_load_weights()
    target = core._decode
    events = []
    main = SimpleNamespace(wait_stream=lambda other: events.append(("main", other.name)))
    router = SimpleNamespace(
        name="router", wait_stream=lambda other: events.append(("router", other))
    )
    shared = SimpleNamespace(
        name="shared", wait_stream=lambda other: events.append(("shared", other))
    )
    target._router_stream = router
    target._shared_stream = shared
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _: main)

    def stream(which):
        events.append(("launch", which.name))
        return nullcontext()

    def experts(*args, shared_stream, **kwargs):
        assert shared_stream is shared
        events.append("experts")
        main.wait_stream(shared_stream)
        return x, x

    monkeypatch.setattr(torch.cuda, "stream", stream)
    monkeypatch.setattr(modeling, "ergo_collective_experts", experts)
    x = _rows(9, 1)
    target._moe_feed_forward(
        target._layers[1],
        x,
        torch.zeros_like(x),
        target._next_norm[1],
        9,
        None,
        True,
        (x, None),
        object(),
    )
    assert events == [
        ("router", main),
        ("shared", main),
        ("launch", "shared"),
        ("launch", "router"),
        ("main", "router"),
        "experts",
        ("main", "shared"),
    ]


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
        quant_config=SimpleNamespace(quant_algo=None, kv_cache_quant_algo=None),
        torch_dtype=torch.bfloat16,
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
        speculative_model="/tmp/dummy_drafter",
    )
    # The parts of the shell the method reads; the shell's constructor needs the LM head.
    shell = SimpleNamespace(
        lm_head=object(),
        model=object(),
        logits_processor=object(),
        epilogue=[],
        _enable_vocab_parallel_argmax=lambda *args: None,
    )
    modeling.ModelingV2ErgoMxfp4Sm103Default._build_dspark(shell, _model_config(_TEP4), spec_config)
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


def _gather_tp_samples(values: torch.Tensor, mapping: Mapping, dim: int) -> torch.Tensor:
    """Simulate TP ranks that disagree on both token IDs and acceptance lengths."""
    return torch.cat([values - mapping.tp_rank + rank for rank in range(mapping.tp_size)], dim=dim)


def _dspark_worker(mapping: Mapping) -> DSparkWorker:
    worker = object.__new__(DSparkWorker)
    torch.nn.Module.__init__(worker)
    worker.mapping = mapping
    return worker


def test_tp_leader_supplies_the_draft_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    from tensorrt_llm._torch.speculative.dspark import _tp_leader_rows

    monkeypatch.setattr(ops, "allgather", _gather_tp_samples)
    mapping = Mapping(**_TEP8, rank=3, gpus_per_node=4)
    drafts = torch.arange(16, dtype=torch.int32).view(2, 8)
    torch.testing.assert_close(_tp_leader_rows(drafts + 3, mapping), drafts)


def test_dspark_commits_the_tp_leaders_tokens_and_lengths(monkeypatch: pytest.MonkeyPatch) -> None:
    from tensorrt_llm._torch.pyexecutor.sampler import penalties

    monkeypatch.setattr(ops, "allgather", _gather_tp_samples)
    worker = _dspark_worker(Mapping(**_TEP8, rank=3, gpus_per_node=4))
    metadata = SpecMetadata(
        max_num_requests=2,
        max_draft_len=8,
        max_total_draft_tokens=8,
        is_all_greedy_sample=False,
        enable_penalty=True,
        batch_slot_ids=torch.tensor([1, 0]),
    )
    tokens = torch.arange(18, dtype=torch.int32).view(2, 9)
    lengths = torch.tensor([1, 2], dtype=torch.int32)
    local = (tokens + 3, lengths + 3)
    # The parent updates penalties before returning the accepted block to the caller.
    committed = []

    def record(
        _metadata: SpecMetadata, _slots: torch.Tensor, ids: torch.Tensor, counts: torch.Tensor
    ) -> None:
        committed.append((ids.clone(), counts.clone()))

    monkeypatch.setattr(penalties, "update_penalty_counts", record)
    torch.testing.assert_close(worker._commit_accepted_tokens(local, 2, metadata), local)
    worker.enable_tp_sample_sync()
    torch.testing.assert_close(
        worker._commit_accepted_tokens(local, 2, metadata), (tokens, lengths)
    )
    metadata.is_all_greedy_sample = True
    torch.testing.assert_close(worker._commit_accepted_tokens(local, 2, metadata), local)
    metadata.is_all_greedy_sample = False
    single = (tokens[:, :1].contiguous(), torch.ones_like(lengths))
    torch.testing.assert_close(worker._commit_accepted_tokens(single, 2, metadata), single)
    torch.testing.assert_close(committed, [local, (tokens, lengths), local, single])


def test_dspark_sample_sync_requires_a_shared_tp_batch() -> None:
    for mapping in (Mapping(), Mapping(**_DEP8)):
        with pytest.raises(ValueError, match="shared requests"):
            _dspark_worker(mapping).enable_tp_sample_sync()


def test_paged_dspark_syncs_only_full_tep8_sampling(monkeypatch: pytest.MonkeyPatch) -> None:
    def build(
        shell: modeling.ModelingV2ErgoMxfp4Sm103Default, config: ModelConfig, _spec: SimpleNamespace
    ) -> None:
        shell.spec_worker = _dspark_worker(config.mapping)

    monkeypatch.setattr(modeling.ModelingV2ErgoMxfp4Sm103Default, "_build_dspark", build)
    monkeypatch.setattr(ops, "allgather", _gather_tp_samples)
    metadata = SpecMetadata(1, 8, 8, is_all_greedy_sample=False)
    local = (torch.full((1, 9), 7, dtype=torch.int32), torch.tensor([4], dtype=torch.int32))

    def commit(layout: dict, mode: AdvancedSamplingMode) -> tuple[torch.Tensor, torch.Tensor]:
        config = _model_config(dict(layout, gpus_per_node=4), rank=3)
        cls = (
            modeling.ModelingV2ErgoPagedAttentionDP
            if config.mapping.enable_attention_dp
            else modeling.ModelingV2ErgoMxfp4Sm103Paged
        )
        shell = object.__new__(cls)
        torch.nn.Module.__init__(shell)
        shell._build_dspark(config, SimpleNamespace(advanced_sampling_mode=mode))
        assert isinstance(shell.spec_worker, DSparkWorker)
        return shell.spec_worker._commit_accepted_tokens(local, 1, metadata)

    full = AdvancedSamplingMode.FULL
    torch.testing.assert_close(commit(_TEP8, full), (local[0] - 3, local[1] - 3))
    torch.testing.assert_close(commit(_TEP4, full), local)
    torch.testing.assert_close(commit(_DEP8, full), local)
    torch.testing.assert_close(commit(_DEP16, full), local)
    torch.testing.assert_close(commit(_TEP8, AdvancedSamplingMode.NO_TOPK), local)


@pytest.mark.parametrize(
    "layout, batch, drafts, enabled",
    [
        (dict(_DEP16, enable_attention_dp=False), 1, 8, True),
        (dict(_DEP16, enable_attention_dp=False), 2, 8, False),
        (dict(_DEP16, enable_attention_dp=False), 1, 4, False),
        (_DEP16, 1, 8, False),
        (_TEP8, 1, 8, False),
    ],
)
def test_mixed_global_dspark_binds_single_request_verification(
    monkeypatch: pytest.MonkeyPatch, layout: dict, batch: int, drafts: int, enabled: bool
) -> None:
    from tensorrt_llm._torch.speculative import ll_logits_ag

    base = modeling.ModelingV2ErgoMxfp4Sm103Default
    monkeypatch.setattr(base, "_build_dspark", lambda *_: None)
    monkeypatch.setattr(base, "post_load_weights", lambda *_: None)
    gather = MagicMock()
    monkeypatch.setattr(ll_logits_ag, "bind_tp16_logits_gather", gather)
    config = _model_config(dict(layout, gpus_per_node=4))
    config.max_batch_size = batch
    shell = object.__new__(modeling.ModelingV2ErgoMixedGlobalKV)
    torch.nn.Module.__init__(shell)
    shell.spec_config = SimpleNamespace(
        max_draft_len=drafts,
        enable_penalty=True,
        use_rejection_sampling=True,
        rejection_sample_method="block",
        use_ancestral_draft_sampling=True,
        advanced_sampling_mode=AdvancedSamplingMode.FULL,
    )
    shell.draft_model = torch.nn.Identity()
    shell.lm_head = torch.nn.Identity()
    worker = MagicMock(spec=DSparkWorker)
    shell.spec_worker = worker
    shell._build_dspark(config, shell.spec_config)
    gather.assert_not_called()
    worker.enable_fused_ancestral_sampling.assert_not_called()
    shell.post_load_weights()
    assert shell.runtime_hooks.skip_verify_row_gather is enabled
    assert shell.runtime_hooks.limit_per_layer_block_offsets is enabled
    if enabled:
        worker.enable_ergo_draft.assert_called_once_with(shell.draft_model)
        worker.enable_fused_logit_edits.assert_called_once_with()
        worker.enable_fused_block_verify.assert_called_once_with()
        worker.enable_linear_rejection_sampling.assert_called_once_with()
        worker.enable_fused_ancestral_sampling.assert_called_once_with(shell.draft_model)
        gather.assert_called_once_with(shell.lm_head, worker)
    else:
        assert not worker.method_calls
        gather.assert_not_called()


def test_global_target_uses_the_current_steps_pages(monkeypatch):
    from tensorrt_llm._torch.modeling_v2.models.ergo.cache_layout import GlobalAttentionPaths
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import (
        E4m3AttentionPages,
        KVCacheManagerV2,
    )

    monkeypatch.setattr(modeling, "_tp_sum", lambda _: lambda x: x)
    cfg = _model_config(_TEP4)
    cfg.pretrained_config.global_attention_every_n_layers = 2

    def paths(_):
        def prefill(qkv, out, pages, table, md, rows):
            assert table.shape == (md.num_seqs, 2, 1)
            return out.copy_(pages + table[:, 1, 0])

        def decode(qkv, out, pages, table, md, rows):
            assert table.shape == (md.num_seqs, 2, 1)
            return out.copy_(pages + table[:, 0, 0])

        return GlobalAttentionPaths(lambda _md, _floors: prefill, lambda _md, _floors: decode)

    core = modeling.ErgoMxfp4DefaultModelingV2(cfg, prepare_global_attention=paths)
    assert [s.storage_dtype for s in cfg.kv_cache_layer_specs] == [None, torch.float8_e4m3fn, None]
    core.post_load_weights()
    default = _core(_TEP4)
    default.post_load_weights()
    offsets = torch.arange(2 * 4 * 2, dtype=torch.int32).reshape(2, 4, 2, 1)
    for manager_marker, contexts in ((10, 1), (20, 1), (20, 0)):
        manager = object.__new__(KVCacheManagerV2)
        manager.layer_offsets = {1: 0}
        manager._e4m3_attention_pages = (E4m3AttentionPages(torch.tensor(manager_marker), 1),)
        md = SimpleNamespace(kv_cache_manager=manager, num_contexts=contexts, num_seqs=2)
        global_attn, swa = core._select_target(md)._step_attention(md)
        assert swa is modeling.thop_attention
        assert default._select_target(md)._step_attention(md) == (swa, swa)
        out = torch.empty(2, dtype=torch.int32)
        result = global_attn(
            q=None,
            output=out,
            local_layer_idx=1,
            predicted_tokens_per_seq=9,
            kv_cache_block_offsets=offsets,
        )
        assert result is out and torch.equal(result, manager_marker + offsets[1, :2, contexts, 0])


@pytest.mark.parametrize("layout", [_TEP4, _TEP8], ids=["two-kv-heads", "one-kv-head"])
def test_paged_decoder_publishes_mixed_layout_without_changing_native_core(layout, monkeypatch):
    from tensorrt_llm._torch.modeling_v2.models.ergo.ops.attention import (
        mixed_global_attention as mixed,
    )

    cfg = _model_config(layout)
    cfg.pretrained_config.num_attention_heads = 64
    cfg.pretrained_config.head_dim = 128
    cfg.pretrained_config.global_attention_every_n_layers = 2
    cfg.pretrained_config.max_position_embeddings = 512
    cfg.max_seq_len = 257
    cfg.max_batch_size = 4
    monkeypatch.setattr(modeling, "_tp_sum", lambda _: lambda x: x)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda _: SimpleNamespace(multi_processor_count=152)
    )
    # No GPU JIT in a meta construction; still execute the real per-role and scratch factories.
    monkeypatch.setattr(
        mixed.VerifyPlan, "prepare", lambda _dev, capacity: SimpleNamespace(max_batch=capacity)
    )
    monkeypatch.setattr(mixed.ContextReadPlan, "prepare", lambda _dev: object())
    monkeypatch.setattr(
        mixed.GenerationReadPlan, "prepare", lambda _ctx: SimpleNamespace(bind=lambda *_: None)
    )
    worker = modeling.ModelingV2ErgoMxfp4Sm103Paged
    with torch.device("meta"):
        body = worker._build_decoder(cfg)
        body.post_load_weights()
        native = modeling.ModelingV2ErgoMxfp4Sm103Default._build_decoder(_model_config(layout))
        native.post_load_weights()
    assert worker.requires_kv_cache_manager_v2()
    assert [s.storage_dtype for s in cfg.kv_cache_layer_specs] == [None, torch.float8_e4m3fn, None]
    assert isinstance(
        body._select_target(SimpleNamespace(num_contexts=0)), modeling._PagedGlobalTarget
    )
    prefill = body._select_target(SimpleNamespace(num_contexts=1))
    assert type(prefill) is (
        modeling._PagedPrefillTarget if layout == _TEP4 else modeling._PagedGlobalTarget
    )
    assert type(native._select_target(SimpleNamespace(num_contexts=0))) is modeling._Target
    cfg.max_batch_size = 129
    with pytest.raises(ValueError, match="worker batch"):
        worker._build_decoder(cfg)


def test_recovery_shell_publishes_only_its_own_loaded_layout(monkeypatch):
    from tensorrt_llm._torch.pyexecutor.runtime_hooks import runtime_hooks_of

    paged = modeling.ModelingV2ErgoMxfp4Sm103Paged
    recovery = modeling.ModelingV2ErgoMxfp4Sm103PagedRecovery
    trained = [0, 2]
    draft = SimpleNamespace(
        target_layer_ids=trained, block_size=8, reads_managed_ctx_pages=lambda page: page == 32
    )

    def init_weights(shell, body, *, config, **_):
        torch.nn.Module.__init__(shell)
        shell.model = body
        shell.model_config = config

    def attach_drafter(shell, *_):
        shell.draft_model = draft

    # Only the shared LM head and external drafter are substitutes, not the decoder or runtime hook.
    monkeypatch.setattr(modeling.DecoderModelForCausalLM, "__init__", init_weights)
    monkeypatch.setattr(paged, "_build_dspark", attach_drafter)
    cfg = _model_config(_TEP4)
    cfg.pretrained_config.num_attention_heads = 64
    cfg.pretrained_config.head_dim = 128
    cfg.pretrained_config.global_attention_every_n_layers = 2
    cfg.pretrained_config.max_position_embeddings = 512
    cfg.max_seq_len, cfg.max_batch_size = 257, 4
    spec = SimpleNamespace(
        spec_dec_mode=SimpleNamespace(is_dspark=lambda: True, use_one_engine=lambda: True),
        draft_is_embedded_in_target=False,
        enable_confidence_scheduling=False,
        use_rejection_sampling=True,
        use_ancestral_draft_sampling=True,
        tokens_per_gen_step=9,
        block_size=8,
        target_layer_ids=trained.copy(),
    )
    cfg.spec_config = spec
    with torch.device("meta"):
        model = recovery(cfg)
        ordinary = paged(cfg)
        plan = runtime_hooks_of(model).context_cache_plan
        assert plan.local_layers == (True, False, True)
        assert plan.attention_window == 512 and plan.capture_layers == (0, 2)
        assert plan.minimum_saving == 8192
        assert runtime_hooks_of(ordinary).context_cache_plan is None
        assert runtime_hooks_of(recovery).context_cache_plan is None
        for invalid in ([2, 0], [False, 2], [0], None):
            spec.target_layer_ids = invalid
            with pytest.raises(ValueError, match="projection order"):
                recovery(cfg)
        trained[:] = [1, 2]
        spec.target_layer_ids = [1, 2]
        second = runtime_hooks_of(recovery(cfg)).context_cache_plan
        assert second.capture_layers == (1, 2) and plan.capture_layers == (0, 2)
        draft.block_size = 4
        with pytest.raises(ValueError, match="trained DSpark block width"):
            recovery(cfg)
        draft.block_size = 8
        draft.reads_managed_ctx_pages = lambda _: False
        with pytest.raises(ValueError, match="managed context pages"):
            recovery(cfg)
        spec.tokens_per_gen_step = 1
        with pytest.raises(ValueError, match="standalone linear DSpark"):
            recovery(cfg)


def test_window_policy_accepts_ordinary_requests_only_during_kv_sizing():
    from tensorrt_llm._torch.modeling_v2.models.ergo.ergo_mxfp4__sm_103__default.window_manager import (
        ErgoContextWindows,
    )

    owner = MagicMock(is_estimating_kv_cache=True)
    policy = ErgoContextWindows(owner)
    matches = MagicMock(manager=owner.impl)
    matches.open.return_value = None
    policy._window_matches = matches
    req = MagicMock(py_request_id=1, is_context_only_request=False, is_dummy=False)

    assert policy.match(req, None, MagicMock()) == (None, None)
    assert matches.open.call_args.kwargs["eligible"] is False

    owner.is_estimating_kv_cache = False
    with pytest.raises(RuntimeError, match="bound native context worker"):
        policy.match(req, None, MagicMock())
    matches.open.assert_called_once()


def test_prefill_replay_rebinds_pages_and_does_not_retain_the_profiling_manager(monkeypatch):
    from tensorrt_llm._torch.modeling_v2.models.ergo.cache_layout import GlobalAttentionPaths
    from tensorrt_llm._torch.modeling_v2.models.ergo.ergo_mxfp4__sm_103__default import (
        prefill_attention,
    )
    from tensorrt_llm._torch.modeling_v2.models.ergo.ergo_mxfp4__sm_103__default.window_manager import (
        ErgoContextWindowPlan,
        ErgoContextWindows,
    )
    from tensorrt_llm._torch.modeling_v2.models.ergo.ergo_mxfp4__sm_103__default.window_ring import (
        WindowRing,
    )
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import (
        E4m3AttentionPages,
        KVCacheManagerV2,
    )

    # A deterministic CPU attention substitute makes every request's physical page, length
    # and protected boundary visible in the output of the real shell/target binding.
    def bind(md, floors):
        def attend(q, out, pages, table, metadata, rows):
            assert metadata is md and rows == 1
            values = pages[table[:, 0, 0].long()] + torch.tensor(floors)
            return out.copy_(q + values.repeat_interleave(md.prompt_lens_cpu_runtime)[:, None])

        return attend

    monkeypatch.setattr(modeling, "_tp_sum", lambda _: lambda x: x)
    cfg = _model_config(_TEP4)
    cfg.pretrained_config.global_attention_every_n_layers = 2
    cfg.spec_config = SimpleNamespace(target_layer_ids=[0, 2])
    core = modeling.ErgoMxfp4DefaultModelingV2(
        cfg, prepare_global_attention=lambda _: GlobalAttentionPaths(bind, None)
    )
    core.post_load_weights()
    for invalid in ((2, 0), (0, 0), (True, 2), (), (0, len(core.is_local))):
        with pytest.raises(ValueError, match="capture layers in projection order"):
            ErgoContextWindowPlan(core.window, tuple(core.is_local), invalid, 0)
    monkeypatch.setattr(
        core._prefill, "step_args", lambda md: {"kv_cache_block_offsets": md.kv_cache_block_offsets}
    )
    # Run the real shell around the runner's two body modes: capture retains the break and
    # its bucket views; replay bypasses the Python body entirely.
    shell = object.__new__(modeling.ModelingV2ErgoMxfp4Sm103Default)
    torch.nn.Module.__init__(shell)
    shell.model = core
    shell.draft_model = SimpleNamespace(target_layer_ids=[0, 2])
    shell.spec_decode_fast_paths = False
    shell.layer_idx = -1
    shell._verify_logits = lambda hidden, *_: (hidden, False)
    q = torch.arange(8).view(8, 1)
    out = torch.empty_like(q)
    recorded = []
    draft_spans = []
    fail_draft = False

    def record(*args, inner):
        recorded.append(partial(inner, *args))
        return inner(*args)

    def body(attn_metadata, **kwargs):
        if recorded:
            recorded[0]()
        else:
            core._prefill._body_attention(attn_metadata, None)(q, out, 1)
        return out

    def draft(attn_metadata, hidden_states, **kwargs):
        if fail_draft:
            raise ArithmeticError("draft epilogue failed")
        draft_spans.append(
            attn_metadata.kv_cache_manager.draft_context_write_spans(
                attn_metadata.request_ids, attn_metadata.num_contexts
            )
        )
        return hidden_states

    monkeypatch.setattr(prefill_attention, "eager_on_graph", record)
    monkeypatch.setattr(core, "forward", body)
    shell.spec_worker = draft
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _: None)
    ring = MagicMock(spec=WindowRing)
    ring.use.side_effect = lambda _: nullcontext()
    monkeypatch.setattr(WindowRing, "try_admit", lambda *_: ring)

    def run(ids, lengths, matches, page_ids, base):
        nonlocal fail_draft
        manager = object.__new__(KVCacheManagerV2)
        if matches:
            manager._context_cache_policy = ErgoContextWindows(manager)
            manager._context_cache_policy._layout = ErgoContextWindowPlan(
                core.window, tuple(core.is_local), (0, 2), 0
            )
            manager.kv_cache_map = {}
            manager._stream = None
            manager.enable_swa_scratch_reuse = False
            manager._use_per_layer_page_tables = True
            for rid, matched in matches.items():
                req = SimpleNamespace(
                    py_request_id=rid,
                    is_context_only_request=True,
                    is_dummy=False,
                    is_first_context_chunk=True,
                    context_current_position=8,
                    context_chunk_size=lengths[ids.index(rid)],
                    prompt_len=128,
                )
                cache = manager.kv_cache_map[rid] = SimpleNamespace(
                    id=rid,
                    num_committed_tokens=matched,
                    is_active=True,
                )
                plan = SimpleNamespace(start=8, global_write_floor=matched, draft_write_floor=9)
                claim = SimpleNamespace(
                    cache=cache, matched=matched, selection=SimpleNamespace(recovery=plan)
                )
                assert manager.context_cache_policy.try_admit_window(
                    req, SimpleNamespace(claim=claim)
                )
        manager.layer_offsets = {1: 0}
        pages = torch.arange(4) + base
        manager._e4m3_attention_pages = (E4m3AttentionPages(pages, 0),)
        md = _step(contexts=lengths)
        md.kv_cache_manager = manager
        md.kv_cache_block_offsets = torch.tensor(page_ids).view(1, 2, 1, 1).expand(-1, -1, 2, -1)
        md.prompt_lens_cpu_runtime = torch.tensor(lengths, dtype=torch.int32)
        md.kv_lens_runtime = md.kv_lens_cuda_runtime = md.prompt_lens_cpu_runtime + 8
        md.request_ids, md.max_seq_len = ids, 128
        md.padded_num_tokens = None
        out.fill_(-1)
        spec = SimpleNamespace(is_layer_capture=lambda _: False, layers_to_capture=[0, 2])
        if matches:
            with pytest.raises(RuntimeError, match="draft worker"):
                shell.forward(md)
            shell.spec_worker = None
            with pytest.raises(RuntimeError, match="draft worker"):
                shell.forward(md, spec_metadata=spec)
            shell.spec_worker = draft
            for obj, attr in (
                (shell.draft_model, "target_layer_ids"),
                (cfg.spec_config, "target_layer_ids"),
                (spec, "layers_to_capture"),
            ):
                with monkeypatch.context() as change:
                    change.setattr(obj, attr, [1, 2])
                    with pytest.raises(RuntimeError, match="Draft capture layers"):
                        shell.forward(md, spec_metadata=spec)
                assert torch.all(out == -1) and draft_spans == [None]
            with monkeypatch.context() as change:
                change.setattr(core, "window", core.window + 1)
                with pytest.raises(RuntimeError, match="Target windows"):
                    shell.forward(md, spec_metadata=spec)
            fail_draft = True
            with pytest.raises(ArithmeticError, match="draft epilogue failed"):
                shell.forward(md, spec_metadata=spec)
            fail_draft = False
        result = shell.forward(md, spec_metadata=spec)
        return result.flatten().tolist(), weakref.ref(manager)

    captured, old_manager = run([71, 87], [1, 3], {}, [3, 0], 10)
    assert captured == [13, 11, 12, 13, 0, 0, 0, 0]
    assert old_manager() is None
    replayed, new_manager = run([87, 71], [2, 1], {71: 32, 87: 16}, [1, 2], 20)
    assert replayed == [37, 38, 56, 0, 0, 0, 0, 0]
    assert draft_spans == [None, {87: (8, 10, 9), 71: (8, 9, 9)}]
    assert new_manager() is None and len(recorded) == 1
    with pytest.raises(ValueError, match="bucket"):
        run([71, 87], [4, 5], {}, [0, 1], 0)
    with pytest.raises(RuntimeError, match="no live step"):
        recorded[0]()


def test_aggregate_global_attention_keeps_output_and_rebinds_the_live_rows(monkeypatch):
    from tensorrt_llm._torch.modeling_v2.models.ergo.ergo_mxfp4__sm_103__default import (
        paged_attention,
    )
    from tensorrt_llm._torch.pyexecutor.breakable_cuda_graph import enable_breakable_cuda_graph

    class Pages:
        def prepare(self, md):
            return md.kv_cache_block_offsets

        def attend(self, page, q, out, layer, gen_rows):
            out.copy_(q + page + gen_rows)

    cfg = _model_config(_TEP4)
    cfg.pretrained_config.global_attention_every_n_layers = 2
    monkeypatch.setattr(paged_attention, "GlobalAttention", lambda *_: Pages())
    monkeypatch.setattr(modeling, "_tp_sum", lambda _: lambda x: x)
    core = modeling.ModelingV2ErgoMixedGlobalKV._build_decoder(cfg)
    core.post_load_weights()
    md = _step(contexts=(3,))
    md.kv_cache_block_offsets = torch.tensor(5)
    md.kv_cache_manager = None
    md.max_seq_len = 32
    target = core._select_target(md)
    monkeypatch.setattr(target, "step_args", lambda _: {})
    q = torch.arange(3, dtype=torch.bfloat16)
    out = torch.empty_like(q)
    assert target._body_attention(md, None)(q, out, 1) is out
    torch.testing.assert_close(out, q + 6, rtol=0, atol=0)

    with enable_breakable_cuda_graph():
        with core.prefill_step(md, None, drafter=None):
            replay = target._body_attention(md, None)
            replay(q, out, 1)
        md = _step(contexts=(1,))
        md.kv_cache_block_offsets = torch.tensor(17)
        md.kv_cache_manager = None
        md.max_seq_len = 32
        with core.prefill_step(md, None, drafter=None):
            assert replay(q, out, 1) is out
        torch.testing.assert_close(out, torch.tensor([18, 0, 0], dtype=q.dtype), rtol=0, atol=0)
        with pytest.raises(RuntimeError, match="no live step"):
            replay(q, out, 1)

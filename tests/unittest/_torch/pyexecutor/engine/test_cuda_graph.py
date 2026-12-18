# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from tensorrt_llm._torch.pyexecutor.engine.cuda_graph import (
    cuda_graph_capture,
    cuda_graph_disabled,
    decode_tokens_per_forward,
    filter_cuda_graph_batch_sizes,
    filter_cuda_graph_num_tokens,
    filter_cuda_graph_seq_lens,
    plan_cuda_graphs,
    resolve_cuda_graph_batch_sizes,
)
from tensorrt_llm.llmapi.llm_args import BaseLlmArgs, CudaGraphConfig

pytestmark = pytest.mark.cpu_only


@pytest.mark.parametrize(
    (
        "batch_sizes",
        "max_batch_size",
        "max_num_tokens",
        "tokens_per_request",
        "padding",
        "expected",
    ),
    [
        ([1, 2, 4, 8], 8, 3_000, 1_500, False, [1, 2]),
        ([1, 2, 4, 8], 8, 1_499, 1_500, True, []),
        ([1, 2, 4, 8], 6, 10_000, 1, True, [1, 2, 4, 6]),
        ([1, 2, 4, 8], 4, 10_000, 1, True, [1, 2, 4]),
    ],
)
def test_filter_cuda_graph_batch_sizes_respects_batch_and_token_budgets(
    batch_sizes: list[int],
    max_batch_size: int,
    max_num_tokens: int,
    tokens_per_request: int,
    padding: bool,
    expected: list[int],
) -> None:
    assert (
        filter_cuda_graph_batch_sizes(
            batch_sizes,
            max_batch_size,
            max_num_tokens,
            tokens_per_request,
            padding,
        )
        == expected
    )


def test_decode_tokens_stay_within_the_token_budget_at_the_default_sizes() -> None:
    """The default request and token budgets with four draft tokens per request: the largest
    decode forward holds max_num_tokens // 5 requests, not max_batch_size (10240 tokens)."""
    max_batch_size = BaseLlmArgs.model_fields["max_batch_size"].default
    max_num_tokens = BaseLlmArgs.model_fields["max_num_tokens"].default
    plan = plan_cuda_graphs(
        CudaGraphConfig(),
        None,
        max_batch_size=max_batch_size,
        max_num_tokens=max_num_tokens,
        max_seq_len=4096,
        decode_tokens_per_request=5,
    )
    rows = {size * 5 for size in plan.batch_sizes}
    tokens = decode_tokens_per_forward(rows, max_batch_size, max_num_tokens, 5)
    assert tokens == [size * 5 for size in plan.batch_sizes] + [max_num_tokens // 5 * 5]
    assert decode_tokens_per_forward(set(), 64, 4096, 4) == [256]
    assert decode_tokens_per_forward(set(), 64, 4096, 4, max_concurrency=8) == [64]


@pytest.mark.parametrize(
    ("budgets", "graph_rows", "expected"),
    [
        # Two-engine NGram, K = 3, cutoff 96, graphs at batches 1/2/4/8 (bo-nv's case): 96 requests
        # with complete proposals take 384 rows (a 1024-token launch on SM103), the 128 admitted
        # requests without drafts 128 (a 256-token one).
        (dict(max_concurrency=96), {4, 8, 16, 32}, [4, 8, 16, 32, 384]),
        # The schedule {4: 4, 8: 2, 16: 1} under a cap of 20 requests: 16 requests take 32 rows,
        # the 20 past the largest key 20.
        (dict(draft_len_schedule={4: 4, 8: 2, 16: 1}), set(), [32]),
    ],
)
def test_the_eager_ceiling_is_the_most_rows_of_any_admitted_batch(budgets, graph_rows, expected):
    """Regression: the eager ceiling was the rows of the largest admitted batch, but a two-engine
    drafter's cutoff or a draft length schedule gives a smaller batch more rows, so the largest
    eager decode shape went uncalibrated and was priced with a smaller launch's fit."""
    cap = 128 if "max_concurrency" in budgets else 20
    assert decode_tokens_per_forward(graph_rows, cap, 4096, 4, **budgets) == expected


@pytest.mark.parametrize(
    ("case", "sizes", "graph_rows"),
    [
        ("schedule", [4, 8, 16], {20, 24, 32}),  # {4: 4, 8: 2, 16: 1}, not 20, 40 and 80
        ("dspark", [4], {24, 14}),  # K = 5 and the compact verifier budget of 14 rows
        ("max_concurrency", [4, 8, 16], {16, 32, 64, 4, 8}),  # K = 3 and the zero-draft graphs
    ],
)
def test_decode_tokens_are_the_token_rows_of_the_decoders_graph_keys(case, sizes, graph_rows):
    """The calibration's decode shapes are the token rows of every pure-generation graph key the
    decoder captures (``_get_graphs_to_capture``, ``_get_num_tokens_for_key``), plus the eager
    ceiling: a draft length schedule, DSpark's compact verifier budgets, and the zero-draft graphs of
    a two-engine ``max_concurrency``, past which the eager ceiling drafts nothing either."""
    from unittest.mock import Mock

    from tensorrt_llm._torch.pyexecutor.cuda_graph_runner import DSparkCUDAGraphRunner, KeyType
    from tensorrt_llm._torch.pyexecutor.engine.runners.decoder.graphs import (
        DecoderCudaGraphs,
        compute_dynamic_draft_len_mapping,
    )
    from tensorrt_llm._torch.speculative.dspark_planner import ExactSpsCostTable

    schedule = {4: 4, 8: 2, 16: 1} if case == "schedule" else None
    draft = {"schedule": 4, "dspark": 5, "max_concurrency": 3}[case]
    mode = SimpleNamespace(
        support_dynamic_draft_len=lambda: case == "schedule",
        use_one_engine=lambda: case != "max_concurrency",
    )
    spec = SimpleNamespace(
        draft_len_schedule=schedule,
        spec_dec_mode=mode,
        max_draft_len=draft,
        is_linear_tree=True,
        max_concurrency=8 if case == "max_concurrency" else None,
    )
    graphs = DecoderCudaGraphs.__new__(DecoderCudaGraphs)
    graphs._config = SimpleNamespace(
        spec_config=spec,
        cuda_graph_batch_sizes=sizes,
        max_batch_size=64,
        max_total_draft_tokens=draft,
    )
    graphs._dynamic_draft_len_mapping = compute_dynamic_draft_len_mapping(graphs._config)
    graphs._inputs = SimpleNamespace(
        _dspark_confidence_enabled=case == "dspark",
        _dspark_trims_submitted_tokens=True,
        _dspark_sps_cost_table=Mock(
            spec=ExactSpsCostTable, production_candidate_budgets=lambda batch: (14,)
        ),
    )

    class Runner(DSparkCUDAGraphRunner):  # only the key's token rows, which read the beam width
        def __init__(self):
            self.enabled, self.max_beam_width = True, 1

        def __del__(self):
            pass

    graphs.cuda_graph_runner = Runner()
    decoder_rows = {
        graphs.cuda_graph_runner._get_num_tokens_for_key(
            KeyType(*key[:2], ragged_verify_bucket=key[2] if len(key) == 3 else None)
        )
        for key in graphs._get_graphs_to_capture(sizes)
    }
    assert decoder_rows == graph_rows
    tokens = decode_tokens_per_forward(
        graphs.generation_graph_rows(), 64, 8192, 1 + draft, schedule, 1, spec.max_concurrency
    )
    ceiling = 64 * (1 + draft) if case == "dspark" else 64
    assert tokens == sorted(decoder_rows | {ceiling})


@pytest.mark.parametrize(
    ("values", "limit", "padding", "expected"),
    [
        ([64, 128, 256], 128, False, [64, 128]),
        ([64, 128, 256], 192, True, [64, 128, 192]),
        ([256], 192, True, [192]),
        ([64, 128, 256], 128, True, [64, 128]),
    ],
)
def test_filter_cuda_graph_token_and_sequence_buckets(
    values: list[int], limit: int, padding: bool, expected: list[int]
) -> None:
    assert filter_cuda_graph_num_tokens(values, limit, padding) == expected
    assert filter_cuda_graph_seq_lens(values, limit, padding) == expected


@pytest.mark.parametrize(
    ("batch_sizes", "max_batch_size", "pad_to_limit", "expected"),
    [
        ((1, 2, 4, 8), 6, True, (1, 2, 4, 6)),
        ((1, 2, 4, 8), 6, False, (1, 2, 4)),
        ((1, 2, 4, 8), 4, True, (1, 2, 4)),
        ((1, 2, 4, 8), 0, True, ()),
    ],
)
def test_resolve_cuda_graph_batch_sizes(
    batch_sizes: tuple[int, ...],
    max_batch_size: int,
    pad_to_limit: bool,
    expected: tuple[int, ...],
) -> None:
    assert (
        resolve_cuda_graph_batch_sizes(
            batch_sizes,
            max_batch_size,
            pad_to_limit=pad_to_limit,
        )
        == expected
    )


@pytest.mark.parametrize("raises", [False, True])
def test_cuda_graph_disabled_restores_state(raises: bool) -> None:
    runner = SimpleNamespace(enabled=True)

    def use_context() -> None:
        with cuda_graph_disabled(runner):
            assert not runner.enabled
            if raises:
                raise RuntimeError("failure")

    if raises:
        with pytest.raises(RuntimeError, match="failure"):
            use_context()
    else:
        use_context()
    assert runner.enabled


@pytest.mark.parametrize("raises", [False, True])
def test_cuda_graph_capture_restores_phase_and_exits_backend_context(raises: bool) -> None:
    events: list[str] = []

    @contextmanager
    def allow_capture():
        events.append("enter")
        try:
            yield
        finally:
            events.append("exit")

    runner = SimpleNamespace(is_warmup_only=True, allow_capture=allow_capture)

    def use_context() -> None:
        with cuda_graph_capture(runner):
            runner.is_warmup_only = False
            if raises:
                raise RuntimeError("failure")

    if raises:
        with pytest.raises(RuntimeError, match="failure"):
            use_context()
    else:
        use_context()
    assert runner.is_warmup_only
    assert events == ["enter", "exit"]

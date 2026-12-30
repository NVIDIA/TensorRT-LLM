# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Draft widths for one-model rejection sampling with a draft length schedule.

A step can draft more tokens than the step before. The drafter wrote no proposal row for the
added drafts. A model that opts in (``RuntimeHooks.rejection_fixed_proposals``) has the input
preparation record the draft width of each row's previous step (``SpecMetadata.draft_prob_lens``),
and acceptance verifies the drafts past it against a one-hot at the submitted token.
"""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from _torch.pyexecutor.engine.runners.decoder.utils import decoder_config, input_preparer
from _torch.pyexecutor.engine_test_utils import DummyModel, _create_request_with_tokens
from _torch.pyexecutor.engine_test_utils import kv_cache_manager as managed_kv_cache

from tensorrt_llm._torch.attention.backends.interface import AttentionMetadata
from tensorrt_llm._torch.pyexecutor.engine.runners.decoder import metadata as decoder_metadata
from tensorrt_llm._torch.pyexecutor.engine.runners.decoder.inputs import (
    _NO_EXTRA_INPUTS,
    DecoderInputBuffers,
    DecoderInputPreparer,
    HostInputs,
    HostLists,
)
from tensorrt_llm._torch.pyexecutor.resource_manager import ResourceManager, ResourceManagerType
from tensorrt_llm._torch.pyexecutor.runtime_hooks import DEFAULT_RUNTIME_HOOKS, RuntimeHooks
from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests
from tensorrt_llm._torch.speculative.interface import (
    FORCE_NUM_ACCEPTED_TOKENS_ENV_VAR,
    SpecMetadata,
    tracks_draft_prob_lens,
)
from tensorrt_llm.llmapi import MTPDecodingConfig
from tensorrt_llm.mapping import Mapping

_HOOKED = RuntimeHooks(rejection_fixed_proposals=True)


def _mtp(**kwargs: object) -> MTPDecodingConfig:
    return MTPDecodingConfig(max_draft_len=4, **kwargs)


_SCHEDULED = _mtp(draft_len_schedule={1: 4, 2: 3}, use_rejection_sampling=True)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "spec,forced,expected",
    [
        (_SCHEDULED, "0", True),
        (_mtp(max_concurrency=2, use_rejection_sampling=True), "0", True),
        (_mtp(use_rejection_sampling=True), "0", False),
        (_mtp(draft_len_schedule={1: 4, 2: 3}), "0", False),
        (_SCHEDULED, "2", False),
        (None, "0", False),
    ],
    ids=["schedule", "max_concurrency", "fixed_length", "no_rejection", "forced", "no_spec"],
)
def test_widths_are_tracked_for_rejection_with_a_draft_length_schedule(
    monkeypatch: pytest.MonkeyPatch,
    spec: MTPDecodingConfig | None,
    forced: str,
    expected: bool,
) -> None:
    """max_concurrency becomes a schedule; forced acceptance records the widths on its own."""
    monkeypatch.setenv(FORCE_NUM_ACCEPTED_TOKENS_ENV_VAR, forced)
    assert tracks_draft_prob_lens(spec) is expected


def _record(
    requests: list[SimpleNamespace],
    runtime_draft_len: int,
    *,
    contexts: tuple[SimpleNamespace, ...] = (),
    drafts_context: bool = True,
) -> list[int]:
    """One pass of ``_mark_real_draft_rows``: the batch's ``draft_prob_lens``, in batch order."""
    lists = SimpleNamespace(
        real_draft_rows=[],
        draft_prob_lens=[],
        extend_requests=list(requests),
        generation_requests=[],
    )
    spec_config = SimpleNamespace(
        spec_dec_mode=SimpleNamespace(drafts_context_requests=lambda: drafts_context)
    )
    DecoderInputPreparer._mark_real_draft_rows(
        SimpleNamespace(lists=lists),
        SimpleNamespace(context_requests=list(contexts)),
        spec_config,
        runtime_draft_len,
    )
    assert len(lists.real_draft_rows) == len(lists.draft_prob_lens) == len(requests)
    return lists.draft_prob_lens


def _request(*, is_cuda_graph_dummy: bool = False, **fields: object) -> SimpleNamespace:
    return SimpleNamespace(
        is_cuda_graph_dummy=is_cuda_graph_dummy, py_received_draft_len=None, **fields
    )


@pytest.mark.cpu_only
def test_each_width_is_the_draft_length_of_the_previous_step() -> None:
    """4 -> 5 and 5 -> 6 widen, 6 -> 4 narrows, and K -> 0 -> K leaves no proposal row at all.

    The widths are recorded when each step is prepared, so the overlap scheduler, which updates
    the host drafts a step late, cannot make them late.
    """
    request = _request()
    _record([], 4, contexts=(request,))
    assert request.py_real_draft_len == 4
    widths = [_record([request], k)[0] for k in (4, 5, 6, 4, 0, 4, 4)]
    assert widths == [4, 4, 5, 4, 0, 0, 4]
    assert request.py_real_draft_len == 4


@pytest.mark.cpu_only
def test_graph_padding_and_new_requests_verify_fixed_proposals() -> None:
    """Graph padding repeats one request without its history. A request whose previous step
    drafted nothing on this worker (a parallel drafter's context step, a disaggregated handoff)
    has no proposal row."""
    real = _request(py_real_draft_len=2)
    handed_off = _request(py_real_draft_len=0)
    padding = _request(is_cuda_graph_dummy=True, py_real_draft_len=7)
    assert _record([real, handed_off, padding, padding], 3) == [2, 0, 0, 0]
    assert padding.py_real_draft_len == 7
    assert (real.py_real_draft_len, handed_off.py_real_draft_len) == (3, 3)

    context = _request()
    _record([], 3, contexts=(context,), drafts_context=False)
    assert _record([context], 3) == [0]


def _preparer(
    monkeypatch: pytest.MonkeyPatch,
    hooks: RuntimeHooks,
    spec_config: MTPDecodingConfig | None = _SCHEDULED,
    *,
    forced: str = "0",
    is_spec_decode: bool = True,
) -> DecoderInputPreparer:
    """A host-side input preparer of a model with ``hooks``."""
    monkeypatch.setenv(FORCE_NUM_ACCEPTED_TOKENS_ENV_VAR, forced)
    rows = 16
    buffers = SimpleNamespace(
        input_ids_cuda=torch.zeros(rows, dtype=torch.int32),
        position_ids_cuda=torch.zeros(rows, dtype=torch.int32),
        draft_tokens_cuda=torch.zeros(rows, dtype=torch.int32),
        gather_ids_cuda=torch.zeros(rows, dtype=torch.int32),
    )
    config = SimpleNamespace(
        is_spec_decode=is_spec_decode,
        spec_config=spec_config,
        disable_overlap_scheduler=False,
        use_mrope=False,
        enable_attention_dp=False,
    )
    return DecoderInputPreparer(
        buffers=buffers,
        config=config,
        mapping=Mapping(),
        dist=None,
        model=SimpleNamespace(runtime_hooks=hooks),
        get_runtime_tokens_per_gen_step=lambda draft_len: draft_len + 1,
        iter_states={},
        lora=None,
        use_beam_search=False,
        steady_gen_cache_supported=True,
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "hooks,spec_config,forced,is_spec_decode,tracked,records",
    [
        (_HOOKED, _SCHEDULED, "0", True, True, True),
        (DEFAULT_RUNTIME_HOOKS, _SCHEDULED, "0", True, False, False),
        (_HOOKED, _mtp(use_rejection_sampling=True), "0", True, False, False),
        (_HOOKED, _SCHEDULED, "2", True, False, True),
        (DEFAULT_RUNTIME_HOOKS, _SCHEDULED, "2", True, False, True),
        (_HOOKED, None, "0", False, False, False),
    ],
    ids=["opted_in", "not_opted_in", "fixed_length", "forced", "forced_not_opted_in", "no_spec"],
)
def test_input_preparer_records_widths_only_where_the_model_opts_in(
    monkeypatch: pytest.MonkeyPatch,
    hooks: RuntimeHooks,
    spec_config: MTPDecodingConfig | None,
    forced: str,
    is_spec_decode: bool,
    tracked: bool,
    records: bool,
) -> None:
    preparer = _preparer(
        monkeypatch, hooks, spec_config, forced=forced, is_spec_decode=is_spec_decode
    )
    assert preparer._track_draft_prob_lens is tracked
    assert preparer._records_draft_widths is records
    assert preparer._mark_real_drafts is (records and not tracked)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "hooks,spec_config,tracked",
    [
        (_HOOKED, _SCHEDULED, True),
        (DEFAULT_RUNTIME_HOOKS, _SCHEDULED, False),
        (_HOOKED, _mtp(use_rejection_sampling=True), False),
    ],
    ids=["opted_in", "not_opted_in", "fixed_length"],
)
def test_metadata_tracks_widths_only_where_the_model_opts_in(
    monkeypatch: pytest.MonkeyPatch,
    hooks: RuntimeHooks,
    spec_config: MTPDecodingConfig,
    tracked: bool,
) -> None:
    """``DecoderMetadata.setup_speculative`` sets the flag that allocates ``draft_prob_lens``.

    Without the flag, the widths that the input preparation records reach no buffer, and the
    first write raises.
    """
    monkeypatch.setenv(FORCE_NUM_ACCEPTED_TOKENS_ENV_VAR, "0")
    monkeypatch.setattr(decoder_metadata, "create_spec_metadata", lambda *args: SimpleNamespace())
    runner_metadata = object.__new__(decoder_metadata.DecoderMetadata)
    runner_metadata._config = SimpleNamespace(spec_config=spec_config)
    runner_metadata.mapping = None
    runner_metadata.model = SimpleNamespace(config=None, spec_worker=None)
    runner_metadata.runtime_hooks = hooks
    runner_metadata.spec_metadata = None
    spec_metadata = runner_metadata.setup_speculative(None)
    assert getattr(spec_metadata, "track_draft_prob_lens", False) is tracked


@pytest.mark.cpu_only
@pytest.mark.parametrize("mode", ["not_opted_in", "opted_in", "forced"])
def test_build_inputs_publishes_widths_instead_of_padding_one_hots(
    monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    """Without the hook the pass writes the padding one-hot rows exactly as before."""
    preparer = _preparer(
        monkeypatch,
        DEFAULT_RUNTIME_HOOKS if mode == "not_opted_in" else _HOOKED,
        forced="2" if mode == "forced" else "0",
    )
    host = HostInputs(
        use_mrope=False,
        mrope_dummy_seq_slot=0,
        extra_inputs=_NO_EXTRA_INPUTS,
        context_prompt_lookahead=None,
        lists=HostLists(
            request_ids=[11, 12],
            draft_lens=[3, 3],
            gather_ids=list(range(8)),
            padding_gen_slots=[5],
            real_draft_rows=[True, False],
            draft_prob_lens=[3, 1],
        ),
    )
    host.virtual_num_tokens = 8
    spec_metadata = Mock(context_prompt_lookahead_tokens=None)

    inputs = preparer._build_inputs(
        host, ScheduledRequests(), None, spec_metadata, None, {}, None, runtime_draft_len=3
    )

    assert inputs["spec_metadata"] is spec_metadata
    spec_metadata.prepare.assert_called_once_with()
    calls = {
        name: getattr(spec_metadata, name).call_args_list
        for name in (
            "write_padding_onehot_draft_probs",
            "write_draft_prob_lens",
            "write_real_draft_rows",
        )
    }
    expected = {
        "not_opted_in": ("write_padding_onehot_draft_probs", ([5], 3)),
        "opted_in": ("write_draft_prob_lens", ([3, 1],)),
        "forced": ("write_real_draft_rows", ([True, False], [3, 1])),
    }[mode]
    for name, call_list in calls.items():
        assert [call.args for call in call_list] == ([expected[1]] if name == expected[0] else [])


@pytest.mark.cpu_only
def test_recorded_widths_reach_the_metadata_or_fail_loudly() -> None:
    """Widths written for metadata without the buffer would leave acceptance on the stale slot
    rows, so the write raises instead; an empty list keeps the last widths."""
    metadata = SimpleNamespace(draft_prob_lens=None, use_rejection_sampling=True)
    with pytest.raises(RuntimeError, match="track_draft_prob_lens"):
        SpecMetadata.write_draft_prob_lens(metadata, [1])
    metadata.draft_prob_lens = torch.zeros(4, dtype=torch.int32)
    SpecMetadata.write_draft_prob_lens(metadata, [3, 1])
    SpecMetadata.write_draft_prob_lens(metadata, [])
    assert metadata.draft_prob_lens.tolist() == [3, 1, 0, 0]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="prepares inputs into CUDA buffers")
def test_full_pass_records_widths_and_writes_no_padding_one_hot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A full pass of a model that opts in: a row widened from one draft to two publishes width
    1, consumes its one-hot flag without a write, and records its new width."""
    monkeypatch.setenv(FORCE_NUM_ACCEPTED_TOKENS_ENV_VAR, "0")
    spec_config = MTPDecodingConfig(
        max_draft_len=2, draft_len_schedule={1: 2, 4: 1}, use_rejection_sampling=True
    )
    config = decoder_config(spec_config=spec_config)
    model = DummyModel(config.dtype)
    model.runtime_hooks = _HOOKED
    preparer = input_preparer(
        config, model=model, buffers=DecoderInputBuffers.for_config(config, False)
    )
    assert preparer._track_draft_prob_lens
    with managed_kv_cache(model=model) as kv_cache_manager:
        attn_metadata = AttentionMetadata(
            max_num_requests=4, max_num_tokens=32, kv_cache_manager=kv_cache_manager
        )
        attn_metadata.is_cuda_graph = False
        spec_metadata = Mock(
            _force_non_greedy_for_capture=False, context_prompt_lookahead_tokens=None
        )
        generation = _create_request_with_tokens([50, 51, 52, 53, 54], 2)
        generation.py_seq_slot = 1
        generation.py_draft_tokens = [9, 0]
        generation.py_real_draft_len = 1
        generation.py_needs_onehot_draft_probs = True
        batch = ScheduledRequests()
        batch.generation_requests = [generation]

        preparer.prepare_inputs(
            scheduled_requests=batch,
            kv_cache_manager=kv_cache_manager,
            attn_metadata=attn_metadata,
            spec_metadata=spec_metadata,
            resource_manager=ResourceManager(
                {ResourceManagerType.KV_CACHE_MANAGER: kv_cache_manager}
            ),
            enable_spec_decode=True,
            runtime_draft_len=2,
            is_dummy=False,
        )

    spec_metadata.write_draft_prob_lens.assert_called_once_with([1])
    spec_metadata.write_padding_onehot_draft_probs.assert_not_called()
    spec_metadata.write_real_draft_rows.assert_not_called()
    assert generation.py_real_draft_len == 2
    assert not generation.py_needs_onehot_draft_probs

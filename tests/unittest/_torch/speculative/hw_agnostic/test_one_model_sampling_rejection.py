# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for admission-time rejection of sampling features the
one-model speculative path cannot honor.

``SpecSampler.validate_request`` has always rejected min_length,
no_repeat_ngram_size and top_p_decay, and bad_words and embedding_bias on a
deploy that cannot serve them, but it runs on the executor's admission path.
For a streaming OpenAI request that is too late: the
frontend has already answered 200 and opened the response stream, so the client
receives a truncated stream (``ClientPayloadError`` / ``TransferEncodingError``)
that is indistinguishable from a network fault rather than a status code.

``LLM._check_arguments`` now runs the same rules while ``generate_async`` is
still synchronous, so the request gets a structured 4xx instead. These tests pin
three things: the frontend predicate fires on each feature, it stays silent for
modes that keep TorchSampler (which implements them), and both sides raise the
identical message so they cannot drift apart.
"""

import types

import pytest
import torch

from tensorrt_llm import SamplingParams
from tensorrt_llm._torch.pyexecutor._util import create_torch_sampler_args
from tensorrt_llm._torch.pyexecutor.llm_request import executor_request_to_llm_request
from tensorrt_llm._torch.pyexecutor.request_inputs import ExecutorRequest, PythonRequestInputs
from tensorrt_llm._torch.speculative import logit_edits
from tensorrt_llm._torch.speculative.spec_sampler_base import (
    LOGIT_EDITS_DISABLED_MSG,
    LOGIT_EDITS_MODE_MSG,
    LOGIT_EDITS_RELAXED_ACCEPTANCE_MSG,
    LOGIT_EDITS_TREE_MSG,
    PENALTY_MODE_MSG,
    PENALTY_RELAXED_ACCEPTANCE_MSG,
    PENALTY_TREE_MSG,
    UNSUPPORTED_LOGITS_POST_PROCESSOR_MSG,
    UNSUPPORTED_LOGPROBS_FORMAT_MSG,
    UNSUPPORTED_LOGPROBS_GUIDED_MSG,
    UNSUPPORTED_LOGPROBS_MODEL_MSG,
    UNSUPPORTED_LOGPROBS_RAGGED_MSG,
    UNSUPPORTED_MIN_LENGTH_MSG,
    UNSUPPORTED_MIN_P_MSG,
    UNSUPPORTED_NO_REPEAT_NGRAM_MSG,
    UNSUPPORTED_PROCESSED_LOGPROBS_MSG,
    UNSUPPORTED_TOP_P_DECAY_MSG,
    SpecSampler,
    _is_sampled_temperature_only,
    logit_edits_unsupported_reason,
    model_target_logprobs_unsupported_reason,
    one_model_sampling_rejection_reason,
    penalty_unsupported_reason,
    verifies_through_edit_pass,
)
from tensorrt_llm.bindings import executor as trtllm
from tensorrt_llm.executor.utils import RequestError, RequestRejectedError
from tensorrt_llm.llmapi import LLM
from tensorrt_llm.llmapi.llm_args import (
    DSparkDecodingConfig,
    MTPDecodingConfig,
    NGramDecodingConfig,
    SADecodingConfig,
    SaveHiddenStatesDecodingConfig,
    UserProvidedDecodingConfig,
)
from tensorrt_llm.sampling_params import GuidedDecodingParams

# (id, SamplingParams kwargs, expected message). Every entry is a value the
# OpenAI frontend can send today.
UNSUPPORTED_CASES = [
    ("min_tokens", dict(min_tokens=16), UNSUPPORTED_MIN_LENGTH_MSG),
    ("bad_token_ids", dict(bad_token_ids=[7]), LOGIT_EDITS_DISABLED_MSG),
    ("bad", dict(bad="nope"), LOGIT_EDITS_DISABLED_MSG),
    ("no_repeat_ngram_size", dict(no_repeat_ngram_size=3), UNSUPPORTED_NO_REPEAT_NGRAM_MSG),
    ("top_p_decay", dict(top_p_decay=0.5), UNSUPPORTED_TOP_P_DECAY_MSG),
    (
        "logits_processor",
        dict(logits_processor=lambda req_id, logits, ids, stream, client_id: None),
        UNSUPPORTED_LOGITS_POST_PROCESSOR_MSG,
    ),
]

# Values a frontend forwards explicitly at their neutral setting. These must not
# be rejected, or every default OpenAI request would 400 under SA.
NEUTRAL_CASES = [
    ("min_tokens_zero", dict(min_tokens=0)),
    ("no_repeat_ngram_zero", dict(no_repeat_ngram_size=0)),
    # top_p_decay == 1.0 means "no decay"; top_p_min / top_p_reset_ids alone do
    # not activate dynamic behavior either.
    ("top_p_decay_one", dict(top_p_decay=1.0)),
    ("top_p_min_only", dict(top_p_min=0.1)),
    ("plain_greedy", dict(temperature=0.0, top_k=1, max_tokens=8)),
]


class _ArgsOnlyLLM:
    """Drives LLM's real argument checks without a checkpoint or a GPU.

    ``_check_arguments`` reads only ``self.args`` on this path, and the logic
    under test is pure config inspection -- building a real LLM would need
    weights and GPUs to assert something neither influences.
    """

    _check_arguments = LLM._check_arguments
    _check_one_model_speculative_sampling = LLM._check_one_model_speculative_sampling
    _is_remote_engine_frontend = False

    def __init__(self, spec_config):
        self.args = types.SimpleNamespace(
            backend="pytorch",
            enable_chunked_prefill=True,
            max_num_tokens=None,
            speculative_config=spec_config,
        )


def _check_arguments(spec_config, sampling_params):
    _ArgsOnlyLLM(spec_config)._check_arguments(
        prompt_len=8,
        sampling_params=sampling_params,
        is_gen_only=False,
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "name,kwargs,expected", UNSUPPORTED_CASES, ids=[case[0] for case in UNSUPPORTED_CASES]
)
def test_rejection_reason_names_the_feature(name, kwargs, expected):
    assert one_model_sampling_rejection_reason(SamplingParams(**kwargs)) == expected
    # None of these depend on the deploy's sampling mode.
    assert (
        one_model_sampling_rejection_reason(SamplingParams(**kwargs), fused_sampling=True)
        == expected
    )


@pytest.mark.cpu_only
def test_embedding_bias_is_rejected():
    # Kept out of the parametrized table: a tensor field cannot be compared by
    # value in an id-generating parametrize list.
    params = SamplingParams(embedding_bias=torch.zeros(16))
    assert one_model_sampling_rejection_reason(params) == LOGIT_EDITS_DISABLED_MSG


@pytest.mark.cpu_only
@pytest.mark.parametrize("name,kwargs", NEUTRAL_CASES, ids=[case[0] for case in NEUTRAL_CASES])
def test_neutral_values_are_not_rejected(name, kwargs):
    assert one_model_sampling_rejection_reason(SamplingParams(**kwargs)) is None


@pytest.mark.cpu_only
def test_no_sampling_params_is_not_rejected():
    assert one_model_sampling_rejection_reason(None) is None


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "name,kwargs,expected", UNSUPPORTED_CASES, ids=[case[0] for case in UNSUPPORTED_CASES]
)
def test_check_arguments_raises_before_submission_under_sa(name, kwargs, expected):
    """SA is one-engine, so the request must fail while generate_async is
    still synchronous -- that is what turns the aborted stream into a 4xx."""
    spec_config = SADecodingConfig(max_draft_len=4, max_matching_ngram_size=-1)
    with pytest.raises(RequestRejectedError) as excinfo:
        _check_arguments(spec_config, SamplingParams(**kwargs))
    assert str(excinfo.value) == expected


@pytest.mark.cpu_only
@pytest.mark.parametrize("name,kwargs", NEUTRAL_CASES, ids=[case[0] for case in NEUTRAL_CASES])
def test_check_arguments_admits_neutral_requests_under_sa(name, kwargs):
    spec_config = SADecodingConfig(max_draft_len=4, max_matching_ngram_size=-1)
    _check_arguments(spec_config, SamplingParams(**kwargs))


@pytest.mark.cpu_only
def test_check_arguments_admits_when_speculation_is_off():
    _check_arguments(None, SamplingParams(min_tokens=16))


@pytest.mark.cpu_only
def test_check_arguments_admits_drafter_modes():
    """NGram drafts with a separate pass and keeps TorchSampler, which
    implements the one-model-rejected features other than top_p_decay."""
    spec_config = NGramDecodingConfig(max_draft_len=4, max_matching_ngram_size=2)
    assert not spec_config.spec_dec_mode.use_one_engine()
    _check_arguments(spec_config, SamplingParams(min_tokens=16))


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "spec_config",
    [
        pytest.param(
            NGramDecodingConfig(max_draft_len=4, max_matching_ngram_size=2),
            id="ngram",
        ),
        pytest.param(
            UserProvidedDecodingConfig(max_draft_len=4, drafter=object()),
            id="user_provided",
        ),
    ],
)
def test_check_arguments_rejects_top_p_decay_under_drafter_modes(spec_config):
    with pytest.raises(ValueError, match="top_p_decay") as excinfo:
        _check_arguments(spec_config, SamplingParams(top_p_decay=0.5))
    from tensorrt_llm._torch.pyexecutor.sampler.top_p_decay import (
        UNSUPPORTED_SPECULATIVE_DRAFT_TOKENS_MSG,
    )

    assert str(excinfo.value) == UNSUPPORTED_SPECULATIVE_DRAFT_TOKENS_MSG
    # Neutral decay controls and plain sampling stay admitted.
    _check_arguments(spec_config, SamplingParams(top_p_decay=1.0))
    _check_arguments(spec_config, SamplingParams(top_p_min=0.1))
    _check_arguments(spec_config, SamplingParams(top_p_reset_ids=5))
    _check_arguments(spec_config, SamplingParams(top_p=0.9))


@pytest.mark.cpu_only
def test_check_arguments_admits_top_p_decay_for_save_hidden_states():
    spec_config = SaveHiddenStatesDecodingConfig(output_directory="/tmp")
    _check_arguments(spec_config, SamplingParams(top_p_decay=0.5))


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "spec_config,expected",
    [
        pytest.param(None, False, id="none"),
        pytest.param(
            NGramDecodingConfig(max_draft_len=4, max_matching_ngram_size=2),
            True,
            id="ngram",
        ),
        pytest.param(
            UserProvidedDecodingConfig(max_draft_len=4, drafter=object()),
            True,
            id="user_provided",
        ),
        pytest.param(
            SaveHiddenStatesDecodingConfig(output_directory="/tmp"),
            False,
            id="save_hidden_states",
        ),
    ],
)
def test_create_torch_sampler_args_sets_has_speculative_draft_tokens(spec_config, expected):
    args = create_torch_sampler_args(
        max_seq_len=128,
        speculative_config=spec_config,
        max_beam_width=1,
        disable_overlap_scheduler=True,
        enable_async_worker=False,
        enable_speculative_beam_history_d2h=False,
        max_num_sequences=8,
        share_beam_search_state=False,
    )
    assert args.has_speculative_draft_tokens is expected


# The executor-side helper decides these from py_ fields alone, so a stub
# request is enough. min_p and top_p_decay are decided from the C++
# SamplingConfig instead; their executor branches are exercised through the
# full validate_request below.
EXECUTOR_SIDE_CASES = [
    ("min_length", dict(py_min_length=16), UNSUPPORTED_MIN_LENGTH_MSG),
    ("bad_words", dict(py_bad_words=[[7]]), LOGIT_EDITS_DISABLED_MSG),
    ("no_repeat_ngram_size", dict(py_no_repeat_ngram_size=3), UNSUPPORTED_NO_REPEAT_NGRAM_MSG),
]


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "name,fields,expected", EXECUTOR_SIDE_CASES, ids=[case[0] for case in EXECUTOR_SIDE_CASES]
)
def test_executor_side_check_still_rejects(name, fields, expected):
    """The executor-side check is the backstop for submission paths that skip
    the LLM API, so moving the rejection earlier must not remove it. It raises
    the same shared constant, so a client cannot get two different explanations
    for one cause."""
    neutral = dict(
        py_min_length=None, py_bad_words=None, py_no_repeat_ngram_size=None, py_embedding_bias=None
    )
    request = types.SimpleNamespace(**{**neutral, **fields})
    with pytest.raises(ValueError) as excinfo:
        SpecSampler._validate_unsupported_logits_processors(request)
    assert str(excinfo.value) == expected


@pytest.mark.cpu_only
def test_executor_side_check_rejects_embedding_bias():
    request = types.SimpleNamespace(
        py_min_length=None,
        py_bad_words=None,
        py_no_repeat_ngram_size=None,
        py_embedding_bias=torch.zeros(16),
    )
    with pytest.raises(ValueError) as excinfo:
        SpecSampler._validate_unsupported_logits_processors(request)
    assert str(excinfo.value) == LOGIT_EDITS_DISABLED_MSG


def _executor_request(**sampling_config_overrides) -> types.SimpleNamespace:
    """A stub LlmRequest for the full ``validate_request`` path.

    ``validate_request`` and the ``_request_get_sampling_params`` helper it
    reaches through ``top_p_decay_active`` read only these fields; every value
    is neutral unless overridden.
    """
    sampling_config = types.SimpleNamespace(
        temperature=None,
        top_p=None,
        top_k=None,
        min_p=None,
        top_p_decay=None,
        top_p_min=None,
        top_p_reset_ids=None,
        beam_width=1,
        beam_width_array=None,
        length_penalty=None,
        beam_search_diversity_rate=None,
        early_stopping=None,
        repetition_penalty=None,
        presence_penalty=None,
        frequency_penalty=None,
    )
    for name, value in sampling_config_overrides.items():
        setattr(sampling_config, name, value)
    return types.SimpleNamespace(
        py_return_context_logits=False,
        py_return_generation_logits=False,
        py_return_log_probs=False,
        py_guided_decoding_params=None,
        py_min_length=None,
        py_bad_words=None,
        py_no_repeat_ngram_size=None,
        py_embedding_bias=None,
        py_beam_width=1,
        is_context_init_state=True,
        get_beam_width_by_iter=lambda for_next_iteration=False: 1,
        sampling_config=sampling_config,
    )


def _validate_on_executor(request, **sampler_overrides) -> None:
    """Run the real ``validate_request`` against a minimal sampler stand-in."""
    sampler = types.SimpleNamespace(
        _validate_unsupported_logits_processors=(
            SpecSampler._validate_unsupported_logits_processors
        ),
        _enable_penalty=False,
        _penalty_unsupported_reason=None,
        _fused_sampling=False,
    )
    for name, value in sampler_overrides.items():
        setattr(sampler, name, value)
    SpecSampler.validate_request(sampler, request)


# min_p and top_p_decay come from the C++ SamplingConfig, not py_ fields, so
# they need the full validate_request rather than the logits-processor helper.
# These are the backstops for submission paths that bypass the LLM API: a
# regression here would return a different (or no) error after stream setup.
@pytest.mark.cpu_only
def test_executor_side_check_rejects_min_p_outside_the_fused_mode():
    with pytest.raises(ValueError) as excinfo:
        _validate_on_executor(_executor_request(min_p=0.1))
    assert str(excinfo.value) == UNSUPPORTED_MIN_P_MSG


@pytest.mark.cpu_only
def test_executor_side_check_still_rejects_top_p_decay():
    with pytest.raises(ValueError) as excinfo:
        _validate_on_executor(_executor_request(top_p_decay=0.5))
    assert str(excinfo.value) == UNSUPPORTED_TOP_P_DECAY_MSG


@pytest.mark.cpu_only
def test_executor_side_check_admits_a_neutral_request():
    """The stub covers every field the path reads; a neutral request passes."""
    _validate_on_executor(_executor_request())


@pytest.mark.cpu_only
def test_executor_side_check_admits_an_empty_post_processor_list():
    """An empty list is what a request without callbacks may carry: not rejected."""
    request = _executor_request()
    request.py_logits_post_processors = []
    _validate_on_executor(request)


@pytest.mark.cpu_only
@pytest.mark.parametrize("with_sampling_config", [True, False])
def test_executor_side_check_rejects_a_post_processor_on_the_full_path(
    with_sampling_config: bool,
) -> None:
    """Reject callbacks at admission, before the worker selects tokens."""
    request = _executor_request()
    if not with_sampling_config:
        request.sampling_config = None
    request.py_logits_post_processors = [lambda req_id, logits, ids, stream, client_id: None]
    with pytest.raises(ValueError) as excinfo:
        _validate_on_executor(request)
    assert str(excinfo.value) == UNSUPPORTED_LOGITS_POST_PROCESSOR_MSG


def _mode(*, eagle3: bool = False, sa: bool = False) -> types.SimpleNamespace:
    return types.SimpleNamespace(is_eagle3_one_model=lambda: eagle3, is_sa=lambda: sa)


def _spec_config(**overrides) -> types.SimpleNamespace:
    """The fields ``logit_edits_unsupported_reason`` reads, for a linear Eagle3 deploy
    that enabled the logits edits."""
    config = dict(
        enable_penalty=True,
        use_dynamic_tree=False,
        dynamic_tree_max_topK=None,
        use_relaxed_acceptance_for_thinking=False,
        spec_dec_mode=_mode(eagle3=True),
    )
    config.update(overrides)
    return types.SimpleNamespace(**config)


@pytest.mark.cpu_only
def test_logit_edits_are_supported_on_an_enabled_linear_deploy():
    assert logit_edits_unsupported_reason(_spec_config()) is None


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "overrides,expected",
    [
        (dict(enable_penalty=False), LOGIT_EDITS_DISABLED_MSG),
        (dict(use_dynamic_tree=True, dynamic_tree_max_topK=4), LOGIT_EDITS_TREE_MSG),
        # MTP picks its tree worker on the flag alone, whatever the top-K.
        (
            dict(use_dynamic_tree=True, dynamic_tree_max_topK=1, spec_dec_mode=_mode()),
            LOGIT_EDITS_TREE_MSG,
        ),
        (dict(use_relaxed_acceptance_for_thinking=True), LOGIT_EDITS_RELAXED_ACCEPTANCE_MSG),
        (dict(spec_dec_mode=_mode(sa=True)), LOGIT_EDITS_MODE_MSG),
    ],
    ids=["disabled", "dynamic_tree", "mtp_top1_tree", "relaxed_acceptance", "sa"],
)
def test_logit_edits_unsupported_reason_names_the_deploy_limit(overrides, expected):
    assert logit_edits_unsupported_reason(_spec_config(**overrides)) == expected


@pytest.mark.cpu_only
def test_eagle3_top1_tree_serves_logit_edits_and_penalties():
    """Eagle3 hands a tree of top-K 1 to its linear worker, which verifies through the
    logits-edit pass."""
    spec_config = _spec_config(use_dynamic_tree=True, dynamic_tree_max_topK=1)
    assert verifies_through_edit_pass(spec_config)
    assert logit_edits_unsupported_reason(spec_config) is None
    assert penalty_unsupported_reason(spec_config) is None


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "overrides,edits_expected,penalty_expected",
    [
        (dict(), None, None),
        (
            dict(use_dynamic_tree=True, dynamic_tree_max_topK=4),
            LOGIT_EDITS_TREE_MSG,
            PENALTY_TREE_MSG,
        ),
        (
            dict(use_relaxed_acceptance_for_thinking=True),
            LOGIT_EDITS_RELAXED_ACCEPTANCE_MSG,
            PENALTY_RELAXED_ACCEPTANCE_MSG,
        ),
        (dict(spec_dec_mode=_mode(sa=True)), LOGIT_EDITS_MODE_MSG, PENALTY_MODE_MSG),
    ],
    ids=["linear", "dynamic_tree", "relaxed_acceptance", "sa"],
)
def test_penalties_and_logit_edits_share_the_deploy_limits(
    overrides, edits_expected, penalty_expected
):
    """One predicate decides both: a deploy whose worker verifies outside the logits-edit
    pass serves neither, and the pass stays off there."""
    spec_config = _spec_config(**overrides)
    assert logit_edits_unsupported_reason(spec_config) == edits_expected
    assert penalty_unsupported_reason(spec_config) == penalty_expected
    assert verifies_through_edit_pass(spec_config) is (penalty_expected is None)


@pytest.mark.cpu_only
def test_executor_side_check_rejects_penalties_the_deploy_cannot_serve():
    request = _executor_request(repetition_penalty=1.2)
    _validate_on_executor(request, _enable_penalty=True)
    with pytest.raises(ValueError) as excinfo:
        _validate_on_executor(
            request,
            _enable_penalty=True,
            _penalty_unsupported_reason=PENALTY_RELAXED_ACCEPTANCE_MSG,
        )
    assert str(excinfo.value) == PENALTY_RELAXED_ACCEPTANCE_MSG


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "flags,expected",
    [
        (dict(), None),
        (dict(use_relaxed_acceptance_for_thinking=True), LOGIT_EDITS_RELAXED_ACCEPTANCE_MSG),
    ],
    ids=["strict", "relaxed_acceptance"],
)
def test_multi_layer_mtp_checkpoint_is_decided_alike_on_both_sides(flags, expected):
    """The LLM API holds the MTP config before the checkpoint fills in its layer count and
    reads it as MTP-Eagle, while the executor resolves a 3-layer checkpoint to vanilla
    MTP. Both must decide a request alike, or the executor rejects it after the stream
    has opened."""
    frontend_config = MTPDecodingConfig(max_draft_len=3, enable_penalty=True, **flags)
    executor_config = MTPDecodingConfig(max_draft_len=3, enable_penalty=True, **flags)
    executor_config.num_nextn_predict_layers = 3
    assert frontend_config.spec_dec_mode.is_mtp_eagle_one_model()
    assert executor_config.spec_dec_mode.is_mtp_vanilla()

    assert logit_edits_unsupported_reason(frontend_config) == expected
    assert logit_edits_unsupported_reason(executor_config) == expected

    bias = torch.zeros(16)
    bias[3] = -5.0
    params = SamplingParams(embedding_bias=bias, bad_token_ids=[7])
    if expected is None:
        _check_arguments(frontend_config, params)
    else:
        with pytest.raises(RequestError) as excinfo:
            _check_arguments(frontend_config, params)
        assert str(excinfo.value) == expected


@pytest.mark.cpu_only
def test_sa_config_does_not_serve_logit_edits_even_when_enabled():
    """The real config object: SA verifies outside the logits-edit pass."""
    spec_config = SADecodingConfig(max_draft_len=4, max_matching_ngram_size=-1, enable_penalty=True)
    assert logit_edits_unsupported_reason(spec_config) == LOGIT_EDITS_MODE_MSG


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "bias",
    [torch.tensor([0.0] * 3 + [-5.0]), [0.0] * 3 + [-5.0], ((3, -5.0),)],
    ids=["tensor", "list", "sparse"],
)
def test_enabled_deploy_admits_embedding_bias_and_bad_words(bias):
    """Every SamplingParams form; the executor always holds the sparse one."""
    params = SamplingParams(embedding_bias=bias, bad_token_ids=[7])
    assert one_model_sampling_rejection_reason(params, logit_edits_unsupported=None) is None

    # Handed over as the worker hands it over: a tuple as is, any other form as a dense
    # tensor, which the executor turns into the sparse form.
    sparse = bias if isinstance(bias, tuple) else None
    dense = None if sparse else torch.as_tensor(bias, dtype=torch.float32)
    native = trtllm.Request(input_token_ids=[1, 2, 3], max_tokens=8, embedding_bias=dense)
    request = executor_request_to_llm_request(
        0,
        ExecutorRequest(native, PythonRequestInputs(sparse_embedding_bias=sparse)),
        child_req_ids=[],
        exclude_last_generation_logits=False,
    )
    assert request.py_embedding_bias == ((3, -5.0),)
    request.py_bad_words = [[7], [1, 2, 3]]
    SpecSampler._validate_unsupported_logits_processors(request, logit_edits_unsupported=None)
    request.py_seq_slot = 0
    state = logit_edits.LogitEditState.create(slot_capacity=1, vocab_size=4, device="cpu")
    state.observe([request])
    logits = torch.zeros((1, 4))
    logit_edits.apply_embedding_bias(logits, state, torch.tensor([0]))
    assert logits[0].tolist() == [0.0, 0.0, 0.0, -5.0]


@pytest.mark.cpu_only
def test_enabled_deploy_still_reports_its_own_limit():
    """A deploy-level reason wins over the per-request capacity check."""
    params = SamplingParams(bad_token_ids=[7])
    assert (
        one_model_sampling_rejection_reason(params, logit_edits_unsupported=LOGIT_EDITS_TREE_MSG)
        == LOGIT_EDITS_TREE_MSG
    )


@pytest.mark.cpu_only
def test_enabled_deploy_rejects_edits_past_the_slot_tables():
    """Both sides return the capacity reason, so they cannot drift apart."""
    dense_bias = torch.ones(logit_edits.MAX_BIAS_TOKENS + 1)
    sparse_bias = tuple((token, 1.0) for token in range(logit_edits.MAX_BIAS_TOKENS + 1))
    too_many_words = [[token] for token in range(logit_edits.MAX_BAD_WORDS + 1)]
    too_long_word = [list(range(logit_edits.MAX_BAD_WORD_LEN + 1))]
    cases = [
        (dict(embedding_bias=dense_bias), dict(py_embedding_bias=dense_bias), "biased tokens"),
        (dict(embedding_bias=sparse_bias), dict(py_embedding_bias=sparse_bias), "biased tokens"),
        (
            dict(embedding_bias=dense_bias.tolist()),
            dict(py_embedding_bias=sparse_bias),
            "biased tokens",
        ),
        (
            dict(bad_token_ids=[word[0] for word in too_many_words]),
            dict(py_bad_words=too_many_words),
            "bad words",
        ),
        (None, dict(py_bad_words=too_long_word), "tokens"),
    ]
    for sampling_kwargs, request_fields, fragment in cases:
        expected = logit_edits.rejection_reason(
            request_fields.get("py_embedding_bias"), request_fields.get("py_bad_words")
        )
        assert expected is not None and fragment in expected
        if sampling_kwargs is not None:
            assert (
                one_model_sampling_rejection_reason(
                    SamplingParams(**sampling_kwargs), logit_edits_unsupported=None
                )
                == expected
            )
        request = types.SimpleNamespace(
            **{
                **dict(
                    py_min_length=None,
                    py_bad_words=None,
                    py_no_repeat_ngram_size=None,
                    py_embedding_bias=None,
                ),
                **request_fields,
            }
        )
        with pytest.raises(ValueError) as excinfo:
            SpecSampler._validate_unsupported_logits_processors(
                request, logit_edits_unsupported=None
            )
        assert str(excinfo.value) == expected


@pytest.mark.cpu_only
def test_slot_tables_admit_edits_at_their_capacity():
    bias = torch.ones(logit_edits.MAX_BIAS_TOKENS)
    sparse_bias = tuple((token, 1.0) for token in range(logit_edits.MAX_BIAS_TOKENS))
    words = [list(range(logit_edits.MAX_BAD_WORD_LEN))] * logit_edits.MAX_BAD_WORDS
    assert logit_edits.rejection_reason(bias, words) is None
    assert logit_edits.rejection_reason(sparse_bias, words) is None
    assert logit_edits.rejection_reason(bias.tolist(), words) is None
    assert logit_edits.rejection_reason(None, None) is None
    # Zero entries and repeats of a token are not counted, so more raw entries than the table
    # holds still fit when they collapse to its capacity.
    extra = tuple((token, 0.0) for token in range(logit_edits.MAX_BIAS_TOKENS, 2048))
    assert logit_edits.rejection_reason(sparse_bias + ((0, 2.0),) * 8 + extra, None) is None
    assert logit_edits.rejection_reason(torch.zeros(2048), None) is None
    # A token whose last entry is zero is not biased.
    overwritten = tuple((token, 1.0) for token in range(logit_edits.MAX_BIAS_TOKENS, 2048))
    assert logit_edits.rejection_reason(sparse_bias + overwritten + extra, None) is None
    # The tables load exactly the entries admission counted.
    state = logit_edits.LogitEditState.create(slot_capacity=1, vocab_size=2048, device="cpu")
    request = types.SimpleNamespace(
        py_seq_slot=0,
        py_embedding_bias=sparse_bias + ((0, 2.0),) + overwritten + extra,
        py_bad_words=None,
        is_context_init_state=True,
        is_last_context_chunk=True,
        get_tokens=lambda beam: [1],
    )
    state.observe([request])
    assert state.bias_ids[0].tolist() == list(range(logit_edits.MAX_BIAS_TOKENS))
    assert state.bias_values[0].tolist() == [2.0] + [1.0] * (logit_edits.MAX_BIAS_TOKENS - 1)
    # Past admission, the table loader still refuses more entries than a row holds.
    request.py_embedding_bias = tuple(
        (token, 1.0) for token in range(logit_edits.MAX_BIAS_TOKENS + 1)
    )
    with pytest.raises(AssertionError, match="exceeds the per-slot bias table"):
        state._bias_entries(request)


# Target logprobs: the LLM API refuses before the stream opens and the executor refuses what bypasses it, both
# with the same message. (id, speculative config, SamplingParams kwargs, expected message or None if admitted.)
LOGPROBS_CASES = [
    (
        "raw",
        MTPDecodingConfig(max_draft_len=3),
        dict(logprobs=0, logprobs_simple_format=True),
        None,
    ),
    (
        "processed_temperature_only",
        MTPDecodingConfig(max_draft_len=3),
        dict(logprobs=0, logprobs_simple_format=True, logprobs_mode="processed", temperature=0.8),
        None,
    ),
    (
        "full_logprobs",
        MTPDecodingConfig(max_draft_len=3),
        dict(logprobs=3),
        UNSUPPORTED_LOGPROBS_FORMAT_MSG,
    ),
    (
        "processed_with_top_p",
        MTPDecodingConfig(max_draft_len=3),
        dict(
            logprobs=0,
            logprobs_simple_format=True,
            logprobs_mode="processed",
            temperature=0.8,
            top_p=0.9,
        ),
        UNSUPPORTED_PROCESSED_LOGPROBS_MSG,
    ),
    (
        "guided_decoding",
        MTPDecodingConfig(max_draft_len=3),
        dict(
            logprobs=0,
            logprobs_simple_format=True,
            guided_decoding=GuidedDecodingParams(json_object=True),
        ),
        UNSUPPORTED_LOGPROBS_GUIDED_MSG,
    ),
    (
        "confidence_scheduling",
        DSparkDecodingConfig.model_construct(enable_confidence_scheduling=True),
        dict(logprobs=0, logprobs_simple_format=True),
        UNSUPPORTED_LOGPROBS_RAGGED_MSG,
    ),
]


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "spec_config,kwargs,expected",
    [c[1:] for c in LOGPROBS_CASES],
    ids=[c[0] for c in LOGPROBS_CASES],
)
def test_logprob_requests_at_admission(spec_config, kwargs, expected):
    if expected is None:
        _check_arguments(spec_config, SamplingParams(**kwargs))
        return
    with pytest.raises(RequestError) as excinfo:
        _check_arguments(spec_config, SamplingParams(**kwargs))
    assert str(excinfo.value) == expected


def _logprob_request(**fields):
    request = _executor_request(seed=None)
    request.py_num_logprobs = 0
    request.py_logprobs_simple_format = True
    request.py_logprobs_mode = fields.pop("mode", "raw")
    request.py_spec_sampling_params = None
    request.py_logits_post_processors = None
    request.py_return_log_probs = True
    for name, value in fields.items():
        setattr(request, name, value)
    return request


@pytest.mark.cpu_only
def test_executor_side_check_for_logprob_requests():
    """The executor re-checks what bypasses the LLM API: the request format and the model's own answer."""
    admit = dict(_target_logprobs_unsupported=None, _model_logprobs_reason=lambda: None)
    _validate_on_executor(_logprob_request(), **admit)
    with pytest.raises(ValueError) as excinfo:
        _validate_on_executor(_logprob_request(py_num_logprobs=2), **admit)
    assert str(excinfo.value) == UNSUPPORTED_LOGPROBS_FORMAT_MSG
    with pytest.raises(ValueError) as excinfo:
        _validate_on_executor(
            _logprob_request(),
            _target_logprobs_unsupported=None,
            _model_logprobs_reason=lambda: UNSUPPORTED_LOGPROBS_MODEL_MSG,
        )
    assert str(excinfo.value) == UNSUPPORTED_LOGPROBS_MODEL_MSG


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "kwargs,expected",
    [
        # Neutral top-p and top-k values filter nothing, as the executor reads them.
        (dict(temperature=0.8, top_p=1.0, top_k=2**31 - 1), True),
        (dict(temperature=0.0), False),
    ],
)
def test_sampled_temperature_only(kwargs, expected):
    assert _is_sampled_temperature_only(SamplingParams(**kwargs)) is expected


@pytest.mark.cpu_only
def test_a_model_is_asked_through_its_wrappers_for_a_worker_that_scores():
    """A model scores its speculative step only through a SpecWorkerBase: one that runs the step itself, or that
    declares its logits unreadable, refuses; a worker is found behind ``language_model`` and ``llm``."""
    from tensorrt_llm._torch.speculative.interface import SpecWorkerBase

    class Scoring(SpecWorkerBase):
        max_draft_len = 3

        def _forward_impl(self, *args, **kwargs):
            pass

    class Declining(Scoring):
        def target_logprobs_unsupported_reason(self):
            return "declined"

    scoring, declining = object.__new__(Scoring), object.__new__(Declining)
    wrapped = types.SimpleNamespace(
        language_model=types.SimpleNamespace(llm=types.SimpleNamespace(spec_worker=scoring))
    )
    assert model_target_logprobs_unsupported_reason(wrapped) is None
    assert (
        model_target_logprobs_unsupported_reason(types.SimpleNamespace(spec_worker=declining))
        == "declined"
    )
    # Its step runs elsewhere: nothing scores it.
    assert (
        model_target_logprobs_unsupported_reason(types.SimpleNamespace(spec_worker=None))
        == UNSUPPORTED_LOGPROBS_MODEL_MSG
    )

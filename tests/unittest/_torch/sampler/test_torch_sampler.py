# Copyright (c) 2025-2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from itertools import product
from types import SimpleNamespace
from typing import Any, Callable, ContextManager, Final, Generator, Optional, TypeVar, cast

import numpy as np
import pytest
import torch
from scipy.stats import power_divergence
from utils.util import UutProvider, assert_no_cuda_sync, force_ampere, run_test_with_warmup

import tensorrt_llm._torch.pyexecutor.sampler.sampler as sampler_module
from tensorrt_llm._torch.pyexecutor.llm_request import (
    LlmRequest,
    LlmRequestState,
    get_draft_token_length,
)
from tensorrt_llm._torch.pyexecutor.sampler import (
    SampleStateTensorsHostTorch,
    SampleStateTorch,
    TorchSampler,
    _BatchedSamplingResult,
    _SeedManager,
)
from tensorrt_llm._torch.pyexecutor.sampler.finish_reasons import FinishReasonsHandler
from tensorrt_llm._torch.pyexecutor.sampler.ops.custom import (
    UNSEEDED_OFFSET_BASE,
    fused_compute_probs_from_logits,
    fused_sample_from_logits_with_probs,
)
from tensorrt_llm._torch.pyexecutor.sampler.ops.vanilla import min_p_renorm_probs
from tensorrt_llm._torch.pyexecutor.sampler.sampler_common import (
    SampleType,
    UtilsSamplingParams,
    _get_max_beam_width,
    _request_get_sampling_params,
)
from tensorrt_llm._torch.pyexecutor.sampler.sampler_features import EmbeddingBiasCache
from tensorrt_llm._torch.pyexecutor.sampler.sampling_resolution import (
    RowSamplingParams,
    SamplingMode,
    SlotSamplingParams,
    request_row_params,
    resolve_row_params,
)
from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests
from tensorrt_llm.bindings import SamplingConfig
from tensorrt_llm.bindings.executor import FinishReason
from tensorrt_llm.sampling_params import EmbeddingBias, LogprobMode, SamplingParams


class TestSetupSamplerStepRequestSelection:
    @staticmethod
    def _make_request(
        *,
        is_attention_dp_dummy: bool = False,
        is_finished: bool = False,
    ) -> LlmRequest:
        return cast(
            LlmRequest,
            SimpleNamespace(
                is_attention_dp_dummy=is_attention_dp_dummy,
                is_finished=is_finished,
            ),
        )

    def test_collect_new_requests_for_setup_includes_adp_dummy_generation_requests(self):
        scheduled_requests = ScheduledRequests()

        context_request = self._make_request()
        finished_context_request = self._make_request(is_finished=True)
        adp_dummy_generation_request = self._make_request(is_attention_dp_dummy=True)
        regular_generation_request = self._make_request()
        finished_adp_dummy_generation_request = self._make_request(
            is_attention_dp_dummy=True, is_finished=True
        )

        scheduled_requests.context_requests_last_chunk = [
            context_request,
            finished_context_request,
        ]
        scheduled_requests.generation_requests = [
            adp_dummy_generation_request,
            regular_generation_request,
            finished_adp_dummy_generation_request,
        ]

        collected = TorchSampler._collect_new_requests_for_setup(scheduled_requests)
        assert len(collected) == 3
        assert collected[0] is context_request
        assert collected[1] is adp_dummy_generation_request
        assert collected[2] is finished_adp_dummy_generation_request


@force_ampere
class TestRowParamsResolution:
    VOCAB_SIZE = 1000
    TOP_K_VALS = [None, 0, 1, 42, 1000]
    TOP_P_VALS = [None, 0, 0.42, 1]
    TEMPERATURE_VALS = [None, 0, 1.42]

    # For non-greedy sampling, the following choices have no effect.
    TOP_P_NEUTRAL_VALS = [None, 1]
    TOP_K_NEUTRAL_VALS = [None, 0, VOCAB_SIZE]
    TEMPERATURE_NEUTRAL_VALS = [None, 1]

    TEMPERATURE_NOT_GREEDY = [0.42] + [t for t in TEMPERATURE_NEUTRAL_VALS if t is not None]

    class MockLlmRequest:
        sampling_config: SamplingConfig
        is_context_init_state: bool  # Torch sampler accesses this, but it does not affect this test
        # Read by the row_stride query in sampler_common; these tests are
        # single-beam, so the static admission width is 1.
        py_beam_width: int

        def get_beam_width_by_iter(
            self, for_next_iteration: bool = False
        ) -> int:  # Torch sampler accesses this, but it does not affect this test
            return self.sampling_config.beam_width

    def _check_params(self, params: SamplingParams):
        # cf. description of 'top_p' in doc-string of SamplingParams and
        # test_top_p_0_disallowed below.
        if params.top_p == 0:
            pytest.skip("top_p = 0 disallowed by tensorrt_llm::executor::SamplingConfig")

    # If this xpasses, update _check_params and doc-string of SamplingParams.
    @pytest.mark.xfail(reason="top_p = 0 disallowed by tensorrt_llm::executor::SamplingConfig")
    def test_top_p_0_disallowed(self):
        params = SamplingParams(top_p=0)
        params._get_sampling_config()

    def _build_mock_llm_request(self, params: SamplingParams) -> LlmRequest:
        request = self.MockLlmRequest()
        request.sampling_config = SamplingConfig(params._get_sampling_config())
        request.is_context_init_state = False  # Not used in this test
        request.py_beam_width = 1
        return cast(LlmRequest, request)

    def _resolve(self, params: SamplingParams) -> RowSamplingParams:
        """The request's row params; a top_k at or above the vocab size reads as
        disabled (0), as the fused kernel treats it."""
        self._check_params(params)
        row = request_row_params(self._build_mock_llm_request(params))
        return row._replace(top_k=0) if row.top_k >= self.VOCAB_SIZE else row

    @staticmethod
    def _sampling(
        *, temperature: float = 1.0, top_k: int = 0, top_p: float = 1.0, min_p: float = 0.0
    ) -> Any:
        return pytest.approx(
            RowSamplingParams(SamplingMode.SAMPLING, temperature, top_k, top_p, min_p)
        )

    def _assert_greedy(self, params: SamplingParams) -> None:
        assert self._resolve(params) == RowSamplingParams(SamplingMode.GREEDY, 1.0, 0, 1.0, 0.0)

    def test_defaults(self):
        # NB: The code in resolve_row_params relies on the default values below.
        default_params = SamplingParams()
        assert default_params.top_k is None
        assert default_params.top_p is None
        assert default_params.temperature is None

    def test_defaults_config(self):
        # NB: The code in resolve_row_params relies on the default values below.
        default_config = SamplingParams()._get_sampling_config()
        assert default_config.top_k is None
        assert default_config.top_p is None
        assert default_config.temperature is None

    def test_defaults_request(self):
        # NB: The code in resolve_row_params relies on the default values below.
        request = self._build_mock_llm_request(SamplingParams())
        default_config = request.sampling_config
        assert default_config.top_k is None
        assert default_config.top_p is None
        assert default_config.temperature is None

    def test_default_is_greedy(self):
        self._assert_greedy(SamplingParams())

    @pytest.mark.parametrize(
        "top_p, top_k",
        [
            pytest.param(top_p, top_k)
            # https://stackoverflow.com/a/75421799, does not work with nested loops
            for (top_k, top_p) in product(TOP_K_VALS, TOP_P_VALS)
        ],
    )
    def test_temperature_0_is_greedy(self, top_p: Optional[float], top_k: Optional[int]):
        self._assert_greedy(SamplingParams(temperature=0, top_p=top_p, top_k=top_k))

    @pytest.mark.parametrize(
        "temperature, top_k",
        [
            pytest.param(temperature, top_k)
            # https://stackoverflow.com/a/75421799, does not work with nested loops
            for (temperature, top_k) in product(TEMPERATURE_VALS, TOP_K_VALS)
        ],
    )
    def test_top_p_0_is_greedy(self, temperature: Optional[float], top_k: Optional[int]):
        self._assert_greedy(SamplingParams(top_p=0, temperature=temperature, top_k=top_k))

    @pytest.mark.parametrize(
        "temperature, top_p",
        [
            pytest.param(temperature, top_p)
            # https://stackoverflow.com/a/75421799, does not work with nested loops
            for (temperature, top_p) in product(TEMPERATURE_VALS, TOP_P_VALS)
        ],
    )
    def test_top_k_1_is_greedy(self, temperature: Optional[float], top_p: Optional[float]):
        self._assert_greedy(SamplingParams(top_p=top_p, temperature=temperature, top_k=1))

    @pytest.mark.parametrize(
        "temperature, trivial_top_p, trivial_top_k",
        [
            pytest.param(temperature, top_p, top_k)
            # https://stackoverflow.com/a/75421799, does not work with nested loops
            for (temperature, top_k, top_p) in product(
                TEMPERATURE_NOT_GREEDY, TOP_K_NEUTRAL_VALS, TOP_P_NEUTRAL_VALS
            )
        ],
    )
    def test_temperature_only(
        self, temperature: float, trivial_top_p: Optional[float], trivial_top_k: Optional[int]
    ):
        params = SamplingParams(temperature=temperature, top_p=trivial_top_p, top_k=trivial_top_k)
        assert self._resolve(params) == self._sampling(temperature=temperature)

    @pytest.mark.parametrize(
        "trivial_temperature, trivial_top_k",
        [
            pytest.param(temperature, top_k)
            # https://stackoverflow.com/a/75421799, does not work with nested loops
            for (temperature, top_k) in product(TEMPERATURE_NEUTRAL_VALS, TOP_K_NEUTRAL_VALS)
        ],
    )
    def test_top_p_only(self, trivial_temperature: Optional[float], trivial_top_k: Optional[int]):
        params = SamplingParams(top_p=0.42, temperature=trivial_temperature, top_k=trivial_top_k)
        assert self._resolve(params) == self._sampling(top_p=0.42)

    @pytest.mark.parametrize(
        "trivial_top_k",
        [
            pytest.param(top_k)
            for top_k in TOP_K_NEUTRAL_VALS  # https://stackoverflow.com/a/75421799
        ],
    )
    def test_top_p_with_temperature(self, trivial_top_k: Optional[int]):
        params = SamplingParams(top_p=0.42, temperature=0.9, top_k=trivial_top_k)
        assert self._resolve(params) == self._sampling(top_p=0.42, temperature=0.9)

    @pytest.mark.parametrize(
        "trivial_temperature, trivial_top_p",
        [
            pytest.param(temperature, top_p)
            # https://stackoverflow.com/a/75421799, does not work with nested loops
            for (temperature, top_p) in product(TEMPERATURE_NEUTRAL_VALS, TOP_P_NEUTRAL_VALS)
        ],
    )
    def test_top_k_only(self, trivial_temperature: Optional[float], trivial_top_p: Optional[float]):
        params = SamplingParams(top_k=42, temperature=trivial_temperature, top_p=trivial_top_p)
        assert self._resolve(params) == self._sampling(top_k=42)

    @pytest.mark.parametrize(
        "trivial_top_p",
        [
            pytest.param(top_p)
            for top_p in TOP_P_NEUTRAL_VALS  # https://stackoverflow.com/a/75421799
        ],
    )
    def test_top_k_with_temperature(self, trivial_top_p: Optional[float]):
        params = SamplingParams(top_k=42, temperature=0.9, top_p=trivial_top_p)
        assert self._resolve(params) == self._sampling(top_k=42, temperature=0.9)

    @pytest.mark.parametrize(
        "trivial_temperature",
        [
            pytest.param(temperature)
            for temperature in TEMPERATURE_NEUTRAL_VALS  # https://stackoverflow.com/a/75421799
        ],
    )
    def test_top_k_top_p(self, trivial_temperature: Optional[float]):
        params = SamplingParams(top_k=42, top_p=0.7, temperature=trivial_temperature)
        assert self._resolve(params) == self._sampling(top_k=42, top_p=0.7)

    def test_top_k_top_p_with_temperature(self):
        params = SamplingParams(top_k=42, top_p=0.7, temperature=0.9)
        assert self._resolve(params) == self._sampling(top_k=42, top_p=0.7, temperature=0.9)

    # --- min_p: composes with any subset of temperature/top_k/top_p ---

    @pytest.mark.parametrize(
        "trivial_temperature, trivial_top_p, trivial_top_k",
        [
            pytest.param(temperature, top_p, top_k)
            for (temperature, top_k, top_p) in product(
                TEMPERATURE_NEUTRAL_VALS, TOP_K_NEUTRAL_VALS, TOP_P_NEUTRAL_VALS
            )
        ],
    )
    def test_min_p_only(
        self,
        trivial_temperature: Optional[float],
        trivial_top_p: Optional[float],
        trivial_top_k: Optional[int],
    ):
        params = SamplingParams(
            min_p=0.1, temperature=trivial_temperature, top_p=trivial_top_p, top_k=trivial_top_k
        )
        assert self._resolve(params) == self._sampling(min_p=0.1)

    def test_min_p_with_temperature(self):
        params = SamplingParams(min_p=0.1, temperature=0.8)
        assert self._resolve(params) == self._sampling(min_p=0.1, temperature=0.8)

    def test_min_p_with_top_k_top_p(self):
        params = SamplingParams(min_p=0.1, top_k=42, top_p=0.7, temperature=0.8)
        assert self._resolve(params) == self._sampling(
            min_p=0.1, top_k=42, top_p=0.7, temperature=0.8
        )

    def test_min_p_0_is_disabled(self):
        params = SamplingParams(min_p=0.0, temperature=0.7)
        assert self._resolve(params) == self._sampling(temperature=0.7)

    def test_min_p_1_is_greedy(self):
        # min_p == 1 keeps only the row max, i.e. an explicit greedy control
        # (like top_p == 0), so it must not reach the sampling path.
        self._assert_greedy(SamplingParams(min_p=1.0, temperature=0.7))

    @pytest.mark.parametrize(
        "greedy_kwargs",
        [
            pytest.param({"top_k": 1}, id="top_k_1"),
            pytest.param({"temperature": 0}, id="temperature_0"),
        ],
    )
    def test_min_p_greedy_triggers_win(self, greedy_kwargs: dict[str, Any]):
        # An explicit greedy trigger collapses to a single token even with min_p.
        self._assert_greedy(SamplingParams(min_p=0.1, **greedy_kwargs))

    def test_param_validation(self):
        with pytest.raises(ValueError, match="require temperature >= 0, got temperature=-1"):
            SamplingParams(temperature=-1)

        with pytest.raises(ValueError, match="require 0 <= top_p <= 1, got top_p=-1"):
            SamplingParams(top_p=-1)

        with pytest.raises(ValueError, match="require 0 <= top_p <= 1, got top_p=2"):
            SamplingParams(top_p=2)

        with pytest.raises(ValueError, match="require top_k >= 0, got top_k=-1"):
            SamplingParams(top_k=-1)

        with pytest.raises(ValueError, match="require 0 <= min_p <= 1, got min_p=-1"):
            SamplingParams(min_p=-1)

        with pytest.raises(ValueError, match="require 0 <= min_p <= 1, got min_p=2"):
            SamplingParams(min_p=2)

    @pytest.mark.parametrize(
        "top_k, top_p",
        [
            pytest.param(top_k, top_p)
            # https://stackoverflow.com/a/75421799, does not work with nested loops
            for (top_k, top_p) in product(TOP_K_NEUTRAL_VALS, TOP_P_NEUTRAL_VALS)
            if (top_k, top_p) != (None, None)
        ],
    )
    def test_trivial_top_k_top_p_not_greedy(self, top_k: Optional[int], top_p: Optional[float]):
        assert self._resolve(SamplingParams(top_k=top_k, top_p=top_p)) == self._sampling()

    def test_beam_search(self):
        row = request_row_params(
            self._build_mock_llm_request(SamplingParams(n=2, use_beam_search=True))
        )
        assert row.mode is SamplingMode.BEAM


@force_ampere
class TestSlotSamplingParams:
    """Admission writes each request's resolved params into its slot."""

    NUM_SLOTS = 4  # the last one is the scratch row

    @staticmethod
    def _request(params: SamplingParams, slot: int, **kwargs: Any) -> LlmRequest:
        return LlmRequest(
            request_id=slot,
            max_new_tokens=4,
            input_tokens=[1],
            sampling_config=SamplingConfig(params._get_sampling_config()),
            seq_slot=slot,
            is_streaming=False,
            **kwargs,
        )

    def _admit(self, store: SlotSamplingParams, requests: list[LlmRequest]) -> None:
        slots = torch.tensor([r.py_seq_slot for r in requests], dtype=torch.int64, device="cuda")
        store.admit(requests, slots)

    @staticmethod
    def _gathered(store: SlotSamplingParams, slots: list[int]) -> list[tuple[float, ...]]:
        temperature, top_k, top_p, min_p = store.gather(
            torch.tensor(slots, dtype=torch.int64, device="cuda")
        )
        return list(zip(*(t.tolist() for t in (temperature, top_k, top_p, min_p))))

    def test_unadmitted_slots_are_neutral(self):
        store = SlotSamplingParams(self.NUM_SLOTS, device="cuda")
        assert store.modes == [SamplingMode.GREEDY] * self.NUM_SLOTS
        assert self._gathered(store, list(range(self.NUM_SLOTS))) == [(1.0, 0, 1.0, 0.0)] * 4

    def test_admit_and_slot_reuse(self):
        store = SlotSamplingParams(self.NUM_SLOTS, device="cuda")
        self._admit(
            store,
            [
                self._request(SamplingParams(temperature=0.5, top_k=7), 0),
                self._request(SamplingParams(), 1),
                self._request(SamplingParams(top_p=0.5, min_p=0.25), 2),
            ],
        )
        assert store.modes[:3] == [
            SamplingMode.SAMPLING,
            SamplingMode.GREEDY,
            SamplingMode.SAMPLING,
        ]
        assert self._gathered(store, [2, 0, 0, 1, 3]) == [
            (1.0, 0, 0.5, 0.25),
            (0.5, 7, 1.0, 0.0),
            (0.5, 7, 1.0, 0.0),
            (1.0, 0, 1.0, 0.0),
            (1.0, 0, 1.0, 0.0),  # scratch row
        ]

        # A new request on a slot replaces everything its previous occupant set.
        self._admit(store, [self._request(SamplingParams(), 0)])
        assert store.modes[0] is SamplingMode.GREEDY
        assert self._gathered(store, [0, 2]) == [(1.0, 0, 1.0, 0.0), (1.0, 0, 0.5, 0.25)]

    def test_admit_records_logprob_needs(self):
        store = SlotSamplingParams(self.NUM_SLOTS, device="cuda")
        params = SamplingParams(temperature=0.5)
        requests = [
            self._request(params, 0),
            self._request(params, 1, return_log_probs=True, logprobs_mode=LogprobMode.PROCESSED),
            self._request(params, 2, return_log_probs=True, logprobs_mode=LogprobMode.RAW),
        ]
        self._admit(store, requests)
        assert store.need_processed_logprobs[:3] == [False, True, False]
        assert store.need_raw_logprobs[:3] == [False, False, True]


@force_ampere
def test_stochastic_requests_share_one_group():
    """Every stochastic request lands in one group, whatever filters it uses, so
    a batch mixing them is sampled in a single fused call."""
    params_list = [
        SamplingParams(temperature=0.8),
        SamplingParams(top_k=50, temperature=0.8),
        SamplingParams(),
        SamplingParams(top_p=0.9, temperature=0.8),
        SamplingParams(top_k=50, top_p=0.9, temperature=0.8),
        SamplingParams(min_p=0.05, temperature=0.8),
    ]
    sampler = TorchSampler(
        TorchSampler.Args(
            max_seq_len=16,
            max_draft_len=0,
            max_num_sequences=len(params_list),
            max_beam_width=1,
            max_total_draft_tokens=0,
        )
    )
    requests = TestSlotSamplingParams._request
    batch = [requests(params, slot) for slot, params in enumerate(params_list)]
    sampler._slot_params.admit(batch, torch.arange(len(batch), dtype=torch.int64, device="cuda"))
    groups = sampler._group_requests(batch, list(range(len(batch))))
    assert [(g.mode, g.req_indices) for g in groups] == [
        (SamplingMode.SAMPLING, [0, 1, 3, 4, 5]),
        (SamplingMode.GREEDY, [2]),
    ]


@force_ampere
def test_grouping_rejects_a_request_not_admitted_to_its_slot():
    """A request whose slot was last admitted for another request fails loudly
    instead of sampling with that request's params."""
    sampler = TorchSampler(
        TorchSampler.Args(
            max_seq_len=16,
            max_draft_len=0,
            max_num_sequences=1,
            max_beam_width=1,
            max_total_draft_tokens=0,
        )
    )
    make_request = TestSlotSamplingParams._request
    admitted = make_request(SamplingParams(temperature=0.8), 0)
    sampler._slot_params.admit([admitted], torch.tensor([0], dtype=torch.int64, device="cuda"))
    sampler._group_requests([admitted], [0])

    unadmitted = make_request(SamplingParams(), 0)
    unadmitted.py_request_id = admitted.py_request_id + 1
    with pytest.raises(AssertionError, match="last admitted for request"):
        sampler._group_requests([unadmitted], [0])


@force_ampere
@pytest.mark.parametrize(
    "draft_len, with_ctx_chunking, with_ctx_last_chunk, with_gen",
    [
        pytest.param(draft_len, with_ctx_chunking, with_ctx_last_chunk, with_gen)
        for (draft_len, with_ctx_chunking, with_ctx_last_chunk, with_gen) in product(
            [0, 3],
            [False, True],
            [False, True],
            [False, True],
        )
        if with_ctx_chunking or with_ctx_last_chunk or with_gen
    ],
)
def test_select_generated_logits(
    draft_len: int, with_ctx_chunking: bool, with_ctx_last_chunk: bool, with_gen: bool
):
    # Currently only checks that this works and does not sync

    device = torch.device("cuda")

    @contextmanager
    def _test_runner(is_warmup: bool) -> Generator[Callable[[], None], None, None]:
        draft_len_req1 = draft_len
        draft_len_req2 = draft_len + 1  # test with different draft lens

        class ContextRequestMock:
            def __init__(self, is_last_context_chunk: bool, return_context_logits: bool):
                self.is_last_context_chunk = is_last_context_chunk
                self.py_draft_tokens = torch.tensor([], dtype=torch.int32, device=device)
                self.sampling_config = SamplingConfig(beam_width=1)
                self._return_context_logits = return_context_logits

            @property
            def py_return_context_logits(self) -> bool:
                return self._return_context_logits

            def get_beam_width_by_iter(
                self, for_next_iteration: bool = False
            ) -> int:  # Torch sampler accesses this, but it does not affect this test
                return self.sampling_config.beam_width

        class GenRequestMock:
            def __init__(self, draft_len: int):
                self.py_draft_tokens = torch.empty(draft_len, dtype=torch.int32, device=device)
                self.sampling_config = SamplingConfig(beam_width=1)
                # Read by the row_stride query in sampler_common.
                self.py_beam_width = 1

            def get_beam_width_by_iter(
                self, for_next_iteration: bool = False
            ) -> int:  # Torch sampler accesses this, but it does not affect this test
                return self.sampling_config.beam_width

        def _build_scheduled_requests() -> ScheduledRequests:
            scheduled_requests = ScheduledRequests()
            scheduled_requests.context_requests_chunking = (
                [
                    # This request is expected to be skipped
                    cast(
                        LlmRequest,
                        ContextRequestMock(is_last_context_chunk=False, return_context_logits=True),
                    )
                ]
                if with_ctx_chunking
                else []
            )
            scheduled_requests.context_requests_last_chunk = (
                [
                    # NB: One request with py_return_context_logits is enough
                    #     to trigger tested code.
                    cast(
                        LlmRequest,
                        ContextRequestMock(is_last_context_chunk=True, return_context_logits=True),
                    ),
                    cast(
                        LlmRequest,
                        ContextRequestMock(is_last_context_chunk=True, return_context_logits=False),
                    ),
                    cast(
                        LlmRequest,
                        ContextRequestMock(is_last_context_chunk=True, return_context_logits=True),
                    ),
                ]
                if with_ctx_last_chunk
                else []
            )

            # NB: Currently this list is not inspected, UUT only checks that this
            #     is not empty.
            scheduled_requests.generation_requests = (
                [
                    cast(LlmRequest, GenRequestMock(draft_len=draft_len_req1)),
                    cast(LlmRequest, GenRequestMock(draft_len=draft_len_req2)),
                ]
                if with_gen
                else []
            )
            return scheduled_requests

        expected_num_requests = with_ctx_last_chunk * 3 + with_gen * 2
        expected_req_num_beams = torch.tensor([1] * expected_num_requests, dtype=torch.int32)

        num_context_logits_prefix_sum = [0]
        if with_ctx_chunking:
            # context req. 1 (assume context len. 10)
            num_context_logits_prefix_sum.append(num_context_logits_prefix_sum[-1] + 10 + 1)
        if with_ctx_last_chunk:
            # context req. 2 (assume context len. 100)
            num_context_logits_prefix_sum.append(num_context_logits_prefix_sum[-1] + 100 + 1)
            # context req. 3 (not returning context)
            num_context_logits_prefix_sum.append(num_context_logits_prefix_sum[-1] + 0 + 1)
            # context req. 4 (assume context len. 50)
            num_context_logits_prefix_sum.append(num_context_logits_prefix_sum[-1] + 50 + 1)

        expected_req_num_generation_steps = [
            *(
                [
                    1,  # context req. 2
                    1,  # context req. 3
                    1,  # context req. 4
                ]
                if with_ctx_last_chunk
                else []
            ),
            *(
                [
                    draft_len_req1 + 1,  # gen. req. 1
                    draft_len_req2 + 1,  # gen. req. 2
                ]
                if with_gen
                else []
            ),
        ]
        expected_req_num_generation_steps_tensor = torch.tensor(
            expected_req_num_generation_steps, dtype=torch.int32
        )

        if expected_req_num_generation_steps_tensor.numel() > 0:
            expected_req_offsets = torch.cumsum(
                expected_req_num_generation_steps_tensor, dim=0
            ).roll(1)
            expected_req_offsets[0] = 0
        else:
            expected_req_offsets = torch.empty_like(expected_req_num_generation_steps_tensor)

        generation_requests_total_steps = (
            (draft_len_req1 + 1) + (draft_len_req2 + 1) if with_gen else 0
        )

        vocab_size = 12

        num_total_steps = num_context_logits_prefix_sum[-1] + generation_requests_total_steps
        all_logits = torch.empty((num_total_steps, vocab_size))

        for i in range(all_logits.size(0)):
            all_logits[i, :] = torch.arange(i, i + vocab_size)

        all_logits_cuda = all_logits.to(device=device)

        expected_logit_indices = []
        if with_ctx_last_chunk:
            if with_ctx_chunking:
                begin_offset = 11
            else:
                begin_offset = 0
            expected_logit_indices += [
                begin_offset + 100,  # gen logits from context req. 2
                begin_offset + 101,  # gen logits from context req. 3
                begin_offset + 152,  # gen logits from context req. 4
            ]
        if with_gen:
            gen_logit_offset = num_context_logits_prefix_sum[-1]
            expected_logit_indices += [
                *range(
                    gen_logit_offset, gen_logit_offset + draft_len_req1 + 1
                ),  # gen logits from gen. req. 1
                *range(
                    gen_logit_offset + draft_len_req1 + 1,
                    gen_logit_offset + generation_requests_total_steps,
                ),  # gen logits from gen. req. 2
            ]

        expected_logits = all_logits[expected_logit_indices]

        @dataclass
        class UutResult:
            selected_requests: list[LlmRequest]
            req_num_generated_tokens: torch.Tensor
            req_num_beams: torch.Tensor
            req_num_steps: torch.Tensor
            req_offsets: torch.Tensor
            selected_logits: torch.Tensor

        @dataclass
        class UutResultWrapper:
            result: Optional[UutResult] = None

        res = UutResultWrapper()

        def _uut(res=res):
            (
                selected_requests,
                sampling_requests_metadata,
                selected_logits,
            ) = TorchSampler._select_generated_logits(
                _build_scheduled_requests(),
                all_logits_cuda,
                num_context_logits_prefix_sum=num_context_logits_prefix_sum,
            )
            res.result = UutResult(
                selected_requests=selected_requests,
                req_num_generated_tokens=sampling_requests_metadata.req_num_generated_tokens,
                req_num_beams=sampling_requests_metadata.req_num_beams,
                req_num_steps=sampling_requests_metadata.req_num_steps,
                req_offsets=sampling_requests_metadata.req_offsets,
                selected_logits=selected_logits,
            )

        yield _uut

        # Check results
        assert res.result is not None

        assert len(res.result.selected_requests) == expected_num_requests
        torch.testing.assert_close(
            res.result.req_num_generated_tokens.to("cpu"), expected_req_num_generation_steps_tensor
        )
        torch.testing.assert_close(res.result.req_num_beams.to("cpu"), expected_req_num_beams)
        torch.testing.assert_close(
            res.result.req_num_steps.to("cpu"), expected_req_num_generation_steps_tensor
        )
        torch.testing.assert_close(res.result.req_offsets.to("cpu"), expected_req_offsets)
        torch.testing.assert_close(res.result.selected_logits.to("cpu"), expected_logits)

    run_test_with_warmup(_test_runner, max_sync_s=0.3)


def test_stable_greedy_cache_key_includes_sequence_slots(monkeypatch: pytest.MonkeyPatch):
    sampler = object.__new__(TorchSampler)
    sampler.max_beam_width = 1
    # Bypassing __init__ skips the in-graph sampling state; the batch is sampled
    # eagerly here, which is what FULL means.
    sampler._current_sample_type = SampleType.FULL
    sampler._stable_greedy_request_ids = []
    sampler._stable_greedy_seq_slots = []
    sampler._stable_greedy_seq_slots_host = None
    sampler._stable_greedy_seq_slots_cuda = None
    sampler._slot_params = SlotSamplingParams(2, device="cpu")
    monkeypatch.setattr(sampler, "_copy_to_host", lambda tensor: tensor.clone())
    monkeypatch.setattr(
        "tensorrt_llm._torch.pyexecutor.sampler.sampler.prefer_pinned", lambda: False
    )

    original_tensor_to = torch.Tensor.to

    def copy_without_cuda(tensor: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        if kwargs.get("device") == "cuda":
            kwargs["device"] = "cpu"
        return original_tensor_to(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", copy_without_cuda)

    logits = torch.tensor([[0.0, 1.0, 2.0]])
    new_tokens = torch.zeros((1, 2, 1), dtype=torch.int32)
    requests = [
        LlmRequest(
            request_id=0,
            max_new_tokens=4,
            input_tokens=[1],
            sampling_config=SamplingConfig(),
            seq_slot=seq_slot,
            is_streaming=False,
        )
        for seq_slot in (0, 1)
    ]

    for seq_slot, request in enumerate(requests):
        scheduled_requests = ScheduledRequests()
        scheduled_requests.generation_requests = [request]

        (
            _,
            seq_slots_host,
            _,
            seq_slots_cuda,
            _,
            _,
            single_step_greedy,
        ) = sampler._process_requests(
            scheduled_requests,
            {"logits": logits},
            new_tokens,
            [0],
        )

        assert single_step_greedy
        assert seq_slots_host.tolist() == [seq_slot]
        assert seq_slots_cuda.tolist() == [seq_slot]
        assert new_tokens[0, seq_slot, 0].item() == 2


@force_ampere
def test_greedy_no_repeat_ngram_uses_token_ban_path():
    sampler = TorchSampler(
        TorchSampler.Args(
            max_seq_len=16,
            max_draft_len=0,
            max_num_sequences=1,
            max_beam_width=1,
            max_total_draft_tokens=0,
            disable_overlap_scheduler=True,
        )
    )
    request = LlmRequest(
        request_id=0,
        max_new_tokens=4,
        input_tokens=[1, 2, 1],
        sampling_config=SamplingConfig(),
        seq_slot=0,
        is_streaming=False,
    )
    setattr(request, "py_no_repeat_ngram_size", 2)
    scheduled_requests = ScheduledRequests()
    scheduled_requests.generation_requests = [request]
    logits = torch.tensor([[0.0, 0.0, 10.0, 9.0]], device="cuda")

    *_, new_tokens_host, single_step_greedy = sampler._process_requests(
        scheduled_requests,
        {"logits": logits},
        sampler.store.new_tokens,
        [0],
    )
    torch.cuda.synchronize()

    assert not single_step_greedy
    assert new_tokens_host.reshape(-1)[0].item() == 3


@force_ampere
@pytest.mark.parametrize(
    ("penalty_name", "penalty_value"),
    [
        pytest.param("repetition_penalty", 100.0, id="repetition"),
        pytest.param("presence_penalty", 2.0, id="presence"),
        pytest.param("frequency_penalty", 2.0, id="frequency"),
    ],
)
def test_greedy_occurrence_penalties_bypass_stable_path(penalty_name: str, penalty_value: float):
    if penalty_name == "repetition_penalty":
        sampling_params = SamplingParams(repetition_penalty=penalty_value)
    elif penalty_name == "presence_penalty":
        sampling_params = SamplingParams(presence_penalty=penalty_value)
    else:
        assert penalty_name == "frequency_penalty"
        sampling_params = SamplingParams(frequency_penalty=penalty_value)

    sampler = TorchSampler(
        TorchSampler.Args(
            max_seq_len=16,
            max_draft_len=0,
            max_num_sequences=1,
            max_beam_width=1,
            max_total_draft_tokens=0,
            disable_overlap_scheduler=True,
        )
    )
    request = LlmRequest(
        request_id=0,
        max_new_tokens=4,
        input_tokens=[1],
        sampling_config=SamplingConfig(sampling_params._get_sampling_config()),
        seq_slot=0,
        is_streaming=False,
    )

    admission = ScheduledRequests()
    admission.context_requests_last_chunk = [request]
    sampler.setup_sampler_step(admission)

    scheduled_requests = ScheduledRequests()
    scheduled_requests.generation_requests = [request]
    logits = torch.tensor([[0.0, 10.0, 9.0]], device="cuda")

    *_, new_tokens_host, single_step_greedy = sampler._process_requests(
        scheduled_requests,
        {"logits": logits},
        sampler.store.new_tokens,
        [0],
    )
    torch.cuda.synchronize()

    assert not single_step_greedy
    assert new_tokens_host.reshape(-1)[0].item() == 2


@pytest.mark.parametrize(
    ("target_tokens", "finish_step", "force_num_accepted", "expected_tokens", "expected_accepted"),
    [
        pytest.param([5, 6, 7, 8], None, 0, [5, 6, 7, 8], 3, id="all_accepted"),
        pytest.param([9, 6, 7, 8], None, 0, [9], 0, id="first_rejected"),
        pytest.param([5, 6, 9, 8], None, 0, [5, 6, 9], 2, id="mid_chain_rejected"),
        pytest.param([5, 6, 7, 8], 1, 0, [5, 6], 1, id="finished_mid_chain"),
        pytest.param([9, 9, 9, 9], None, 2, [9, 9, 9], 2, id="force_num_accepted"),
    ],
)
def test_draft_tokens_accepted_until_first_mismatch(
    monkeypatch: pytest.MonkeyPatch,
    target_tokens: list[int],
    finish_step: Optional[int],
    force_num_accepted: int,
    expected_tokens: list[int],
    expected_accepted: int,
):
    draft_tokens = [5, 6, 7]
    max_num_sequences = 4
    monkeypatch.setenv("TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS", str(force_num_accepted))
    sampler = TorchSampler(
        args=TorchSampler.Args(
            max_seq_len=32,
            max_draft_len=len(draft_tokens),
            max_total_draft_tokens=len(draft_tokens),
            max_num_sequences=max_num_sequences,
            max_beam_width=1,
            disable_overlap_scheduler=True,
        )
    )
    prompt = [1, 2]
    request = LlmRequest(
        request_id=0,
        seq_slot=2,
        input_tokens=prompt,
        max_new_tokens=16,
        sampling_config=SamplingConfig(),
        is_streaming=False,
        draft_tokens=draft_tokens,
    )
    scheduled_requests = ScheduledRequests()
    scheduled_requests.context_requests_last_chunk = [request]
    sampler.setup_sampler_step(scheduled_requests)

    new_tokens = torch.zeros((len(draft_tokens) + 1, max_num_sequences, 1), dtype=torch.int32)
    new_tokens[:, request.py_seq_slot, 0] = torch.tensor(target_tokens, dtype=torch.int32)
    finish_reasons = torch.full_like(new_tokens, FinishReason.NOT_FINISHED.value)
    if finish_step is not None:
        finish_reasons[finish_step, request.py_seq_slot, 0] = FinishReason.END_ID.value
    state = SampleStateTorch(
        requests=[request],
        device=None,
        host=SampleStateTensorsHostTorch(
            new_tokens=new_tokens,
            finish_reasons=finish_reasons,
            first_finish_reasons=None,
        ),
    )

    sampler.update_requests(state)

    assert request.get_tokens(0) == prompt + expected_tokens
    assert request.py_num_accepted_draft_tokens == expected_accepted
    assert request.py_rewind_len == len(draft_tokens) - expected_accepted
    assert request.is_finished == (finish_step is not None)


class TestFinishReasons:
    NOT_FINISHED = FinishReason.NOT_FINISHED
    STOP_WORDS = FinishReason.STOP_WORDS
    END_ID = FinishReason.END_ID
    LENGTH = FinishReason.LENGTH

    def test_single_step_greedy_updates_finish_reasons_and_filters_completed_requests(self):
        sampler = object.__new__(TorchSampler)
        sampler.max_seq_len = 20
        sampler._track_pending_steps = False
        requests = [
            LlmRequest(
                request_id=0,
                seq_slot=0,
                input_tokens=[2, 0],
                max_new_tokens=1,
                end_id=2,
                sampling_config=SamplingConfig(),
                is_streaming=False,
            ),
            LlmRequest(
                request_id=1,
                seq_slot=1,
                input_tokens=[2, 0],
                max_new_tokens=1,
                end_id=2,
                sampling_config=SamplingConfig(),
                is_streaming=False,
            ),
            LlmRequest(
                request_id=2,
                seq_slot=2,
                input_tokens=[2, 0],
                max_new_tokens=10,
                end_id=2,
                sampling_config=SamplingConfig(),
                is_streaming=False,
            ),
        ]
        requests[2].finish_by(FinishReason.LENGTH, 0)
        new_tokens = torch.tensor([2, 7, 99], dtype=torch.int32)
        state = SampleStateTorch(
            requests=requests,
            device=None,
            host=SampleStateTensorsHostTorch(
                new_tokens=new_tokens,
                finish_reasons=None,
                first_finish_reasons=None,
                single_step_greedy=True,
            ),
        )

        sampler.update_requests(state)

        assert all(request.is_finished for request in requests)
        # The first request reaches EOS and length together; EOS takes precedence.
        assert not requests[0].is_finished_due_to_length
        assert requests[1].is_finished_due_to_length
        assert requests[0].get_tokens(0)[-1] == 2
        assert requests[1].get_tokens(0)[-1] == 7
        assert requests[2].get_tokens(0) == [2, 0]

    # 13 and 17 are the two stop words; 99 is neither, and pins that the check
    # stays selective rather than finishing on any token.
    @pytest.mark.parametrize("new_token, expect_finished", [(13, True), (17, True), (99, False)])
    def test_single_step_greedy_honors_every_single_token_stop_word(
        self, new_token: int, expect_finished: bool
    ) -> None:
        """Each single-token stop word must stop generation, not just the first.

        The harmony / GPT-OSS serving path passes two of them (``<|return|>``
        and ``<|call|>``); matching only ``py_stop_words_list[0]`` let a tool
        call run on past ``<|call|>`` into fabricated content (nvbugs/6751484).
        """
        sampler = object.__new__(TorchSampler)
        sampler.max_seq_len = 20
        sampler._track_pending_steps = False
        request = LlmRequest(
            request_id=0,
            seq_slot=0,
            input_tokens=[2, 0],
            # Ample budget, so LENGTH cannot fire and mask a missed stop word.
            max_new_tokens=10,
            end_id=2,
            stop_words_list=[[13], [17]],
            sampling_config=SamplingConfig(),
            is_streaming=False,
        )
        state = SampleStateTorch(
            requests=[request],
            device=None,
            host=SampleStateTensorsHostTorch(
                new_tokens=torch.tensor([new_token], dtype=torch.int32),
                finish_reasons=None,
                first_finish_reasons=None,
                single_step_greedy=True,
            ),
        )

        sampler.update_requests(state)

        assert request.is_finished == expect_finished
        if expect_finished:
            # Pins STOP_WORDS as the reason: the budget above rules out LENGTH,
            # and none of the parametrized tokens is ``end_id``, ruling out END_ID.
            assert not request.is_finished_due_to_length

    class RequestCase:
        MAX_NEW_TOKENS = 10
        MAX_NUM_SEQUENCES = 128
        seq_slots = torch.randperm(MAX_NUM_SEQUENCES).tolist()
        BEAM = 0

        def __init__(
            self,
            *,
            prompt: list[int],
            new_tokens: list[int],
            finish_reasons: list[FinishReason],
            max_new_tokens: int = MAX_NEW_TOKENS,
            end_id: Optional[int] = None,
            num_draft_tokens: int | None = None,
            stop_words_list: Optional[list[list[int]]] = None,
        ):
            seq_slot = self.seq_slots.pop()  # random seq slot in MAX_NUM_SEQUENCES
            self.prompt = prompt
            if num_draft_tokens is None:
                num_draft_tokens = len(new_tokens) - 1
            self.request = LlmRequest(
                request_id=seq_slot,
                seq_slot=seq_slot,
                input_tokens=prompt,
                max_new_tokens=max_new_tokens,
                stop_words_list=stop_words_list,
                end_id=end_id,
                sampling_config=SamplingConfig(),
                is_streaming=False,
                draft_tokens=new_tokens[:num_draft_tokens],
            )
            assert len(new_tokens) == len(finish_reasons)
            self.new_tokens = new_tokens
            self.finish_reasons = finish_reasons

        def __repr__(self):
            return f"RequestCase({self.prompt=}, {self.new_tokens=}, {self.finish_reasons=}, \
            {self.request.max_new_tokens=}, {self.request.py_end_id=}, {self.request.py_stop_words_list=})"

        @classmethod
        def build(
            cls,
            requests: list["TestFinishReasons.RequestCase"],
            *,
            check_no_cuda_sync: bool = True,
            extra_context: Callable[[], ContextManager[Any]] | None = None,
            expect_result: bool = True,
        ) -> UutProvider:
            @contextmanager
            def _uut_provider(is_warmup: bool) -> Generator[Callable[[], None], None, None]:
                max_tokens = set(len(req.new_tokens) for req in requests)
                assert len(max_tokens) == 1
                max_draft_len = max_tokens.pop() - 1
                sampler_args = TorchSampler.Args(
                    max_seq_len=20,
                    max_draft_len=max_draft_len,
                    max_total_draft_tokens=max_draft_len,
                    # Fill with many more max requests than below,
                    # so we can test that write_finish_reasons uses seq_slots correctly
                    max_num_sequences=cls.MAX_NUM_SEQUENCES,
                    max_beam_width=1,
                    disable_overlap_scheduler=False,
                )
                sampler = TorchSampler(args=sampler_args)
                finish_reasons_store = sampler._finish_reasons_handler.store
                # setup the sampler store for the requests
                scheduled_requests = ScheduledRequests()
                scheduled_requests.context_requests_last_chunk = [req.request for req in requests]
                sampler.setup_sampler_step(scheduled_requests)

                # fill with garbage value so we can observe that finish reasons are filled
                # with NOT_FINISHED before we write to them.
                finish_reasons_store.finish_reasons_cuda.fill_(205)
                seq_slots_host = torch.tensor(
                    [req.request.py_seq_slot for req in requests], device="cpu", dtype=torch.int64
                )
                seq_slots_cuda = seq_slots_host.to(device="cuda", non_blocking=True)
                seq_lens_cuda = torch.tensor(
                    [req.request.max_beam_num_tokens for req in requests],
                    dtype=torch.int32,
                    device="cuda",
                )
                new_tokens_cuda = torch.tensor(
                    [req.new_tokens for req in requests], dtype=torch.int32, device="cuda"
                ).T
                sampler.store.new_tokens[:, seq_slots_cuda, cls.BEAM] = new_tokens_cuda

                # Capture return value of write_finish_reasons for use after _uut() runs.
                write_finish_reasons_result: list[torch.Tensor] = []

                def _uut():
                    with extra_context() if extra_context is not None else nullcontext():
                        result = sampler._finish_reasons_handler.write_finish_reasons(
                            seq_slots_host=seq_slots_host,
                            seq_slots_cuda=seq_slots_cuda,
                            seq_lens_cuda=seq_lens_cuda,
                            new_tokens_cuda=sampler.store.new_tokens,
                            first_finish_reasons_cuda=None,
                        )
                        write_finish_reasons_result.append(result)

                yield _uut

                if not expect_result:
                    assert len(write_finish_reasons_result) == 0, (
                        f"Expected no results, got {len(write_finish_reasons_result)}"
                    )
                else:
                    assert len(write_finish_reasons_result) > 0, "Expected results, got none"
                    # write_finish_reasons_result[0] is the return value from write_finish_reasons.
                    reasons = write_finish_reasons_result[0][:, seq_slots_cuda, cls.BEAM].T.tolist()

                    for actual, request in zip(reasons, requests, strict=True):
                        expected = request.finish_reasons
                        msg = f"actual={[FinishReason(reason) for reason in actual]} \
                            != expected={expected}\nFor {request}"
                        assert actual == [reason.value for reason in expected], msg

            return _uut_provider

    @classmethod
    def test_write_finish_reasons(cls):
        """We don't really care about the finish reason past the first infraction, because we're not going to use it,
        although in some instance it is written anyway."""
        uut_provider = cls.RequestCase.build(
            [
                cls.RequestCase(
                    prompt=[13, 14],
                    new_tokens=[60, 61, 62],
                    # We pre-fill the finish reasons with NOT_FINISHED.
                    finish_reasons=[cls.NOT_FINISHED, cls.NOT_FINISHED, cls.NOT_FINISHED],
                ),
                cls.RequestCase(
                    prompt=[7, 8, 6],
                    stop_words_list=[[12, 13]],
                    new_tokens=[12, 13, 60],
                    finish_reasons=[cls.NOT_FINISHED, cls.STOP_WORDS, cls.NOT_FINISHED],
                ),
                cls.RequestCase(
                    prompt=[1, 2, 3, 4],
                    end_id=99,
                    new_tokens=[55, 99, 58],
                    finish_reasons=[cls.NOT_FINISHED, cls.END_ID, cls.NOT_FINISHED],
                ),
                cls.RequestCase(
                    prompt=[4, 5, 6],
                    max_new_tokens=2,
                    new_tokens=[56, 57, 59],
                    # The LENGTH check happens to not have an early exit
                    finish_reasons=[cls.NOT_FINISHED, cls.LENGTH, cls.LENGTH],
                ),
                cls.RequestCase(
                    prompt=[1, 12],
                    stop_words_list=[[12, 13], [14, 15]],
                    new_tokens=[13, 14, 15],
                    # We don't use early exit to avoid stream synchronization for stop words
                    finish_reasons=[cls.STOP_WORDS, cls.NOT_FINISHED, cls.STOP_WORDS],
                ),
                cls.RequestCase(
                    prompt=[1, 12],
                    stop_words_list=[
                        [12, 13, 14, 15],
                        [14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24],
                    ],
                    new_tokens=[13, 14, 15],
                    # Stop words of different lengths are handled correctly with respect to padding of stop words
                    # and tokens
                    finish_reasons=[cls.NOT_FINISHED, cls.NOT_FINISHED, cls.STOP_WORDS],
                ),
                cls.RequestCase(
                    prompt=[1],
                    max_new_tokens=2,
                    end_id=99,
                    stop_words_list=[[1, 12]],
                    new_tokens=[12, 99, 63],
                    # Different infractions are written to different places as
                    # we don't have an early exit between infractions
                    finish_reasons=[cls.STOP_WORDS, cls.END_ID, cls.LENGTH],
                ),
                cls.RequestCase(
                    prompt=[1, 12, 56, 67, 68, 234, 678],
                    stop_words_list=[[12, 56, 67, 68, 234, 678, 129, 182]],
                    new_tokens=[129, 182, 600],
                    # Notice the offending stop sequence is concatenated, as we lookback
                    finish_reasons=[cls.NOT_FINISHED, cls.STOP_WORDS, cls.NOT_FINISHED],
                ),
                cls.RequestCase(
                    prompt=[1, 12],
                    end_id=99,
                    max_new_tokens=1,
                    stop_words_list=[[1, 12, 99]],
                    new_tokens=[99, 100, 101],
                    # The latest infraction check overrides the earlier infraction checks,
                    # hence the first finish_reason is END_ID
                    finish_reasons=[cls.END_ID, cls.LENGTH, cls.LENGTH],
                ),
            ]
        )

        run_test_with_warmup(uut_provider, max_sync_s=0.5)

    @classmethod
    def test_are_stop_words_isnt_called_when_no_stop_words(cls, monkeypatch: pytest.MonkeyPatch):
        """We don't want to call are_stop_words when there are no stop words because it's expensive"""

        def stop_words_that_raises(*args, **kwargs):
            raise AssertionError

        @contextmanager
        def raising_stop_words_ctx(expect_raise: bool) -> Generator[None, None, None]:
            with monkeypatch.context() as patch_ctx:
                patch_ctx.setattr(FinishReasonsHandler, "_are_stop_words", stop_words_that_raises)
                patch_ctx.setattr(
                    FinishReasonsHandler,
                    "_are_stop_words_single_token",
                    stop_words_that_raises,
                )
                with pytest.raises(AssertionError) if expect_raise else nullcontext():
                    yield

        uut_provider_with_stop_words = cls.RequestCase.build(
            [
                cls.RequestCase(
                    prompt=[1],
                    stop_words_list=[[1, 2]],
                    new_tokens=[4],
                    finish_reasons=[cls.NOT_FINISHED],
                ),
                cls.RequestCase(
                    prompt=[1],
                    stop_words_list=[[1]],
                    new_tokens=[4],
                    finish_reasons=[cls.NOT_FINISHED],
                ),
            ],
            extra_context=lambda: raising_stop_words_ctx(True),
            expect_result=False,
        )
        run_test_with_warmup(uut_provider_with_stop_words, max_sync_s=0.5)

        uut_provider_with_stop_words = cls.RequestCase.build(
            [
                cls.RequestCase(
                    prompt=[1],
                    new_tokens=[4],
                    finish_reasons=[cls.NOT_FINISHED],
                )
            ],
            extra_context=lambda: raising_stop_words_ctx(False),
        )
        run_test_with_warmup(uut_provider_with_stop_words, max_sync_s=0.5)

    @classmethod
    def test_are_stop_words_single_token_is_called_when_single_token_stop_words_are_present(
        cls, monkeypatch: pytest.MonkeyPatch
    ):
        """We don't want to call are_stop_words when there are only single token stop words because it's expensive"""

        def stop_words_that_raises(*args, **kwargs):
            raise AssertionError

        @contextmanager
        def raising_single_token_stop_words_ctx(expect_raise: bool) -> Generator[None, None, None]:
            with monkeypatch.context() as patch_ctx:
                patch_ctx.setattr(
                    FinishReasonsHandler,
                    "_are_stop_words_single_token",
                    stop_words_that_raises,
                )
                with pytest.raises(AssertionError) if expect_raise else nullcontext():
                    yield

        uut_provider_with_stop_words = cls.RequestCase.build(
            [
                cls.RequestCase(
                    prompt=[1],
                    stop_words_list=[[1]],
                    new_tokens=[4],
                    finish_reasons=[cls.NOT_FINISHED],
                )
            ],
            extra_context=lambda: raising_single_token_stop_words_ctx(True),
            expect_result=False,
        )
        run_test_with_warmup(uut_provider_with_stop_words, max_sync_s=0.5)

        uut_provider_with_stop_words = cls.RequestCase.build(
            [
                cls.RequestCase(
                    prompt=[1],
                    stop_words_list=[[1, 2]],
                    new_tokens=[4],
                    finish_reasons=[cls.NOT_FINISHED],
                )
            ],
            extra_context=lambda: raising_single_token_stop_words_ctx(False),
        )
        run_test_with_warmup(uut_provider_with_stop_words, max_sync_s=0.5)

    @staticmethod
    def _all_beams_finished_reference(row: torch.Tensor, beam_width: int) -> bool:
        """The per-request reduction the batched prefix count replaces."""
        return bool(
            (row[:beam_width] != FinishReason.NOT_FINISHED.value).sum().item() == beam_width
        )

    def test_finished_beam_prefix_lengths_matches_per_request_reduction(self):
        """The batched prefix count answers the per-request question for every width."""
        store_width = 4
        reasons = [
            FinishReason.NOT_FINISHED.value,
            FinishReason.END_ID.value,
            FinishReason.STOP_WORDS.value,
            FinishReason.LENGTH.value,
        ]
        rows = list(product(reasons, repeat=store_width))
        finish_reasons = torch.tensor(rows, dtype=torch.int32)

        prefix_lengths = TorchSampler._finished_beam_prefix_lengths(finish_reasons)

        assert len(prefix_lengths) == len(rows)
        for row, prefix_length in zip(finish_reasons, prefix_lengths):
            for beam_width in range(1, store_width + 1):
                assert (prefix_length >= beam_width) == self._all_beams_finished_reference(
                    row, beam_width
                ), f"row={row.tolist()} beam_width={beam_width}"

    def test_finished_beam_prefix_lengths_ignores_columns_past_beam_width(self):
        """Reasons beyond a request's beam width must not complete it, or vice versa."""
        # Slot 0 uses 2 beams and both finished; the padding columns are unfinished.
        # Slot 1 uses 2 beams, only the second finished; the padding columns are set.
        finish_reasons = torch.tensor(
            [
                [FinishReason.END_ID.value, FinishReason.LENGTH.value, 0, 0],
                [
                    0,
                    FinishReason.END_ID.value,
                    FinishReason.END_ID.value,
                    FinishReason.END_ID.value,
                ],
            ],
            dtype=torch.int32,
        )

        prefix_lengths = TorchSampler._finished_beam_prefix_lengths(finish_reasons)

        assert prefix_lengths[0] >= 2
        assert prefix_lengths[1] < 2

    def test_handle_first_finish_reasons_completes_only_fully_finished_requests(self):
        """Requests are completed, and their per-beam reasons recorded, only when all
        of their own beams finished -- across differing beam widths in one batch."""
        sampler = object.__new__(TorchSampler)
        store_width = 4
        # Slot 0: beam_width 2, both finished -> completes.
        # Slot 1: beam_width 4, first beam unfinished -> stays running.
        # Slot 2: beam_width 1, finished -> completes.
        finish_reasons = torch.tensor(
            [
                [FinishReason.END_ID.value, FinishReason.LENGTH.value, 0, 0],
                [
                    0,
                    FinishReason.END_ID.value,
                    FinishReason.END_ID.value,
                    FinishReason.END_ID.value,
                ],
                [FinishReason.STOP_WORDS.value, 0, 0, 0],
            ],
            dtype=torch.int32,
        )
        assert finish_reasons.size(1) == store_width
        prefix_lengths = TorchSampler._finished_beam_prefix_lengths(finish_reasons)
        finish_reasons_list = finish_reasons.tolist()

        class RecordingLlmRequest(LlmRequest):
            """LlmRequest that records the per-beam reasons the sampler sets."""

            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.recorded_reasons: list[tuple[int, FinishReason]] = []

            def set_finished_reason(self, finish_reason: FinishReason, beam: int) -> None:
                self.recorded_reasons.append((beam, finish_reason))
                super().set_finished_reason(finish_reason, beam)

        requests = []
        for seq_slot, beam_width in enumerate([2, 4, 1]):
            # The beam width must come from the sampling config: it sizes the
            # request's C++ per-beam state, which set_finished_reason indexes.
            request = RecordingLlmRequest(
                request_id=seq_slot,
                seq_slot=seq_slot,
                input_tokens=[1],
                max_new_tokens=10,
                end_id=2,
                sampling_config=SamplingConfig(beam_width=beam_width),
                is_streaming=False,
            )
            assert request.py_beam_width == beam_width
            requests.append(request)

        completed = [
            sampler._handle_first_finish_reasons(request, prefix_lengths, finish_reasons_list)
            for request in requests
        ]

        assert completed == [True, False, True]
        assert requests[0].state == LlmRequestState.GENERATION_COMPLETE
        assert requests[1].state != LlmRequestState.GENERATION_COMPLETE
        assert requests[2].state == LlmRequestState.GENERATION_COMPLETE
        # Only the request's own beams are reported, in beam order.
        assert requests[0].recorded_reasons == [
            (0, FinishReason.END_ID),
            (1, FinishReason.LENGTH),
        ]
        assert requests[1].recorded_reasons == []
        assert requests[2].recorded_reasons == [(0, FinishReason.STOP_WORDS)]


@pytest.mark.parametrize("min_p", [0.0, 0.1, 0.5, 0.9])
def test_min_p_renorm_probs(min_p: float):
    """min_p_renorm_probs keeps tokens with p >= min_p * max and renormalizes."""
    torch.manual_seed(0)
    probs = torch.softmax(torch.randn(4, 16), dim=-1)

    got = min_p_renorm_probs(probs.clone(), min_p)

    max_probs = probs.max(dim=-1, keepdim=True).values
    kept = probs >= (min_p * max_probs)
    expected = torch.where(kept, probs, torch.zeros_like(probs))
    expected = expected / expected.sum(dim=-1, keepdim=True)

    torch.testing.assert_close(got, expected)
    # every row still sums to 1 and the argmax token always survives
    torch.testing.assert_close(got.sum(dim=-1), torch.ones(probs.size(0)))
    assert (got.gather(1, probs.argmax(dim=-1, keepdim=True)) > 0).all()


def test_min_p_renorm_probs_per_request_tensor():
    """A per-request min_p tensor applies a distinct threshold per row."""
    torch.manual_seed(1)
    probs = torch.softmax(torch.randn(3, 16), dim=-1)
    min_p = torch.tensor([0.0, 0.3, 0.95])

    got = min_p_renorm_probs(probs.clone(), min_p)

    max_probs = probs.max(dim=-1, keepdim=True).values
    kept = probs >= (min_p.reshape(-1, 1) * max_probs)
    expected = torch.where(kept, probs, torch.zeros_like(probs))
    expected = expected / expected.sum(dim=-1, keepdim=True)
    torch.testing.assert_close(got, expected)
    # row 0 (min_p=0) keeps everything; row 2 (min_p=0.95) prunes more aggressively
    assert (got[0] > 0).all()
    assert (got[2] > 0).sum() <= (got[0] > 0).sum()


class TestBatchedSampling:
    """Validate batched/mixed sampling.

    This test class focuses on the functionality implemented in `_sample_batched_by_strategy`
    and `_unbatch_sampling_results`, as invoked from `sample_async` (via `_process_requests`).
    """

    VOCAB_SIZE = 123

    @staticmethod
    def _build_test_cases(
        *,
        vocab_size: int,
        allow_greedy: bool = True,
        include_all: bool = True,
        include_uniform: bool = False,  # include_all takes precedence
        include_mixed: bool = False,  # include_all takes precedence
    ) -> list[tuple[list[SamplingParams], str]]:
        """Return test cases for testing batched sampling.

        Each test case consists of a list of sampling parameters and a human-readable
        test case name.
        """

        # One entry per combination of filters; beam search is tested in
        # test_beam_search.py instead.
        BASE_CASES = {
            "greedy": SamplingParams(),
            "temperature": SamplingParams(temperature=0.7),
            "top_p": SamplingParams(top_p=0.42, temperature=0.2),
            "top_k": SamplingParams(top_k=27, temperature=0.5),
            "top_k_top_p": SamplingParams(top_k=27, top_p=0.6, temperature=0.5),
            "min_p": SamplingParams(min_p=0.02, top_k=40, top_p=0.9, temperature=1.0),
        }

        test_cases = []

        if include_all or include_uniform:
            # Base cases (single-request batches)
            for strategy_name, params in BASE_CASES.items():
                if strategy_name == "greedy" and not allow_greedy:
                    continue
                test_cases.append(
                    (
                        [params],
                        f"single_{strategy_name}",
                    )
                )

        rng = np.random.default_rng(seed=42)

        if include_all or include_uniform:
            # Homogeneous batches (all requests use the same sampling params)
            max_batch_size: Final = 24
            for strategy_name, params in BASE_CASES.items():
                batch_size = rng.integers(low=1, high=max_batch_size)
                if strategy_name == "greedy" and not allow_greedy:
                    continue
                test_cases.append(
                    (
                        [params] * batch_size,
                        f"uniform_batch_{strategy_name}",
                    )
                )

        if include_all or include_mixed:

            class OneContiguous:
                pass

            class Shuffle:
                pass

            class VaryParams:
                pass

            # Batches containing requests with different sampling params
            max_sub_batch_size: Final = 6
            type_to_constrain = "top_k"
            for constraint_value in [
                None,  # all sub-batches have at least two requests
                0,  # one sub-batch omitted
                1,  # one size-1 sub-batch
                OneContiguous(),  # one contiguous sub-batch, rest shuffled
                Shuffle(),  # random ordering
                VaryParams(),  # random ordering + randomized request parameter values
            ]:
                mixed_params_list: list[SamplingParams] = []
                constrained_indices = None
                for strategy_name, params in BASE_CASES.items():
                    sub_batch_size = rng.integers(low=2, high=max_sub_batch_size).item()
                    if strategy_name == "greedy" and not allow_greedy:
                        continue
                    if strategy_name == type_to_constrain and constraint_value is not None:
                        if isinstance(constraint_value, int):
                            sub_batch_size = constraint_value
                        else:
                            constrained_indices = (
                                len(mixed_params_list),
                                len(mixed_params_list) + sub_batch_size,
                            )
                    mixed_params_list += [params] * sub_batch_size
                label = "mixed_batch"
                if isinstance(constraint_value, OneContiguous):
                    assert constrained_indices is not None
                    no_shuffle_start_idx, no_shuffle_end_idx = constrained_indices
                    shuffled = (
                        mixed_params_list[:no_shuffle_start_idx]
                        + mixed_params_list[no_shuffle_end_idx:]
                    )
                    rng.shuffle(shuffled)  # inplace
                    split_idx = rng.integers(
                        low=min(1, len(shuffled) - 1), high=max(1, len(shuffled))
                    )
                    mixed_params_list = (
                        shuffled[:split_idx]
                        + mixed_params_list[no_shuffle_start_idx:no_shuffle_end_idx]
                        + shuffled[split_idx:]
                    )
                    label += "_oneContiguous"
                elif isinstance(constraint_value, Shuffle):
                    rng.shuffle(mixed_params_list)  # inplace
                    label += "_shuffled"
                elif isinstance(constraint_value, VaryParams):
                    rng.shuffle(mixed_params_list)  # inplace

                    def _perturb_params(param: SamplingParams):
                        top_k = param.top_k
                        if top_k is not None:
                            top_k = int(rng.integers(2, vocab_size // 3))
                        top_p = param.top_p
                        if top_p is not None:
                            top_p *= max(rng.random(), 1e-6)
                        temperature = param.temperature
                        if temperature is not None:
                            temperature *= max(rng.random(), 1e-6)
                        min_p = param.min_p
                        if min_p is not None:
                            min_p *= max(rng.random(), 1e-6)
                        return SamplingParams(
                            top_p=top_p,
                            top_k=top_k,
                            min_p=min_p,
                            temperature=temperature,
                        )

                    mixed_params_list = [_perturb_params(params) for params in mixed_params_list]
                    label += "_randomized"
                else:
                    label += f"_one{constraint_value}" if constraint_value is not None else ""
                test_cases.append((mixed_params_list, label))

        return test_cases

    @pytest.fixture(scope="function")
    def draft_lens(
        self,
        max_draft_len: int,
        sampling_params_list: list[SamplingParams],
        allow_zero_draft_len: bool,
    ) -> list[int]:
        """Generate per-request draft lengths.

        Currently drawn at random, every draft length is between 0
        (1) and max_draft_len if allow_zero_draft_len is True (False).
        """
        draft_len = list(
            np.random.default_rng(seed=42).integers(
                1 if (max_draft_len > 0 and not allow_zero_draft_len) else 0,
                max_draft_len + 1,
                size=(
                    len(
                        sampling_params_list,
                    )
                ),
            )
        )
        return draft_len

    @pytest.fixture(scope="function")
    def seq_slot_assignment(
        self, sampling_params_list: list[SamplingParams]
    ) -> tuple[list[int], int]:
        # Returns list of seq slots associated with each request and
        # total number of seq slots.
        #
        # Assumes a dense packing of requests in the sample state buffer.
        #
        # This choice only affects _unbatch_sampling_results, which is tested in
        # test_unbatch_sampling_results, overriding 'seq_slot_assignment' via test
        # parametrization.
        seq_slots = list(range(len(sampling_params_list)))
        return seq_slots, len(seq_slots)

    @pytest.fixture(scope="function")
    def mock_requests(
        self,
        sampling_params_list: list[SamplingParams],
        seq_slot_assignment: tuple[list[int], int],
        draft_lens: list[int],
    ) -> ScheduledRequests:
        return self._build_mock_requests(
            sampling_params_list=sampling_params_list,
            seq_slot_assignment=seq_slot_assignment,
            draft_lens=draft_lens,
        )

    def _build_mock_requests(
        self,
        sampling_params_list: list[SamplingParams],
        *,
        seq_slot_assignment: tuple[list[int], int],
        draft_lens: list[int],
    ) -> ScheduledRequests:
        """Build a batch of test requests consumable by sample_async."""
        seq_slots, num_seq_slots = seq_slot_assignment

        with torch.inference_mode(True):
            scheduled_requests = ScheduledRequests()
            # Code paths excluded by this choice are addressed by test_select_generated_logits
            scheduled_requests.context_requests_chunking = []
            # Code paths excluded by this choice are addressed by test_select_generated_logits
            scheduled_requests.context_requests_last_chunk = []
            # NB:
            #   -  stop words are tested in test_write_finish_reasons
            #   -  'end_id' is tested in test_write_finish_reasons
            #   -  embedding bias is tested elsewhere
            #   -  py_min_length is tested elsewhere
            #   -  py_return_log_probs is tested elsewhere
            #   -  code paths gated by py_return_context_logits tested in test_select_generated_logits
            scheduled_requests.generation_requests = [
                LlmRequest(
                    request_id=seq_slot,
                    max_new_tokens=(2 * draft_len),  # not used by tested code
                    input_tokens=[12],  # not used by tested code
                    sampling_config=SamplingConfig(sampling_params._get_sampling_config()),
                    seq_slot=seq_slot,
                    is_streaming=False,  # not relevant for tested code
                    draft_tokens=(  # 'len(.py_draft_tokens)' is inspected by get_draft_token_length
                        torch.testing.make_tensor(
                            (draft_len,),
                            dtype=torch.int32,
                            device="cpu",
                        ).tolist()
                        if draft_len
                        else None
                    ),
                )
                for sampling_params, seq_slot, draft_len in zip(
                    sampling_params_list, seq_slots, draft_lens
                )
            ]
            return scheduled_requests

    @pytest.fixture(scope="function")
    def model_outputs(
        self,
        mock_requests: ScheduledRequests,
        vocab_size: int,
    ) -> Generator[dict[str, torch.Tensor], None, None]:
        """Provide a batch of random logits for use as input to sample_async.

        This fixture also validates that the logits are not altered by the UUT.
        """
        total_steps = sum(get_draft_token_length(req) + 1 for req in mock_requests.all_requests())
        logits = torch.testing.make_tensor(
            (total_steps, vocab_size),
            dtype=torch.float32,
            device="cuda",
        )
        logits_orig = logits.clone()
        try:
            yield {
                "logits": logits,
            }
        finally:
            torch.testing.assert_close(logits, logits_orig)

    @pytest.fixture(scope="function")
    def sampler(
        self,
        max_draft_len: int,
        seq_slot_assignment: tuple[list[int], int],
    ) -> TorchSampler:
        return self._build_sampler(
            max_draft_len=max_draft_len,
            seq_slot_assignment=seq_slot_assignment,
        )

    def _build_sampler(
        self,
        *,
        max_draft_len: int,
        seq_slot_assignment: tuple[list[int], int],
    ) -> TorchSampler:
        _, num_seq_slots = seq_slot_assignment
        return TorchSampler(
            TorchSampler.Args(
                max_seq_len=321,  # only used for stop criteria, tested separately
                max_draft_len=42,  # not used by TorchSampler
                max_beam_width=1,  # currently the only supported value
                max_num_sequences=num_seq_slots,
                max_total_draft_tokens=max_draft_len,
                disable_overlap_scheduler=False,
            )
        )

    def _sample(
        self,
        sampler: TorchSampler,
        scheduled_requests: ScheduledRequests,
        model_outputs: dict[str, torch.Tensor],
        *,
        num_repeats: Optional[int] = None,
        allow_sync: bool = True,
        monkeypatch: pytest.MonkeyPatch,
    ) -> torch.Tensor:
        """Call sample_async.

        Optionally, run sampling repeatedly, e.g., to gather statistics.
        """
        assert scheduled_requests.num_context_requests == 0

        num_actual_repeats = num_repeats if num_repeats is not None else 1

        T = TypeVar("T")
        is_first = True

        def maybe_check_no_sync(func: Callable[[], T]) -> T:
            # The device-side sleep submitted by assert_no_cuda_sync blocks CUDA operations
            # once the amount of enqueued work becomes large enough.
            # Only checking the first sampling repetition to avoid this.
            nonlocal is_first
            with (
                assert_no_cuda_sync(sync_timeout_s=0.25)
                if (not allow_sync and is_first)
                else nullcontext()
            ):
                is_first = False
                return func()

        with monkeypatch.context() as patcher:
            # Ensure that internal sampler data structures are set up for all requests
            # (production code only considers context requests and examines other not mocked
            # LlmRequest fields)
            def _mock_filter(self, requests: ScheduledRequests) -> list[LlmRequest]:
                return requests.all_requests()

            patcher.setattr(TorchSampler, "_collect_new_requests_for_setup", _mock_filter)

            sample_states = [
                maybe_check_no_sync(
                    lambda: sampler.sample_async(
                        scheduled_requests,
                        model_outputs=model_outputs,
                        num_context_logits_prefix_sum=[0],
                        resource_manager=None,  #  only used for tree sampling, which is not tested here
                    )
                )
                for _ in range(num_actual_repeats)
            ]
        new_tokens_tensors = []
        for sample_state in sample_states:
            assert sample_state.sampler_event is not None
            sample_state.sampler_event.synchronize()
            assert sample_state.host is not None
            host_new_tokens = sample_state.host.new_tokens
            if sample_state.host.single_step_greedy:
                # The stable greedy path copies one token per active request instead of
                # the full [step, slot, beam] buffer. This fixture uses dense sequence
                # slots, so restore that layout before comparing sampling results.
                assert host_new_tokens.shape == (len(sample_state.requests),)
                host_new_tokens = host_new_tokens.reshape(1, -1, 1)
            new_tokens_tensors.append(host_new_tokens.unsqueeze(-1))
        new_tokens = torch.cat(new_tokens_tensors, dim=-1)
        if num_repeats is None:
            new_tokens = new_tokens.squeeze(-1)
        return new_tokens

    @pytest.mark.parametrize(
        (
            "max_draft_len",
            "draft_lens",
            "sampling_params_list",
            "params_label",
            "allow_zero_draft_len",
            "vocab_size",
        ),
        [
            # NB: non-zero draft len gives every request several rows.
            pytest.param(
                3,
                [3] * len(sampling_params_list),
                sampling_params_list,
                params_label,
                False,
                vocab_size,
                id=f"Fused-{params_label}",
            )
            # https://stackoverflow.com/a/75421799, does not work with nested loops
            for ((sampling_params_list, params_label), vocab_size) in product(
                _build_test_cases(
                    vocab_size=VOCAB_SIZE,
                    allow_greedy=False,  # Greedy does not return probs
                ),
                [VOCAB_SIZE],
            )
        ],
    )
    def test_probs(
        self,
        sampler: TorchSampler,
        mock_requests: ScheduledRequests,
        model_outputs: dict[str, torch.Tensor],
        draft_lens: list[int],
        vocab_size: int,
        params_label: str,
        allow_zero_draft_len: bool,  # used by fixtures
        sampling_params_list: list[SamplingParams],
        seq_slot_assignment: tuple[list[int], int],
        monkeypatch: pytest.MonkeyPatch,
    ):
        """Validate the probs the sampler draws from.

        The fused sampling call is made to return its probs (the distribution
        after applying temperature, top-p/k masking, etc.), which this test
        checks against the request's sampling params.
        """

        @contextmanager
        def _uut_provider(is_warmup: bool) -> Generator[Callable[[], None], None, None]:
            torch.manual_seed(42)  # torch.testing.make_tensor does not accept Generator

            with monkeypatch.context() as patch_ctx:
                recorded_probs = self._record_probs(patch_ctx, sampler=sampler)

                def _uut():
                    _ = self._sample(
                        sampler,
                        scheduled_requests=mock_requests,
                        model_outputs=model_outputs,
                        allow_sync=is_warmup,
                        monkeypatch=monkeypatch,
                    )

                yield _uut

            logit_offset = 0
            for req, draft_len in zip(mock_requests.all_requests(), draft_lens):
                probs = recorded_probs[cast(int, req.py_seq_slot)].cpu()
                assert probs.shape == (draft_len + 1, vocab_size)
                # NB: request_row_params tested in TestRowParamsResolution
                row = request_row_params(req)
                assert row.mode is SamplingMode.SAMPLING
                has_top_k = 0 < row.top_k < vocab_size
                has_top_p = row.top_p < 1
                has_min_p = row.min_p > 0

                steps = draft_len + 1

                req_logits = model_outputs["logits"][logit_offset : (logit_offset + steps), :].cpu()
                expected_probs_after_temperature = torch.softmax(
                    req_logits / row.temperature, dim=-1
                )

                # check normalization
                torch.testing.assert_close(
                    probs.sum(dim=-1), torch.tensor(1.0).broadcast_to(probs.shape[:-1])
                )

                # Do not compare tiny probs (ignore floating point accuracy differences)
                prob_threshold = 1e-10
                expected_probs_after_temperature = torch.where(
                    expected_probs_after_temperature >= prob_threshold,
                    expected_probs_after_temperature,
                    0,
                )
                probs = torch.where(probs >= prob_threshold, probs, 0)
                expected_probs_after_temperature /= expected_probs_after_temperature.sum(
                    dim=-1, keepdim=True
                )
                probs /= probs.sum(dim=-1, keepdim=True)

                if not (has_top_k or has_top_p or has_min_p):
                    torch.testing.assert_close(probs, expected_probs_after_temperature)
                else:
                    top_k = None
                    if has_top_k:
                        # Validate top-k
                        # Correct for possible zero probs in input
                        input_nnz = torch.count_nonzero(expected_probs_after_temperature, dim=-1)
                        top_k = torch.where(input_nnz < row.top_k, input_nnz, row.top_k)

                        nnz = torch.count_nonzero(probs, dim=-1)
                        if has_top_p or has_min_p:
                            # when top-k is followed by another filter, the result set is smaller
                            assert torch.le(nnz, top_k).all()
                        else:
                            torch.testing.assert_close(nnz, top_k)

                    if has_top_p and not has_min_p:
                        # Validate top-p
                        top_p = row.top_p

                        if top_k is not None:
                            expected_probs_before_top_p, indices = (
                                expected_probs_after_temperature.topk(
                                    cast(int, top_k.amax().item()), dim=-1
                                )
                            )
                            expected_probs_before_top_p /= expected_probs_before_top_p.sum(
                                dim=-1, keepdim=True
                            )
                            probs_sorted = probs.gather(-1, indices)
                        else:
                            expected_probs_before_top_p = expected_probs_after_temperature
                            probs_sorted = probs

                            if params_label.startswith("single_"):
                                # top_p is chosen to cover possible edge cases
                                assert 1 in probs.count_nonzero(dim=-1)
                                assert len(set(probs.count_nonzero(dim=-1))) > 1

                        # Check that probs make top-p and that no index can be omitted without missing top-p
                        probs_sorted_pre_norm = torch.where(
                            probs_sorted != 0, expected_probs_before_top_p, 0.0
                        )
                        probs_sorted_pre_norm_nz = torch.where(
                            probs_sorted_pre_norm != 0, probs_sorted_pre_norm, float("inf")
                        )
                        assert torch.ge(
                            probs_sorted_pre_norm.sum(dim=-1),
                            top_p,
                        ).all()
                        assert torch.lt(
                            probs_sorted_pre_norm.sum(dim=-1)
                            - probs_sorted_pre_norm_nz.amin(dim=-1),
                            top_p,
                        ).all()

                    if has_min_p:
                        # Renorm preserves the ratio, so every kept token satisfies
                        # prob >= min_p * max (holds with top_k/top_p also applied).
                        kept = probs != 0.0
                        ratio = probs / probs.amax(dim=-1, keepdim=True)
                        assert torch.all((ratio >= row.min_p - 1e-6)[kept])

                    # All indices not selected must have logits less or equal
                    # to the smallest selected logit.
                    probs_selected_min = torch.where(
                        probs == 0.0, float("inf"), expected_probs_after_temperature
                    ).amin(dim=-1)
                    probs_other_max = torch.where(
                        probs == 0.0, expected_probs_after_temperature, 0.0
                    )
                    assert torch.le(probs_other_max.amax(dim=-1), probs_selected_min).all()

                    # Check selected probs agree up to normalization
                    expected_probs = torch.where(
                        probs != 0.0, expected_probs_after_temperature, 0.0
                    )
                    expected_probs /= expected_probs.sum(keepdim=True, dim=-1)
                    torch.testing.assert_close(probs, expected_probs)

                logit_offset += steps

        run_test_with_warmup(
            _uut_provider,
            max_sync_s=None,  # NB: assert_no_cuda_sync called in TestBatchedSampler._sample
        )

    @staticmethod
    def _record_probs(
        patch_ctx: pytest.MonkeyPatch,
        *,
        sampler: TorchSampler,
    ) -> dict[int, torch.Tensor]:
        """Make the sampler's fused sampling calls also return probs, and record them.

        Returns a dict, filled as the sampler runs, from sequence slot to the probs
        of that slot's rows (one per step) in the latest call.
        """
        recorded: dict[int, torch.Tensor] = {}
        sample_fused_orig = sampler._sample_fused

        def _sample_fused(
            logits: torch.Tensor, slots_per_row: list[int], *, return_probs: bool
        ) -> tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
            tokens, probs, temperature = sample_fused_orig(logits, slots_per_row, return_probs=True)
            assert probs is not None
            # A request's rows are consecutive; slice them out without a device sync.
            start = 0
            for end in range(1, len(slots_per_row) + 1):
                if end == len(slots_per_row) or slots_per_row[end] != slots_per_row[start]:
                    recorded[slots_per_row[start]] = probs[start:end]
                    start = end
            return tokens, (probs if return_probs else None), temperature

        patch_ctx.setattr(sampler, "_sample_fused", _sample_fused)
        return recorded

    def _compute_probs(
        self,
        *,
        model_outputs: dict[str, torch.Tensor],
        sampling_params_list: list[SamplingParams],
        seq_slot_assignment: tuple[list[int], int],
        max_draft_len: int,
        draft_lens: list[int],
        monkeypatch: pytest.MonkeyPatch,
    ) -> dict[int, torch.Tensor]:
        """Compute the probs (PMFs) the sampler draws from, per sequence slot.

        Uses its own sampler and requests, so that the sampler under test keeps its
        RNG state. Greedy requests have no entry.

        Used by test_samples.
        """
        sampler_with_probs = self._build_sampler(
            max_draft_len=max_draft_len,
            seq_slot_assignment=seq_slot_assignment,
        )
        mock_requests_with_probs = self._build_mock_requests(
            sampling_params_list=sampling_params_list,
            seq_slot_assignment=seq_slot_assignment,
            draft_lens=draft_lens,
        )
        with monkeypatch.context() as patch_ctx:
            recorded_probs = self._record_probs(patch_ctx, sampler=sampler_with_probs)
            _ = self._sample(
                sampler_with_probs,
                scheduled_requests=mock_requests_with_probs,
                model_outputs=model_outputs,
                monkeypatch=monkeypatch,
            )
        return recorded_probs

    @staticmethod
    def _inject_batching_check(
        patch_ctx: pytest.MonkeyPatch,
        *,
        sampler: TorchSampler,
    ):
        """Setup interception of sample_async and the fused sampling call.

        Validates that every invocation of sample_async samples all stochastic
        requests in at most one fused call per probs variant, whatever their
        filters and parameter values.

        Used by test_samples.
        """
        fused_calls: list[bool] = []
        sample_fused_orig = sampler._sample_fused

        def _sample_fused(
            logits: torch.Tensor, slots_per_row: list[int], *, return_probs: bool
        ) -> tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
            assert return_probs not in fused_calls
            fused_calls.append(return_probs)
            tokens, probs, temperature = sample_fused_orig(
                logits, slots_per_row, return_probs=return_probs
            )
            return tokens, probs, temperature

        patch_ctx.setattr(sampler, "_sample_fused", _sample_fused)

        sample_async_orig = sampler.sample_async

        def _sample_async(
            scheduled_requests: ScheduledRequests,
            model_outputs: dict[str, torch.Tensor],
            num_context_logits_prefix_sum: list[int],
            resource_manager=None,
        ):
            fused_calls.clear()
            res = sample_async_orig(
                scheduled_requests,
                model_outputs,
                num_context_logits_prefix_sum,
                resource_manager,
            )
            all_greedy = all(
                request_row_params(req).mode is SamplingMode.GREEDY
                for req in scheduled_requests.all_requests()
            )
            assert bool(fused_calls) != all_greedy
            return res

        patch_ctx.setattr(sampler, "sample_async", _sample_async)

    @dataclass(frozen=True, kw_only=True)
    class _TorchUtilsSamplingParams:
        """Variant of UtilsSamplingParams which stores torch.Tensor, to avoid device syncs.

        Used by test_samples.
        """

        temperature: Optional[torch.Tensor]
        top_p: Optional[torch.Tensor]
        top_k: Optional[torch.Tensor]
        min_p: Optional[torch.Tensor] = None

    @dataclass(frozen=True, kw_only=True)
    class _MockSamplingLogEntry:
        probs: torch.Tensor
        sampling_params: "TestBatchedSampling._TorchUtilsSamplingParams"

    @staticmethod
    def _instrument_sampling_backend(
        patch_ctx: pytest.MonkeyPatch,
        *,
        sampler: TorchSampler,
    ) -> list["TestBatchedSampling._MockSamplingLogEntry"]:
        """Setup interception of sampling routines.

        This patches the sampling backend. The added instrumentation records observed
        sampling parameters and input probs in the returned log. Instead of tokens, the
        patched sampling routines return indices into the log, permitting to retrieve the
        captured sampling inputs.

        Used by test_samples.
        """
        mock_sampling_log: list[TestBatchedSampling._MockSamplingLogEntry] = []

        def _log_fused_rows(
            logits: torch.Tensor,
            temperatures: torch.Tensor,
            top_ks: torch.Tensor,
            top_ps: torch.Tensor,
            min_ps: torch.Tensor,
            seed: Optional[torch.Tensor],
            offset: Optional[torch.Tensor],
        ) -> torch.Tensor:
            # TorchSampler must hand every row its own RNG state, independent of
            # the row's position in the batch.
            assert seed is not None and offset is not None
            assert seed.numel() == offset.numel() == logits.size(0)
            nonlocal mock_sampling_log
            # Log the kernel's own tempered, unfiltered distribution, so that it
            # compares exactly against the filtered probs the kernel returns.
            probs = fused_compute_probs_from_logits(
                logits,
                temperatures,
                torch.zeros_like(top_ks),
                torch.ones_like(top_ps),
                torch.zeros_like(min_ps),
            )
            new_entries = [
                TestBatchedSampling._MockSamplingLogEntry(
                    probs=probs[row_idx],
                    sampling_params=TestBatchedSampling._TorchUtilsSamplingParams(
                        top_k=top_ks[row_idx],
                        top_p=top_ps[row_idx],
                        min_p=min_ps[row_idx],
                        temperature=None,
                    ),
                )
                for row_idx in range(logits.size(0))
            ]
            mock_tokens = torch.arange(
                len(mock_sampling_log),
                len(mock_sampling_log) + len(new_entries),
                dtype=torch.int32,
                device=logits.device,
            )
            mock_sampling_log += new_entries
            return mock_tokens

        def _mock_fused_sample_from_logits(
            logits: torch.Tensor,
            temperatures: torch.Tensor,
            top_ks: torch.Tensor,
            top_ps: torch.Tensor,
            min_ps: torch.Tensor,
            *,
            seed: Optional[torch.Tensor] = None,
            offset: Optional[torch.Tensor] = None,
        ) -> torch.Tensor:
            return _log_fused_rows(logits, temperatures, top_ks, top_ps, min_ps, seed, offset)

        patch_ctx.setattr(
            sampler_module, "fused_sample_from_logits", _mock_fused_sample_from_logits
        )

        def _mock_fused_sample_from_logits_with_probs(
            logits: torch.Tensor,
            temperatures: torch.Tensor,
            top_ks: torch.Tensor,
            top_ps: torch.Tensor,
            min_ps: torch.Tensor,
            *,
            seed: Optional[torch.Tensor] = None,
            offset: Optional[torch.Tensor] = None,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            # The probs feed logprobs, so they come from the real kernel; only the
            # tokens are replaced by log indices.
            _, probs = fused_sample_from_logits_with_probs(
                logits,
                temperatures,
                top_ks,
                top_ps,
                min_ps,
                seed=seed,
                offset=offset,
            )
            mock_tokens = _log_fused_rows(
                logits, temperatures, top_ks, top_ps, min_ps, seed, offset
            )
            return mock_tokens, probs

        patch_ctx.setattr(
            sampler_module,
            "fused_sample_from_logits_with_probs",
            _mock_fused_sample_from_logits_with_probs,
        )

        return mock_sampling_log

    @staticmethod
    def _validate_intercepted_probs(
        log_entry: "TestBatchedSampling._MockSamplingLogEntry",
        *,
        vocab_size: int,
        expected_probs: torch.Tensor,
        req_params: UtilsSamplingParams,
    ):
        """Validate sampling inputs captured by the code injected via _instrument_sampling_backend.

        Used by test_samples.
        """
        # The mocks log the tempered distribution, so no temperature remains here
        assert log_entry.sampling_params.temperature is None

        req_has_top_p = (
            log_entry.sampling_params.top_p is not None
            and log_entry.sampling_params.top_p.item() < 1
        )
        req_has_top_k = (
            log_entry.sampling_params.top_k is not None
            and 0 < log_entry.sampling_params.top_k.item() < vocab_size
        )
        req_has_min_p = (
            log_entry.sampling_params.min_p is not None
            and log_entry.sampling_params.min_p.item() > 0
        )
        if req_has_top_k:
            assert req_params.top_k is not None
            assert log_entry.sampling_params.top_k is not None
            assert req_params.top_k == log_entry.sampling_params.top_k.item()
        if req_has_top_p:
            assert req_params.top_p is not None
            assert log_entry.sampling_params.top_p is not None
            assert np.allclose(req_params.top_p, log_entry.sampling_params.top_p.item())
        if req_has_min_p:
            assert req_params.min_p is not None
            assert log_entry.sampling_params.min_p is not None
            assert np.allclose(req_params.min_p, log_entry.sampling_params.min_p.item())
        # min_p also filters to a top-prefix subset, so it reuses the validation below.
        if req_has_top_k or req_has_top_p or req_has_min_p:
            # for top-k and/or top-p _sampling_, probs contains only the top probs,
            # whereas log_entry.probs contains all probs passed to the sampling code.

            # validate selection in 'probs' is consistent with log_entry.probs
            log_entry_probs_selected = torch.where(expected_probs != 0, log_entry.probs.cpu(), 1)
            log_entry_probs_masked = torch.where(expected_probs == 0, log_entry.probs.cpu(), 0)
            assert torch.all(
                log_entry_probs_masked.amax(dim=-1) <= log_entry_probs_selected.amin(dim=-1)
            )

            # validate non-zero probs
            log_entry_probs_selected = torch.where(expected_probs != 0, log_entry.probs.cpu(), 0)
            log_entry_probs_selected /= log_entry_probs_selected.sum(-1)
            torch.testing.assert_close(log_entry_probs_selected, expected_probs)
        else:
            torch.testing.assert_close(log_entry.probs.cpu(), expected_probs)

    @staticmethod
    def _validate_token_frequencies(
        *,
        test_token_counts: torch.Tensor,
        test_expected_counts: torch.Tensor,
        num_samples: int,
    ):
        """Check consistency of observed and expected token frequencies.

        Used by test_samples.
        """
        # NB: G-test yields NaN if expected count is 0
        #     -> check those entries separately and mask them
        #     (https://stats.stackexchange.com/a/668064)
        #
        test_token_counts_for_zero_prob = torch.where(
            test_expected_counts != 0, 0, test_token_counts
        )
        assert (test_token_counts_for_zero_prob == 0).all()
        test_expected_counts_ma = np.ma.MaskedArray(
            test_expected_counts.numpy(),
            mask=(test_expected_counts.numpy() == 0),
        )
        test_token_counts_ma = np.ma.MaskedArray(
            test_token_counts.numpy(),
            mask=test_expected_counts_ma.mask,
        )

        # FlashInfer normalization is numerically inaccurate enough to
        # yield a tiny p-value in the test below, despite passing the
        # test's normalization check. Most likely, this mainly
        # affects the 'delta' distributions handled explicitly below.
        assert np.allclose(test_expected_counts_ma.sum(axis=-1), num_samples)
        test_expected_counts_ma /= test_expected_counts_ma.sum(axis=-1, keepdims=True)
        test_expected_counts_ma *= num_samples

        # Skip entries with exact agreement. Needed, because
        # 'power_divergence' generates NaN p-values otherwise.
        mask = ~(
            np.round(test_expected_counts_ma).astype(np.int64)
            == test_token_counts_ma.astype(np.int64)
        ).all(axis=-1)
        test_expected_counts_ma = test_expected_counts_ma[mask]
        test_token_counts_ma = test_token_counts_ma[mask]

        # Perform G-test (asymptotically approximated by Pearson's chi-square test) to
        # check that sampled tokens are consistent with the expected probs.
        #
        # NB: Need to use FP64 to avoid negative test statistic values.
        test_token_counts_ma = test_token_counts_ma.astype(np.float64)
        test_expected_counts_ma = test_expected_counts_ma.astype(np.float64)
        test_expected_counts_ma /= test_expected_counts_ma.sum(axis=-1, keepdims=True)
        test_expected_counts_ma *= num_samples
        test_result = power_divergence(
            f_obs=test_token_counts_ma,
            f_exp=test_expected_counts_ma,
            axis=-1,
            lambda_="log-likelihood",  # = KL divergence
        )
        pvalue: np.ndarray | float
        if hasattr(test_result.pvalue, "mask"):
            assert test_result.pvalue.mask  # pyright: ignore
            pvalue = test_result.pvalue.data  # pyright: ignore
        else:
            pvalue = test_result.pvalue
        if not np.all(pvalue > 0.1):  # This can happen by "chance" (many test instances)
            # Fail test if sampled data are highly unlikely
            assert np.all(pvalue > 0.001)
            prob_delta = np.abs(test_token_counts_ma - test_expected_counts_ma) / num_samples
            # accept small prob differences
            prob_delta = np.where(prob_delta > 5e-2, prob_delta, 0)  # NB: this is rather liberal
            # bound relative differences on remaining probs
            prob_delta_rel = (
                np.ma.MaskedArray(num_samples * prob_delta, mask=test_expected_counts_ma.mask)
                / test_expected_counts_ma.data
            )
            assert prob_delta_rel.max() < 0.05

    @pytest.mark.parametrize(
        (
            "max_draft_len",
            "sampling_params_list",
            "allow_zero_draft_len",
            "bypass_sampling",
            "vocab_size",
        ),
        [
            pytest.param(
                max_draft_len,
                sampling_params_list,
                allow_zero_draft_len,
                # Run full sampling test only for uniform batches, with/without probs, but skip
                # sampling statistics when varying draft lens etc. to validate batch handling:
                not (
                    (not is_mixed) and (not allow_zero_draft_len) and max_draft_len > 0
                ),  # bypass_sampling
                vocab_size,
                id=(
                    f"Fused"
                    f"-draft_len={0 if allow_zero_draft_len else 1}..{max_draft_len}"
                    f"-{params_label}"
                ),
            )
            # https://stackoverflow.com/a/75421799, does not work with nested loops
            for (
                is_mixed,
                max_draft_len,
                allow_zero_draft_len,
                _build_test_cases,
                vocab_size,
            ) in product(
                [False, True],
                [0, 3],
                [False, True],
                [_build_test_cases],
                [VOCAB_SIZE],
            )
            for (sampling_params_list, params_label) in _build_test_cases(
                vocab_size=vocab_size,
                include_all=False,
                include_uniform=(not is_mixed),
                include_mixed=is_mixed,
            )
            if allow_zero_draft_len or max_draft_len > 0
        ],
    )
    def test_samples(
        self,
        sampler: TorchSampler,
        mock_requests: ScheduledRequests,
        model_outputs: dict[str, torch.Tensor],
        draft_lens: list[int],
        vocab_size: int,
        sampling_params_list: list[SamplingParams],
        seq_slot_assignment: tuple[list[int], int],
        max_draft_len: int,
        allow_zero_draft_len: bool,  # used by fixtures
        bypass_sampling: bool,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """Validate tokens sampled by the sampler.

        This test validates the token generation by running many sampling iterations and comparing
        the frequencies of the sampled tokens against the distributions (PMFs) computed separately
        using the mechanism validated by `test_probs`.

        To save time, for test cases (cf. sampling_params_list) which mainly mix requests with
        sampling strategies validated by repeated sampling, repeated sampling is omitted. Instead,
        the sampling routines of the sampling backend are patched to capture their input
        logits / probs and return a pseudo-token identifying the capture result. Thus, the corresponding
        observed PMFs can be directly compared with the expected ones.
        """

        @contextmanager
        def _uut_provider(is_warmup: bool) -> Generator[Callable[[], None], None, None]:
            torch.manual_seed(42)  # torch.testing.make_tensor does not accept Generator

            # Compute sampling probabilities for the given sampling_params_list and
            # model_outputs. These probs, the computation of which is validated by 'test_probs',
            # are used to validate the batched sampling process later in this test.
            probs_by_slot = self._compute_probs(
                model_outputs=model_outputs,
                sampling_params_list=sampling_params_list,
                seq_slot_assignment=seq_slot_assignment,
                max_draft_len=max_draft_len,
                draft_lens=draft_lens,
                monkeypatch=monkeypatch,
            )

            num_samples = 5000 if not (bypass_sampling or is_warmup) else 1

            # filled when bypass_sampling=True
            mock_sampling_log: Optional[list[TestBatchedSampling._MockSamplingLogEntry]] = None

            with monkeypatch.context() as patch_ctx:
                self._inject_batching_check(patch_ctx, sampler=sampler)
                if bypass_sampling:
                    mock_sampling_log = self._instrument_sampling_backend(
                        patch_ctx, sampler=sampler
                    )

                @dataclass
                class UutResult:
                    new_tokens_repeats: torch.Tensor

                @dataclass
                class UutResultWrapper:
                    result: Optional[UutResult] = None

                res = UutResultWrapper()

                def _uut(res=res):
                    new_tokens_repeats = self._sample(
                        sampler,
                        scheduled_requests=mock_requests,
                        model_outputs=model_outputs,
                        num_repeats=num_samples,
                        allow_sync=is_warmup,
                        monkeypatch=monkeypatch,
                    )
                    res.result = UutResult(new_tokens_repeats=new_tokens_repeats)

                yield _uut

                assert res.result is not None
                new_tokens_repeats = res.result.new_tokens_repeats

            # remove 'beam' dimension
            assert new_tokens_repeats.size(-2) == 1
            new_tokens_repeats = new_tokens_repeats.squeeze(-2)

            # compute token frequencies
            new_tokens_repeats_safe = new_tokens_repeats.clamp(
                min=0, max=vocab_size - 1
            )  # tame uninitialized memory
            token_counts = torch.zeros(
                (*new_tokens_repeats_safe.shape[:-1], vocab_size),
                device=new_tokens_repeats_safe.device,
                dtype=torch.int32,
            )
            token_counts = (
                token_counts.view((-1, vocab_size))
                .scatter_add_(
                    dim=1,
                    index=new_tokens_repeats_safe.view((-1, new_tokens_repeats_safe.size(-1))),
                    src=torch.ones_like(
                        new_tokens_repeats_safe.view((-1, new_tokens_repeats_safe.size(-1)))
                    ),
                )
                .view(token_counts.shape)
            )
            token_counts = token_counts.to(dtype=torch.float32)
            assert (token_counts.sum(-1, keepdim=True) == num_samples).all()

            logits = model_outputs["logits"]
            for req_idx, (req, draft_len) in enumerate(
                zip(mock_requests.all_requests(), draft_lens)
            ):
                seq_slot = cast(int, req.py_seq_slot)
                if request_row_params(req).mode is SamplingMode.GREEDY:
                    # greedy is not sampled by the fused kernel
                    assert seq_slot not in probs_by_slot
                    req_logit_offset = sum(draft_len + 1 for draft_len in draft_lens[:req_idx])
                    req_logits = logits[req_logit_offset : (req_logit_offset + draft_len + 1)]
                    tokens_expected = torch.argmax(req_logits, dim=-1, keepdim=True)
                    tokens_sampled = new_tokens_repeats[: (draft_len + 1), seq_slot, :]
                    assert torch.all(tokens_expected.cpu() == tokens_sampled)
                    continue  # nothing else to check

                probs = probs_by_slot[seq_slot].cpu()
                assert probs.size(0) == draft_len + 1

                if bypass_sampling:  # fast path (mock sampling)
                    assert mock_sampling_log is not None
                    for step_idx in range(draft_len + 1):
                        log_idx = new_tokens_repeats[step_idx, req.py_seq_slot, 0]
                        log_entry = mock_sampling_log[log_idx]
                        req_params = _request_get_sampling_params(req)
                        expected_probs = probs[step_idx]
                        self._validate_intercepted_probs(
                            log_entry,
                            vocab_size=vocab_size,
                            expected_probs=expected_probs,
                            req_params=req_params,
                        )
                else:
                    test_token_counts = token_counts[: (draft_len + 1), req.py_seq_slot]
                    test_expected_counts = num_samples * probs.cpu()
                    self._validate_token_frequencies(
                        test_token_counts=test_token_counts,
                        test_expected_counts=test_expected_counts,
                        num_samples=num_samples,
                    )

        run_test_with_warmup(
            _uut_provider,
            max_sync_s=None,  # NB: assert_no_cuda_sync called in TestBatchedSampler._sample
        )

    @staticmethod
    def _build_seq_slot_assignments() -> list[tuple[list[int], int, str]]:
        """Build seq_slot assignments.

        This constructs various seq_slot assignments (see seq_slot_assignment method
        for details), which are useful for validating the unbatching of sampling results.
        """
        rng = np.random.default_rng(seed=42)

        max_seq_slots: Final = 2048
        margin: Final = 12

        seq_slot_assignments = []
        for include_first, include_last in product([False, True], [False, True]):
            total_seq_slots = rng.integers(max_seq_slots // 2, max_seq_slots).item()
            start = 0 if include_first else rng.integers(margin).item()
            end = total_seq_slots - (0 if include_last else rng.integers(margin).item())
            for dense in [False, True]:
                if dense:
                    seq_slots = list(range(start, end))
                else:
                    allowed_slots = np.arange(start, end)
                    num_seq_slots = rng.integers(len(allowed_slots) // 2, len(allowed_slots))
                    seq_slots = list(rng.choice(allowed_slots, num_seq_slots, replace=False))
                seq_slot_assignments.append(
                    (
                        seq_slots,
                        total_seq_slots,
                        (
                            f"lo_{'in' if include_first else 'out'}"
                            f"_hi_{'in' if include_last else 'out'}"
                            f"_{'dense' if dense else 'sparse'}"
                        ),
                    )
                )

        return seq_slot_assignments

    @pytest.mark.parametrize(
        (
            "max_draft_len",
            "allow_zero_draft_len",
            "vocab_size",
            "seq_slot_assignment",
            "ordered",
        ),
        [
            pytest.param(
                max_draft_len,
                allow_zero_draft_len,
                vocab_size,
                (seq_slots, total_seq_slots),
                ordered,
                id=(
                    f"draft_len={0 if allow_zero_draft_len else 1}..{max_draft_len}"
                    f"-{label}-{'ordered' if ordered else 'permuted'}"
                ),
            )
            # https://stackoverflow.com/a/75421799, does not work with nested loops
            for (
                is_mixed,
                max_draft_len,
                allow_zero_draft_len,
                _build_seq_slot_assignments,
                vocab_size,
                ordered,
            ) in product(
                [False, True],
                [0, 3],
                [False, True],
                [_build_seq_slot_assignments],
                [VOCAB_SIZE],
                [False, True],
            )
            for (seq_slots, total_seq_slots, label) in _build_seq_slot_assignments()
        ],
    )
    def test_unbatch_sampling_results(
        self,
        sampler: TorchSampler,
        vocab_size: int,  # used by fixtures
        seq_slot_assignment: tuple[list[int], int],
        max_draft_len: int,
        allow_zero_draft_len: bool,  # used by fixtures
        ordered: bool,
    ):
        """Validate _unbatch_sampling_results.

        Considers variable numbers of generated tokens per request and varying seq_slot
        assignments. By using unique integers as fictitious "token" values, the test
        validates that the sampling results are copied into the correct locations in
        the output buffers.
        """

        @contextmanager
        def _uut_provider(is_warmup: bool) -> Generator[Callable[[], None], None, None]:
            seq_slots, total_seq_slots = seq_slot_assignment
            seq_slots_tensor = torch.tensor(seq_slots, dtype=torch.int32)

            torch.manual_seed(42)  # torch.testing.make_tensor does not accept Generator
            rng = np.random.default_rng(seed=42)

            draft_lens = list(
                rng.integers(
                    1 if (max_draft_len > 0 and not allow_zero_draft_len) else 0,
                    max_draft_len + 1,
                    size=(
                        len(
                            seq_slots,
                        )
                    ),
                )
            )

            req_num_steps = torch.tensor(draft_lens, dtype=torch.int32) + 1
            total_steps = cast(int, req_num_steps.sum().item())

            new_tokens_cuda = torch.testing.make_tensor(
                (max_draft_len + 1, total_seq_slots, 1),
                device="cuda",
                dtype=torch.int32,
            )
            new_tokens_cuda_snapshot = new_tokens_cuda.clone()

            batch_req_indices = torch.arange(0, len(seq_slots), dtype=torch.int32)
            if not ordered:
                batch_req_indices = batch_req_indices[torch.randperm(batch_req_indices.numel())]

            first_token = rng.integers(123456).item()
            batch_next_tokens_cuda_int = torch.arange(
                first_token, first_token + total_steps, dtype=torch.int32, device="cuda"
            ).unsqueeze(1)  # Add a dimension for beam width

            batched_sampling_result = _BatchedSamplingResult(
                req_indices=batch_req_indices.clone(),
                next_tokens_cuda_int=batch_next_tokens_cuda_int.clone(),
            )
            seq_slots_tensor_snapshot = seq_slots_tensor.clone()

            @dataclass
            class UutResult:
                new_tokens_host: torch.Tensor

            @dataclass
            class UutResultWrapper:
                result: Optional[UutResult] = None

            res = UutResultWrapper()
            # Precomputed outside the no-sync region (mirrors the production
            # resident device copy of seq_slots).
            seq_slots_tensor_cuda = (
                seq_slots_tensor.to(torch.int64).pin_memory().to("cuda", non_blocking=True)
            )

            def _uut(res=res):
                new_tokens_host = sampler._unbatch_sampling_results(
                    batched_sampling_result=batched_sampling_result,
                    new_tokens_cuda=new_tokens_cuda,
                    req_num_generated_tokens=req_num_steps,
                    seq_slots=seq_slots_tensor,
                    seq_slots_cuda=seq_slots_tensor_cuda,
                )
                res.result = UutResult(new_tokens_host=new_tokens_host)

            yield _uut

            torch.cuda.synchronize()
            assert res.result is not None
            new_tokens_host = res.result.new_tokens_host
            assert new_tokens_host.device == torch.device("cpu")

            # check for unwanted side effects
            for slot in range(total_seq_slots):
                if slot in seq_slots:
                    continue
                torch.testing.assert_close(
                    new_tokens_cuda_snapshot[:, slot], new_tokens_cuda[:, slot]
                )
            torch.testing.assert_close(
                batch_next_tokens_cuda_int, batched_sampling_result.next_tokens_cuda_int
            )
            torch.testing.assert_close(batch_req_indices, batched_sampling_result.req_indices)
            torch.testing.assert_close(seq_slots_tensor, seq_slots_tensor_snapshot)

            # validate tokens returned
            input_offset = 0
            for req_idx in batch_req_indices.tolist():
                steps = draft_lens[req_idx] + 1
                seq_slot = seq_slots[req_idx]
                req_tokens = batch_next_tokens_cuda_int[input_offset : (input_offset + steps)]
                torch.testing.assert_close(new_tokens_cuda[:steps, seq_slot], req_tokens)
                torch.testing.assert_close(new_tokens_host[:steps, seq_slot], req_tokens.cpu())
                input_offset += steps

        run_test_with_warmup(_uut_provider, max_sync_s=0.2)


class TestRequestSeed:
    """Functional guards for per-request ``SamplingParams.seed``.

    The property that matters is reproducibility that does not depend on batch
    composition: a seeded request must draw the same tokens whether it runs
    alone or beside unrelated requests, which is exactly what a single
    batch-wide generator cannot provide.
    """

    VOCAB_SIZE = 128
    NUM_STEPS = 8

    @staticmethod
    def _sampling_params(seed: Optional[int]) -> SamplingParams:
        # Temperature+top_k keeps sampling stochastic, so matching tokens across
        # runs indicate the seed is being honored rather than coincidence.
        return SamplingParams(temperature=1.0, top_k=64, seed=seed)

    def _run(
        self,
        sampling_params_list: list[SamplingParams],
        *,
        logits: torch.Tensor,
        monkeypatch: pytest.MonkeyPatch,
    ) -> torch.Tensor:
        """Sample ``NUM_STEPS`` steps; returns tokens indexed by [step, seq slot]."""
        harness = TestBatchedSampling()
        seq_slot_assignment = (list(range(len(sampling_params_list))), len(sampling_params_list))
        scheduled_requests = harness._build_mock_requests(
            sampling_params_list=sampling_params_list,
            seq_slot_assignment=seq_slot_assignment,
            draft_lens=[0] * len(sampling_params_list),
        )
        sampler = TorchSampler(
            TorchSampler.Args(
                max_seq_len=321,
                max_draft_len=42,
                max_beam_width=1,
                max_num_sequences=len(sampling_params_list),
                max_total_draft_tokens=0,
                disable_overlap_scheduler=False,
            )
        )
        return harness._sample(
            sampler,
            scheduled_requests,
            {"logits": logits},
            num_repeats=self.NUM_STEPS,
            monkeypatch=monkeypatch,
        )

    def _logits(self, num_requests: int) -> torch.Tensor:
        return torch.testing.make_tensor(
            (num_requests, self.VOCAB_SIZE), dtype=torch.float32, device="cuda"
        )

    def test_seed_is_independent_of_batch_composition(self, monkeypatch: pytest.MonkeyPatch):
        """The core guarantee: batching must not perturb a seeded stream."""
        logits = self._logits(1).expand(3, -1).contiguous()
        seeded = self._sampling_params(1234)

        alone = self._run([seeded], logits=logits[:1], monkeypatch=monkeypatch)
        alone_other = self._run(
            [self._sampling_params(999)], logits=logits[2:], monkeypatch=monkeypatch
        )

        # The same seeded requests in a batch whose other members draw from the
        # same strategy group, one of them away from row 0.
        batched = self._run(
            [seeded, self._sampling_params(None), self._sampling_params(999)],
            logits=logits,
            monkeypatch=monkeypatch,
        )

        torch.testing.assert_close(alone[:, 0], batched[:, 0])
        torch.testing.assert_close(alone_other[:, 0], batched[:, 2])
        # Negative control: distinct seeds on identical logits draw distinct streams.
        assert not torch.equal(batched[:, 0], batched[:, 2])

    def test_seed_is_independent_of_strategy_mix(self, monkeypatch: pytest.MonkeyPatch):
        """Requests of other strategy kinds share the seeded request's group, so
        they must not perturb its stream either."""
        logits = self._logits(1).expand(4, -1).contiguous()
        seeded = self._sampling_params(1234)

        alone = self._run([seeded], logits=logits[:1], monkeypatch=monkeypatch)
        mixed = self._run(
            [
                SamplingParams(temperature=0.9, top_p=0.8),
                seeded,
                SamplingParams(temperature=1.1, min_p=0.05, seed=7),
                SamplingParams(temperature=0.7),
            ],
            logits=logits,
            monkeypatch=monkeypatch,
        )

        torch.testing.assert_close(alone[:, 0], mixed[:, 1])

    def test_seeded_row_position_does_not_matter(self, monkeypatch: pytest.MonkeyPatch):
        logits = self._logits(1).expand(3, -1).contiguous()
        seeded = self._sampling_params(1234)

        first = self._run(
            [seeded, self._sampling_params(None), self._sampling_params(999)],
            logits=logits,
            monkeypatch=monkeypatch,
        )
        last = self._run(
            [self._sampling_params(None), self._sampling_params(999), seeded],
            logits=logits,
            monkeypatch=monkeypatch,
        )

        torch.testing.assert_close(first[:, 0], last[:, 2])

    def test_unseeded_requests_do_not_replay_on_a_reused_slot(self):
        manager = _SeedManager(max_num_sequences=1, global_seed=42)
        device = torch.device("cpu")

        def unseeded(request_id: int) -> LlmRequest:
            return cast(
                LlmRequest,
                SimpleNamespace(
                    py_seq_slot=0,
                    py_request_id=request_id,
                    sampling_config=SamplingConfig(SamplingParams()._get_sampling_config()),
                ),
            )

        manager.observe([unseeded(1)])
        first = manager.take_row_seeds([0], device=device)
        manager.observe([unseeded(2)])
        second = manager.take_row_seeds([0], device=device)

        assert first.seed.tolist() == second.seed.tolist() == [42]
        assert first.offset.item() != second.offset.item()

    def test_multi_row_offsets_do_not_overlap(self):
        """Speculative decoding draws several rows per request per step.

        Those rows must be assigned distinct offsets of the request's stream,
        and the next step must resume past all of them -- otherwise a request
        would replay the same random numbers across steps.
        """
        manager = _SeedManager(max_num_sequences=4, global_seed=42)
        manager._seeds[0] = 1234
        manager._seeds[1] = 999
        manager._slot_seeded[0] = manager._slot_seeded[1] = True

        rows = [0, 0, 0, 1]  # slot 0 draws 3 tokens this step, slot 1 draws 1
        device = torch.device("cpu")

        first = manager.take_row_seeds(rows, device=device)
        assert first.seed.tolist() == [1234, 1234, 1234, 999]
        second = manager.take_row_seeds(rows, device=device)

        # Distinct slots carry distinct seeds, so they are independent streams
        # and may share offsets; within a slot no offset may repeat.
        per_slot: dict[int, list[int]] = {}
        for offsets in (first.offset.tolist(), second.offset.tolist()):
            for slot, off in zip(rows, offsets):
                per_slot.setdefault(slot, []).append(off)
        assert per_slot == {0: [0, 1, 2, 3, 4, 5], 1: [0, 1]}

    def test_unseeded_rows_take_distinct_offsets(self):
        manager = _SeedManager(max_num_sequences=4, global_seed=42)
        device = torch.device("cpu")

        first = manager.take_row_seeds([0, 1, 2], device=device)
        second = manager.take_row_seeds([2, 3], device=device)

        assert first.seed.tolist() + second.seed.tolist() == [42] * 5
        assert first.offset.tolist() + second.offset.tolist() == [
            UNSEEDED_OFFSET_BASE + i for i in range(5)
        ]

    def test_unseeded_offsets_continue_across_mixed_batches(self):
        manager = _SeedManager(max_num_sequences=4, global_seed=42)
        manager._seeds[0] = 1234
        manager._slot_seeded[0] = True
        device = torch.device("cpu")

        before = manager.take_row_seeds([1], device=device)
        mixed = manager.take_row_seeds([0, 1], device=device)
        after = manager.take_row_seeds([1], device=device)

        assert mixed.seed.tolist() == [1234, 42]
        unseeded = before.offset.tolist() + mixed.offset.tolist()[1:] + after.offset.tolist()
        assert unseeded == [UNSEEDED_OFFSET_BASE + i for i in range(3)]

    def test_user_seed_equal_to_global_seed_does_not_share_unseeded_streams(self):
        manager = _SeedManager(max_num_sequences=4, global_seed=42)
        manager._seeds[0] = 42
        manager._slot_seeded[0] = True
        device = torch.device("cpu")

        for _ in range(4):
            seeds = manager.take_row_seeds([0, 1], device=device)
            assert seeds.seed.tolist() == [42, 42]
            seeded_offset, unseeded_offset = seeds.offset.tolist()
            assert seeded_offset < UNSEEDED_OFFSET_BASE <= unseeded_offset


class TestTopPDecay:
    """Minimal functional guards for Top-P Decay in TorchSampler.

    Covers resolution, the override of the sampled top-p, the post-sample
    runtime update (parity with the recurrence the former C++ computeToppDecay
    implemented), and per-request rejection of unsupported combinations.
    """

    @staticmethod
    def _make_sampler(*, max_draft_len=0):
        return TorchSampler(
            TorchSampler.Args(
                max_seq_len=128,
                max_draft_len=max_draft_len,
                max_num_sequences=8,
                max_beam_width=1,
                max_total_draft_tokens=max_draft_len,
                disable_overlap_scheduler=True,
            )
        )

    def test_resolution(self):
        # Active decay (set and < 1.0) makes an otherwise-greedy request sample
        # (initial top-p defaults to 1.0), so the decayed runtime value can take
        # effect on later steps.
        def resolve(**kw: Any) -> RowSamplingParams:
            return resolve_row_params(
                temperature=kw.get("temperature"),
                top_k=kw.get("top_k"),
                top_p=kw.get("top_p"),
                min_p=kw.get("min_p"),
                top_p_decay=kw.get("top_p_decay"),
            )

        assert resolve(top_p_decay=0.5) == (SamplingMode.SAMPLING, 1.0, 0, 1.0, 0.0)
        assert resolve(top_k=50, top_p=0.9, top_p_decay=0.8) == pytest.approx(
            (SamplingMode.SAMPLING, 1.0, 50, 0.9, 0.0)
        )
        # decay == 1.0 (the C++ default) is a no-op and does not activate...
        assert resolve(top_p_decay=1.0).mode is SamplingMode.GREEDY
        # ...and an explicit greedy control wins over an active decay.
        assert resolve(top_p_decay=0.5, top_k=1).mode is SamplingMode.GREEDY

    # Every sampled row is offered the decayed top-p, whatever other filters it
    # uses. Logits are chosen so the static top_p=1.0 leaves every token
    # samplable (min_p=0.1 keeps them all too), while the decayed runtime top-p
    # of 0.3 is below the argmax's own probability and collapses the nucleus
    # onto it.
    @pytest.mark.parametrize(
        "params",
        [
            pytest.param(dict(top_p=1.0), id="top_p"),
            pytest.param(dict(top_k=5, top_p=1.0), id="top_k_top_p"),
            pytest.param(dict(min_p=0.1), id="min_p"),
        ],
    )
    @pytest.mark.parametrize("return_probs", [True, False], ids=["with_probs", "sample_only"])
    def test_decay_override_reaches_sampling(self, params, return_probs):
        num_rows, vocab, decayed_top_p = 64, 5, 0.3
        logits = torch.zeros(num_rows, vocab, device="cuda")
        logits[:, 0] = 1.0
        argmax = 0
        slot, other_slot = 0, 1

        def run(is_decay_slot: bool) -> set[int]:
            sampler = self._make_sampler()
            sampler._slot_params.admit(
                [self._mock_request(SamplingParams(top_p_decay=0.8, **params), slot=slot)],
                torch.tensor([slot], dtype=torch.int64, device="cuda"),
            )
            # Some slot is always decay-active, so it is the device gate that
            # decides whether the override applies to this one.
            decay_slot = slot if is_decay_slot else other_slot
            sampler._top_p_decay._slots.add(decay_slot)
            store = sampler._top_p_decay.store
            store.runtime_top_p_decay_cuda[decay_slot] = decayed_top_p
            store.is_top_p_decay_slot_cuda[decay_slot] = True
            tokens, _, _ = sampler._sample_fused(
                logits, [slot] * num_rows, return_probs=return_probs
            )
            return set(tokens.flatten().tolist())

        # Gate off: the static top-p applies and sampling spreads over the vocab.
        assert len(run(is_decay_slot=False)) > 1
        # Gate on: the decayed runtime top-p replaces it and only the argmax survives.
        assert run(is_decay_slot=True) == {argmax}

    def test_runtime_update_parity(self):
        # Post-sample update parity with the C++ computeToppDecay recurrence
        # (a negative reset_id never matches, since token ids are non-negative):
        #   runtime = initial                    if token == reset_id
        #           = max(runtime * decay, min)  otherwise
        sampler = self._make_sampler()
        store = sampler._top_p_decay.store
        configs = [
            dict(initial=0.8, decay=0.3, top_p_min=0.5, reset_id=2),  # decay, then reset
            dict(initial=0.2, decay=0.9, top_p_min=0.1, reset_id=-1),  # plain decay, floored
            dict(initial=0.3, decay=0.5, top_p_min=0.6, reset_id=-1),  # min > initial: rises
        ]
        token_steps = [[1, 2, 3], [9, 9, 9], [9, 9, 9]]
        slots = list(range(len(configs)))
        for slot, cfg in zip(slots, configs):
            sampler._top_p_decay._slots.add(slot)
            store.runtime_top_p_decay_cuda[slot] = cfg["initial"]
            store.initial_top_p_decay_cuda[slot] = cfg["initial"]
            store.top_p_decay_cuda[slot] = cfg["decay"]
            store.top_p_decay_min_cuda[slot] = cfg["top_p_min"]
            store.top_p_decay_reset_ids_cuda[slot] = cfg["reset_id"]
            store.is_top_p_decay_slot_cuda[slot] = True

        runtime = [cfg["initial"] for cfg in configs]
        slots_cuda = torch.tensor(slots, dtype=torch.int64, device="cuda")
        for step in range(3):
            for slot in slots:
                sampler.store.new_tokens[0, slot, 0] = token_steps[slot][step]
            sampler._top_p_decay.update_after_sample(
                step_tokens=sampler.store.new_tokens[0, :, 0], sampled_slots_cuda=slots_cuda
            )
            got = store.runtime_top_p_decay_cuda.cpu()
            for slot, cfg in zip(slots, configs):
                tok = token_steps[slot][step]
                if tok == cfg["reset_id"]:
                    runtime[slot] = cfg["initial"]
                else:
                    runtime[slot] = max(runtime[slot] * cfg["decay"], cfg["top_p_min"])
                assert got[slot].item() == pytest.approx(runtime[slot], abs=1e-6), (step, slot)

    @staticmethod
    def _mock_request(params: SamplingParams, *, draft_tokens=None, slot=None):
        params._validate()
        req = SimpleNamespace(
            sampling_config=SamplingConfig(params._get_sampling_config()),
            is_context_init_state=False,
            py_draft_tokens=draft_tokens,
            py_request_id=0,
            py_seq_slot=slot,
            is_dummy=False,
            py_return_log_probs=False,
            # Read by the row_stride query in sampler_common; these tests are
            # single-beam, so the static admission width is 1.
            py_beam_width=1,
        )
        req.get_beam_width_by_iter = lambda for_next_iteration=False: 1
        return cast(LlmRequest, req)

    @pytest.mark.parametrize(
        "bad_kwargs",
        [
            {"top_p_decay": 1.5},
            {"top_p_decay": -0.5},
            {"top_p_decay": 0.0},
            {"top_p_min": 0.0},
            {"top_p_min": 1.5},
            {"top_p_reset_ids": -1},
        ],
    )
    def test_out_of_range_decay_params_rejected(self, bad_kwargs):
        # Out-of-range decay params raise (mirroring the executor::SamplingConfig
        # constructor's hard checks) instead of the former warn-and-default.
        with pytest.raises(ValueError):
            SamplingParams(**bad_kwargs)

    def test_reject_speculative_draft_tokens(self):
        # Decay + draft tokens through TorchSampler is rejected per-request at
        # admission (validate_request), so only the offending request fails.
        sampler = self._make_sampler(max_draft_len=4)
        with pytest.raises(ValueError, match="speculative"):
            sampler.validate_request(
                self._mock_request(SamplingParams(top_p=0.9, top_p_decay=0.5), draft_tokens=[1, 2])
            )
        # Same request without decay is accepted.
        sampler.validate_request(self._mock_request(SamplingParams(top_p=0.9), draft_tokens=[1, 2]))

    @pytest.mark.parametrize(
        "beam_width_array, expected_max_width",
        [([], 1), (None, 1), ([1], 1), ([1, 2], 2), ([3, 5, 7], 7)],
    )
    def test_beam_width_array_max_handles_empty(
        self, beam_width_array: list[int] | None, expected_max_width: int
    ) -> None:
        # An empty beam_width_array reaches the sampler: the executor's
        # checkBeamWidthArray bounds only the array's length, so [] passes
        # admission. _get_max_beam_width must fall back to beam_width instead of
        # reducing over the empty array, and must still take the array's maximum
        # when it has entries.
        #
        # Build the request through SamplingParams, the way production does.
        request = self._mock_request(SamplingParams(top_p=0.9, beam_width_array=beam_width_array))
        assert _get_max_beam_width(request) == expected_max_width
        # The same request must survive admission: top_p_decay is unset, but
        # TopPDecayHandler.validate_request resolves the sampling params -- and
        # with them the beam width -- before it checks whether decay is active.
        self._make_sampler().validate_request(request)


@force_ampere
def test_embedding_bias():
    vocab_size = 1234
    req_num_steps = torch.tensor([2, 1, 3], dtype=torch.int32)
    seq_slots = [3, 1, 2]
    biases = [
        ((42, 1), (123, -0.5)),
        ((1, -1.27),),
        None,
    ]

    def _mock_request(seq_slot: int, bias: EmbeddingBias | None, request_id: int) -> LlmRequest:
        return SimpleNamespace(
            py_seq_slot=seq_slot,
            py_embedding_bias=bias,
            py_request_id=request_id,
        )

    requests = [
        _mock_request(seq_slot=seq_slot, bias=bias, request_id=request_id)
        for request_id, (seq_slot, bias) in enumerate(zip(seq_slots, biases))
    ]

    logits_cuda = torch.testing.make_tensor(
        (req_num_steps.sum(), vocab_size), dtype=torch.float32, device="cuda"
    )

    cache = EmbeddingBiasCache(
        logit_dtype=logits_cuda.dtype,
        vocab_size=vocab_size,
        max_seq_slots=128,
        device=logits_cuda.device,
    )

    hit_count = 0
    _is_cached_orig = cache._is_cached

    def _is_cached(req: LlmRequest) -> bool:
        hit = _is_cached_orig(req)
        nonlocal hit_count
        if hit:
            hit_count += 1
        return hit

    cache._is_cached = _is_cached

    logits_cuda_in = logits_cuda.clone()

    def _validate_bias_application(requests_mask: list[bool]):
        logits_cuda[...] = logits_cuda_in
        req_num_steps_selected = req_num_steps[requests_mask]
        requests_selected = [req for req, mask in zip(requests, requests_mask, strict=True) if mask]
        biases_selected = [bias for bias, mask in zip(biases, requests_mask, strict=True) if mask]

        cache.apply_bias(
            logits_cuda[: req_num_steps_selected.sum()],
            requests_selected,
            req_num_steps_selected,
        )

        current_offset = 0
        for req, num_steps, bias in zip(requests_selected, req_num_steps_selected, biases_selected):
            req_logits_in = logits_cuda_in[current_offset : (current_offset + num_steps)]
            req_logits_out = logits_cuda[current_offset : (current_offset + num_steps)]
            start_idx = 0
            if bias is not None:
                for idx, val in bias:
                    torch.testing.assert_allclose(
                        req_logits_out[:, start_idx:idx], req_logits_in[:, start_idx:idx]
                    )
                    torch.testing.assert_allclose(
                        req_logits_out[:, idx], req_logits_in[:, idx] + val
                    )
                    start_idx = idx + 1
            torch.testing.assert_allclose(
                req_logits_out[:, start_idx:], req_logits_in[:, start_idx:]
            )
            current_offset += num_steps

    _validate_bias_application([True, False, True])
    assert hit_count == 0

    _validate_bias_application([True, True, True])
    assert hit_count == 1


def test_embedding_bias_unbiased_sampler_step_skips_cache_allocation(
    monkeypatch: pytest.MonkeyPatch,
):
    vocab_size = 65536
    max_num_sequences = 512
    sampler = TorchSampler(
        TorchSampler.Args(
            max_seq_len=128,
            max_draft_len=0,
            max_beam_width=1,
            max_num_sequences=max_num_sequences,
            max_total_draft_tokens=0,
            disable_overlap_scheduler=True,
        )
    )

    unbiased_req = LlmRequest(
        request_id=0,
        max_new_tokens=4,
        input_tokens=[12],
        sampling_config=SamplingConfig(SamplingParams()._get_sampling_config()),
        seq_slot=0,
        is_streaming=False,
    )
    scheduled_unbiased = ScheduledRequests()
    scheduled_unbiased.context_requests_last_chunk = [unbiased_req]

    logits_unbiased = torch.zeros((1, vocab_size), dtype=torch.float32, device="cuda")
    logits_unbiased[0, 7] = 5.0

    torch.cuda.synchronize()
    alloc_before = torch.cuda.memory_allocated()
    state = sampler.sample_async(
        scheduled_unbiased,
        model_outputs={"logits": logits_unbiased},
        num_context_logits_prefix_sum=[0, 1],
        resource_manager=None,
    )
    assert state.sampler_event is not None
    state.sampler_event.synchronize()
    alloc_after = torch.cuda.memory_allocated()

    # A dense (max_num_sequences, vocab_size) fp32 table would hold 128 MiB, and an unbiased
    # FULL context step must not even construct the EmbeddingBiasCache instance.
    assert sampler._embedding_bias_cache is None
    assert alloc_after - alloc_before < 16 * 1024 * 1024
    assert state.host is not None
    assert int(state.host.new_tokens[0, 0, 0]) == 7

    # Control: two biased requests shift their argmaxes and stay sparse.
    req_a = LlmRequest(
        request_id=1,
        max_new_tokens=4,
        input_tokens=[12],
        sampling_config=SamplingConfig(SamplingParams()._get_sampling_config()),
        seq_slot=1,
        is_streaming=False,
        embedding_bias=tuple((100 + i, 0.25) for i in range(250)) + ((19, 12.0),),
    )
    req_b = LlmRequest(
        request_id=2,
        max_new_tokens=4,
        input_tokens=[12],
        sampling_config=SamplingConfig(SamplingParams()._get_sampling_config()),
        seq_slot=2,
        is_streaming=False,
        embedding_bias=((33, 12.0),),
    )
    scheduled_pair = ScheduledRequests()
    scheduled_pair.context_requests_last_chunk = [req_a, req_b]
    sampler.setup_sampler_step(scheduled_pair)
    logits_pair = torch.zeros((2, vocab_size), dtype=torch.float32, device="cuda")
    logits_pair[:, 7] = 5.0
    state_pair = sampler.sample_async(
        scheduled_pair,
        model_outputs={"logits": logits_pair},
        num_context_logits_prefix_sum=[0, 1, 2],
        resource_manager=None,
    )
    assert state_pair.sampler_event is not None
    state_pair.sampler_event.synchronize()
    alloc_after_biased = torch.cuda.memory_allocated()
    assert alloc_after_biased - alloc_before < 16 * 1024 * 1024
    assert state_pair.host is not None
    assert int(state_pair.host.new_tokens[0, 1, 0]) == 19
    assert int(state_pair.host.new_tokens[0, 2, 0]) == 33

    # Request release must stay allocation-free (cannot abort PyExecutor._free_request_resources
    # before resource_manager.free_resources) and preserve surviving biased requests.
    from unittest.mock import Mock

    from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor

    real_empty = torch.empty

    def _forbid_cuda_empty(*args, **kwargs):
        dev = kwargs.get("device")
        if dev is not None and torch.device(dev).type == "cuda":
            raise RuntimeError("unexpected CUDA allocation during release")
        return real_empty(*args, **kwargs)

    assert sampler._embedding_bias_cache is not None
    cache = sampler._embedding_bias_cache
    assert 1 in cache._slot_to_request and 2 in cache._slot_to_request
    req_b_bias_id = cache._slot_to_request[2][1]
    req_b_payload = cache._bias_payloads[req_b_bias_id]
    req_b_ptrs = (req_b_payload.idx_ptr, req_b_payload.val_ptr)

    cleanup_executor = SimpleNamespace(
        kv_connector_manager=None,
        enable_attention_dp=False,
        sampler=sampler,
        resource_manager=SimpleNamespace(free_resources=Mock()),
        _prefetched_request_ids=set(),
        disagg=SimpleNamespace(forget_request=Mock()),
        model_engine=SimpleNamespace(release_request=Mock()),
        draft_model_engine=None,
    )
    alloc_count_before_release = torch.cuda.memory_stats()["allocation.all.allocated"]
    with monkeypatch.context() as mp:
        mp.setattr(torch, "empty", _forbid_cuda_empty)
        PyExecutor._free_request_resources(cleanup_executor, req_a)
    assert torch.cuda.memory_stats()["allocation.all.allocated"] == alloc_count_before_release
    cleanup_executor.resource_manager.free_resources.assert_called_once_with(req_a)
    # Only req_a's slot is detached; req_b still points at its original cached payload.
    assert 1 not in cache._slot_to_request
    assert cache._slot_to_request[2] == (req_b.py_request_id, req_b_bias_id)
    assert (
        cache._bias_payloads[req_b_bias_id].idx_ptr,
        cache._bias_payloads[req_b_bias_id].val_ptr,
    ) == req_b_ptrs

    scheduled_survivor = ScheduledRequests()
    scheduled_survivor.generation_requests = [req_b]
    logits_survivor = torch.zeros((1, vocab_size), dtype=torch.float32, device="cuda")
    logits_survivor[0, 7] = 5.0
    state_survivor = sampler.sample_async(
        scheduled_survivor,
        model_outputs={"logits": logits_survivor},
        num_context_logits_prefix_sum=[0],
        resource_manager=None,
    )
    assert state_survivor.sampler_event is not None
    state_survivor.sampler_event.synchronize()
    assert state_survivor.host is not None
    assert int(state_survivor.host.new_tokens[0, 2, 0]) == 33

    # Reusing slot 2 via setup_sampler_step against a live cache detaches req_b's slot binding.
    reused_slot_req = LlmRequest(
        request_id=3,
        max_new_tokens=4,
        input_tokens=[12],
        sampling_config=SamplingConfig(SamplingParams()._get_sampling_config()),
        seq_slot=2,
        is_streaming=False,
    )
    scheduled_reuse = ScheduledRequests()
    scheduled_reuse.context_requests_last_chunk = [reused_slot_req]
    sampler.setup_sampler_step(scheduled_reuse)
    assert 2 not in cache._slot_to_request
    logits_reuse = torch.zeros((1, vocab_size), dtype=torch.float32, device="cuda")
    logits_reuse[0, 7] = 5.0
    state_reuse = sampler.sample_async(
        scheduled_reuse,
        model_outputs={"logits": logits_reuse},
        num_context_logits_prefix_sum=[0, 1],
        resource_manager=None,
    )
    assert state_reuse.sampler_event is not None
    state_reuse.sampler_event.synchronize()
    assert state_reuse.host is not None
    assert int(state_reuse.host.new_tokens[0, 2, 0]) == 7
    assert torch.cuda.memory_allocated() - alloc_before < 16 * 1024 * 1024


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_embedding_bias_cache_sparse_dedup_and_eviction(
    dtype: torch.dtype, monkeypatch: pytest.MonkeyPatch
):
    import gc
    import sys

    vocab_size = 4096
    max_seq_slots = 2048

    def _mock_request(seq_slot: int, bias: EmbeddingBias | None, request_id: int) -> LlmRequest:
        return SimpleNamespace(
            py_seq_slot=seq_slot,
            py_embedding_bias=bias,
            py_request_id=request_id,
        )

    gc.collect()
    torch.cuda.synchronize()
    alloc_before = torch.cuda.memory_allocated()
    default_cache = EmbeddingBiasCache(
        logit_dtype=dtype,
        vocab_size=vocab_size,
        max_seq_slots=max_seq_slots,
        device=torch.device("cuda"),
    )
    torch.cuda.synchronize()
    # Construction allocates no dense GPU table.
    assert torch.cuda.memory_allocated() - alloc_before == 0
    del default_cache

    budget_entries = 2000
    cache = EmbeddingBiasCache(
        logit_dtype=dtype,
        vocab_size=vocab_size,
        max_seq_slots=max_seq_slots,
        device=torch.device("cuda"),
        max_cached_entries=budget_entries,
        max_cached_biases=8,
    )
    torch.cuda.synchronize()
    assert torch.cuda.memory_allocated() - alloc_before == 0

    # Two distinct, equal multi-tile (> 256 entries) bias tuples.
    long_bias_a: EmbeddingBias = tuple((i * 5, float((i % 7) - 3) * 0.25) for i in range(600))
    long_bias_b: EmbeddingBias = tuple((idx, val) for idx, val in long_bias_a)
    assert long_bias_a == long_bias_b and long_bias_a is not long_bias_b
    refcount_b_before = sys.getrefcount(long_bias_b)
    short_bias: EmbeddingBias = ((3, 1.5), (vocab_size - 1, -2.0))

    def _apply_and_check(
        requests: list[LlmRequest],
        steps: list[int],
        *,
        strided: bool = False,
        extra_padded_rows: int = 0,
        target_cache: EmbeddingBiasCache | None = None,
    ) -> None:
        active_cache = cache if target_cache is None else target_cache
        total_rows = sum(steps) + extra_padded_rows
        if strided:
            backing = torch.testing.make_tensor(
                (total_rows, vocab_size + 16), dtype=dtype, device="cuda"
            )
            logits = backing[:, :vocab_size]
        else:
            logits = torch.testing.make_tensor((total_rows, vocab_size), dtype=dtype, device="cuda")
        expected = logits.clone()
        offset = 0
        for req, num_steps in zip(requests, steps, strict=True):
            if req.py_embedding_bias:
                for idx, val in req.py_embedding_bias:
                    expected[offset : offset + num_steps, idx] += torch.tensor(
                        val, dtype=dtype, device="cuda"
                    )
            offset += num_steps

        active_cache.apply_bias(logits, requests, torch.tensor(steps, dtype=torch.int32))
        torch.testing.assert_close(logits, expected)

    # Step 1: distinct equal tuples deduplicate to one payload (zero extra GPU bytes)
    # without retaining any transitive reference to the duplicate object (verified via
    # refcount while slot 1 remains active), and valid padded logits leave padding untouched.
    req_a = _mock_request(seq_slot=0, bias=long_bias_a, request_id=10)
    _apply_and_check([req_a], [2], strided=True)
    torch.cuda.synchronize()
    alloc_after_first = torch.cuda.memory_allocated()

    req_b = _mock_request(seq_slot=1, bias=long_bias_b, request_id=11)
    _apply_and_check([req_a, req_b], [2, 1], strided=True, extra_padded_rows=3)
    torch.cuda.synchronize()
    assert torch.cuda.memory_allocated() == alloc_after_first

    req_c = _mock_request(seq_slot=2, bias=short_bias, request_id=12)
    req_d = _mock_request(seq_slot=3, bias=None, request_id=13)
    _apply_and_check([req_a, req_b, req_c, req_d], [2, 1, 3, 1], strided=True, extra_padded_rows=3)

    # Drop the caller request while slot 1 is still bound in cache:
    # sys.getrefcount must return to refcount_b_before (any direct or tuple-nested
    # retention inside cache fails this check).
    del req_b
    gc.collect()
    assert sys.getrefcount(long_bias_b) == refcount_b_before

    # Step 2: allocation failure on cache miss leaves previous state intact; retry succeeds.
    fault_bias: EmbeddingBias = ((17, 2.5), (99, -1.25))
    real_empty = torch.empty

    def _make_failing_empty(*, fail_once: bool = True):
        state = {"armed": True}

        def _failing_empty(*args, **kwargs):
            dev = kwargs.get("device")
            if state["armed"] and dev is not None and torch.device(dev).type == "cuda":
                if fail_once:
                    state["armed"] = False
                raise RuntimeError("simulated allocation failure")
            return real_empty(*args, **kwargs)

        return _failing_empty

    # 2a: failure on the very first miss of a fresh cache.
    fresh_cache = EmbeddingBiasCache(
        logit_dtype=dtype,
        vocab_size=vocab_size,
        max_seq_slots=max_seq_slots,
        device=torch.device("cuda"),
    )
    fresh_req = _mock_request(seq_slot=0, bias=fault_bias, request_id=199)
    fresh_logits = torch.testing.make_tensor((1, vocab_size), dtype=dtype, device="cuda")
    fresh_expected = fresh_logits.clone()
    for idx, val in fault_bias:
        fresh_expected[0, idx] += torch.tensor(val, dtype=dtype, device="cuda")
    with monkeypatch.context() as mp:
        mp.setattr(torch, "empty", _make_failing_empty(fail_once=True))
        with pytest.raises(RuntimeError, match="simulated allocation failure"):
            fresh_cache.apply_bias(fresh_logits, [fresh_req], torch.tensor([1], dtype=torch.int32))
    fresh_cache.apply_bias(fresh_logits, [fresh_req], torch.tensor([1], dtype=torch.int32))
    torch.testing.assert_close(fresh_logits, fresh_expected)
    del fresh_cache, fresh_logits, fresh_expected

    # 2b: failure on the second of two misses against an already-populated cache leaves all
    # prior cache metadata, live payload pointers, and logits untouched; retry then succeeds.
    fault_bias_2: EmbeddingBias = ((23, -0.75), (105, 3.25))
    req_fault_1 = _mock_request(seq_slot=10, bias=fault_bias, request_id=200)
    req_fault_2 = _mock_request(seq_slot=11, bias=fault_bias_2, request_id=201)
    two_miss_logits = torch.testing.make_tensor((2, vocab_size), dtype=dtype, device="cuda")
    two_miss_orig = two_miss_logits.clone()
    two_miss_expected = two_miss_logits.clone()
    for row_i, req_i in enumerate((req_fault_1, req_fault_2)):
        for idx, val in req_i.py_embedding_bias:
            two_miss_expected[row_i, idx] += torch.tensor(val, dtype=dtype, device="cuda")

    pre_bias_to_id = dict(cache._bias_to_id)
    pre_total_entries = cache._total_entries
    pre_slot_to_request = dict(cache._slot_to_request)
    req_a_id = cache._slot_to_request[0][1]
    req_c_id = cache._slot_to_request[2][1]
    pre_live_ptrs = (
        (
            cache._bias_payloads[req_a_id].idx_ptr,
            cache._bias_payloads[req_a_id].val_ptr,
            cache._bias_payloads[req_a_id].length,
        ),
        (
            cache._bias_payloads[req_c_id].idx_ptr,
            cache._bias_payloads[req_c_id].val_ptr,
            cache._bias_payloads[req_c_id].length,
        ),
    )

    cuda_empty_calls = 0

    def _fail_on_third_cuda_empty(*args, **kwargs):
        nonlocal cuda_empty_calls
        dev = kwargs.get("device")
        if dev is not None and torch.device(dev).type == "cuda":
            cuda_empty_calls += 1
            # 1st & 2nd CUDA empty allocate req_fault_1's (idx, val); 3rd fails req_fault_2.
            if cuda_empty_calls == 3:
                raise RuntimeError("simulated allocation failure")
        return real_empty(*args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(torch, "empty", _fail_on_third_cuda_empty)
        with pytest.raises(RuntimeError, match="simulated allocation failure"):
            cache.apply_bias(
                two_miss_logits,
                [req_fault_1, req_fault_2],
                torch.tensor([1, 1], dtype=torch.int32),
            )
    assert cuda_empty_calls == 3
    assert cache._bias_to_id == pre_bias_to_id
    assert cache._total_entries == pre_total_entries
    assert cache._slot_to_request == pre_slot_to_request
    assert (
        (
            cache._bias_payloads[req_a_id].idx_ptr,
            cache._bias_payloads[req_a_id].val_ptr,
            cache._bias_payloads[req_a_id].length,
        ),
        (
            cache._bias_payloads[req_c_id].idx_ptr,
            cache._bias_payloads[req_c_id].val_ptr,
            cache._bias_payloads[req_c_id].length,
        ),
    ) == pre_live_ptrs
    torch.testing.assert_close(two_miss_logits, two_miss_orig)

    cache.apply_bias(
        two_miss_logits,
        [req_fault_1, req_fault_2],
        torch.tensor([1, 1], dtype=torch.int32),
    )
    torch.testing.assert_close(two_miss_logits, two_miss_expected)
    del two_miss_logits, two_miss_orig, two_miss_expected

    # Step 3: token bounds, type (including against an already-cached int key), target-dtype
    # finiteness (including float32 max on bfloat16), and row-height validation reject invalid
    # inputs before dispatch without modifying logits.
    int_one_req = _mock_request(seq_slot=20, bias=((1, 1.0),), request_id=202)
    _apply_and_check([int_one_req], [1])
    bad_cases: list[tuple[EmbeddingBias, str]] = [
        (((vocab_size, 1.0),), "Embedding bias index must be in"),
        (((-1, 1.0),), "Embedding bias index must be in"),
        (((5, float("nan")),), "Embedding bias values must be finite"),
        (((5, float("inf")),), "Embedding bias values must be finite"),
        (((5, 1e308),), "Embedding bias values must be finite"),
        (((5.7, 1.0),), "Embedding bias token indices must be integers"),
        (((True, 1.0),), "Embedding bias token indices must be integers"),
        (((1.0, 1.0),), "Embedding bias token indices must be integers"),
    ]
    if dtype == torch.bfloat16:
        bad_cases.append(
            (((5, float(torch.finfo(torch.float32).max)),), "Embedding bias values must be finite")
        )
    for bad_bias, err_pat in bad_cases:
        logits = torch.testing.make_tensor((1, vocab_size), dtype=dtype, device="cuda")
        logits_orig = logits.clone()
        with pytest.raises(ValueError, match=err_pat):
            cache.apply_bias(
                logits,
                [_mock_request(seq_slot=21, bias=bad_bias, request_id=203)],
                torch.tensor([1], dtype=torch.int32),
            )
        torch.testing.assert_close(logits, logits_orig)
        del logits, logits_orig
    cache.release_slot(20, request_id=202)

    short_logits = torch.testing.make_tensor((2, vocab_size), dtype=dtype, device="cuda")
    short_logits_orig = short_logits.clone()
    with pytest.raises(ValueError, match="exceed logits height"):
        cache.apply_bias(
            short_logits,
            [req_a, req_c],
            torch.tensor([2, 1], dtype=torch.int32),
        )
    torch.testing.assert_close(short_logits, short_logits_orig)
    del short_logits, short_logits_orig

    # Step 4: turnover across 40 sequential 1000-entry biases (40,000 total entries) stays bounded
    # tightly near budget_entries=2000 plus the pre-allocated 2-slot metadata ring; payloads store
    # (int32, float32) = 8 bytes/entry.
    payload_entry_bytes = 4 + 4
    meta_ring_bytes = EmbeddingBiasCache._META_RING_SLOTS * 5 * max_seq_slots * 8
    min_scratch_bytes = EmbeddingBiasCache._STREAM_CHUNK_FALLBACKS[-1] * payload_entry_bytes
    for slot in (0, 1, 2, 10, 11):
        cache.release_slot(slot)
    for i in range(40):
        turn_bias: EmbeddingBias = tuple(((j * 3 + i) % vocab_size, 0.125) for j in range(1000))
        turn_req = _mock_request(seq_slot=30 + (i % 4), bias=turn_bias, request_id=300 + i)
        _apply_and_check([turn_req], [1])
        cache.release_slot(turn_req.py_seq_slot, request_id=turn_req.py_request_id)
    gc.collect()
    torch.cuda.synchronize()
    retained_after_turnover = torch.cuda.memory_allocated() - alloc_before
    assert cache._total_entries <= budget_entries
    # Allow small allocator block rounding above budget_entries * payload_entry_bytes +
    # meta_ring + min_scratch, still far below retaining all 40,000 entries.
    assert (
        retained_after_turnover
        <= budget_entries * payload_entry_bytes + meta_ring_bytes + min_scratch_bytes + 16 * 1024
    )

    # Step 4b: real torch.OutOfMemoryError during upload drains inactive payloads and retries once.
    assert len(cache._inactive_bias_ids) > 0
    oom_req = _mock_request(seq_slot=35, bias=((77, 1.5), (88, -0.5)), request_id=450)
    oom_logits = torch.testing.make_tensor((1, vocab_size), dtype=dtype, device="cuda")
    oom_expected = oom_logits.clone()
    oom_expected[0, 77] += torch.tensor(1.5, dtype=dtype, device="cuda")
    oom_expected[0, 88] += torch.tensor(-0.5, dtype=dtype, device="cuda")
    oom_fired = {"done": False}

    def _oom_once_empty(*args, **kwargs):
        dev = kwargs.get("device")
        if not oom_fired["done"] and dev is not None and torch.device(dev).type == "cuda":
            oom_fired["done"] = True
            raise torch.OutOfMemoryError("simulated CUDA OOM")
        return real_empty(*args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(torch, "empty", _oom_once_empty)
        cache.apply_bias(oom_logits, [oom_req], torch.tensor([1], dtype=torch.int32))
    assert oom_fired["done"]
    assert len(cache._inactive_bias_ids) == 0
    torch.testing.assert_close(oom_logits, oom_expected)
    cache.release_slot(35, request_id=450)
    del oom_logits, oom_expected

    # Step 5: oversized payload lifecycle — hard total GPU entry cap routes req_big (3500 > 2000)
    # through bounded host-backed chunked streaming rather than exceeding the GPU budget,
    # release_slot is allocation-free (verified via both torch.empty guard and CUDA allocator
    # allocation counter), immediately releases the host payload and scratch while keeping
    # req_small intact on GPU, and drops retained memory to 0 when empty.
    req_big = _mock_request(seq_slot=40, bias=tuple((j, 0.25) for j in range(3500)), request_id=500)
    req_small = _mock_request(
        seq_slot=41, bias=tuple((j * 2, 0.5) for j in range(20)), request_id=501
    )
    # Also test a skewed batch (1 long 3500-entry host-streamed bias + 17 short GPU-cached biases)
    # under the 1-D binary-search exact-tile kernel.
    skewed_reqs = [req_big, req_small] + [
        _mock_request(
            seq_slot=42 + k,
            bias=tuple(((k * 13 + j) % vocab_size, 0.125 * (j + 1)) for j in range(4)),
            request_id=510 + k,
        )
        for k in range(16)
    ]
    _apply_and_check(skewed_reqs, [1] * len(skewed_reqs))
    assert cache._total_entries <= budget_entries
    assert len(cache._host_payloads) == 1
    assert cache._stream_scratch is not None
    scratch_bytes = cache._stream_scratch.capacity * payload_entry_bytes
    for r in skewed_reqs[2:]:
        cache.release_slot(r.py_seq_slot, request_id=r.py_request_id)
    torch.cuda.synchronize()
    assert (
        torch.cuda.memory_allocated() - alloc_before
        <= budget_entries * payload_entry_bytes
        + meta_ring_bytes
        + min_scratch_bytes
        + scratch_bytes
        + 16 * 1024
    )

    # Releasing req_big must perform zero CUDA allocations and immediately release req_big's
    # host payload and fast streaming scratch without touching req_small (while up to
    # max_cached_biases small inactive GPU biases and the 8 KiB min scratch remain cached).
    allocs_before_release = torch.cuda.memory_stats()["allocation.all.allocated"]
    with monkeypatch.context() as mp:
        mp.setattr(torch, "empty", _make_failing_empty(fail_once=False))
        cache.release_slot(40, request_id=500)
    assert torch.cuda.memory_stats()["allocation.all.allocated"] == allocs_before_release
    assert len(cache._host_payloads) == 0
    assert cache._stream_scratch is None
    gc.collect()
    torch.cuda.synchronize()
    assert (
        torch.cuda.memory_allocated() - alloc_before
        <= (20 + 8 * 4) * payload_entry_bytes + meta_ring_bytes + min_scratch_bytes + 16 * 1024
    )
    _apply_and_check([req_small], [1])
    cache.release_slot(41, request_id=501)

    # Triggering an oversized (> max_cached_entries) bias alone on an empty cache streams from CPU
    # and drops retained GPU memory cleanly to 0 (including _meta_ring and _stream_scratch) on release.
    solo_cache = EmbeddingBiasCache(
        logit_dtype=dtype,
        vocab_size=vocab_size,
        max_seq_slots=max_seq_slots,
        device=torch.device("cuda"),
        max_cached_entries=budget_entries,
        max_cached_biases=8,
    )
    gc.collect()
    torch.cuda.synchronize()
    solo_alloc_before = torch.cuda.memory_allocated()
    req_big2 = _mock_request(
        seq_slot=40, bias=tuple((j, 0.25) for j in range(3500)), request_id=502
    )
    _apply_and_check([req_big2], [1], target_cache=solo_cache)
    assert solo_cache._total_entries == 0
    assert len(solo_cache._host_payloads) == 1 and solo_cache._stream_scratch is not None
    allocs_before_release2 = torch.cuda.memory_stats()["allocation.all.allocated"]
    with monkeypatch.context() as mp:
        mp.setattr(torch, "empty", _make_failing_empty(fail_once=False))
        solo_cache.release_slot(40, request_id=502)
    assert torch.cuda.memory_stats()["allocation.all.allocated"] == allocs_before_release2
    assert len(solo_cache._host_payloads) == 0
    assert solo_cache._stream_scratch is None
    assert len(solo_cache._meta_ring) == 0
    gc.collect()
    torch.cuda.synchronize()
    assert torch.cuda.memory_allocated() - solo_alloc_before == 0
    del solo_cache

    # Step 5b: hard GPU memory bound under heavy distinct-bias concurrency (40 concurrent distinct
    # 500-entry biases = 20,000 live entries = 10x max_cached_entries=2000) with small multi-chunk
    # streaming scratch (stream_chunk_entries=256), shared host bias across multiple rows, and
    # chunked metadata ring dispatch (max_meta_rows=4 on 41 rows).
    burst_cache = EmbeddingBiasCache(
        logit_dtype=dtype,
        vocab_size=vocab_size,
        max_seq_slots=64,
        max_meta_rows=4,
        device=torch.device("cuda"),
        max_cached_entries=2000,
        max_cached_biases=8,
        stream_chunk_entries=256,
    )
    burst_reqs = [
        _mock_request(
            seq_slot=i,
            bias=tuple(((i * 97 + j * 3) % vocab_size, 0.125 * ((j % 7) - 3)) for j in range(500)),
            request_id=5500 + i,
        )
        for i in range(40)
    ]
    # Add a 41st request sharing the last (host-backed) bias to verify host deduplication & multi-row streaming.
    burst_reqs.append(
        _mock_request(seq_slot=40, bias=burst_reqs[-1].py_embedding_bias, request_id=5540)
    )
    gc.collect()
    torch.cuda.synchronize()
    burst_alloc_before = torch.cuda.memory_allocated()
    _apply_and_check(burst_reqs, [1] * len(burst_reqs), target_cache=burst_cache)
    torch.cuda.synchronize()
    assert burst_cache._total_entries <= 2000
    assert len(burst_cache._bias_payloads) == 4  # 4 * 500 == 2000 on GPU
    assert len(burst_cache._host_payloads) == 36  # remaining 36 distinct biases deduplicated on CPU
    burst_meta_bytes = EmbeddingBiasCache._META_RING_SLOTS * 5 * 4 * 8
    burst_scratch_bytes = 256 * payload_entry_bytes
    assert (
        torch.cuda.memory_allocated() - burst_alloc_before
        <= 2000 * payload_entry_bytes
        + burst_meta_bytes
        + min_scratch_bytes
        + burst_scratch_bytes
        + 16 * 1024
    )
    # Exercise cross-stream safety of _stream_scratch on a second stream.
    burst_stream = torch.cuda.Stream()
    with torch.cuda.stream(burst_stream):
        _apply_and_check(burst_reqs, [1] * len(burst_reqs), target_cache=burst_cache)
    burst_stream.synchronize()
    for r in burst_reqs:
        burst_cache.release_slot(r.py_seq_slot, request_id=r.py_request_id)
    assert burst_cache._live_entries == 0
    assert len(burst_cache._host_payloads) == 0
    assert burst_cache._stream_scratch is None
    assert burst_cache._total_entries == 2000
    burst_cache._evict_inactive(force_all=True)
    assert burst_cache._total_entries == 0
    assert len(burst_cache._meta_ring) == 0
    gc.collect()
    torch.cuda.synchronize()
    assert torch.cuda.memory_allocated() - burst_alloc_before == 0
    del burst_cache, burst_reqs

    # Step 5c: moving or swapping a host-backed bias between slots in a single batch update must
    # preserve the payload across both update orders (acquire-before-release) and produce
    # identical per-row logits; overflow payloads must stay on CPU even under default CUDA device.
    bias_host_a = tuple((j, 0.25) for j in range(150))
    bias_host_c = tuple((200 + j, -0.5) for j in range(150))
    bias_gpu_b = tuple((500 + j, 1.0) for j in range(20))
    move_results: list[torch.Tensor] = []
    for reverse_order in (False, True):
        move_cache = EmbeddingBiasCache(
            logit_dtype=dtype,
            vocab_size=vocab_size,
            max_seq_slots=8,
            device=torch.device("cuda"),
            max_cached_entries=100,
            max_cached_biases=4,
            stream_chunk_entries=64,
        )
        # Seed slot 0 with host-backed bias A (150 > 100).
        seed_req = _mock_request(seq_slot=0, bias=bias_host_a, request_id=5600)
        move_cache.apply_bias(
            torch.zeros((1, vocab_size), dtype=dtype, device="cuda"),
            [seed_req],
            torch.tensor([1], dtype=torch.int32),
        )
        assert len(move_cache._host_payloads) == 1
        # Move A from slot 0 -> slot 1 while slot 0 switches to B in one batch, in both orders.
        req_slot0_b = _mock_request(seq_slot=0, bias=bias_gpu_b, request_id=5601)
        req_slot1_a = _mock_request(seq_slot=1, bias=bias_host_a, request_id=5602)
        batch_reqs = [req_slot1_a, req_slot0_b] if reverse_order else [req_slot0_b, req_slot1_a]
        move_logits = torch.zeros((2, vocab_size), dtype=dtype, device="cuda")
        move_cache.apply_bias(move_logits, batch_reqs, torch.tensor([1, 1], dtype=torch.int32))
        assert len(move_cache._host_payloads) == 1
        assert (move_cache._stream_scratch or move_cache._min_stream_scratch) is not None
        # Normalize row order to [slot 0 (B), slot 1 (A)] for exact comparison across orders.
        ordered = move_logits[[1, 0]] if reverse_order else move_logits
        move_results.append(ordered)

        # Also swap two host-backed biases (slot 0: A, slot 1: C -> slot 0: C, slot 1: A).
        move_cache.apply_bias(
            torch.zeros((2, vocab_size), dtype=dtype, device="cuda"),
            [
                _mock_request(seq_slot=0, bias=bias_host_a, request_id=5610),
                _mock_request(seq_slot=1, bias=bias_host_c, request_id=5611),
            ],
            torch.tensor([1, 1], dtype=torch.int32),
        )
        swap_reqs = [
            _mock_request(seq_slot=0, bias=bias_host_c, request_id=5612),
            _mock_request(seq_slot=1, bias=bias_host_a, request_id=5613),
        ]
        if reverse_order:
            swap_reqs = list(reversed(swap_reqs))
        swap_logits = torch.zeros((2, vocab_size), dtype=dtype, device="cuda")
        move_cache.apply_bias(swap_logits, swap_reqs, torch.tensor([1, 1], dtype=torch.int32))
        swap_ordered = swap_logits[[1, 0]] if reverse_order else swap_logits
        expected_swap = torch.zeros((2, vocab_size), dtype=dtype, device="cuda")
        for idx, val in bias_host_c:
            expected_swap[0, idx] = torch.tensor(val, dtype=dtype, device="cuda")
        for idx, val in bias_host_a:
            expected_swap[1, idx] = torch.tensor(val, dtype=dtype, device="cuda")
        torch.testing.assert_close(swap_ordered, expected_swap)
        move_cache.release_slot(0)
        move_cache.release_slot(1)
        del move_cache
    assert torch.equal(move_results[0], move_results[1])
    expected_move = torch.zeros((2, vocab_size), dtype=dtype, device="cuda")
    for idx, val in bias_gpu_b:
        expected_move[0, idx] = torch.tensor(val, dtype=dtype, device="cuda")
    for idx, val in bias_host_a:
        expected_move[1, idx] = torch.tensor(val, dtype=dtype, device="cuda")
    torch.testing.assert_close(move_results[0], expected_move)

    # Under a CUDA default-device context, overflow payloads must still be allocated on CPU
    # and GPU memory must stay within the hard cap.
    with torch.device("cuda"):
        cuda_default_cache = EmbeddingBiasCache(
            logit_dtype=dtype,
            vocab_size=vocab_size,
            max_seq_slots=8,
            device=torch.device("cuda"),
            max_cached_entries=100,
            max_cached_biases=4,
            stream_chunk_entries=64,
        )
        gc.collect()
        torch.cuda.synchronize()
        cd_alloc_before = torch.cuda.memory_allocated()
        cd_reqs = [
            _mock_request(seq_slot=0, bias=bias_gpu_b, request_id=5700),
            _mock_request(seq_slot=1, bias=bias_host_a, request_id=5701),
            _mock_request(seq_slot=2, bias=bias_host_c, request_id=5702),
        ]
        cd_logits = torch.zeros((3, vocab_size), dtype=dtype, device="cuda")
        cuda_default_cache.apply_bias(
            cd_logits, cd_reqs, torch.tensor([1, 1, 1], dtype=torch.int32)
        )
        assert len(cuda_default_cache._host_payloads) == 2
        for hp in cuda_default_cache._host_payloads.values():
            assert hp.indices.device.type == "cpu"
            assert hp.values.device.type == "cpu"
        cd_expected = torch.zeros((3, vocab_size), dtype=dtype, device="cuda")
        for r_idx, b in enumerate((bias_gpu_b, bias_host_a, bias_host_c)):
            for idx, val in b:
                cd_expected[r_idx, idx] = torch.tensor(val, dtype=dtype, device="cuda")
        torch.testing.assert_close(cd_logits, cd_expected)
        del cd_logits, cd_expected
        torch.cuda.synchronize()
        cd_ring_bytes = EmbeddingBiasCache._META_RING_SLOTS * 5 * 8 * 8
        cd_scratch_bytes = 64 * payload_entry_bytes
        assert (
            torch.cuda.memory_allocated() - cd_alloc_before
            <= 100 * payload_entry_bytes + cd_ring_bytes + cd_scratch_bytes + 16 * 1024
        )
        for r in cd_reqs:
            cuda_default_cache.release_slot(r.py_seq_slot, request_id=r.py_request_id)
        cuda_default_cache._evict_inactive(force_all=True)
        del cuda_default_cache

    # Step 6: steady-occupancy turnover at AND above the entry budget (20 x 100 = 2000 == budget
    # and 20 x 105 = 2100 > budget) stays strictly within _max_cached_entries, allocates at most
    # the single incoming payload per replacement without copying surviving biases, and preserves
    # exact logits on every step.
    for entry_len in (100, 105):
        boundary_cache = EmbeddingBiasCache(
            logit_dtype=dtype,
            vocab_size=vocab_size,
            max_seq_slots=max_seq_slots,
            device=torch.device("cuda"),
            max_cached_entries=2000,
            max_cached_biases=8,
        )
        live_reqs = [
            _mock_request(
                seq_slot=i,
                bias=tuple(((i * 41 + j * 7) % vocab_size, 0.25) for j in range(entry_len)),
                request_id=600 + i,
            )
            for i in range(20)
        ]
        _apply_and_check(live_reqs, [1] * 20, target_cache=boundary_cache)
        assert boundary_cache._total_entries <= 2000

        payload_empty_elems = 0

        def _counting_empty(*args, **kwargs):
            nonlocal payload_empty_elems
            dev = kwargs.get("device")
            out = real_empty(*args, **kwargs)
            if dev is not None and torch.device(dev).type == "cuda":
                payload_empty_elems += out.numel()
            return out

        base_logits = torch.testing.make_tensor((20, vocab_size), dtype=dtype, device="cuda")
        steps_20 = torch.ones(20, dtype=torch.int32)
        for step_idx in range(8):
            slot = step_idx
            old_req = live_reqs[slot]
            new_req = _mock_request(
                seq_slot=slot,
                bias=tuple(
                    (((100 + step_idx) * 41 + j * 7) % vocab_size, 0.5) for j in range(entry_len)
                ),
                request_id=700 + step_idx,
            )
            live_reqs[slot] = new_req
            logits_step = base_logits.clone()
            expected_step = logits_step.clone()
            for r_idx, r in enumerate(live_reqs):
                for idx, val in r.py_embedding_bias:
                    expected_step[r_idx, idx] += torch.tensor(val, dtype=dtype, device="cuda")
            with monkeypatch.context() as mp:
                mp.setattr(torch, "empty", _counting_empty)
                boundary_cache.release_slot(old_req.py_seq_slot, request_id=old_req.py_request_id)
                boundary_cache.apply_bias(logits_step, live_reqs, steps_20)
            assert boundary_cache._total_entries <= 2000
            torch.testing.assert_close(logits_step, expected_step)
            del logits_step, expected_step
        # At most the 1 incoming bias (indices + values = 2 * entry_len) is allocated per step
        # (reusing storage or host streaming may allocate less); rebuilding all 20 biases would
        # allocate 20x as much.
        assert payload_empty_elems <= 8 * 2 * entry_len
        for req in live_reqs:
            boundary_cache.release_slot(req.py_seq_slot, request_id=req.py_request_id)
        del boundary_cache, base_logits, live_reqs

    # Step 7: deterministic cross-stream lifetime safety — allocate the payload on alloc_stream,
    # hold a distinct read_stream on a host-written GPU stream flag (cuStreamWaitValue32, zero
    # wall-clock sleeps and no CUDA host-callback restrictions), enqueue apply_bias behind it,
    # then release and fully execute 16 live poison allocations on alloc_stream BEFORE opening the
    # flag. Without record_stream(read_stream), alloc_stream recycles and overwrites the payload
    # blocks before read_stream ever runs apply_bias, corrupting stream_logits deterministically.
    import threading

    from cuda.bindings import driver

    alloc_stream = torch.cuda.Stream()
    read_stream = torch.cuda.Stream()
    read_done = torch.cuda.Event()
    stream_cache = EmbeddingBiasCache(
        logit_dtype=dtype,
        vocab_size=vocab_size,
        max_seq_slots=max_seq_slots,
        device=torch.device("cuda"),
        max_cached_entries=2020,
        max_cached_biases=4,
    )
    stream_bias: EmbeddingBias = tuple((j, 1.25) for j in range(2000))
    req_stream = _mock_request(seq_slot=0, bias=stream_bias, request_id=900)
    # Keep a 10-entry anchor pinned on slot 7 so releasing req_stream and applying a 12-entry
    # replacement (2010 + 12 > max_cached_entries=2020) immediately evicts req_stream's GPU
    # payload while keeping stream_cache._meta_ring alive across the replacement launch,
    # exercising both payload record_stream and the ring reuse fence.
    req_anchor = _mock_request(
        seq_slot=7, bias=tuple((4080 + j, 0.25) for j in range(10)), request_id=899
    )
    stream_logits = torch.zeros((1, vocab_size), dtype=dtype, device="cuda")
    stream_expected = torch.zeros_like(stream_logits)
    for idx, val in stream_bias:
        stream_expected[0, idx] += torch.tensor(val, dtype=dtype, device="cuda")

    # 7a: pre-warm a 1 MiB small-pool segment and CUDA fill_ kernels on alloc_stream so Step 7c
    # never triggers cudaMalloc or lazy CUDA module loading (which synchronize the device) while
    # read_stream is held on gate_flag == 0, then populate the payloads on alloc_stream until idle.
    with torch.cuda.stream(alloc_stream):
        small_pool_warmup = torch.empty(262_144, dtype=torch.float32, device="cuda")
        torch.empty(1, dtype=torch.int32, device="cuda").fill_(0)
        torch.empty(1, dtype=dtype, device="cuda").fill_(-999.0)
        del small_pool_warmup
        stream_cache.apply_bias(
            torch.zeros((2, vocab_size), dtype=dtype, device="cuda"),
            [req_stream, req_anchor],
            torch.tensor([1, 1], dtype=torch.int32),
        )
    alloc_stream.synchronize()
    ring_ptrs_before = [slot.buf.data_ptr() for slot in stream_cache._meta_ring]
    assert len(ring_ptrs_before) == EmbeddingBiasCache._META_RING_SLOTS

    # 7a2: run an initial read on read_stream so once-per-(payload, stream) recording registers
    # read_stream on the first read, then verify a SECOND gated read on read_stream is still
    # protected when alloc_stream releases, rebinds slot 0 on the same live ring, and poisons.
    with torch.cuda.stream(read_stream):
        stream_cache.apply_bias(
            torch.zeros_like(stream_logits), [req_stream], torch.tensor([1], dtype=torch.int32)
        )
    read_stream.synchronize()

    # 7b: inject cuStreamWaitValue32 right before the Triton kernel launch (AFTER meta_cuda.copy_
    # completes on read_stream) so read_stream is held between copying its metadata into ring slot
    # 0 and reading ring slot 0 in the kernel. That way disabling EITHER payload record_stream OR
    # the ring's cross-stream reuse fence deterministically corrupts stream_logits.
    from tensorrt_llm._torch.pyexecutor.sampler import sampler_features as sf_module

    gate_flag = torch.zeros(1, dtype=torch.int32, pin_memory=True)
    tripped_by_watchdog = False
    orig_apply_sparse = sf_module.apply_sparse_embedding_bias
    gate_armed = {"armed": True, "err": None}

    def _open_gate() -> None:
        gate_flag.numpy()[0] = 1

    def _watchdog_trip() -> None:
        nonlocal tripped_by_watchdog
        tripped_by_watchdog = True
        _open_gate()

    def _gated_apply_sparse(*args, **kwargs):
        if gate_armed["armed"]:
            gate_armed["armed"] = False
            (wait_err,) = driver.cuStreamWaitValue32(
                driver.CUstream(read_stream.cuda_stream),
                driver.CUdeviceptr(gate_flag.data_ptr()),
                1,
                driver.CUstreamWaitValue_flags.CU_STREAM_WAIT_VALUE_GEQ,
            )
            gate_armed["err"] = wait_err
            if wait_err == driver.CUresult.CUDA_ERROR_NOT_SUPPORTED:
                return
            assert wait_err == driver.CUresult.CUDA_SUCCESS, wait_err
        return orig_apply_sparse(*args, **kwargs)

    watchdog = threading.Timer(30.0, _watchdog_trip)
    watchdog.start()
    poison_bufs = []
    try:
        # Order side-stream reads after default-stream logits initialization.
        read_stream.wait_stream(torch.cuda.current_stream())
        with monkeypatch.context() as mp:
            mp.setattr(sf_module, "apply_sparse_embedding_bias", _gated_apply_sparse)
            with torch.cuda.stream(read_stream):
                stream_cache.apply_bias(
                    stream_logits, [req_stream], torch.tensor([1], dtype=torch.int32)
                )
                read_done.record(read_stream)
        if gate_armed["err"] == driver.CUresult.CUDA_ERROR_NOT_SUPPORTED:
            pytest.skip("this device cannot hold a stream on a host flag")
        assert gate_armed["err"] == driver.CUresult.CUDA_SUCCESS
        assert not read_done.query(), "read_stream completed while host flag was 0"

        # 7c: while read_stream is held on gate_flag == 0, release req_stream and rebind slot 0
        # to a 12-entry req_rebind on alloc_stream (2010 + 12 > 2020 immediately evicts
        # req_stream's 2000-entry GPU payload while req_anchor keeps _meta_ring alive), then run
        # 16 live poison allocations on alloc_stream.
        rebind_bias: EmbeddingBias = tuple(
            (2050 + j, 5.0 if j % 2 == 0 else -3.0) for j in range(12)
        )
        req_rebind = _mock_request(seq_slot=0, bias=rebind_bias, request_id=901)
        rebind_logits = torch.zeros((1, vocab_size), dtype=dtype, device="cuda")
        rebind_expected = torch.zeros_like(rebind_logits)
        for idx, val in rebind_bias:
            rebind_expected[0, idx] = torch.tensor(val, dtype=dtype, device="cuda")
        alloc_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(alloc_stream):
            stream_cache.release_slot(req_stream.py_seq_slot, request_id=req_stream.py_request_id)
            assert [slot.buf.data_ptr() for slot in stream_cache._meta_ring] == ring_ptrs_before
            stream_cache.apply_bias(
                rebind_logits, [req_rebind], torch.tensor([1], dtype=torch.int32)
            )
            assert stream_bias not in stream_cache._bias_to_id  # req_stream evicted before poison
            assert len(stream_cache._bias_payloads) == 2  # req_anchor + req_rebind retained
            for _ in range(16):
                poison_idx = torch.empty(2000, dtype=torch.int32, device="cuda")
                poison_val = torch.empty(2000, dtype=torch.float32, device="cuda")
                poison_idx.fill_(0)
                poison_val.fill_(-999.0)
                poison_bufs.append((poison_idx, poison_val))
        alloc_stream.synchronize()
        assert not read_done.query(), "read_stream completed before host flag opened"
    finally:
        _open_gate()
        watchdog.cancel()
        watchdog.join()
        read_stream.synchronize()
        alloc_stream.synchronize()
        del poison_bufs

    assert not tripped_by_watchdog, "watchdog opened gate before test released read_stream"
    torch.testing.assert_close(stream_logits, stream_expected)
    torch.testing.assert_close(rebind_logits, rebind_expected)
    assert [slot.buf.data_ptr() for slot in stream_cache._meta_ring] == ring_ptrs_before
    # Release anchor (req_rebind keeps _meta_ring alive) so sat_req_0 + sat_req_1 + req_rebind fit on GPU.
    stream_cache.release_slot(req_anchor.py_seq_slot, request_id=req_anchor.py_request_id)

    # 7d: saturated-ring wait_event ordering with genuinely UNFINISHED readers on BOTH ring slots
    # (no fake .query() patching and no pre-sync): hold read_stream (slot 0) and alloc_stream
    # (slot 1) behind separate host-written cuStreamWaitValue32 flags right after meta_cuda.copy_,
    # then enqueue third_stream so it must wait_event(slot0.done_event) with zero CUDA allocations.
    # Disabling only current_stream.wait_event in the saturated branch corrupts sat_logits_0!
    third_stream = torch.cuda.Stream()
    sat_req_0 = _mock_request(seq_slot=2, bias=stream_bias, request_id=910)
    sat_req_1 = _mock_request(seq_slot=3, bias=((2060, 7.0), (2061, -2.0)), request_id=911)
    # Pre-upload sat_req_0 and sat_req_1 payloads so saturated-ring dispatch does zero allocations.
    with torch.cuda.stream(alloc_stream):
        stream_cache.apply_bias(
            torch.zeros((2, vocab_size), dtype=dtype, device="cuda"),
            [sat_req_0, sat_req_1],
            torch.tensor([1, 1], dtype=torch.int32),
        )
    alloc_stream.synchronize()

    sat_logits_0 = torch.zeros((1, vocab_size), dtype=dtype, device="cuda")
    sat_logits_1 = torch.zeros((1, vocab_size), dtype=dtype, device="cuda")
    sat_expected_1 = torch.zeros_like(sat_logits_1)
    sat_expected_1[0, 2060] = torch.tensor(7.0, dtype=dtype, device="cuda")
    sat_expected_1[0, 2061] = torch.tensor(-2.0, dtype=dtype, device="cuda")
    busy_logits = torch.zeros((1, vocab_size), dtype=dtype, device="cuda")

    sat_flag_0 = torch.zeros(1, dtype=torch.int32, pin_memory=True)
    sat_flag_1 = torch.zeros(1, dtype=torch.int32, pin_memory=True)
    sat_done_0 = torch.cuda.Event()
    sat_done_1 = torch.cuda.Event()
    sat_entered_2 = torch.cuda.Event()
    sat_done_2 = torch.cuda.Event()
    probe_stream = torch.cuda.Stream()
    probe_buf = torch.zeros(1024, dtype=torch.float32, device="cuda")
    probe_stream.wait_stream(torch.cuda.current_stream())
    sat_tripped = False

    def _open_sat_gates() -> None:
        sat_flag_0.numpy()[0] = 1
        sat_flag_1.numpy()[0] = 1

    def _sat_watchdog_trip() -> None:
        nonlocal sat_tripped
        sat_tripped = True
        _open_sat_gates()

    def _make_single_shot_gate(target_stream: torch.cuda.Stream, flag: torch.Tensor):
        armed = {"yes": True}

        def _hook(*args, **kwargs):
            if armed["yes"]:
                armed["yes"] = False
                (w_err,) = driver.cuStreamWaitValue32(
                    driver.CUstream(target_stream.cuda_stream),
                    driver.CUdeviceptr(flag.data_ptr()),
                    1,
                    driver.CUstreamWaitValue_flags.CU_STREAM_WAIT_VALUE_GEQ,
                )
                assert w_err == driver.CUresult.CUDA_SUCCESS, w_err
            return orig_apply_sparse(*args, **kwargs)

        return _hook

    sat_watchdog = threading.Timer(30.0, _sat_watchdog_trip)
    sat_watchdog.start()
    try:
        # Order side-stream reads after default-stream logits initialization.
        init_stream = torch.cuda.current_stream()
        read_stream.wait_stream(init_stream)
        alloc_stream.wait_stream(init_stream)
        third_stream.wait_stream(init_stream)

        # Saturate ring slot 0 on read_stream (parked after meta_cuda.copy_, before kernel).
        with monkeypatch.context() as mp:
            mp.setattr(
                sf_module,
                "apply_sparse_embedding_bias",
                _make_single_shot_gate(read_stream, sat_flag_0),
            )
            with torch.cuda.stream(read_stream):
                stream_cache.apply_bias(
                    sat_logits_0, [sat_req_0], torch.tensor([1], dtype=torch.int32)
                )
                sat_done_0.record(read_stream)
        assert not sat_done_0.query()

        # Saturate ring slot 1 on alloc_stream (parked after meta_cuda.copy_, before kernel).
        with monkeypatch.context() as mp:
            mp.setattr(
                sf_module,
                "apply_sparse_embedding_bias",
                _make_single_shot_gate(alloc_stream, sat_flag_1),
            )
            with torch.cuda.stream(alloc_stream):
                stream_cache.apply_bias(
                    sat_logits_1, [sat_req_1], torch.tensor([1], dtype=torch.int32)
                )
                sat_done_1.record(alloc_stream)
        assert not sat_done_1.query()
        assert not stream_cache._meta_ring[0].done_event.query()
        assert not stream_cache._meta_ring[1].done_event.query()

        # Both ring slots are genuinely unfinished on GPU: enqueue third_stream without syncing
        # either reader; it must reuse slot 0 via wait_event with ZERO CUDA allocations.
        rows_1 = torch.tensor([1], dtype=torch.int32)
        slot0_done_event = stream_cache._meta_ring[0].done_event
        sat_waits: list[tuple[int, torch.cuda.Event]] = []
        orig_stream_wait_event = torch.cuda.Stream.wait_event

        def _record_sat_wait(self_stream, event):
            sat_waits.append((self_stream.cuda_stream, event))
            return orig_stream_wait_event(self_stream, event)

        allocs_before_busy = torch.cuda.memory_stats()["allocation.all.allocated"]
        with monkeypatch.context() as mp:
            mp.setattr(torch.cuda.Stream, "wait_event", _record_sat_wait)
            with torch.cuda.stream(third_stream):
                sat_entered_2.record(third_stream)
                stream_cache.apply_bias(busy_logits, [req_rebind], rows_1)
                sat_done_2.record(third_stream)
        assert torch.cuda.memory_stats()["allocation.all.allocated"] == allocs_before_busy
        # Directly verify third_stream issued wait_event on slot 0's done_event (independent of
        # GPU scheduling), and confirm third_stream stays blocked behind slot 0's reader.
        assert (third_stream.cuda_stream, slot0_done_event) in sat_waits, (
            "third_stream did not wait on ring slot 0's done_event before reusing it"
        )
        sat_entered_2.synchronize()
        with torch.cuda.stream(probe_stream):
            for _ in range(16):
                probe_buf.add_(1.0)
        probe_stream.synchronize()
        assert not sat_done_2.query()
        assert not sat_done_0.query()
        assert not sat_done_1.query()
    finally:
        _open_sat_gates()
        sat_watchdog.cancel()
        sat_watchdog.join()
        read_stream.synchronize()
        alloc_stream.synchronize()
        third_stream.synchronize()

    assert not sat_tripped, "watchdog opened saturated-ring gates before test released readers"
    torch.testing.assert_close(sat_logits_0, stream_expected)
    torch.testing.assert_close(sat_logits_1, sat_expected_1)
    torch.testing.assert_close(busy_logits, rebind_expected)
    # Release sat_req_0 (2000 entries) so Step 7e's 64-entry upload_bias fits on GPU.
    stream_cache.release_slot(sat_req_0.py_seq_slot, request_id=sat_req_0.py_request_id)

    # 7e: cross-stream upload-to-first-read ordering: prime alloc_stream's caching pool with
    # poisoned buffers so the gated non-blocking H2D copies overwrite recognizable garbage
    # (-777.0 on token 0) only after the gate opens. Enqueue the uploading apply_bias on gated
    # alloc_stream and immediately enqueue a second request sharing the same bias on read_stream
    # without synchronizing alloc_stream; directly verify read_stream issues wait_event on the
    # payload's upload_event (schedule-independent dependency check), confirm upload_read_done
    # stays pending while the upload gate is closed, and verify same-stream reads need no wait.
    upload_bias: EmbeddingBias = tuple((2100 + i, 2.5 if i % 2 == 0 else -1.5) for i in range(64))
    req_upload_a = _mock_request(seq_slot=4, bias=upload_bias, request_id=920)
    req_upload_b = _mock_request(seq_slot=5, bias=upload_bias, request_id=921)
    alloc_upload_logits = torch.zeros((1, vocab_size), dtype=dtype, device="cuda")
    upload_logits = torch.zeros((1, vocab_size), dtype=dtype, device="cuda")
    upload_expected = torch.zeros_like(upload_logits)
    for idx, val in upload_bias:
        upload_expected[0, idx] = torch.tensor(val, dtype=dtype, device="cuda")
    with torch.cuda.stream(alloc_stream):
        poison_upload_idx = torch.zeros(len(upload_bias), dtype=torch.int32, device="cuda")
        poison_upload_val = torch.full(
            (len(upload_bias),), -777.0, dtype=torch.float32, device="cuda"
        )
    alloc_stream.synchronize()
    del poison_upload_idx, poison_upload_val
    upload_flag = torch.zeros(1, dtype=torch.int32, pin_memory=True)
    upload_read_entered = torch.cuda.Event()
    upload_read_done = torch.cuda.Event()
    upload_tripped = False

    def _open_upload_gate() -> None:
        upload_flag.numpy()[0] = 1

    def _upload_watchdog_trip() -> None:
        nonlocal upload_tripped
        upload_tripped = True
        _open_upload_gate()

    upload_watchdog = threading.Timer(30.0, _upload_watchdog_trip)
    upload_watchdog.start()
    try:
        init_stream_e = torch.cuda.current_stream()
        alloc_stream.wait_stream(init_stream_e)
        read_stream.wait_stream(init_stream_e)
        with torch.cuda.stream(alloc_stream):
            (uw_err,) = driver.cuStreamWaitValue32(
                driver.CUstream(alloc_stream.cuda_stream),
                driver.CUdeviceptr(upload_flag.data_ptr()),
                1,
                driver.CUstreamWaitValue_flags.CU_STREAM_WAIT_VALUE_GEQ,
            )
            assert uw_err == driver.CUresult.CUDA_SUCCESS, uw_err
            stream_cache.apply_bias(
                alloc_upload_logits, [req_upload_a], torch.tensor([1], dtype=torch.int32)
            )
        expected_upload_event = stream_cache._bias_payloads[
            stream_cache._slot_to_request[4][1]
        ].upload_event
        upload_waits: list[tuple[int, torch.cuda.Event]] = []
        orig_upload_wait_event = torch.cuda.Stream.wait_event

        def _record_upload_wait(self_stream, event):
            upload_waits.append((self_stream.cuda_stream, event))
            return orig_upload_wait_event(self_stream, event)

        with monkeypatch.context() as mp:
            mp.setattr(torch.cuda.Stream, "wait_event", _record_upload_wait)
            with torch.cuda.stream(read_stream):
                upload_read_entered.record(read_stream)
                stream_cache.apply_bias(
                    upload_logits, [req_upload_b], torch.tensor([1], dtype=torch.int32)
                )
                upload_read_done.record(read_stream)
        assert (read_stream.cuda_stream, expected_upload_event) in upload_waits, (
            "read_stream did not wait on payload.upload_event before reading on a foreign stream"
        )
        upload_read_entered.synchronize()
        with torch.cuda.stream(probe_stream):
            for _ in range(16):
                probe_buf.add_(1.0)
        probe_stream.synchronize()
        assert not upload_read_done.query(), (
            "read_stream finished before upload_event completed on alloc_stream"
        )
    finally:
        _open_upload_gate()
        upload_watchdog.cancel()
        upload_watchdog.join()
        alloc_stream.synchronize()
        read_stream.synchronize()

    assert not upload_tripped, "watchdog opened upload gate before test released alloc_stream"
    torch.testing.assert_close(alloc_upload_logits, upload_expected)
    torch.testing.assert_close(upload_logits, upload_expected)

    # Confirm same-stream read on alloc_stream issues no wait on upload_event.
    same_bias: EmbeddingBias = ((2200, 3.25),)
    req_same_a = _mock_request(seq_slot=4, bias=same_bias, request_id=922)
    req_same_b = _mock_request(seq_slot=5, bias=same_bias, request_id=923)
    same_logits_a = torch.zeros((1, vocab_size), dtype=dtype, device="cuda")
    same_logits_b = torch.zeros((1, vocab_size), dtype=dtype, device="cuda")
    same_waits: list[tuple[int, torch.cuda.Event]] = []
    orig_same_wait = torch.cuda.Stream.wait_event

    def _record_same_wait(self_stream, event):
        same_waits.append((self_stream.cuda_stream, event))
        return orig_same_wait(self_stream, event)

    alloc_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(alloc_stream):
        stream_cache.apply_bias(same_logits_a, [req_same_a], torch.tensor([1], dtype=torch.int32))
        same_upload_event = stream_cache._bias_payloads[
            stream_cache._slot_to_request[4][1]
        ].upload_event
        with monkeypatch.context() as mp:
            mp.setattr(torch.cuda.Stream, "wait_event", _record_same_wait)
            stream_cache.apply_bias(
                same_logits_b, [req_same_b], torch.tensor([1], dtype=torch.int32)
            )
    alloc_stream.synchronize()
    assert (alloc_stream.cuda_stream, same_upload_event) not in same_waits
    assert float(same_logits_b[0, 2200]) == pytest.approx(3.25)

    # 7f: fresh metadata ring allocated on gated alloc_stream while a foreign stream (read_stream)
    # uploads and applies its own distinct payload first (so payload.upload_event is on read_stream
    # itself and provides no wait on alloc_stream). Verify read_stream waits on ring slot's
    # alloc_event before writing metadata, stays blocked while alloc_stream's prior write on the
    # recycled caching-allocator block is gated, and writes exact logits once the gate opens.
    fresh_ring_cache = EmbeddingBiasCache(
        logit_dtype=dtype,
        vocab_size=vocab_size,
        max_seq_slots=max_seq_slots,
        device=torch.device("cuda"),
    )
    ring_slot_elems = 5 * max_seq_slots
    ring_gate_flag = torch.zeros(1, dtype=torch.int32, pin_memory=True)
    ring_read_entered = torch.cuda.Event()
    ring_read_done = torch.cuda.Event()
    ring_tripped = False

    def _open_ring_gate() -> None:
        ring_gate_flag.numpy()[0] = 1

    def _ring_watchdog_trip() -> None:
        nonlocal ring_tripped
        ring_tripped = True
        _open_ring_gate()

    ring_b_bias: EmbeddingBias = tuple((2400 + i, 1.75) for i in range(32))
    req_ring_a = _mock_request(seq_slot=0, bias=((2300, 0.5),), request_id=930)
    req_ring_b = _mock_request(seq_slot=1, bias=ring_b_bias, request_id=931)
    ring_a_logits = torch.zeros((1, vocab_size), dtype=dtype, device="cuda")
    ring_b_logits = torch.zeros((1, vocab_size), dtype=dtype, device="cuda")
    ring_b_expected = torch.zeros_like(ring_b_logits)
    for idx, val in ring_b_bias:
        ring_b_expected[0, idx] = torch.tensor(val, dtype=dtype, device="cuda")

    ring_watchdog = threading.Timer(30.0, _ring_watchdog_trip)
    ring_watchdog.start()
    try:
        init_stream_f = torch.cuda.current_stream()
        alloc_stream.wait_stream(init_stream_f)
        read_stream.wait_stream(init_stream_f)
        with torch.cuda.stream(alloc_stream):
            (rw_err,) = driver.cuStreamWaitValue32(
                driver.CUstream(alloc_stream.cuda_stream),
                driver.CUdeviceptr(ring_gate_flag.data_ptr()),
                1,
                driver.CUstreamWaitValue_flags.CU_STREAM_WAIT_VALUE_GEQ,
            )
            assert rw_err == driver.CUresult.CUDA_SUCCESS, rw_err
            # Enqueue a gated write on a recycled block matching ring slot size, free it into
            # alloc_stream's pool, then trigger _allocate_meta_ring (leaving ring slot 1 unused).
            recycled_0 = torch.empty(ring_slot_elems, dtype=torch.int64, device="cuda")
            recycled_1 = torch.empty(ring_slot_elems, dtype=torch.int64, device="cuda")
            recycled_0.fill_(-1)
            recycled_1.fill_(-1)
            del recycled_0, recycled_1
            fresh_ring_cache.apply_bias(
                ring_a_logits, [req_ring_a], torch.tensor([1], dtype=torch.int32)
            )
        expected_ring_alloc_event = fresh_ring_cache._meta_ring[1].alloc_event
        assert fresh_ring_cache._meta_ring[1].last_stream_id is None
        ring_alloc_waits: list[tuple[int, torch.cuda.Event]] = []
        orig_ring_wait = torch.cuda.Stream.wait_event

        def _record_ring_wait(self_stream, event):
            ring_alloc_waits.append((self_stream.cuda_stream, event))
            return orig_ring_wait(self_stream, event)

        with monkeypatch.context() as mp:
            mp.setattr(torch.cuda.Stream, "wait_event", _record_ring_wait)
            with torch.cuda.stream(read_stream):
                ring_read_entered.record(read_stream)
                fresh_ring_cache.apply_bias(
                    ring_b_logits, [req_ring_b], torch.tensor([1], dtype=torch.int32)
                )
                ring_read_done.record(read_stream)
        assert (read_stream.cuda_stream, expected_ring_alloc_event) in ring_alloc_waits, (
            "read_stream did not wait on ring slot's alloc_event before first foreign-stream write"
        )
        ring_read_entered.synchronize()
        with torch.cuda.stream(probe_stream):
            for _ in range(16):
                probe_buf.add_(1.0)
        probe_stream.synchronize()
        assert not ring_read_done.query(), (
            "read_stream finished before ring alloc_event completed on alloc_stream"
        )
    finally:
        _open_ring_gate()
        ring_watchdog.cancel()
        ring_watchdog.join()
        alloc_stream.synchronize()
        read_stream.synchronize()

    assert not ring_tripped, "watchdog opened ring alloc gate before test released alloc_stream"
    torch.testing.assert_close(ring_b_logits, ring_b_expected)

    del (
        fresh_ring_cache,
        ring_a_logits,
        ring_b_logits,
        ring_b_expected,
        stream_cache,
        stream_logits,
        stream_expected,
        rebind_logits,
        rebind_expected,
        busy_logits,
        sat_logits_0,
        sat_logits_1,
        sat_expected_1,
        alloc_upload_logits,
        upload_logits,
        upload_expected,
        same_logits_a,
        same_logits_b,
        probe_buf,
    )


def test_embedding_bias_precision_duplicates_and_format_binding(
    monkeypatch: pytest.MonkeyPatch,
):
    """Verify duplicate-token and boolean-index rejection, bind_logits_format single late-binding,
    end-to-end admission + sampling per-request isolation (dtype overflow, unknown-width OOB, and
    recoverable payload OOM alongside active peers), zero-alloc steady-state apply_bias, and
    FP16/BF16/FP64 precision and overflow boundaries."""
    import datetime
    from contextlib import nullcontext
    from types import SimpleNamespace
    from unittest.mock import Mock

    import numpy as np

    import tensorrt_llm._torch.pyexecutor.py_executor as executor_module
    from tensorrt_llm._torch.modules.embedding import LMHead
    from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
    from tensorrt_llm._torch.pyexecutor.resource_manager import ResourceManagerType
    from tensorrt_llm.mapping import Mapping

    def _mock_req(req_id: int, seq_slot: int, bias: EmbeddingBias | None):
        return SimpleNamespace(
            py_request_id=req_id,
            py_seq_slot=seq_slot,
            py_embedding_bias=bias,
        )

    # 1. Duplicate token IDs (within one tile and spanning two Triton tiles >256 entries) and
    # boolean token indices (Python bool, scalar torch.bool tensor, NumPy bool_) are rejected.
    dup_cache = EmbeddingBiasCache(
        logit_dtype=torch.float32,
        vocab_size=512,
        max_seq_slots=4,
        device=torch.device("cuda"),
    )
    dup_same_tile = ((5, 1.0), (5, 2.0))
    dup_two_tiles = ((10, 1.0),) + tuple((100 + i, 0.25) for i in range(300)) + ((10, 2.0),)
    for rid, bad_bias, match in (
        (1, dup_same_tile, "Duplicate embedding bias token index: 5"),
        (2, dup_two_tiles, "Duplicate embedding bias token index: 10"),
        (3, ((True, 1.0),), "not bool"),
        (4, ((torch.tensor(True), 1.0),), "not bool"),
        (5, ((torch.tensor(False), 1.0),), "not bool"),
        (6, ((np.bool_(True), 1.0),), "not bool"),
    ):
        with pytest.raises(ValueError, match=match):
            dup_cache.apply_bias(
                torch.zeros((1, 512), dtype=torch.float32, device="cuda"),
                [_mock_req(rid, 0, bad_bias)],
                torch.tensor([1], dtype=torch.int32),
            )
    assert len(dup_cache._bias_payloads) == 0

    # 2. Single late-binding helper bind_logits_format binds once and rejects conflicting rebinds.
    late_cache = EmbeddingBiasCache(
        logit_dtype=None,
        vocab_size=None,
        max_seq_slots=4,
        device=torch.device("cuda"),
    )
    late_cache.bind_logits_format(logit_dtype=torch.float32, vocab_size=16)
    late_cache.bind_logits_format(logit_dtype=torch.float32, vocab_size=16)
    with pytest.raises(ValueError, match="Expected logits with dtype"):
        late_cache.bind_logits_format(logit_dtype=torch.float16)
    with pytest.raises(ValueError, match="Expected logits with shape"):
        late_cache.bind_logits_format(vocab_size=32)

    # Steady-state warm apply_bias within max_meta_rows performs zero CUDA device allocations.
    rows_1 = torch.tensor([1], dtype=torch.int32)
    warm_req = _mock_req(10, 0, ((3, 4.0), (7, -1.5)))
    logits_v = torch.zeros((1, 16), dtype=torch.float32, device="cuda")
    late_cache.apply_bias(logits_v, [warm_req], rows_1)
    assert float(logits_v[0, 3]) == 4.0
    assert float(logits_v[0, 7]) == -1.5
    logits_warm = torch.zeros((1, 16), dtype=torch.float32, device="cuda")
    allocs_before = torch.cuda.memory_stats()["allocation.all.allocated"]
    late_cache.apply_bias(logits_warm, [warm_req], rows_1)
    assert torch.cuda.memory_stats()["allocation.all.allocated"] == allocs_before
    assert float(logits_warm[0, 3]) == 4.0

    # 3. End-to-end admission + sampling per-request isolation on a real PyExecutor + TorchSampler:
    # (A) finite bias overflowing FP32 logits (1e100) alongside a healthy peer (+ overlap replay),
    # (B) unknown-width (_num_embeddings=None) out-of-range bias alongside a healthy peer,
    # (C) metadata ring preserved after evicting the last inactive payload on OOM retry (zero-alloc
    #     warm reuse), and cleared on final OOM failure when empty (both strict and batched modes),
    # (D) TP=2 replicated workers with a KV-moving connector (accepting AND declining) where raw
    #     logits differ (EOS on rank 0 vs nonterminal on rank 1): update_requests skips rejected
    #     requests so both ranks fire request_finished exactly once with zero extra collectives,
    # (E) standard AND attention-DP KV-moving connectors with a terminal row (max_new_tokens=1 and
    #     EOS logits): single-owner rejection delivers the error via _handle_responses while the
    #     save retains page ownership without tripping _kv_connector_failed (and genuine failed
    #     DMA via _handle_errors still trips the crash guard), and
    # (F) overlap _retire_inflight_batch_for_control suppressing early first tokens for rejected
    #     streaming requests even on terminal-row logits.
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
    from tensorrt_llm._torch.pyexecutor.py_executor import BatchState

    def _build_real_executor(
        *,
        vocab_size: int | None,
        rank: int = 0,
        tp_rank: int = 0,
        tp_size: int = 1,
        world_size: int = 1,
        enable_attention_dp: bool = False,
        enable_early_first_token_response: bool = False,
        disable_overlap_scheduler: bool = True,
        tp_allgather_fn=None,
        tp_gather_fn=None,
        kv_manager=None,
        kv_connector_manager=None,
        free_resources_fn=None,
    ):
        sampler = TorchSampler(
            TorchSampler.Args(
                max_seq_len=32,
                max_draft_len=0,
                max_beam_width=1,
                max_num_sequences=8,
                max_total_draft_tokens=0,
                disable_overlap_scheduler=disable_overlap_scheduler,
            )
        )
        if kv_manager is None:
            kv_manager = SimpleNamespace(
                is_estimating_kv_cache=False,
                event_buffer_max_size=0,
                enable_block_reuse=False,
                tokens_per_block=128,
                get_kv_cache_stats=lambda: SimpleNamespace(max_num_blocks=0),
                get_max_resource_count=lambda: 0,
                try_complete_preemption=lambda _req: True,
            )
        resource_manager = SimpleNamespace(
            resource_managers={ResourceManagerType.KV_CACHE_MANAGER: kv_manager},
            get_request_kv_block_budgets=lambda _req: [],
            get_resource_manager=lambda _rtype: None,
            free_resources=free_resources_fn or Mock(),
            update_resources=Mock(),
        )
        scheduler = SimpleNamespace(
            context_chunk_unit_size=None,
            can_schedule=lambda *_a, **_kw: True,
        )
        dist = SimpleNamespace(
            rank=rank,
            tp_rank=tp_rank,
            tp_size=tp_size,
            pp_rank=0,
            pp_size=1,
            cp_rank=0,
            cp_size=1,
            cp_config={},
            world_size=world_size,
            has_pp=False,
            is_first_pp_rank=True,
            is_last_pp_rank=True,
            is_second_last_pp_rank=False,
            mapping=Mapping(world_size=world_size, rank=rank, tp_size=tp_size, pp_size=1),
            barrier=Mock(),
            tp_allgather=tp_allgather_fn or (lambda obj, **_kw: [obj]),
            tp_gather=tp_gather_fn or (lambda obj, **_kw: [obj] if rank == 0 else None),
            allgather=lambda obj, **_kw: [obj],
        )
        if vocab_size is None:
            model = None
        else:
            model = torch.nn.Module()
            model.lm_head = LMHead(num_embeddings=vocab_size, embedding_dim=16, dtype=torch.float32)
        model_engine = SimpleNamespace(
            enable_attention_dp=enable_attention_dp,
            spec_config=None,
            is_spec_decode=False,
            enable_in_graph_sampling=False,
            enable_overlap_headroom=False,
            mm_encoder_item_scheduling_enabled=False,
            spec_decode_fast_paths=False,
            uses_torch_compile=False,
            cuda_graph_runner=SimpleNamespace(enabled=False, padding_enabled=False),
            model=model,
            attn_metadata=None,
            kv_cache_dtype_byte_size=2,
            max_num_tokens=32,
            encoder_max_num_tokens=None,
            llm_args=SimpleNamespace(
                max_stats_len=1,
                max_num_tokens=32,
                print_iter_log=False,
                enable_iter_perf_stats=False,
                enable_iter_req_stats=False,
                iter_perf_stats_interval=1,
                stream_interval=1,
                return_perf_metrics=False,
                attention_dp_config=None,
                kv_connector_config=None,
                batch_wait_timeout_ms=0,
                batch_wait_timeout_iters=0,
                batch_wait_max_tokens_ratio=0,
                enable_client_io_during_gpu_wait=False,
                enable_early_first_token_response=enable_early_first_token_response,
            ),
            get_max_num_sequences=lambda: 8,
            warmup=lambda _resources: None,
            warmup_scope=nullcontext,
            register_beam_histories_callable=Mock(),
            release_request=Mock(),
            wait_for_input_copy=Mock(),
        )
        with monkeypatch.context() as mp:
            mp.setattr(executor_module, "distributed_warmup_guard", lambda *_: nullcontext())
            mp.setattr(executor_module, "ExecutorRequestQueue", Mock())
            mp.setattr(executor_module, "mpi_disabled", lambda: True)
            mp.setattr(PyExecutor, "_set_global_steady_clock_offset", lambda _self: None)
            mp.setattr(PyExecutor, "_emit_initial_stats", lambda _self: None)
            mp.setattr(PyExecutor, "start_worker", lambda _self: None)
            mp.setenv("TRTLLM_GPU_KEEPALIVE", "0")
            ex = PyExecutor(
                resource_manager,
                scheduler,
                model_engine,
                sampler,
                dist,
                max_num_sequences=8,
                disable_overlap_scheduler=disable_overlap_scheduler,
                kv_connector_manager=kv_connector_manager,
            )
        ex._configure_csa2_remote_tail = Mock()
        ex._validate_token_id_range = Mock()
        return ex

    def _make_llm_req(
        req_id: int,
        seq_slot: int,
        bias: EmbeddingBias | None,
        *,
        max_new_tokens: int = 4,
        end_id: int | None = None,
        is_streaming: bool = False,
    ) -> LlmRequest:
        return LlmRequest(
            request_id=req_id,
            max_new_tokens=max_new_tokens,
            input_tokens=[1, 2],
            sampling_config=SamplingConfig(SamplingParams()._get_sampling_config()),
            seq_slot=seq_slot,
            is_streaming=is_streaming,
            end_id=end_id,
            embedding_bias=bias,
        )

    def _sample_step(
        ex: PyExecutor,
        ctx_reqs: list[LlmRequest],
        gen_reqs: list[LlmRequest],
        *,
        default_peak_token: int = 1,
    ):
        sched = ScheduledRequests()
        sched.context_requests_last_chunk = list(ctx_reqs)
        sched.generation_requests = list(gen_reqs)
        ex.sampler.setup_sampler_step(sched)
        total_rows = len(ctx_reqs) + len(gen_reqs)
        logits = torch.zeros((total_rows, 16), dtype=torch.float32, device="cuda")
        logits[:, default_peak_token] = 5.0
        state = ex._sample_async(sched, {"logits": logits})
        assert state is not None and state.sampler_event is not None
        state.sampler_event.synchronize()
        ex._update_requests(state, ex.resource_manager)
        ex._send_kv_async(sched.all_requests())
        ex._handle_responses(emit_first_iter=False)
        return state

    # (A) Finite 1e100 passes admission and overflows FP32 during sampling: isolated to req 102
    # (which receives NO sampled token) while healthy biased peer req 101 samples token 5 cleanly.
    ex_iso = _build_real_executor(vocab_size=16)
    peer_ok = _make_llm_req(101, 0, ((5, 20.0),))
    bad_overflow = _make_llm_req(102, 1, ((3, 1e100),), max_new_tokens=1, end_id=1)
    ex_iso._fetch_new_requests = Mock(return_value=[peer_ok, bad_overflow])
    admitted = ex_iso._fetch_and_activate_new_requests()
    assert admitted == [peer_ok, bad_overflow]
    state_a = _sample_step(ex_iso, [peer_ok, bad_overflow], [])
    assert state_a.host is not None
    assert int(state_a.host.new_tokens[0, 0, 0]) == 5
    assert bad_overflow.get_num_tokens(0) == 2  # prompt only; bogus unbiased token was skipped
    assert peer_ok in ex_iso.active_requests
    assert bad_overflow not in ex_iso.active_requests
    resps_a = ex_iso.await_responses(timeout=datetime.timedelta(seconds=0.5))
    err_resps_a = [r for r in resps_a if r.has_error()]
    assert len(err_resps_a) == 1
    assert err_resps_a[0].request_id == 102
    assert "Embedding bias values must be finite" in err_resps_a[0].error_msg
    assert not any(r.request_id == 101 and r.has_error() for r in resps_a)

    # Overlap-batch replay containing the already-rejected request skips it cleanly while peer_ok
    # continues sampling token 5.
    state_a_replay = _sample_step(ex_iso, [], [peer_ok, bad_overflow])
    assert state_a_replay.host is not None
    assert int(state_a_replay.host.new_tokens[0, 0, 0]) == 5

    # (B) Unknown-width (_num_embeddings=None) out-of-range bias passes admission and is isolated
    # during sampling while healthy peer req 201 samples token 4 cleanly.
    ex_unk = _build_real_executor(vocab_size=None)
    unk_peer = _make_llm_req(201, 0, ((4, 20.0),))
    unk_oob = _make_llm_req(202, 1, ((99, 5.0),))
    ex_unk._fetch_new_requests = Mock(return_value=[unk_peer, unk_oob])
    assert ex_unk._fetch_and_activate_new_requests() == [unk_peer, unk_oob]
    state_b = _sample_step(ex_unk, [unk_peer, unk_oob], [])
    assert state_b.host is not None
    assert int(state_b.host.new_tokens[0, 0, 0]) == 4
    assert unk_oob.get_num_tokens(0) == 2
    assert unk_peer in ex_unk.active_requests
    assert unk_oob not in ex_unk.active_requests
    resps_b = ex_unk.await_responses(timeout=datetime.timedelta(seconds=0.5))
    err_resps_b = [r for r in resps_b if r.has_error()]
    assert len(err_resps_b) == 1
    assert err_resps_b[0].request_id == 202
    assert "Embedding bias index must be in [0, 15]" in err_resps_b[0].error_msg

    # (C) Metadata ring stays intact after evicting the last inactive payload during a recoverable
    # OOM retry (so subsequent warm apply_bias calls perform zero CUDA allocations), AND releases
    # the ring on final OOM failure when no payload remains (both strict and batched modes).
    orig_upload_payloads = EmbeddingBiasCache._upload_payloads
    ring_retry_cache = EmbeddingBiasCache(
        logit_dtype=torch.float32,
        vocab_size=16,
        max_seq_slots=4,
        device=torch.device("cuda"),
    )
    old_req = _mock_req(601, 0, ((2, 3.0),))
    logits_r = torch.zeros((1, 16), dtype=torch.float32, device="cuda")
    ring_retry_cache.apply_bias(logits_r, [old_req], rows_1, invalid_requests=[])
    ring_retry_cache.release_slot(0, request_id=601)
    assert len(ring_retry_cache._inactive_bias_ids) == 1
    assert len(ring_retry_cache._meta_ring) == EmbeddingBiasCache._META_RING_SLOTS

    new_req = _mock_req(602, 1, ((4, 6.0),))
    oom_once = {"fired": False}

    def _oom_once_on_upload(self_cache, new_biases, flat_indices, flat_values, *, value_dtype):
        if self_cache is ring_retry_cache and not oom_once["fired"]:
            oom_once["fired"] = True
            raise torch.OutOfMemoryError("transient OOM before inactive drain")
        return orig_upload_payloads(
            self_cache, new_biases, flat_indices, flat_values, value_dtype=value_dtype
        )

    inv_retry: list[tuple[int, str]] = []
    logits_r2 = torch.zeros((1, 16), dtype=torch.float32, device="cuda")
    with monkeypatch.context() as mp:
        mp.setattr(EmbeddingBiasCache, "_upload_payloads", _oom_once_on_upload)
        ring_retry_cache.apply_bias(logits_r2, [new_req], rows_1, invalid_requests=inv_retry)
    assert oom_once["fired"] and inv_retry == []
    assert float(logits_r2[0, 4]) == 6.0
    assert len(ring_retry_cache._meta_ring) == EmbeddingBiasCache._META_RING_SLOTS

    logits_r3 = torch.zeros((1, 16), dtype=torch.float32, device="cuda")
    allocs_before_retry_warm = torch.cuda.memory_stats()["allocation.all.allocated"]
    ring_retry_cache.apply_bias(logits_r3, [new_req], rows_1, invalid_requests=[])
    assert torch.cuda.memory_stats()["allocation.all.allocated"] == allocs_before_retry_warm
    assert float(logits_r3[0, 4]) == 6.0

    # Persistent _upload_payloads OOM demotes cleanly to host-backed chunked streaming (no crash),
    # while total CUDA OOM (exhausting even the minimum streaming scratch step-down) clears
    # _meta_ring atomically on an empty cache (both strict and batched modes).
    for batched_arg in (None, []):
        ring_retry_cache = EmbeddingBiasCache(
            logit_dtype=torch.float32,
            vocab_size=16,
            max_seq_slots=4,
            device=torch.device("cuda"),
        )
        ring_retry_cache.apply_bias(
            torch.zeros((1, 16), dtype=torch.float32, device="cuda"),
            [_mock_req(602, 1, ((4, 6.0),))],
            rows_1,
            invalid_requests=batched_arg,
        )
        ring_retry_cache.release_slot(1, request_id=602)
        assert len(ring_retry_cache._inactive_bias_ids) == 1
        assert len(ring_retry_cache._meta_ring) == EmbeddingBiasCache._META_RING_SLOTS

        def _always_oom_upload(self_cache, new_biases, flat_indices, flat_values, *, value_dtype):
            if self_cache is ring_retry_cache:
                raise torch.OutOfMemoryError("persistent payload OOM")
            return orig_upload_payloads(
                self_cache, new_biases, flat_indices, flat_values, value_dtype=value_dtype
            )

        logits_demote = torch.zeros((1, 16), dtype=torch.float32, device="cuda")
        with monkeypatch.context() as mp:
            mp.setattr(EmbeddingBiasCache, "_upload_payloads", _always_oom_upload)
            ring_retry_cache.apply_bias(
                logits_demote,
                [_mock_req(603, 2, ((5, 9.0),))],
                rows_1,
                invalid_requests=batched_arg,
            )
        assert float(logits_demote[0, 5]) == 9.0
        assert len(ring_retry_cache._bias_payloads) == 0
        assert len(ring_retry_cache._host_payloads) == 1
        assert ring_retry_cache._stream_scratch is not None
        ring_retry_cache.release_slot(2, request_id=603)
        assert len(ring_retry_cache._host_payloads) == 0
        assert ring_retry_cache._stream_scratch is None
        assert len(ring_retry_cache._meta_ring) == 0

        # When CUDA is exhausted while a warm cache already holds _min_stream_scratch,
        # draining inactive GPU payloads and streaming via _min_stream_scratch still succeeds.
        ring_retry_cache.apply_bias(
            torch.zeros((1, 16), dtype=torch.float32, device="cuda"),
            [_mock_req(604, 1, ((4, 6.0),))],
            rows_1,
            invalid_requests=batched_arg,
        )
        ring_retry_cache.release_slot(1, request_id=604)
        real_empty_fn = torch.empty

        def _always_oom_cuda_empty(*args, **kwargs):
            dev = kwargs.get("device")
            if dev is not None and torch.device(dev).type == "cuda":
                raise torch.OutOfMemoryError("total CUDA OOM")
            return real_empty_fn(*args, **kwargs)

        logits_min_stream = torch.zeros((1, 16), dtype=torch.float32, device="cuda")
        with monkeypatch.context() as mp:
            mp.setattr(torch, "empty", _always_oom_cuda_empty)
            ring_retry_cache.apply_bias(
                logits_min_stream,
                [_mock_req(605, 2, ((5, 9.0),))],
                rows_1,
                invalid_requests=batched_arg,
            )
        assert float(logits_min_stream[0, 5]) == 9.0
        assert len(ring_retry_cache._bias_payloads) == 0
        assert len(ring_retry_cache._host_payloads) == 1
        assert ring_retry_cache._min_stream_scratch is not None
        assert ring_retry_cache._stream_scratch is None
        ring_retry_cache.release_slot(2, request_id=605)
        assert len(ring_retry_cache._host_payloads) == 0
        assert ring_retry_cache._min_stream_scratch is None
        assert ring_retry_cache._stream_scratch is None
        assert len(ring_retry_cache._meta_ring) == 0

        # Total CUDA exhaustion on an empty cache (cannot even allocate _meta_ring / min scratch)
        # re-raises atomically and leaves zero retained buffers.
        with monkeypatch.context() as mp:
            mp.setattr(torch, "empty", _always_oom_cuda_empty)
            with pytest.raises(torch.OutOfMemoryError, match="total CUDA OOM"):
                ring_retry_cache.apply_bias(
                    torch.zeros((1, 16), dtype=torch.float32, device="cuda"),
                    [_mock_req(606, 2, ((5, 9.0),))],
                    rows_1,
                    invalid_requests=batched_arg,
                )
        assert len(ring_retry_cache._bias_payloads) == 0
        assert len(ring_retry_cache._host_payloads) == 0
        assert ring_retry_cache._min_stream_scratch is None
        assert ring_retry_cache._stream_scratch is None
        assert len(ring_retry_cache._meta_ring) == 0

    # Partial second-allocation OOM inside _ensure_stream_scratch: under a strict 256 KiB live
    # CUDA budget, cap=65536 allocates idx_buf (256 KiB) and OOMs on val_buf (+256 KiB). Releasing
    # the partial idx_buf before stepping down lets cap=16384 (64 KiB + 64 KiB = 128 KiB) succeed.
    import weakref

    partial_cache = EmbeddingBiasCache(
        logit_dtype=torch.float32,
        vocab_size=16,
        max_seq_slots=4,
        device=torch.device("cuda"),
        max_cached_entries=4,
        max_cached_biases=2,
    )
    # Pre-allocate _meta_ring via a 1-entry GPU bias before applying the 256 KiB scratch budget.
    partial_cache.apply_bias(
        torch.zeros((1, 16), dtype=torch.float32, device="cuda"),
        [_mock_req(609, 0, ((1, 1.0),))],
        rows_1,
    )
    assert len(partial_cache._meta_ring) == EmbeddingBiasCache._META_RING_SLOTS

    real_empty_partial = torch.empty
    budget_bytes = 256 * 1024
    live_state = {"bytes": 0, "idx_65k_ok": False, "val_65k_oom": False}

    def _release_tracked(nbytes: int) -> None:
        live_state["bytes"] -= nbytes

    def _budgeted_cuda_empty(*args, **kwargs):
        dev = kwargs.get("device")
        if dev is None or torch.device(dev).type != "cuda":
            return real_empty_partial(*args, **kwargs)
        shape = args[0] if len(args) == 1 and isinstance(args[0], (tuple, list)) else args
        numel = 1
        for dim in shape:
            numel *= int(dim)
        elem_size = torch.tensor([], dtype=kwargs.get("dtype", torch.float32)).element_size()
        nbytes = numel * elem_size
        if live_state["bytes"] + nbytes > budget_bytes:
            if numel == 65536 and live_state["idx_65k_ok"]:
                live_state["val_65k_oom"] = True
            raise torch.OutOfMemoryError("simulated 256 KiB budget OOM on second buffer")
        tensor = real_empty_partial(*args, **kwargs)
        live_state["bytes"] += nbytes
        if numel == 65536:
            live_state["idx_65k_ok"] = True
        weakref.finalize(tensor, _release_tracked, nbytes)
        return tensor

    overflow_bias_5 = ((2, 1.5), (3, -2.5), (4, 3.0), (5, 0.5), (6, -1.0))
    partial_logits = torch.zeros((1, 16), dtype=torch.float32, device="cuda")
    with monkeypatch.context() as mp:
        mp.setattr(torch, "empty", _budgeted_cuda_empty)
        partial_cache.apply_bias(partial_logits, [_mock_req(610, 1, overflow_bias_5)], rows_1)
    assert live_state["idx_65k_ok"] and live_state["val_65k_oom"]
    assert partial_cache._stream_scratch is not None
    assert partial_cache._stream_scratch.capacity == 16384
    for idx, val in overflow_bias_5:
        assert float(partial_logits[0, idx]) == val
    partial_cache.release_slot(0, request_id=609)
    partial_cache.release_slot(1, request_id=610)
    partial_cache._evict_inactive(force_all=True)

    # Tight-budget overflow (meta_ring + 5 optional GPU uploads == 8,371,200 bytes, and
    # exact zero-headroom meta_ring + min_scratch + 5 GPU uploads == 8,379,392 bytes):
    # both simultaneous 6-at-once AND sequential 5-then-1 admission must stay within budget
    # (using reserved minimum scratch when no extra headroom remains) and produce exact logits
    # for all 6 distinct 201,088-entry FP32 biases without OOM.
    mixed_vocab = 201088
    base_dense_pairs = [(i, 0.25) for i in range(mixed_vocab)]
    mixed_biases = []
    for k in range(6):
        pairs = list(base_dense_pairs)
        pairs[0] = (0, float(1.0 + k))
        pairs[-1] = (mixed_vocab - 1, float(-1.0 - k))
        mixed_biases.append(tuple(pairs))

    # (budget_bytes, sequential, expect_5_gpu_before_6th)
    tight_cases = [
        (8_371_200, False, False),  # 6-at-once under meta_ring + 5 uploads
        (8_371_200, True, False),  # 5-then-1 under meta_ring + 5 uploads
        (8_379_392, True, True),  # 5-then-1 with 0 B free after 5 GPU uploads (+min_scratch)
    ]
    for case_idx, (mixed_budget, sequential, expect_5_gpu) in enumerate(tight_cases):
        mixed_cache = EmbeddingBiasCache(
            logit_dtype=torch.float32,
            vocab_size=mixed_vocab,
            max_seq_slots=4096,
            device=torch.device("cuda"),
        )
        mixed_live = {"bytes": 0}
        failed_scratch_caps: list[int] = []

        def _release_mixed(nbytes: int, live_ref=mixed_live) -> None:
            live_ref["bytes"] -= nbytes

        def _mixed_budget_empty(
            *args,
            live_ref=mixed_live,
            caps_log=failed_scratch_caps,
            limit_bytes=mixed_budget,
            release_fn=_release_mixed,
            **kwargs,
        ):
            dev = kwargs.get("device")
            if dev is None or torch.device(dev).type != "cuda":
                return real_empty_partial(*args, **kwargs)
            shape = args[0] if len(args) == 1 and isinstance(args[0], (tuple, list)) else args
            numel = 1
            for dim in shape:
                numel *= int(dim)
            elem_size = torch.tensor([], dtype=kwargs.get("dtype", torch.float32)).element_size()
            nbytes = numel * elem_size
            if live_ref["bytes"] + nbytes > limit_bytes:
                if numel in (65536, 16384, 4096):
                    caps_log.append(numel)
                raise torch.OutOfMemoryError("simulated tight-budget mixed-batch OOM")
            tensor = real_empty_partial(*args, **kwargs)
            live_ref["bytes"] += nbytes
            weakref.finalize(tensor, release_fn, nbytes)
            return tensor

        req_base = 620 + case_idx * 10
        mixed_reqs = []
        for k in range(6):
            b_k = mixed_biases[k]
            req_k = _mock_req(req_base + k, k, b_k)
            req_k._validated_embedding_bias_meta = (b_k, mixed_vocab - 1, float(1.0 + k))
            mixed_reqs.append(req_k)

        mixed_logits = torch.zeros((6, mixed_vocab), dtype=torch.float32, device="cuda")
        first5_logits = (
            torch.zeros((5, mixed_vocab), dtype=torch.float32, device="cuda")
            if sequential
            else None
        )
        rows_5 = torch.ones(5, dtype=torch.int32)
        rows_6 = torch.ones(6, dtype=torch.int32)
        with monkeypatch.context() as mp:
            mp.setattr(torch, "empty", _mixed_budget_empty)
            if first5_logits is not None:
                mixed_cache.apply_bias(first5_logits, mixed_reqs[:5], rows_5)
                if expect_5_gpu:
                    assert len(mixed_cache._bias_payloads) == 5
                    assert len(mixed_cache._host_payloads) == 0
                    assert mixed_live["bytes"] == mixed_budget
                for k in range(5):
                    assert float(first5_logits[k, 0]) == float(1.0 + k)
                    assert float(first5_logits[k, mixed_vocab - 1]) == float(-1.0 - k)
                failed_scratch_caps.clear()
            mixed_cache.apply_bias(mixed_logits, mixed_reqs, rows_6)
        del first5_logits
        assert (mixed_cache._stream_scratch or mixed_cache._min_stream_scratch) is not None
        assert len(mixed_cache._host_payloads) >= 1
        assert len(mixed_cache._bias_payloads) + len(mixed_cache._host_payloads) == 6
        if expect_5_gpu:
            assert len(mixed_cache._bias_payloads) == 5
            assert len(mixed_cache._host_payloads) == 1
            # No redundant optional scratch probes within a single update.
            assert len(failed_scratch_caps) == len(set(failed_scratch_caps))
        for k in range(6):
            assert float(mixed_logits[k, 0]) == float(1.0 + k)
            assert float(mixed_logits[k, 100000]) == 0.25
            assert float(mixed_logits[k, mixed_vocab - 1]) == float(-1.0 - k)
        for k in range(6):
            mixed_cache.release_slot(k, request_id=req_base + k)
        mixed_cache._evict_inactive(force_all=True)
        assert len(mixed_cache._bias_payloads) == 0
        assert len(mixed_cache._host_payloads) == 0
        assert mixed_cache._min_stream_scratch is None
        assert mixed_cache._stream_scratch is None
        assert len(mixed_cache._meta_ring) == 0
        assert mixed_live["bytes"] == 0
        del mixed_logits, mixed_cache, mixed_reqs

    # Tight sub-8 KiB budget & failure isolation guarantees:
    # (1) Under 331,776 B (meta_ring 327,680 B + 4 KiB remaining), _ensure_min_stream_scratch
    #     steps down below the default 1,024-entry reservation (without probing larger scratch
    #     sizes in that same update) so both an initial 512-entry bias AND a subsequent
    #     2,500-entry bias produce exact logits, drain releases tracked bytes to 0 immediately
    #     without gc.collect(), and immediate readmission succeeds under the same budget.
    # (1b) On a cold 327,680-byte failure (ring fits, zero bytes left for even 1-entry scratch),
    #      catching the OOM releases the metadata ring immediately without gc.collect().
    # (2) Under GPU memory pressure (further CUDA allocations denied) plus a host payload
    #     allocation failure on a second bias, an existing live GPU bias stays intact and
    #     decodable with zero extra allocations (no KeyError).
    # (3) Under GPU memory pressure plus a host allocation failure while reactivating an
    #     inactive GPU bias alongside a new host bias, zero orphaned host payloads are left,
    #     so _evict_inactive(force_all=True) drains all ring/scratch buffers back to 0.
    tight_min_cache = EmbeddingBiasCache(
        logit_dtype=torch.float32,
        vocab_size=4096,
        max_seq_slots=4096,
        device=torch.device("cuda"),
    )
    tight_min_live = {"bytes": 0}
    tight_failed_caps: list[int] = []

    def _release_tight_min(nbytes: int) -> None:
        tight_min_live["bytes"] -= nbytes

    def _tight_min_empty(*args, **kwargs):
        dev = kwargs.get("device")
        if dev is None or torch.device(dev).type != "cuda":
            return real_empty_partial(*args, **kwargs)
        shape = args[0] if len(args) == 1 and isinstance(args[0], (tuple, list)) else args
        numel = 1
        for dim in shape:
            numel *= int(dim)
        elem_size = torch.tensor([], dtype=kwargs.get("dtype", torch.float32)).element_size()
        nbytes = numel * elem_size
        if tight_min_live["bytes"] + nbytes > 331_776:
            if numel in (65536, 16384, 4096, 1024):
                tight_failed_caps.append(numel)
            raise torch.OutOfMemoryError("tight 331,776-byte budget OOM")
        tensor = real_empty_partial(*args, **kwargs)
        tight_min_live["bytes"] += nbytes
        weakref.finalize(tensor, _release_tight_min, nbytes)
        return tensor

    import gc

    bias_512 = tuple((i, 1.5) for i in range(512))
    bias_2500 = tuple((i, -2.5) for i in range(2500))
    req_512 = _mock_req(660, 0, bias_512)
    req_2500 = _mock_req(661, 1, bias_2500)
    logits_512 = torch.zeros((1, 4096), dtype=torch.float32, device="cuda")
    logits_both = torch.zeros((2, 4096), dtype=torch.float32, device="cuda")
    logits_readmit = torch.zeros((2, 4096), dtype=torch.float32, device="cuda")
    gc_was_enabled = gc.isenabled()
    gc.disable()
    try:
        with monkeypatch.context() as mp:
            mp.setattr(torch, "empty", _tight_min_empty)
            tight_min_cache.apply_bias(logits_512, [req_512], rows_1)
            # After stepping down the initial reservation, do not probe larger scratch sizes
            # in the same update while no memory was reclaimed.
            assert not any(c > 1024 for c in tight_failed_caps)
            assert len(tight_failed_caps) == len(set(tight_failed_caps))
            tight_min_cache.apply_bias(
                logits_both, [req_512, req_2500], torch.ones(2, dtype=torch.int32)
            )
            assert tight_min_cache._min_stream_scratch is not None
            assert 0 < tight_min_cache._min_stream_scratch.capacity < 1024
            assert float(logits_512[0, 0]) == 1.5 and float(logits_512[0, 511]) == 1.5
            assert float(logits_both[0, 0]) == 1.5 and float(logits_both[0, 511]) == 1.5
            assert float(logits_both[1, 0]) == -2.5 and float(logits_both[1, 2499]) == -2.5
            tight_min_cache.release_slot(0, request_id=660)
            tight_min_cache.release_slot(1, request_id=661)
            tight_min_cache._evict_inactive(force_all=True)
            assert len(tight_min_cache._bias_payloads) == 0
            assert len(tight_min_cache._host_payloads) == 0
            assert tight_min_cache._min_stream_scratch is None
            assert tight_min_cache._stream_scratch is None
            assert len(tight_min_cache._meta_ring) == 0
            # Tracked bytes must drop to 0 immediately by refcounting (with cyclic GC
            # disabled), allowing immediate readmission under the same budget.
            assert tight_min_live["bytes"] == 0
            req_512_r = _mock_req(662, 0, bias_512)
            req_2500_r = _mock_req(663, 1, bias_2500)
            tight_min_cache.apply_bias(
                logits_readmit, [req_512_r, req_2500_r], torch.ones(2, dtype=torch.int32)
            )
            assert float(logits_readmit[0, 0]) == 1.5 and float(logits_readmit[0, 511]) == 1.5
            assert float(logits_readmit[1, 0]) == -2.5 and float(logits_readmit[1, 2499]) == -2.5
            tight_min_cache.release_slot(0, request_id=662)
            tight_min_cache.release_slot(1, request_id=663)
            tight_min_cache._evict_inactive(force_all=True)
            assert tight_min_live["bytes"] == 0
    finally:
        if gc_was_enabled:
            gc.enable()
    del tight_min_cache, logits_512, logits_both, logits_readmit

    # Cold failure at 327,680 B (exact _meta_ring size, 0 B left for scratch): catching the
    # OOM must release the metadata ring immediately by refcounting (cyclic GC disabled).
    cold_cache = EmbeddingBiasCache(
        logit_dtype=torch.float32,
        vocab_size=4096,
        max_seq_slots=4096,
        device=torch.device("cuda"),
    )
    cold_live = {"bytes": 0}

    def _release_cold(nbytes: int) -> None:
        cold_live["bytes"] -= nbytes

    def _cold_327k_empty(*args, **kwargs):
        dev = kwargs.get("device")
        if dev is None or torch.device(dev).type != "cuda":
            return real_empty_partial(*args, **kwargs)
        shape = args[0] if len(args) == 1 and isinstance(args[0], (tuple, list)) else args
        numel = 1
        for dim in shape:
            numel *= int(dim)
        elem_size = torch.tensor([], dtype=kwargs.get("dtype", torch.float32)).element_size()
        nbytes = numel * elem_size
        if cold_live["bytes"] + nbytes > 327_680:
            raise torch.OutOfMemoryError("cold 327,680-byte budget OOM")
        tensor = real_empty_partial(*args, **kwargs)
        cold_live["bytes"] += nbytes
        weakref.finalize(tensor, _release_cold, nbytes)
        return tensor

    logits_cold = torch.zeros((1, 4096), dtype=torch.float32, device="cuda")
    caught_cold_oom: torch.OutOfMemoryError | None = None
    gc_was_enabled = gc.isenabled()
    gc.disable()
    try:
        with monkeypatch.context() as mp:
            mp.setattr(torch, "empty", _cold_327k_empty)
            try:
                cold_cache.apply_bias(logits_cold, [_mock_req(664, 0, bias_512)], rows_1)
            except torch.OutOfMemoryError as exc:
                caught_cold_oom = exc
        assert caught_cold_oom is not None
        assert len(cold_cache._meta_ring) == 0
        assert cold_cache._min_stream_scratch is None
        assert cold_cache._stream_scratch is None
        assert cold_live["bytes"] == 0
    finally:
        if gc_was_enabled:
            gc.enable()
    del caught_cold_oom, cold_cache, logits_cold

    fail_host_cache = EmbeddingBiasCache(
        logit_dtype=torch.float32,
        vocab_size=4096,
        max_seq_slots=4096,
        device=torch.device("cuda"),
        max_cached_entries=2048,
    )
    bias_live = tuple((i, 2.0) for i in range(512))
    bias_overflow = tuple((i, -3.0) for i in range(2500))
    req_live = _mock_req(670, 0, bias_live)
    req_overflow = _mock_req(671, 1, bias_overflow)
    logits_live = torch.zeros((1, 4096), dtype=torch.float32, device="cuda")
    fail_host_cache.apply_bias(logits_live, [req_live], rows_1)
    assert float(logits_live[0, 0]) == 2.0

    orig_build_host = fail_host_cache._build_host_payload

    def _deny_cuda_while_gpu_populated(*args, cache_ref=fail_host_cache, **kwargs):
        dev = kwargs.get("device")
        if (
            dev is not None
            and torch.device(dev).type == "cuda"
            and len(cache_ref._bias_payloads) > 0
        ):
            raise torch.OutOfMemoryError("simulated GPU pressure during host failure")
        return real_empty_partial(*args, **kwargs)

    def _fail_any_host_build(*args, **kwargs):
        raise MemoryError("simulated host value-buffer failure")

    def _fail_overflow_host_build(bias, *args, **kwargs):
        if len(bias) == len(bias_overflow):
            raise MemoryError("simulated host value-buffer failure")
        return orig_build_host(bias, *args, **kwargs)

    logits_live_fail = torch.zeros((2, 4096), dtype=torch.float32, device="cuda")
    with monkeypatch.context() as mp:
        mp.setattr(torch, "empty", _deny_cuda_while_gpu_populated)
        mp.setattr(fail_host_cache, "_build_host_payload", _fail_any_host_build)
        with pytest.raises(MemoryError, match="simulated host value-buffer failure"):
            fail_host_cache.apply_bias(
                logits_live_fail,
                [req_live, req_overflow],
                torch.ones(2, dtype=torch.int32),
            )
    del logits_live_fail
    # Existing live GPU request must remain intact and decodable with zero extra allocations
    # even while GPU memory pressure persists.
    assert len(fail_host_cache._bias_payloads) == 1
    assert len(fail_host_cache._host_payloads) == 0
    assert fail_host_cache._stream_scratch is None
    logits_retry = torch.zeros((1, 4096), dtype=torch.float32, device="cuda")
    allocs_before_retry = torch.cuda.memory_stats()["allocation.all.allocated"]
    with monkeypatch.context() as mp:
        mp.setattr(torch, "empty", _deny_cuda_while_gpu_populated)
        fail_host_cache.apply_bias(logits_retry, [req_live], rows_1)
    assert torch.cuda.memory_stats()["allocation.all.allocated"] == allocs_before_retry
    assert float(logits_retry[0, 0]) == 2.0
    fail_host_cache.release_slot(0, request_id=670)
    fail_host_cache._evict_inactive(force_all=True)

    # Reactivate a 2,048-entry inactive bias under GPU pressure alongside a failing new host
    # bias; draining inactive payloads afterwards must release all ring/scratch buffers to 0.
    bias_2048 = tuple((i, 1.25) for i in range(2048))
    req_inact_1 = _mock_req(680, 0, bias_2048)
    fail_host_cache.apply_bias(
        torch.zeros((1, 4096), dtype=torch.float32, device="cuda"),
        [req_inact_1],
        rows_1,
    )
    fail_host_cache.release_slot(0, request_id=680)
    assert len(fail_host_cache._inactive_bias_ids) == 1
    req_inact_2 = _mock_req(681, 0, bias_2048)
    logits_inact_fail = torch.zeros((2, 4096), dtype=torch.float32, device="cuda")
    with monkeypatch.context() as mp:
        mp.setattr(torch, "empty", _deny_cuda_while_gpu_populated)
        mp.setattr(fail_host_cache, "_build_host_payload", _fail_overflow_host_build)
        with pytest.raises(MemoryError, match="simulated host value-buffer failure"):
            fail_host_cache.apply_bias(
                logits_inact_fail,
                [req_inact_2, req_overflow],
                torch.ones(2, dtype=torch.int32),
            )
    del logits_inact_fail
    assert len(fail_host_cache._host_payloads) == 0
    assert len(fail_host_cache._inactive_bias_ids) == 1
    fail_host_cache._evict_inactive(force_all=True)
    assert len(fail_host_cache._bias_payloads) == 0
    assert len(fail_host_cache._host_payloads) == 0
    assert fail_host_cache._min_stream_scratch is None
    assert fail_host_cache._stream_scratch is None
    assert len(fail_host_cache._meta_ring) == 0
    del fail_host_cache, logits_live, logits_retry

    def _make_fake_v2_kv(freed_req_ids: set[int]):
        class _FakeV2KvManager(KVCacheManagerV2):
            def __init__(self):
                self.is_estimating_kv_cache = False
                self.event_buffer_max_size = 0
                self.enable_block_reuse = True
                self.enable_partial_reuse = False
                self.inforward_snapshot_rows = 0
                self.enable_joint_kv_cache_reuse = False
                self.tokens_per_block = 128
                self._pending_preemption: dict[int, object] = {}

            def try_complete_preemption(self, _req: LlmRequest) -> bool:
                return False

            def get_kv_cache_stats(self):
                return SimpleNamespace(max_num_blocks=4)

            def get_max_resource_count(self):
                return 4

            def get_primary_block_counts(self):
                return (0, 4)

            def get_page_indices_by_layer_group(self, req: LlmRequest):
                if req.py_request_id in freed_req_ids:
                    return [[]]
                return [[10, 11]]

            def update_resources(self, *_a, **_kw) -> None:
                pass

            def release_index_slot(self, _req_id: int) -> None:
                pass

        return _FakeV2KvManager()

    def _make_fake_moving_connector(
        *,
        adp_mode: bool,
        accept_save: bool,
        outstanding_saves: set[int],
        connector_events: list[tuple[str, int, list[int]]],
    ):
        class _FakeMovingConnector:
            capacity_only = False
            enable_attention_dp = adp_mode

            def __init__(self):
                self.worker = SimpleNamespace(register_kv_cache_layout=Mock())
                self.configure_prefix_reservations = Mock()
                self.reject_flat_only_scheduler = Mock()
                self.warn_flat_scheduler_under_swa = Mock()
                self.wait_for_initialization = Mock()

            def has_outstanding_save(self, req_id: int) -> bool:
                return req_id in outstanding_saves

            def get_pending_transfer_requests(self) -> set[int]:
                return set(outstanding_saves)

            def has_pending_transfers(self, req_id: int) -> bool:
                return req_id in outstanding_saves

            def has_pending_load(self, _req_id: int) -> bool:
                return False

            def release_unstarted_prefix_loads(self, _req: LlmRequest) -> None:
                pass

            def defer_load_termination(self, _req: LlmRequest) -> bool:
                return False

            def request_finished(self, req: LlmRequest, block_ids: list[int], by_layer_group):
                connector_events.append(("request_finished", req.py_request_id, list(block_ids)))
                assert by_layer_group == [[10, 11]]
                if accept_save:
                    req.state = LlmRequestState.DISAGG_CONTEXT_TRANS_IN_PROGRESS
                return accept_save

        return _FakeMovingConnector()

    # (D) TP=2 replicated workers with a KV-moving connector (both accepting and declining):
    # even if rank 0's raw logits peak on EOS (end_id=1) while rank 1's peak on a nonterminal
    # token (2), TorchSampler.update_requests skips rejected req 402 so BOTH ranks fire
    # request_finished EXACTLY ONCE (zero divergent connector callbacks, zero extra collectives),
    # retire only req 402, and keep healthy peer req 401 running.
    for accept_save in (False, True):
        tp_events: list[list[tuple[str, int, list[int]]]] = [[], []]
        tp_freed: list[set[int]] = [set(), set()]
        tp_saves: list[set[int]] = [set(), set()]
        tp_execs: list[PyExecutor] = []
        for r in range(2):

            def _make_record_free(idx: int):
                def _rf(req: LlmRequest):
                    tp_freed[idx].add(req.py_request_id)

                return _rf

            with monkeypatch.context() as mp:
                mp.setattr(executor_module, "has_state_layers", lambda _mgr: False)
                mp.setattr(
                    executor_module,
                    "build_kv_cache_layout_v2",
                    lambda _mgr: SimpleNamespace(groups=[SimpleNamespace(window_size=None)]),
                )
                mp.setattr(
                    PyExecutor, "_reject_non_gpu_cache_tiers", staticmethod(lambda _mgr: None)
                )
                ex_r = _build_real_executor(
                    vocab_size=16,
                    rank=r,
                    tp_rank=r,
                    tp_size=2,
                    world_size=2,
                    tp_allgather_fn=Mock(side_effect=AssertionError("no TP collective needed")),
                    kv_manager=_make_fake_v2_kv(tp_freed[r]),
                    kv_connector_manager=_make_fake_moving_connector(
                        adp_mode=False,
                        accept_save=accept_save,
                        outstanding_saves=tp_saves[r],
                        connector_events=tp_events[r],
                    ),
                    free_resources_fn=_make_record_free(r),
                )
            ex_r.async_transfer_manager = SimpleNamespace(
                start_transfer=lambda req, s=tp_saves[r]: s.add(req.py_request_id),
                requests_in_transfer=lambda s=tp_saves[r]: set(s),
                is_transfer_active=lambda req, s=tp_saves[r]: req.py_request_id in s,
                try_terminate_request=lambda req, s=tp_saves[r]: req.py_request_id in s,
            )
            tp_execs.append(ex_r)
        tp_peers = [
            _make_llm_req(401, 0, ((7, 20.0),), max_new_tokens=4, end_id=1) for _ in range(2)
        ]
        tp_bads = [
            _make_llm_req(402, 1, ((3, 1e100),), max_new_tokens=1, end_id=1) for _ in range(2)
        ]
        for r in range(2):
            tp_execs[r]._fetch_new_requests = Mock(return_value=[tp_peers[r], tp_bads[r]])
            assert tp_execs[r]._fetch_and_activate_new_requests() == [tp_peers[r], tp_bads[r]]
            # Rank 0 raw logits peak on EOS (1); rank 1 raw logits peak on nonterminal (2).
            st_r = _sample_step(
                tp_execs[r], [tp_peers[r], tp_bads[r]], [], default_peak_token=1 if r == 0 else 2
            )
            assert st_r.host is not None and int(st_r.host.new_tokens[0, 0, 0]) == 7
            assert tp_execs[r].active_requests == [tp_peers[r]]
            assert tp_bads[r].get_num_tokens(0) == 2
        # Identical single connector callback on BOTH ranks regardless of EOS vs nonterminal logits
        # and regardless of whether the connector accepted or declined the save.
        assert tp_events[0] == [("request_finished", 402, [10, 11])]
        assert tp_events[1] == [("request_finished", 402, [10, 11])]
        tp0_resps = tp_execs[0].await_responses(timeout=datetime.timedelta(seconds=0.5))
        tp0_errs = [r for r in tp0_resps if not isinstance(r, list) and r.has_error()]
        assert len(tp0_errs) == 1 and tp0_errs[0].request_id == 402
        assert "Embedding bias values must be finite" in tp0_errs[0].error_msg
        # Surviving peer continues cleanly on both ranks.
        for r in range(2):
            st_next = _sample_step(tp_execs[r], [], [tp_peers[r]])
            assert st_next.host is not None and int(st_next.host.new_tokens[0, 0, 0]) == 7

    # (E) KV-moving connector handshake ordering on late rejection with a TERMINAL row
    # (max_new_tokens=1 AND raw logits peaking on end_id=1) for BOTH standard (non-ADP) AND
    # multi-rank attention-DP executors: single-owner rejection calls request_finished ONCE with
    # live non-empty V2 KV pages [10, 11], delivers the error via _handle_responses on the same
    # step without marking _kv_connector_failed, keeps pages owned until save completes, and
    # leaves _handle_errors's failed-DMA crash guard intact for genuinely failed DMA.
    for adp_mode, peer_id, bad_id in ((False, 701, 702), (True, 801, 802)):
        freed_req_ids: set[int] = set()
        connector_events: list[tuple[str, int, list[int]]] = []
        outstanding_saves: set[int] = set()

        def _record_free(req: LlmRequest):
            freed_req_ids.add(req.py_request_id)
            connector_events.append(("free_resources", req.py_request_id, []))

        with monkeypatch.context() as mp:
            mp.setattr(executor_module, "has_state_layers", lambda _mgr: False)
            mp.setattr(
                executor_module,
                "build_kv_cache_layout_v2",
                lambda _mgr: SimpleNamespace(groups=[SimpleNamespace(window_size=None)]),
            )
            mp.setattr(PyExecutor, "_reject_non_gpu_cache_tiers", staticmethod(lambda _mgr: None))
            ex_conn = _build_real_executor(
                vocab_size=16,
                tp_size=2 if adp_mode else 1,
                world_size=2 if adp_mode else 1,
                enable_attention_dp=adp_mode,
                kv_manager=_make_fake_v2_kv(freed_req_ids),
                kv_connector_manager=_make_fake_moving_connector(
                    adp_mode=adp_mode,
                    accept_save=True,
                    outstanding_saves=outstanding_saves,
                    connector_events=connector_events,
                ),
                free_resources_fn=_record_free,
            )
        assert ex_conn._kv_connector_moves_kv is True
        ex_conn.async_transfer_manager = SimpleNamespace(
            start_transfer=lambda req: outstanding_saves.add(req.py_request_id),
            requests_in_transfer=lambda: set(outstanding_saves),
            is_transfer_active=lambda req: req.py_request_id in outstanding_saves,
            try_terminate_request=lambda req: req.py_request_id in outstanding_saves,
        )
        conn_peer = _make_llm_req(peer_id, 0, ((5, 20.0),))
        # Terminal row: max_new_tokens=1 and end_id=1 matching raw logits peak.
        conn_bad = _make_llm_req(bad_id, 1, ((3, 1e100),), max_new_tokens=1, end_id=1)
        ex_conn._fetch_new_requests = Mock(return_value=[conn_peer, conn_bad])
        assert ex_conn._fetch_and_activate_new_requests() == [conn_peer, conn_bad]
        state_f = _sample_step(ex_conn, [conn_peer, conn_bad], [], default_peak_token=1)
        assert state_f.host is not None
        assert int(state_f.host.new_tokens[0, 0, 0]) == 5
        assert conn_bad.get_num_tokens(0) == 2
        assert ex_conn.active_requests == [conn_peer]
        assert ex_conn._kv_connector_failed is False
        assert connector_events == [("request_finished", bad_id, [10, 11])]
        assert bad_id in outstanding_saves
        assert bad_id not in freed_req_ids
        # Error response delivered immediately via _handle_responses while save retains pages.
        resps_f = ex_conn.await_responses(timeout=datetime.timedelta(seconds=0.5))
        err_f = [r for r in resps_f if r.has_error()]
        assert len(err_f) == 1 and err_f[0].request_id == bad_id
        assert "Embedding bias values must be finite" in err_f[0].error_msg
        # Once the connector finishes saving, terminating releases resources cleanly.
        outstanding_saves.remove(bad_id)
        ex_conn._terminate_request(conn_bad)
        assert bad_id in freed_req_ids

        if adp_mode:
            # Guard check: genuine _handle_errors with a pending DMA still trips _kv_connector_fail.
            dma_bad = _make_llm_req(803, 2, None)
            ex_conn.active_requests.append(dma_bad)
            outstanding_saves.add(803)
            with pytest.raises(RuntimeError, match="Process restart is required"):
                ex_conn._handle_errors("genuine DMA failure", requests=[dma_bad])
            assert ex_conn._kv_connector_failed is True

    # (F) Overlap control-action drain suppresses early first tokens for rejected bias requests
    # (even with terminal max_new_tokens=1 and EOS logits) so a streaming request receives ONLY
    # its bias error without a prior token sampled without its bias.
    ex_drain = _build_real_executor(
        vocab_size=16,
        enable_early_first_token_response=True,
        disable_overlap_scheduler=False,
    )
    stream_bad = _make_llm_req(901, 0, ((3, 1e100),), max_new_tokens=1, end_id=1, is_streaming=True)
    ex_drain._fetch_new_requests = Mock(return_value=[stream_bad])
    assert ex_drain._fetch_and_activate_new_requests() == [stream_bad]
    drain_sched = ScheduledRequests()
    drain_sched.context_requests_last_chunk = [stream_bad]
    ex_drain.sampler.setup_sampler_step(drain_sched)
    drain_logits = torch.zeros((1, 16), dtype=torch.float32, device="cuda")
    drain_logits[0, 1] = 5.0
    drain_state = ex_drain._sample_async(drain_sched, {"logits": drain_logits})
    assert drain_state is not None and drain_state.sampler_event is not None
    drain_state.sampler_event.synchronize()
    ex_drain.previous_batch = BatchState(
        sample_state=drain_state,
        scheduled_requests=drain_sched,
        iter_start_time=0.0,
    )
    ex_drain._retire_inflight_batch_for_control()
    drain_resps = ex_drain.await_responses(timeout=datetime.timedelta(seconds=0.5))
    req_901_resps = [r for r in drain_resps if r.request_id == 901]
    assert len(req_901_resps) == 1
    assert req_901_resps[0].has_error()
    assert "Embedding bias values must be finite" in req_901_resps[0].error_msg
    assert stream_bad.get_num_tokens(0) == 2
    assert ex_drain.active_requests == []

    # (G) Overlap cross-batch isolation: sampling batch 2 (with rejected req 22) while batch 1
    # (peer req 21) is still in previous_batch MUST NOT expose req 22's rejection to batch 1's
    # global _handle_responses sweep; req 22 is only published when batch 2's update_requests runs,
    # so the KV-moving connector still observes req 22's live non-empty V2 KV pages [10, 11].
    ov_freed: set[int] = set()
    ov_events: list[tuple[str, int, list[int]]] = []
    ov_saves: set[int] = set()

    def _ov_record_free(req: LlmRequest):
        ov_freed.add(req.py_request_id)
        ov_events.append(("free_resources", req.py_request_id, []))

    with monkeypatch.context() as mp:
        mp.setattr(executor_module, "has_state_layers", lambda _mgr: False)
        mp.setattr(
            executor_module,
            "build_kv_cache_layout_v2",
            lambda _mgr: SimpleNamespace(groups=[SimpleNamespace(window_size=None)]),
        )
        mp.setattr(PyExecutor, "_reject_non_gpu_cache_tiers", staticmethod(lambda _mgr: None))
        ex_ov = _build_real_executor(
            vocab_size=16,
            disable_overlap_scheduler=False,
            kv_manager=_make_fake_v2_kv(ov_freed),
            kv_connector_manager=_make_fake_moving_connector(
                adp_mode=False,
                accept_save=True,
                outstanding_saves=ov_saves,
                connector_events=ov_events,
            ),
            free_resources_fn=_ov_record_free,
        )
    ex_ov.async_transfer_manager = SimpleNamespace(
        start_transfer=lambda req: ov_saves.add(req.py_request_id),
        requests_in_transfer=lambda: set(ov_saves),
        is_transfer_active=lambda req: req.py_request_id in ov_saves,
        try_terminate_request=lambda req: req.py_request_id in ov_saves,
    )
    req_21 = _make_llm_req(21, 0, ((5, 20.0),))
    req_22 = _make_llm_req(22, 1, ((3, 1e100),))
    ex_ov._fetch_new_requests = Mock(return_value=[req_21, req_22])
    assert ex_ov._fetch_and_activate_new_requests() == [req_21, req_22]

    # Batch 1 samples healthy peer req 21 and stays in previous_batch.
    sched_21 = ScheduledRequests()
    sched_21.context_requests_last_chunk = [req_21]
    ex_ov.sampler.setup_sampler_step(sched_21)
    logits_21 = torch.zeros((1, 16), dtype=torch.float32, device="cuda")
    logits_21[0, 1] = 5.0
    state_21 = ex_ov._sample_async(sched_21, {"logits": logits_21})
    assert state_21 is not None and state_21.sampler_event is not None
    state_21.sampler_event.synchronize()
    ex_ov.previous_batch = BatchState(
        sample_state=state_21, scheduled_requests=sched_21, iter_start_time=0.0
    )

    # Batch 2 samples rejected req 22 BEFORE Batch 1 is consumed (overlap loop order).
    sched_22 = ScheduledRequests()
    sched_22.context_requests_last_chunk = [req_22]
    ex_ov.sampler.setup_sampler_step(sched_22)
    logits_22 = torch.zeros((1, 16), dtype=torch.float32, device="cuda")
    logits_22[0, 1] = 5.0
    state_22 = ex_ov._sample_async(sched_22, {"logits": logits_22})
    assert state_22 is not None and state_22.sampler_event is not None
    state_22.sampler_event.synchronize()
    # Rejection MUST remain in state_22.host until batch 2's update_requests runs.
    assert getattr(req_22, "_embedding_bias_rejected_error", None) is None

    # Processing Batch 1 must NOT retire, error, or free req 22.
    ex_ov._update_requests(state_21, ex_ov.resource_manager)
    ex_ov._send_kv_async(sched_21.all_requests())
    ex_ov._process_previous_batch()
    assert req_22 in ex_ov.active_requests
    assert 22 not in ov_freed
    assert ov_events == []
    assert ex_ov.await_responses(timeout=datetime.timedelta(seconds=0.05)) == []

    # Now consuming Batch 2 publishes req 22's rejection, offers live pages [10, 11], and emits error.
    ex_ov.previous_batch = BatchState(
        sample_state=state_22, scheduled_requests=sched_22, iter_start_time=0.0
    )
    ex_ov._update_requests(state_22, ex_ov.resource_manager)
    ex_ov._send_kv_async(sched_22.all_requests())
    ex_ov._process_previous_batch()
    assert ov_events == [("request_finished", 22, [10, 11])]
    assert 22 in ov_saves and 22 not in ov_freed
    assert ex_ov.active_requests == [req_21]
    ov_resps = [
        r
        for r in ex_ov.await_responses(timeout=datetime.timedelta(seconds=0.5))
        if not isinstance(r, list)
    ]
    assert len(ov_resps) == 1 and ov_resps[0].request_id == 22 and ov_resps[0].has_error()
    ov_saves.remove(22)
    ex_ov._terminate_request(req_22)
    assert 22 in ov_freed

    # (H) Rejected generation-first context-only request must notify waiting generation peers of
    # failure and NEVER enter respond_and_send_async / pack_aux (which would pack the last prompt
    # token [23] as first_gen_tokens), while still offering valid prefilled KV pages to a connector.
    from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequestType
    from tensorrt_llm.disaggregated_params import DisaggregatedParams, DisaggScheduleStyle

    disagg_freed: set[int] = set()
    disagg_conn_events: list[tuple[str, int, list[int]]] = []
    disagg_conn_saves: set[int] = set()
    sent_ctx_rids: list[int] = []
    failed_peer_notifs: list[tuple[int, bool]] = []
    cancelled_ctx_rids: list[int] = []

    fake_sender = SimpleNamespace(
        send_cancel_to_receivers=lambda rid, *, failure=False: failed_peer_notifs.append(
            (rid, failure)
        ),
    )
    fake_transceiver = SimpleNamespace(
        _transfer_worker=SimpleNamespace(_sender=fake_sender),
        _fp4_mla_bridge_enabled=False,
        pipeline_transfer_enabled=False,
        kv_transfer_timeout_ms=None,
        has_retired_send_session=lambda _req: False,
        has_inflight_transfer=lambda _req: False,
        supports_no_context_gen_cancellation=lambda _req: False,
        supports_idle_request_cancellation=lambda _req: False,
        respond_and_send_async=lambda req: sent_ctx_rids.append(req.py_request_id),
        cancel_request=lambda req: cancelled_ctx_rids.append(req.py_request_id) or True,
        check_context_transfer_status=lambda *_a, **_kw: SimpleNamespace(
            completed_request_ids=[],
            error_request_ids=[],
            cancelled_request_ids=[],
            backend_failed_request_ids=[],
        ),
    )
    with monkeypatch.context() as mp:
        mp.setattr(executor_module, "has_state_layers", lambda _mgr: False)
        mp.setattr(
            executor_module,
            "build_kv_cache_layout_v2",
            lambda _mgr: SimpleNamespace(groups=[SimpleNamespace(window_size=None)]),
        )
        mp.setattr(PyExecutor, "_reject_non_gpu_cache_tiers", staticmethod(lambda _mgr: None))
        ex_disagg = _build_real_executor(
            vocab_size=16,
            kv_manager=_make_fake_v2_kv(disagg_freed),
            kv_connector_manager=_make_fake_moving_connector(
                adp_mode=False,
                accept_save=True,
                outstanding_saves=disagg_conn_saves,
                connector_events=disagg_conn_events,
            ),
            free_resources_fn=lambda req: disagg_freed.add(req.py_request_id),
        )
    ex_disagg.kv_cache_transceiver = fake_transceiver
    disagg_transfers: dict[int, LlmRequest] = {}
    ex_disagg.async_transfer_manager = SimpleNamespace(
        start_transfer=lambda req: (
            disagg_conn_saves.add(req.py_request_id),
            disagg_transfers.__setitem__(req.py_request_id, req),
        ),
        requests_in_transfer=lambda: dict(disagg_transfers),
        is_transfer_active=lambda req: req.py_request_id in disagg_conn_saves,
        try_terminate_request=lambda req: req.py_request_id in disagg_conn_saves,
        should_store_blocks=False,
    )
    ex_disagg._disagg_coordinator = None
    ctx_ok = LlmRequest(
        request_id=951,
        max_new_tokens=1,
        input_tokens=[11, 13],
        sampling_config=SamplingConfig(SamplingParams()._get_sampling_config()),
        seq_slot=0,
        is_streaming=False,
        llm_request_type=LlmRequestType.LLMREQUEST_TYPE_CONTEXT_ONLY,
        embedding_bias=((5, 20.0),),
    )
    ctx_ok.py_disaggregated_params = DisaggregatedParams(
        request_type="context_only",
        schedule_style=DisaggScheduleStyle.GENERATION_FIRST,
        disagg_request_id=9901,
    )
    ctx_bad = LlmRequest(
        request_id=952,
        max_new_tokens=1,
        input_tokens=[17, 23],
        sampling_config=SamplingConfig(SamplingParams()._get_sampling_config()),
        seq_slot=1,
        is_streaming=False,
        llm_request_type=LlmRequestType.LLMREQUEST_TYPE_CONTEXT_ONLY,
        embedding_bias=((3, 1e100),),
    )
    ctx_bad.py_disaggregated_params = DisaggregatedParams(
        request_type="context_only",
        schedule_style=DisaggScheduleStyle.GENERATION_FIRST,
        disagg_request_id=9902,
    )
    ex_disagg._fetch_new_requests = Mock(return_value=[ctx_ok, ctx_bad])
    assert ex_disagg._fetch_and_activate_new_requests() == [ctx_ok, ctx_bad]
    # Run the real post-forward sequence: _sample_async (while CONTEXT_INIT), then
    # _update_request_states (advancing to GENERATION_IN_PROGRESS / is_context_finished),
    # _update_requests, _send_kv_async, and _handle_responses.
    disagg_sched = ScheduledRequests()
    disagg_sched.context_requests_last_chunk = [ctx_ok, ctx_bad]
    ex_disagg.sampler.setup_sampler_step(disagg_sched)
    disagg_logits = torch.zeros((2, 16), dtype=torch.float32, device="cuda")
    disagg_logits[:, 1] = 5.0
    disagg_state = ex_disagg._sample_async(disagg_sched, {"logits": disagg_logits})
    assert disagg_state is not None and disagg_state.sampler_event is not None
    disagg_state.sampler_event.synchronize()
    ex_disagg._update_request_states(disagg_sched)
    ex_disagg._update_requests(disagg_state, ex_disagg.resource_manager)
    ex_disagg._send_kv_async(disagg_sched.all_requests())
    ex_disagg._handle_responses(emit_first_iter=False)
    # Healthy ctx_ok sent its KV handoff; rejected ctx_bad NEVER entered respond_and_send_async,
    # NEVER packed last prompt token 23, notified waiting generation peer 9902 with failure=True,
    # called cancel_request, AND still offered its valid prefilled KV pages [10, 11] to connector.
    assert sent_ctx_rids == [951]
    assert failed_peer_notifs == [(9902, True)]
    assert cancelled_ctx_rids == [952]
    assert ctx_bad.get_num_tokens(0) == 2
    assert ("request_finished", 952, [10, 11]) in disagg_conn_events
    disagg_resps = ex_disagg.await_responses(timeout=datetime.timedelta(seconds=0.5))
    disagg_errs = [r for r in disagg_resps if not isinstance(r, list) and r.has_error()]
    assert len(disagg_errs) == 1 and disagg_errs[0].request_id == 952
    assert "Embedding bias values must be finite" in disagg_errs[0].error_msg

    # (I) Pipelined context-only request with BOTH an intermediate disagg send STILL IN FLIGHT
    # (cancel_request returns False) AND a KV-moving connector whose save OUTLIVES the disagg send:
    # using the real refcounted AsyncTransferManager, no token is handed off, connector sees live
    # V2 pages [10, 11], exactly one error is returned, and pages are released ONLY AFTER BOTH the
    # disagg send AND the connector save settle (exactly once).
    from tensorrt_llm._torch.disaggregation.orchestration.transfer_manager import (
        AsyncTransferManager,
    )

    pipe_free_counts: dict[int, int] = {}
    pipe_freed_set: set[int] = set()
    pipe_sent_rids: list[int] = []
    pipe_peer_notifs: list[tuple[int, bool]] = []
    pipe_conn_events: list[tuple[str, int, list[int]]] = []
    pipe_conn_saves: set[int] = set()
    pipe_inflight: set[int] = {961}
    pipe_reap_cancelled: list[int] = []

    def _pipe_record_free(req: LlmRequest) -> None:
        pipe_freed_set.add(req.py_request_id)
        pipe_free_counts[req.py_request_id] = pipe_free_counts.get(req.py_request_id, 0) + 1

    pipe_sender = SimpleNamespace(
        send_cancel_to_receivers=lambda rid, *, failure=False: pipe_peer_notifs.append(
            (rid, failure)
        ),
    )
    pipe_transceiver = SimpleNamespace(
        _transfer_worker=SimpleNamespace(_sender=pipe_sender),
        _fp4_mla_bridge_enabled=False,
        pipeline_transfer_enabled=True,
        kv_transfer_timeout_ms=None,
        has_retired_send_session=lambda _req: False,
        has_inflight_transfer=lambda req: req.py_request_id in pipe_inflight,
        supports_no_context_gen_cancellation=lambda _req: False,
        supports_idle_request_cancellation=lambda _req: False,
        respond_and_send_async=lambda req: pipe_sent_rids.append(req.py_request_id),
        cancel_request=lambda req: req.py_request_id not in pipe_inflight,
        check_context_transfer_status=lambda *_a, **_kw: SimpleNamespace(
            completed_request_ids=[],
            error_request_ids=[],
            cancelled_request_ids=list(pipe_reap_cancelled),
            backend_failed_request_ids=[],
        ),
    )
    with monkeypatch.context() as mp:
        mp.setattr(executor_module, "has_state_layers", lambda _mgr: False)
        mp.setattr(
            executor_module,
            "build_kv_cache_layout_v2",
            lambda _mgr: SimpleNamespace(groups=[SimpleNamespace(window_size=None)]),
        )
        mp.setattr(PyExecutor, "_reject_non_gpu_cache_tiers", staticmethod(lambda _mgr: None))
        ex_pipe = _build_real_executor(
            vocab_size=16,
            kv_manager=_make_fake_v2_kv(pipe_freed_set),
            kv_connector_manager=_make_fake_moving_connector(
                adp_mode=False,
                accept_save=True,
                outstanding_saves=pipe_conn_saves,
                connector_events=pipe_conn_events,
            ),
            free_resources_fn=_pipe_record_free,
        )
    ex_pipe.model_engine.attn_runtime_features = SimpleNamespace(chunked_prefill=True)
    ex_pipe.kv_cache_transceiver = pipe_transceiver
    ex_pipe.async_transfer_manager = AsyncTransferManager(
        ex_pipe.resource_manager, should_store_blocks=False
    )
    ex_pipe._disagg_coordinator = None
    ctx_pipe = LlmRequest(
        request_id=961,
        max_new_tokens=1,
        input_tokens=[17, 23],
        sampling_config=SamplingConfig(SamplingParams()._get_sampling_config()),
        seq_slot=0,
        is_streaming=False,
        llm_request_type=LlmRequestType.LLMREQUEST_TYPE_CONTEXT_ONLY,
        embedding_bias=((3, 1e100),),
    )
    ctx_pipe.py_disaggregated_params = DisaggregatedParams(
        request_type="context_only",
        schedule_style=DisaggScheduleStyle.GENERATION_FIRST,
        disagg_request_id=9903,
    )
    ex_pipe._fetch_new_requests = Mock(return_value=[ctx_pipe])
    assert ex_pipe._fetch_and_activate_new_requests() == [ctx_pipe]
    pipe_sched = ScheduledRequests()
    pipe_sched.context_requests_last_chunk = [ctx_pipe]
    ex_pipe.sampler.setup_sampler_step(pipe_sched)
    pipe_logits = torch.zeros((1, 16), dtype=torch.float32, device="cuda")
    pipe_logits[0, 1] = 5.0
    pipe_state = ex_pipe._sample_async(pipe_sched, {"logits": pipe_logits})
    assert pipe_state is not None and pipe_state.sampler_event is not None
    pipe_state.sampler_event.synchronize()
    ex_pipe._update_request_states(pipe_sched)
    ex_pipe._update_requests(pipe_state, ex_pipe.resource_manager)
    ex_pipe._send_kv_async(pipe_sched.all_requests())
    ex_pipe._handle_responses(emit_first_iter=False)

    # No token handed off, peer notified once, connector offered live V2 pages [10, 11],
    # two independent AsyncTransferManager claims held (disagg send + connector save),
    # exactly one error returned, and pages NOT released yet.
    assert pipe_sent_rids == []
    assert pipe_peer_notifs == [(9903, True)]
    assert ctx_pipe.get_num_tokens(0) == 2
    assert pipe_conn_events == [("request_finished", 961, [10, 11])]
    assert ex_pipe.async_transfer_manager._request_transfer_metadata[961].counter == 2
    assert pipe_free_counts.get(961, 0) == 0
    assert ex_pipe.active_requests == []
    pipe_resps = [
        r
        for r in ex_pipe.await_responses(timeout=datetime.timedelta(seconds=0.5))
        if not isinstance(r, list)
    ]
    assert len(pipe_resps) == 1 and pipe_resps[0].request_id == 961 and pipe_resps[0].has_error()
    assert "Embedding bias values must be finite" in pipe_resps[0].error_msg

    # Disagg send settles FIRST; connector save still owns a claim, so pages stay pinned.
    pipe_inflight.clear()
    pipe_reap_cancelled.append(961)
    ex_pipe.disagg.reap_context_sends(0)
    pipe_reap_cancelled.clear()
    assert ex_pipe.async_transfer_manager._request_transfer_metadata[961].counter == 1
    assert pipe_free_counts.get(961, 0) == 0

    # Connector save settles SECOND; last claim drops to 0 and pages are released exactly once.
    ex_pipe._release_transfer(ctx_pipe)
    assert 961 not in ex_pipe.async_transfer_manager.requests_in_transfer()
    assert pipe_free_counts == {961: 1}
    ex_pipe._sweep_transfer_held_failures()
    ex_pipe._handle_responses(emit_first_iter=False)
    assert pipe_free_counts == {961: 1}
    assert ex_pipe.await_responses(timeout=datetime.timedelta(seconds=0.05)) == []

    # (J) Rejected non-layerwise C++ context-first request with NO submitted send:
    # C++ cancel_request returns False when nothing is queued (dataTransceiver.cpp:498) and
    # has_inflight_transfer is False; the executor must NOT retry indefinitely, and must return
    # exactly one error and release pages exactly once.
    cpp_free_counts: dict[int, int] = {}
    cpp_sent_rids: list[int] = []
    cpp_cancel_calls = 0

    def _cpp_cancel_no_entry(_req: LlmRequest) -> bool:
        nonlocal cpp_cancel_calls
        cpp_cancel_calls += 1
        return False

    cpp_transceiver = SimpleNamespace(
        _fp4_mla_bridge_enabled=False,
        pipeline_transfer_enabled=False,
        kv_transfer_timeout_ms=None,
        has_retired_send_session=lambda _req: False,
        has_inflight_transfer=lambda _req: False,
        supports_no_context_gen_cancellation=lambda _req: False,
        supports_idle_request_cancellation=lambda _req: False,
        respond_and_send_async=lambda req: cpp_sent_rids.append(req.py_request_id),
        cancel_request=_cpp_cancel_no_entry,
        check_context_transfer_status=lambda *_a, **_kw: SimpleNamespace(
            completed_request_ids=[],
            error_request_ids=[],
            cancelled_request_ids=[],
            backend_failed_request_ids=[],
        ),
    )
    ex_cpp = _build_real_executor(
        vocab_size=16,
        free_resources_fn=lambda req: cpp_free_counts.__setitem__(
            req.py_request_id, cpp_free_counts.get(req.py_request_id, 0) + 1
        ),
    )
    ex_cpp.kv_cache_transceiver = cpp_transceiver
    ex_cpp.async_transfer_manager = AsyncTransferManager(
        ex_cpp.resource_manager, should_store_blocks=False
    )
    ex_cpp._disagg_coordinator = None
    ctx_cpp = LlmRequest(
        request_id=971,
        max_new_tokens=1,
        input_tokens=[17, 23],
        sampling_config=SamplingConfig(SamplingParams()._get_sampling_config()),
        seq_slot=0,
        is_streaming=False,
        llm_request_type=LlmRequestType.LLMREQUEST_TYPE_CONTEXT_ONLY,
        embedding_bias=((3, 1e100),),
    )
    ctx_cpp.py_disaggregated_params = DisaggregatedParams(
        request_type="context_only",
        schedule_style=DisaggScheduleStyle.CONTEXT_FIRST,
        disagg_request_id=9904,
    )
    ex_cpp._fetch_new_requests = Mock(return_value=[ctx_cpp])
    assert ex_cpp._fetch_and_activate_new_requests() == [ctx_cpp]
    cpp_sched = ScheduledRequests()
    cpp_sched.context_requests_last_chunk = [ctx_cpp]
    ex_cpp.sampler.setup_sampler_step(cpp_sched)
    cpp_logits = torch.zeros((1, 16), dtype=torch.float32, device="cuda")
    cpp_logits[0, 1] = 5.0
    cpp_state = ex_cpp._sample_async(cpp_sched, {"logits": cpp_logits})
    assert cpp_state is not None and cpp_state.sampler_event is not None
    cpp_state.sampler_event.synchronize()
    ex_cpp._update_request_states(cpp_sched)
    ex_cpp._update_requests(cpp_state, ex_cpp.resource_manager)
    ex_cpp._send_kv_async(cpp_sched.all_requests())
    ex_cpp._handle_responses(emit_first_iter=False)

    assert cpp_sent_rids == []
    assert cpp_cancel_calls == 1
    assert ctx_cpp.get_num_tokens(0) == 2
    assert ex_cpp.active_requests == []
    assert ex_cpp._held_transfer_failures() == {}
    assert ex_cpp.async_transfer_manager.requests_in_transfer() == {}
    assert cpp_free_counts == {971: 1}
    cpp_resps = [
        r
        for r in ex_cpp.await_responses(timeout=datetime.timedelta(seconds=0.5))
        if not isinstance(r, list)
    ]
    assert len(cpp_resps) == 1 and cpp_resps[0].request_id == 971 and cpp_resps[0].has_error()
    assert "Embedding bias values must be finite" in cpp_resps[0].error_msg
    ex_cpp._sweep_transfer_held_failures()
    ex_cpp._handle_responses(emit_first_iter=False)
    assert cpp_free_counts == {971: 1}
    assert ex_cpp.await_responses(timeout=datetime.timedelta(seconds=0.05)) == []

    # (K) Same-pass cancellation settlement on the FIRST poll inside _send_kv_async WITH the
    # production KvCacheConnectorManager (accepting save, which sets req.state to
    # DISAGG_CONTEXT_TRANS_IN_PROGRESS), real AsyncTransferManager, and real
    # DisaggTransferCoordinator: reaping the cancelled disagg send releases ONLY the send claim
    # (counter 2 -> 1), NEVER invokes native context response creation (context_phase_params stays
    # None), delivers exactly ONE bias error in _handle_responses, keeps pages pinned until the
    # connector save completes, and frees pages exactly ONCE after the connector finishes.
    from tensorrt_llm._torch.pyexecutor.connectors.kv_cache_connector import KvCacheConnectorManager

    k_free_counts: dict[int, int] = {}
    k_freed_set: set[int] = set()
    k_sent_rids: list[int] = []
    k_peer_notifs: list[tuple[int, bool]] = []
    k_conn_finished: list[tuple[int, list[list[int]]]] = []
    k_conn_ready_saves: list[int] = []
    k_inflight: set[int] = {981}
    k_reap_cancelled: list[int] = []

    def _k_record_free(req: LlmRequest) -> None:
        k_freed_set.add(req.py_request_id)
        k_free_counts[req.py_request_id] = k_free_counts.get(req.py_request_id, 0) + 1

    def _k_cancel(req: LlmRequest) -> bool:
        if req.py_request_id in k_inflight:
            # Deferred for rank agreement: cancel returns False, and the very next poll inside
            # the same _send_kv_async call reports the cancelled send settled.
            k_inflight.discard(req.py_request_id)
            k_reap_cancelled.append(req.py_request_id)
            return False
        return True

    def _k_poll(*_a, **_kw):
        settled = list(k_reap_cancelled)
        k_reap_cancelled.clear()
        return SimpleNamespace(
            completed_request_ids=[],
            error_request_ids=[],
            cancelled_request_ids=settled,
            backend_failed_request_ids=[],
        )

    k_worker = SimpleNamespace(
        capacity_only=False,
        register_kv_cache_layout=Mock(),
        get_finished=lambda _saving, _loading: (list(k_conn_ready_saves), []),
    )
    k_scheduler = SimpleNamespace(
        request_finished_by_layer_group=lambda req, groups: (
            k_conn_finished.append((req.py_request_id, [list(g) for g in groups])) or True
        ),
        wait_for_initialization=lambda: None,
    )
    k_conn_mgr = KvCacheConnectorManager(k_worker, scheduler=k_scheduler)
    k_sender = SimpleNamespace(
        send_cancel_to_receivers=lambda rid, *, failure=False: k_peer_notifs.append((rid, failure)),
    )
    k_transceiver = SimpleNamespace(
        _transfer_worker=SimpleNamespace(_sender=k_sender),
        _fp4_mla_bridge_enabled=False,
        pipeline_transfer_enabled=True,
        kv_transfer_timeout_ms=None,
        has_retired_send_session=lambda _req: False,
        has_inflight_transfer=lambda req: req.py_request_id in k_inflight,
        supports_no_context_gen_cancellation=lambda _req: False,
        supports_idle_request_cancellation=lambda _req: False,
        respond_and_send_async=lambda req: k_sent_rids.append(req.py_request_id),
        cancel_request=_k_cancel,
        check_context_transfer_status=_k_poll,
    )
    with monkeypatch.context() as mp:
        mp.setattr(executor_module, "has_state_layers", lambda _mgr: False)
        mp.setattr(
            executor_module,
            "build_kv_cache_layout_v2",
            lambda _mgr: SimpleNamespace(groups=[SimpleNamespace(window_size=None)]),
        )
        mp.setattr(PyExecutor, "_reject_non_gpu_cache_tiers", staticmethod(lambda _mgr: None))
        ex_k = _build_real_executor(
            vocab_size=16,
            kv_manager=_make_fake_v2_kv(k_freed_set),
            kv_connector_manager=k_conn_mgr,
            free_resources_fn=_k_record_free,
        )
    ex_k.model_engine.attn_runtime_features = SimpleNamespace(chunked_prefill=True)
    ex_k.kv_cache_transceiver = k_transceiver
    ex_k.async_transfer_manager = AsyncTransferManager(
        ex_k.resource_manager, should_store_blocks=False
    )
    ex_k._disagg_coordinator = None
    ctx_k = LlmRequest(
        request_id=981,
        max_new_tokens=1,
        input_tokens=[17, 23],
        sampling_config=SamplingConfig(SamplingParams()._get_sampling_config()),
        seq_slot=0,
        is_streaming=False,
        llm_request_type=LlmRequestType.LLMREQUEST_TYPE_CONTEXT_ONLY,
        embedding_bias=((3, 1e100),),
    )
    ctx_k.py_disaggregated_params = DisaggregatedParams(
        request_type="context_only",
        schedule_style=DisaggScheduleStyle.GENERATION_FIRST,
        disagg_request_id=981,
    )
    ex_k._fetch_new_requests = Mock(return_value=[ctx_k])
    assert ex_k._fetch_and_activate_new_requests() == [ctx_k]
    k_sched = ScheduledRequests()
    k_sched.context_requests_last_chunk = [ctx_k]
    ex_k.sampler.setup_sampler_step(k_sched)
    k_logits = torch.zeros((1, 16), dtype=torch.float32, device="cuda")
    k_logits[0, 1] = 5.0
    k_state = ex_k._sample_async(k_sched, {"logits": k_logits})
    assert k_state is not None and k_state.sampler_event is not None
    k_state.sampler_event.synchronize()
    ex_k._update_request_states(k_sched)
    ex_k._update_requests(k_state, ex_k.resource_manager)
    from tensorrt_llm._torch.disaggregation.orchestration import coordinator as coord_module

    k_prepare_resp = Mock(side_effect=AssertionError("reaper must not create context response"))
    with monkeypatch.context() as mp:
        mp.setattr(coord_module, "prepare_response", k_prepare_resp)
        ex_k._send_kv_async(k_sched.all_requests())
    k_prepare_resp.assert_not_called()

    # Send settled on the first poll inside _send_kv_async, while the real KvCacheConnectorManager
    # accepted the save and set state=DISAGG_CONTEXT_TRANS_IN_PROGRESS: no normal response was
    # created (context_phase_params remains None), the send's claim dropped 2 -> 1, and req 981
    # stays active for _handle_responses to deliver the bias error.
    assert k_sent_rids == []
    assert k_peer_notifs == [(981, True)]
    assert k_conn_finished == [(981, [[10, 11]])]
    assert ctx_k.context_phase_params is None
    assert ctx_k.state == LlmRequestState.DISAGG_CONTEXT_TRANS_IN_PROGRESS
    assert ex_k.async_transfer_manager._request_transfer_metadata[981].counter == 1
    assert ex_k._pending_transfer_responses == []
    assert ex_k.active_requests == [ctx_k]
    assert k_free_counts.get(981, 0) == 0

    ex_k._handle_responses(emit_first_iter=False)
    assert ex_k.active_requests == []
    assert k_free_counts.get(981, 0) == 0
    k_resps = [
        r
        for r in ex_k.await_responses(timeout=datetime.timedelta(seconds=0.5))
        if not isinstance(r, list)
    ]
    assert len(k_resps) == 1 and k_resps[0].request_id == 981 and k_resps[0].has_error()
    assert "Embedding bias values must be finite" in k_resps[0].error_msg
    assert "kv cache transfer" not in k_resps[0].error_msg.lower()

    # Now the real connector finishes its save: last claim drops 1 -> 0 and pages free exactly once.
    k_conn_ready_saves.append(981)
    ex_k._kv_connector_terminate_requests()
    assert ex_k.async_transfer_manager.requests_in_transfer() == {}
    assert ex_k.disagg._context_cancellation_drains == set()
    assert k_free_counts == {981: 1}
    ex_k.disagg.reap_context_sends(0)
    ex_k._handle_responses(emit_first_iter=False)
    assert k_free_counts == {981: 1}
    assert ex_k.await_responses(timeout=datetime.timedelta(seconds=0.05)) == []

    # (L) Same-pass cancellation settlement on the FIRST poll inside _send_kv_async WITHOUT a
    # connector claim (for both pure cancelled_request_ids and owned_cancelled / error_request_ids):
    # the reaper drops the last transfer claim without replacing the stored bias error with a
    # generic KV-transfer failure, and _handle_responses emits exactly ONE bias error and releases
    # pages exactly ONCE.
    for l_idx, (l_req_id, report_in_error) in enumerate(((991, False), (992, True))):
        l_free_counts: dict[int, int] = {}
        l_sent_rids: list[int] = []
        l_peer_notifs: list[tuple[int, bool]] = []
        l_inflight: set[int] = {l_req_id}
        l_reap_ids: list[int] = []

        def _make_l_cancel(inflight_set: set[int], reap_list: list[int]):
            def _l_cancel(req: LlmRequest) -> bool:
                if req.py_request_id in inflight_set:
                    inflight_set.discard(req.py_request_id)
                    reap_list.append(req.py_request_id)
                    return False
                return True

            return _l_cancel

        def _make_l_poll(reap_list: list[int], as_error: bool):
            def _l_poll(*_a, **_kw):
                settled = list(reap_list)
                reap_list.clear()
                return SimpleNamespace(
                    completed_request_ids=[],
                    error_request_ids=settled if as_error else [],
                    cancelled_request_ids=settled,
                    backend_failed_request_ids=[],
                )

            return _l_poll

        l_sender = SimpleNamespace(
            send_cancel_to_receivers=lambda rid, *, failure=False, out=l_peer_notifs: out.append(
                (rid, failure)
            ),
        )
        l_transceiver = SimpleNamespace(
            _transfer_worker=SimpleNamespace(_sender=l_sender),
            _fp4_mla_bridge_enabled=False,
            pipeline_transfer_enabled=True,
            kv_transfer_timeout_ms=None,
            has_retired_send_session=lambda _req: False,
            has_inflight_transfer=lambda req, s=l_inflight: req.py_request_id in s,
            supports_no_context_gen_cancellation=lambda _req: False,
            supports_idle_request_cancellation=lambda _req: False,
            respond_and_send_async=lambda req, out=l_sent_rids: out.append(req.py_request_id),
            cancel_request=_make_l_cancel(l_inflight, l_reap_ids),
            check_context_transfer_status=_make_l_poll(l_reap_ids, report_in_error),
        )
        ex_l = _build_real_executor(
            vocab_size=16,
            free_resources_fn=lambda req, fc=l_free_counts: fc.__setitem__(
                req.py_request_id, fc.get(req.py_request_id, 0) + 1
            ),
        )
        ex_l.model_engine.attn_runtime_features = SimpleNamespace(chunked_prefill=True)
        ex_l.kv_cache_transceiver = l_transceiver
        ex_l.async_transfer_manager = AsyncTransferManager(
            ex_l.resource_manager, should_store_blocks=False
        )
        ex_l._disagg_coordinator = None
        ctx_l = LlmRequest(
            request_id=l_req_id,
            max_new_tokens=1,
            input_tokens=[17, 23],
            sampling_config=SamplingConfig(SamplingParams()._get_sampling_config()),
            seq_slot=l_idx,
            is_streaming=False,
            llm_request_type=LlmRequestType.LLMREQUEST_TYPE_CONTEXT_ONLY,
            embedding_bias=((3, 1e100),),
        )
        ctx_l.py_disaggregated_params = DisaggregatedParams(
            request_type="context_only",
            schedule_style=DisaggScheduleStyle.GENERATION_FIRST,
            disagg_request_id=l_req_id,
        )
        ex_l._fetch_new_requests = Mock(return_value=[ctx_l])
        assert ex_l._fetch_and_activate_new_requests() == [ctx_l]
        l_sched = ScheduledRequests()
        l_sched.context_requests_last_chunk = [ctx_l]
        ex_l.sampler.setup_sampler_step(l_sched)
        l_logits = torch.zeros((1, 16), dtype=torch.float32, device="cuda")
        l_logits[0, 1] = 5.0
        l_state = ex_l._sample_async(l_sched, {"logits": l_logits})
        assert l_state is not None and l_state.sampler_event is not None
        l_state.sampler_event.synchronize()
        ex_l._update_request_states(l_sched)
        ex_l._update_requests(l_state, ex_l.resource_manager)
        l_prepare_resp = Mock(side_effect=AssertionError("reaper must not create context response"))
        with monkeypatch.context() as mp:
            mp.setattr(coord_module, "prepare_response", l_prepare_resp)
            ex_l._send_kv_async(l_sched.all_requests())
        l_prepare_resp.assert_not_called()

        # Last claim dropped inside _send_kv_async without triggering a generic KV-transfer error
        # or creating a normal context response; req remains active for _handle_responses.
        assert l_sent_rids == []
        assert l_peer_notifs == [(l_req_id, True)]
        assert ctx_l.context_phase_params is None
        assert ex_l.async_transfer_manager.requests_in_transfer() == {}
        assert ex_l._pending_transfer_responses == []
        assert ex_l.active_requests == [ctx_l]
        assert l_free_counts.get(l_req_id, 0) == 0

        ex_l._handle_responses(emit_first_iter=False)
        assert ex_l.active_requests == []
        assert ex_l.disagg._context_cancellation_drains == set()
        assert l_free_counts == {l_req_id: 1}
        l_resps = [
            r
            for r in ex_l.await_responses(timeout=datetime.timedelta(seconds=0.5))
            if not isinstance(r, list)
        ]
        assert len(l_resps) == 1 and l_resps[0].request_id == l_req_id and l_resps[0].has_error()
        assert "Embedding bias values must be finite" in l_resps[0].error_msg
        assert "kv cache transfer" not in l_resps[0].error_msg.lower()
        ex_l.disagg.reap_context_sends(0)
        ex_l._handle_responses(emit_first_iter=False)
        assert l_free_counts == {l_req_id: 1}
        assert ex_l.await_responses(timeout=datetime.timedelta(seconds=0.05)) == []

    # (M) V1 KV cache manager with NO transceiver and the production KvCacheConnectorManager +
    # AsyncTransferManager:
    # - With partial reuse disabled (no independent block pin), _handle_responses sends the single
    #   bias error immediately and leaves teardown to connector completion (zero releases while the
    #   save is open, exactly one release after completion).
    # - With partial reuse enabled (blocks independently pinned via store_blocks_for_reuse), the
    #   intentionally pinned early-teardown path still tears down once in _handle_responses and
    #   unpins on connector completion without a second teardown.
    for m_req_id, partial_reuse in ((995, False), (996, True)):
        m_free_counts: dict[int, int] = {}
        m_freed_set: set[int] = set()
        m_conn_finished: list[tuple[int, list[int]]] = []
        m_conn_ready_saves: list[int] = []
        m_pinned: list[tuple[int, bool]] = []
        m_unpinned: list[list[int]] = []

        def _make_m_free(freed_set: set[int], free_counts: dict[int, int]):
            def _m_free(req: LlmRequest) -> None:
                freed_set.add(req.py_request_id)
                free_counts[req.py_request_id] = free_counts.get(req.py_request_id, 0) + 1

            return _m_free

        m_v1_kv = SimpleNamespace(
            is_estimating_kv_cache=False,
            event_buffer_max_size=0,
            enable_block_reuse=partial_reuse,
            enable_partial_reuse=partial_reuse,
            is_vswa=False,
            tokens_per_block=128,
            get_kv_cache_stats=lambda: SimpleNamespace(max_num_blocks=4),
            get_max_resource_count=lambda: 4,
            get_unique_primary_pool=lambda: torch.empty((1,), dtype=torch.float16),
            get_cache_indices=lambda req, fs=m_freed_set: []
            if req.py_request_id in fs
            else [10, 11],
            store_blocks_for_reuse=lambda req, pin, out=m_pinned: (
                out.append((req.py_request_id, pin)) or [10, 11]
            ),
            unpin_blocks_by_id=lambda block_ids, out=m_unpinned: out.append(list(block_ids)),
            try_complete_preemption=lambda _req: False,
        )
        m_worker = SimpleNamespace(
            capacity_only=False,
            register_kv_caches=Mock(),
            get_finished=lambda _saving, _loading, ready=m_conn_ready_saves: (list(ready), []),
        )
        m_scheduler = SimpleNamespace(
            request_finished=lambda req, block_ids, out=m_conn_finished: (
                out.append((req.py_request_id, list(block_ids))) or True
            ),
            wait_for_initialization=lambda: None,
        )
        m_conn_mgr = KvCacheConnectorManager(m_worker, scheduler=m_scheduler)
        with monkeypatch.context() as mp:
            mp.setattr(executor_module, "has_state_layers", lambda _mgr: False)
            ex_m = _build_real_executor(
                vocab_size=16,
                kv_manager=m_v1_kv,
                kv_connector_manager=m_conn_mgr,
                free_resources_fn=_make_m_free(m_freed_set, m_free_counts),
            )
        assert ex_m._is_kv_manager_v2 is False
        assert ex_m.kv_cache_transceiver is None
        assert ex_m.force_terminate_ctx_for_partial_reuse is partial_reuse
        assert ex_m.async_transfer_manager.should_store_blocks is partial_reuse

        req_m = _make_llm_req(m_req_id, 0, ((3, 1e100),), max_new_tokens=1, end_id=1)
        ex_m._fetch_new_requests = Mock(return_value=[req_m])
        assert ex_m._fetch_and_activate_new_requests() == [req_m]
        m_sched = ScheduledRequests()
        m_sched.context_requests_last_chunk = [req_m]
        ex_m.sampler.setup_sampler_step(m_sched)
        m_logits = torch.zeros((1, 16), dtype=torch.float32, device="cuda")
        m_logits[0, 1] = 5.0
        m_state = ex_m._sample_async(m_sched, {"logits": m_logits})
        assert m_state is not None and m_state.sampler_event is not None
        m_state.sampler_event.synchronize()
        ex_m._update_request_states(m_sched)
        ex_m._update_requests(m_state, ex_m.resource_manager)
        ex_m._send_kv_async(m_sched.all_requests())
        ex_m._handle_responses(emit_first_iter=False)

        assert m_conn_finished == [(m_req_id, [10, 11])]
        assert ex_m.active_requests == []
        assert m_req_id in ex_m.async_transfer_manager.requests_in_transfer()
        m_resps = [
            r
            for r in ex_m.await_responses(timeout=datetime.timedelta(seconds=0.5))
            if not isinstance(r, list)
        ]
        assert len(m_resps) == 1 and m_resps[0].request_id == m_req_id and m_resps[0].has_error()
        assert "Embedding bias values must be finite" in m_resps[0].error_msg
        if partial_reuse:
            assert m_pinned == [(m_req_id, True)]
            assert m_unpinned == []
            assert m_free_counts == {m_req_id: 1}
        else:
            assert m_pinned == []
            assert m_free_counts.get(m_req_id, 0) == 0

        # Connector finishes saving: release once (or unpin without double-teardown under partial reuse).
        m_conn_ready_saves.append(m_req_id)
        ex_m._kv_connector_terminate_requests()
        assert ex_m.async_transfer_manager.requests_in_transfer() == {}
        assert m_free_counts == {m_req_id: 1}
        if partial_reuse:
            assert m_unpinned == [[10, 11]]
        ex_m._kv_connector_terminate_requests()
        ex_m._handle_responses(emit_first_iter=False)
        assert m_free_counts == {m_req_id: 1}
        assert ex_m.await_responses(timeout=datetime.timedelta(seconds=0.05)) == []

    # 4. FP16 rounding-before-addition, midpoint tie-to-even, finite edge, and overflow rejection.
    fp16_cache = EmbeddingBiasCache(
        logit_dtype=torch.float16,
        vocab_size=16,
        max_seq_slots=4,
        device=torch.device("cuda"),
    )
    fp16_round = _mock_req(20, 0, ((0, 64.015625),))
    fp16_mid_bias = 1.0 + 2.0**-11 + 2.0**-35
    fp16_mid = _mock_req(21, 1, ((0, fp16_mid_bias),))
    fp16_edge = _mock_req(22, 2, ((2, 65505.0),))
    logits_fp16 = torch.full((3, 16), -100.0, dtype=torch.float16, device="cuda")
    logits_fp16[0, 0] = -64.0
    logits_fp16[0, 1] = 0.0078125
    logits_fp16[1, 0] = -1.0
    logits_fp16[1, 1] = 2.0**-11
    logits_fp16[2, :] = 0.0
    ref_fp16 = logits_fp16.clone()
    ref_fp16[0, 0] = ref_fp16[0, 0] + torch.tensor(
        64.015625, dtype=torch.float32, device="cuda"
    ).to(torch.float16)
    ref_fp16[1, 0] = ref_fp16[1, 0] + torch.tensor(
        fp16_mid_bias, dtype=torch.float32, device="cuda"
    ).to(torch.float16)
    ref_fp16[2, 2] = ref_fp16[2, 2] + torch.tensor(65505.0, dtype=torch.float32, device="cuda").to(
        torch.float16
    )
    fp16_cache.apply_bias(
        logits_fp16, [fp16_round, fp16_mid, fp16_edge], torch.tensor([1, 1, 1], dtype=torch.int32)
    )
    assert torch.equal(logits_fp16, ref_fp16)
    assert int(torch.argmax(logits_fp16[0]).item()) == 1
    assert int(torch.argmax(logits_fp16[1]).item()) == 1
    assert float(logits_fp16[2, 2]) == 65504.0

    for rid, bad_val in ((23, 65520.0), (24, 65519.9999999)):
        with pytest.raises(ValueError, match="Embedding bias values must be finite"):
            fp16_cache.apply_bias(
                torch.zeros((1, 16), dtype=torch.float16, device="cuda"),
                [_mock_req(rid, 3, ((2, bad_val),))],
                rows_1,
            )

    # 5. BF16 midpoint rounding and float32-max overflow rejection.
    bf16_cache = EmbeddingBiasCache(
        logit_dtype=torch.bfloat16,
        vocab_size=8,
        max_seq_slots=2,
        device=torch.device("cuda"),
    )
    bf16_mid_bias = 1.0 + 2.0**-8 + 2.0**-35
    logits_bf16 = torch.full((1, 8), -100.0, dtype=torch.bfloat16, device="cuda")
    logits_bf16[0, 0] = -1.0
    logits_bf16[0, 1] = 2.0**-8
    ref_bf16 = logits_bf16.clone()
    ref_bf16[0, 0] = ref_bf16[0, 0] + torch.tensor(
        bf16_mid_bias, dtype=torch.float32, device="cuda"
    ).to(torch.bfloat16)
    bf16_cache.apply_bias(logits_bf16, [_mock_req(30, 0, ((0, bf16_mid_bias),))], rows_1)
    assert torch.equal(logits_bf16, ref_bf16)
    assert int(torch.argmax(logits_bf16[0]).item()) == 1
    with pytest.raises(ValueError, match="Embedding bias values must be finite"):
        bf16_cache.apply_bias(
            torch.zeros((1, 8), dtype=torch.bfloat16, device="cuda"),
            [_mock_req(31, 1, ((0, float(torch.finfo(torch.float32).max)),))],
            rows_1,
        )

    # 6. FP64 full precision for both logits and sparse bias values (including non-FP32-representable
    # bias 1.0 + 2**-24 and large finite 1e100) while rejecting inf.
    fp64_cache = EmbeddingBiasCache(
        logit_dtype=torch.float64,
        vocab_size=8,
        max_seq_slots=4,
        device=torch.device("cuda"),
    )
    logits_fp64_int = torch.zeros((1, 8), dtype=torch.float64, device="cuda")
    logits_fp64_int[0, 0] = 16_777_217.0
    fp64_cache.apply_bias(logits_fp64_int, [_mock_req(40, 0, ((0, 2.0),))], rows_1)
    assert logits_fp64_int[0, 0].item() == 16_777_219.0

    non_f32_bias = 1.0 + 2.0**-24
    logits_fp64_prec = torch.full((1, 8), -100.0, dtype=torch.float64, device="cuda")
    logits_fp64_prec[0, 0] = -1.0
    logits_fp64_prec[0, 1] = 2.0**-25
    ref_fp64_prec = logits_fp64_prec.clone()
    ref_fp64_prec[0, 0] = ref_fp64_prec[0, 0] + torch.tensor(
        non_f32_bias, dtype=torch.float64, device="cuda"
    )
    fp64_cache.apply_bias(logits_fp64_prec, [_mock_req(41, 1, ((0, non_f32_bias),))], rows_1)
    assert torch.equal(logits_fp64_prec, ref_fp64_prec)
    assert int(torch.argmax(logits_fp64_prec[0]).item()) == 0

    logits_fp64_large = torch.zeros((1, 8), dtype=torch.float64, device="cuda")
    fp64_cache.apply_bias(logits_fp64_large, [_mock_req(42, 2, ((3, 1e100),))], rows_1)
    assert logits_fp64_large[0, 3].item() == 1e100

    with pytest.raises(ValueError, match="Embedding bias values must be finite"):
        fp64_cache.apply_bias(
            torch.zeros((1, 8), dtype=torch.float64, device="cuda"),
            [_mock_req(43, 3, ((3, float("inf")),))],
            rows_1,
        )


def test_embedding_bias_beam_search_alignment():
    """With max_beam_width > 1, apply_bias must cover all steps * beam_width rows per request."""
    vocab_size = 64
    sampler = TorchSampler(
        TorchSampler.Args(
            max_num_sequences=8,
            max_draft_len=0,
            max_total_draft_tokens=0,
            max_seq_len=32,
            max_beam_width=2,
        )
    )
    beam_sc = SamplingConfig(SamplingParams(best_of=2, use_beam_search=True)._get_sampling_config())

    ctx_req = LlmRequest(
        request_id=10,
        max_new_tokens=4,
        input_tokens=[1, 2],
        sampling_config=beam_sc,
        seq_slot=0,
        is_streaming=False,
        embedding_bias=((5, 10.0),),
    )

    def _make_gen_req(req_id: int, slot: int, bias: EmbeddingBias | None) -> LlmRequest:
        return LlmRequest(
            request_id=req_id,
            max_new_tokens=4,
            input_tokens=[1, 2],
            sampling_config=beam_sc,
            seq_slot=slot,
            is_streaming=False,
            embedding_bias=bias,
        )

    gen_a = _make_gen_req(11, 1, ((11, 10.0),))
    gen_b = _make_gen_req(12, 2, ((22, 10.0),))
    gen_u = _make_gen_req(13, 3, None)

    init_sched = ScheduledRequests()
    init_sched.context_requests_last_chunk = [gen_a, gen_b, gen_u]
    sampler.setup_sampler_step(init_sched)
    for req in (gen_a, gen_b, gen_u):
        req.state = LlmRequestState.GENERATION_IN_PROGRESS
        req.add_new_tokens([3, 4])

    scheduled = ScheduledRequests()
    scheduled.context_requests_last_chunk = [ctx_req]
    scheduled.generation_requests = [gen_a, gen_b, gen_u]
    sampler.setup_sampler_step(scheduled)

    # Row layout in logits: [ctx, gen_a_beam0, gen_a_beam1, gen_b_beam0, gen_b_beam1, gen_u_beam0, gen_u_beam1].
    logits = torch.zeros((7, vocab_size), dtype=torch.float32, device="cuda")
    expected = torch.zeros_like(logits)
    expected[0, 5] = 10.0
    expected[1:3, 11] = 10.0
    expected[3:5, 22] = 10.0

    # Exercise TorchSampler._prepare_requests_metadata + apply_bias call path directly via sample_async.
    state = sampler.sample_async(
        scheduled,
        model_outputs={"logits": logits},
        num_context_logits_prefix_sum=[0, 1],
        resource_manager=None,
    )
    assert state.sampler_event is not None
    state.sampler_event.synchronize()
    torch.testing.assert_close(logits, expected)

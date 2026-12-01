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
    # Allow small allocator block rounding above budget_entries * payload_entry_bytes + meta_ring,
    # still far below retaining all 40,000 entries.
    assert (
        retained_after_turnover
        <= budget_entries * payload_entry_bytes + meta_ring_bytes + 16 * 1024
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

    # Step 5: oversized payload lifecycle — release_slot is allocation-free (verified via both
    # torch.empty guard and CUDA allocator allocation counter), immediately frees the oversized
    # payload while keeping a surviving request intact, and drops retained memory to 0 when empty.
    req_big = _mock_request(seq_slot=40, bias=tuple((j, 0.25) for j in range(3500)), request_id=500)
    req_small = _mock_request(
        seq_slot=41, bias=tuple((j * 2, 0.5) for j in range(20)), request_id=501
    )
    # Also test a skewed batch (1 long 3500-entry bias + 16 short 4-entry biases) under the
    # 1-D binary-search exact-tile kernel.
    skewed_reqs = [req_big, req_small] + [
        _mock_request(
            seq_slot=42 + k,
            bias=tuple(((k * 13 + j) % vocab_size, 0.125 * (j + 1)) for j in range(4)),
            request_id=510 + k,
        )
        for k in range(16)
    ]
    _apply_and_check(skewed_reqs, [1] * len(skewed_reqs))
    for r in skewed_reqs[2:]:
        cache.release_slot(r.py_seq_slot, request_id=r.py_request_id)
    torch.cuda.synchronize()
    assert torch.cuda.memory_allocated() - alloc_before >= 3520 * payload_entry_bytes

    # Releasing req_big must perform zero CUDA allocations and immediately reclaim req_big's
    # GPU memory without touching req_small.
    allocs_before_release = torch.cuda.memory_stats()["allocation.all.allocated"]
    with monkeypatch.context() as mp:
        mp.setattr(torch, "empty", _make_failing_empty(fail_once=False))
        cache.release_slot(40, request_id=500)
    assert torch.cuda.memory_stats()["allocation.all.allocated"] == allocs_before_release
    gc.collect()
    torch.cuda.synchronize()
    assert (
        torch.cuda.memory_allocated() - alloc_before
        <= 20 * payload_entry_bytes + meta_ring_bytes + 4096
    )
    _apply_and_check([req_small], [1])

    # Re-trigger oversized alone, then release: drops retained memory cleanly to 0 (including ring).
    cache.release_slot(41, request_id=501)
    req_big2 = _mock_request(
        seq_slot=40, bias=tuple((j, 0.25) for j in range(3500)), request_id=502
    )
    _apply_and_check([req_big2], [1])
    torch.cuda.synchronize()
    assert torch.cuda.memory_allocated() - alloc_before >= 3500 * payload_entry_bytes
    allocs_before_release2 = torch.cuda.memory_stats()["allocation.all.allocated"]
    with monkeypatch.context() as mp:
        mp.setattr(torch, "empty", _make_failing_empty(fail_once=False))
        cache.release_slot(40, request_id=502)
    assert torch.cuda.memory_stats()["allocation.all.allocated"] == allocs_before_release2
    gc.collect()
    torch.cuda.synchronize()
    assert torch.cuda.memory_allocated() - alloc_before == 0

    # Step 6: steady-occupancy turnover at AND above the entry budget (20 x 100 = 2000 == budget
    # and 20 x 105 = 2100 > budget) allocates only the single incoming payload per replacement
    # without copying any surviving biases, and preserves exact logits on every step.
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
            torch.testing.assert_close(logits_step, expected_step)
            del logits_step, expected_step
        # At most the 1 incoming bias (indices + values = 2 * entry_len) is allocated per step
        # (reusing storage may allocate less); rebuilding all 20 biases would allocate 20x as much.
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
        max_cached_entries=500,
        max_cached_biases=4,
    )
    stream_bias: EmbeddingBias = tuple((j, 1.25) for j in range(2000))
    req_stream = _mock_request(seq_slot=0, bias=stream_bias, request_id=900)
    # Keep a 1-entry anchor pinned on slot 7 so releasing req_stream (2000 > max_cached_entries=500)
    # still immediately evicts req_stream's payload while keeping stream_cache._meta_ring alive
    # across the replacement launch, exercising both payload record_stream and the ring reuse fence.
    req_anchor = _mock_request(seq_slot=7, bias=((4095, 0.25),), request_id=899)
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

        # 7c: while read_stream is held on gate_flag == 0, release req_stream (evicting its
        # 2000-entry payload while req_anchor keeps the same _meta_ring alive), rebind slot 0 to
        # req_rebind on alloc_stream, and run 16 live poison allocations on alloc_stream.
        rebind_bias: EmbeddingBias = ((2050, 5.0), (2051, -3.0))
        req_rebind = _mock_request(seq_slot=0, bias=rebind_bias, request_id=901)
        rebind_logits = torch.zeros((1, vocab_size), dtype=dtype, device="cuda")
        rebind_expected = torch.zeros_like(rebind_logits)
        rebind_expected[0, 2050] = torch.tensor(5.0, dtype=dtype, device="cuda")
        rebind_expected[0, 2051] = torch.tensor(-3.0, dtype=dtype, device="cuda")
        alloc_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(alloc_stream):
            stream_cache.release_slot(req_stream.py_seq_slot, request_id=req_stream.py_request_id)
            assert [slot.buf.data_ptr() for slot in stream_cache._meta_ring] == ring_ptrs_before
            assert len(stream_cache._bias_payloads) == 1  # req_stream evicted, req_anchor retained
            stream_cache.apply_bias(
                rebind_logits, [req_rebind], torch.tensor([1], dtype=torch.int32)
            )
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

    # 7e: cross-stream upload-to-first-read ordering: prime alloc_stream's caching pool with
    # poisoned buffers so the gated non-blocking H2D copies overwrite recognizable garbage
    # (-777.0 on token 0) only after the gate opens. Enqueue apply_bias on read_stream without
    # synchronizing alloc_stream, directly verify read_stream issues wait_event on the payload's
    # upload_event (schedule-independent dependency check), confirm upload_read_done stays
    # pending while the upload gate is closed, and verify same-stream reads need no extra wait.
    upload_bias: EmbeddingBias = tuple((2100 + i, 2.5 if i % 2 == 0 else -1.5) for i in range(64))
    req_upload = _mock_request(seq_slot=4, bias=upload_bias, request_id=920)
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
        read_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(alloc_stream):
            (uw_err,) = driver.cuStreamWaitValue32(
                driver.CUstream(alloc_stream.cuda_stream),
                driver.CUdeviceptr(upload_flag.data_ptr()),
                1,
                driver.CUstreamWaitValue_flags.CU_STREAM_WAIT_VALUE_GEQ,
            )
            assert uw_err == driver.CUresult.CUDA_SUCCESS, uw_err
            stream_cache.prepare_request(req_upload)
        expected_upload_event = stream_cache._bias_payloads[
            stream_cache._admitted_requests[req_upload.py_request_id]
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
                    upload_logits, [req_upload], torch.tensor([1], dtype=torch.int32)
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
    torch.testing.assert_close(upload_logits, upload_expected)

    # Confirm same-stream read on alloc_stream issues no wait on upload_event.
    same_bias: EmbeddingBias = ((2200, 3.25),)
    req_same = _mock_request(seq_slot=4, bias=same_bias, request_id=921)
    same_logits = torch.zeros((1, vocab_size), dtype=dtype, device="cuda")
    same_waits: list[tuple[int, torch.cuda.Event]] = []
    orig_same_wait = torch.cuda.Stream.wait_event

    def _record_same_wait(self_stream, event):
        same_waits.append((self_stream.cuda_stream, event))
        return orig_same_wait(self_stream, event)

    alloc_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(alloc_stream):
        stream_cache.prepare_request(req_same)
        same_upload_event = stream_cache._bias_payloads[
            stream_cache._admitted_requests[req_same.py_request_id]
        ].upload_event
        with monkeypatch.context() as mp:
            mp.setattr(torch.cuda.Stream, "wait_event", _record_same_wait)
            stream_cache.apply_bias(same_logits, [req_same], torch.tensor([1], dtype=torch.int32))
    alloc_stream.synchronize()
    assert (alloc_stream.cuda_stream, same_upload_event) not in same_waits
    assert float(same_logits[0, 2200]) == pytest.approx(3.25)
    del (
        stream_cache,
        stream_logits,
        stream_expected,
        rebind_logits,
        rebind_expected,
        busy_logits,
        sat_logits_0,
        sat_logits_1,
        sat_expected_1,
        upload_logits,
        upload_expected,
        same_logits,
        probe_buf,
    )


def _gloo_torchdist_prefer_cpu_worker(
    rank: int, world_size: int, init_file: str, out_queue
) -> None:
    """Real 2-process Gloo TorchDist worker verifying prefer_cpu=True under CUDA OOM."""
    import datetime
    import os
    from unittest import mock

    os.environ["TLLM_DISABLE_MPI"] = "1"
    os.environ["TLLM_CUDA_OBJECT_COLLECTIVES"] = "0"

    import torch
    import torch.distributed as dist

    from tensorrt_llm._torch import device_mesh as device_mesh_mod
    from tensorrt_llm._torch.distributed import communicator
    from tensorrt_llm.mapping import Mapping

    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
        timeout=datetime.timedelta(seconds=30),
    )
    try:
        mapping = Mapping(world_size=world_size, tp_size=world_size, rank=rank)
        orig_init_mesh = device_mesh_mod.init_device_mesh

        def _cpu_device_mesh(_device_type, **kwargs):
            return orig_init_mesh("cpu", **kwargs)

        def _fake_setup_local_comm(self):
            self.local_comm = dist.group.WORLD

        with (
            mock.patch.object(device_mesh_mod, "init_device_mesh", _cpu_device_mesh),
            mock.patch.object(communicator.TorchDist, "setup_local_comm", _fake_setup_local_comm),
            mock.patch.object(communicator, "init_pg", lambda *args, **kwargs: None),
        ):
            td = communicator.TorchDist(mapping)

        # Populate _cuda_obj_pgs with sentinels and poison CUDA allocations so any
        # accidental use of the CUDA object path or CUDA torch.empty fails immediately.
        td._cuda_obj_pgs = {"world": object(), "tp": object(), "pp": object(), "cp": object()}
        orig_empty = torch.empty

        def _oom_cuda_empty(*args, **kwargs):
            dev = kwargs.get("device")
            if dev is not None and torch.device(dev).type == "cuda":
                raise torch.OutOfMemoryError("injected CUDA OOM during host exchange")
            return orig_empty(*args, **kwargs)

        payload = {} if rank == 0 else {22: "rank-1 GPU OOM"}
        resp_item = [] if rank == 0 else [(22, "rank-1 OOM error")]
        with (
            mock.patch.object(
                td, "_cuda_allgather_object", side_effect=AssertionError("CUDA allgather used")
            ),
            mock.patch.object(torch, "empty", _oom_cuda_empty),
        ):
            world_res = td.allgather(payload, prefer_cpu=True)
            tp_ag_res = td.tp_allgather(payload, prefer_cpu=True)

        # Also exercise TorchDist._cuda_gather_object on this real TorchDist(mapping)
        # instance: pre-allocate staging on CUDA just as _init_cuda_object_groups does
        # before KV sizing, then bridge all_gather_into_tensor over the 2-process Gloo
        # WORLD group. Small (<= 64 KiB) asymmetric payloads succeed with zero fresh CUDA
        # allocations under injected OOM; large (> 64 KiB) payloads remain single-round
        # (2 all_gather_into_tensor calls: size + payload) rather than chunked.
        td._cuda_obj_pgs = {"tp": dist.group.WORLD}
        staging = td._cuda_obj_staging_for(dist.group.WORLD)
        assert (
            staging["payload_send"].numel() == communicator.TorchDist._CUDA_OBJ_STATIC_PAYLOAD_BYTES
        )
        assert (
            staging["payload_recv"].numel()
            == world_size * communicator.TorchDist._CUDA_OBJ_STATIC_PAYLOAD_BYTES
        )
        orig_all_gather_into = dist.all_gather_into_tensor
        ag_calls = [0]

        def _gloo_bridged_all_gather_into(out_t, in_t, group=None):
            ag_calls[0] += 1
            in_cpu = in_t.cpu()
            out_cpu = orig_empty(out_t.shape, dtype=out_t.dtype)
            orig_all_gather_into(out_cpu, in_cpu, group=group)
            out_t.copy_(out_cpu)

        expected_large_str = "X" * (communicator.TorchDist._CUDA_OBJ_STATIC_PAYLOAD_BYTES + 4096)
        large_resp = [] if rank == 0 else [(40, expected_large_str)]
        with (
            mock.patch.object(dist, "all_gather_into_tensor", _gloo_bridged_all_gather_into),
            mock.patch.object(torch, "empty", _oom_cuda_empty),
        ):
            ag_calls[0] = 0
            cuda_small_g = td.tp_gather(resp_item, dst=0)
            small_rounds = ag_calls[0]
        with mock.patch.object(dist, "all_gather_into_tensor", _gloo_bridged_all_gather_into):
            ag_calls[0] = 0
            cuda_large_g = td.tp_gather(large_resp, dst=0)
            large_rounds = ag_calls[0]

        assert small_rounds == 2, f"expected 2 collectives for small gather, got {small_rounds}"
        assert large_rounds == 2, f"expected 2 collectives for >64KiB gather, got {large_rounds}"
        if rank == 0:
            assert cuda_large_g == [[], [(40, expected_large_str)]]
            large_summary = (cuda_large_g[0], len(cuda_large_g[1][0][1]))
        else:
            assert cuda_large_g is None
            large_summary = None

        out_queue.put((rank, world_res, tp_ag_res, cuda_small_g, large_summary))
    finally:
        dist.destroy_process_group()


def test_embedding_bias_live_oom_isolated_to_incoming_request(
    monkeypatch: pytest.MonkeyPatch, tmp_path
):
    """Normally initialized PyExecutor tests for live-peer OOM isolation, pre-allocated launch
    workspace, multi-rank PP/TP admission agreement, recompute-pause retention, and cold
    admission validation against effective logits dtype and vocabulary width."""
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import nullcontext
    from unittest.mock import Mock

    from tensorrt_llm._torch.modules.embedding import LMHead
    from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
    from tensorrt_llm._torch.pyexecutor.resource_manager import ResourceManagerType
    from tensorrt_llm.mapping import Mapping

    monkeypatch.setattr(PyExecutor, "start_worker", lambda _self: None)
    monkeypatch.setenv("TRTLLM_GPU_KEEPALIVE", "0")

    sc = SamplingConfig(SamplingParams()._get_sampling_config())

    def _make_req(request_id: int, seq_slot: int | None, bias) -> LlmRequest:
        return LlmRequest(
            request_id=request_id,
            max_new_tokens=4,
            input_tokens=[1, 2],
            sampling_config=sc,
            seq_slot=seq_slot,
            is_streaming=False,
            embedding_bias=bias,
        )

    def _build_executor(
        *,
        vocab_size: int | None = 128,
        lm_head_dtype: torch.dtype = torch.float32,
        with_custom_logits_processor: bool = False,
        rank: int = 0,
        tp_rank: int = 0,
        tp_size: int = 1,
        pp_size: int = 1,
        world_size: int = 1,
        has_pp: bool = False,
        is_last_pp_rank: bool = True,
        disable_mpi: bool = False,
        allgather_fn=None,
        tp_allgather_fn=None,
    ) -> PyExecutor:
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
            get_resource_manager=lambda _key: None,
            free_resources=Mock(),
        )
        scheduler = SimpleNamespace(
            context_chunk_unit_size=None,
            can_schedule=lambda *_a, **_kw: True,
        )
        dist = SimpleNamespace(
            rank=rank,
            tp_rank=tp_rank,
            tp_size=tp_size,
            world_size=world_size,
            pp_size=pp_size,
            cp_size=1,
            has_pp=has_pp,
            is_last_pp_rank=is_last_pp_rank,
            is_first_pp_rank=(rank == 0),
            mapping=Mapping(world_size=world_size, rank=rank, tp_size=tp_size, pp_size=pp_size),
            barrier=Mock(),
            allgather=allgather_fn or (lambda x, **_kw: [x]),
            tp_allgather=tp_allgather_fn or (lambda x, **_kw: [x]),
        )
        if vocab_size is None:
            model = None
        else:
            model = torch.nn.Module()
            model.lm_head = LMHead(num_embeddings=vocab_size, embedding_dim=16, dtype=lm_head_dtype)
            if with_custom_logits_processor:
                model.logits_processor = torch.nn.Identity()
        engine = SimpleNamespace(
            enable_attention_dp=False,
            spec_config=None,
            is_spec_decode=False,
            enable_in_graph_sampling=False,
            enable_overlap_headroom=False,
            mm_encoder_item_scheduling_enabled=False,
            spec_decode_fast_paths=False,
            uses_torch_compile=False,
            cuda_graph_runner=SimpleNamespace(enabled=False, padding_enabled=False),
            model=model,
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
            ),
            get_max_num_sequences=lambda: 8,
            warmup=lambda _resources: None,
            warmup_scope=nullcontext,
            register_beam_histories_callable=Mock(),
            release_request=Mock(),
        )
        sampler = TorchSampler(
            TorchSampler.Args(
                max_num_sequences=8,
                max_draft_len=0,
                max_total_draft_tokens=0,
                max_seq_len=32,
                max_beam_width=1,
            )
        )
        ex = PyExecutor(
            resource_manager,
            scheduler,
            engine,
            sampler,
            dist,
            max_num_sequences=8,
        )
        ex._disable_mpi = disable_mpi
        return ex

    # Case A: live-peer OOM isolation through a normally initialized PyExecutor + real
    # ResponseChannel, plus verified zero C++ CUDA allocations during mixed-batch apply_bias.
    vocab_size = 128
    executor = _build_executor(vocab_size=vocab_size, lm_head_dtype=torch.float32)
    live_req = _make_req(100, 0, ((19, 12.0),))
    executor._fetch_new_requests = lambda _wq, _ar: [live_req]
    assert executor._fetch_and_activate_new_requests() == [live_req]

    sched_live = ScheduledRequests()
    sched_live.context_requests_last_chunk = [live_req]
    executor.sampler.setup_sampler_step(sched_live)
    logits_live = torch.zeros((1, vocab_size), dtype=torch.float32, device="cuda")
    logits_live[0, 7] = 5.0
    state_live = executor.sampler.sample_async(
        sched_live,
        model_outputs={"logits": logits_live},
        num_context_logits_prefix_sum=[0, 1],
        resource_manager=None,
    )
    assert state_live.sampler_event is not None
    state_live.sampler_event.synchronize()
    assert int(state_live.host.new_tokens[0, 0, 0]) == 19
    assert executor.sampler._embedding_bias_cache is not None
    assert len(executor.sampler._embedding_bias_cache._inactive_bias_ids) == 0

    incoming_oom_req = _make_req(101, None, ((25, 12.0),))
    incoming_dup_req = _make_req(102, 1, ((19, 12.0),))
    executor._fetch_new_requests = lambda _wq, _ar: [incoming_oom_req, incoming_dup_req]
    real_empty = torch.empty

    def _oom_cuda_empty(*args, **kwargs):
        dev = kwargs.get("device")
        if dev is not None and torch.device(dev).type == "cuda":
            raise torch.OutOfMemoryError("simulated live-pressure CUDA OOM")
        return real_empty(*args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(torch, "empty", _oom_cuda_empty)
        admitted = executor._fetch_and_activate_new_requests()

    assert admitted == [incoming_dup_req]
    assert executor.active_requests == [live_req, incoming_dup_req]
    oom_responses = executor._await_single_response(101, timeout=1.0)
    assert len(oom_responses) == 1
    assert oom_responses[0].has_error()
    assert "simulated live-pressure CUDA OOM" in oom_responses[0].error_msg

    # Mixed batch of live_req + incoming_dup_req must apply bias with ZERO C++ CUDA allocations
    # (contiguous prefix view of the pre-allocated metadata ring; no ATen temp H2D copy buffer).
    live_req.state = LlmRequestState.GENERATION_IN_PROGRESS
    sched_mixed = ScheduledRequests()
    sched_mixed.context_requests_last_chunk = [incoming_dup_req]
    sched_mixed.generation_requests = [live_req]
    executor.sampler.setup_sampler_step(sched_mixed)
    logits_mixed = torch.zeros((2, vocab_size), dtype=torch.float32, device="cuda")
    logits_mixed[:, 7] = 5.0
    rows_2 = torch.tensor([1, 1], dtype=torch.int32)
    torch.cuda.synchronize()
    allocs_before_mixed = torch.cuda.memory_stats()["allocation.all.allocated"]
    with monkeypatch.context() as mp:
        mp.setattr(torch, "empty", _oom_cuda_empty)
        executor.sampler._embedding_bias_cache.apply_bias(
            logits_mixed, [incoming_dup_req, live_req], rows_2
        )
    assert torch.cuda.memory_stats()["allocation.all.allocated"] == allocs_before_mixed
    torch.cuda.synchronize()
    assert torch.all(logits_mixed[:, 19] == 12.0)

    # Case B: ALL pause/recompute paths preserve admitted bias ownership even when
    # max_cached_entries=1 (below the 2-entry payload size), so resuming onto a new slot performs
    # zero CUDA allocations.
    def _assert_resumes_zero_alloc(
        pause_ex: PyExecutor, pause_r: LlmRequest, pause_action, new_slot: int
    ) -> None:
        cache_p = pause_ex.sampler._embedding_bias_cache
        assert cache_p is not None
        pause_action()
        assert pause_r.py_request_id in cache_p._admitted_requests
        assert len(cache_p._bias_payloads) == 1
        pause_r.py_seq_slot = new_slot
        logits_r = torch.zeros((1, vocab_size), dtype=torch.float32, device="cuda")
        rows_1 = torch.tensor([1], dtype=torch.int32)
        torch.cuda.synchronize()
        allocs_before = torch.cuda.memory_stats()["allocation.all.allocated"]
        with monkeypatch.context() as mp:
            mp.setattr(torch, "empty", _oom_cuda_empty)
            cache_p.apply_bias(logits_r, [pause_r], rows_1)
        assert torch.cuda.memory_stats()["allocation.all.allocated"] == allocs_before
        torch.cuda.synchronize()
        assert float(logits_r[0, 11]) == 8.0
        assert float(logits_r[0, 12]) == 4.0

    pause_exec = _build_executor(vocab_size=vocab_size, lm_head_dtype=torch.float32)
    pause_exec._is_kv_manager_v2 = True
    pause_exec.reset_prefix_cache = Mock()
    pause_req = _make_req(200, 0, ((11, 8.0), (12, 4.0)))
    pause_exec._fetch_new_requests = lambda _wq, _ar: [pause_req]
    assert pause_exec._fetch_and_activate_new_requests() == [pause_req]
    pause_cache = pause_exec.sampler._embedding_bias_cache
    assert pause_cache is not None
    pause_cache._max_cached_entries = 1
    logits_p1 = torch.zeros((1, vocab_size), dtype=torch.float32, device="cuda")
    pause_cache.apply_bias(logits_p1, [pause_req], torch.tensor([1], dtype=torch.int32))
    torch.cuda.synchronize()

    # B1: immediate V2 recompute pause
    pause_batch = ScheduledRequests()
    pause_batch.recompute_paused_requests = [pause_req]
    _assert_resumes_zero_alloc(
        pause_exec,
        pause_req,
        lambda: (
            pause_exec._terminate_recompute_paused_requests(pause_batch),
            pause_exec._pause_recompute_paused_requests(pause_batch),
        ),
        new_slot=2,
    )
    # B2: connector-completion preemption (_resume_preempted_request)
    _assert_resumes_zero_alloc(
        pause_exec,
        pause_req,
        lambda: pause_exec._resume_preempted_request(pause_req),
        new_slot=3,
    )
    # B3: recompute_active_requests
    _assert_resumes_zero_alloc(
        pause_exec,
        pause_req,
        lambda: pause_exec.recompute_active_requests(),
        new_slot=4,
    )
    # B4: legacy V1 pause (_terminate_requests(..., preserve_embedding_bias=True) + _pause_requests)
    _assert_resumes_zero_alloc(
        pause_exec,
        pause_req,
        lambda: (
            pause_exec._terminate_requests([pause_req], preserve_embedding_bias=True),
            pause_exec._pause_requests([pause_req]),
        ),
        new_slot=5,
    )
    pause_exec._free_request_resources(pause_req)
    assert len(pause_cache._admitted_requests) == 0
    assert len(pause_cache._slot_to_request) == 0

    # B5: deferred connector load termination followed by cancellation (_finish_connector_load_termination)
    # must NEVER retain a stale pause marker or leak the bias payload.
    defer_exec = _build_executor(vocab_size=vocab_size, lm_head_dtype=torch.float32)
    defer_req = _make_req(210, 0, ((11, 8.0), (12, 4.0)))
    defer_exec._fetch_new_requests = lambda _wq, _ar: [defer_req]
    assert defer_exec._fetch_and_activate_new_requests() == [defer_req]
    defer_cache = defer_exec.sampler._embedding_bias_cache
    assert defer_cache is not None
    defer_cache._max_cached_entries = 1
    defer_flag = {"defer": True}
    defer_exec.kv_connector_manager = SimpleNamespace(
        release_unstarted_prefix_loads=Mock(),
        defer_load_termination=lambda _r: defer_flag["defer"],
        has_pending_transfers=lambda _rid: False,
    )
    # Pause attempt is deferred by connector -> must not leave a stale pause marker.
    defer_exec._terminate_requests([defer_req], preserve_embedding_bias=True)
    assert 210 not in defer_cache._paused_requests
    # Later cancelled instead of resumed -> terminal cleanup drops all bias refs and payloads.
    defer_flag["defer"] = False
    defer_exec._finish_connector_load_termination(defer_req)
    assert defer_exec.active_requests == []
    assert len(defer_cache._admitted_requests) == 0
    assert len(defer_cache._slot_to_request) == 0
    assert len(defer_cache._bias_refcounts) == 0
    assert len(defer_cache._bias_payloads) == 0

    # Case C: multi-rank agreement with simulated collectives (verifying prefer_cpu=True) and
    # allocator-boundary OOM injection, including MPI-disabled (TorchDist), divergent local
    # validation (KV budget and observed width), and host-side TorchDist OOM transport safety.
    def _make_allgather(
        rank_idx: int, barrier: threading.Barrier, slots: list[object], calls: list
    ):
        def _ag(obj, *, prefer_cpu: bool = False):
            assert prefer_cpu is True, (
                "admission failure exchange must request host-side collective"
            )
            calls[rank_idx] += 1
            slots[rank_idx] = obj
            barrier.wait()
            res = list(slots)
            barrier.wait()
            return res

        return _ag

    # C1: PP=2 with _disable_mpi=True (TorchDist backend) + allocator-boundary OOM on rank 1 for
    # 3-entry request 22 while 1-entry request 21 succeeds -> both ranks call allgather and agree.
    pp_barrier = threading.Barrier(2, timeout=5.0)
    pp_slots: list[object] = [None, None]
    pp_calls = [0, 0]
    pp0 = _build_executor(
        vocab_size=vocab_size,
        rank=0,
        pp_size=2,
        world_size=2,
        has_pp=True,
        is_last_pp_rank=False,
        disable_mpi=True,
        allgather_fn=_make_allgather(0, pp_barrier, pp_slots, pp_calls),
    )
    pp1 = _build_executor(
        vocab_size=vocab_size,
        rank=1,
        pp_size=2,
        world_size=2,
        has_pp=True,
        is_last_pp_rank=True,
        disable_mpi=True,
        allgather_fn=_make_allgather(1, pp_barrier, pp_slots, pp_calls),
    )
    pp0_reqs = [_make_req(21, 0, ((1, 2.0),)), _make_req(22, 1, ((2, 3.0), (3, 1.0), (4, 1.0)))]
    pp1_reqs = [_make_req(21, 0, ((1, 2.0),)), _make_req(22, 1, ((2, 3.0), (3, 1.0), (4, 1.0)))]
    pp0._fetch_new_requests = lambda _wq, _ar: list(pp0_reqs)
    pp1._fetch_new_requests = lambda _wq, _ar: list(pp1_reqs)
    failing_tid: dict[str, int | None] = {"tid": None}

    def _rank1_len3_oom_empty(*args, **kwargs):
        dev = kwargs.get("device")
        size = args[0] if args else kwargs.get("size")
        if (
            threading.get_ident() == failing_tid["tid"]
            and dev is not None
            and torch.device(dev).type == "cuda"
            and size == 3
        ):
            raise torch.OutOfMemoryError("rank-1 allocator OOM")
        return real_empty(*args, **kwargs)

    def _run_pp1():
        failing_tid["tid"] = threading.get_ident()
        return pp1._fetch_and_activate_new_requests()

    with monkeypatch.context() as mp:
        mp.setattr(torch, "empty", _rank1_len3_oom_empty)
        with ThreadPoolExecutor(max_workers=2) as pool:
            f0 = pool.submit(pp0._fetch_and_activate_new_requests)
            f1 = pool.submit(_run_pp1)
            a0, a1 = f0.result(), f1.result()
    assert pp_calls == [1, 1]
    assert [r.py_request_id for r in a0] == [21]
    assert [r.py_request_id for r in a1] == [21]
    assert pp0.sampler._embedding_bias_cache is None
    assert pp1.sampler._embedding_bias_cache is not None
    assert list(pp1.sampler._embedding_bias_cache._admitted_requests) == [21]
    assert len(pp1.sampler._embedding_bias_cache._bias_payloads) == 1
    pp0_resp = pp0._await_single_response(22, timeout=1.0)
    assert len(pp0_resp) == 1 and pp0_resp[0].has_error()
    assert "rank-1 allocator OOM" in pp0_resp[0].error_msg

    # C2: TP=2 with allocator-boundary OOM on rank 1 for 3-entry req 32 -> rank 0 rolls back req 32
    # and rank 1 retains only req 31 after real staging.
    tp_barrier = threading.Barrier(2, timeout=5.0)
    tp_slots: list[object] = [None, None]
    tp_calls = [0, 0]
    tp0 = _build_executor(
        vocab_size=vocab_size,
        rank=0,
        tp_rank=0,
        tp_size=2,
        world_size=2,
        tp_allgather_fn=_make_allgather(0, tp_barrier, tp_slots, tp_calls),
    )
    tp1 = _build_executor(
        vocab_size=vocab_size,
        rank=1,
        tp_rank=1,
        tp_size=2,
        world_size=2,
        tp_allgather_fn=_make_allgather(1, tp_barrier, tp_slots, tp_calls),
    )
    tp0_reqs = [_make_req(31, 0, ((1, 2.0),)), _make_req(32, 1, ((2, 3.0), (3, 1.0), (4, 1.0)))]
    tp1_reqs = [_make_req(31, 0, ((1, 2.0),)), _make_req(32, 1, ((2, 3.0), (3, 1.0), (4, 1.0)))]
    tp0._fetch_new_requests = lambda _wq, _ar: list(tp0_reqs)
    tp1._fetch_new_requests = lambda _wq, _ar: list(tp1_reqs)

    def _run_tp1():
        failing_tid["tid"] = threading.get_ident()
        return tp1._fetch_and_activate_new_requests()

    with monkeypatch.context() as mp:
        mp.setattr(torch, "empty", _rank1_len3_oom_empty)
        with ThreadPoolExecutor(max_workers=2) as pool:
            f0 = pool.submit(tp0._fetch_and_activate_new_requests)
            f1 = pool.submit(_run_tp1)
            t0_act, t1_act = f0.result(), f1.result()
    assert tp_calls == [1, 1]
    assert [r.py_request_id for r in t0_act] == [31]
    assert [r.py_request_id for r in t1_act] == [31]
    assert list(tp0.sampler._embedding_bias_cache._admitted_requests) == [31]
    assert list(tp1.sampler._embedding_bias_cache._admitted_requests) == [31]
    assert len(tp1.sampler._embedding_bias_cache._bias_payloads) == 1

    # C3: divergent local width (rank 0 unknown None vs rank 1 observed 16) on index 16 -> BOTH
    # ranks still enter the collective before filtering (no deadlock) and agree to reject req 36.
    div_barrier = threading.Barrier(2, timeout=5.0)
    div_slots: list[object] = [None, None]
    div_calls = [0, 0]
    div0 = _build_executor(
        vocab_size=None,
        rank=0,
        tp_rank=0,
        tp_size=2,
        world_size=2,
        tp_allgather_fn=_make_allgather(0, div_barrier, div_slots, div_calls),
    )
    div1 = _build_executor(
        vocab_size=None,
        rank=1,
        tp_rank=1,
        tp_size=2,
        world_size=2,
        tp_allgather_fn=_make_allgather(1, div_barrier, div_slots, div_calls),
    )
    div1.sampler._observed_vocab_size = 16
    div0._fetch_new_requests = lambda _wq, _ar: [_make_req(36, 0, ((16, 1.0),))]
    div1._fetch_new_requests = lambda _wq, _ar: [_make_req(36, 0, ((16, 1.0),))]
    with ThreadPoolExecutor(max_workers=2) as pool:
        f0 = pool.submit(div0._fetch_and_activate_new_requests)
        f1 = pool.submit(div1._fetch_and_activate_new_requests)
        d0_act, d1_act = f0.result(), f1.result()
    assert div_calls == [1, 1]
    assert d0_act == [] and d1_act == []
    assert 36 not in div0.sampler._embedding_bias_cache._admitted_requests
    assert "must be in [0, 15]" in div0._await_single_response(36, timeout=1.0)[0].error_msg

    # C4: divergent local KV budget across stages (stage 0 rejects before bias check, stage 1
    # passes local checks and stages the bias) -> BOTH stages still enter the collective before
    # filtering (no timeout/hang), stage 1 rolls back its staged payload, and both reject req 38.
    kv_barrier = threading.Barrier(2, timeout=5.0)
    kv_slots: list[object] = [None, None]
    kv_calls = [0, 0]
    kv0 = _build_executor(
        vocab_size=vocab_size,
        rank=0,
        pp_size=2,
        world_size=2,
        has_pp=True,
        is_last_pp_rank=False,
        allgather_fn=_make_allgather(0, kv_barrier, kv_slots, kv_calls),
    )
    kv1 = _build_executor(
        vocab_size=vocab_size,
        rank=1,
        pp_size=2,
        world_size=2,
        has_pp=True,
        is_last_pp_rank=True,
        allgather_fn=_make_allgather(1, kv_barrier, kv_slots, kv_calls),
    )
    kv0._validate_request_budget = Mock(side_effect=ValueError("KV capacity 2 blocks exceeded"))
    kv0._fetch_new_requests = lambda _wq, _ar: [_make_req(38, 0, ((1, 2.0),))]
    kv1._fetch_new_requests = lambda _wq, _ar: [_make_req(38, 0, ((1, 2.0),))]
    with ThreadPoolExecutor(max_workers=2) as pool:
        f0 = pool.submit(kv0._fetch_and_activate_new_requests)
        f1 = pool.submit(kv1._fetch_and_activate_new_requests)
        k0_act, k1_act = f0.result(), f1.result()
    assert kv_calls == [1, 1]
    assert k0_act == [] and k1_act == []
    assert kv1.sampler._embedding_bias_cache is not None
    assert 38 not in kv1.sampler._embedding_bias_cache._admitted_requests
    assert (
        "KV capacity 2 blocks exceeded" in kv0._await_single_response(38, timeout=1.0)[0].error_msg
    )

    # C5: Real 2-process Gloo TorchDist initialized via TorchDist(mapping) with _cuda_obj_pgs
    # populated and CUDA torch.empty raising OutOfMemoryError: prefer_cpu=True exchanges real
    # failure dicts (allgather / tp_allgather) and ADP error payloads (tp_gather) over Gloo
    # without touching the CUDA object path or allocating CUDA memory. Bounded parent-side
    # wait/cleanup ensures a failing or stalled worker never hangs or leaks processes.
    import multiprocessing as mp_mod
    import time

    ctx = mp_mod.get_context("spawn")
    init_file = str(tmp_path / "gloo_torchdist_init")
    out_q = ctx.Queue()
    procs = [
        ctx.Process(
            target=_gloo_torchdist_prefer_cpu_worker,
            args=(r, 2, init_file, out_q),
        )
        for r in range(2)
    ]
    started: list = []
    gloo_results: dict[int, tuple] = {}
    try:
        for p in procs:
            p.start()
            started.append(p)
        deadline = time.monotonic() + 60.0
        for p in started:
            p.join(timeout=max(0.0, deadline - time.monotonic()))
        alive = [p.pid for p in started if p.is_alive()]
        assert not alive, f"Gloo TorchDist worker(s) timed out: {alive}"
        bad_exits = [(p.name, p.exitcode) for p in started if p.exitcode != 0]
        assert not bad_exits, f"Gloo TorchDist worker(s) exited non-zero: {bad_exits}"
        for _ in range(len(started)):
            rank, w_res, tp_ag, c_small, c_large = out_q.get(timeout=5.0)
            gloo_results[rank] = (w_res, tp_ag, c_small, c_large)
    finally:
        try:
            for p in started:
                if p.is_alive():
                    p.terminate()
            for p in started:
                p.join(timeout=5.0)
                if p.is_alive():
                    p.kill()
                    p.join(timeout=5.0)
        finally:
            out_q.close()
            out_q.join_thread()
    from tensorrt_llm._torch.distributed.communicator import TorchDist

    expected_large_len = TorchDist._CUDA_OBJ_STATIC_PAYLOAD_BYTES + 4096
    assert gloo_results[0][0] == [{}, {22: "rank-1 GPU OOM"}]
    assert gloo_results[1][0] == [{}, {22: "rank-1 GPU OOM"}]
    assert gloo_results[0][1] == [{}, {22: "rank-1 GPU OOM"}]
    assert gloo_results[1][1] == [{}, {22: "rank-1 GPU OOM"}]
    assert gloo_results[0][2] == [[], [(22, "rank-1 OOM error")]]
    assert gloo_results[1][2] is None
    assert gloo_results[0][3] == ([], expected_large_len)
    assert gloo_results[1][3] is None

    # C6: Rank-divergent dense-bias conversion in merge_requests: when a 2-element dense
    # embedding_bias succeeds on Stage 0 (vocab_size=None -> py_embedding_bias populated) but
    # fails normalization on Stage 1 (vocab_size=3 -> validation_error set, py_embedding_bias=None),
    # _has_input_embedding_bias stays True on BOTH stages so both enter the admission collective
    # without deadlock, Stage 0 rolls back its staged payload, and both reject the request.
    from tensorrt_llm._torch.pyexecutor.executor_request_queue import RequestQueueItem
    from tensorrt_llm._torch.pyexecutor.llm_request import executor_request_to_llm_request
    from tensorrt_llm.bindings import executor as tllm_executor

    conv_stage0 = _build_executor(
        vocab_size=None, rank=0, pp_size=2, world_size=2, has_pp=True, is_last_pp_rank=True
    )
    conv_stage1 = _build_executor(
        vocab_size=3, rank=1, pp_size=2, world_size=2, has_pp=True, is_last_pp_rank=False
    )
    conv_barrier = threading.Barrier(2)
    conv_slots: list[dict[int, str] | None] = [None, None]

    def _conv_allgather(rank: int):
        def _ag(obj, *, prefer_cpu: bool = False):
            assert prefer_cpu is True
            conv_slots[rank] = obj
            conv_barrier.wait(timeout=5.0)
            return list(conv_slots)

        return _ag

    conv_stage0.dist.allgather = _conv_allgather(0)
    conv_stage1.dist.allgather = _conv_allgather(1)
    dense_exec_req = tllm_executor.Request(
        input_token_ids=[1, 2],
        max_tokens=1,
        streaming=False,
        sampling_config=tllm_executor.SamplingConfig(),
        embedding_bias=torch.tensor([0.5, 1.5], dtype=torch.float32),
    )
    raw_item = RequestQueueItem(id=39, request=dense_exec_req)
    req_stage0 = executor_request_to_llm_request(
        39,
        raw_item.request,
        raw_item.child_req_ids,
        exclude_last_generation_logits=False,
        vocab_size=None,
    )
    req_stage1 = executor_request_to_llm_request(
        39,
        raw_item.request,
        raw_item.child_req_ids,
        exclude_last_generation_logits=False,
        vocab_size=3,
    )
    assert req_stage0.py_embedding_bias is not None and req_stage0._has_input_embedding_bias
    assert req_stage1.py_embedding_bias is None and req_stage1._has_input_embedding_bias
    conv_stage0._fetch_new_requests = lambda _wq, _ar: [req_stage0]
    conv_stage1._fetch_new_requests = lambda _wq, _ar: [req_stage1]
    conv_out: dict[int, list] = {}
    conv_errs: list[BaseException] = []

    def _run_conv(rank: int, ex: PyExecutor):
        try:
            conv_out[rank] = ex._fetch_and_activate_new_requests()
        except BaseException as exc:
            conv_barrier.abort()
            conv_errs.append(exc)

    ct0 = threading.Thread(target=_run_conv, args=(0, conv_stage0))
    ct1 = threading.Thread(target=_run_conv, args=(1, conv_stage1))
    ct0.start()
    ct1.start()
    ct0.join(timeout=10.0)
    ct1.join(timeout=10.0)
    assert not conv_errs, f"dense conversion divergence failed: {conv_errs!r}"
    assert conv_out[0] == [] and conv_out[1] == []
    assert 39 not in conv_stage0.sampler._embedding_bias_cache._admitted_requests
    assert (
        "must match vocabulary size (3)"
        in conv_stage0._await_single_response(39, timeout=1.0)[0].error_msg
    )

    # C7: ADP error-response buffer & flush preserves the standard one-argument tp_gather(responses)
    # call on both merge=False and merge=True -> _enqueue_responses so ordinary ADP overlap traffic
    # and existing one-argument test callbacks stay on the default transport without CPU rerouting
    # (zero-CUDA-allocation delivery on TorchDist._cuda_gather_object is verified in Case C5 above).
    for merge_mode in (False, True):
        adp0 = _build_executor(vocab_size=16, rank=0, tp_size=2, world_size=2)
        adp1 = _build_executor(vocab_size=16, rank=1, tp_size=2, world_size=2)
        adp0.enable_attention_dp = True
        adp1.enable_attention_dp = True
        adp_barrier = threading.Barrier(2)
        adp_box: list[object] = [None, None]

        # Strict one-argument callback matching existing ADP unit-test doubles.
        def _adp_tp_gather(rank: int):
            def _tg(obj):
                adp_box[rank] = obj
                adp_barrier.wait(timeout=5.0)
                return list(adp_box) if rank == 0 else None

            return _tg

        adp0.dist.tp_gather = _adp_tp_gather(0)
        adp1.dist.tp_gather = _adp_tp_gather(1)
        adp_err_req = _make_req(40, 0, ((1, 1.0),))
        adp1._handle_errors(
            "CUDA out of memory during admission",
            requests=[adp_err_req],
            charge_budget=False,
        )
        assert len(adp1._pending_transfer_responses) == 1
        adp_errs: list[BaseException] = []

        def _run_adp_flush(ex: PyExecutor):
            try:
                ex._flush_pending_transfer_responses(merge=merge_mode)
                if merge_mode:
                    ex._enqueue_responses([])
            except BaseException as exc:
                adp_barrier.abort()
                adp_errs.append(exc)

        ft0 = threading.Thread(target=_run_adp_flush, args=(adp0,))
        ft1 = threading.Thread(target=_run_adp_flush, args=(adp1,))
        ft0.start()
        ft1.start()
        ft0.join(timeout=10.0)
        ft1.join(timeout=10.0)
        assert not adp_errs, f"ADP flush (merge={merge_mode}) failed: {adp_errs!r}"
        adp_resp = adp0._await_single_response(40, timeout=1.0)
        assert len(adp_resp) == 1 and adp_resp[0].has_error()
        assert "CUDA out of memory during admission" in adp_resp[0].error_msg

    # Case D: cold admission representation handling.
    # D1: raw BF16 LMHead (no logits_processor) rejects float32-max and index 16 at admission.
    bf16_exec = _build_executor(vocab_size=16, lm_head_dtype=torch.bfloat16)
    bf16_ok = _make_req(41, 0, ((5, 2.0),))
    bf16_overflow = _make_req(42, 1, ((5, float(torch.finfo(torch.float32).max)),))
    bf16_oob = _make_req(43, 2, ((16, 1.0),))
    bf16_exec._fetch_new_requests = lambda _wq, _ar: [bf16_ok, bf16_overflow, bf16_oob]
    assert bf16_exec._fetch_and_activate_new_requests() == [bf16_ok]
    assert "must be finite" in bf16_exec._await_single_response(42, timeout=1.0)[0].error_msg
    assert "must be in [0, 15]" in bf16_exec._await_single_response(43, timeout=1.0)[0].error_msg

    # D2: BF16 LMHead + custom logits_processor (DeepseekV4 pattern returning FP32 logits) admits
    # bias 1.0 and applies cleanly to FP32 logits on the first mixed batch without dtype mismatch.
    ds_exec = _build_executor(
        vocab_size=16, lm_head_dtype=torch.bfloat16, with_custom_logits_processor=True
    )
    ds_req = _make_req(51, 0, ((5, 10.0),))
    ds_exec._fetch_new_requests = lambda _wq, _ar: [ds_req]
    assert ds_exec._fetch_and_activate_new_requests() == [ds_req]
    sched_ds = ScheduledRequests()
    sched_ds.context_requests_last_chunk = [ds_req]
    ds_exec.sampler.setup_sampler_step(sched_ds)
    logits_ds = torch.zeros((1, 16), dtype=torch.float32, device="cuda")
    state_ds = ds_exec.sampler.sample_async(
        sched_ds,
        model_outputs={"logits": logits_ds},
        num_context_logits_prefix_sum=[0, 1],
        resource_manager=None,
    )
    assert state_ds.sampler_event is not None
    state_ds.sampler_event.synchronize()
    assert int(state_ds.host.new_tokens[0, 0, 0]) == 5

    # D3: cold unknown-width executor admits [valid_req(idx=5), oob_req(idx=16)]; replay the
    # exact production overlap order (forward batch 2 -> _update_requests retires state 1 and
    # publishes error for req 62 -> sample_async samples the already-forwarded batch 2).
    # Even AFTER terminal retirement, sampling batch 2 must still skip req 62 cleanly without
    # escaping ValueError while valid_req samples its exact biased token 5.
    unk_exec = _build_executor(vocab_size=None)
    unk_ok = _make_req(61, 0, ((5, 12.0),))
    unk_bad = _make_req(62, 1, ((16, 12.0),))
    unk_exec._fetch_new_requests = lambda _wq, _ar: [unk_ok, unk_bad]
    assert unk_exec._fetch_and_activate_new_requests() == [unk_ok, unk_bad]
    sched_unk = ScheduledRequests()
    sched_unk.context_requests_last_chunk = [unk_ok, unk_bad]
    unk_exec.sampler.setup_sampler_step(sched_unk)
    logits_unk = torch.zeros((2, 16), dtype=torch.float32, device="cuda")
    logits_unk[:, 3] = 5.0
    state_unk_1 = unk_exec.sampler.sample_async(
        sched_unk,
        model_outputs={"logits": logits_unk},
        num_context_logits_prefix_sum=[0, 1, 2],
        resource_manager=None,
    )
    assert state_unk_1.sampler_event is not None
    state_unk_1.sampler_event.synchronize()
    assert int(state_unk_1.host.new_tokens[0, 0, 0]) == 5
    assert state_unk_1.host.invalid_embedding_bias_requests == [
        (62, "Embedding bias index must be in [0, 15]")
    ]

    # Production overlap step: retire state_unk_1 FIRST (delivers error response for req 62 and
    # calls release_request), leaving req 61 active, THEN sample the already-scheduled batch 2.
    unk_exec._update_requests(state_unk_1)
    bad_resp = unk_exec._await_single_response(62, timeout=1.0)
    assert len(bad_resp) == 1 and bad_resp[0].has_error()
    assert "must be in [0, 15]" in bad_resp[0].error_msg
    assert unk_ok in unk_exec.active_requests and unk_bad not in unk_exec.active_requests

    logits_unk_2 = torch.zeros((2, 16), dtype=torch.float32, device="cuda")
    logits_unk_2[:, 3] = 5.0
    state_unk_2 = unk_exec.sampler.sample_async(
        sched_unk,
        model_outputs={"logits": logits_unk_2},
        num_context_logits_prefix_sum=[0, 1, 2],
        resource_manager=None,
    )
    assert state_unk_2.sampler_event is not None
    state_unk_2.sampler_event.synchronize()
    assert int(state_unk_2.host.new_tokens[0, 0, 0]) == 5
    assert state_unk_2.host.invalid_embedding_bias_requests == [
        (62, "Embedding bias index must be in [0, 15]")
    ]
    assert unk_exec.sampler._observed_vocab_size == 16

    # Direct apply_bias caller omitting invalid_requests must raise the saved ValueError
    # for a previously rejected request rather than silently succeeding.
    logits_direct = torch.zeros((1, 16), dtype=torch.float32, device="cuda")
    with pytest.raises(ValueError, match=r"Embedding bias index must be in \[0, 15\]"):
        unk_exec.sampler._embedding_bias_cache.apply_bias(
            logits_direct, [unk_bad], torch.tensor([1], dtype=torch.int32)
        )

    # Request-ID reuse after retirement (e.g., disaggregated supplied ID): admitting a distinct
    # new request with the SAME numeric ID 62 and valid index 5 must NOT inherit the retired
    # request's rejection, and replaying the retired state_unk_2 through _update_requests must
    # NOT retire or fail the valid successor.
    unk_reused = _make_req(62, 2, ((5, 12.0),))
    unk_exec._fetch_new_requests = lambda _wq, _ar: [unk_reused]
    assert unk_exec._fetch_and_activate_new_requests() == [unk_reused]
    unk_exec._update_requests(state_unk_2)
    assert unk_reused in unk_exec.active_requests
    sched_reused = ScheduledRequests()
    sched_reused.context_requests_last_chunk = [unk_reused]
    unk_exec.sampler.setup_sampler_step(sched_reused)
    logits_reused = torch.zeros((1, 16), dtype=torch.float32, device="cuda")
    logits_reused[:, 3] = 5.0
    state_reused = unk_exec.sampler.sample_async(
        sched_reused,
        model_outputs={"logits": logits_reused},
        num_context_logits_prefix_sum=[0, 1],
        resource_manager=None,
    )
    assert state_reused.sampler_event is not None
    state_reused.sampler_event.synchronize()
    assert state_reused.host.invalid_embedding_bias_requests is None
    assert int(state_reused.host.new_tokens[0, 2, 0]) == 5

    # D4: PP hand-off carries host.invalid_embedding_bias_requests from sampling stage (rank 1)
    # to receiving stage (rank 0) via _broadcast_sample_state -> _update_requests, retiring the
    # invalid request on BOTH stages BEFORE _handle_responses can publish a successful response.
    import queue

    from tensorrt_llm._torch.pyexecutor.py_executor import BatchStatePP
    from tensorrt_llm._torch.pyexecutor.sampler.sampler import SampleStateTorch

    pp_late_0 = _build_executor(
        vocab_size=None, rank=0, pp_size=2, world_size=2, has_pp=True, is_last_pp_rank=False
    )
    pp_late_1 = _build_executor(
        vocab_size=None, rank=1, pp_size=2, world_size=2, has_pp=True, is_last_pp_rank=True
    )
    pp_late_0.dist.prev_pp_rank = 1
    pp_late_0.dist.next_pp_rank = 1
    pp_late_0.dist.is_second_last_pp_rank = True
    pp_late_0.executed_batch_response_queue = queue.Queue()
    pp_late_0.send_handles = [None]
    pp_late_1.dist.prev_pp_rank = 0
    pp_late_1.dist.next_pp_rank = 0
    pp_late_1.dist.is_second_last_pp_rank = False
    pp_late_1.executed_batch_response_queue = queue.Queue()
    pp_late_1.send_handles = [None]
    wire_box: list[object] = []
    pp_late_1.dist.isend_object = lambda obj, dest, tag: wire_box.append(obj) or None
    pp_late_0.dist.recv_object = lambda src, tag: wire_box.pop(0)

    r0_ok, r0_bad = _make_req(71, 0, ((5, 12.0),)), _make_req(72, 1, ((16, 12.0),))
    r1_ok, r1_bad = _make_req(71, 0, ((5, 12.0),)), _make_req(72, 1, ((16, 12.0),))
    pp_late_0.active_requests = [r0_ok, r0_bad]
    pp_late_1.active_requests = [r1_ok, r1_bad]
    pp_late_1.sampler.prepare_embedding_bias(r1_ok, vocab_size=None)
    pp_late_1.sampler.prepare_embedding_bias(r1_bad, vocab_size=None)
    sched_pp1 = ScheduledRequests()
    sched_pp1.context_requests_last_chunk = [r1_ok, r1_bad]
    pp_late_1.sampler.setup_sampler_step(sched_pp1)
    logits_pp1 = torch.zeros((2, 16), dtype=torch.float32, device="cuda")
    logits_pp1[:, 3] = 5.0
    st_pp1 = pp_late_1.sampler.sample_async(
        sched_pp1,
        model_outputs={"logits": logits_pp1},
        num_context_logits_prefix_sum=[0, 1, 2],
        resource_manager=None,
    )
    st_pp1.sampler_event.synchronize()
    sched_pp0 = ScheduledRequests()
    sched_pp0.context_requests_last_chunk = [r0_ok, r0_bad]
    st_pp0 = SampleStateTorch(requests=[r0_ok, r0_bad], device=None, host=None)
    b_pp1 = BatchStatePP(sample_state=st_pp1, scheduled_requests=sched_pp1, microbatch_id=0)
    b_pp0 = BatchStatePP(sample_state=st_pp0, scheduled_requests=sched_pp0, microbatch_id=0)
    pp_late_1._ring_broadcast_sample_state(b_pp1)
    pp_late_0._ring_broadcast_sample_state(b_pp0)
    assert b_pp0.sample_state is not None and b_pp0.sample_state.host is not None
    assert b_pp0.sample_state.host.invalid_embedding_bias_requests == [
        (72, "Embedding bias index must be in [0, 15]")
    ]
    pp_late_1._update_requests(b_pp1.sample_state)
    pp_late_0._update_requests(b_pp0.sample_state)
    assert [r.py_request_id for r in pp_late_1.active_requests] == [71]
    assert [r.py_request_id for r in pp_late_0.active_requests] == [71]
    pp0_late_resp = pp_late_0._await_single_response(72, timeout=1.0)
    assert len(pp0_late_resp) == 1 and pp0_late_resp[0].has_error()
    assert "must be in [0, 15]" in pp0_late_resp[0].error_msg
    # Subsequent _handle_responses on stage 0 publishes no success response for retired req 72.
    pp_late_0._handle_responses()
    assert pp_late_0._await_single_response(72, timeout=0.05) == []

    # D5: Reduced-precision (FP16) rounding-before-addition and conversion-aware finiteness.
    # (1) FP16 logits [-64.0, 0.0078125] with bias 64.015625 on token 0: rounding the bias
    # to FP16 first produces 64.0 -> updated logits [0.0, 0.0078125] -> selects token 1
    # (matching dense logits + bias.to(torch.float16)), whereas adding in FP32 and rounding
    # the sum would yield [0.015625, 0.0078125] and select token 0.
    # (2) Conversion-aware finiteness at BOTH admission (FP16 LMHead) and cold first-observed
    # FP16 logits accepts 65505.0 (which rounds to finite FP16 65504.0) while rejecting 65520.0
    # (which converts to FP16 inf).
    fp16_exec = _build_executor(vocab_size=16, lm_head_dtype=torch.float16)
    fp16_round = _make_req(81, 0, ((0, 64.015625),))
    fp16_finite_edge = _make_req(82, 1, ((2, 65505.0),))
    fp16_inf_edge = _make_req(83, 2, ((2, 65520.0),))
    fp16_f32_tie_inf = _make_req(86, 3, ((2, 65519.9999999),))
    fp16_exec._fetch_new_requests = lambda _wq, _ar: [
        fp16_round,
        fp16_finite_edge,
        fp16_inf_edge,
        fp16_f32_tie_inf,
    ]
    assert fp16_exec._fetch_and_activate_new_requests() == [fp16_round, fp16_finite_edge]
    assert "must be finite" in fp16_exec._await_single_response(83, timeout=1.0)[0].error_msg
    assert "must be finite" in fp16_exec._await_single_response(86, timeout=1.0)[0].error_msg
    sched_fp16 = ScheduledRequests()
    sched_fp16.context_requests_last_chunk = [fp16_round, fp16_finite_edge]
    fp16_exec.sampler.setup_sampler_step(sched_fp16)
    logits_fp16 = torch.full((2, 16), -100.0, dtype=torch.float16, device="cuda")
    logits_fp16[0, 0] = -64.0
    logits_fp16[0, 1] = 0.0078125
    logits_fp16[1, :] = 0.0
    dense_ref = logits_fp16.clone()
    dense_ref[0, 0] = dense_ref[0, 0] + torch.tensor(64.015625, dtype=torch.float16, device="cuda")
    dense_ref[1, 2] = dense_ref[1, 2] + torch.tensor(65505.0, dtype=torch.float16, device="cuda")
    st_fp16 = fp16_exec.sampler.sample_async(
        sched_fp16,
        model_outputs={"logits": logits_fp16},
        num_context_logits_prefix_sum=[0, 1, 2],
        resource_manager=None,
    )
    assert st_fp16.sampler_event is not None
    st_fp16.sampler_event.synchronize()
    assert torch.equal(logits_fp16, dense_ref)
    assert int(st_fp16.host.new_tokens[0, 0, 0]) == 1
    assert int(st_fp16.host.new_tokens[0, 1, 0]) == 2
    assert float(logits_fp16[1, 2]) == 65504.0

    # Cold unknown-dtype executor receiving FP16 logits on the first step applies the exact same
    # FP32-staged conversion-aware threshold as warm/known FP16 admission: 65505.0 succeeds and
    # selects token 2, while BOTH 65520.0 AND sub-ULP FP32 tie 65519.9999999 (which rounds to
    # FP32 65520.0 -> FP16 inf) are isolated without reallocating any payload.
    cold_fp16_exec = _build_executor(
        vocab_size=16, lm_head_dtype=torch.float16, with_custom_logits_processor=True
    )
    cold_ok = _make_req(84, 0, ((2, 65505.0),))
    cold_inf = _make_req(85, 1, ((2, 65520.0),))
    cold_f32_tie = _make_req(101, 2, ((2, 65519.9999999),))
    cold_fp16_exec._fetch_new_requests = lambda _wq, _ar: [cold_ok, cold_inf, cold_f32_tie]
    assert cold_fp16_exec._fetch_and_activate_new_requests() == [cold_ok, cold_inf, cold_f32_tie]
    sched_cold_fp16 = ScheduledRequests()
    sched_cold_fp16.context_requests_last_chunk = [cold_ok, cold_inf, cold_f32_tie]
    cold_fp16_exec.sampler.setup_sampler_step(sched_cold_fp16)
    logits_cold_fp16 = torch.zeros((3, 16), dtype=torch.float16, device="cuda")
    st_cold_fp16 = cold_fp16_exec.sampler.sample_async(
        sched_cold_fp16,
        model_outputs={"logits": logits_cold_fp16},
        num_context_logits_prefix_sum=[0, 1, 2, 3],
        resource_manager=None,
    )
    assert st_cold_fp16.sampler_event is not None
    st_cold_fp16.sampler_event.synchronize()
    assert int(st_cold_fp16.host.new_tokens[0, 0, 0]) == 2
    assert float(logits_cold_fp16[0, 2]) == 65504.0
    assert st_cold_fp16.host.invalid_embedding_bias_requests == [
        (85, "Embedding bias values must be finite"),
        (101, "Embedding bias values must be finite"),
    ]
    # Direct apply_bias caller (invalid_requests=None) on cold-staged 65520.0 and 65519.9999999
    # payloads also rejects both with ValueError when FP16 logits are observed.
    for direct_idx, bad_val in enumerate((65520.0, 65519.9999999)):
        cold_direct_cache = EmbeddingBiasCache(
            max_seq_slots=2, vocab_size=8, logit_dtype=None, device=torch.device("cuda")
        )
        cold_direct_req = _make_req(102 + direct_idx, 0, ((2, bad_val),))
        cold_direct_cache.prepare_request(cold_direct_req)
        with pytest.raises(ValueError, match="Embedding bias values must be finite"):
            cold_direct_cache.apply_bias(
                torch.zeros((1, 8), dtype=torch.float16, device="cuda"),
                [cold_direct_req],
                torch.tensor([1], dtype=torch.int32),
            )

    # FP64 logits and sparse biases must preserve full FP64 precision through validation,
    # storage, and kernel loading:
    # (1) 16_777_217.0 + 2.0 == 16_777_219.0 (FP32 intermediate would yield 16_777_218.0).
    # (2) Logits [-1.0, 2**-25] with non-FP32-representable bias 1.0 + 2**-24 on token 0:
    #     exact FP64 yields [2**-24, 2**-25] (winner = token 0), whereas FP32 bias storage
    #     rounds 1.0 + 2**-24 to 1.0 -> [0.0, 2**-25] (wrong winner = token 1).
    # (3) Large finite FP64 bias 1e100 (> float32.max) succeeds while inf is rejected.
    fp64_cache = EmbeddingBiasCache(
        max_seq_slots=4,
        vocab_size=8,
        logit_dtype=torch.float64,
        device=torch.device("cuda"),
    )
    fp64_req_int = _make_req(87, 0, ((0, 2.0),))
    fp64_logits_int = torch.zeros((1, 8), dtype=torch.float64, device="cuda")
    fp64_logits_int[0, 0] = 16_777_217.0
    fp64_cache.apply_bias(fp64_logits_int, [fp64_req_int], torch.tensor([1], dtype=torch.int32))
    assert fp64_logits_int[0, 0].item() == 16_777_219.0

    non_f32_bias = 1.0 + 2.0**-24
    fp64_req_prec = _make_req(88, 1, ((0, non_f32_bias),))
    fp64_logits_prec = torch.full((1, 8), -100.0, dtype=torch.float64, device="cuda")
    fp64_logits_prec[0, 0] = -1.0
    fp64_logits_prec[0, 1] = 2.0**-25
    fp64_dense_ref = fp64_logits_prec.clone()
    fp64_dense_ref[0, 0] = fp64_dense_ref[0, 0] + torch.tensor(
        non_f32_bias, dtype=torch.float64, device="cuda"
    )
    fp64_cache.apply_bias(fp64_logits_prec, [fp64_req_prec], torch.tensor([1], dtype=torch.int32))
    assert torch.equal(fp64_logits_prec, fp64_dense_ref)
    assert int(torch.argmax(fp64_logits_prec[0]).item()) == 0

    fp64_req_large = _make_req(89, 2, ((3, 1e100),))
    fp64_logits_large = torch.zeros((1, 8), dtype=torch.float64, device="cuda")
    fp64_cache.apply_bias(fp64_logits_large, [fp64_req_large], torch.tensor([1], dtype=torch.int32))
    assert fp64_logits_large[0, 3].item() == 1e100

    # Full PyExecutor admission + sampling for BOTH known FP64 LMHead and cold unknown-dtype
    # executor (with_custom_logits_processor=True): BOTH must preserve non-FP32-representable
    # bias (1.0 + 2**-24) AND large finite FP64 bias (1e100) at admission while rejecting inf,
    # and the first FP64 apply_bias step must perform ZERO CUDA allocations (succeeding even
    # when CUDA torch.empty raises OutOfMemoryError during apply_bias).
    orig_torch_empty = torch.empty

    def _oom_cuda_empty(*args, **kwargs):
        dev = kwargs.get("device")
        if dev is not None and torch.device(dev).type == "cuda":
            raise torch.OutOfMemoryError("injected CUDA OOM during first apply_bias")
        return orig_torch_empty(*args, **kwargs)

    for with_lp in (False, True):
        fp64_exec = _build_executor(
            vocab_size=8,
            lm_head_dtype=(torch.bfloat16 if with_lp else torch.float64),
            with_custom_logits_processor=with_lp,
        )
        base_id = 90 if not with_lp else 93
        r_prec = _make_req(base_id, 0, ((0, non_f32_bias),))
        r_huge = _make_req(base_id + 1, 1, ((2, 1e100),))
        r_inf = _make_req(base_id + 2, 2, ((2, float("inf")),))
        fetched = [r_prec, r_huge, r_inf]
        expected_admitted = [r_prec, r_huge]
        fp64_exec._fetch_new_requests = lambda _wq, _ar, _f=fetched: list(_f)
        admitted_fp64 = fp64_exec._fetch_and_activate_new_requests()
        assert admitted_fp64 == expected_admitted
        assert (
            "must be finite"
            in fp64_exec._await_single_response(base_id + 2, timeout=1.0)[0].error_msg
        )
        sched_fp64 = ScheduledRequests()
        sched_fp64.context_requests_last_chunk = expected_admitted
        fp64_exec.sampler.setup_sampler_step(sched_fp64)
        logits_fp64 = torch.full((2, 8), -100.0, dtype=torch.float64, device="cuda")
        logits_fp64[0, 0] = -1.0
        logits_fp64[0, 1] = 2.0**-25
        logits_fp64[1, :] = 0.0
        ref_fp64 = logits_fp64.clone()
        ref_fp64[0, 0] = ref_fp64[0, 0] + torch.tensor(
            non_f32_bias, dtype=torch.float64, device="cuda"
        )
        ref_fp64[1, 2] = ref_fp64[1, 2] + torch.tensor(1e100, dtype=torch.float64, device="cuda")

        fp64_bias_cache = fp64_exec.sampler._embedding_bias_cache
        assert fp64_bias_cache is not None
        orig_apply_bias = fp64_bias_cache.apply_bias

        def _zero_alloc_apply_bias(*args, _orig=orig_apply_bias, **kwargs):
            allocs_before = torch.cuda.memory_stats()["allocation.all.allocated"]
            with monkeypatch.context() as inner_mp:
                inner_mp.setattr(torch, "empty", _oom_cuda_empty)
                _orig(*args, **kwargs)
            assert torch.cuda.memory_stats()["allocation.all.allocated"] == allocs_before

        with monkeypatch.context() as mp:
            mp.setattr(fp64_bias_cache, "apply_bias", _zero_alloc_apply_bias)
            st_fp64 = fp64_exec.sampler.sample_async(
                sched_fp64,
                model_outputs={"logits": logits_fp64},
                num_context_logits_prefix_sum=[0, 1, 2],
                resource_manager=None,
            )
        assert st_fp64.sampler_event is not None
        st_fp64.sampler_event.synchronize()
        assert torch.equal(logits_fp64, ref_fp64)
        assert int(st_fp64.host.new_tokens[0, 0, 0]) == 0
        assert int(st_fp64.host.new_tokens[0, 1, 0]) == 2

    # Cold unknown-dtype executor admitting [valid, 1e100] and observing FP32 logits on step 0:
    # (1) Step 0 isolates ONLY the overflowing 1e100 request while the peer (staged in float64)
    #     applies cleanly with zero CUDA allocations.
    # (2) Step 1 admits a new warm request (stored in compact float32) and runs a mixed
    #     cold-float64 + warm-float32 batch in one Triton launch (BIAS_DTYPE_MODE == 2) with
    #     zero CUDA allocations.
    cold_f32_exec = _build_executor(
        vocab_size=8, lm_head_dtype=torch.bfloat16, with_custom_logits_processor=True
    )
    c_ok = _make_req(96, 0, ((5, 12.0),))
    c_huge = _make_req(97, 1, ((2, 1e100),))
    cold_f32_exec._fetch_new_requests = lambda _wq, _ar: [c_ok, c_huge]
    assert cold_f32_exec._fetch_and_activate_new_requests() == [c_ok, c_huge]
    sched_cf32 = ScheduledRequests()
    sched_cf32.context_requests_last_chunk = [c_ok, c_huge]
    cold_f32_exec.sampler.setup_sampler_step(sched_cf32)
    logits_cf32 = torch.zeros((2, 8), dtype=torch.float32, device="cuda")
    cf32_cache = cold_f32_exec.sampler._embedding_bias_cache
    assert cf32_cache is not None
    orig_cf32_apply = cf32_cache.apply_bias

    def _zero_alloc_cf32(*args, _orig=orig_cf32_apply, **kwargs):
        allocs_before = torch.cuda.memory_stats()["allocation.all.allocated"]
        with monkeypatch.context() as inner_mp:
            inner_mp.setattr(torch, "empty", _oom_cuda_empty)
            _orig(*args, **kwargs)
        assert torch.cuda.memory_stats()["allocation.all.allocated"] == allocs_before

    with monkeypatch.context() as mp:
        mp.setattr(cf32_cache, "apply_bias", _zero_alloc_cf32)
        st_cf32 = cold_f32_exec.sampler.sample_async(
            sched_cf32,
            model_outputs={"logits": logits_cf32},
            num_context_logits_prefix_sum=[0, 1, 2],
            resource_manager=None,
        )
    assert st_cf32.sampler_event is not None
    st_cf32.sampler_event.synchronize()
    assert int(st_cf32.host.new_tokens[0, 0, 0]) == 5
    assert st_cf32.host.invalid_embedding_bias_requests == [
        (97, "Embedding bias values must be finite")
    ]
    cold_f32_exec._update_requests(st_cf32)
    assert "must be finite" in cold_f32_exec._await_single_response(97, timeout=1.0)[0].error_msg
    assert cold_f32_exec.active_requests == [c_ok]

    # Step 1: admit warm FP32 request alongside surviving cold FP64-staged request (mixed mode).
    w_f32 = _make_req(98, 2, ((7, 9.0),))
    cold_f32_exec._fetch_new_requests = lambda _wq, _ar: [w_f32]
    assert cold_f32_exec._fetch_and_activate_new_requests() == [w_f32]
    cold_pid = cf32_cache._slot_to_request[0][1]
    warm_pid = cf32_cache._admitted_requests[98]
    assert cf32_cache._bias_payloads[cold_pid].values.dtype == torch.float64
    assert cf32_cache._bias_payloads[warm_pid].values.dtype == torch.float32
    sched_mix = ScheduledRequests()
    sched_mix.context_requests_last_chunk = [c_ok, w_f32]
    cold_f32_exec.sampler.setup_sampler_step(sched_mix)
    logits_mix = torch.zeros((2, 8), dtype=torch.float32, device="cuda")
    with monkeypatch.context() as mp:
        mp.setattr(cf32_cache, "apply_bias", _zero_alloc_cf32)
        st_mix = cold_f32_exec.sampler.sample_async(
            sched_mix,
            model_outputs={"logits": logits_mix},
            num_context_logits_prefix_sum=[0, 1, 2],
            resource_manager=None,
        )
    assert st_mix.sampler_event is not None
    st_mix.sampler_event.synchronize()
    assert float(logits_mix[0, 5]) == 12.0
    assert float(logits_mix[1, 7]) == 9.0
    assert int(st_mix.host.new_tokens[0, 0, 0]) == 5
    assert int(st_mix.host.new_tokens[0, 2, 0]) == 7

    # Also verify mixed cold-float64 + warm-float32 batch on FP16 logits preserves exact
    # dense FP16 rounding for both rows.
    cold_f16_mix = _build_executor(
        vocab_size=8, lm_head_dtype=torch.bfloat16, with_custom_logits_processor=True
    )
    c16_ok = _make_req(99, 0, ((2, 65505.0),))
    cold_f16_mix._fetch_new_requests = lambda _wq, _ar: [c16_ok]
    assert cold_f16_mix._fetch_and_activate_new_requests() == [c16_ok]
    sched_c16 = ScheduledRequests()
    sched_c16.context_requests_last_chunk = [c16_ok]
    cold_f16_mix.sampler.setup_sampler_step(sched_c16)
    st_c16 = cold_f16_mix.sampler.sample_async(
        sched_c16,
        model_outputs={"logits": torch.zeros((1, 8), dtype=torch.float16, device="cuda")},
        num_context_logits_prefix_sum=[0, 1],
        resource_manager=None,
    )
    assert st_c16.sampler_event is not None
    st_c16.sampler_event.synchronize()
    w16_round = _make_req(100, 1, ((0, 64.015625),))
    cold_f16_mix._fetch_new_requests = lambda _wq, _ar: [w16_round]
    assert cold_f16_mix._fetch_and_activate_new_requests() == [w16_round]
    f16_mix_cache = cold_f16_mix.sampler._embedding_bias_cache
    assert f16_mix_cache is not None
    assert f16_mix_cache._bias_payloads[f16_mix_cache._slot_to_request[0][1]].values.dtype == (
        torch.float64
    )
    assert f16_mix_cache._bias_payloads[f16_mix_cache._admitted_requests[100]].values.dtype == (
        torch.float32
    )
    sched_f16_mix = ScheduledRequests()
    sched_f16_mix.context_requests_last_chunk = [c16_ok, w16_round]
    cold_f16_mix.sampler.setup_sampler_step(sched_f16_mix)
    logits_f16_mix = torch.full((2, 8), -100.0, dtype=torch.float16, device="cuda")
    logits_f16_mix[0, :] = 0.0
    logits_f16_mix[1, 0] = -64.0
    logits_f16_mix[1, 1] = 0.0078125
    ref_f16_mix = logits_f16_mix.clone()
    ref_f16_mix[0, 2] = ref_f16_mix[0, 2] + torch.tensor(
        65505.0, dtype=torch.float16, device="cuda"
    )
    ref_f16_mix[1, 0] = ref_f16_mix[1, 0] + torch.tensor(
        64.015625, dtype=torch.float16, device="cuda"
    )
    st_f16_mix = cold_f16_mix.sampler.sample_async(
        sched_f16_mix,
        model_outputs={"logits": logits_f16_mix},
        num_context_logits_prefix_sum=[0, 1, 2],
        resource_manager=None,
    )
    assert st_f16_mix.sampler_event is not None
    st_f16_mix.sampler_event.synchronize()
    assert torch.equal(logits_f16_mix, ref_f16_mix)
    assert int(st_f16_mix.host.new_tokens[0, 0, 0]) == 2
    assert int(st_f16_mix.host.new_tokens[0, 1, 0]) == 1

    # Midpoint rounding consistency between cold FP64-staged and warm FP32-staged payloads on
    # BOTH FP16 and BF16 logits (in both uniform cold-FP64 and mixed cold-FP64 + warm-FP32
    # launches): cold FP64 values must convert through FP32 -> target just like warm FP32
    # storage and dense float32 -> target reference.
    for mid_idx, (target_dtype, half_ulp, mid_bias) in enumerate(
        (
            (torch.float16, 2.0**-11, 1.0 + 2.0**-11 + 2.0**-35),
            (torch.bfloat16, 2.0**-8, 1.0 + 2.0**-8 + 2.0**-35),
        )
    ):
        mid_exec = _build_executor(
            vocab_size=8, lm_head_dtype=torch.bfloat16, with_custom_logits_processor=True
        )
        cold_mid = _make_req(110 + mid_idx * 10, 0, ((0, mid_bias),))
        mid_exec._fetch_new_requests = lambda _wq, _ar, _r=cold_mid: [_r]
        assert mid_exec._fetch_and_activate_new_requests() == [cold_mid]
        mid_cache = mid_exec.sampler._embedding_bias_cache
        assert mid_cache is not None and mid_cache._num_fp64_payloads == 1

        # (a) Uniform cold FP64 storage (BIAS_DTYPE_MODE == 1) on target_dtype logits:
        sched_mid_cold = ScheduledRequests()
        sched_mid_cold.context_requests_last_chunk = [cold_mid]
        mid_exec.sampler.setup_sampler_step(sched_mid_cold)
        logits_mid_cold = torch.full((1, 8), -100.0, dtype=target_dtype, device="cuda")
        logits_mid_cold[0, 0] = -1.0
        logits_mid_cold[0, 1] = half_ulp
        ref_mid_1 = logits_mid_cold.clone()
        ref_mid_1[0, 0] = ref_mid_1[0, 0] + torch.tensor(
            mid_bias, dtype=torch.float32, device="cuda"
        ).to(target_dtype)
        st_mid_cold = mid_exec.sampler.sample_async(
            sched_mid_cold,
            model_outputs={"logits": logits_mid_cold},
            num_context_logits_prefix_sum=[0, 1],
            resource_manager=None,
        )
        assert st_mid_cold.sampler_event is not None
        st_mid_cold.sampler_event.synchronize()
        assert torch.equal(logits_mid_cold, ref_mid_1)
        assert int(st_mid_cold.host.new_tokens[0, 0, 0]) == 1

        # (b) Mixed cold FP64 + warm FP32 storage (BIAS_DTYPE_MODE == 2) in one launch:
        # give warm_mid a distinct tuple with the exact same token-0 midpoint bias so it
        # uploads as a fresh warm FP32 payload alongside the surviving cold FP64 payload.
        warm_mid = _make_req(111 + mid_idx * 10, 1, ((0, mid_bias), (7, 0.0)))
        mid_exec._fetch_new_requests = lambda _wq, _ar, _r=warm_mid: [_r]
        assert mid_exec._fetch_and_activate_new_requests() == [warm_mid]
        assert mid_cache._bias_payloads[mid_cache._slot_to_request[0][1]].is_fp64 is True
        assert (
            mid_cache._bias_payloads[mid_cache._admitted_requests[warm_mid.py_request_id]].is_fp64
            is False
        )
        assert mid_cache._num_fp64_payloads == 1
        assert len(mid_cache._bias_payloads) == 2

        sched_mid_mix = ScheduledRequests()
        sched_mid_mix.context_requests_last_chunk = [cold_mid, warm_mid]
        mid_exec.sampler.setup_sampler_step(sched_mid_mix)
        logits_mid_mix = torch.full((2, 8), -100.0, dtype=target_dtype, device="cuda")
        logits_mid_mix[:, 0] = -1.0
        logits_mid_mix[:, 1] = half_ulp
        ref_mid_2 = logits_mid_mix.clone()
        bias_f32_to_target = torch.tensor(mid_bias, dtype=torch.float32, device="cuda").to(
            target_dtype
        )
        ref_mid_2[:, 0] = ref_mid_2[:, 0] + bias_f32_to_target
        st_mid_mix = mid_exec.sampler.sample_async(
            sched_mid_mix,
            model_outputs={"logits": logits_mid_mix},
            num_context_logits_prefix_sum=[0, 1, 2],
            resource_manager=None,
        )
        assert st_mid_mix.sampler_event is not None
        st_mid_mix.sampler_event.synchronize()
        assert torch.equal(logits_mid_mix, ref_mid_2)
        assert torch.equal(logits_mid_mix[0], logits_mid_mix[1])
        assert int(st_mid_mix.host.new_tokens[0, 0, 0]) == 1
        assert int(st_mid_mix.host.new_tokens[0, 1, 0]) == 1

        # Also verify a first foreign-stream read while BOTH FP64 and FP32 payloads are resident
        # issues wait_event on both payloads' upload_events and computes exact mixed logits.
        foreign_mix_stream = torch.cuda.Stream()
        cold_payload_ev = mid_cache._bias_payloads[mid_cache._slot_to_request[0][1]].upload_event
        warm_payload_ev = mid_cache._bias_payloads[mid_cache._slot_to_request[1][1]].upload_event
        foreign_mix_logits = torch.full((2, 8), -100.0, dtype=target_dtype, device="cuda")
        foreign_mix_logits[:, 0] = -1.0
        foreign_mix_logits[:, 1] = half_ulp
        foreign_waits: list[tuple[int, torch.cuda.Event]] = []
        orig_foreign_wait = torch.cuda.Stream.wait_event

        def _record_foreign_mix_wait(self_stream, event):
            foreign_waits.append((self_stream.cuda_stream, event))
            return orig_foreign_wait(self_stream, event)

        foreign_mix_stream.wait_stream(torch.cuda.current_stream())
        with monkeypatch.context() as mp:
            mp.setattr(torch.cuda.Stream, "wait_event", _record_foreign_mix_wait)
            with torch.cuda.stream(foreign_mix_stream):
                mid_cache.apply_bias(
                    foreign_mix_logits,
                    [cold_mid, warm_mid],
                    torch.tensor([1, 1], dtype=torch.int32),
                )
        foreign_mix_stream.synchronize()
        assert (foreign_mix_stream.cuda_stream, cold_payload_ev) in foreign_waits
        assert (foreign_mix_stream.cuda_stream, warm_payload_ev) in foreign_waits
        assert torch.equal(foreign_mix_logits, ref_mid_2)

        # Evicting the cold payload returns _num_fp64_payloads to 0 (uniform FP32 fast path).
        mid_exec._free_request_resources(cold_mid)
        mid_cache._evict_inactive(force_all=True)
        assert mid_cache._num_fp64_payloads == 0
        assert len(mid_cache._bias_payloads) == 1

    # Clean up remaining live requests.
    executor._free_request_resources(live_req)
    executor._free_request_resources(incoming_dup_req)
    assert len(executor.sampler._embedding_bias_cache._admitted_requests) == 0
    assert len(executor.sampler._embedding_bias_cache._slot_to_request) == 0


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

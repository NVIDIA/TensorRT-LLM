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
"""Tests for how Cosmos3 fetches its guardrail checkpoint.

No GPU, no network: ``snapshot_download`` is replaced with a recorder.
"""

import contextlib

import huggingface_hub
import pytest
import torch
from huggingface_hub.errors import GatedRepoError

from tensorrt_llm._torch.visual_gen.models.cosmos3.guardrails import (
    GUARDRAIL_ALLOW_PATTERNS,
    GUARDRAIL_HF_REPO,
    GUARDRAIL_REVISION,
    agree_guardrails_disabled,
    download_guardrail_checkpoint,
    is_text_blocked,
)

pytestmark = [pytest.mark.cpu_only, pytest.mark.cosmos3]


class _RecordingSnapshotDownload:
    """Stand-in for huggingface_hub.snapshot_download that scripts its outcomes."""

    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


class _GatedRepo(GatedRepoError):
    """A GatedRepoError that skips HfHubHTTPError.__init__.

    Depending on the huggingface_hub version that constructor demands a live
    ``requests.Response``; the code under test only needs the exception type.
    """

    def __init__(self):
        Exception.__init__(self, "gated")


def _pinned(call):
    return (call["repo_id"], call["revision"], call["allow_patterns"])


def _install(monkeypatch, fake):
    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake)
    return fake


def test_allow_patterns_name_exactly_the_two_subtrees_the_guardrail_loads():
    # The download tests compare calls against this constant, so they cannot
    # notice it regressing to None or to the whole repo. Pin the literal here.
    assert GUARDRAIL_ALLOW_PATTERNS == ["blocklist/*", "face_blur_filter/*"]


class TestDownloadGuardrailCheckpoint:
    def test_cache_hit_makes_one_offline_call(self, monkeypatch, tmp_path):
        fake = _install(monkeypatch, _RecordingSnapshotDownload([str(tmp_path)]))

        assert download_guardrail_checkpoint() == str(tmp_path)

        assert len(fake.calls) == 1
        assert fake.calls[0]["local_files_only"] is True
        assert _pinned(fake.calls[0]) == (
            GUARDRAIL_HF_REPO,
            GUARDRAIL_REVISION,
            GUARDRAIL_ALLOW_PATTERNS,
        )

    def test_cache_miss_downloads_with_the_same_mask_and_pin(self, monkeypatch, tmp_path):
        fake = _install(
            monkeypatch, _RecordingSnapshotDownload([FileNotFoundError(), str(tmp_path)])
        )

        assert download_guardrail_checkpoint() == str(tmp_path)

        assert len(fake.calls) == 2
        assert fake.calls[0]["local_files_only"] is True
        assert "local_files_only" not in fake.calls[1]
        # Dropping the mask on either path restores the 17 GB full-repo fetch.
        for call in fake.calls:
            assert _pinned(call) == (
                GUARDRAIL_HF_REPO,
                GUARDRAIL_REVISION,
                GUARDRAIL_ALLOW_PATTERNS,
            )

    def test_gated_repo_is_reported_as_value_error(self, monkeypatch):
        _install(monkeypatch, _RecordingSnapshotDownload([FileNotFoundError(), _GatedRepo()]))

        with pytest.raises(ValueError, match="accepted the terms of use") as excinfo:
            download_guardrail_checkpoint()

        assert isinstance(excinfo.value.__cause__, GatedRepoError)


class _TextChecker:
    """Unsafe texts are the ones in ``blocked``; a text in ``failing`` raises ``error``."""

    def __init__(self, blocked=(), failing=(), error=None):
        self.blocked, self.failing, self.error = set(blocked), set(failing), error
        self.texts = []

    def check_text_safety(self, text):
        self.texts.append(text)
        if text in self.failing:
            raise self.error
        return text not in self.blocked


class TestIsTextBlocked:
    """Every rank reaches the broadcast, also when the rank-0 check raises."""

    TEXTS = ["first caption", "second caption", "negative"]

    @staticmethod
    def _fake_dist(monkeypatch, rank0_decision=None):
        """Initialized torch.distributed whose broadcast records the value sent.

        ``rank0_decision``: the value rank 0 sends, as seen by a non-zero rank (None: keep the
        caller's tensor, as on rank 0).
        """
        sent = []

        def broadcast(tensor, src):
            assert src == 0
            if rank0_decision is not None:
                tensor.fill_(rank0_decision)
            sent.append(int(tensor.item()))

        monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
        monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
        monkeypatch.setattr(torch.distributed, "broadcast", broadcast)
        return sent

    @classmethod
    def _run(cls, checker, offload_context=contextlib.nullcontext):
        return is_text_blocked(
            cls.TEXTS, checker, device=torch.device("cpu"), offload_context=offload_context
        )

    @pytest.mark.parametrize("blocked_index,expected", [(None, 0), (0, 1), (2, 1)])
    def test_rank_zero_decision_is_unchanged(self, monkeypatch, blocked_index, expected):
        sent = self._fake_dist(monkeypatch)
        blocked = [] if blocked_index is None else [self.TEXTS[blocked_index]]
        checker = _TextChecker(blocked=blocked)
        assert self._run(checker) is bool(expected)
        assert sent == [expected]
        stop = len(self.TEXTS) if blocked_index is None else blocked_index + 1
        assert checker.texts == self.TEXTS[:stop]

    @pytest.mark.parametrize("decision", [0, 1])
    def test_non_zero_rank_returns_the_broadcast_decision(self, monkeypatch, decision):
        sent = self._fake_dist(monkeypatch, rank0_decision=decision)
        assert self._run(None) is bool(decision)
        assert sent == [decision]

    def test_rank_zero_check_error_is_broadcast_then_reraised(self, monkeypatch):
        sent = self._fake_dist(monkeypatch)
        error = torch.cuda.OutOfMemoryError("guard model OOM")
        checker = _TextChecker(failing=[self.TEXTS[1]], error=error)
        with pytest.raises(torch.cuda.OutOfMemoryError) as excinfo:
            self._run(checker)
        assert excinfo.value is error
        # The other ranks were sent the failure code instead of hanging in the broadcast.
        assert sent == [2]

    def test_rank_zero_offload_context_error_is_broadcast_then_reraised(self, monkeypatch):
        sent = self._fake_dist(monkeypatch)
        error = RuntimeError("onload failed")

        @contextlib.contextmanager
        def failing_offload():
            raise error
            yield

        checker = _TextChecker()
        with pytest.raises(RuntimeError) as excinfo:
            self._run(checker, offload_context=failing_offload)
        assert excinfo.value is error
        assert checker.texts == []
        assert sent == [2]

    def test_non_zero_rank_raises_when_rank_zero_failed(self, monkeypatch):
        sent = self._fake_dist(monkeypatch, rank0_decision=2)
        with pytest.raises(RuntimeError, match="text guardrail failed on rank 0"):
            self._run(None)
        assert sent == [2]

    def test_single_process_check_error_is_raised(self):
        error = ValueError("bad text")
        checker = _TextChecker(failing=[self.TEXTS[0]], error=error)
        with pytest.raises(ValueError) as excinfo:
            self._run(checker)
        assert excinfo.value is error


class TestAgreeGuardrailsDisabled:
    """Every rank ends with rank 0's opt-out, broadcast on the CPU."""

    @staticmethod
    def _fake_dist(monkeypatch, *, rank, world_size=2, rank0_value=None):
        """Initialized torch.distributed whose broadcast records the value sent and, on a
        non-zero rank, delivers ``rank0_value``."""
        sent = []

        def broadcast(tensor, src):
            assert src == 0 and tensor.device.type == "cpu"
            sent.append(int(tensor.item()))
            if rank0_value is not None:
                tensor.fill_(rank0_value)

        monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
        monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
        monkeypatch.setattr(torch.distributed, "get_world_size", lambda *args: world_size)
        monkeypatch.setattr(torch.distributed, "get_rank", lambda *args: rank)
        monkeypatch.setattr(torch.distributed, "broadcast", broadcast)
        return sent

    @pytest.mark.parametrize("disabled", [False, True])
    def test_rank_zero_sends_its_own_value(self, monkeypatch, disabled):
        sent = self._fake_dist(monkeypatch, rank=0)
        assert agree_guardrails_disabled(disabled) is disabled
        assert sent == [int(disabled)]

    @pytest.mark.parametrize("local,rank0", [(False, 1), (True, 0), (True, 1), (False, 0)])
    def test_non_zero_rank_takes_rank_zeros_value(self, monkeypatch, local, rank0):
        sent = self._fake_dist(monkeypatch, rank=1, rank0_value=rank0)
        assert agree_guardrails_disabled(local) is bool(rank0)
        assert sent == [int(local)]

    @pytest.mark.parametrize("disabled", [False, True])
    def test_one_rank_does_not_broadcast(self, monkeypatch, disabled):
        sent = self._fake_dist(monkeypatch, rank=0, world_size=1)
        assert agree_guardrails_disabled(disabled) is disabled
        assert sent == []

    def test_without_a_process_group_the_local_value_is_kept(self):
        if torch.distributed.is_available():
            assert not torch.distributed.is_initialized()
        assert agree_guardrails_disabled(True) is True
        assert agree_guardrails_disabled(False) is False

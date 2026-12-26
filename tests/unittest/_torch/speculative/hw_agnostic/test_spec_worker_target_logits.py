# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The one-model spec worker's target-logits hook and the engine gather of vocabulary-sharded logits."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

import tensorrt_llm._torch.distributed as distributed
from tensorrt_llm._torch.models.modeling_speculative import SpecDecOneEngineForCausalLM
from tensorrt_llm._torch.modules.linear import TensorParallelMode
from tensorrt_llm._torch.modules.logits_processor import LogitsProcessor
from tensorrt_llm._torch.pyexecutor.engine.runners.decoder import DecoderRunner
from tensorrt_llm._torch.speculative import interface
from tensorrt_llm._torch.speculative.eagle3 import Eagle3OneModelWorker
from tensorrt_llm._torch.speculative.interface import SpecMetadata, SpecWorkerBase

pytestmark = pytest.mark.cpu_only


class _RecordingLogitsProcessor:
    def __init__(self, logits):
        self.logits = logits
        self.calls = []

    def forward(self, *args):
        self.calls.append(args)
        return self.logits


@pytest.mark.parametrize("shard_state", [False, True])
def test_default_target_logits_are_the_logits_processors(shard_state):
    logits = torch.randn(3, 16)
    processor = _RecordingLogitsProcessor(logits)
    hidden, lm_head, attn_metadata = torch.randn(3, 8), object(), object()
    # A worker without a vocab-parallel path: the metadata is not even read.
    worker = object.__new__(Eagle3OneModelWorker)
    SpecWorkerBase.__init__(worker)
    if shard_state:
        # Shard state on a worker whose acceptance does not verify on the shard.
        worker.verifies_on_target_shard = False
        worker._vocab_parallel_argmax = worker._samples_sharded_temperature = True

    out = SpecWorkerBase.target_logits(
        worker, hidden, lm_head, processor, attn_metadata, object(), object()
    )

    assert out is logits
    assert len(processor.calls) == 1
    args = processor.calls[0]
    assert args[0] is hidden and args[1] is lm_head and args[2] is attn_metadata
    assert args[3] is True


def _generation_request(post_processors, tokens=(1, 2, 3)):
    return SimpleNamespace(
        py_request_id=7,
        py_logits_post_processors=post_processors,
        py_beam_width=1,
        get_beam_width_by_iter=lambda for_next_iteration: 1,
        get_tokens=lambda beam: list(tokens),
    )


def _engine(vocab_size=None, attention_dp=False):
    engine = object.__new__(DecoderRunner)
    engine._mapping = SimpleNamespace(
        is_last_pp_rank=lambda: True,
        enable_attention_dp=attention_dp,
        tp_rank=3,
        has_cp_helix=lambda: False,
        tp_group_shares_requests=not attention_dp,
    )
    engine._model = SimpleNamespace(lm_head=SimpleNamespace(num_embeddings=vocab_size))
    return engine


def _scheduled(*requests):
    return SimpleNamespace(
        context_requests=[], generation_requests=list(requests), all_requests=lambda: list(requests)
    )


def _recording_allgather(monkeypatch, vocab):
    calls = []

    def allgather(tensor, mapping, dim=-1):
        calls.append((tensor, mapping, dim))
        return tensor.repeat(1, vocab // tensor.shape[1])

    monkeypatch.setattr(distributed, "allgather", allgather)
    return calls


@pytest.mark.parametrize("helix", [False, True], ids=["tp", "helix_attention_dp"])
def test_sharded_logits_are_gathered_for_post_processors(
    monkeypatch: pytest.MonkeyPatch, helix: bool
) -> None:
    from tensorrt_llm.mapping import CpType, Mapping

    calls = _recording_allgather(monkeypatch, vocab=32)

    def penalize(req_id: int, rows: torch.Tensor, tokens: list, s: object, c: object) -> None:
        assert rows.shape == (1, 1, 32)
        rows[..., 26] = -req_id

    first, second = _generation_request([penalize]), _generation_request([penalize])
    second.py_request_id = 8
    first.py_draft_tokens = [10, 11, 12]
    second.py_draft_tokens = [13, 14, 15]
    shard = torch.ones(8, 8, dtype=torch.bfloat16)
    engine = _engine()
    if helix:
        engine._mapping = Mapping(
            world_size=4,
            rank=3,
            tp_size=1,
            cp_size=4,
            cp_config={"cp_type": CpType.HELIX},
            enable_attention_dp=True,
        )

    outputs = {"logits": shard, "logits_vocab_shard": True}
    engine._execute_logit_post_processors(_scheduled(first, second), outputs)
    assert outputs["logits_vocab_shard"] and outputs["logits"] is shard
    expected = torch.ones_like(shard)
    expected[0, 2], expected[4, 2] = -7, -8
    torch.testing.assert_close(shard, expected)

    ((tensor, group, dim),) = calls
    assert tensor is shard and dim == -1
    if helix:
        assert group.tp_size == 4 and group.cp_size == 1 and group.tp_group_shares_requests
    else:
        assert group is engine._mapping


def test_sharded_logits_without_post_processors_are_not_gathered(monkeypatch):
    calls = _recording_allgather(monkeypatch, vocab=32)

    _engine(attention_dp=True)._execute_logit_post_processors(
        _scheduled(_generation_request(None)),
        {"logits": torch.ones(1, 8, dtype=torch.bfloat16), "logits_vocab_shard": True},
    )

    assert calls == []


def test_full_logits_are_never_gathered(monkeypatch):
    calls = _recording_allgather(monkeypatch, vocab=32)
    seen = []
    request = _generation_request(
        [lambda req_id, rows, tokens, s, c: seen.append(tuple(rows.shape))]
    )

    _engine()._execute_logit_post_processors(_scheduled(request), {"logits": torch.ones(1, 32)})

    assert calls == []
    assert seen == [(1, 1, 32)]


def test_sharded_logits_drop_the_vocab_padding(monkeypatch):
    # 4 ranks x 8 columns hold a 30-token vocabulary: the gather's last 2 columns are TP padding.
    _recording_allgather(monkeypatch, vocab=32)
    seen = []
    request = _generation_request(
        [lambda req_id, rows, tokens, s, c: seen.append(tuple(rows.shape))]
    )

    shard = torch.ones(1, 8, dtype=torch.bfloat16)
    _engine(vocab_size=30)._execute_logit_post_processors(
        _scheduled(request), {"logits": shard, "logits_vocab_shard": True}
    )

    assert seen == [(1, 1, 30)]
    assert shard[0, -2:].tolist() == [1, 1]


def test_sharded_logits_under_attention_dp_raise(monkeypatch):
    calls = _recording_allgather(monkeypatch, vocab=32)
    request = _generation_request([lambda *args: None])

    with pytest.raises(RuntimeError, match="attention DP"):
        _engine(attention_dp=True)._execute_logit_post_processors(
            _scheduled(request),
            {"logits": torch.ones(1, 8, dtype=torch.bfloat16), "logits_vocab_shard": True},
        )
    assert calls == []


def test_the_spec_model_hands_the_workers_target_logits_to_its_forward():
    hidden = torch.randn(4, 8)
    gather_ids = torch.tensor([1, 3])
    calls = {}

    class Worker:
        reads_lm_head_dtype_logits = False

        def takes_vocab_sharded_target_logits(self, *args):
            return False

        def target_logits(self, *args):
            calls["target_logits"] = args
            return "worker logits"

        def __call__(self, **kwargs):
            calls["forward"] = kwargs
            return "worker outputs"

    model = object.__new__(SpecDecOneEngineForCausalLM)
    torch.nn.Module.__init__(model)
    model.model = lambda **kwargs: hidden
    model.layer_idx = -1
    model.spec_worker = Worker()
    model.spec_decode_fast_paths = False
    model.lm_head, model.logits_processor, model.draft_model = "lm_head", "processor", "drafter"
    spec_metadata = SpecMetadata(
        max_num_requests=1,
        max_draft_len=0,
        max_total_draft_tokens=0,
        gather_ids=gather_ids,
        skip_verify_row_gather=False,
    )
    attn_metadata = SimpleNamespace(padded_num_tokens=None, num_tokens=4)

    out = SpecDecOneEngineForCausalLM.forward(
        model, attn_metadata, input_ids=torch.arange(4), spec_metadata=spec_metadata
    )

    assert out == "worker outputs"
    rows, *rest = calls["target_logits"]
    assert torch.equal(rows, hidden[gather_ids])
    assert rest == ["lm_head", "processor", attn_metadata, spec_metadata, "drafter"]
    assert calls["forward"]["logits"] == "worker logits"


@pytest.mark.parametrize("mode", ["identity", "context", "shorter"])
def test_verify_row_gather_preserves_rows_and_only_bypasses_identity(
    mode: str,
) -> None:
    hidden = torch.arange(24).reshape(4, 6)
    gather_ids = torch.tensor(
        [1, 3] if mode == "context" else [0, 1] if mode == "shorter" else [0, 1, 2, 3]
    )
    worker = SimpleNamespace(
        reads_lm_head_dtype_logits=False,
        takes_vocab_sharded_target_logits=lambda *_: False,
        target_logits=Mock(return_value="logits"),
    )
    model = SimpleNamespace(
        spec_worker=worker, lm_head=None, logits_processor=None, draft_model=None
    )
    metadata = SpecMetadata(
        max_num_requests=1,
        max_draft_len=0,
        max_total_draft_tokens=0,
        gather_ids=gather_ids,
        skip_verify_row_gather=True,
    )
    attention = SimpleNamespace(num_contexts=int(mode == "context"))

    logits, sharded = SpecDecOneEngineForCausalLM._verify_logits(model, hidden, attention, metadata)

    rows = worker.target_logits.call_args.args[0]
    assert torch.equal(rows, hidden[gather_ids])
    assert (rows is hidden) is (mode == "identity")
    assert logits == "logits" and sharded is False


@pytest.mark.parametrize(
    "greedy,temperature_only,penalty,has_exchange,rows,sharded",
    [
        (True, False, False, True, 4, True),
        (False, True, False, True, 4, True),
        (False, False, False, True, 4, False),
        (True, False, True, True, 4, False),
        (True, False, False, False, 4, False),
        (True, False, False, True, 9, False),
    ],
)
def test_mtp_eagle_target_logits_are_sharded_for_greedy_batches(
    greedy, temperature_only, penalty, has_exchange, rows, sharded, monkeypatch
):
    """The fast-path MTP-Eagle worker (key exchange built, temperature-only
    variant captured) keeps its shard decisions now that they live in
    SpecWorkerBase.target_logits."""
    head_calls = []

    class Head:
        tp_mode, gather_output, padding_size = TensorParallelMode.COLUMN, True, 0
        mapping = SimpleNamespace(tp_size=8, tp_rank=0, enable_attention_dp=False)

        def __call__(self, hidden_states, gather_output=True):
            head_calls.append(gather_output)
            return hidden_states

    # The shard is lm_head(x, gather_output=False) only for a gathered,
    # evenly vocab-sharded LMHead under the plain logits processor.
    monkeypatch.setattr(interface, "is_vocab_sharded_lm_head", lambda head: isinstance(head, Head))
    processor_calls = []
    monkeypatch.setattr(
        LogitsProcessor, "forward", lambda self, *args: processor_calls.append(args) or "gathered"
    )

    worker = object.__new__(Eagle3OneModelWorker)
    SpecWorkerBase.__init__(worker)
    worker.key_exchange = SimpleNamespace(MAX_ROWS=8, transport="IPC") if has_exchange else None
    worker._samples_sharded_temperature = has_exchange
    worker._target_head_mapping = Head.mapping
    worker.guided_decoder = worker._d2t = None
    worker.spec_config = SimpleNamespace(use_relaxed_acceptance_for_thinking=False)
    worker.mapping = Head.mapping
    metadata = SimpleNamespace(
        is_all_greedy_sample=greedy,
        temperature_only=temperature_only,
        enable_penalty=penalty,
        sharded_target_logits=False,
    )
    hidden = torch.zeros(rows, 2)

    out = worker.target_logits(hidden, Head(), LogitsProcessor(), None, metadata, None)

    assert metadata.sharded_target_logits is sharded
    if sharded:
        assert out is hidden and head_calls == [False] and processor_calls == []
    else:
        assert out == "gathered" and head_calls == []


@pytest.mark.parametrize("sharded", [True, False])
def test_mtp_eagle_skipped_drafting_keeps_the_shard_marker(sharded):
    """A dynamic draft length of 0 skips drafting; sharded target logits still carry the marker the engine
    gathers on before a logits post-processor sees them (set by SpecWorkerBase.forward for every worker)."""
    worker = object.__new__(Eagle3OneModelWorker)
    worker.skip_drafting = lambda *args: {"logits": "shard"}
    metadata = SimpleNamespace(
        runtime_draft_len=0, sharded_target_logits=sharded, request_logprob_divisors=None
    )

    out = Eagle3OneModelWorker.forward(
        worker,
        None,
        None,
        None,
        "shard",
        attn_metadata=None,
        spec_metadata=metadata,
        draft_model=None,
    )

    assert out.get("logits_vocab_shard", False) is sharded

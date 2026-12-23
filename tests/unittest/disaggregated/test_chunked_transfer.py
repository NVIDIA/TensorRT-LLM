# SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
"""Unit tests for chunked and pipelined KV cache transfer (sender-only chunking).

These tests validate the session state machine using the real
TxSession/RxSession classes with lightweight stub sender/receiver objects.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import msgpack
import numpy as np
import pytest

from tensorrt_llm import DisaggregatedParams
from tensorrt_llm._torch.disaggregation.base import CacheKind, TokenRange
from tensorrt_llm._torch.disaggregation.base.transfer import SessionStatus, WaitResult
from tensorrt_llm._torch.disaggregation.native.auxiliary import AuxBuffer
from tensorrt_llm._torch.disaggregation.native.extent import CacheExtent, Chunk
from tensorrt_llm._torch.disaggregation.native.mixers.attention.spec import AttentionInfo
from tensorrt_llm._torch.disaggregation.native.rank_info import RankInfo
from tensorrt_llm._torch.disaggregation.native.transfer import (
    AgentResult,
    KVSendTask,
    Receiver,
    RecvReqInfo,
    RxSession,
    Sender,
    TaskStatus,
    TxSession,
    _make_aux_result_msg,
    _pack_first_gen_log_probs,
    _unpack_first_gen_log_probs,
)
from tensorrt_llm._torch.disaggregation.resource.page import AttentionLayerGroup, KVCachePageTable
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequestState, LlmRequestType
from tensorrt_llm.disaggregated_params import DisaggScheduleStyle
from tensorrt_llm.executor.logprobs import Logprob
from tensorrt_llm.llmapi.llm_args import CacheTransceiverConfig
from tensorrt_llm.sampling_params import MAX_TOP_LOGPROBS

pytestmark = pytest.mark.cpu_only

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


_KV_RESULT_REPORT_TOKEN = b"report-token-123"


def _publish_report_tokens(session, ranks=range(16)):
    """Publish the per-writer report tokens that Receiver.dispatch_task mints."""
    for task in getattr(session, "_kv_tasks", []):
        task._kv_result_report_tokens = {int(r): _KV_RESULT_REPORT_TOKEN for r in ranks}


def _make_params(rid: int = 42) -> DisaggregatedParams:
    return DisaggregatedParams(disagg_request_id=rid)


def _stub_sender():
    """Create a stub sender with no-op methods needed by TxSession."""
    sender = MagicMock()
    sender.setup_session = MagicMock()
    sender._get_req_info = MagicMock(return_value=None)
    sender.dispatch_task = MagicMock()
    return sender


def _stub_receiver():
    """Create a stub receiver with no-op methods needed by RxSession."""
    receiver = MagicMock()
    receiver._enforce_physical_ownership = False
    receiver.setup_session = MagicMock()
    receiver.dispatch_task = MagicMock()
    return receiver


def _make_tx_session(num_slices: int, rid: int = 42, prompt_len: int = 8, **kwargs) -> TxSession:
    """Create a real TxSession and send num_slices slices into it."""
    params = _make_params(rid)
    session = TxSession(
        request_id=rid,
        params=params,
        sender=_stub_sender(),
        prompt_len=prompt_len,
        prompt_embeds_digest=None,
        **kwargs,
    )
    for i in range(num_slices):
        s = Chunk(
            block_ids_per_layer_groups=[[i]],
            kind_per_layer_group=[CacheKind.PAGED],
            token_range=TokenRange(start=0, end=prompt_len),
            is_last=(i == num_slices - 1),
        )
        session.send(s)
    return session


def _make_rx_session(num_slices: int, rid: int = 42, prompt_len: int = 8) -> RxSession:
    """Create a real RxSession and receive num_slices slices into it."""
    params = _make_params(rid)
    session = RxSession(
        request_id=rid,
        params=params,
        receiver=_stub_receiver(),
        prompt_len=prompt_len,
        prompt_embeds_digest=None,
    )
    for i in range(num_slices):
        s = Chunk(
            block_ids_per_layer_groups=[[i]],
            kind_per_layer_group=[CacheKind.PAGED],
            token_range=TokenRange(start=0, end=prompt_len),
            is_last=(i == num_slices - 1),
        )
        session.receive(s)
    return session


# ---------------------------------------------------------------------------
# Sender write-meta over positional block tables
# ---------------------------------------------------------------------------


def _positional(total: int, **at) -> np.ndarray:
    """Build a positional block table: ``start`` -> slots placed from that ordinal."""
    table = np.full(total, -1, dtype=np.int64)
    for start, slots in at.items():
        s = int(start.lstrip("o"))
        table[s : s + len(slots)] = slots
    return table


def _rank_info(
    tokens_per_block: int, page_table, *, name: str = "ctx", cp_size: int = 1, cp_rank: int = 0
) -> RankInfo:
    """A RankInfo of one TP rank whose ledger blocks and pages hold ``tokens_per_block`` tokens.

    The implied placement of an attention group deals its pages over the CP ranks.
    """
    return RankInfo(
        instance_name=name,
        instance_rank=cp_rank,
        tp_size=1,
        tp_rank=0,
        pp_size=1,
        pp_rank=0,
        layer_num_per_pp=[1],
        sender_endpoints=[],
        self_endpoint=f"tcp://{name}:0",
        transfer_engine_info=b"",
        cp_size=cp_size,
        cp_rank=cp_rank,
        attention=AttentionInfo(1, tokens_per_block, 1, 1, False, False),
        page_table=page_table,
    )


def _use_attention_rank_info(transceiver, tokens_per_block: int, windows) -> None:
    """Give a transceiver stub one attention group per sliding window, on a single rank."""
    page_table = KVCachePageTable(
        tokens_per_block=tokens_per_block,
        layer_groups=[
            AttentionLayerGroup(pool_group_idx=0, sliding_window_size=window) for window in windows
        ],
        pool_groups=[],
    )
    transceiver._rank_info = _rank_info(tokens_per_block, page_table)
    transceiver._page_table = page_table


_PROJECTION_TPB = 8
_PROJECTION_PROMPT_TOKENS = 8 * _PROJECTION_TPB


def _projection_token_range(start_block: int, end_block: int) -> TokenRange:
    """A chunk's block window as the block-aligned token range that rides the slice."""
    return TokenRange(start=start_block * _PROJECTION_TPB, end=end_block * _PROJECTION_TPB)


def _make_projection_sender() -> Sender:
    """Create a Sender wired to a stub registrar with two full-attention layer groups.

    Full attention is spelled as a window the prompt never outgrows, which is
    how both extractor paths build it; they read max_attention_window_vec, so an
    attention group never carries None.
    """
    extractor = MagicMock()
    # Write metas group fragments by the memory type of each view's physical pool, so each
    # group's single view resolves to a device pool.
    extractor.page_table = SimpleNamespace(
        tokens_per_block=_PROJECTION_TPB,
        pool_groups=[SimpleNamespace(pools=[SimpleNamespace(memory_type="VRAM")])],
        layer_groups=[
            SimpleNamespace(
                kind=CacheKind.PAGED,
                sliding_window_size=_PROJECTION_PROMPT_TOKENS,
                pool_group_idx=0,
                pool_views=[SimpleNamespace(pool_idx=0)],
                placement=None,
            )
            for _ in range(2)
        ],
    )
    # Both sides own this page table, so each holds every page in a one-page entry.
    peer_ri = _rank_info(_PROJECTION_TPB, extractor.page_table, name="decode")
    # extract(region_ids, layer_group_id, pool_idx) - the caller passes the
    # layer-group and pool indices positionally, so swallow them.
    extractor.extract.side_effect = lambda block_ids, *_, **__: SimpleNamespace(
        memory=SimpleNamespace(
            ptrs=np.asarray(block_ids, dtype=np.int64),
            bytes_per_region=1,
        )
    )

    mapper = MagicMock()
    mapper.page_strides = (0, 0)
    mapper.map.side_effect = lambda src_region, dst_region: SimpleNamespace(
        src=src_region,
        dst=dst_region,
    )

    registrar = MagicMock()
    registrar.self_rank_info = _rank_info(_PROJECTION_TPB, extractor.page_table)
    # Read the local RankInfo at call time: a test may replace it.
    registrar.entry_layouts.side_effect = lambda ri, self_lg, peer_lg: (
        registrar.self_rank_info.entry_layout(extractor.page_table, self_lg),
        ri.entry_layout(ri.page_table, peer_lg),
    )
    registrar.self_extractor = extractor
    registrar.get_peer_rank_info.return_value = peer_ri
    registrar.get_peer_overlap.return_value = SimpleNamespace(ranks=[0])
    registrar.should_send_kv.return_value = True
    registrar.get_pool_mapping.return_value = {
        (0, 0): (0, 0),
        (1, 0): (1, 0),
    }
    registrar.peer_extractor.return_value = extractor
    registrar.get_kv_map.return_value = mapper

    sender = Sender.__new__(Sender)
    sender._registrar = registrar
    return sender


def _make_projection_task(slice_id: int = 1) -> KVSendTask:
    # Chunk [4, 8) of an 8-block prompt. Group 1 is a short (windowed) group
    # that only holds ordinals 5..7.
    return KVSendTask(
        Chunk(
            block_ids_per_layer_groups=[
                _positional(8, o4=[4, 5, 6, 7]),
                _positional(8, o5=[10, 11, 12]),
            ],
            kind_per_layer_group=[CacheKind.PAGED, CacheKind.PAGED],
            token_range=_projection_token_range(4, 8),
            is_last=True,
        ),
        _make_params(),
        slice_id=slice_id,
        prompt_len=_PROJECTION_PROMPT_TOKENS,
    )


def _make_projection_req_info(slice_id=None) -> RecvReqInfo:
    return RecvReqInfo(
        sender_req_id=42,
        instance_name="decode",
        instance_rank=0,
        block_ids_per_layer_groups=[
            _positional(8, o4=[104, 105, 106, 107]),
            _positional(8, o5=[200, 201, 202]),
        ],
        unique_rid=42,
        slice_id=slice_id,
    )


def test_build_kv_write_meta_pairs_holes_by_ordinal():
    """Each group pairs only the ordinals both tables hold; -1 entries are skipped."""
    sender = _make_projection_sender()

    write_meta = sender._build_kv_write_meta(_make_projection_task(), _make_projection_req_info())

    assert np.array_equal(
        write_meta.src_ptrs,
        np.array([4, 5, 6, 7, 10, 11, 12], dtype=np.int64),
    )
    assert np.array_equal(
        write_meta.dst_ptrs,
        np.array([104, 105, 106, 107, 200, 201, 202], dtype=np.int64),
    )
    assert np.array_equal(write_meta.sizes, np.ones(7, dtype=np.int64))
    assert write_meta.slice_id == 1
    # A receiver that sends no slice_id is addressed as its single task 0.
    assert write_meta.receiver_slice_id == 0


def test_final_swa_slice_keeps_the_receivers_complete_active_window():
    """The final SWA transfer is not projected down to the final context chunk."""
    sender = _make_projection_sender()
    group = sender._registrar.self_extractor.page_table.layer_groups[0]
    assert isinstance(group, SimpleNamespace)
    group.sliding_window_size = 6 * _PROJECTION_TPB
    task = KVSendTask(
        Chunk(
            block_ids_per_layer_groups=[
                _positional(8, o2=np.arange(2, 8)),
                _positional(8),
            ],
            kind_per_layer_group=[CacheKind.PAGED, CacheKind.PAGED],
            token_range=_projection_token_range(6, 8),
            is_last=True,
        ),
        _make_params(),
        slice_id=1,
        prompt_len=8 * _PROJECTION_TPB,
    )
    req_info = RecvReqInfo(
        sender_req_id=42,
        instance_name="decode",
        instance_rank=0,
        block_ids_per_layer_groups=[
            _positional(8, o2=np.arange(102, 108)),
            _positional(8),
        ],
        unique_rid=42,
    )

    write_meta = sender._build_kv_write_meta(task, req_info)

    assert np.array_equal(write_meta.src_ptrs, np.arange(2, 8, dtype=np.int64))
    assert np.array_equal(write_meta.dst_ptrs, np.arange(102, 108, dtype=np.int64))


def _projection_task_for(start_block: int, end_block: int) -> KVSendTask:
    """A send task whose positional source table holds exactly the chunk's ordinals."""
    return KVSendTask(
        Chunk(
            block_ids_per_layer_groups=[
                _positional(8, **{f"o{start_block}": np.arange(start_block, end_block)}),
                _positional(8, o5=[10, 11, 12]),
            ],
            kind_per_layer_group=[CacheKind.PAGED, CacheKind.PAGED],
            token_range=_projection_token_range(start_block, end_block),
            is_last=True,
        ),
        _make_params(),
        slice_id=0,
        prompt_len=_PROJECTION_PROMPT_TOKENS,
    )


def test_context_parallelism_is_refused_only_for_a_piece_short_of_the_prompt():
    """The guard only fires for a piece short of the whole prompt; a sole whole-prompt piece passes."""
    sender = _make_projection_sender()
    # Helix CP rank 0 of 2 holds the even pages, so its whole-prompt tables have 4 entries.
    sender._registrar.self_rank_info = _rank_info(
        _PROJECTION_TPB, sender._registrar.self_extractor.page_table, cp_size=2, cp_rank=0
    )
    whole = KVSendTask(
        Chunk(
            block_ids_per_layer_groups=[np.arange(4, dtype=np.int64), _positional(4, o3=[10])],
            kind_per_layer_group=[CacheKind.PAGED, CacheKind.PAGED],
            token_range=_projection_token_range(0, 8),
            is_last=True,
        ),
        _make_params(),
        slice_id=0,
        prompt_len=_PROJECTION_PROMPT_TOKENS,
    )

    sender._build_kv_write_meta(whole, _make_projection_req_info())
    with pytest.raises(ValueError, match="context parallelism"):
        sender._build_kv_write_meta(_projection_task_for(4, 8), _make_projection_req_info())


def test_build_kv_write_meta_tracks_sender_and_receiver_slice_ids():
    """Write metadata retains both the local task and peer task indices."""
    sender = _make_projection_sender()

    write_meta = sender._build_kv_write_meta(
        _make_projection_task(slice_id=1), _make_projection_req_info(slice_id=3)
    )

    assert write_meta.slice_id == 1
    assert write_meta.receiver_slice_id == 3


def test_process_kv_agent_result_resolves_task_by_receiver_slice_id():
    """The receiver resolves the task using its own slice id."""
    session = _make_rx_session(1)
    session._kv_tasks[0].expected_transfers = 1
    _publish_report_tokens(session)

    session.process_kv_agent_result(
        peer_rank=0,
        receiver_slice_id=0,
        is_last_slice=True,
        status=AgentResult.SUCCESS,
        kv_result_report_token=_KV_RESULT_REPORT_TOKEN,
    )

    assert session._kv_tasks[0].status == TaskStatus.TRANSFERRED


def test_process_kv_agent_result_rejects_unknown_receiver_slice_id():
    """Indexing is bounded by the receiver's own task count."""
    session = _make_rx_session(1)

    with pytest.raises(ValueError, match=r"receiver_slice_id=2"):
        session.process_kv_agent_result(
            peer_rank=0,
            receiver_slice_id=2,
            is_last_slice=True,
            status=AgentResult.SUCCESS,
        )


# ---------------------------------------------------------------------------
# TxSession multi-slice status tests (real class)
# ---------------------------------------------------------------------------


def test_tx_session_status_init_until_all_transferred():
    """TxSession status is not TRANSFERRED until ALL tasks complete."""
    session = _make_tx_session(3)
    session.receiver_ready = True
    assert session.status == SessionStatus.TRANSFERRING or session.status == SessionStatus.READY

    session.kv_tasks[0].status = TaskStatus.TRANSFERRED
    assert session.status != SessionStatus.TRANSFERRED

    session.kv_tasks[1].status = TaskStatus.TRANSFERRED
    assert session.status != SessionStatus.TRANSFERRED

    session.kv_tasks[2].status = TaskStatus.TRANSFERRED
    assert session.status == SessionStatus.TRANSFERRED


def test_tx_session_intermediate_slice_cannot_complete_session():
    """Transferred intermediate tasks do not make an open session complete."""
    session = TxSession(
        request_id=42,
        params=_make_params(),
        sender=_stub_sender(),
        prompt_len=8,
        prompt_embeds_digest=None,
    )
    session.send(
        Chunk(
            block_ids_per_layer_groups=[[0]],
            kind_per_layer_group=[CacheKind.PAGED],
            token_range=TokenRange(start=0, end=8),
            is_last=False,
        )
    )
    session.kv_tasks[0].complete()

    assert session.status != SessionStatus.TRANSFERRED
    assert not session.is_completed()


def test_tx_session_wait_complete_all_tasks():
    """TxSession.wait_complete blocks on all task futures."""
    session = _make_tx_session(3)
    for task in session.kv_tasks:
        task.complete()

    result = session.wait_complete()
    assert result == WaitResult.COMPLETED


# ---------------------------------------------------------------------------
# RxSession status tests (real class)
#
# Chunking is sender-side only: request_and_receive_async posts one slice, so a
# receive session has exactly one task no matter how many chunks arrive. These
# cases stay single-task for that reason, unlike the TxSession ones above.
# ---------------------------------------------------------------------------


def test_rx_session_status_follows_its_single_task():
    """RxSession status mirrors the state of the one task it posted."""
    session = _make_rx_session(1)
    assert session.status == SessionStatus.INIT

    session._kv_tasks[0].status = TaskStatus.TRANSFERRING
    assert session.status == SessionStatus.TRANSFERRING

    session._kv_tasks[0].status = TaskStatus.TRANSFERRED
    assert session.status == SessionStatus.TRANSFERRED


def test_rx_session_process_aux_completes_at_expected_transfers():
    """Aux completes only once the expected transfer count is reached."""
    session = _make_rx_session(1)
    session._kv_tasks[0].expected_transfers = 2

    session.process_aux_agent_result(0, AgentResult.SUCCESS)
    assert session._aux_status != TaskStatus.TRANSFERRED

    session.process_aux_agent_result(0, AgentResult.SUCCESS)
    assert session._aux_status != TaskStatus.TRANSFERRED

    session.process_aux_agent_result(1, AgentResult.SUCCESS)
    assert session._aux_status == TaskStatus.TRANSFERRED


def test_rx_session_publishes_its_prompt_embeds_digest():
    """Every receive task carries the session's digest into its REQUEST_DATA."""
    receiver = _stub_receiver()
    session = RxSession(
        request_id=42,
        params=DisaggregatedParams(
            disagg_request_id=42, schedule_style=DisaggScheduleStyle.GENERATION_FIRST
        ),
        receiver=receiver,
        prompt_len=8,
        prompt_embeds_digest=b"d" * 32,
    )
    piece = Chunk(
        block_ids_per_layer_groups=[[0]],
        kind_per_layer_group=[CacheKind.PAGED],
        token_range=TokenRange(start=0, end=8),
        is_last=False,
    )
    session.receive(piece)
    assert receiver.dispatch_task.call_args.args[0]._prompt_embeds_digest == b"d" * 32
    assert session.prepare_receive(piece)._prompt_embeds_digest == b"d" * 32


@pytest.mark.parametrize("forged_status", [AgentResult.SUCCESS, AgentResult.FAILED])
@pytest.mark.parametrize("forged_token", [b"forged-token-123", None])
def test_receiver_drops_aux_result_without_its_report_token(
    forged_status: AgentResult, forged_token: bytes | None
) -> None:
    """Only an auxiliary result echoing the writer's report token reaches the session."""
    token = b"report-token-123"
    session = RxSession(
        request_id=42,
        params=DisaggregatedParams(
            disagg_request_id=42, schedule_style=DisaggScheduleStyle.GENERATION_FIRST
        ),
        receiver=_stub_receiver(),
        prompt_len=8,
        prompt_embeds_digest=None,
    )
    session.receive(
        Chunk(
            block_ids_per_layer_groups=[[0]],
            kind_per_layer_group=[CacheKind.PAGED],
            token_range=TokenRange(start=0, end=8),
            is_last=True,
        )
    )
    session._kv_tasks[0].expected_transfers = 1
    session._kv_tasks[0]._kv_result_report_tokens = {0: token}
    receiver = SimpleNamespace(_get_session=lambda _rid: session)
    forged = _make_aux_result_msg(0, 42, forged_status, kv_result_report_token=token)[:4]
    if forged_token is not None:
        forged.append(forged_token)

    Receiver._process_aux_agent_result(receiver, b"", forged)
    assert session._aux_status not in (TaskStatus.TRANSFERRED, TaskStatus.ERROR)
    assert session.exception is None

    Receiver._process_aux_agent_result(
        receiver,
        b"",
        _make_aux_result_msg(0, 42, AgentResult.SUCCESS, kv_result_report_token=token),
    )
    assert session._aux_status == TaskStatus.TRANSFERRED


def _log_probs_request(log_probs: list | None) -> SimpleNamespace:
    return SimpleNamespace(py_result=SimpleNamespace(log_probs=log_probs))


@pytest.mark.parametrize(
    "first_token",
    [
        {17: Logprob(-0.25, 2), 5: Logprob(-0.5, 1), 9: Logprob(-float("inf"), 3)},
        -0.125,
        -float("inf"),
    ],
)
def test_first_token_logprobs_round_trip(first_token: dict | float) -> None:
    """Both logprob formats come back as the type and order the sampler stored."""
    frame = _pack_first_gen_log_probs(_log_probs_request([[first_token, -1.0]]))
    restored = _unpack_first_gen_log_probs(frame)
    assert restored == [first_token]
    if isinstance(first_token, dict):
        assert list(restored[0]) == list(first_token)


@pytest.mark.parametrize("log_probs", [None, [], [[]], [[-0.5], [-0.5]]])
def test_first_token_logprobs_absent_without_one_beam_entry(log_probs: list | None) -> None:
    assert _pack_first_gen_log_probs(_log_probs_request(log_probs)) is None


def test_first_token_logprobs_frame_is_bounded() -> None:
    # The sampled token plus MAX_TOP_LOGPROBS others is the largest entry.
    entries = {token: Logprob(-1.0, token + 1) for token in range(MAX_TOP_LOGPROBS + 1)}
    frame = _pack_first_gen_log_probs(_log_probs_request([[entries]]))
    assert _unpack_first_gen_log_probs(frame) == [entries]
    entries[MAX_TOP_LOGPROBS + 1] = Logprob(-1.0, MAX_TOP_LOGPROBS + 2)
    with pytest.raises(ValueError):
        _unpack_first_gen_log_probs(_pack_first_gen_log_probs(_log_probs_request([[entries]])))
    with pytest.raises(ValueError, match="too large"):
        _unpack_first_gen_log_probs(msgpack.packb([[1, -1.0, 1]] * 10_000))


def test_tx_session_pack_aux_captures_first_token_logprobs() -> None:
    session = TxSession(
        request_id=42,
        params=DisaggregatedParams(
            disagg_request_id=42, schedule_style=DisaggScheduleStyle.GENERATION_FIRST
        ),
        sender=_stub_sender(),
        aux_buffer=AuxBuffer(max_slot_num=1, beam_width=1, max_draft_len=0, device="cpu"),
        prompt_len=8,
        prompt_embeds_digest=None,
    )
    request = MagicMock()
    request.get_last_tokens.return_value = [5]
    request.py_draft_tokens = []
    request.py_disaggregated_params = None
    request.prompt_len = 8
    request.cached_tokens = 0
    request.py_result = SimpleNamespace(log_probs=[[{5: Logprob(-0.5, 1)}]])
    session.pack_aux(request)
    assert session._first_gen_log_probs == _pack_first_gen_log_probs(request)
    assert _unpack_first_gen_log_probs(session._first_gen_log_probs) == [{5: Logprob(-0.5, 1)}]


def _logprob_rx_session() -> RxSession:
    session = RxSession(
        request_id=42,
        params=DisaggregatedParams(
            disagg_request_id=42, schedule_style=DisaggScheduleStyle.GENERATION_FIRST
        ),
        receiver=_stub_receiver(),
        aux_buffer=AuxBuffer(max_slot_num=1, beam_width=1, max_draft_len=0, device="cpu"),
        prompt_len=8,
        prompt_embeds_digest=None,
    )
    session.receive(
        Chunk(
            block_ids_per_layer_groups=[[0]],
            kind_per_layer_group=[CacheKind.PAGED],
            token_range=TokenRange(start=0, end=8),
            is_last=True,
        )
    )
    session._kv_tasks[0].expected_transfers = 2
    session._kv_tasks[0]._kv_result_report_tokens = {0: b"token-0", 1: b"token-1"}
    return session


def test_receiver_restores_the_first_accepted_first_token_logprobs() -> None:
    """Only an accepted SUCCESS sets the logprobs; a rejected repeat cannot, even when first."""
    from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor

    session = _logprob_rx_session()
    receiver = SimpleNamespace(_get_session=lambda _rid: session)
    first = [{5: Logprob(-0.5, 1)}]
    other = [{6: Logprob(-0.7, 1)}]

    def success(rank: int, token: bytes, log_probs: list | None) -> list[bytes]:
        frame = log_probs and _pack_first_gen_log_probs(_log_probs_request([log_probs]))
        return _make_aux_result_msg(
            rank, 42, AgentResult.SUCCESS, kv_result_report_token=token, first_gen_log_probs=frame
        )

    # A forged token never reaches the session, frame included.
    Receiver._process_aux_agent_result(receiver, b"", success(0, b"forged", other))
    Receiver._process_aux_agent_result(receiver, b"", success(0, b"token-0", None))
    Receiver._process_aux_agent_result(receiver, b"", success(0, b"token-0", other))
    Receiver._process_aux_agent_result(receiver, b"", success(1, b"token-1", first))
    assert session._aux_status == TaskStatus.TRANSFERRED

    session._aux_buffer.get_slot_data = lambda _slot: ([5], [], (8, 0))
    request = MagicMock()
    request.py_disaggregated_params = DisaggregatedParams(request_type="generation_only")
    session.unpack_aux(request)
    params = request.py_disaggregated_params
    assert params.first_gen_log_probs == [first[0]]
    # A generation request in the simple format reads the sampled token's score.
    request.py_logprobs_simple_format = True
    assert PyExecutor._first_gen_log_probs_in_request_format(request, params) == [-0.5]


@pytest.mark.parametrize(
    "status, frame",
    [
        (AgentResult.SUCCESS, msgpack.packb(b"x" * 100_000)),
        (AgentResult.SUCCESS, msgpack.packb([[1, 2]])),
        (AgentResult.SUCCESS, msgpack.packb([[float("inf"), -0.5, 1]])),
        (AgentResult.SUCCESS, msgpack.packb([[1, -0.5, "first"]])),
        (AgentResult.SUCCESS, msgpack.packb([[1, True, 1]])),
        (AgentResult.SUCCESS, msgpack.packb([])),
        (AgentResult.SUCCESS, msgpack.packb(float("nan"))),
        (AgentResult.SUCCESS, msgpack.packb(float("inf"))),
        (AgentResult.SUCCESS, msgpack.packb([[1, float("nan"), 1]])),
        (AgentResult.SUCCESS, msgpack.packb([[1, float("inf"), 1]])),
        (AgentResult.SUCCESS, msgpack.packb([[-1, -0.5, 1]])),
        (AgentResult.SUCCESS, msgpack.packb([[1, -0.5, 1], [1, -0.7, 2]])),
        (AgentResult.FAILED, msgpack.packb(-0.5)),
    ],
    ids=[
        "oversized",
        "malformed",
        "float-token",
        "str-rank",
        "bool-logprob",
        "empty",
        "nan",
        "positive-inf",
        "nan-entry",
        "positive-inf-entry",
        "negative-token",
        "duplicate-token",
        "on-failure",
    ],
)
def test_receiver_fails_the_aux_transfer_on_a_bad_first_token_logprobs_frame(
    status: AgentResult, frame: bytes
) -> None:
    """An authenticated writer's unusable logprobs frame fails the transfer instead of stalling it."""
    session = _logprob_rx_session()
    receiver = SimpleNamespace(_get_session=lambda _rid: session)
    message = _make_aux_result_msg(
        0, 42, status, kv_result_report_token=b"token-0", first_gen_log_probs=frame
    )
    Receiver._process_aux_agent_result(receiver, b"", message)
    assert session._aux_status == TaskStatus.ERROR
    assert session._first_gen_log_probs is None


@pytest.mark.parametrize(
    "status", [AgentResult.FAILED, AgentResult.FAILED_QUIESCED, AgentResult.IN_DOUBT]
)
def test_receiver_keeps_a_non_success_status_that_carries_logprobs(status: AgentResult) -> None:
    """A logprobs frame on a non-SUCCESS result is ignored; the writer's status stands."""
    session = _logprob_rx_session()
    session.process_aux_agent_result = MagicMock()
    receiver = SimpleNamespace(_get_session=lambda _rid: session)
    message = _make_aux_result_msg(
        0, 42, status, kv_result_report_token=b"token-0", first_gen_log_probs=msgpack.packb(-0.5)
    )
    Receiver._process_aux_agent_result(receiver, b"", message)
    session.process_aux_agent_result.assert_called_once_with(0, status, first_gen_log_probs=None)
    assert session._first_gen_log_probs is None


@pytest.mark.parametrize(
    "shape", ["extra-frame", "unknown-status", "non-ascii-status", "not-submitted"]
)
def test_receiver_fails_the_aux_transfer_on_a_malformed_authenticated_result(shape: str) -> None:
    """An authenticated writer's malformed result fails the transfer instead of stalling it."""
    session = _logprob_rx_session()
    receiver = SimpleNamespace(_get_session=lambda _rid: session)
    message = _make_aux_result_msg(
        0, 42, AgentResult.SUCCESS, kv_result_report_token=b"token-0", first_gen_log_probs=b""
    )
    if shape == "extra-frame":
        message.append(b"")
    else:
        status = {
            "unknown-status": b"NOT_A_STATUS",
            "non-ascii-status": b"\xff",
            "not-submitted": AgentResult.NOT_SUBMITTED.value.encode("ascii"),
        }[shape]
        message = message[:3] + [status] + message[4:5]
    Receiver._process_aux_agent_result(receiver, b"", message)
    assert session._aux_status == TaskStatus.ERROR


def test_rx_session_wait_complete_reports_task_outcome():
    """RxSession.wait_complete blocks on its task future and reports its outcome."""
    session = _make_rx_session(1)
    session._kv_tasks[0].complete()

    assert session.wait_complete() == WaitResult.COMPLETED


# ---------------------------------------------------------------------------
# Pipelined transfer tests
# ---------------------------------------------------------------------------


def _make_respond_transceiver(session, chunk, *, pipelined=True):
    from tensorrt_llm._torch.disaggregation.transceiver import KvCacheTransceiverV2

    transceiver = object.__new__(KvCacheTransceiverV2)
    session._enforce_physical_ownership = False
    # A send session appends one task per chunk and the caller reads the new one back by
    # position, so a double whose send() leaves the list empty has nothing at that position.
    session.kv_tasks = []
    session.send = MagicMock(side_effect=lambda _chunk: session.kv_tasks.append(MagicMock()))
    # Both builders hand back an extent. The pipelined one answers None for a piece worth
    # deferring, which is what a caller passing chunk=None is asking for.
    extent = None if chunk is None else CacheExtent(name=42, local=chunk)
    transceiver._enable_pipelined_transfer = pipelined
    transceiver._get_or_create_send_session = MagicMock(return_value=session)
    transceiver._build_prefill_extent = MagicMock(return_value=extent)
    transceiver._create_chunk = MagicMock(return_value=chunk)
    transceiver._create_cache_extent = MagicMock(return_value=extent)
    transceiver._finalize_send = MagicMock()
    return transceiver


def test_pipelined_transfer_disabled_by_default():
    """pipeline_transfer_enabled reflects the configured flag."""
    from tensorrt_llm._torch.disaggregation.transceiver import KvCacheTransceiverV2

    transceiver = MagicMock()
    transceiver._enable_pipelined_transfer = False

    result = KvCacheTransceiverV2.pipeline_transfer_enabled.fget(transceiver)
    assert result is False


def test_pipelined_transfer_allows_pipeline_parallelism_at_initialization():
    """Generation workers may initialize pipelining with pipeline parallelism."""
    from tensorrt_llm._torch.disaggregation.transceiver import KvCacheTransceiverV2

    transceiver = object.__new__(KvCacheTransceiverV2)
    transceiver._mapping = SimpleNamespace(pp_size=2, cp_size=1)
    transceiver._kv_cache_manager = MagicMock(enable_block_reuse=False)
    cache_transceiver_config = CacheTransceiverConfig(
        backend="NIXL",
        enable_pipelined_transfer=True,
    )

    assert KvCacheTransceiverV2._resolve_pipelined_transfer(transceiver, cache_transceiver_config)


def test_pipelined_transfer_allows_bounce_buffer():
    """The transfer-agent bounce buffer is compatible with per-chunk pipelined transfer.

    The C++ agent stages each transfer request on its own below the Python layer, so a
    pipelined chunk is just another request.
    """
    from tensorrt_llm._torch.disaggregation.transceiver import KvCacheTransceiverV2

    transceiver = object.__new__(KvCacheTransceiverV2)
    transceiver._mapping = SimpleNamespace(pp_size=1, cp_size=1)
    transceiver._kv_cache_manager = MagicMock(enable_block_reuse=False)
    cache_transceiver_config = CacheTransceiverConfig(
        backend="NIXL",
        enable_pipelined_transfer=True,
        kv_cache_bounce_size_mb=1,
    )

    assert KvCacheTransceiverV2._resolve_pipelined_transfer(transceiver, cache_transceiver_config)


@pytest.mark.parametrize("use_real_class", [True, False], ids=["hybrid_class", "custom_flag"])
def test_pipelined_transfer_rejects_mamba_cache_manager(use_real_class: bool) -> None:
    """Pipelined transfer does not support recurrent-state cache managers."""
    from tensorrt_llm._torch.disaggregation.transceiver import KvCacheTransceiverV2
    from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager import (
        MambaHybridCacheManagerV2,
    )

    transceiver = object.__new__(KvCacheTransceiverV2)
    transceiver._mapping = SimpleNamespace(pp_size=1, cp_size=1)
    if use_real_class:
        manager = object.__new__(MambaHybridCacheManagerV2)
        manager.enable_block_reuse = False
        transceiver._kv_cache_manager = manager
    else:
        transceiver._kv_cache_manager = SimpleNamespace(
            keeps_recurrent_state=True, enable_block_reuse=False
        )
    cache_transceiver_config = CacheTransceiverConfig(
        backend="NIXL",
        enable_pipelined_transfer=True,
    )

    with pytest.raises(
        ValueError,
        match="not supported with a Mamba/hybrid cache manager",
    ):
        KvCacheTransceiverV2._resolve_pipelined_transfer(transceiver, cache_transceiver_config)


def test_the_last_chunk_reports_the_prompt_end_not_the_block_end():
    """The block window rounds up; what the piece delivers does not.

    A recurrent-state group reads the end as an exact checkpoint, so an end past the prompt is a
    different token than the one that was sent.
    """
    tpb = _REUSE_TPB
    prompt_len = 3 * tpb - 1

    chunk = _build_prefill_chunk_tokens_for(
        prepopulated_tokens=0,
        chunk_start_pos=0,
        chunk_end_pos=prompt_len,
        resident_blocks=3,
        prompt_len=prompt_len,
    )

    assert chunk.is_last
    assert chunk.token_range.end == prompt_len


def test_pipelined_transfer_rejects_context_parallelism():
    """Refused for the configuration, not for the piece.

    The per-chunk guard downstream only sees a piece short of the whole prompt, so a prompt that
    fits one chunk would otherwise reach a projection that has no answer under CP.
    """
    from tensorrt_llm._torch.disaggregation.transceiver import KvCacheTransceiverV2

    transceiver = object.__new__(KvCacheTransceiverV2)
    transceiver._mapping = SimpleNamespace(pp_size=1, cp_size=2)
    transceiver._kv_cache_manager = MagicMock(enable_block_reuse=False)
    cache_transceiver_config = CacheTransceiverConfig(
        backend="NIXL",
        enable_pipelined_transfer=True,
    )

    with pytest.raises(ValueError, match="context parallelism"):
        KvCacheTransceiverV2._resolve_pipelined_transfer(transceiver, cache_transceiver_config)


def test_python_transceiver_rejects_cpp_mamba_cache_manager():
    """Python transceiver requires separate Python-managed Mamba state."""
    from tensorrt_llm._torch.disaggregation.kv_cache_transceiver import create_kv_cache_transceiver
    from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager import (
        CppMambaHybridCacheManager,
    )

    kv_cache_manager = object.__new__(CppMambaHybridCacheManager)
    cache_transceiver_config = CacheTransceiverConfig(
        backend="NIXL",
        transceiver_runtime="PYTHON",
    )

    # A hybrid manager arrives as both kv_cache_manager and mamba_cache_manager,
    # the way _util.py passes it.
    with pytest.raises(
        ValueError,
        match="cannot drive CppMambaHybridCacheManager",
    ):
        create_kv_cache_transceiver(
            MagicMock(),
            MagicMock(),
            kv_cache_manager,
            MagicMock(),
            cache_transceiver_config,
            kv_cache_manager,
        )


def test_pipelined_transfer_requires_gen_first_flow() -> None:
    """ValueError when a real request is not using gen-first flow."""
    from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor

    executor = MagicMock(_is_kv_manager_v2=True, _decode_only=False, kv_connector_manager=None)
    executor.model_engine._dspark_confidence_enabled = False
    executor.is_warmup = False
    executor.kv_cache_transceiver.pipeline_transfer_enabled = True
    executor.model_engine.attn_runtime_features.chunked_prefill = True
    executor._validate_token_id_range = MagicMock()
    executor.sampler.validate_request = MagicMock()

    request = MagicMock(kv_cache_retention_config=None)
    request.sampling_config = None
    request.py_beam_width = 1
    request.llm_request_type = LlmRequestType.LLMREQUEST_TYPE_CONTEXT_ONLY
    request.is_context_only_request = True
    request.py_disaggregated_params = SimpleNamespace(
        schedule_style=DisaggScheduleStyle.CONTEXT_FIRST
    )

    with pytest.raises(
        ValueError,
        match="requires schedule_style='generation_first' on the request",
    ):
        PyExecutor._validate_request(executor, request)


def test_pipelined_transfer_requires_chunked_prefill() -> None:
    """Pipelined context transfer requires chunked prefill."""
    from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor

    executor = MagicMock(_is_kv_manager_v2=True, _decode_only=False, kv_connector_manager=None)
    executor.kv_cache_transceiver.pipeline_transfer_enabled = True
    executor.model_engine = SimpleNamespace(
        attn_runtime_features=SimpleNamespace(chunked_prefill=False)
    )

    request = MagicMock(kv_cache_retention_config=None)
    request.llm_request_type = LlmRequestType.LLMREQUEST_TYPE_CONTEXT_ONLY
    request.py_disaggregated_params = SimpleNamespace(
        schedule_style=DisaggScheduleStyle.GENERATION_FIRST
    )

    with pytest.raises(
        ValueError,
        match="enable_chunked_prefill is required when enable_pipelined_transfer is set",
    ):
        PyExecutor._validate_request(executor, request)


def test_pipelined_transfer_rejects_pipeline_parallelism_for_context_request() -> None:
    """Context workers require all layers on one pipeline rank."""
    from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor

    executor = MagicMock(_is_kv_manager_v2=True, _decode_only=False, kv_connector_manager=None)
    executor.model_engine._dspark_confidence_enabled = False
    executor.kv_cache_transceiver.pipeline_transfer_enabled = True
    executor.model_engine.attn_runtime_features.chunked_prefill = True
    executor.dist.pp_size = 2

    request = MagicMock(kv_cache_retention_config=None)
    request.py_beam_width = 1
    request.llm_request_type = LlmRequestType.LLMREQUEST_TYPE_CONTEXT_ONLY
    request.py_disaggregated_params = SimpleNamespace(
        schedule_style=DisaggScheduleStyle.GENERATION_FIRST
    )

    with pytest.raises(
        ValueError,
        match="not supported with pipeline_parallel_size=2 on context workers",
    ):
        PyExecutor._validate_request(executor, request)


def test_pipelined_transfer_rejects_helix_receiver():
    sender = _make_projection_sender()
    sender._registrar.get_peer_rank_info.return_value.cp_size = 2

    with pytest.raises(
        ValueError,
        match=r"context parallelism \(sender cp_size=1, receiver cp_size=2\)",
    ):
        sender._build_kv_write_meta(_make_projection_task(), _make_projection_req_info())


def test_pipelined_transfer_requires_single_beam_for_context_request() -> None:
    """Context-side pipelining rejects beam search before scheduling."""
    from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor

    executor = MagicMock(_is_kv_manager_v2=True, _decode_only=False, kv_connector_manager=None)
    executor.model_engine._dspark_confidence_enabled = False
    executor.kv_cache_transceiver.pipeline_transfer_enabled = True
    executor.model_engine.attn_runtime_features.chunked_prefill = True

    request = MagicMock(kv_cache_retention_config=None)
    request.py_beam_width = 2
    request.llm_request_type = LlmRequestType.LLMREQUEST_TYPE_CONTEXT_ONLY
    request.is_context_only_request = True
    request.py_disaggregated_params = SimpleNamespace(
        schedule_style=DisaggScheduleStyle.GENERATION_FIRST
    )

    with pytest.raises(ValueError, match="requires beam_width == 1, got 2"):
        PyExecutor._validate_request(executor, request)


def test_pipelined_transfer_allows_non_disaggregated_request() -> None:
    """Requests without disaggregated parameters do not transfer KV cache."""
    from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor

    executor = MagicMock(_is_kv_manager_v2=True, _decode_only=False, kv_connector_manager=None)
    executor.model_engine._dspark_confidence_enabled = False
    executor.is_warmup = False
    executor.max_beam_width = 1
    executor.kv_cache_transceiver.pipeline_transfer_enabled = True
    executor._validate_token_id_range = MagicMock()
    executor.sampler.validate_request = MagicMock()

    request = MagicMock(kv_cache_retention_config=None, py_multimodal_data=None)
    request.sampling_config = None
    request.py_beam_width = 1
    request.llm_request_type = LlmRequestType.LLMREQUEST_TYPE_CONTEXT_ONLY
    request.is_context_only_request = True
    request.py_disaggregated_params = None

    PyExecutor._validate_request(executor, request)

    executor.sampler.validate_request.assert_called_once_with(request)


def test_pipelined_transfer_allows_generation_only_request() -> None:
    """Generation workers do not build prefill chunks or enforce sender-only limits."""
    from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor

    executor = MagicMock(_is_kv_manager_v2=True, _decode_only=False, kv_connector_manager=None)
    executor.model_engine._dspark_confidence_enabled = False
    executor.is_warmup = False
    executor.max_beam_width = 2
    executor.kv_cache_transceiver.pipeline_transfer_enabled = True
    executor.model_engine.attn_runtime_features.chunked_prefill = False
    executor.dist.pp_size = 2
    executor._validate_token_id_range = MagicMock()
    executor.sampler.validate_request = MagicMock()

    request = MagicMock(kv_cache_retention_config=None, py_multimodal_data=None)
    request.sampling_config = None
    request.py_beam_width = 2
    request.llm_request_type = LlmRequestType.LLMREQUEST_TYPE_GENERATION_ONLY
    request.is_context_only_request = False
    request.py_disaggregated_params = SimpleNamespace(
        schedule_style=DisaggScheduleStyle.CONTEXT_FIRST
    )

    PyExecutor._validate_request(executor, request)

    executor.sampler.validate_request.assert_called_once_with(request)


def test_pipelined_last_chunk_sends_and_finalizes():
    """respond_and_send_async sends the built chunk and finalizes on the last chunk."""
    from tensorrt_llm._torch.disaggregation.transceiver import KvCacheTransceiverV2

    session = MagicMock()

    last_slice = Chunk(
        block_ids_per_layer_groups=[np.array([0, 1], dtype=np.int64)],
        kind_per_layer_group=[CacheKind.PAGED],
        token_range=TokenRange(start=0, end=8),
        is_last=True,
    )

    transceiver = _make_respond_transceiver(session, last_slice)

    request = SimpleNamespace(
        py_disaggregated_params=DisaggregatedParams(disagg_request_id=42),
        request_id=42,
        prompt_len=8,
        py_beam_width=1,
        py_kv_transfer_start_time=None,
        set_kv_cache_transfer_start=lambda _ts: None,
    )

    KvCacheTransceiverV2.respond_and_send_async(transceiver, request)

    transceiver._build_prefill_extent.assert_called_once_with(request)
    transceiver._create_cache_extent.assert_not_called()
    session.send.assert_called_once_with(last_slice)
    transceiver._finalize_send.assert_called_once_with(request, session)
    assert request.state == LlmRequestState.DISAGG_CONTEXT_TRANS_IN_PROGRESS


def test_non_pipelined_transfer_builds_whole_slice():
    """respond_and_send_async builds a monolithic slice when pipelining is disabled."""
    from tensorrt_llm._torch.disaggregation.transceiver import KvCacheTransceiverV2

    session = MagicMock()
    whole_slice = Chunk(
        block_ids_per_layer_groups=[np.array([0, 1], dtype=np.int64)],
        kind_per_layer_group=[CacheKind.PAGED],
        token_range=TokenRange(start=0, end=8),
        is_last=True,
    )
    transceiver = _make_respond_transceiver(session, whole_slice, pipelined=False)
    request = SimpleNamespace(
        py_disaggregated_params=DisaggregatedParams(disagg_request_id=42),
        request_id=42,
        prompt_len=8,
        py_beam_width=1,
        py_kv_transfer_start_time=None,
        set_kv_cache_transfer_start=lambda _ts: None,
    )

    KvCacheTransceiverV2.respond_and_send_async(transceiver, request)

    transceiver._create_cache_extent.assert_called_once_with(request)
    transceiver._build_prefill_extent.assert_not_called()
    session.send.assert_called_once_with(whole_slice)
    transceiver._finalize_send.assert_called_once_with(request, session)


def test_pipelined_non_last_chunk_does_not_finalize():
    """respond_and_send_async sends non-final chunks without finalizing."""
    from tensorrt_llm._torch.disaggregation.transceiver import KvCacheTransceiverV2

    session = MagicMock()

    mid_slice = Chunk(
        block_ids_per_layer_groups=[np.array([0, 1], dtype=np.int64)],
        kind_per_layer_group=[CacheKind.PAGED],
        token_range=TokenRange(start=0, end=4),
        is_last=False,
    )

    transceiver = _make_respond_transceiver(session, mid_slice)

    request = SimpleNamespace(
        py_disaggregated_params=DisaggregatedParams(disagg_request_id=42),
        request_id=42,
        prompt_len=8,
        py_beam_width=1,
        py_kv_transfer_start_time=None,
        set_kv_cache_transfer_start=lambda _ts: None,
    )

    KvCacheTransceiverV2.respond_and_send_async(transceiver, request)

    transceiver._build_prefill_extent.assert_called_once_with(request)
    transceiver._create_cache_extent.assert_not_called()
    session.send.assert_called_once_with(mid_slice)
    transceiver._finalize_send.assert_not_called()


def test_pipelined_chunk_without_a_complete_block_is_not_sent():
    """A chunk that completes no block leaves the session untouched."""
    from tensorrt_llm._torch.disaggregation.transceiver import KvCacheTransceiverV2

    session = MagicMock()

    transceiver = _make_respond_transceiver(session, None)

    request = SimpleNamespace(
        py_disaggregated_params=DisaggregatedParams(disagg_request_id=42),
        request_id=42,
        prompt_len=8,
        py_beam_width=1,
        py_kv_transfer_start_time=None,
        set_kv_cache_transfer_start=lambda _ts: None,
    )

    KvCacheTransceiverV2.respond_and_send_async(transceiver, request)

    transceiver._build_prefill_extent.assert_called_once_with(request)
    transceiver._create_cache_extent.assert_not_called()
    session.send.assert_not_called()
    transceiver._finalize_send.assert_not_called()


def test_failed_pipelined_send_retires_without_mutating_request_state():
    from tensorrt_llm._torch.disaggregation.transceiver import KvCacheTransceiverV2

    request = SimpleNamespace(
        state=LlmRequestState.CONTEXT_INIT,
        py_kv_send_session_retired=False,
    )
    session = MagicMock()
    session._enforce_physical_ownership = False
    transceiver = object.__new__(KvCacheTransceiverV2)

    transceiver._close_failed_sessions({42: session}, {42: request}, [42], mark_retired=True)

    assert request.state == LlmRequestState.CONTEXT_INIT
    assert request.py_kv_send_session_retired
    session.close.assert_called_once()


def test_pipelined_multiple_chunks_use_real_builder_and_tx_session():
    """Drive two chunks through respond_and_send_async and a real TxSession."""
    from tensorrt_llm._torch.disaggregation.transceiver import KvCacheTransceiverV2

    rid = 42
    tokens_per_block = 4
    source_block_ids = np.arange(4, dtype=np.int64)
    session = TxSession(
        request_id=rid,
        params=_make_params(rid),
        sender=_stub_sender(),
        prompt_len=16,
        prompt_embeds_digest=None,
    )

    transceiver = object.__new__(KvCacheTransceiverV2)
    transceiver._enable_pipelined_transfer = True
    transceiver._send_sessions = {}
    transceiver._send_reqs = {}
    transceiver._ever_had_send_session = False
    transceiver._transfer_worker = SimpleNamespace(create_tx_session=lambda _req: session)

    def _unexpected_get_block_ids(_req, _idx, _lg):
        raise AssertionError("context-side transfer must use get_block_ordinals, not get_block_ids")

    transceiver._reuse_adapter = SimpleNamespace(
        tokens_per_block=tokens_per_block,
        get_block_ids=_unexpected_get_block_ids,
        get_block_ordinals=lambda _req, _idx, _lg: source_block_ids,
    )
    _use_attention_rank_info(transceiver, tokens_per_block, [None])
    transceiver._kv_cache_manager = SimpleNamespace(tokens_per_block=tokens_per_block)
    transceiver._dp_rank = 0
    transceiver._context_info_endpoint = "ctx"

    request = SimpleNamespace(
        py_disaggregated_params=_make_params(rid),
        request_id=rid,
        py_request_id=rid,
        prompt_len=16,
        py_beam_width=1,
        py_kv_send_session_retired=False,
        prepopulated_prompt_len=0,
        is_generation_only_request=False,
        set_kv_cache_transfer_start=lambda _ts: None,
        state=LlmRequestState.CONTEXT_INIT,
    )

    request.py_last_context_chunk = (0, 8)
    request.context_remaining_length = 8
    transceiver.respond_and_send_async(request)

    request.py_last_context_chunk = (8, 16)
    request.context_remaining_length = 0
    transceiver.respond_and_send_async(request)

    assert [task._chunk.token_range for task in session.kv_tasks] == [
        TokenRange(start=0, end=2 * tokens_per_block),
        TokenRange(start=2 * tokens_per_block, end=4 * tokens_per_block),
    ]
    # Positional tables: each chunk blanks the ordinals outside its range.
    assert [task._chunk.block_ids_per_layer_groups[0].tolist() for task in session.kv_tasks] == [
        [0, 1, -1, -1],
        [-1, -1, 2, 3],
    ]
    assert [task._chunk.is_last for task in session.kv_tasks] == [False, True]
    assert transceiver._send_sessions == {rid: session}
    assert transceiver._send_reqs == {rid: request}
    assert request.state == LlmRequestState.DISAGG_CONTEXT_TRANS_IN_PROGRESS

    session.close()


# ---------------------------------------------------------------------------
# Context-side prefix reuse
# ---------------------------------------------------------------------------

_REUSE_TPB = 4
_REUSE_TOTAL_BLOCKS = 8


def _reuse_token_range(start_block: int, end_block: int) -> TokenRange:
    """A chunk's block window as the block-aligned token range that rides the slice."""
    return TokenRange(start=start_block * _REUSE_TPB, end=end_block * _REUSE_TPB)


def _build_prefill_chunk_tokens_for(
    prepopulated_tokens,
    chunk_start_pos,
    chunk_end_pos,
    resident_blocks=None,
    sliding_window_size=_REUSE_TOTAL_BLOCKS * _REUSE_TPB,
    source_block_ids=None,
    prompt_len=None,
):
    """Drive the real _build_prefill_extent for one chunk, in token coordinates.

    The mocked ``_describe_local`` hands back a positional table over the whole
    prompt: ordinals ``[0, resident_blocks)`` are allocated (slot == ordinal),
    the rest are -1 holes. ``resident_blocks`` defaults to the block holding
    ``chunk_end_pos``. ``source_block_ids`` overrides the whole table.

    ``sliding_window_size`` defaults to a full-attention layer as the V1
    extractor actually builds one: its groups come from max_attention_window_vec
    (resource_manager._get_window_size_to_layers), which has no None to hand
    out, so a full-attention group carries max_attention_window. V2 spells the
    same thing as None. Passing a window shorter than the prompt makes the group
    genuinely windowed.
    """
    from tensorrt_llm._torch.disaggregation.transceiver import KvCacheTransceiverV2

    if prompt_len is None:
        prompt_len = _REUSE_TOTAL_BLOCKS * _REUSE_TPB
    if resident_blocks is None:
        resident_blocks = (chunk_end_pos + _REUSE_TPB - 1) // _REUSE_TPB
    if source_block_ids is None:
        source_block_ids = np.full(_REUSE_TOTAL_BLOCKS, -1, dtype=np.int64)
        source_block_ids[:resident_blocks] = np.arange(resident_blocks)
    # As _describe_local does, the whole-prompt chunk spans the prompt.
    whole = Chunk(
        block_ids_per_layer_groups=[np.asarray(source_block_ids, dtype=np.int64)],
        kind_per_layer_group=[CacheKind.PAGED],
        token_range=TokenRange(start=0, end=prompt_len),
        is_last=True,
    )

    transceiver = MagicMock()
    transceiver._kv_cache_manager.tokens_per_block = _REUSE_TPB
    transceiver._describe_local = MagicMock(return_value=whole)
    _use_attention_rank_info(transceiver, _REUSE_TPB, [sliding_window_size])
    transceiver._send_reqs = {}

    req = MagicMock()
    req.py_disaggregated_params = DisaggregatedParams(disagg_request_id=42)
    req.py_beam_width = 1
    req.prompt_len = prompt_len
    req.prepopulated_prompt_len = prepopulated_tokens
    req.py_last_context_chunk = (chunk_start_pos, chunk_end_pos)
    req.context_remaining_length = req.prompt_len - chunk_end_pos

    extent = KvCacheTransceiverV2._build_prefill_extent(transceiver, req)
    return None if extent is None else extent.local


def _build_prefill_chunk_for(
    prepopulated_blocks,
    chunk_start_block,
    chunk_end_block,
    resident_blocks=None,
):
    """Drive the real _build_prefill_extent for one block-aligned chunk."""
    return _build_prefill_chunk_tokens_for(
        prepopulated_tokens=prepopulated_blocks * _REUSE_TPB,
        chunk_start_pos=chunk_start_block * _REUSE_TPB,
        chunk_end_pos=chunk_end_block * _REUSE_TPB,
        resident_blocks=chunk_end_block if resident_blocks is None else resident_blocks,
    )


def test_build_prefill_chunk_rounds_unaligned_non_final_end_down():
    """An unaligned non-final end stops at the last block it finished computing."""
    chunk = _build_prefill_chunk_tokens_for(
        prepopulated_tokens=0,
        chunk_start_pos=0,
        chunk_end_pos=6,
    )

    assert chunk.is_last is False
    assert chunk.token_range == _reuse_token_range(0, 1)
    assert np.array_equal(chunk.block_ids_per_layer_groups[0], _positional(8, o0=[0]))


def test_unaligned_chunk_boundaries_tile_block_space_exactly():
    """Rounding both bounds down covers every block exactly once."""
    chunk_bounds = [(0, 6), (6, 12), (12, _REUSE_TOTAL_BLOCKS * _REUSE_TPB)]
    slices = [
        _build_prefill_chunk_tokens_for(
            prepopulated_tokens=0,
            chunk_start_pos=start,
            chunk_end_pos=end,
        )
        for start, end in chunk_bounds
    ]

    block_spans = [
        (s.token_range.start // _REUSE_TPB, s.token_range.end // _REUSE_TPB) for s in slices
    ]
    assert block_spans == [(0, 1), (1, 3), (3, _REUSE_TOTAL_BLOCKS)]

    covered = [set(range(start, end)) for start, end in block_spans]
    assert set().union(*covered) == set(range(_REUSE_TOTAL_BLOCKS))
    assert sum(len(c) for c in covered) == _REUSE_TOTAL_BLOCKS
    assert slices[-1].is_last is True


@pytest.mark.parametrize(
    "chunk_start_pos,chunk_end_pos",
    [(0, 2), (5, 7)],
    ids=["first_chunk", "later_chunk"],
)
def test_chunk_completing_no_block_sends_nothing(chunk_start_pos, chunk_end_pos):
    """A chunk inside a single block has nothing to send; the next chunk covers it."""
    assert (
        _build_prefill_chunk_tokens_for(
            prepopulated_tokens=0,
            chunk_start_pos=chunk_start_pos,
            chunk_end_pos=chunk_end_pos,
        )
        is None
    )


def test_swa_blocks_are_deferred_until_the_complete_final_window():
    """Non-final slices omit SWA; the final slice carries its complete active suffix."""
    first_slice = _build_prefill_chunk_tokens_for(
        prepopulated_tokens=0,
        chunk_start_pos=0,
        chunk_end_pos=16,
        resident_blocks=4,
        sliding_window_size=16,
    )
    final_slice = _build_prefill_chunk_tokens_for(
        prepopulated_tokens=0,
        chunk_start_pos=16,
        chunk_end_pos=_REUSE_TOTAL_BLOCKS * _REUSE_TPB,
        resident_blocks=_REUSE_TOTAL_BLOCKS,
        sliding_window_size=16,
        source_block_ids=_positional(8, o4=np.arange(4, _REUSE_TOTAL_BLOCKS)),
    )

    assert first_slice is None
    assert final_slice.is_last is True
    assert np.array_equal(
        final_slice.block_ids_per_layer_groups[0],
        _positional(8, o4=np.arange(4, _REUSE_TOTAL_BLOCKS)),
    )


@pytest.mark.parametrize(
    "window_tokens",
    [None, _REUSE_TOTAL_BLOCKS * _REUSE_TPB, _REUSE_TOTAL_BLOCKS * _REUSE_TPB + _REUSE_TPB],
    ids=["no_window_v2", "window_equals_prompt", "window_exceeds_prompt"],
)
def test_window_covering_the_whole_prompt_streams_like_full_attention(window_tokens):
    """A window the prompt never outgrows evicts nothing, so its chunks stream.

    The two managers describe a full-attention layer differently: V2 uses None
    while V1 hands over max_attention_window, so a group is only genuinely
    windowed when its window cuts the prompt short. Deferring on a non-None
    window alone would hold every V1 group back to the last chunk and silently
    disable pipelining. All three spellings must behave identically.
    """
    chunk = _build_prefill_chunk_tokens_for(
        prepopulated_tokens=0,
        chunk_start_pos=0,
        chunk_end_pos=16,
        resident_blocks=4,
        sliding_window_size=window_tokens,
    )

    assert chunk is not None
    assert chunk.is_last is False
    assert np.array_equal(chunk.block_ids_per_layer_groups[0], _positional(8, o0=np.arange(4)))


def test_unaligned_reuse_prefix_still_extends_first_chunk_to_block_zero():
    """A partial-block reuse hit leaves the first chunk unaligned at both ends."""
    chunk = _build_prefill_chunk_tokens_for(
        prepopulated_tokens=6,
        chunk_start_pos=6,
        chunk_end_pos=14,
    )

    assert chunk.token_range == _reuse_token_range(0, 3)
    assert np.array_equal(chunk.block_ids_per_layer_groups[0], _positional(8, o0=np.arange(3)))


def test_first_chunk_covers_ctx_prefix_reuse():
    """The reused prefix is resident but no chunk spans it, so slice 0 extends to block 0."""
    chunk = _build_prefill_chunk_for(
        prepopulated_blocks=3,
        chunk_start_block=3,
        chunk_end_block=6,
    )

    assert chunk.token_range == _reuse_token_range(0, 6)
    assert np.array_equal(chunk.block_ids_per_layer_groups[0], _positional(8, o0=np.arange(6)))
    assert chunk.is_last is False


@pytest.mark.parametrize(
    "prepopulated_blocks,chunk_start_block,chunk_end_block,expected_start_block",
    [
        (3, 6, 8, 6),
        (0, 4, 8, 4),
        (0, 0, 4, 0),
    ],
    ids=["after_reuse_hit", "no_reuse_later_chunk", "no_reuse_first_chunk"],
)
def test_only_the_first_chunk_extends_to_block_zero(
    prepopulated_blocks, chunk_start_block, chunk_end_block, expected_start_block
):
    """Chunks past the first keep their own start; without reuse nothing changes."""
    chunk = _build_prefill_chunk_for(
        prepopulated_blocks=prepopulated_blocks,
        chunk_start_block=chunk_start_block,
        chunk_end_block=chunk_end_block,
        resident_blocks=_REUSE_TOTAL_BLOCKS,
    )

    assert chunk.token_range == _reuse_token_range(expected_start_block, chunk_end_block)
    expected = np.full(_REUSE_TOTAL_BLOCKS, -1, dtype=np.int64)
    expected[expected_start_block:chunk_end_block] = np.arange(
        expected_start_block, chunk_end_block
    )
    assert np.array_equal(chunk.block_ids_per_layer_groups[0], expected)


def test_single_chunk_with_reuse_degenerates_to_monolithic_slice():
    """One chunk plus a reuse hit yields the same slice shape a monolithic send would.

    The chunk still spans [0, total_blocks), which _build_kv_write_meta addresses
    exactly as an unpipelined write — see
    test_build_kv_write_meta_pairs_holes_by_ordinal.
    """
    chunk = _build_prefill_chunk_for(
        prepopulated_blocks=3,
        chunk_start_block=3,
        chunk_end_block=_REUSE_TOTAL_BLOCKS,
        resident_blocks=_REUSE_TOTAL_BLOCKS,
    )

    assert chunk.is_last is True
    assert chunk.token_range == _reuse_token_range(0, _REUSE_TOTAL_BLOCKS)
    assert np.array_equal(
        chunk.block_ids_per_layer_groups[0],
        np.arange(_REUSE_TOTAL_BLOCKS, dtype=np.int64),
    )


# ---------------------------------------------------------------------------
# Transfer activity as a dimension owned by the transceiver
# ---------------------------------------------------------------------------


def _make_transfer_state_transceiver(session=None, rid: int = 42):
    """Transceiver stub whose session maps are the ownership record."""
    from tensorrt_llm._torch.disaggregation.transceiver import KvCacheTransceiverV2

    sessions = {rid: session} if session is not None else {}
    transceiver = object.__new__(KvCacheTransceiverV2)
    transceiver._init_receive_cancellation_state()
    transceiver._pending_rank_info_admissions = None
    transceiver._context_first_ownership = False
    transceiver._wait_reqs = {}
    transceiver._send_sessions = dict(sessions)
    transceiver._send_reqs = {rid: MagicMock()} if session is not None else {}
    transceiver._recv_sessions = {}
    transceiver._recv_reqs = {}
    return transceiver


def _make_transfer_state_request(rid=42, request_id: int = 42):
    return SimpleNamespace(
        py_disaggregated_params=(
            DisaggregatedParams(disagg_request_id=rid) if rid is not None else None
        ),
        request_id=request_id,
    )


def test_has_inflight_transfer_tracks_send_session_lifetime():
    """Session membership answers the predicate, before and after teardown."""
    from tensorrt_llm._torch.disaggregation.transceiver import KvCacheTransceiverV2

    session = MagicMock()
    session.has_transferring_tasks.return_value = False
    transceiver = _make_transfer_state_transceiver(session)
    request = _make_transfer_state_request()

    assert KvCacheTransceiverV2.has_inflight_transfer(transceiver, request)

    assert KvCacheTransceiverV2.cancel_request(transceiver, request)

    assert not KvCacheTransceiverV2.has_inflight_transfer(transceiver, request)


def test_has_inflight_transfer_false_without_disagg_params():
    """A request that never registered a session owns no transfer resources."""
    from tensorrt_llm._torch.disaggregation.transceiver import KvCacheTransceiverV2

    transceiver = _make_transfer_state_transceiver()
    request = _make_transfer_state_request(rid=None, request_id=7)

    assert not KvCacheTransceiverV2.has_inflight_transfer(transceiver, request)


def test_is_request_in_transmission_uses_transceiver_predicate():
    """A mid-prefill request still counts as transmitting despite CONTEXT_INIT."""
    from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor

    executor = MagicMock()
    executor.kv_cache_transceiver.has_inflight_transfer.return_value = True

    request = SimpleNamespace(state=LlmRequestState.CONTEXT_INIT)

    assert PyExecutor._is_request_in_transmission(executor, request)
    executor.kv_cache_transceiver.has_inflight_transfer.assert_called_once_with(request)


def test_is_request_in_transmission_false_when_nothing_in_flight():
    from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor

    executor = MagicMock()
    executor.kv_cache_transceiver.has_inflight_transfer.return_value = False

    request = SimpleNamespace(state=LlmRequestState.CONTEXT_INIT)

    assert not PyExecutor._is_request_in_transmission(executor, request)


def _make_send_kv_coordinator(canceled_req_ids, active_requests=()):
    """Coordinator over MagicMock services.

    Returns (coordinator, transceiver, transfer_manager).
    """
    from tensorrt_llm._torch.disaggregation.orchestration.coordinator import (
        DisaggTransferCoordinator,
    )

    transceiver = MagicMock()
    transceiver.pipeline_transfer_enabled = True
    transceiver.kv_transfer_timeout_ms = None
    transceiver.has_retired_send_session.return_value = False
    transfer_manager = MagicMock()
    active = list(active_requests)
    coordinator = DisaggTransferCoordinator(
        transceiver=transceiver,
        transfer_manager=transfer_manager,
        kv_cache_manager=MagicMock(),
        dist=SimpleNamespace(rank=0, tp_size=1, world_size=1),
        effects=MagicMock(),
        registry=SimpleNamespace(
            active_requests=lambda: tuple(active),
            contains=lambda request: request in active,
            remove=active.remove,
            canceled_request_ids=lambda: list(canceled_req_ids),
        ),
        enable_attention_dp=False,
    )
    return coordinator, transceiver, transfer_manager


def _make_send_kv_request(is_last_chunk: bool, request_id: int = 7):
    return SimpleNamespace(
        is_context_only_request=True,
        is_finished_due_to_cancellation=False,
        is_context_finished=False,
        is_finished_due_to_length=is_last_chunk,
        is_child=False,
        parent_request_id=None,
        py_disaggregated_params=None,
        request_id=request_id,
        py_request_id=request_id,
        py_kv_transfer_start_time=None,
        state=(
            LlmRequestState.GENERATION_COMPLETE if is_last_chunk else LlmRequestState.CONTEXT_INIT
        ),
    )


def test_send_disagg_ctx_kv_sends_intermediate_chunk_when_not_cancelled():
    coordinator, transceiver, _ = _make_send_kv_coordinator([])
    request = _make_send_kv_request(is_last_chunk=False)

    coordinator.send_completed_context([request])

    transceiver.respond_and_send_async.assert_called_once_with(request)


def test_send_disagg_ctx_kv_sends_final_chunk_in_generation_complete_state():
    """The final context slice is not suppressed by the intermediate-slice state gate."""
    coordinator, transceiver, transfer_manager = _make_send_kv_coordinator([])
    request = _make_send_kv_request(is_last_chunk=True)

    coordinator.send_completed_context([request])

    transfer_manager.start_transfer.assert_called_once_with(request)
    transceiver.respond_and_send_async.assert_called_once_with(request)


@pytest.mark.parametrize(
    ("is_last_chunk", "expected_state"),
    [
        (False, LlmRequestState.CONTEXT_INIT),
        (True, LlmRequestState.GENERATION_COMPLETE),
    ],
)
def test_send_disagg_ctx_kv_skips_retired_session_without_mutating_state(
    is_last_chunk, expected_state
):
    coordinator, transceiver, transfer_manager = _make_send_kv_coordinator([])
    transceiver.has_retired_send_session.return_value = True
    request = _make_send_kv_request(is_last_chunk=is_last_chunk)

    coordinator.send_completed_context([request])

    assert request.state == expected_state
    transfer_manager.start_transfer.assert_not_called()
    transceiver.respond_and_send_async.assert_not_called()


def test_context_send_failure_is_applied_at_next_loop_boundary():
    request = _make_send_kv_request(is_last_chunk=False)
    request.py_kv_transfer_timed_out = False
    coordinator, transceiver, transfer_manager = _make_send_kv_coordinator(
        [], active_requests=[request]
    )
    transceiver.check_context_transfer_status.return_value = SimpleNamespace(
        completed_request_ids=[], error_request_ids=[request.py_request_id]
    )
    transfer_manager.requests_in_transfer.return_value = {}

    coordinator.reap_context_sends()

    # The failure arrived after the request left the manager: nothing to
    # release now, the error is applied at the rank-synchronized pass.
    assert request.state == LlmRequestState.CONTEXT_INIT
    transfer_manager.end_transfer.assert_not_called()

    coordinator.handle_errors_synced()

    assert request.state == LlmRequestState.DISAGG_TRANS_ERROR
    assert not coordinator.take_pending_context_failures()
    coordinator._effects.fail_requests.assert_called_once_with(
        "Error in kv cache transfer for context requests", [request], charge_budget=False
    )


@pytest.mark.parametrize("is_last_chunk", [False, True])
def test_send_disagg_ctx_kv_skips_pending_cancellation(is_last_chunk):
    """A pending cancellation suppresses both intermediate and final slices."""
    request = _make_send_kv_request(is_last_chunk=is_last_chunk)
    coordinator, transceiver, transfer_manager = _make_send_kv_coordinator([request.py_request_id])

    coordinator.send_completed_context([request])

    transceiver.respond_and_send_async.assert_not_called()
    transfer_manager.start_transfer.assert_not_called()
    coordinator._kv_cache_manager.release_index_slot.assert_not_called()

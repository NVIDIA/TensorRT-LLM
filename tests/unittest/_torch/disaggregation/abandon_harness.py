# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A real context peer and a real generation receiver over loopback ZMQ, for the abandoned-receive tests.

The REAL classes of the transfer layer: ``Sender`` + ``TxSession`` on the context side (the object whose send session,
DFlash staging slot and KV a vanished generation request used to leave behind), ``Receiver`` on the generation side, and
``KvCacheTransceiverV2`` methods on stubs built with ``object.__new__`` (the contract tests' pattern) so the real
``check_context_transfer_status`` / ``abandon_unpublished_receive`` run. Faked: the peer registrar (only the rank
identity and the overlap table are read on these paths) and the NIXL agent (no byte moves in a request that was never
published). Both sockets bind the local IP, so this needs no GPU and no fabric.
"""

import time
from types import SimpleNamespace
from typing import Callable, Dict, List, Optional

from tensorrt_llm._torch.disaggregation.native.transfer import Receiver, Sender, TxSession
from tensorrt_llm._torch.disaggregation.transceiver import KvCacheTransceiverV2
from tensorrt_llm.disaggregated_params import DisaggregatedParams, DisaggScheduleStyle

INFO_ENDPOINT = "tcp://ctx-info:1"


def make_params(
    rid: int, *, ctx_dp_rank: Optional[int] = 0, info=INFO_ENDPOINT
) -> DisaggregatedParams:
    return DisaggregatedParams(
        request_type="generation_only",
        disagg_request_id=rid,
        ctx_dp_rank=ctx_dp_rank,
        ctx_info_endpoint=info,
        schedule_style=DisaggScheduleStyle.CONTEXT_FIRST,
    )


def fake_registrar(overlap: Optional[Callable] = None, instance_rank: int = 0) -> SimpleNamespace:
    """The rank identity Sender reads at construction and the overlap table Receiver.abandon reads."""
    return SimpleNamespace(
        self_rank_info=SimpleNamespace(
            device_id=0, instance_rank=instance_rank, instance_name="peer"
        ),
        get_peer_overlap=overlap or (lambda peer_infos, dp: SimpleNamespace(ranks=[dp])),
    )


def wait_until(pred: Callable[[], bool], timeout_s: float = 10.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if pred():
            return True
        time.sleep(0.01)
    return pred()


class RecordingDflash:
    """Stands in for the context DFlash staging registry: records ``release_sent`` (what TxSession.close calls)."""

    def __init__(self) -> None:
        self.released: List[int] = []

    def release_sent(self, session_id: int) -> None:
        self.released.append(session_id)


class Peers:
    """ctx: Sender + TxSessions + a V2 transceiver stub that runs the real ctx status sweep.
    gen: Receiver that already knows the context server (the steady state after the first request) + a V2 stub."""

    def __init__(self, monkeypatch, dflash=None, dp_size: int = 1, n_ctx_ranks: int = 1) -> None:
        import torch

        import tensorrt_llm._torch.disaggregation.native.transfer as transfer_module

        if dflash is not None:
            monkeypatch.setattr(transfer_module, "_dflash_state", lambda: dflash)
        if not torch.cuda.is_available():
            # the Sender's worker thread selects its CUDA device at start; irrelevant to a request that moves no bytes
            monkeypatch.setattr(transfer_module, "CUASSERT", lambda result: result)
            monkeypatch.setattr(torch.cuda, "set_device", lambda device: None)
        self.dflash = dflash
        self.sender = Sender(fake_registrar(), agent=None)
        self.receiver = Receiver(fake_registrar(), agent=None)
        # the generation side has talked to this context server before: its rank table is cached
        self.receiver._sender_ep_instance_map[INFO_ENDPOINT] = SimpleNamespace(
            dp_size=dp_size, sender_endpoints=[self.sender.endpoint] * n_ctx_ranks
        )
        self.tx: Dict[int, TxSession] = {}
        self.ctx_reqs: Dict[int, SimpleNamespace] = {}
        self.ctx = self._ctx_transceiver()
        self.gen = self._gen_transceiver()

    def _ctx_transceiver(self) -> KvCacheTransceiverV2:
        tc = object.__new__(KvCacheTransceiverV2)
        tc._ever_had_send_session = True
        tc._send_sessions = {}
        tc._send_reqs = {}
        tc._ctx_need_tp_sync = False
        tc._ctx_need_pp_sync = False
        tc._fp4_mla_bridge_enabled = False
        tc._sender_future_timeout_ms = None
        tc._dist = SimpleNamespace(
            tp_allgather=None
        )  # read as an argument of the consensus helper, never called here
        tc._transfer_worker = SimpleNamespace(sweep_stale_req_infos=lambda: None)
        return tc

    def _gen_transceiver(self) -> KvCacheTransceiverV2:
        tc = object.__new__(KvCacheTransceiverV2)
        tc._fp4_mla_bridge_enabled = False
        tc._recv_sessions = {}
        tc._recv_reqs = {}
        tc._ever_had_recv_session = (
            False  # check_gen_transfer_status returns at once: no receive ever started
        )
        tc._gen_need_sync = False
        tc.kv_transfer_timeout_ms = None
        # getattr: a Receiver without abandon_unpublished_receive (an older tree) leaves the worker method unset
        tc._transfer_worker = SimpleNamespace(
            abandon_unpublished_receive=getattr(self.receiver, "abandon_unpublished_receive", None)
        )
        # a receive whose publication was still waiting on its admission fence must never start: published = bytes may
        # flow
        tc.started = []
        tc.request_and_receive_async = lambda req: tc.started.append(req.py_request_id)
        return tc

    def ctx_session(self, rid: int, *, ctx_dp_rank: Optional[int] = 0) -> TxSession:
        """The context worker after its prefill: a send session waiting for the generation peer's REQUEST_DATA."""
        req = SimpleNamespace(py_request_id=rid, py_kv_send_session_retired=False)
        session = TxSession(
            request_id=rid,
            params=make_params(rid, ctx_dp_rank=ctx_dp_rank),
            sender=self.sender,
            aux_buffer=None,
            timeout_s=None,
            prompt_len=100,
        )
        self.tx[rid] = session
        self.ctx_reqs[rid] = req
        self.ctx._send_sessions[rid] = session
        self.ctx._send_reqs[rid] = req
        return session

    def sweep_ctx(self):
        """One pass of the context loop's reap: the real KvCacheTransceiverV2.check_context_transfer_status."""
        return self.ctx.check_context_transfer_status(0)

    def shutdown(self) -> None:
        for session in list(self.tx.values()):
            try:
                session.close()
            except Exception:
                pass
        self.receiver.shutdown()
        self.sender.shutdown()

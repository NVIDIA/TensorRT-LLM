# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import msgpack
import pytest
import zmq

from tensorrt_llm._torch.disaggregation.native.messenger import ZMQMessenger
from tensorrt_llm._torch.disaggregation.native.peer import PeerOverlap
from tensorrt_llm._torch.disaggregation.native.rank_info import (
    NATIVE_TRANSFER_PROTOCOL_VERSION,
    RankInfo,
)
from tensorrt_llm._torch.disaggregation.native.transfer import (
    _RANK_INFO_CHALLENGE_TTL_S,
    MessageType,
    PeerIncompatibleError,
    RankInfoAuthenticationError,
    RankInfoServer,
    Receiver,
    SessionStatus,
    TransferWorker,
    TransferWorkerConfig,
    WaitResult,
    _rank_info_auth_tag,
    _validate_rank_info_auth_key,
)
from tensorrt_llm._torch.disaggregation.orchestration.cancellation import ReceiveCancellation
from tensorrt_llm._torch.disaggregation.orchestration.coordinator import DisaggTransferCoordinator
from tensorrt_llm._torch.disaggregation.transceiver import KvCacheTransceiverV2
from tensorrt_llm.bindings import LlmRequestState
from tensorrt_llm.disaggregated_params import DisaggregatedParams, DisaggScheduleStyle

pytestmark = pytest.mark.cpu_only

_AUTH_KEY = b"k" * 32
_ENDPOINT = "tcp://127.0.0.1:1234"
_TRANSFER_MODULE = "tensorrt_llm._torch.disaggregation.native.transfer"


def _make_receiver() -> Receiver:
    receiver = Receiver.__new__(Receiver)
    # No transport resources are created by these method-level tests; mark the
    # receiver shut down so its destructor can safely run during any later test.
    receiver._sessions_lock = threading.Lock()
    receiver._shutdown = True
    receiver._sender_ep_instance_map = {}
    receiver._registrations = {}
    return receiver


def _make_server(key=_AUTH_KEY) -> RankInfoServer:
    server = RankInfoServer.__new__(RankInfoServer)
    server._shutdown = True
    server._rank_info = Mock(to_bytes=Mock(return_value=b"rank-info"))
    server._rank_info_auth_key = key
    server._rank_info_auth_challenges = OrderedDict()
    server._messenger = Mock(endpoint=_ENDPOINT)
    return server


def _context_rank_info(**overrides: object) -> RankInfo:
    """RankInfo of a one-rank context server, with the given fields replaced."""
    fields = dict(
        instance_name="ctx",
        instance_rank=0,
        tp_size=1,
        tp_rank=0,
        pp_size=1,
        pp_rank=0,
        layer_num_per_pp=[2],
        sender_endpoints=["tcp://ctx-sender"],
        self_endpoint="",
        transfer_engine_info=b"",
    )
    fields.update(overrides)
    return RankInfo(**fields)


@pytest.mark.parametrize("key", [None, b"rank-info-test-secret"])
def test_transfer_worker_config_repr_omits_auth_key(key):
    config = TransferWorkerConfig(
        kv_cache_manager=Mock(),
        device_id=0,
        instance_name="test-instance",
        rank_info_auth_key=key,
    )

    assert config.rank_info_auth_key == key
    config_repr = repr(config)
    assert "rank_info_auth_key" not in config_repr
    if key is not None:
        assert key.decode("ascii") not in config_repr
    assert "test-instance" in config_repr


def test_rank_info_server_challenges_unauthenticated_request():
    server = _make_server()

    with patch(f"{_TRANSFER_MODULE}.secrets.token_bytes", return_value=b"n" * 32):
        server._handle_rank_info_request(b"client", [MessageType.REQUEST_INSTANCE_INFO])

    server._rank_info.to_bytes.assert_not_called()
    server._messenger.send.assert_called_once_with(
        [b"client", MessageType.AUTHENTICATION_CHALLENGE, b"n" * 32]
    )


def test_rank_info_server_accepts_once_with_valid_tag():
    server = _make_server()
    nonce = b"n" * 32
    server._rank_info_auth_challenges[b"client"] = (
        nonce,
        time.monotonic() + _RANK_INFO_CHALLENGE_TTL_S,
    )
    request = [
        MessageType.REQUEST_INSTANCE_INFO,
        nonce,
        _rank_info_auth_tag(_AUTH_KEY, _ENDPOINT, nonce),
    ]

    server._handle_rank_info_request(b"client", request)
    server._messenger.send.assert_called_once_with([b"client", b"rank-info"])

    assert isinstance(server._messenger, Mock)
    server._messenger.reset_mock()
    server._handle_rank_info_request(b"client", request)
    server._messenger.send.assert_called_once_with([b"client", MessageType.AUTHENTICATION_ERROR])


def test_rank_info_server_rejects_wrong_key_and_consumes_challenge():
    server = _make_server()
    nonce = b"n" * 32
    server._rank_info_auth_challenges[b"client"] = (
        nonce,
        time.monotonic() + _RANK_INFO_CHALLENGE_TTL_S,
    )
    request = [
        MessageType.REQUEST_INSTANCE_INFO,
        nonce,
        _rank_info_auth_tag(b"wrong-key" * 4, _ENDPOINT, nonce),
    ]

    server._handle_rank_info_request(b"client", request)

    server._messenger.send.assert_called_once_with([b"client", MessageType.AUTHENTICATION_ERROR])
    assert b"client" not in server._rank_info_auth_challenges
    server._rank_info.to_bytes.assert_not_called()


def test_receiver_rejects_pre_recovery_protocol_before_registration() -> None:
    receiver = _make_receiver()
    receiver._rank_info_timeout_s = 60.0
    receiver._rank_info_auth_key = None
    receiver._incompatible_peers = {}
    receiver._extract_info_endpoint = Mock(return_value=_ENDPOINT)
    receiver._registrar = Mock()
    receiver._get_or_connect_dealer = Mock()
    messenger = Mock()
    messenger.receive.return_value = [msgpack.packb({"protocol_version": 3})]

    with patch(f"{_TRANSFER_MODULE}.ZMQMessenger", return_value=messenger):
        with pytest.raises(
            PeerIncompatibleError,
            match=f"local={NATIVE_TRANSFER_PROTOCOL_VERSION}, peer=3",
        ):
            receiver._get_sender_info(Mock())

    assert _ENDPOINT in receiver._incompatible_peers
    assert not receiver._registrar.mock_calls
    receiver._get_or_connect_dealer.assert_not_called()


def _keyless_receiver() -> Receiver:
    receiver = _make_receiver()
    receiver._rank_info_timeout_s = 60.0
    receiver._rank_info_auth_key = None
    receiver._incompatible_peers = {}
    receiver._sender_ep_instance_map = {}
    receiver._dealers = {}
    receiver._registrar = Mock()
    receiver._registrar.compute_peer_overlap.return_value = PeerOverlap(ranks=[0])
    return receiver


def _look_up(
    receiver: Receiver,
    reply_frames: list[object],
    make_dealer: Callable[[str], Mock],
    *,
    key: bytes | None = None,
) -> RankInfo:
    """Look up _ENDPOINT, which replies ``reply_frames``; dealers come from ``make_dealer``."""
    info_messenger = Mock()
    if key is not None:
        receiver._rank_info_auth_key = key
        info_messenger.receive.side_effect = [
            [MessageType.AUTHENTICATION_CHALLENGE, b"n" * 32],
            reply_frames,
        ]
    else:
        info_messenger.receive.return_value = reply_frames

    def make_messenger(*, mode: str, endpoint: str) -> Mock:
        return info_messenger if endpoint == _ENDPOINT else make_dealer(endpoint)

    with (
        patch(f"{_TRANSFER_MODULE}.ZMQMessenger", side_effect=make_messenger),
        patch(f"{_TRANSFER_MODULE}.MambaPolicy.validate_peer_compatible"),
        patch(f"{_TRANSFER_MODULE}.AttentionPolicy.validate_peer_compatible"),
    ):
        return receiver._get_sender_info(SimpleNamespace(ctx_info_endpoint=_ENDPOINT))


@pytest.mark.parametrize(
    ("reply", "overlap", "key", "match"),
    [
        (
            [_context_rank_info().to_bytes(), b"extra"],
            PeerOverlap(ranks=[0]),
            _AUTH_KEY,
            "Invalid RankInfo reply",
        ),
        ([], PeerOverlap(ranks=[0]), _AUTH_KEY, "Invalid RankInfo reply"),
        (
            [
                msgpack.packb(
                    {"protocol_version": NATIVE_TRANSFER_PROTOCOL_VERSION, "attention": {}}
                )
            ],
            PeerOverlap(ranks=[0]),
            None,
            "is incompatible",
        ),
        (
            [_context_rank_info(dp_size=3).to_bytes()],
            PeerOverlap(ranks=[0]),
            None,
            "is incompatible",
        ),
        (
            [_context_rank_info(tp_size=2, sender_endpoints=["tcp://ctx-sender", ""]).to_bytes()],
            PeerOverlap(ranks=[0]),
            None,
            "is incompatible",
        ),
        (
            [
                _context_rank_info(
                    tp_size=2,
                    sender_endpoints=["tcp://ctx-sender", "tcp://ctx-sender"],
                ).to_bytes()
            ],
            PeerOverlap(ranks=[0]),
            None,
            "is incompatible",
        ),
        ([_context_rank_info().to_bytes()], PeerOverlap(ranks=[1]), None, "is incompatible"),
        (
            [_context_rank_info().to_bytes()],
            AttributeError("bad overlap"),
            None,
            "is incompatible",
        ),
    ],
    ids=[
        "two-frames",
        "zero-frames",
        "malformed-payload",
        "dp-not-divide",
        "empty-endpoint",
        "duplicate-endpoint",
        "overlap-rank-oob",
        "overlap-error",
    ],
)
def test_receiver_rejects_invalid_rank_info_before_caching(
    reply: list[object], overlap: object, key: bytes | None, match: str
) -> None:
    """A reply that does not decode to a usable RankInfo rejects the peer before any dealer."""
    receiver = _keyless_receiver()
    if isinstance(overlap, Exception):
        receiver._registrar.compute_peer_overlap.side_effect = overlap
    else:
        receiver._registrar.compute_peer_overlap.return_value = overlap
    make_dealer = Mock()

    with pytest.raises(PeerIncompatibleError, match=match):
        _look_up(receiver, reply, make_dealer, key=key)

    assert _ENDPOINT in receiver._incompatible_peers
    assert not receiver._sender_ep_instance_map
    assert receiver._dealers == {}
    make_dealer.assert_not_called()
    receiver._registrar.get_peer_overlap.assert_not_called()


def test_rejected_context_peer_keeps_no_dealers() -> None:
    """A sender endpoint ZMQ cannot connect to keeps no dealers open.

    Dealers opened before a sender endpoint that ZMQ rejects are closed again.
    A transport a DEALER cannot use fails only the request; the peer is not
    blacklisted, so a transient socket error stays retriable.
    """
    receiver = _keyless_receiver()
    reply = _context_rank_info(tp_size=2, sender_endpoints=["tcp://ctx-sender", "not-an-endpoint"])
    dealers = {}

    def make_dealer(endpoint: str) -> Mock:
        if endpoint == "not-an-endpoint":
            raise zmq.ZMQError(zmq.EINVAL)
        return dealers.setdefault(endpoint, Mock())

    with pytest.raises(zmq.ZMQError):
        _look_up(receiver, [reply.to_bytes()], make_dealer)

    assert not receiver._incompatible_peers
    assert not receiver._sender_ep_instance_map
    assert receiver._dealers == {}
    dealers["tcp://ctx-sender"].stop.assert_called_once_with()


def test_receiver_rejects_an_unusable_ctx_info_endpoint() -> None:
    """An endpoint ZMQ cannot connect to fails only that request and releases the socket."""
    receiver = _make_receiver()
    receiver._rank_info_timeout_s = 60.0
    receiver._incompatible_peers = {}
    receiver._sender_ep_instance_map = {}
    params = SimpleNamespace(ctx_info_endpoint="not-an-endpoint")

    with patch.object(ZMQMessenger, "stop", autospec=True, side_effect=ZMQMessenger.stop) as stop:
        with pytest.raises(zmq.ZMQError):
            receiver._get_sender_info(params)

    stop.assert_called_once()
    assert not receiver._incompatible_peers
    assert not receiver._sender_ep_instance_map


@pytest.mark.parametrize(
    ("params", "sender_info", "exc_type", "match"),
    [
        (
            DisaggregatedParams(ctx_request_id=7, disagg_request_id=7),
            None,
            ValueError,
            "ctx_info_endpoint is required",
        ),
        (
            DisaggregatedParams(ctx_info_endpoint="", ctx_request_id=7, disagg_request_id=7),
            None,
            ValueError,
            "non-empty string",
        ),
        (
            DisaggregatedParams(ctx_info_endpoint=5, ctx_request_id=7, disagg_request_id=7),
            None,
            ValueError,
            "non-empty string",
        ),
        (
            DisaggregatedParams(
                ctx_info_endpoint="a" * 1025, ctx_request_id=7, disagg_request_id=7
            ),
            None,
            ValueError,
            "exceeds",
        ),
        (
            DisaggregatedParams(
                ctx_info_endpoint="not-an-endpoint", ctx_request_id=7, disagg_request_id=7
            ),
            None,
            zmq.ZMQError,
            "",
        ),
        (
            DisaggregatedParams(
                ctx_info_endpoint=_ENDPOINT, ctx_request_id=2**64, disagg_request_id=7
            ),
            "unexpected",
            ValueError,
            "64-bit integer",
        ),
        (
            DisaggregatedParams(
                ctx_info_endpoint=_ENDPOINT,
                ctx_request_id=7,
                disagg_request_id=7,
                ctx_dp_rank=1,
            ),
            SimpleNamespace(dp_size=1),
            ValueError,
            "not a DP rank",
        ),
        (
            DisaggregatedParams(
                ctx_info_endpoint=_ENDPOINT,
                ctx_request_id=7,
                disagg_request_id=7,
                ctx_dp_rank="0",
            ),
            SimpleNamespace(dp_size=1),
            ValueError,
            "not a DP rank",
        ),
    ],
    ids=[
        "missing-endpoint",
        "empty-endpoint",
        "int-endpoint",
        "long-endpoint",
        "bad-zmq-endpoint",
        "id-over-int64",
        "dp-rank-oob",
        "dp-rank-str",
    ],
)
def test_receiver_dispatch_task_isolates_invalid_handoff(
    params: DisaggregatedParams, sender_info: object, exc_type: type[Exception], match: str
) -> None:
    """A bad handoff field fails only its request and reaches no peer cache."""
    receiver = _keyless_receiver()
    receiver._get_session = Mock(return_value=Mock(lock=threading.Lock()))
    if sender_info == "unexpected":
        receiver._get_sender_info = Mock(side_effect=AssertionError("unexpected peer lookup"))
    elif sender_info is not None:
        receiver._get_sender_info = Mock(return_value=sender_info)
    task = Mock(_enforce_physical_ownership=False, _unique_rid=7, _params=params)

    receiver.dispatch_task(task)

    task.fail.assert_called_once()
    err = task.fail.call_args.args[0]
    assert isinstance(err, exc_type)
    assert match in str(err)
    assert not receiver._incompatible_peers
    receiver._registrar.get_peer_overlap.assert_not_called()


@pytest.mark.parametrize("key", [None, _AUTH_KEY])
def test_receiver_rank_info_exchange(key):
    receiver = _make_receiver()
    receiver._rank_info_timeout_s = 60.0
    receiver._rank_info_auth_key = key
    receiver._incompatible_peers = {}
    receiver._extract_info_endpoint = Mock(return_value=_ENDPOINT)
    receiver._registrar = Mock()
    receiver._registrar.compute_peer_overlap.return_value = PeerOverlap(ranks=[0])
    sender_info = Mock(
        sender_endpoints=["tcp://ctx-sender"],
        protocol_version=NATIVE_TRANSFER_PROTOCOL_VERSION,
        instance_rank=0,
        tp_size=1,
        tp_rank=0,
        pp_size=1,
        pp_rank=0,
        cp_size=1,
        cp_rank=0,
        dp_size=1,
    )
    info_messenger = Mock()
    info_messenger.receive.side_effect = (
        [[MessageType.AUTHENTICATION_CHALLENGE, b"n" * 32], [b"rank-info"]]
        if key is not None
        else [[b"rank-info"]]
    )
    # Registration handshake dealers are ephemeral per sender endpoint.
    dealer = Mock()
    dealer.endpoint = "tcp://ctx-sender"
    dealer.receive.return_value = [MessageType.REGISTER_RANK_INFO_ACK]

    def make_messenger(*, mode: str, endpoint: str) -> Mock:
        return info_messenger if endpoint == _ENDPOINT else dealer

    def receive_replies(dealers, *, deadline, blocking):
        for d in dealers:
            yield d.endpoint, d.receive()

    with (
        patch(f"{_TRANSFER_MODULE}.ZMQMessenger", side_effect=make_messenger),
        patch(f"{_TRANSFER_MODULE}.receive_ready_replies", side_effect=receive_replies),
        patch(f"{_TRANSFER_MODULE}.RankInfo.from_bytes", return_value=sender_info),
        patch(f"{_TRANSFER_MODULE}.validate_rank_info_layout"),
        patch(f"{_TRANSFER_MODULE}.MambaPolicy.validate_peer_compatible"),
        patch(f"{_TRANSFER_MODULE}.AttentionPolicy.validate_peer_compatible"),
    ):
        assert receiver._get_sender_info(Mock()) is sender_info

    authenticated_request = [
        MessageType.REQUEST_INSTANCE_INFO,
        b"n" * 32,
        _rank_info_auth_tag(_AUTH_KEY, _ENDPOINT, b"n" * 32),
    ]
    expected_calls = [call([MessageType.REQUEST_INSTANCE_INFO])]
    if key is not None:
        expected_calls.append(call(authenticated_request))
    assert info_messenger.send.call_args_list == expected_calls
    info_messenger.stop.assert_called_once_with()
    dealer.send.assert_called_once_with(
        [MessageType.REGISTER_RANK_INFO, receiver._registrar.self_rank_info.to_bytes()]
    )
    dealer.stop.assert_called_once_with()


@pytest.mark.parametrize("key", [b"", "not-bytes"])
def test_transfer_worker_rejects_invalid_configured_key_before_native_setup(key):
    with pytest.raises(ValueError, match="internal_request_auth_key"):
        TransferWorker(
            TransferWorkerConfig(
                kv_cache_manager=Mock(), device_id=0, instance_name="test", rank_info_auth_key=key
            )
        )


@pytest.mark.parametrize("ownership", [False, True])
def test_authentication_failure_fails_only_affected_task(ownership):
    receiver = _make_receiver()
    receiver._rank_info_timeout_s = 60.0
    receiver._build_recv_req_info = Mock()
    receiver._get_sender_info = Mock(side_effect=RankInfoAuthenticationError("wrong key"))
    session = Mock(lock=threading.Lock())
    receiver._get_session = Mock(return_value=session)
    task = Mock(_enforce_physical_ownership=ownership)
    receiver.dispatch_task(task)
    task.fail.assert_called_once()
    assert isinstance(task.fail.call_args.args[0], RankInfoAuthenticationError)
    if ownership:
        session.cancel_unpublished_task.assert_called_once_with(task)
    else:
        session.cancel_unpublished_task.assert_not_called()


def test_full_cache_preserves_live_challenges():
    server = _make_server()
    with patch(f"{_TRANSFER_MODULE}._RANK_INFO_CHALLENGE_CACHE_SIZE", 1):
        server._handle_rank_info_request(b"client", [MessageType.REQUEST_INSTANCE_INFO])
        pending = server._rank_info_auth_challenges[b"client"]
        assert isinstance(server._messenger, Mock)
        server._messenger.reset_mock()
        server._handle_rank_info_request(b"other", [MessageType.REQUEST_INSTANCE_INFO])
        server._messenger.send.assert_called_once_with([b"other", MessageType.AUTHENTICATION_ERROR])
        # A retry by the original client reuses the nonce without refreshing its expiry.
        server._handle_rank_info_request(b"client", [MessageType.REQUEST_INSTANCE_INFO])
        assert list(server._rank_info_auth_challenges.items()) == [(b"client", pending)]
        nonce = pending[0]
        server._handle_rank_info_request(
            b"client",
            [
                MessageType.REQUEST_INSTANCE_INFO,
                nonce,
                _rank_info_auth_tag(_AUTH_KEY, _ENDPOINT, nonce),
            ],
        )
    server._messenger.send.assert_called_with([b"client", b"rank-info"])


@pytest.mark.parametrize("request_new_first", [False, True])
def test_expired_challenge_cannot_authenticate_and_frees_capacity(request_new_first):
    server = _make_server()
    with (
        patch(f"{_TRANSFER_MODULE}._RANK_INFO_CHALLENGE_CACHE_SIZE", 1),
        patch(f"{_TRANSFER_MODULE}.time.monotonic", return_value=0) as clock,
    ):
        server._handle_rank_info_request(b"old", [MessageType.REQUEST_INSTANCE_INFO])
        nonce = server._rank_info_auth_challenges[b"old"][0]
        clock.return_value = _RANK_INFO_CHALLENGE_TTL_S
        if request_new_first:
            server._handle_rank_info_request(b"new", [MessageType.REQUEST_INSTANCE_INFO])
            assert list(server._rank_info_auth_challenges) == [b"new"]
        server._handle_rank_info_request(
            b"old",
            [
                MessageType.REQUEST_INSTANCE_INFO,
                nonce,
                _rank_info_auth_tag(_AUTH_KEY, _ENDPOINT, nonce),
            ],
        )
    server._rank_info.to_bytes.assert_not_called()
    server._messenger.send.assert_called_with([b"old", MessageType.AUTHENTICATION_ERROR])
    if not request_new_first:
        server._handle_rank_info_request(b"new", [MessageType.REQUEST_INSTANCE_INFO])
        assert list(server._rank_info_auth_challenges) == [b"new"]


@pytest.mark.parametrize("extra_frames", [[b"nonce"], [b"nonce", b"tag", b"extra"]])
def test_malformed_followup_consumes_challenge(extra_frames):
    server = _make_server()
    server._handle_rank_info_request(b"client", [MessageType.REQUEST_INSTANCE_INFO])
    nonce = server._rank_info_auth_challenges[b"client"][0]
    server._handle_rank_info_request(b"client", [MessageType.REQUEST_INSTANCE_INFO, *extra_frames])
    assert b"client" not in server._rank_info_auth_challenges
    server._handle_rank_info_request(
        b"client",
        [
            MessageType.REQUEST_INSTANCE_INFO,
            nonce,
            _rank_info_auth_tag(_AUTH_KEY, _ENDPOINT, nonce),
        ],
    )
    server._rank_info.to_bytes.assert_not_called()
    server._messenger.send.assert_called_with([b"client", MessageType.AUTHENTICATION_ERROR])


def test_receiver_reports_full_cache_as_busy_not_version_mismatch():
    receiver = _make_receiver()
    receiver._rank_info_timeout_s = 60.0
    receiver._incompatible_peers = {}
    receiver._extract_info_endpoint = Mock(return_value=_ENDPOINT)
    messenger = Mock()
    messenger.receive.return_value = [MessageType.AUTHENTICATION_ERROR]
    with patch(f"{_TRANSFER_MODULE}.ZMQMessenger", return_value=messenger):
        with pytest.raises(RankInfoAuthenticationError, match="server is busy; retry"):
            receiver._get_sender_info(Mock())
    messenger.send.assert_called_once_with([MessageType.REQUEST_INSTANCE_INFO])
    messenger.stop.assert_called_once()
    assert not receiver._incompatible_peers


@pytest.mark.parametrize("key", [None, _AUTH_KEY])
def test_server_warns_only_when_authentication_is_disabled(key):
    with (
        patch(f"{_TRANSFER_MODULE}.ZMQMessenger"),
        patch(f"{_TRANSFER_MODULE}.logger.warning") as warning,
    ):
        server = RankInfoServer(Mock(), addr="127.0.0.1", port=1234, rank_info_auth_key=key)
        if key is None:
            warning.assert_called_once()
            assert "without authentication" in warning.call_args.args[0]
        else:
            warning.assert_not_called()
        assert _validate_rank_info_auth_key(key) == key
        server.shutdown()


def test_server_without_key_returns_rank_info_without_challenge():
    server = _make_server(key=None)
    server._handle_rank_info_request(b"client", [MessageType.REQUEST_INSTANCE_INFO])
    server._messenger.send.assert_called_once_with([b"client", b"rank-info"])
    assert not server._rank_info_auth_challenges


@pytest.mark.parametrize(
    "key,reply",
    [
        (None, [MessageType.AUTHENTICATION_CHALLENGE, b"n" * 32]),
        (_AUTH_KEY, [b"unauthenticated-rank-info"]),
    ],
)
def test_receiver_rejects_mismatched_authentication_modes(key, reply):
    receiver = _make_receiver()
    receiver._rank_info_timeout_s = 60.0
    receiver._rank_info_auth_key = key
    receiver._incompatible_peers = {}
    receiver._extract_info_endpoint = Mock(return_value=_ENDPOINT)
    messenger = Mock()
    messenger.receive.return_value = reply
    with (
        patch(f"{_TRANSFER_MODULE}.ZMQMessenger", return_value=messenger),
        patch(f"{_TRANSFER_MODULE}.RankInfo.from_bytes") as decode,
    ):
        with pytest.raises(RankInfoAuthenticationError, match="internal_request_auth_key"):
            receiver._get_sender_info(Mock())
        decode.assert_not_called()
    messenger.send.assert_called_once_with([MessageType.REQUEST_INSTANCE_INFO])
    messenger.stop.assert_called_once()


@pytest.mark.parametrize("rejected_rank", [None, 0, 1])
@pytest.mark.parametrize("error_type", [RankInfoAuthenticationError, ValueError])
@pytest.mark.parametrize("idle_skip", [False, True])
def test_rank_info_admission_waits_for_asymmetric_receive_fences(
    rejected_rank, error_type, idle_skip
):
    barrier = threading.Barrier(2, timeout=5)
    payloads = [None, None]
    histories = [[], []]
    coordinators, transceivers, requests, fences = [], [], [], []

    def gather(rank, payload):
        histories[rank].append(type(payload))
        payloads[rank] = payload
        barrier.wait()
        result = list(payloads)
        barrier.wait()
        return result

    for rank in range(2):
        tc = object.__new__(KvCacheTransceiverV2)
        tc._init_receive_cancellation_state()
        tc.kv_transfer_timeout_ms = None
        tc._gen_need_sync = True
        tc._init_gen_idle_poll(idle_skip)
        tc._gen_allgather = lambda payload, rank=rank: gather(rank, payload)
        tc._mapping = SimpleNamespace(world_size=2, pp_size=1, enable_attention_dp=False)
        tc._pending_rank_info_admissions = {}
        tc._recv_sessions, tc._recv_reqs = {}, {}
        tc._ever_had_recv_session = False
        tc._validate_bridge_req = Mock(return_value=True)
        tc._start_async_receive = Mock()
        tc._transfer_worker = Mock(begin_rank_info=Mock(return_value=None))
        if rank == rejected_rank:
            tc._transfer_worker.begin_rank_info.side_effect = error_type("peer rejected")
        req = SimpleNamespace(
            py_request_id=7,
            request_id=7,
            py_disaggregated_params=None,
            state=LlmRequestState.DISAGG_GENERATION_INIT,
            set_kv_cache_transfer_start=Mock(),
        )
        fence = Mock(query=Mock(return_value=rank == 0))
        coordinator = object.__new__(DisaggTransferCoordinator)
        coordinator._transceiver = tc
        coordinator._defer_unready_gen_receives = True
        coordinator._unpublished_gen_receives = {7: (req, fence)}
        coordinator._retiring_gen_receives = {}
        coordinator._pending_gen_cancellation_intents = {}
        coordinator._peer_failed_gen_cancellations = set()
        coordinator._stamp_gen_transfer_start = Mock()
        coordinator.inflight_cancel_active = Mock(return_value=False)
        coordinator._check_transfer_errors = Mock()
        coordinators.append(coordinator)
        transceivers.append(tc)
        requests.append(req)
        fences.append(fence)

    def poll_both():
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(c.poll_gen_transfers) for c in coordinators]
            for future in futures:
                future.result(timeout=10)

    with patch(
        "tensorrt_llm._torch.disaggregation.orchestration.coordinator.uses_async_gen_transfer",
        return_value=True,
    ):
        poll_both()
        for tc in transceivers:
            tc._start_async_receive.assert_not_called()
        transceivers[0]._transfer_worker.begin_rank_info.assert_called_once()
        transceivers[1]._transfer_worker.begin_rank_info.assert_not_called()
        # A duplicate local dispatch also must not enter a collective or redo admission.
        transceivers[0].request_and_receive_async(requests[0])
        transceivers[0]._transfer_worker.begin_rank_info.assert_called_once()
        assert histories == [[tuple, list], [tuple, list]]

        fences[1].query.return_value = True
        poll_both()

    expected = [tuple, list, tuple]
    if rejected_rank is None:
        expected.append(dict)
    expected.append(list)
    assert histories == [expected, expected]
    for tc, req in zip(transceivers, requests):
        assert not tc._pending_rank_info_admissions
        if rejected_rank is None:
            tc._start_async_receive.assert_called_once_with(req)
        else:
            tc._start_async_receive.assert_not_called()
            assert req.state == LlmRequestState.DISAGG_TRANS_ERROR


@pytest.mark.parametrize("failure_stage", ["extent", "open", "publish"])
@pytest.mark.parametrize("failed_rank", [0, 1])
@pytest.mark.parametrize("idle_skip", [False, True])
@pytest.mark.parametrize("cancel_locally", [False, True])
def test_receive_start_failure_preserves_collectives_and_ownership(
    failure_stage, failed_rank, idle_skip, cancel_locally
):
    barrier = threading.Barrier(2, timeout=5)
    payloads = [None, None]
    histories = [[], []]
    transceivers, requests, sessions = [], [], []

    def gather(rank, payload):
        histories[rank].append(type(payload))
        payloads[rank] = payload
        barrier.wait()
        result = list(payloads)
        barrier.wait()
        return result

    def make_transceiver(rank):
        tc = object.__new__(KvCacheTransceiverV2)
        tc._init_receive_cancellation_state()
        tc._gen_need_sync = True
        tc._init_gen_idle_poll(idle_skip)
        tc._gen_allgather = lambda payload: gather(rank, payload)
        tc._dist = SimpleNamespace(rank=rank)
        tc._ever_had_recv_session = True
        tc._recv_sessions, tc._recv_reqs = {}, {}
        tc._wait_reqs, tc._send_sessions = {}, {}
        tc._page_table = None
        tc._request_kv_bytes = Mock(return_value=0)
        rank_requests = {
            rid: SimpleNamespace(
                py_request_id=rid,
                request_id=rid,
                py_disaggregated_params=None,
                state=LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS,
            )
            for rid in (7, 8)
        }
        tc._pending_rank_info_admissions = {rid: (req, None) for rid, req in rank_requests.items()}
        rank_sessions = {}

        def maybe_fail(req, stage):
            if rank == failed_rank and req.request_id == 7 and stage == failure_stage:
                raise ValueError("receive start failed")

        def extent(req):
            maybe_fail(req, "extent")
            return SimpleNamespace(local=None)

        def open_source(req):
            maybe_fail(req, "open")
            source = SimpleNamespace(session=None)

            def fetch(_extent, *, expected_write_bytes):
                session = Mock(
                    _enforce_physical_ownership=True,
                    status=SessionStatus.INIT,
                    resources_drained=Mock(return_value=False),
                    is_completed=Mock(return_value=False),
                    has_failed=Mock(return_value=False),
                    wait_complete=Mock(return_value=None),
                    close=Mock(return_value=True),
                )

                def fail_admission(_error):
                    session.status = SessionStatus.ERROR
                    session.has_failed.return_value = True
                    session.wait_complete.return_value = WaitResult.FAILED

                session.fail_admission.side_effect = fail_admission
                source.session = session
                rank_sessions[req.request_id] = session
                maybe_fail(req, "publish")

            source.fetch = fetch
            return source

        tc._create_cache_extent = extent
        tc._open_peer_source = Mock(side_effect=open_source)
        requests.append(rank_requests)
        sessions.append(rank_sessions)
        return tc

    transceivers = [make_transceiver(rank) for rank in range(2)]

    def poll_both():
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(tc.check_gen_transfer_status, 0) for tc in transceivers]
            return [future.result(timeout=10) for future in futures]

    with patch(
        "tensorrt_llm._torch.disaggregation.transceiver.disagg_diagnostics."
        "DISAGG_TRANSFER_DIAGNOSTICS_ENABLED",
        False,
    ):
        first = poll_both()
        if cancel_locally:
            tc = transceivers[failed_rank]
            tc.cancel_request(requests[failed_rank][7])
            assert 7 in tc._rank_info_start_failures
        for rank, tc in enumerate(transceivers):
            assert not first[rank].error_request_ids
            assert not tc._pending_rank_info_admissions
            assert 8 in tc._recv_sessions
            assert requests[rank][7].state == LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS
            for session in sessions[rank].values():
                session.close.assert_not_called()
                session.resources_drained.return_value = True
        second = poll_both()

    assert histories == [[tuple, dict, list, tuple, list]] * 2
    for rank, tc in enumerate(transceivers):
        assert second[rank].error_request_ids == [7]
        assert requests[rank][7].state == LlmRequestState.DISAGG_TRANS_ERROR
        assert not tc._rank_info_start_failures
        assert 7 not in tc._recv_sessions
        assert 7 not in tc._recv_reqs
        assert 8 in tc._recv_sessions
        sessions[rank][8].close.assert_not_called()
        if 7 in sessions[rank]:
            sessions[rank][7].close.assert_called_once()


def test_cancel_pending_rank_info_admission_does_not_publish():
    tc = object.__new__(KvCacheTransceiverV2)
    tc._init_receive_cancellation_state()
    req = SimpleNamespace(py_request_id=7, request_id=7, py_disaggregated_params=None)
    tc._pending_rank_info_admissions = {7: (req, None)}
    tc._wait_reqs, tc._send_sessions, tc._recv_sessions = {}, {}, {}
    tc._gen_allgather = Mock(return_value=[([], {}), ([], {7: None})])
    tc._start_async_receive = Mock()
    assert tc.cancel_request(req)
    assert tc._poll_rank_info_admissions([]) == ([], [])
    tc._start_async_receive.assert_not_called()


@pytest.mark.parametrize("last_waiter", ["cancel", "shutdown", "timeout"])
def test_shared_rank_info_handshake_survives_one_cancellation(last_waiter: str) -> None:
    receiver = _make_receiver()
    receiver._rank_info_auth_key = _AUTH_KEY
    receiver._rank_info_timeout_s = 1.0
    receiver._incompatible_peers = {}
    tc = object.__new__(KvCacheTransceiverV2)
    tc._init_receive_cancellation_state()
    tc._pending_rank_info_admissions = {}
    tc._recv_reqs, tc._send_reqs = {}, {}
    tc._wait_reqs, tc._send_sessions, tc._recv_sessions = {}, {}, {}
    tc._gen_allgather = lambda vote: [vote, vote]
    tc._transfer_worker = object.__new__(TransferWorker)
    tc._transfer_worker._receiver = receiver
    tc._start_async_receive = Mock()
    tc._validate_bridge_req = Mock(return_value=True)
    first, second = [
        SimpleNamespace(
            py_request_id=rid,
            request_id=rid,
            py_disaggregated_params=DisaggregatedParams(ctx_info_endpoint=_ENDPOINT),
            set_kv_cache_transfer_start=Mock(),
        )
        for rid in (7, 8)
    ]
    dealer = Mock()
    dealer.receive.side_effect = TimeoutError()
    with (
        patch(f"{_TRANSFER_MODULE}.ZMQMessenger", return_value=dealer),
        patch(f"{_TRANSFER_MODULE}.time") as clock,
    ):
        clock.monotonic.return_value = 100.0
        tc.request_and_receive_async(first)
        tc.request_and_receive_async(second)
        assert tc._poll_rank_info_admissions([]) == ([], [])
        dealer.send.assert_called_once_with([MessageType.REQUEST_INSTANCE_INFO])
        assert tc.cancel_request(first)
        dealer.stop.assert_not_called()
        if last_waiter == "cancel":
            assert tc.cancel_request(second)
        elif last_waiter == "shutdown":
            tc._close_sessions_for_shutdown()
        else:
            clock.monotonic.return_value = 101.0
            assert tc._poll_rank_info_admissions([]) == ([], [8])
            assert second.state == LlmRequestState.DISAGG_TRANS_ERROR

    dealer.stop.assert_called_once_with()
    assert not tc._pending_rank_info_admissions
    assert not receiver._registrations
    assert not receiver._incompatible_peers
    tc._start_async_receive.assert_not_called()


def test_agent_recovery_invalidates_local_success_before_peer_vote() -> None:
    receiver = _make_receiver()
    receiver._incompatible_peers = {}
    receiver._rank_info_auth_key = _AUTH_KEY
    receiver._rank_info_timeout_s = 10.0
    receiver._sender_ep_instance_map[_ENDPOINT] = Mock()
    tc = object.__new__(KvCacheTransceiverV2)
    tc._init_receive_cancellation_state()
    tc._agent_recovery = True
    tc._transfer_worker = object.__new__(TransferWorker)
    tc._transfer_worker._receiver = receiver
    tc._start_async_receive = Mock()
    req = SimpleNamespace(py_disaggregated_params=DisaggregatedParams(ctx_info_endpoint=_ENDPOINT))
    tc._pending_rank_info_admissions = {7: (req, None)}
    remote = {}
    tc._gen_allgather = lambda local: [local, ([], remote)]
    assert tc._poll_rank_info_admissions([]) == ([], [])

    receiver._sender_ep_instance_map.clear()
    remote[7] = None
    dealer = Mock()
    dealer.receive.side_effect = [TimeoutError(), [MessageType.AUTHENTICATION_ERROR]]
    with patch(f"{_TRANSFER_MODULE}.ZMQMessenger", return_value=dealer):
        assert tc._poll_rank_info_admissions([]) == ([], [])
        assert tc._poll_rank_info_admissions([]) == ([], [7])
    tc._start_async_receive.assert_not_called()
    dealer.stop.assert_called_once_with()


@pytest.mark.parametrize("prior_start_failure", [False, True])
@pytest.mark.parametrize("session_first", [False, True])
def test_protected_cancel_joins_keyed_admission_and_retains_peer_access(
    prior_start_failure, session_first
):
    """Keyed TP progress votes cancellation without publishing or releasing its pages.

    One rank retains a local CUDA fence and the other a published destination.
    A healthy admission must still progress through the same collective sequence.
    """
    barrier = threading.Barrier(2, timeout=5)
    payloads = [None, None]
    histories = [[], []]
    transceivers, requests, healthy = [], [], []
    fence = Mock(query=Mock(return_value=False))
    owner = Mock(settle=Mock(return_value=True), close=Mock(return_value=True))
    session = Mock(
        _enforce_physical_ownership=True,
        status=SessionStatus.INIT,
        resources_drained=Mock(return_value=False),
        close=Mock(return_value=True),
    )

    def gather(rank, payload):
        histories[rank].append(type(payload))
        payloads[rank] = payload
        barrier.wait()
        result = list(payloads)
        barrier.wait()
        return result

    for rank in range(2):
        tc = object.__new__(KvCacheTransceiverV2)
        tc._init_receive_cancellation_state()
        tc._context_first_ownership = True
        tc._gen_need_sync = True
        tc._init_gen_idle_poll(True)
        tc._gen_allgather = lambda payload, rank=rank: gather(rank, payload)
        tc._recv_sessions, tc._recv_reqs = {}, {}
        tc._cancelled_receive_fences = {}
        tc._transfer_worker = Mock(create_receive_retirement=Mock(return_value=owner))
        tc._start_async_receive = Mock()
        req = SimpleNamespace(
            py_request_id=7,
            request_id=7,
            is_generation_only_request=True,
            py_disaggregated_params=DisaggregatedParams(
                disagg_request_id=7, schedule_style=DisaggScheduleStyle.CONTEXT_FIRST
            ),
            state=LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS,
            py_kv_receive_cancel_outcome=None,
        )
        next_req = SimpleNamespace(py_request_id=8, request_id=8)
        tc._pending_rank_info_admissions = {7: (req, None), 8: (next_req, None)}
        tc._rank_info_start_failures = {7: req} if prior_start_failure else {}
        if rank == 1:
            tc._recv_sessions[7] = session
        assert (
            tc.cancel_gen_logically(req, fence if rank == 0 else None)
            is ReceiveCancellation.PENDING
        )
        assert 7 not in tc._pending_rank_info_admissions
        assert histories[rank] == []
        transceivers.append(tc)
        requests.append(req)
        healthy.append(next_req)

    def poll_both():
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(tc.check_gen_transfer_status, 0) for tc in transceivers]
            return [future.result(timeout=10) for future in futures]

    with patch(
        "tensorrt_llm._torch.disaggregation.transceiver.disagg_diagnostics."
        "DISAGG_TRANSFER_DIAGNOSTICS_ENABLED",
        False,
    ):
        poll_both()
        assert histories == [[tuple, dict, list]] * 2
        for tc, req, next_req in zip(transceivers, requests, healthy):
            assert tc._cancelled_gen_receives[7].outcome is (
                ReceiveCancellation.FAILED if prior_start_failure else ReceiveCancellation.CANCELLED
            )
            assert tc._recv_reqs[7] is req
            assert req.py_kv_receive_cancel_outcome is None
            tc._start_async_receive.assert_called_once_with(next_req)
        session.close.assert_not_called()
        owner.close.assert_not_called()

        if session_first:
            session.resources_drained.return_value = True
        else:
            fence.query.return_value = True
        poll_both()
        for tc, req in zip(transceivers, requests):
            assert tc._recv_reqs[7] is req
            assert req.py_kv_receive_cancel_outcome is None
        session.close.assert_not_called()
        owner.close.assert_not_called()

        session.resources_drained.return_value = True
        fence.query.return_value = True
        poll_both()
        assert histories == [[tuple, dict, list, tuple, list, tuple, list]] * 2
        for tc, req, next_req in zip(transceivers, requests, healthy):
            assert req.py_kv_receive_cancel_outcome is (
                ReceiveCancellation.FAILED if prior_start_failure else ReceiveCancellation.CANCELLED
            )
            assert not tc._recv_reqs
            assert not tc._cancelled_gen_receives
            assert not tc._rank_info_start_failures
            assert tc.cancel_gen_logically(req) is req.py_kv_receive_cancel_outcome
            tc.request_and_receive_async(req)
            tc._start_async_receive.assert_called_once_with(next_req)
        session.close.assert_called_once()
        owner.close.assert_called_once()
        poll_both()
        assert histories == [[tuple, dict, list, tuple, list, tuple, list]] * 2


@pytest.mark.parametrize("entry_point", ["cancel_gen_logically", "cancel_request"])
def test_protected_cancel_preserves_rejected_rank_info_outcome(entry_point):
    """A queued abort cannot hide or double-count one rank's admission failure."""
    barrier = threading.Barrier(2, timeout=5)
    payloads = [None, None]
    transceivers, requests = [], []

    def gather(rank, payload):
        payloads[rank] = payload
        barrier.wait()
        result = list(payloads)
        barrier.wait()
        return result

    for rank in range(2):
        tc = object.__new__(KvCacheTransceiverV2)
        tc._init_receive_cancellation_state()
        tc._context_first_ownership = True
        tc._gen_need_sync = True
        tc._gen_allgather = lambda payload, rank=rank: gather(rank, payload)
        tc._init_gen_idle_poll(True)
        tc._recv_sessions, tc._recv_reqs = {}, {}
        tc._cancelled_receive_fences = {}
        req = SimpleNamespace(
            py_request_id=7,
            request_id=7,
            is_generation_only_request=True,
            is_context_only_request=False,
            py_disaggregated_params=DisaggregatedParams(
                disagg_request_id=7, schedule_style=DisaggScheduleStyle.CONTEXT_FIRST
            ),
            state=LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS,
            py_kv_receive_cancel_outcome=None,
            py_kv_transfer_timed_out=False,
        )
        tc._pending_rank_info_admissions = {
            7: (req, "peer authentication rejected" if rank == 1 else None)
        }
        tc._start_async_receive = Mock()
        assert getattr(tc, entry_point)(req) is (
            ReceiveCancellation.PENDING if entry_point == "cancel_gen_logically" else False
        )
        transceivers.append(tc)
        requests.append(req)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(tc._poll_rank_info_admissions, []) for tc in transceivers]
        assert [result.result(timeout=10) for result in futures] == [([], []), ([], [])]
    for tc, req in zip(transceivers, requests):
        assert req.state == LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS
        assert req.py_kv_receive_cancel_outcome is ReceiveCancellation.FAILED
        assert not tc._pending_rank_info_admissions
        assert not tc._recv_reqs
        assert tc.cancel_gen_logically(req) is ReceiveCancellation.FAILED
        coordinator = DisaggTransferCoordinator(
            transceiver=tc,
            transfer_manager=Mock(),
            kv_cache_manager=None,
            dist=SimpleNamespace(world_size=2),
            effects=Mock(),
            registry=SimpleNamespace(canceled_request_ids=lambda: [7]),
            enable_attention_dp=False,
            enable_transfer_metrics=True,
        )
        assert coordinator.request_cancellation(req)
        assert coordinator.request_cancellation(req)
        assert coordinator.transfer_outcomes == (0, 1, 0)
        tc._start_async_receive.assert_not_called()


@pytest.mark.parametrize("after_challenge", [False, True])
def test_rank_info_timeout_uses_one_deadline_and_closes_socket(after_challenge):
    receiver = _make_receiver()
    receiver._rank_info_timeout_s = 1.0
    receiver._rank_info_auth_key = _AUTH_KEY
    receiver._incompatible_peers = {}
    receiver._extract_info_endpoint = Mock(return_value=_ENDPOINT)
    messenger = Mock()
    messenger.receive.side_effect = (
        [[MessageType.AUTHENTICATION_CHALLENGE, b"n" * 32], TimeoutError()]
        if after_challenge
        else [TimeoutError()]
    )
    with (
        patch(f"{_TRANSFER_MODULE}.ZMQMessenger", return_value=messenger),
        patch(f"{_TRANSFER_MODULE}.time.monotonic", side_effect=[100.0, 100.0, 100.25]),
        patch(f"{_TRANSFER_MODULE}.RankInfo.from_bytes") as decode,
    ):
        with pytest.raises(RankInfoAuthenticationError, match="timed out"):
            receiver._get_sender_info(Mock())
        decode.assert_not_called()
    expected = [call(timeout_ms=1000)]
    if after_challenge:
        expected.append(call(timeout_ms=750))
    assert messenger.receive.call_args_list == expected
    messenger.stop.assert_called_once_with()
    assert not receiver._incompatible_peers


def test_messenger_receive_timeout_allows_subsequent_reply():
    with ZMQMessenger("ROUTER", "tcp://127.0.0.1:*") as server:
        with ZMQMessenger("DEALER", server.endpoint) as client:
            with pytest.raises(TimeoutError):
                client.receive(timeout_ms=10)
            client.send([b"request"])
            identity, request = server.receive(timeout_ms=1000)
            assert request == b"request"
            server.send([identity, b"reply"])
            assert client.receive(timeout_ms=1000) == [b"reply"]


@pytest.mark.parametrize("rejected_rank", [None, 0, 1])
@pytest.mark.parametrize("reason", ["server busy", "handshake timed out"])
def test_sync_rank_info_admission_rejects_all_ranks_before_publication(rejected_rank, reason):
    from tensorrt_llm._torch.disaggregation.base.transfer import WaitResult

    barrier = threading.Barrier(2, timeout=5)
    votes = [None, None]
    admitted = [False, False]
    transceivers, requests = [], []

    def gather(rank, error):
        votes[rank] = error
        admitted[rank] = True
        barrier.wait()
        return list(votes)

    for rank in range(2):
        tc = object.__new__(KvCacheTransceiverV2)
        tc._pending_rank_info_admissions = {}
        tc._gen_allgather = Mock(side_effect=lambda error, rank=rank: gather(rank, error))
        tc._transfer_worker = Mock()
        if rank == rejected_rank:
            tc._transfer_worker.prepare_rank_info.side_effect = RankInfoAuthenticationError(reason)
        tc._validate_bridge_req = Mock(return_value=True)
        tc._recv_sessions, tc._recv_reqs = {}, {}
        tc._create_cache_extent = Mock()
        fetches = Mock()
        fetches.session.wait_complete.return_value = WaitResult.COMPLETED
        tc._open_peer_source = Mock(return_value=fetches)
        tc._page_table = None
        tc._request_kv_bytes = Mock(return_value=8)
        tc._need_aux_transfer = Mock(return_value=False)
        tc._assert_disagg_history_declared = Mock()

        def publish(_extent, *, expected_write_bytes):
            assert all(admitted)
            assert rejected_rank is None

        fetches.fetch.side_effect = publish
        req = SimpleNamespace(
            py_request_id=7,
            request_id=7,
            py_disaggregated_params=None,
            state=LlmRequestState.DISAGG_GENERATION_INIT,
            set_kv_cache_size=Mock(),
            set_kv_cache_transfer_local_size=Mock(),
        )
        transceivers.append(tc)
        requests.append(req)

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [
            pool.submit(tc.request_and_receive_sync, req) for tc, req in zip(transceivers, requests)
        ]
        for future in futures:
            future.result(timeout=10)

    for tc, req in zip(transceivers, requests):
        tc._gen_allgather.assert_called_once()
        if rejected_rank is None:
            tc._open_peer_source.return_value.fetch.assert_called_once()
            tc._open_peer_source.return_value.session.close.assert_called_once()
            assert req.state == LlmRequestState.DISAGG_GENERATION_TRANS_COMPLETE
        else:
            tc._create_cache_extent.assert_not_called()
            tc._open_peer_source.assert_not_called()
            assert req.state == LlmRequestState.DISAGG_TRANS_ERROR
        assert not tc._recv_sessions
        assert not tc._recv_reqs


def test_one_rank_timeout_enrolls_unpublished_peer_without_starting_its_clock(monkeypatch):
    """Peer timeout closes publication while a local admission fence remains held."""
    from tensorrt_llm._torch.disaggregation.orchestration import coordinator as coordinator_module

    monkeypatch.setenv("TRTLLM_DISAGG_ENABLE_INFLIGHT_CANCEL", "0")
    monkeypatch.delenv("TRTLLM_DISABLE_KV_CACHE_TRANSFER_OVERLAP", raising=False)
    monkeypatch.delenv("TRTLLM_DISAGG_BENCHMARK_GEN_ONLY", raising=False)
    now = [0.0]
    monkeypatch.setattr(coordinator_module.time, "monotonic", lambda: now[0])
    barrier = threading.Barrier(2, timeout=5)
    payloads, histories = [None, None], [[], []]
    coordinators, transceivers, requests, healthy_requests = [], [], [], []
    fence = Mock(query=Mock(return_value=False))
    owner = Mock(settle=Mock(return_value=True), close=Mock(return_value=True))

    def gather(rank, payload):
        histories[rank].append(type(payload))
        payloads[rank] = payload
        barrier.wait()
        result = list(payloads)
        barrier.wait()
        return result

    for rank in range(2):
        tc = object.__new__(KvCacheTransceiverV2)
        tc._init_receive_cancellation_state()
        tc._context_first_ownership = True
        tc._gen_need_sync = True
        tc._init_gen_idle_poll(True)
        tc._gen_allgather = lambda payload, rank=rank: gather(rank, payload)
        tc._recv_sessions, tc._recv_reqs = {}, {}
        tc._cancelled_receive_fences = {}
        tc._transfer_worker = Mock(create_receive_retirement=Mock(return_value=owner))
        tc._start_async_receive = Mock()
        tc.kv_transfer_timeout_ms = 1000
        tc._ever_had_recv_session = False
        req = SimpleNamespace(
            py_request_id=7,
            request_id=7,
            is_generation_only_request=True,
            is_context_only_request=False,
            is_child=False,
            parent_request_id=None,
            py_disaggregated_params=DisaggregatedParams(
                disagg_request_id=700, schedule_style=DisaggScheduleStyle.CONTEXT_FIRST
            ),
            state=LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS,
            is_disagg_generation_transmission_in_progress=True,
            py_kv_receive_cancel_outcome=None,
            py_kv_transfer_timed_out=False,
            py_kv_transfer_start_time=0.0 if rank == 0 else None,
        )
        tc._pending_rank_info_admissions = {700: (req, None)} if rank == 0 else {}
        healthy = SimpleNamespace(**vars(req))
        healthy.py_request_id = healthy.request_id = 8
        healthy.py_disaggregated_params = DisaggregatedParams(
            disagg_request_id=800, schedule_style=DisaggScheduleStyle.CONTEXT_FIRST
        )
        healthy.state = LlmRequestState.GENERATION_IN_PROGRESS
        healthy.is_disagg_generation_transmission_in_progress = False
        healthy.py_kv_transfer_start_time = None
        active_requests = [req, healthy]
        registry = SimpleNamespace(
            active_requests=lambda active=active_requests: active,
            canceled_request_ids=lambda: [],
        )
        coordinator = DisaggTransferCoordinator(
            transceiver=tc,
            transfer_manager=Mock(),
            kv_cache_manager=None,
            dist=SimpleNamespace(world_size=2, tp_size=2, pp_size=1, cp_size=1),
            effects=Mock(),
            registry=registry,
            enable_attention_dp=False,
            defer_unready_gen_receives=True,
            enable_transfer_metrics=True,
        )
        if rank == 1:
            coordinator._unpublished_gen_receives[7] = (req, fence)
            coordinator._report_deferred_gen_receives()
        transceivers.append(tc)
        coordinators.append(coordinator)
        requests.append(req)
        healthy_requests.append(healthy)

    def poll_both() -> None:
        """Poll both ranks without hiding a peer exception behind a broken barrier."""
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(coordinator.poll_gen_transfers) for coordinator in coordinators]
            errors = [future.exception(timeout=10) for future in futures]
            for error in errors:
                if error is not None and not isinstance(error, threading.BrokenBarrierError):
                    raise error
            for future in futures:
                future.result(timeout=10)

    with patch(
        "tensorrt_llm._torch.disaggregation.transceiver.disagg_diagnostics.DISAGG_TRANSFER_DIAGNOSTICS_ENABLED",
        False,
    ):
        now[0] = 2.0
        coordinators[0]._retire_legacy_timed_out_gen_transfers()
        assert requests[0].py_kv_transfer_timed_out
        assert not requests[1].py_kv_transfer_timed_out
        assert not transceivers[0]._pending_rank_info_admissions
        poll_both()  # Peer learns intent and hands off its still-unready fence.
        assert not coordinators[1]._unpublished_gen_receives
        assert 700 in transceivers[1]._cancelled_gen_receives
        poll_both()  # Every actual owner now supplies the first complete vote.
        for tc, coordinator, req in zip(transceivers, coordinators, requests):
            assert tc._cancelled_gen_receives[700].outcome is ReceiveCancellation.FAILED
            assert tc._recv_reqs[700] is req
            assert req.py_kv_receive_cancel_outcome is None
            tc._start_async_receive.assert_not_called()
            coordinator._effects.fail_requests.assert_not_called()
        assert requests[1].py_kv_transfer_start_time is None
        assert not requests[1].py_kv_transfer_timed_out
        owner.close.assert_not_called()
        fence.query.return_value = True
        poll_both()
        for tc, coordinator, req, healthy in zip(
            transceivers, coordinators, requests, healthy_requests
        ):
            assert req.py_kv_receive_cancel_outcome is ReceiveCancellation.FAILED
            assert req.state == LlmRequestState.DISAGG_TRANS_ERROR
            coordinator._effects.fail_requests.assert_called_once_with(
                "Error in kv cache transfer for generation requests", [req], charge_budget=False
            )
            assert coordinator.transfer_outcomes == (0, 0, 1)
            assert healthy in coordinator._registry.active_requests()
            assert healthy.state == LlmRequestState.GENERATION_IN_PROGRESS
            assert not healthy.py_kv_transfer_timed_out
            assert healthy.py_kv_receive_cancel_outcome is None
            assert not tc._recv_reqs
            tc._start_async_receive.assert_not_called()
        assert requests[1].py_kv_transfer_start_time is None
        owner.close.assert_called_once_with()
        assert histories[0] == histories[1]

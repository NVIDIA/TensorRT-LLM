# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import select
import socket
import threading
import time
import unittest
from collections import Counter
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from unittest.mock import Mock, call

import pytest
import zmq
from parameterized import parameterized
from zmq.utils import monitor

from tensorrt_llm._torch.disaggregation.native import messenger as messenger_module
from tensorrt_llm._torch.disaggregation.native.messenger import (
    ConnectionAuthenticationError,
    CurveAuth,
    ZMQMessenger,
    decode_message,
    receive_ready_replies,
)

pytestmark = pytest.mark.cpu_only


TEST_CASES = [
    {
        "name": "valid_message",
        "message": [b"hello", b"world"],
        "encoding": "utf-8",
        "err_mode": "strict",
        "expected": ("hello", "world"),
        "raises": None,
    },
    {
        "name": "invalid_input",
        "message": ["hello", b"world"],
        "encoding": "utf-8",
        "err_mode": "strict",
        "expected": None,
        "raises": ValueError,
    },
    {
        "name": "decoding_error",
        "message": [b"\xff"],
        "encoding": "utf-8",
        "err_mode": "strict",
        "expected": None,
        "raises": UnicodeDecodeError,
    },
    {
        "name": "decoding_with_ignore",
        "message": [b"\xff"],
        "encoding": "utf-8",
        "err_mode": "ignore",
        "expected": ("",),
        "raises": None,
    },
]


class TestDecodeMessage(unittest.TestCase):
    @parameterized.expand([(case["name"], case) for case in TEST_CASES])
    def test_decode_message(self, name, case):
        message = case["message"]
        encoding = case["encoding"]
        err_mode = case["err_mode"]
        expected = case["expected"]
        raises = case["raises"]

        if raises:
            with self.assertRaises(raises):
                decode_message(message, encoding=encoding, err_mode=err_mode)
        else:
            decoded = decode_message(message, encoding=encoding, err_mode=err_mode)
            self.assertEqual(decoded, expected)


@pytest.fixture
def dynamic_endpoint():
    """Fixture to dynamically generate an available endpoint with a free port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))  # Bind to an available port provided by the OS
        port = s.getsockname()[1]
        return f"tcp://127.0.0.1:{port}"


@pytest.fixture
def create_messenger_pair(dynamic_endpoint):
    with ExitStack() as resources:

        def _create_messenger_pair(mode1, mode2):
            messenger1 = resources.enter_context(
                ZMQMessenger(
                    mode1,
                    endpoint=dynamic_endpoint if mode1 in ["ROUTER", "REP"] else None,
                    auth=None,
                )
            )
            messenger2 = resources.enter_context(
                ZMQMessenger(
                    mode2,
                    endpoint=dynamic_endpoint if mode2 in ["DEALER", "REQ"] else None,
                    auth=None,
                )
            )
            return messenger1, messenger2

        yield _create_messenger_pair


def test_router_dealer(create_messenger_pair):
    """Test ROUTER and DEALER communication."""
    router, dealer = create_messenger_pair("ROUTER", "DEALER")

    received_messages = []
    received = threading.Event()

    def on_message(messages):
        received_messages.extend(messages)
        received.set()

    router.start_listener(on_message)

    dealer.send([b"Hello, ROUTER!"])

    assert received.wait(2)
    assert len(received_messages) > 0
    assert b"Hello, ROUTER!" in received_messages

    router.stop()
    dealer.stop()


def test_req_rep(create_messenger_pair):
    """Test REQ and REP communication."""
    rep, req = create_messenger_pair("REP", "REQ")

    def on_message(messages):
        rep.send(messages)

    rep.start_listener(on_message)

    req.send([b"Hello, REP!"])
    response = req.receive(timeout_ms=2000)
    assert response == [b"Hello, REP!"]

    req.stop()
    rep.stop()


@pytest.mark.timeout(5)
def test_receive_ready_replies_skips_silent_rank_and_uses_remaining_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with (
        ZMQMessenger("ROUTER", "tcp://127.0.0.1:*", auth=None) as replying_rank,
        ZMQMessenger("ROUTER", "tcp://127.0.0.1:*", auth=None) as silent_rank,
        ZMQMessenger("DEALER", replying_rank.endpoint, auth=None) as ready_dealer,
        ZMQMessenger("DEALER", silent_rank.endpoint, auth=None) as waiting_dealer,
    ):
        ready_dealer.send([b"register"])
        routing_id, _ = replying_rank.receive(timeout_ms=1000)
        replying_rank.send([b"ack"], recipient=routing_id)

        poller = Mock(wraps=zmq.Poller())
        monkeypatch.setattr(messenger_module.zmq, "Poller", Mock(return_value=poller))
        clock = Mock(monotonic=Mock(side_effect=[100.0, 100.875]))
        monkeypatch.setattr(messenger_module, "time", clock)

        replies = receive_ready_replies([waiting_dealer, ready_dealer], deadline=101.0)
        assert next(replies) == (replying_rank.endpoint, [b"ack"])
        with pytest.raises(TimeoutError) as exc:
            next(replies)

        assert str(exc.value) == f"No reply from {silent_rank.endpoint}"
        assert poller.poll.call_args_list == [call(1000), call(125)]


@pytest.mark.timeout(5)
def test_registration_reports_bad_key_and_drains_healthy_rank() -> None:
    auth = CurveAuth(b"k" * 32)
    with (
        ZMQMessenger("ROUTER", "tcp://127.0.0.1:*", auth=auth) as good,
        ZMQMessenger("ROUTER", "tcp://127.0.0.1:*", auth=CurveAuth(b"x" * 32)) as bad,
        ZMQMessenger("DEALER", good.endpoint, auth=auth, monitor_auth_failures=True) as first,
        ZMQMessenger("DEALER", bad.endpoint, auth=auth, monitor_auth_failures=True) as second,
    ):
        first.send([b"register"])
        second.send([b"register"])
        route, _ = good.receive(timeout_ms=1000)
        good.send([b"ack"], recipient=route)
        replies = dict(
            result
            for result in receive_ready_replies([first, second], deadline=time.monotonic() + 2)
            if result is not None
        )
        assert replies[good.endpoint] == [b"ack"]
        assert isinstance(replies[bad.endpoint], ConnectionAuthenticationError)


def test_zmq_messenger_context_manager(dynamic_endpoint):
    with ZMQMessenger("ROUTER", endpoint=dynamic_endpoint, auth=None) as messenger:
        assert messenger.endpoint == dynamic_endpoint
    assert messenger._closed is True


def test_zmq_messenger_invalid_mode():
    with pytest.raises(ValueError, match="Invalid mode"):
        ZMQMessenger("INVALID_MODE", auth=None)


def test_zmq_messenger_double_start_listener(dynamic_endpoint):
    messenger = ZMQMessenger("ROUTER", endpoint=dynamic_endpoint, auth=None)
    messenger.start_listener(lambda msgs: None)
    with pytest.raises(RuntimeError, match="Listener already running"):
        messenger.start_listener(lambda msgs: None)
    messenger.stop()


_KEY = b"0123456789abcdef0123456789abcdef"
_OTHER_KEY = b"fedcba9876543210fedcba9876543210"
_MessengerPair = tuple[ZMQMessenger, ZMQMessenger]


@pytest.fixture
def curve_pair() -> Iterator[_MessengerPair]:
    with ZMQMessenger("ROUTER", "tcp://127.0.0.1:*", auth=CurveAuth(_KEY)) as router:
        with ZMQMessenger("DEALER", router.endpoint, auth=CurveAuth(_KEY)) as dealer:
            yield router, dealer


def test_curve_keys_are_deterministic_and_separate_roles() -> None:
    auth, same, other = CurveAuth(_KEY), CurveAuth(_KEY), CurveAuth(_OTHER_KEY)
    assert auth.client_public_key == same.client_public_key
    assert auth.server_public_key == same.server_public_key
    assert auth.client_public_key != auth.server_public_key
    assert auth.client_public_key != other.client_public_key
    assert auth.server_public_key != other.server_public_key
    assert auth.callback(auth.ZAP_DOMAIN, same.client_public_key)
    assert not auth.callback(auth.ZAP_DOMAIN, other.client_public_key)
    assert not auth.callback("other-domain", same.client_public_key)
    assert _KEY.decode() not in repr(auth)
    assert auth.client_secret_key.decode() not in repr(auth)
    assert auth.server_secret_key.decode() not in repr(auth)


@pytest.mark.parametrize("key", [b"", b"k" * 15, "not-bytes"])
def test_curve_rejects_invalid_key(key) -> None:
    with pytest.raises(ValueError, match="at least 16 bytes"):
        CurveAuth(key)


def test_curve_requires_libzmq_support(monkeypatch) -> None:
    monkeypatch.setattr(zmq, "has", lambda capability: False)
    with pytest.raises(RuntimeError, match="CURVE support"):
        CurveAuth(_KEY)


def test_curve_router_dealer_round_trip(curve_pair: _MessengerPair) -> None:
    router, dealer = curve_pair
    payload = [b"REQUEST_DATA", b"request-id", b"payload"]
    dealer.send(payload)
    identity, *received = router.receive(timeout_ms=2000)
    assert received == payload
    router.send([b"KV_AGENT_RESULT", b"success"], recipient=identity)
    assert dealer.receive(timeout_ms=2000) == [b"KV_AGENT_RESULT", b"success"]


@pytest.mark.parametrize("client_key,server_key", [(_OTHER_KEY, _KEY), (None, _KEY), (_KEY, None)])
def test_curve_rejects_mismatched_credentials(client_key, server_key) -> None:
    client_auth = CurveAuth(client_key) if client_key else None
    server_auth = CurveAuth(server_key) if server_key else None
    with ZMQMessenger("ROUTER", "tcp://127.0.0.1:*", auth=server_auth) as router:
        with ZMQMessenger(
            "DEALER", router.endpoint, auth=client_auth, monitor_auth_failures=True
        ) as dealer:
            dealer.send([b"REQUEST_DATA"])
            with pytest.raises(ConnectionAuthenticationError, match="internal_request_auth_key"):
                dealer.receive(timeout_ms=2000)
            with pytest.raises(TimeoutError):
                router.receive(timeout_ms=50)


def test_zap_rejects_unknown_client_that_knows_server_public_key(curve_pair) -> None:
    router, good = curve_pair
    correct, wrong = CurveAuth(_KEY), CurveAuth(_OTHER_KEY)
    with zmq.Context() as context:
        with context.socket(zmq.DEALER) as untrusted:
            untrusted.linger = 0
            untrusted.curve_serverkey = correct.server_public_key
            untrusted.curve_publickey = wrong.client_public_key
            untrusted.curve_secretkey = wrong.client_secret_key
            with untrusted.get_monitor_socket(events=zmq.EVENT_HANDSHAKE_FAILED_AUTH) as events:
                untrusted.connect(router.endpoint)
                untrusted.send_multipart([b"UNAUTHORIZED"])
                assert events.poll(2000)
                assert (
                    monitor.recv_monitor_message(events)["event"] == zmq.EVENT_HANDSHAKE_FAILED_AUTH
                )
    good.send([b"AUTHORIZED"])
    assert router.receive(timeout_ms=2000)[1:] == [b"AUTHORIZED"]
    with pytest.raises(TimeoutError):
        router.receive(timeout_ms=50)


def test_curve_listener_survives_rejected_connection(curve_pair) -> None:
    router, good = curve_pair
    received = threading.Event()
    messages = []

    def on_message(frames):
        messages.append(frames[1:])
        received.set()

    with router:
        router.start_listener(on_message)
        with ZMQMessenger(
            "DEALER", router.endpoint, auth=None, monitor_auth_failures=True
        ) as plain:
            plain.send([b"UNAUTHORIZED"])
            with pytest.raises(ConnectionAuthenticationError):
                plain.receive(timeout_ms=2000)
        good.send([b"AUTHORIZED"])
        assert received.wait(2)
        assert messages == [[b"AUTHORIZED"]]
        assert router.auth_failures >= 1


@contextmanager
def _curve_tcp_proxy(
    endpoint: str, expected_frames: int, *, reset_handshakes: int = 0
) -> Iterator[tuple[str, threading.Event]]:
    """Keep old inbound traffic readable and observe ZMTP frames before reconnecting."""
    forwarded = threading.Event()
    stop = threading.Event()
    errors = []
    host, port = endpoint.removeprefix("tcp://").rsplit(":", 1)
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()

        def relay() -> None:
            peers: dict[socket.socket, socket.socket] = {}
            # Each client wire starts with a 64-byte ZMTP greeting, followed
            # by frames with a 1-byte flag and a 1- or 8-byte payload length.
            client_buffers = {}
            greetings = set()
            frame_count = 0
            remaining_resets = reset_handshakes
            with ExitStack() as connections:
                try:
                    while not stop.is_set():
                        readable, _, _ = select.select([listener, *peers], [], [], 0.05)
                        for source in readable:
                            if source is listener:
                                client, _ = listener.accept()
                                if remaining_resets:
                                    with client:
                                        client.settimeout(2)
                                        # Count only connections that started ZMTP negotiation.
                                        if client.recv(1):
                                            remaining_resets -= 1
                                    continue
                                connections.enter_context(client)
                                upstream = connections.enter_context(
                                    socket.create_connection((host, int(port)), timeout=2)
                                )
                                client.settimeout(2)
                                peers[client], peers[upstream] = upstream, client
                                client_buffers[client] = bytearray()
                                continue
                            data = source.recv(65536)
                            if not data:
                                # Preserve the server side of the old connection
                                # while the new connection delivers messages.
                                del peers[source]
                                continue
                            peers[source].sendall(data)
                            if source not in client_buffers:
                                continue
                            buffer = client_buffers[source]
                            buffer.extend(data)
                            if source not in greetings:
                                if len(buffer) < 64:
                                    continue
                                del buffer[:64]
                                greetings.add(source)
                            while len(buffer) >= 2:
                                header_size = 9 if buffer[0] & 2 else 2
                                if len(buffer) < header_size:
                                    break
                                size = int.from_bytes(buffer[1:header_size], "big")
                                if len(buffer) < header_size + size:
                                    break
                                if buffer[header_size : header_size + 8] == b"\x07MESSAGE":
                                    frame_count += 1
                                    if frame_count >= expected_frames:
                                        forwarded.set()
                                del buffer[: header_size + size]
                except OSError as error:
                    errors.append(error)
                    forwarded.set()

        thread = threading.Thread(target=relay)
        thread.start()
        try:
            yield f"tcp://127.0.0.1:{listener.getsockname()[1]}", forwarded
        finally:
            stop.set()
            thread.join(5)
            assert not thread.is_alive()
            assert not errors


def test_send_only_curve_connection_recovers_after_handshake_failures() -> None:
    payload = [b"REQUEST_DATA", b"recover-after-handshake-resets"]
    with ZMQMessenger("ROUTER", "tcp://127.0.0.1:*", auth=CurveAuth(_KEY)) as router:
        # Exceed both default 1000-message monitor pipe queues without reading
        # replies or monitor events from the send-only connection.
        with _curve_tcp_proxy(
            router.endpoint, expected_frames=len(payload), reset_handshakes=2500
        ) as (endpoint, forwarded):
            with ZMQMessenger("DEALER", endpoint, auth=CurveAuth(_KEY)) as dealer:
                dealer._socket.disconnect(endpoint)
                dealer._socket.reconnect_ivl = 1
                dealer._socket.connect(endpoint)
                dealer.send(payload)
                assert forwarded.wait(20), (
                    "Control connection did not recover after handshake resets"
                )
                assert router.receive(timeout_ms=2000)[1:] == payload


def test_curve_messages_unread_at_reconnect_are_all_delivered() -> None:
    count = 3000
    with ZMQMessenger("ROUTER", "tcp://127.0.0.1:*", auth=CurveAuth(_KEY)) as router:
        with _curve_tcp_proxy(router.endpoint, expected_frames=2 * count) as (endpoint, forwarded):
            with ZMQMessenger("DEALER", endpoint, auth=CurveAuth(_KEY)) as dealer:
                for i in range(count):
                    dealer.send([b"T", str(i).encode()])
                # Observe the entire first batch on the wire without consuming
                # any application messages at the ROUTER.
                assert forwarded.wait(5)
                dealer._socket.disconnect(endpoint)
                dealer._socket.connect(endpoint)
                for i in range(count, 2 * count):
                    dealer.send([b"T", str(i).encode()])
                received = Counter(router.receive(timeout_ms=2000)[2] for _ in range(2 * count))
                assert received == Counter(str(i).encode() for i in range(2 * count))


def test_curve_cleanup_on_failed_construction(monkeypatch) -> None:
    auth = CurveAuth(_KEY)
    threads_before = set(threading.enumerate())
    original_context = zmq.Context
    contexts = []

    def make_context():
        context = original_context()
        contexts.append(context)
        return context

    monkeypatch.setattr(zmq, "Context", make_context)
    with pytest.raises(zmq.ZMQError):
        ZMQMessenger("ROUTER", "invalid-endpoint", auth=auth)
    assert contexts[0].closed
    assert set(threading.enumerate()) == threads_before


def test_curve_cleanup_after_normal_stop() -> None:
    threads_before = set(threading.enumerate())
    with ZMQMessenger("ROUTER", "tcp://127.0.0.1:*", auth=CurveAuth(_KEY)) as router:
        router.start_listener(lambda frames: None)
    router.stop()
    assert router._context.closed
    assert set(threading.enumerate()) == threads_before

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import socket
import time
import unittest
from unittest.mock import Mock, call

import pytest
import zmq
from parameterized import parameterized

from tensorrt_llm._torch.disaggregation.native import messenger as messenger_module
from tensorrt_llm._torch.disaggregation.native.messenger import (
    ZMQMessenger,
    decode_message,
    receive_ready_replies,
)
from tensorrt_llm._torch.disaggregation.native.utils import get_local_ip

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
        s.bind(("", 0))  # Bind to an available port provided by the OS
        port = s.getsockname()[1]
        return f"tcp://{get_local_ip()}:{port}"


@pytest.fixture
def create_messenger_pair(dynamic_endpoint):
    def _create_messenger_pair(mode1, mode2):
        messenger1 = ZMQMessenger(
            mode1, endpoint=dynamic_endpoint if mode1 in ["ROUTER", "REP"] else None
        )
        messenger2 = ZMQMessenger(
            mode2, endpoint=dynamic_endpoint if mode2 in ["DEALER", "REQ"] else None
        )
        return messenger1, messenger2

    yield _create_messenger_pair


def test_router_dealer(create_messenger_pair):
    """Test ROUTER and DEALER communication."""
    router, dealer = create_messenger_pair("ROUTER", "DEALER")

    received_messages = []

    def on_message(messages):
        received_messages.extend(messages)

    router.start_listener(on_message)

    dealer.send([b"Hello, ROUTER!"])

    time.sleep(0.1)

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
    response = req.receive()
    assert response == [b"Hello, REP!"]

    req.stop()
    rep.stop()


@pytest.mark.timeout(5)
def test_receive_ready_replies_skips_silent_rank_and_uses_remaining_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with (
        ZMQMessenger("ROUTER", "tcp://127.0.0.1:*") as replying_rank,
        ZMQMessenger("ROUTER", "tcp://127.0.0.1:*") as silent_rank,
        ZMQMessenger("DEALER", replying_rank.endpoint) as ready_dealer,
        ZMQMessenger("DEALER", silent_rank.endpoint) as waiting_dealer,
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


def test_zmq_messenger_context_manager(dynamic_endpoint):
    with ZMQMessenger("ROUTER", endpoint=dynamic_endpoint) as messenger:
        assert messenger.endpoint == dynamic_endpoint
    assert messenger._closed is True


def test_zmq_messenger_invalid_mode():
    with pytest.raises(ValueError, match="Invalid mode"):
        ZMQMessenger("INVALID_MODE")


def test_zmq_messenger_double_start_listener(dynamic_endpoint):
    messenger = ZMQMessenger("ROUTER", endpoint=dynamic_endpoint)
    messenger.start_listener(lambda msgs: None)
    with pytest.raises(RuntimeError, match="Listener already running"):
        messenger.start_listener(lambda msgs: None)
    messenger.stop()


if __name__ == "__main__":
    unittest.main()

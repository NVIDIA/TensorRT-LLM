# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CURVE authentication wired through the native transfer layer."""

import threading
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Optional
from unittest.mock import Mock, patch

import pytest

from tensorrt_llm._torch.disaggregation.native.messenger import CurveAuth
from tensorrt_llm._torch.disaggregation.native.rank_info import NATIVE_TRANSFER_PROTOCOL_VERSION
from tensorrt_llm._torch.disaggregation.native.transfer import (
    RankInfoAuthenticationError,
    RankInfoServer,
    Receiver,
    _make_native_curve_auth,
    _make_rank_info_auth_key,
)

pytestmark = pytest.mark.cpu_only

_MASTER_KEY = b"m" * 32
_OTHER_MASTER_KEY = b"o" * 32
_TRANSFER_MODULE = "tensorrt_llm._torch.disaggregation.native.transfer"
_RECEIVER_ENDPOINT = "tcp://127.0.0.1:40100"


def test_derived_keys_are_distinct_per_use() -> None:
    rank_info_key = _make_rank_info_auth_key(_MASTER_KEY)
    assert rank_info_key != _MASTER_KEY
    assert rank_info_key != _make_rank_info_auth_key(_OTHER_MASTER_KEY)
    auth = _make_native_curve_auth(_MASTER_KEY)
    for key in (rank_info_key, _MASTER_KEY):
        other = CurveAuth(key)
        assert auth.client_public_key != other.client_public_key
        assert auth.server_public_key != other.server_public_key


def test_curve_auth_only_when_key_configured() -> None:
    assert _make_native_curve_auth(None) is None
    assert isinstance(_make_native_curve_auth(_MASTER_KEY), CurveAuth)


def _make_receiver(master_key: Optional[bytes]) -> Receiver:
    receiver = Receiver.__new__(Receiver)
    receiver._sessions_lock = threading.Lock()
    receiver._shutdown = True
    receiver._rank_info_timeout_s = 2.0
    receiver._rank_info_auth_key = _make_rank_info_auth_key(master_key)
    receiver._curve_auth = _make_native_curve_auth(master_key)
    receiver._messenger = Mock(endpoint=_RECEIVER_ENDPOINT)
    receiver._incompatible_peers = {}
    receiver._sender_ep_instance_map = {}
    receiver._should_register_peer = Mock(return_value=True)
    receiver._registrar = Mock()
    return receiver


@contextmanager
def _rank_info_server(master_key: Optional[bytes]) -> Iterator[RankInfoServer]:
    # Shut down inside the test body: thread-leak checks run before fixture teardown.
    rank_info = Mock(to_bytes=Mock(return_value=b"rank-info"))
    with patch(f"{_TRANSFER_MODULE}.get_local_ip", return_value="127.0.0.1"):
        server = RankInfoServer(
            rank_info,
            rank_info_auth_key=_make_rank_info_auth_key(master_key),
            curve_auth=_make_native_curve_auth(master_key),
        )
    try:
        yield server
    finally:
        server.shutdown()


def _fetch(receiver: Receiver, server: RankInfoServer) -> None:
    receiver._extract_info_endpoint = Mock(return_value=server.endpoint)
    sender_info = Mock(sender_endpoints=[], protocol_version=NATIVE_TRANSFER_PROTOCOL_VERSION)
    with (
        patch(f"{_TRANSFER_MODULE}.RankInfo.from_bytes", return_value=sender_info) as decode,
        patch(f"{_TRANSFER_MODULE}.MambaPolicy.validate_peer_compatible"),
        patch(f"{_TRANSFER_MODULE}.AttentionPolicy.validate_peer_compatible"),
    ):
        assert receiver._get_sender_info(Mock()) is sender_info
    decode.assert_called_once_with(b"rank-info")


@pytest.mark.parametrize("master_key", [None, _MASTER_KEY])
def test_rank_info_exchange_over_real_sockets(master_key: Optional[bytes]) -> None:
    with _rank_info_server(master_key) as server:
        _fetch(_make_receiver(master_key), server)


@pytest.mark.parametrize(
    "receiver_key,server_key",
    [(_OTHER_MASTER_KEY, _MASTER_KEY), (None, _MASTER_KEY), (_MASTER_KEY, None)],
    ids=["wrong_key", "receiver_plain", "server_plain"],
)
def test_rank_info_exchange_rejects_key_mismatch(receiver_key, server_key) -> None:
    receiver = _make_receiver(receiver_key)
    with _rank_info_server(server_key) as server:
        receiver._extract_info_endpoint = Mock(return_value=server.endpoint)
        with pytest.raises(RankInfoAuthenticationError, match="internal_request_auth_key"):
            receiver._get_sender_info(Mock())
        # An invalid connection must not prevent subsequent valid registration.
        _fetch(_make_receiver(server_key), server)
    assert not receiver._incompatible_peers

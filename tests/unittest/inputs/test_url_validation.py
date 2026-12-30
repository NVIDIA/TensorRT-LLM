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
"""Unit tests for SSRF-prevention URL validation helpers in inputs/media_io.py.

Tests cover _validate_url(), _safe_request_get(), and _safe_aiohttp_get()
without making real network connections.
"""

import asyncio
import gc
import ipaddress
import socket
import ssl
import subprocess
import threading
import weakref
from unittest.mock import AsyncMock, MagicMock, patch

import aiohttp
import pytest

from tensorrt_llm.inputs import media_io as media_io_module
from tensorrt_llm.inputs.media_io import (
    _MAX_REDIRECTS,
    MediaFetchError,
    _safe_aiohttp_get,
    _safe_request_get,
    _validate_url,
    _ValidatingResolver,
)

pytestmark = pytest.mark.cpu_only


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _dns(ip: str):
    """Return a minimal getaddrinfo result that resolves to *ip*."""
    return [(socket.AF_INET, socket.SOCK_STREAM, 0, "", (ip, 0))]


PUBLIC_DNS = _dns("93.184.216.34")  # example.com


def _requests_response(status_code=200, headers=None, chunks=(b"body",)):
    resp = MagicMock()
    resp.status_code = status_code
    resp.headers = headers or {}
    resp.iter_content.side_effect = lambda chunk_size: iter(chunks)
    return resp


def _clear_proxy_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "NO_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
        "no_proxy",
    ):
        monkeypatch.delenv(var, raising=False)


def _generate_self_signed_cert(tmp_path, hostname: str):
    cert_path = tmp_path / "cert.pem"
    key_path = tmp_path / "key.pem"
    subprocess.run(
        [
            "openssl",
            "req",
            "-x509",
            "-newkey",
            "rsa:2048",
            "-keyout",
            str(key_path),
            "-out",
            str(cert_path),
            "-days",
            "1",
            "-nodes",
            "-subj",
            f"/CN={hostname}",
            "-addext",
            f"subjectAltName=DNS:{hostname}",
        ],
        check=True,
        capture_output=True,
        timeout=30,
    )
    return cert_path, key_path


def _make_dns_resolver(host_answers: dict[str, list[list[str] | Exception]]):
    """Return a getaddrinfo side_effect serving scripted answers per host."""
    indices = {host: 0 for host in host_answers}
    real_getaddrinfo = socket.getaddrinfo

    def _resolve(host, port=0, family=0, sock_type=0, proto=0, flags=0):
        host_str = str(host)
        if host_str not in host_answers:
            return real_getaddrinfo(host, port, family, sock_type, proto, flags)
        resolved_port = port if isinstance(port, int) else 0
        answers = host_answers[host_str]
        idx = min(indices[host_str], len(answers) - 1)
        indices[host_str] += 1
        entry = answers[idx]
        if isinstance(entry, Exception):
            raise entry

        results = []
        for ip in entry:
            ip_obj = ipaddress.ip_address(ip)
            if ip_obj.version == 6:
                results.append(
                    (
                        socket.AF_INET6,
                        socket.SOCK_STREAM,
                        socket.IPPROTO_TCP,
                        "",
                        (ip, resolved_port, 0, 0),
                    )
                )
            else:
                results.append(
                    (
                        socket.AF_INET,
                        socket.SOCK_STREAM,
                        socket.IPPROTO_TCP,
                        "",
                        (ip, resolved_port),
                    )
                )
        return results

    return _resolve


class _SocketPairRouter:
    """Deterministic socket fixture that records full sockaddrs and joins peer threads."""

    def __init__(self, handlers: dict[tuple[object, ...], object]) -> None:
        self._handlers = handlers
        self.attempted: list[tuple[object, ...]] = []
        self.opened_sockets: list[socket.socket] = []
        self._threads: list[threading.Thread] = []
        self._errors: list[BaseException] = []
        self._real_socket = socket.socket

    def __enter__(self):
        self._patch = patch("socket.socket", side_effect=self._create_socket)
        self._patch.__enter__()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self._patch.__exit__(exc_type, exc_val, exc_tb)
        for thread in self._threads:
            thread.join(timeout=5)
            assert not thread.is_alive()
        if exc_type is None:
            assert not self._errors, self._errors

    def _create_socket(self, af=socket.AF_INET, sock_type=socket.SOCK_STREAM, proto=0, fileno=None):
        if fileno is not None:
            return self._real_socket(af, sock_type, proto, fileno)
        try:
            real = self._real_socket(af, sock_type, proto)
        except OSError:
            if af != socket.AF_INET6:
                raise
            real = self._real_socket(socket.AF_INET, sock_type, proto)
        self.opened_sockets.append(real)
        router = self

        class _RoutedSocket:
            def __init__(self) -> None:
                self._sock = real

            def connect(self, address):
                dest = tuple(address)
                router.attempted.append(dest)
                handler = router._handlers.get(dest)
                if handler is None:
                    raise ConnectionRefusedError(f"Unregistered destination {dest}")
                if isinstance(handler, Exception):
                    raise type(handler)(*handler.args)
                self._sock.close()
                client_sock, peer_sock = socket.socketpair()

                def _run_peer() -> None:
                    try:
                        peer_sock.settimeout(5)
                        handler(peer_sock)
                    except Exception as exc:
                        router._errors.append(exc)
                    finally:
                        peer_sock.close()

                thread = threading.Thread(target=_run_peer, daemon=True)
                router._threads.append(thread)
                thread.start()
                self._sock = client_sock
                return None

            def __getattr__(self, name: str):
                return getattr(self._sock, name)

        return _RoutedSocket()


def _http_peer(responses: bytes | list[bytes], recorded_requests: list[bytes]):
    queue = [responses] if isinstance(responses, bytes) else list(responses)

    def _serve(peer_sock: socket.socket) -> None:
        buf = bytearray()
        while b"\r\n\r\n" not in buf:
            chunk = peer_sock.recv(8192)
            if not chunk:
                raise AssertionError("Peer closed before sending complete HTTP headers")
            buf.extend(chunk)
        recorded_requests.append(bytes(buf))
        raw = queue.pop(0)
        if raw:
            peer_sock.sendall(raw)

    return _serve


def _tls_http_peer(
    ssl_context: ssl.SSLContext,
    raw_response: bytes,
    recorded_requests: list[bytes],
):
    serve_http = _http_peer(raw_response, recorded_requests)

    def _serve(peer_sock: socket.socket) -> None:
        with ssl_context.wrap_socket(peer_sock, server_side=True) as tls_sock:
            serve_http(tls_sock)

    return _serve


class _AsyncContent:
    def __init__(self, chunks):
        self._chunks = list(chunks)

    async def read(self, _):
        if not self._chunks:
            return b""
        return self._chunks.pop(0)


class _AiohttpErrorResponse:
    headers = {}

    def __init__(self, status):
        self.status = status

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        pass

    def raise_for_status(self):
        raise aiohttp.ClientResponseError(
            request_info=MagicMock(),
            history=(),
            status=self.status,
            message="test status",
        )


class _AiohttpSession:
    def __init__(self, response):
        self._response = response

    def get(self, url, **kwargs):
        return self._response


# ---------------------------------------------------------------------------
# _validate_url
# ---------------------------------------------------------------------------


class TestValidateUrl:
    def test_rejects_file_scheme(self):
        with pytest.raises(RuntimeError, match="Only http"):
            _validate_url("file:///etc/passwd")

    def test_rejects_ftp_scheme(self):
        with pytest.raises(RuntimeError, match="Only http"):
            _validate_url("ftp://example.com/file")

    def test_rejects_missing_hostname(self):
        with pytest.raises(RuntimeError, match="no hostname"):
            _validate_url("http:///path")

    @patch("tensorrt_llm.inputs.media_io.socket.getaddrinfo", return_value=_dns("127.0.0.1"))
    def test_rejects_loopback_ipv4(self, _):
        with pytest.raises(RuntimeError, match="non-public"):
            _validate_url("http://localhost/")

    @patch("tensorrt_llm.inputs.media_io.socket.getaddrinfo", return_value=_dns("::1"))
    def test_rejects_loopback_ipv6(self, _):
        with pytest.raises(RuntimeError, match="non-public"):
            _validate_url("http://ip6-localhost/")

    @patch("tensorrt_llm.inputs.media_io.socket.getaddrinfo", return_value=_dns("10.0.0.1"))
    def test_rejects_rfc1918_10(self, _):
        with pytest.raises(RuntimeError, match="non-public"):
            _validate_url("http://internal.corp/")

    @patch("tensorrt_llm.inputs.media_io.socket.getaddrinfo", return_value=_dns("172.16.0.1"))
    def test_rejects_rfc1918_172(self, _):
        with pytest.raises(RuntimeError, match="non-public"):
            _validate_url("http://vpn.example.com/")

    @patch("tensorrt_llm.inputs.media_io.socket.getaddrinfo", return_value=_dns("192.168.1.100"))
    def test_rejects_rfc1918_192(self, _):
        with pytest.raises(RuntimeError, match="non-public"):
            _validate_url("http://router.local/")

    @patch("tensorrt_llm.inputs.media_io.socket.getaddrinfo", return_value=_dns("169.254.169.254"))
    def test_rejects_cloud_metadata_imds(self, _):
        """AWS / Azure / GCP instance metadata service must be blocked."""
        with pytest.raises(RuntimeError, match="non-public"):
            _validate_url("http://169.254.169.254/latest/meta-data/")

    @patch("tensorrt_llm.inputs.media_io.socket.getaddrinfo", return_value=_dns("100.64.0.1"))
    def test_rejects_carrier_grade_nat(self, _):
        with pytest.raises(RuntimeError, match="non-public"):
            _validate_url("http://shared-address.example/")

    @patch("tensorrt_llm.inputs.media_io.socket.getaddrinfo", return_value=_dns("224.0.0.1"))
    def test_rejects_multicast(self, _):
        with pytest.raises(RuntimeError, match="multicast"):
            _validate_url("http://multicast.example/")

    @patch(
        "tensorrt_llm.inputs.media_io.socket.getaddrinfo",
        side_effect=socket.gaierror(socket.EAI_NONAME, "Name or service not known"),
    )
    def test_rejects_unresolvable_hostname(self, _):
        with pytest.raises(RuntimeError, match="Could not resolve") as error:
            _validate_url("http://this.does.not.exist.invalid/")
        assert not isinstance(error.value, MediaFetchError)

    @patch(
        "tensorrt_llm.inputs.media_io.socket.getaddrinfo",
        side_effect=socket.gaierror(socket.EAI_AGAIN, "Temporary failure in name resolution"),
    )
    def test_maps_temporary_resolution_failure_to_fetch_error(self, _):
        with pytest.raises(MediaFetchError, match="Could not resolve"):
            _validate_url("http://temporarily-unavailable.example/")

    @patch("tensorrt_llm.inputs.media_io.socket.getaddrinfo", return_value=PUBLIC_DNS)
    def test_accepts_public_hostname(self, _):
        _validate_url("http://example.com/image.jpg")  # must not raise

    @patch("tensorrt_llm.inputs.media_io.socket.getaddrinfo", return_value=PUBLIC_DNS)
    def test_accepts_https(self, _):
        _validate_url("https://example.com/image.jpg")  # must not raise


class TestAllowPrivateUrlsOptIn:
    """TRTLLM_MEDIA_ALLOW_PRIVATE_URLS=1 relaxes the is_global requirement.

    Default (unset / not "1") keeps the SSRF posture unchanged; the opt-in
    admits private, loopback, link-local, and CGNAT addresses but never
    multicast, non-http(s) schemes, or hostname-less URLs.
    """

    @pytest.mark.parametrize(
        "ip",
        [
            "127.0.0.1",
            "::1",
            "10.0.0.1",
            "172.16.0.1",
            "192.168.1.100",
            "169.254.169.254",
            "100.64.0.1",
        ],
    )
    def test_env_set_allows_non_global_addresses(self, monkeypatch, ip):
        monkeypatch.setenv("TRTLLM_MEDIA_ALLOW_PRIVATE_URLS", "1")
        with patch("tensorrt_llm.inputs.media_io.socket.getaddrinfo", return_value=_dns(ip)):
            _validate_url("http://internal.host/media.jpg")  # must not raise

    @pytest.mark.parametrize("env_value", [None, "0", "true", "yes", ""])
    def test_default_and_non_1_values_still_reject(self, monkeypatch, env_value):
        if env_value is None:
            monkeypatch.delenv("TRTLLM_MEDIA_ALLOW_PRIVATE_URLS", raising=False)
        else:
            monkeypatch.setenv("TRTLLM_MEDIA_ALLOW_PRIVATE_URLS", env_value)
        with patch(
            "tensorrt_llm.inputs.media_io.socket.getaddrinfo", return_value=_dns("10.0.0.1")
        ):
            with pytest.raises(RuntimeError, match="non-public"):
                _validate_url("http://internal.corp/media.jpg")

    def test_env_set_still_rejects_multicast(self, monkeypatch):
        monkeypatch.setenv("TRTLLM_MEDIA_ALLOW_PRIVATE_URLS", "1")
        with patch(
            "tensorrt_llm.inputs.media_io.socket.getaddrinfo", return_value=_dns("224.0.0.1")
        ):
            with pytest.raises(RuntimeError, match="multicast"):
                _validate_url("http://multicast.example/")

    def test_env_set_still_rejects_non_http_scheme(self, monkeypatch):
        monkeypatch.setenv("TRTLLM_MEDIA_ALLOW_PRIVATE_URLS", "1")
        with pytest.raises(RuntimeError, match="Only http"):
            _validate_url("ftp://internal.host/file")

    def test_env_set_allows_private_redirect_target(self, monkeypatch):
        """The opt-in applies to redirect hops too (same validator)."""
        monkeypatch.setenv("TRTLLM_MEDIA_ALLOW_PRIVATE_URLS", "1")

        def dns_side_effect(host, *args, **kwargs):
            return _dns("192.168.1.1") if "internal" in str(host) else PUBLIC_DNS

        redirect = _requests_response(
            status_code=302,
            headers={"Location": "http://internal.host/media.jpg"},
            chunks=(),
        )
        final = _requests_response(chunks=(b"media",))
        with (
            patch("tensorrt_llm.inputs.media_io.socket.getaddrinfo", side_effect=dns_side_effect),
            patch(
                "tensorrt_llm.inputs.media_io.requests.Session.get",
                side_effect=[redirect, final],
            ),
        ):
            result = _safe_request_get("http://example.com/media.jpg")
        assert result._content == b"media"

    def test_default_rejects_private_url_in_safe_request_get(self, monkeypatch):
        monkeypatch.delenv("TRTLLM_MEDIA_ALLOW_PRIVATE_URLS", raising=False)
        with (
            patch("tensorrt_llm.inputs.media_io.socket.getaddrinfo", return_value=_dns("10.0.0.1")),
            patch("tensorrt_llm.inputs.media_io.requests.Session.get") as mock_get,
        ):
            with pytest.raises(RuntimeError, match="non-public"):
                _safe_request_get("http://internal.corp/image.jpg")
            mock_get.assert_not_called()


# ---------------------------------------------------------------------------
# _safe_request_get
# ---------------------------------------------------------------------------


class TestSafeRequestGet:
    @pytest.mark.parametrize(
        "url",
        [
            pytest.param(r"https://exa\mple.com/image.jpg", id="authority"),
            pytest.param(r"http://127.0.0.1:9999\@example.com/secret", id="userinfo-authority"),
            pytest.param(r"https://example.com/images\photo.jpg", id="path"),
        ],
    )
    def test_rejects_backslashes_before_network_access(
        self, url: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("TRTLLM_MEDIA_ALLOW_PRIVATE_URLS", "1")
        with (
            patch(
                "tensorrt_llm.inputs.media_io.socket.getaddrinfo", return_value=PUBLIC_DNS
            ) as dns,
            patch("tensorrt_llm.inputs.media_io.requests.Session.get") as fetch,
        ):
            with pytest.raises(RuntimeError, match="Backslashes are not allowed in media URLs"):
                _safe_request_get(url)
        dns.assert_not_called()
        fetch.assert_not_called()

    @patch("tensorrt_llm.inputs.media_io.socket.getaddrinfo", return_value=PUBLIC_DNS)
    @patch("tensorrt_llm.inputs.media_io.requests.Session.get")
    def test_returns_response_on_success(self, mock_get, _):
        resp = _requests_response(chunks=(b"fake-image",))
        mock_get.return_value = resp
        result = _safe_request_get("http://example.com/image.jpg")
        assert result.status_code == 200
        assert result._content == b"fake-image"
        assert result.raw.read() == b"fake-image"

    @patch("tensorrt_llm.inputs.media_io.socket.getaddrinfo", return_value=PUBLIC_DNS)
    @patch("tensorrt_llm.inputs.media_io.requests.Session.get")
    def test_follows_valid_redirect(self, mock_get, _):
        redirect = _requests_response(
            status_code=302,
            headers={"Location": "http://example.com/final.jpg"},
            chunks=(),
        )
        final = _requests_response(chunks=(b"image-data",))
        mock_get.side_effect = [redirect, final]
        result = _safe_request_get("http://example.com/image.jpg")
        assert result.status_code == 200
        assert mock_get.call_count == 2
        assert result._content == b"image-data"

    @patch("tensorrt_llm.inputs.media_io.socket.getaddrinfo", return_value=PUBLIC_DNS)
    @patch("tensorrt_llm.inputs.media_io.requests.Session.get")
    def test_follows_relative_redirect(self, mock_get, _):
        redirect = _requests_response(
            status_code=302,
            headers={"Location": "/final.jpg"},
            chunks=(),
        )
        final = _requests_response(chunks=(b"image-data",))
        mock_get.side_effect = [redirect, final]

        result = _safe_request_get("http://example.com/image.jpg")

        assert result.status_code == 200
        assert mock_get.call_args_list[1].args[0] == "http://example.com/final.jpg"

    @patch("tensorrt_llm.inputs.media_io.socket.getaddrinfo")
    @patch("tensorrt_llm.inputs.media_io.requests.Session.get")
    def test_raises_on_redirect_to_private_ip(self, mock_get, mock_dns):
        def dns_side_effect(host, *args, **kwargs):
            return _dns("192.168.1.1") if "evil" in str(host) else PUBLIC_DNS

        mock_dns.side_effect = dns_side_effect

        redirect = _requests_response(
            status_code=301,
            headers={"Location": "http://evil.internal/secret"},
            chunks=(),
        )
        mock_get.return_value = redirect

        with pytest.raises(RuntimeError, match="non-public"):
            _safe_request_get("http://example.com/image.jpg")
        redirect.close.assert_called_once()

    @patch("tensorrt_llm.inputs.media_io.socket.getaddrinfo", return_value=PUBLIC_DNS)
    @patch("tensorrt_llm.inputs.media_io.requests.Session.get")
    def test_raises_after_too_many_redirects(self, mock_get, _):
        redirect = _requests_response(
            status_code=302,
            headers={"Location": "http://example.com/image.jpg"},
            chunks=(),
        )
        mock_get.return_value = redirect  # always redirect

        with pytest.raises(RuntimeError, match="Too many redirects"):
            _safe_request_get("http://example.com/image.jpg")

        # Initial request + _MAX_REDIRECTS follow-ups before giving up
        assert mock_get.call_count == _MAX_REDIRECTS + 1

    @patch("tensorrt_llm.inputs.media_io.socket.getaddrinfo", return_value=PUBLIC_DNS)
    @patch("tensorrt_llm.inputs.media_io.requests.Session.get")
    def test_raises_on_oversized_response(self, mock_get, _):
        resp = _requests_response(chunks=(b"xx", b"xx"))
        mock_get.return_value = resp

        with patch("tensorrt_llm.inputs.media_io._MAX_RESPONSE_BYTES", 3):
            with pytest.raises(RuntimeError, match="maximum allowed size"):
                _safe_request_get("http://example.com/huge.bin", stream=False)
        resp.close.assert_called_once()

    @patch("tensorrt_llm.inputs.media_io.socket.getaddrinfo", return_value=PUBLIC_DNS)
    @patch("tensorrt_llm.inputs.media_io.requests.Session.get")
    def test_raises_on_oversized_stream_response(self, mock_get, _):
        resp = _requests_response(chunks=(b"xx", b"xx"))
        mock_get.return_value = resp

        with patch("tensorrt_llm.inputs.media_io._MAX_RESPONSE_BYTES", 3):
            with pytest.raises(RuntimeError, match="maximum allowed size"):
                _safe_request_get("http://example.com/huge.bin", stream=True)
        resp.close.assert_called_once()

    def test_rejects_private_url_before_request(self):
        """_validate_url() must fire before any HTTP request is issued."""
        with (
            patch("tensorrt_llm.inputs.media_io.socket.getaddrinfo", return_value=_dns("10.0.0.1")),
            patch("tensorrt_llm.inputs.media_io.requests.Session.get") as mock_get,
        ):
            with pytest.raises(RuntimeError, match="non-public"):
                _safe_request_get("http://internal.corp/image.jpg")
            mock_get.assert_not_called()

    def test_rejects_non_public_address_at_connect_time(self, monkeypatch):
        monkeypatch.delenv("TRTLLM_MEDIA_ALLOW_PRIVATE_URLS", raising=False)
        _clear_proxy_env(monkeypatch)
        resolver = _make_dns_resolver({"media.example": [["93.184.216.34"], ["127.0.0.1"]]})

        with (
            patch("socket.getaddrinfo", side_effect=resolver),
            _SocketPairRouter({}) as router,
        ):
            with pytest.raises(RuntimeError, match="non-public"):
                _safe_request_get("http://media.example/item.bin", timeout=5)

        assert router.attempted == []

    def test_rejects_non_public_address_at_connect_time_after_redirect(self, monkeypatch):
        monkeypatch.delenv("TRTLLM_MEDIA_ALLOW_PRIVATE_URLS", raising=False)
        _clear_proxy_env(monkeypatch)
        hop1_requests: list[bytes] = []
        hop1_response = (
            b"HTTP/1.1 302 Found\r\n"
            b"Location: http://hop2.example/final.bin\r\n"
            b"Content-Length: 0\r\n"
            b"Connection: close\r\n\r\n"
        )
        resolver = _make_dns_resolver(
            {
                "hop1.example": [["93.184.216.34"]],
                "hop2.example": [["93.184.216.35"], ["127.0.0.1"]],
            }
        )
        handlers = {("93.184.216.34", 80): _http_peer(hop1_response, hop1_requests)}

        with (
            patch("socket.getaddrinfo", side_effect=resolver),
            _SocketPairRouter(handlers) as router,
        ):
            with pytest.raises(RuntimeError, match="non-public"):
                _safe_request_get("http://hop1.example/start", timeout=5)

        assert router.attempted == [("93.184.216.34", 80)]

    def test_rejects_non_public_address_at_connect_time_on_https(self, monkeypatch):
        monkeypatch.delenv("TRTLLM_MEDIA_ALLOW_PRIVATE_URLS", raising=False)
        _clear_proxy_env(monkeypatch)
        resolver = _make_dns_resolver({"media.example": [["93.184.216.34"], ["127.0.0.1"]]})

        with (
            patch("socket.getaddrinfo", side_effect=resolver),
            _SocketPairRouter({}) as router,
        ):
            with pytest.raises(RuntimeError, match="non-public"):
                _safe_request_get("https://media.example/tls.bin", timeout=5)

        assert router.attempted == []

    def test_rejects_non_public_ipv6_address_at_connect_time(self, monkeypatch):
        monkeypatch.delenv("TRTLLM_MEDIA_ALLOW_PRIVATE_URLS", raising=False)
        _clear_proxy_env(monkeypatch)
        v6_ip = "2606:2800:220:1:248:1893:25c8:1946"
        resolver = _make_dns_resolver({"media.example": [[v6_ip], ["::1"]]})

        with (
            patch("socket.getaddrinfo", side_effect=resolver),
            _SocketPairRouter({}) as router,
        ):
            with pytest.raises(RuntimeError, match="non-public"):
                _safe_request_get("http://media.example:8080/item.bin", timeout=5)

        assert router.attempted == []

    def test_rejects_mixed_public_and_non_public_addresses_at_connect_time(self, monkeypatch):
        monkeypatch.delenv("TRTLLM_MEDIA_ALLOW_PRIVATE_URLS", raising=False)
        _clear_proxy_env(monkeypatch)
        resolver = _make_dns_resolver(
            {"media.example": [["93.184.216.34"], ["93.184.216.34", "127.0.0.1"]]}
        )

        with (
            patch("socket.getaddrinfo", side_effect=resolver),
            _SocketPairRouter({}) as router,
        ):
            with pytest.raises(RuntimeError, match="non-public"):
                _safe_request_get("http://media.example/item.bin", timeout=5)

        assert router.attempted == []

    @pytest.mark.parametrize(
        ("error", "expected_type"),
        [
            (
                socket.gaierror(socket.EAI_AGAIN, "Temporary failure in name resolution"),
                MediaFetchError,
            ),
            (
                socket.gaierror(socket.EAI_NONAME, "Name or service not known"),
                RuntimeError,
            ),
        ],
    )
    def test_connect_time_dns_error_classification(self, monkeypatch, error, expected_type):
        monkeypatch.delenv("TRTLLM_MEDIA_ALLOW_PRIVATE_URLS", raising=False)
        _clear_proxy_env(monkeypatch)
        resolver = _make_dns_resolver({"media.example": [["93.184.216.34"], error]})

        with (
            patch("socket.getaddrinfo", side_effect=resolver),
            _SocketPairRouter({}) as router,
        ):
            with pytest.raises(expected_type, match="Could not resolve") as raised:
                _safe_request_get("http://media.example/item.bin", timeout=5)
        if error.errno != socket.EAI_AGAIN:
            assert not isinstance(raised.value, MediaFetchError)
        assert router.attempted == []

    def test_fetches_https_and_preserves_sni_hostname(self, monkeypatch, tmp_path):
        monkeypatch.delenv("TRTLLM_MEDIA_ALLOW_PRIVATE_URLS", raising=False)
        _clear_proxy_env(monkeypatch)
        cert_path, key_path = _generate_self_signed_cert(tmp_path, "media.example")
        monkeypatch.setenv("REQUESTS_CA_BUNDLE", str(cert_path))
        sni_hosts: list[str | None] = []
        ssl_context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ssl_context.load_cert_chain(certfile=str(cert_path), keyfile=str(key_path))
        ssl_context.sni_callback = lambda _sock, server_name, _ctx: sni_hosts.append(server_name)

        recorded: list[bytes] = []
        raw_response = b"HTTP/1.1 200 OK\r\nContent-Length: 6\r\nConnection: close\r\n\r\ntls-ok"
        resolver = _make_dns_resolver({"media.example": [["93.184.216.34"]]})
        handlers = {("93.184.216.34", 443): _tls_http_peer(ssl_context, raw_response, recorded)}

        with (
            patch("socket.getaddrinfo", side_effect=resolver),
            _SocketPairRouter(handlers) as router,
        ):
            resp = _safe_request_get("https://media.example/tls.bin", timeout=5)

        assert resp.status_code == 200
        assert resp.content == b"tls-ok"
        assert resp.url == "https://media.example/tls.bin"
        assert router.attempted == [("93.184.216.34", 443)]
        assert sni_hosts == ["media.example"]
        assert b"Host: media.example\r\n" in recorded[0]

    def test_same_origin_redirect_does_not_forward_cookies(self, monkeypatch):
        monkeypatch.delenv("TRTLLM_MEDIA_ALLOW_PRIVATE_URLS", raising=False)
        _clear_proxy_env(monkeypatch)
        recorded: list[bytes] = []
        hop1_response = (
            b"HTTP/1.1 302 Found\r\n"
            b"Location: /final.bin\r\n"
            b"Set-Cookie: hop1=session-token; Path=/\r\n"
            b"Content-Length: 0\r\n"
            b"Connection: close\r\n\r\n"
        )
        hop2_response = (
            b"HTTP/1.1 200 OK\r\nContent-Length: 11\r\nConnection: close\r\n\r\nredirect-ok"
        )
        resolver = _make_dns_resolver({"media.example": [["93.184.216.34"]]})
        handlers = {("93.184.216.34", 80): _http_peer([hop1_response, hop2_response], recorded)}

        with (
            patch("socket.getaddrinfo", side_effect=resolver),
            _SocketPairRouter(handlers),
        ):
            resp = _safe_request_get("http://media.example/start", timeout=5)

        assert resp.status_code == 200
        assert resp.content == b"redirect-ok"
        assert len(recorded) == 2
        assert b"Cookie:" not in recorded[1]

    def test_fails_over_between_permitted_addresses(self, monkeypatch):
        monkeypatch.delenv("TRTLLM_MEDIA_ALLOW_PRIVATE_URLS", raising=False)
        _clear_proxy_env(monkeypatch)
        recorded: list[bytes] = []
        raw_response = (
            b"HTTP/1.1 200 OK\r\nContent-Length: 11\r\nConnection: close\r\n\r\nfallback-ok"
        )
        resolver = _make_dns_resolver({"media.example": [["93.184.216.34", "93.184.216.35"]]})
        handlers = {
            ("93.184.216.34", 80): ConnectionRefusedError("first address unavailable"),
            ("93.184.216.35", 80): _http_peer(raw_response, recorded),
        }

        def _fetch_once():
            with (
                patch("socket.getaddrinfo", side_effect=resolver),
                _SocketPairRouter(handlers) as router,
            ):
                resp = _safe_request_get("http://media.example/item.bin", timeout=5)
            assert resp.status_code == 200
            assert resp.content == b"fallback-ok"
            assert router.attempted == [("93.184.216.34", 80), ("93.184.216.35", 80)]
            assert b"Host: media.example\r\n" in recorded[0]
            return weakref.ref(resp)

        gc_was_enabled = gc.isenabled()
        gc.collect()
        gc.disable()
        try:
            resp_ref = _fetch_once()
            assert resp_ref() is None
        finally:
            if gc_was_enabled:
                gc.enable()

    def test_does_not_retry_after_request_is_sent(self, monkeypatch):
        import requests

        monkeypatch.delenv("TRTLLM_MEDIA_ALLOW_PRIVATE_URLS", raising=False)
        _clear_proxy_env(monkeypatch)
        recorded: list[bytes] = []
        second_recorded: list[bytes] = []
        raw_response = b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok"
        resolver = _make_dns_resolver({"media.example": [["93.184.216.34", "93.184.216.35"]]})
        handlers = {
            ("93.184.216.34", 80): _http_peer(b"", recorded),
            ("93.184.216.35", 80): _http_peer(raw_response, second_recorded),
        }

        with (
            patch("socket.getaddrinfo", side_effect=resolver),
            _SocketPairRouter(handlers) as router,
        ):
            with pytest.raises(requests.exceptions.ConnectionError):
                _safe_request_get("http://media.example/item.bin", timeout=5)

        assert router.attempted == [("93.184.216.34", 80)]
        assert len(recorded) == 1
        assert recorded[0].startswith(b"GET /item.bin HTTP/1.1\r\n")
        assert second_recorded == []

    @pytest.mark.parametrize(
        ("second_error", "expected_request_exc", "expected_urllib3_exc"),
        [
            (
                ConnectionRefusedError("second address refused"),
                "ConnectionError",
                "NewConnectionError",
            ),
            (
                TimeoutError("second address timed out"),
                "ConnectTimeout",
                "ConnectTimeoutError",
            ),
        ],
    )
    def test_connect_failure_error_classification_and_socket_cleanup(
        self, monkeypatch, second_error, expected_request_exc, expected_urllib3_exc
    ):
        import requests
        import urllib3.exceptions

        monkeypatch.delenv("TRTLLM_MEDIA_ALLOW_PRIVATE_URLS", raising=False)
        _clear_proxy_env(monkeypatch)
        resolver = _make_dns_resolver({"media.example": [["93.184.216.34", "93.184.216.35"]]})
        handlers = {
            ("93.184.216.34", 80): ConnectionRefusedError("first address refused"),
            ("93.184.216.35", 80): second_error,
        }
        expected_req_cls = getattr(requests.exceptions, expected_request_exc)
        expected_u3_cls = getattr(urllib3.exceptions, expected_urllib3_exc)

        with (
            patch("socket.getaddrinfo", side_effect=resolver),
            _SocketPairRouter(handlers) as router,
        ):
            with pytest.raises(expected_req_cls) as raised:
                _safe_request_get("http://media.example/item.bin", timeout=5)

        if expected_request_exc == "ConnectionError":
            assert not isinstance(raised.value, requests.exceptions.ConnectTimeout)
        max_retry = raised.value.args[0]
        assert isinstance(max_retry, urllib3.exceptions.MaxRetryError)
        assert isinstance(max_retry.reason, expected_u3_cls)
        assert router.attempted == [("93.184.216.34", 80), ("93.184.216.35", 80)]
        assert len(router.opened_sockets) == 2
        assert all(sock.fileno() == -1 for sock in router.opened_sockets)

    def test_preserves_idna2008_hostname_and_netrc_lookup(self, monkeypatch):
        monkeypatch.delenv("TRTLLM_MEDIA_ALLOW_PRIVATE_URLS", raising=False)
        _clear_proxy_env(monkeypatch)
        recorded: list[bytes] = []
        netrc_urls: list[str] = []
        raw_response = b"HTTP/1.1 200 OK\r\nContent-Length: 7\r\nConnection: close\r\n\r\nidna-ok"
        resolver = _make_dns_resolver(
            {
                "xn--fa-hia.example": [["93.184.216.34"]],
                "faß.example": [["93.184.216.34"]],
            }
        )

        def _fake_netrc_auth(url, raise_errors=False):
            del raise_errors
            netrc_urls.append(url)
            return None

        with (
            patch("socket.getaddrinfo", side_effect=resolver),
            patch("requests.sessions.get_netrc_auth", side_effect=_fake_netrc_auth),
            _SocketPairRouter(
                {("93.184.216.34", 80): _http_peer(raw_response, recorded)}
            ) as router,
        ):
            resp = _safe_request_get("http://faß.example/item.bin", timeout=5)

        assert resp.status_code == 200
        assert resp.content == b"idna-ok"
        assert router.attempted == [("93.184.216.34", 80)]
        assert b"Host: xn--fa-hia.example\r\n" in recorded[0]
        assert netrc_urls == ["http://faß.example/item.bin"]

    def test_preserves_ipv6_literal_scope_id_when_private_urls_allowed(self, monkeypatch):
        monkeypatch.setenv("TRTLLM_MEDIA_ALLOW_PRIVATE_URLS", "1")
        _clear_proxy_env(monkeypatch)
        recorded: list[bytes] = []
        raw_response = b"HTTP/1.1 200 OK\r\nContent-Length: 8\r\nConnection: close\r\n\r\nscope-ok"
        handlers = {("fe80::1", 8080, 0, 251): _http_peer(raw_response, recorded)}

        with (
            patch("urllib3.util.connection.allowed_gai_family", return_value=socket.AF_UNSPEC),
            _SocketPairRouter(handlers) as router,
        ):
            resp = _safe_request_get("http://[fe80::1%25251]:8080/item.bin", timeout=5)

        assert resp.status_code == 200
        assert resp.content == b"scope-ok"
        assert router.attempted == [("fe80::1", 8080, 0, 251)]

    def test_ipv4_only_client_reaches_ipv6_origin_via_http_proxy(self, monkeypatch):
        monkeypatch.delenv("TRTLLM_MEDIA_ALLOW_PRIVATE_URLS", raising=False)
        _clear_proxy_env(monkeypatch)
        monkeypatch.setenv("HTTP_PROXY", "http://198.51.100.10:8080")
        recorded: list[bytes] = []
        raw_response = b"HTTP/1.1 200 OK\r\nContent-Length: 8\r\nConnection: close\r\n\r\nproxy-ok"
        handlers = {("198.51.100.10", 8080): _http_peer(raw_response, recorded)}

        with (
            patch("urllib3.util.connection.allowed_gai_family", return_value=socket.AF_INET),
            _SocketPairRouter(handlers) as router,
        ):
            resp = _safe_request_get(
                "http://[2606:2800:220:1:248:1893:25c8:1946]/item.bin", timeout=5
            )

        assert resp.status_code == 200
        assert resp.content == b"proxy-ok"
        assert router.attempted == [("198.51.100.10", 8080)]
        assert (
            b"GET http://[2606:2800:220:1:248:1893:25c8:1946]/item.bin HTTP/1.1\r\n" in recorded[0]
        )


# ---------------------------------------------------------------------------
# _safe_aiohttp_get
# ---------------------------------------------------------------------------


class TestSafeAiohttpGet:
    def _run(self, coro):
        return asyncio.run(coro)

    def test_shared_session_uses_validating_resolver(self):
        async def check():
            session = await media_io_module._get_aiohttp_session()
            try:
                assert isinstance(session.connector, aiohttp.TCPConnector)
                assert isinstance(session.connector._resolver, _ValidatingResolver)
            finally:
                await media_io_module._close_aiohttp_session()

        self._run(check())

    def test_each_event_loop_closes_its_own_session(self):
        async def get_session():
            session = await media_io_module._get_aiohttp_session()
            await media_io_module._close_aiohttp_session()
            return session

        first = self._run(get_session())
        second = self._run(get_session())

        assert second is not first
        assert first.closed
        assert second.closed

    @patch("tensorrt_llm.inputs.media_io.socket.getaddrinfo", return_value=PUBLIC_DNS)
    def test_maps_timeout_to_fetch_error(self, _):
        class _FakeSession:
            def get(self, url, **kwargs):
                raise asyncio.TimeoutError("timed out")

            async def __aenter__(self):
                return self

            async def __aexit__(self, *_):
                pass

        with patch(
            "tensorrt_llm.inputs.media_io._get_aiohttp_session",
            new=AsyncMock(return_value=_FakeSession()),
        ):
            with pytest.raises(MediaFetchError, match="fetch failed"):
                self._run(_safe_aiohttp_get("http://example.com/file.bin"))

    @pytest.mark.parametrize(
        "error",
        [
            aiohttp.InvalidURL("not a URL"),
            aiohttp.ClientSSLError(MagicMock(), OSError("TLS failed")),
        ],
    )
    @patch("tensorrt_llm.inputs.media_io.socket.getaddrinfo", return_value=PUBLIC_DNS)
    def test_preserves_permanent_client_error(self, _, error):
        class _FakeSession:
            def get(self, url, **kwargs):
                raise error

        with patch(
            "tensorrt_llm.inputs.media_io._get_aiohttp_session",
            new=AsyncMock(return_value=_FakeSession()),
        ):
            with pytest.raises(type(error)) as raised:
                self._run(_safe_aiohttp_get("http://example.com/file.bin"))
        assert raised.value is error

    @patch("tensorrt_llm.inputs.media_io.socket.getaddrinfo", return_value=PUBLIC_DNS)
    def test_preserves_non_retryable_http_error(self, _):
        with patch(
            "tensorrt_llm.inputs.media_io._get_aiohttp_session",
            new=AsyncMock(return_value=_AiohttpSession(_AiohttpErrorResponse(404))),
        ):
            with pytest.raises(aiohttp.ClientResponseError) as error:
                self._run(_safe_aiohttp_get("http://example.com/missing.jpg"))
        assert error.value.status == 404

    @patch("tensorrt_llm.inputs.media_io.socket.getaddrinfo", return_value=PUBLIC_DNS)
    def test_maps_retryable_http_error_to_fetch_error(self, _):
        with patch(
            "tensorrt_llm.inputs.media_io._get_aiohttp_session",
            new=AsyncMock(return_value=_AiohttpSession(_AiohttpErrorResponse(503))),
        ):
            with pytest.raises(MediaFetchError, match="HTTP 503"):
                self._run(_safe_aiohttp_get("http://example.com/unavailable.jpg"))

    @patch("tensorrt_llm.inputs.media_io.socket.getaddrinfo", return_value=PUBLIC_DNS)
    def test_reads_response_chunks_to_eof(self, _):
        class _FakeResponse:
            status = 200
            headers = {}
            content = _AsyncContent([b"ab", b"cd"])

            async def __aenter__(self):
                return self

            async def __aexit__(self, *_):
                pass

            async def raise_for_status(self):
                pass

        class _FakeSession:
            def get(self, url, **kwargs):
                return _FakeResponse()

            async def __aenter__(self):
                return self

            async def __aexit__(self, *_):
                pass

        with patch(
            "tensorrt_llm.inputs.media_io._get_aiohttp_session",
            new=AsyncMock(return_value=_FakeSession()),
        ):
            assert self._run(_safe_aiohttp_get("http://example.com/file.bin")) == b"abcd"

    @patch("tensorrt_llm.inputs.media_io.socket.getaddrinfo", return_value=PUBLIC_DNS)
    def test_raises_after_too_many_redirects(self, _):
        class _FakeResponse:
            status = 302
            headers = {"Location": "http://example.com/image.jpg"}

            async def __aenter__(self):
                return self

            async def __aexit__(self, *_):
                pass

            async def raise_for_status(self):
                pass

        class _FakeSession:
            def get(self, url, **kwargs):
                return _FakeResponse()

            async def __aenter__(self):
                return self

            async def __aexit__(self, *_):
                pass

        with patch(
            "tensorrt_llm.inputs.media_io._get_aiohttp_session",
            new=AsyncMock(return_value=_FakeSession()),
        ):
            with pytest.raises(RuntimeError, match="Too many redirects"):
                self._run(_safe_aiohttp_get("http://example.com/image.jpg"))

    @patch("tensorrt_llm.inputs.media_io.socket.getaddrinfo", return_value=PUBLIC_DNS)
    def test_raises_on_oversized_response(self, _):
        class _FakeResponse:
            status = 200
            headers = {}
            content = _AsyncContent([b"xx", b"xx"])

            async def __aenter__(self):
                return self

            async def __aexit__(self, *_):
                pass

            async def raise_for_status(self):
                pass

        class _FakeSession:
            def get(self, url, **kwargs):
                return _FakeResponse()

            async def __aenter__(self):
                return self

            async def __aexit__(self, *_):
                pass

        with (
            patch(
                "tensorrt_llm.inputs.media_io._get_aiohttp_session",
                new=AsyncMock(return_value=_FakeSession()),
            ),
            patch("tensorrt_llm.inputs.media_io._MAX_RESPONSE_BYTES", 3),
        ):
            with pytest.raises(RuntimeError, match="maximum allowed size"):
                self._run(_safe_aiohttp_get("http://example.com/huge.bin"))

    def test_rejects_private_url_before_request(self):
        """_validate_url() must fire before any aiohttp call."""
        with (
            patch(
                "tensorrt_llm.inputs.media_io.socket.getaddrinfo",
                return_value=_dns("169.254.169.254"),
            ),
            patch("tensorrt_llm.inputs.media_io._get_aiohttp_session") as mock_session,
        ):
            with pytest.raises(RuntimeError, match="non-public"):
                self._run(_safe_aiohttp_get("http://169.254.169.254/latest/"))
            mock_session.assert_not_called()

    @pytest.mark.asyncio
    async def test_rejects_redirect_to_private_literal_before_second_request(self):
        class _RedirectResponse:
            status = 302
            headers = {"Location": "http://127.0.0.1/private"}

            async def __aenter__(self):
                return self

            async def __aexit__(self, *_):
                pass

        class _FakeSession:
            def __init__(self):
                self.urls = []

            def get(self, url, **kwargs):
                self.urls.append(url)
                return _RedirectResponse()

        def resolve(host, *_args, **_kwargs):
            return _dns("127.0.0.1") if host == "127.0.0.1" else PUBLIC_DNS

        session = _FakeSession()
        with (
            patch(
                "tensorrt_llm.inputs.media_io.socket.getaddrinfo",
                side_effect=resolve,
            ),
            patch(
                "tensorrt_llm.inputs.media_io._get_aiohttp_session",
                new=AsyncMock(return_value=session),
            ),
        ):
            with pytest.raises(RuntimeError, match="non-public"):
                await _safe_aiohttp_get("http://example.com/image.jpg")

        assert session.urls == ["http://example.com/image.jpg"]

    def test_rejects_private_address_from_connection_resolver(self):
        async def resolve():
            resolver = _ValidatingResolver()
            resolver._resolver.resolve = AsyncMock(return_value=[{"host": "169.254.169.254"}])
            try:
                await resolver.resolve("example.com", 80)
            finally:
                await resolver.close()

        with pytest.raises(RuntimeError, match="non-public"):
            self._run(resolve())

    @pytest.mark.parametrize(
        ("error", "expected_type"),
        [
            (
                socket.gaierror(socket.EAI_AGAIN, "Temporary failure in name resolution"),
                MediaFetchError,
            ),
            (
                socket.gaierror(socket.EAI_NONAME, "Name or service not known"),
                RuntimeError,
            ),
        ],
    )
    def test_connection_resolver_classifies_dns_failures(self, error, expected_type):
        async def resolve():
            resolver = _ValidatingResolver()
            resolver._resolver.resolve = AsyncMock(side_effect=error)
            try:
                await resolver.resolve("example.com", 80)
            finally:
                await resolver.close()

        with pytest.raises(expected_type, match="Could not resolve") as raised:
            self._run(resolve())
        if error.errno != socket.EAI_AGAIN:
            assert not isinstance(raised.value, MediaFetchError)

    @patch("tensorrt_llm.inputs.media_io.socket.getaddrinfo", return_value=PUBLIC_DNS)
    def test_accepts_unicode_hostname_without_requests_url_parsing(self, _):
        class _FakeResponse:
            status = 200
            headers = {}
            content = _AsyncContent([b"ok"])

            async def __aenter__(self):
                return self

            async def __aexit__(self, *_):
                pass

            def raise_for_status(self):
                pass

        class _FakeSession:
            def __init__(self):
                self.urls = []

            def get(self, url, **kwargs):
                self.urls.append(url)
                return _FakeResponse()

        session = _FakeSession()
        with patch(
            "tensorrt_llm.inputs.media_io._get_aiohttp_session",
            new=AsyncMock(return_value=session),
        ):
            assert self._run(_safe_aiohttp_get("http://\u2615.example/item.bin")) == b"ok"
        assert session.urls == ["http://\u2615.example/item.bin"]

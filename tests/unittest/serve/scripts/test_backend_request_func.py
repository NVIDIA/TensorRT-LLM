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
"""Tests for the trust_env decision of the benchmark client sessions."""

import asyncio
import os
import urllib.request

import pytest

from tensorrt_llm.serve.scripts import backend_request_func as brf
from tensorrt_llm.serve.scripts.backend_request_func import env_configured

pytestmark = pytest.mark.cpu_only


@pytest.fixture
def netrc_path(monkeypatch, tmp_path):
    """Clear the proxy variables and point NETRC at a file that does not exist yet."""
    for name in list(os.environ):
        if name.lower().endswith("_proxy"):
            monkeypatch.delenv(name)
    # On macOS and Windows, getproxies() also reads the system proxy.
    monkeypatch.setattr(urllib.request, "getproxies", urllib.request.getproxies_environment)
    path = tmp_path / "netrc"
    monkeypatch.setenv("NETRC", str(path))
    return path


@pytest.mark.parametrize(
    "proxies,expected",
    [
        ({}, False),
        ({"HTTPS_PROXY": "http://proxy.internal:3128"}, True),
        # A redirect can leave the host in NO_PROXY for one that needs the proxy.
        ({"HTTP_PROXY": "http://proxy.internal:3128", "NO_PROXY": "127.0.0.1"}, True),
    ],
)
def test_proxy(netrc_path, monkeypatch, proxies, expected):
    for name, value in proxies.items():
        monkeypatch.setenv(name, value)
    assert env_configured() is expected


@pytest.mark.parametrize(
    "content,expected",
    [
        # A redirect can go to a host other than the benchmark host.
        ("machine bench.internal login user password secret\n", True),
        ("default login user password secret\n", True),
        ("", False),
        ("machine", False),
    ],
)
def test_netrc(netrc_path, content, expected):
    netrc_path.write_text(content)
    assert env_configured() is expected


@pytest.mark.parametrize("trust_env", [False, True])
@pytest.mark.parametrize(
    "request_func,path",
    [
        (brf.async_request_trt_llm, "generate_stream"),
        (brf.async_request_openai_completions, "v1/completions"),
        (brf.async_request_openai_chat_completions, "v1/chat/completions"),
    ],
)
def test_fallback_session_uses_the_decision(monkeypatch, request_func, path, trust_env):
    class SessionCreated(Exception):
        pass

    def fake_session(**kwargs):
        raise SessionCreated(kwargs["trust_env"])

    monkeypatch.setattr(brf, "env_configured", lambda: trust_env)
    monkeypatch.setattr(brf.aiohttp, "ClientSession", fake_session)
    monkeypatch.setattr(brf.aiohttp, "TCPConnector", lambda **kwargs: None)
    request = brf.RequestFuncInput(
        prompt="hi", api_url=f"http://127.0.0.1:8000/{path}", prompt_len=1, output_len=1, model="m"
    )
    with pytest.raises(SessionCreated) as created:
        asyncio.run(request_func(request))
    assert created.value.args == (trust_env,)

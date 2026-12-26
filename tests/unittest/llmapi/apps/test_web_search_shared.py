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
"""Offline tests for the endpoint-neutral web search core.

Web search is a server tool on every API that offers it, so the provider
selection, budget and result rendering are shared. These tests pin the parts
that no endpoint should have to reimplement.
"""

import asyncio
from types import SimpleNamespace

import pytest

from tensorrt_llm.serve.web_search import (
    SearchOutcome,
    WebSearchConfig,
    WebSearchResult,
    WebSearchSession,
    WebSearchToolSpec,
    load_web_search_config,
    resolve_web_search,
)

# The CPU-* CI stages run pytest with -m 'cpu_only'. Without this marker every
# test in the file is deselected, which pytest reports as exit code 5 and the
# stage reports as a failure.
pytestmark = pytest.mark.cpu_only


@pytest.fixture(autouse=True)
def _clear_env(monkeypatch):
    for name in list(os_environ_names()):
        monkeypatch.delenv(name, raising=False)


def os_environ_names():
    import os

    return [n for n in os.environ if n.startswith("TRTLLM_WEB_SEARCH")]


def _spec(**kwargs):
    kwargs.setdefault("name", "web_search")
    return WebSearchToolSpec(**kwargs)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


def test_disabled_by_default():
    assert load_web_search_config().enabled is False


def test_neutral_env_selects_the_provider(monkeypatch):
    monkeypatch.setenv("TRTLLM_WEB_SEARCH", "wikipedia")
    assert load_web_search_config().provider == "wikipedia"


def test_numeric_settings_are_read_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TRTLLM_WEB_SEARCH_MAX_RESULTS", "7")
    monkeypatch.setenv("TRTLLM_WEB_SEARCH_TIMEOUT_S", "0.25")
    monkeypatch.setenv("TRTLLM_WEB_SEARCH_MAX_USES", "3")
    monkeypatch.setenv("TRTLLM_WEB_SEARCH_RETRIES", "4")
    config = load_web_search_config()
    assert (config.max_results, config.timeout_s, config.max_uses, config.retries) == (
        7,
        0.25,
        3,
        4,
    )
    monkeypatch.setenv("TRTLLM_WEB_SEARCH_MAX_RESULTS", "11")
    assert load_web_search_config().max_results == 11


# ---------------------------------------------------------------------------
# Resolution, shared by every endpoint
# ---------------------------------------------------------------------------


def test_no_tool_means_no_config():
    config, error = resolve_web_search(None)
    assert config is None and error is None


def test_disabled_provider_is_an_error_not_a_silent_drop(monkeypatch):
    """Dropping it would let the model answer from memory as if it searched."""
    config, error = resolve_web_search(_spec())
    assert config is None
    assert "not supported by this server" in error


def test_enabled_provider_resolves(monkeypatch):
    monkeypatch.setenv("TRTLLM_WEB_SEARCH", "wikipedia")
    config, error = resolve_web_search(_spec())
    assert error is None
    assert config.provider == "wikipedia"


def test_client_may_lower_the_budget(monkeypatch):
    monkeypatch.setenv("TRTLLM_WEB_SEARCH", "wikipedia")
    monkeypatch.setenv("TRTLLM_WEB_SEARCH_MAX_USES", "5")
    config, _ = resolve_web_search(_spec(max_uses=2))
    assert config.max_uses == 2


def test_client_may_not_raise_the_budget(monkeypatch):
    """Otherwise a prompt could make the server issue unbounded traffic."""
    monkeypatch.setenv("TRTLLM_WEB_SEARCH", "wikipedia")
    monkeypatch.setenv("TRTLLM_WEB_SEARCH_MAX_USES", "5")
    config, _ = resolve_web_search(_spec(max_uses=500))
    assert config.max_uses == 5


def test_domain_filters_are_carried_through(monkeypatch):
    monkeypatch.setenv("TRTLLM_WEB_SEARCH", "wikipedia")
    config, _ = resolve_web_search(
        _spec(allowed_domains=["a.example"], blocked_domains=["b.example"])
    )
    assert config.allowed_domains == ("a.example",)
    assert config.blocked_domains == ("b.example",)


# ---------------------------------------------------------------------------
# The session: budget and failure handling
# ---------------------------------------------------------------------------


def _session(monkeypatch, results=None, error=None, max_uses=2):
    config = WebSearchConfig(provider="wikipedia", max_uses=max_uses)
    session = WebSearchSession(config)

    async def fake_run(query, cfg):
        if error is not None:
            from tensorrt_llm.serve.web_search import WebSearchError

            raise WebSearchError(error)
        return results or []

    monkeypatch.setattr("tensorrt_llm.serve.web_search.run_web_search", fake_run)
    return session


def test_session_counts_searches(monkeypatch):
    session = _session(monkeypatch, results=[WebSearchResult("u", "t")])
    asyncio.run(session.run("one"))
    assert session.searches_done == 1
    assert session.exhausted is False


def test_session_stops_at_the_budget(monkeypatch):
    session = _session(monkeypatch, results=[], max_uses=1)
    asyncio.run(session.run("one"))
    assert session.exhausted is True
    outcome = asyncio.run(session.run("two"))
    assert outcome.ok is False
    assert "budget" in outcome.error
    assert session.searches_done == 1


def test_session_reports_a_failure_rather_than_raising(monkeypatch):
    """A failed search should cost the turn, not the request."""
    session = _session(monkeypatch, error="provider exploded")
    outcome = asyncio.run(session.run("one"))
    assert outcome.ok is False
    assert "provider exploded" in outcome.as_model_text()


# ---------------------------------------------------------------------------
# What the model is shown
# ---------------------------------------------------------------------------


def test_results_render_for_the_model():
    outcome = SearchOutcome(
        query="trtllm", results=[WebSearchResult("https://x.example", "Title", "Snippet")]
    )
    text = outcome.as_model_text()
    assert "trtllm" in text and "https://x.example" in text and "Snippet" in text


def test_empty_results_say_so():
    assert "No results" in SearchOutcome(query="nothing").as_model_text()


# ---------------------------------------------------------------------------
# Routing model-emitted calls back to the right executor
# ---------------------------------------------------------------------------


def test_a_client_tool_named_web_search_is_not_captured_by_the_server():
    """Regression: routing must not depend on a name the client controls.

    split_web_search_calls decides whether a call runs here or goes back to
    the client by comparing the function name. If that name were the plain
    "web_search", a client that declares its own function tool by that name
    would have its call executed as a server-side search and never handed
    back - leaving the client waiting on a result that never arrives.
    """
    from tensorrt_llm.serve.responses_web_search import (
        WEB_SEARCH_FUNCTION_NAME,
        split_web_search_calls,
    )

    server_calls, client_calls = split_web_search_calls(
        [
            {"type": "function_call", "name": WEB_SEARCH_FUNCTION_NAME, "call_id": "a"},
            {"type": "function_call", "name": "web_search", "call_id": "b"},
        ]
    )

    assert [c["call_id"] for c in server_calls] == ["a"]
    assert [c["call_id"] for c in client_calls] == ["b"]


def test_the_internal_tool_name_is_one_a_client_cannot_declare():
    """The property the routing relies on, pinned directly."""
    from tensorrt_llm.serve.responses_web_search import (
        WEB_SEARCH_FUNCTION_NAME,
        WEB_SEARCH_PUBLIC_NAME,
    )

    assert WEB_SEARCH_FUNCTION_NAME != WEB_SEARCH_PUBLIC_NAME
    assert WEB_SEARCH_FUNCTION_NAME.startswith("__")


# ---------------------------------------------------------------------------
# Refusing a server tool this endpoint will not execute
# ---------------------------------------------------------------------------


def _web_search_tool():
    from types import SimpleNamespace

    return SimpleNamespace(type="web_search_20260209", name=None, filters=None, max_uses=None)


def test_no_web_search_tool_means_nothing_to_reject():
    from tensorrt_llm.serve.responses_web_search import web_search_rejection_reason

    assert web_search_rejection_reason(None) is None
    assert web_search_rejection_reason([]) is None


def test_web_search_without_a_provider_is_rejected_under_reject(monkeypatch):
    """TRTLLM_WEB_SEARCH_UNAVAILABLE=reject: a deployment whose clients drop the tool and retry.

    The client cannot tell an unsearched answer from a searched one; a 400
    tells it the model will not search.
    """
    monkeypatch.setenv("TRTLLM_WEB_SEARCH_UNAVAILABLE", "reject")
    from tensorrt_llm.serve.responses_web_search import web_search_rejection_reason

    reason = web_search_rejection_reason([_web_search_tool()])
    assert reason is not None
    assert "no web search provider" in reason


def test_a_configured_provider_is_still_rejected_until_the_loop_is_wired(monkeypatch):
    """Under reject, a configured provider whose search loop is not wired is named as such."""
    monkeypatch.setenv("TRTLLM_WEB_SEARCH_UNAVAILABLE", "reject")
    monkeypatch.setenv("TRTLLM_WEB_SEARCH", "wikipedia")
    from tensorrt_llm.serve.responses_web_search import web_search_rejection_reason

    reason = web_search_rejection_reason([_web_search_tool()])
    assert reason is not None
    assert "not wired" in reason


def test_a_real_request_carrying_web_search_is_recognised(monkeypatch):
    """Pins the shape the endpoint guard actually sees.

    The guard reads ``request.tools`` off a validated ResponsesRequest, not a
    hand-built stub, so the helper has to recognise whatever pydantic turns the
    client's ``{"type": "web_search"}`` into.
    """
    monkeypatch.setenv("TRTLLM_WEB_SEARCH_UNAVAILABLE", "reject")
    from tensorrt_llm.serve.openai_protocol import ResponsesRequest
    from tensorrt_llm.serve.responses_web_search import web_search_rejection_reason

    request = ResponsesRequest(model="m", input="hi", tools=[{"type": "web_search"}])
    assert web_search_rejection_reason(request.tools) is not None

    plain = ResponsesRequest(model="m", input="hi")
    assert web_search_rejection_reason(plain.tools) is None


@pytest.mark.parametrize(
    "tool, rejected",
    [
        ({"type": "web_search", "external_web_access": False}, False),
        (SimpleNamespace(type="web_search", external_web_access=False, filters=None), False),
        (SimpleNamespace(type="web_search", external_web_access=True, filters=None), True),
        ({"type": "web_search"}, True),
    ],
)
def test_web_search_is_accepted_only_without_external_access(monkeypatch, tool, rejected):
    monkeypatch.setenv("TRTLLM_WEB_SEARCH_UNAVAILABLE", "reject")
    from tensorrt_llm.serve.responses_web_search import web_search_rejection_reason

    reason = web_search_rejection_reason([tool])
    assert (reason is not None) == rejected
    if rejected:
        external = tool.get("external_web_access") if isinstance(tool, dict) else True
        assert f"tool type 'web_search', external_web_access={external!r}" in reason


@pytest.mark.parametrize("policy", [None, "", "ignore", " IGNORE "])
@pytest.mark.parametrize("provider", [None, "wikipedia"])
@pytest.mark.parametrize(
    "tool",
    [
        {"type": "web_search"},
        {"type": "web_search", "external_web_access": True},
        SimpleNamespace(type="web_search", external_web_access=True, filters=None),
    ],
)
def test_a_web_search_the_server_cannot_honour_is_served_by_default(
    monkeypatch, tool, provider, policy
):
    """Unset, blank or "ignore": clients that attach the tool to every request can use the server.

    The request is served instead of rejected, with or without a provider; the
    tool is not offered to the model (see the next test).
    """
    if policy is None:
        monkeypatch.delenv("TRTLLM_WEB_SEARCH_UNAVAILABLE", raising=False)
    else:
        monkeypatch.setenv("TRTLLM_WEB_SEARCH_UNAVAILABLE", policy)
    if provider:
        monkeypatch.setenv("TRTLLM_WEB_SEARCH", provider)
    from tensorrt_llm.serve.responses_web_search import web_search_rejection_reason

    assert web_search_rejection_reason([tool]) is None


def test_a_served_web_search_is_not_offered_to_the_model(monkeypatch):
    monkeypatch.delenv("TRTLLM_WEB_SEARCH_UNAVAILABLE", raising=False)
    from tensorrt_llm.serve.openai_protocol import ResponsesRequest
    from tensorrt_llm.serve.responses_utils import _get_chat_completion_function_tools
    from tensorrt_llm.serve.responses_web_search import web_search_rejection_reason

    request = ResponsesRequest(
        model="m",
        input="hi",
        tools=[
            {"type": "web_search", "external_web_access": True},
            {"type": "function", "name": "exec_command", "parameters": {"type": "object"}},
        ],
    )

    assert web_search_rejection_reason(request.tools) is None
    offered = [tool.function.name for tool in _get_chat_completion_function_tools(request.tools)]
    assert offered == ["exec_command"]


@pytest.mark.parametrize(
    "include",
    [
        ["web_search_call.action.sources"],
        ["web_search_call.results"],
        ["web_search_call.action.sources", "reasoning.encrypted_content"],
    ],
)
def test_a_served_web_search_accepts_the_include_values_of_the_tool(monkeypatch, include):
    """A client that sends the tool may also ask for its sources or results.

    Both values are in OpenAI's ``ResponseIncludable``. The Vercel AI SDK adds
    ``web_search_call.action.sources`` whenever an OpenAI web search tool is
    present, so refusing the value would answer such a request with a 400
    before the server could serve it.
    """
    monkeypatch.delenv("TRTLLM_WEB_SEARCH_UNAVAILABLE", raising=False)
    from tensorrt_llm.serve.openai_protocol import ResponsesRequest
    from tensorrt_llm.serve.responses_web_search import web_search_rejection_reason

    request = ResponsesRequest(
        model="m", input="hi", tools=[{"type": "web_search"}], include=include
    )

    assert request.include == include
    assert web_search_rejection_reason(request.tools) is None


@pytest.mark.parametrize("value", ["reject", " REJECT ", "drop"])
def test_reject_and_unknown_policies_reject(monkeypatch, value):
    """An explicit "reject" rejects, and so does an unknown value."""
    monkeypatch.setenv("TRTLLM_WEB_SEARCH_UNAVAILABLE", value)
    from tensorrt_llm.serve.responses_web_search import web_search_rejection_reason

    reason = web_search_rejection_reason([{"type": "web_search"}])
    assert reason is not None
    assert "no web search provider" in reason

#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
"""The gateway names each forwarded request, and signs the terminal it injects.

Pure stdlib, no cluster: ``upstream_head`` is a function of its inputs, and
``SSE_ROTATED`` is a constant. The request trace on the serving side
(tensorrt_llm/serve/request_trace.py) reads both, so what is pinned here is
the contract between the two files.
"""

import importlib.util
import json
import os
from types import SimpleNamespace

GATEWAY_PY = os.path.join(
    os.path.abspath(
        os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "..",
            "..",
            "..",
            "..",
            "examples",
            "serve",
            "large_scale_serving",
        )
    ),
    "gateway.py",
)
SPEC = importlib.util.spec_from_file_location("gw_identity_under_test", GATEWAY_PY)
gw = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(gw)

BACKEND = SimpleNamespace(host="10.0.0.7", port=8200, url="http://10.0.0.7:8200", job_id="job7")


def _head_lines(trace):
    head = gw.Gateway.__new__(gw.Gateway).upstream_head(
        BACKEND, "POST", "/v1/responses", [("content-type", "application/json")], "linj", trace
    )
    return head.decode("latin-1").split("\r\n")


def test_request_id_and_attempt_are_forwarded():
    trace = gw.RequestTrace()
    lines = _head_lines(trace)
    assert "X-Gateway-Request-Id: %s" % trace.rid in lines
    assert "X-Gateway-Attempt: 1" in lines
    assert "X-Gateway-User: linj" in lines
    assert "content-type: application/json" in lines


def test_a_retry_counts_up():
    trace = gw.RequestTrace()
    trace.attempt += 1
    assert "X-Gateway-Attempt: 2" in _head_lines(trace)


def test_without_a_trace_the_head_is_as_before():
    head = gw.Gateway.__new__(gw.Gateway).upstream_head(BACKEND, "GET", "/v1/models", [], "linj")
    assert b"X-Gateway-Request-Id" not in head
    assert b"X-Gateway-Attempt" not in head


def test_the_injected_terminal_says_it_is_the_gateways():
    frame = gw.SSE_ROTATED.decode("utf-8")
    assert frame.startswith("event: error\n")
    data = json.loads(frame.split("\n")[1][len("data: ") :])
    assert data["type"] == "error"
    assert data["error"]["source"] == "gateway"
    assert data["error"]["code"] == "backend_rotated"
    assert data["error"]["type"] == "overloaded_error"


def test_client_copies_of_the_gateway_identity_are_stripped():
    trace = gw.RequestTrace()
    head = gw.Gateway.__new__(gw.Gateway).upstream_head(
        BACKEND,
        "POST",
        "/v1/responses",
        [
            ("X-Gateway-Request-Id", "forged"),
            ("x-gateway-attempt", "9"),
            ("X-Gateway-User", "someone-else"),
            ("content-type", "application/json"),
        ],
        "alice",
        trace,
    )
    lines = head.decode("latin-1").split("\r\n")
    assert [line for line in lines if line.lower().startswith("x-gateway-request-id:")] == [
        "X-Gateway-Request-Id: %s" % trace.rid
    ]
    assert [line for line in lines if line.lower().startswith("x-gateway-attempt:")] == [
        "X-Gateway-Attempt: 1"
    ]
    assert [line for line in lines if line.lower().startswith("x-gateway-user:")] == [
        "X-Gateway-User: alice"
    ]
    assert "content-type: application/json" in lines


# The worker never sees the gateway's SSE_ROTATED frame (it is written after the backend is gone), so
# the request trace does not look for it; gateway-ended requests are found by joining
# gateway.request_id to the gateway access log, whose status ends in "!".

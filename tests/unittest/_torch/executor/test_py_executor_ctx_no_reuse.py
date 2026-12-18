# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""TRTLLM_KV_POOL_CTX_NO_REUSE (PyExecutor._reject_connector_prefix_without_block_reuse), on CPU: a KV connector on
KVCacheManagerV2 with block reuse off is refused as before unless the switch is on, and with it on only where the
context attention reads the served prefix from its pages (chunked prefill, not MLA); block reuse on is never refused."""

from types import SimpleNamespace

import pytest

import tensorrt_llm._torch.pyexecutor.py_executor as pe

check = pe.PyExecutor._reject_connector_prefix_without_block_reuse
REUSE_OFF = SimpleNamespace(enable_block_reuse=False)
CHUNKED = SimpleNamespace(
    chunked_prefill=True, cache_reuse=False, has_speculative_draft_tokens=True
)
UNCHUNKED = SimpleNamespace(
    chunked_prefill=False, cache_reuse=False, has_speculative_draft_tokens=True
)


@pytest.mark.parametrize("env", [{}, {pe.CTX_NO_REUSE_ENV: "1"}])
def test_block_reuse_on_is_never_refused(env):
    check(SimpleNamespace(enable_block_reuse=True), UNCHUNKED, True, environ=env)
    check(SimpleNamespace(), None, False, environ=env)  # a manager without the attribute: reuse on


@pytest.mark.parametrize("env", [{}, {pe.CTX_NO_REUSE_ENV: "0"}])
def test_block_reuse_off_is_refused_without_the_switch_even_with_chunked_prefill(env):
    with pytest.raises(NotImplementedError, match="block reuse disabled"):
        check(REUSE_OFF, CHUNKED, False, environ=env)


def test_the_switch_allows_block_reuse_off_under_chunked_prefill():
    check(REUSE_OFF, CHUNKED, False, environ={pe.CTX_NO_REUSE_ENV: "1"})


@pytest.mark.parametrize(
    "features, mla, why",
    [
        (UNCHUNKED, False, "chunked prefill is off"),
        (CHUNKED, True, "MLA"),
        (None, False, "no attention runtime features"),
    ],
)
def test_the_switch_still_refuses_where_the_prefix_is_not_read_from_its_pages(features, mla, why):
    with pytest.raises(NotImplementedError, match="block reuse disabled") as err:
        check(REUSE_OFF, features, mla, environ={pe.CTX_NO_REUSE_ENV: "1"})
    assert why in str(err.value) and pe.CTX_NO_REUSE_ENV in str(err.value)


def test_a_bad_switch_value_is_refused():
    with pytest.raises(ValueError, match=pe.CTX_NO_REUSE_ENV):
        check(REUSE_OFF, CHUNKED, False, environ={pe.CTX_NO_REUSE_ENV: "yes"})

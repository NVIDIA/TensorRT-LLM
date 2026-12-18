# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""TRTLLM_KV_POOL_CTX_NO_REUSE and KvCacheConfig's SWA endpoint rewind check, on CPU: block reuse off with a positive
block_reuse_config.swa_endpoint_rewind_tokens is refused as before without the switch and allowed with it (the
unified pool's connector reads the rewind for its window rewind tail; the KV cache manager ignores it with reuse
off); reuse on is unchanged either way."""

import pytest

from tensorrt_llm.llmapi.llm_args import BlockReuseConfig, KvCacheConfig

if not hasattr(
    KvCacheConfig, "model_fields"
):  # a CPU harness that stubs llm_args: the full CPU suite runs these
    pytest.skip(
        "needs the real tensorrt_llm.llmapi.llm_args (pydantic): the image's CPU suite",
        allow_module_level=True,
    )

ENV = "TRTLLM_KV_POOL_CTX_NO_REUSE"


def _config(reuse: bool, rewind: int = 1024) -> KvCacheConfig:
    return KvCacheConfig(
        enable_block_reuse=reuse,
        use_kv_cache_manager_v2=True,
        block_reuse_config=BlockReuseConfig(
            policy="all_reusable", swa_endpoint_rewind_tokens=rewind
        ),
    )


@pytest.mark.parametrize("value", [None, "0"])
def test_reuse_off_with_a_rewind_is_refused_without_the_switch(monkeypatch, value):
    if value is None:
        monkeypatch.delenv(ENV, raising=False)
    else:
        monkeypatch.setenv(ENV, value)
    with pytest.raises(
        ValueError, match="swa_endpoint_rewind_tokens requires kv_cache_config.enable_block_reuse"
    ):
        _config(reuse=False)


def test_the_switch_keeps_the_rewind_with_reuse_off(monkeypatch):
    monkeypatch.setenv(ENV, "1")
    config = _config(reuse=False)
    assert (
        config.enable_block_reuse is False
        and config.block_reuse_config.swa_endpoint_rewind_tokens == 1024
    )


@pytest.mark.parametrize("value", [None, "1"])
def test_reuse_on_and_a_zero_rewind_are_unchanged(monkeypatch, value):
    if value is None:
        monkeypatch.delenv(ENV, raising=False)
    else:
        monkeypatch.setenv(ENV, value)
    assert _config(reuse=True).block_reuse_config.swa_endpoint_rewind_tokens == 1024
    assert _config(reuse=False, rewind=0).enable_block_reuse is False

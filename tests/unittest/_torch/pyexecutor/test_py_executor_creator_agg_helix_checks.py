# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Aggregated Helix startup checks that run before the model weights load."""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from transformers import LlamaConfig

from tensorrt_llm._torch.attention.backends import utils as backend_utils
from tensorrt_llm._torch.pyexecutor import py_executor_creator
from tensorrt_llm._torch.pyexecutor.py_executor_creator import _validate_agg_helix_args
from tensorrt_llm.llmapi.llm_args import KvCacheConfig, MTPDecodingConfig, TorchLlmArgs

pytestmark = pytest.mark.cpu_only


def _args(**overrides: object) -> SimpleNamespace:
    args = dict(
        sparse_attention_config=None,
        enable_chunked_prefill=True,
        kv_cache_config=SimpleNamespace(use_kv_cache_manager_v2=True),
    )
    args.update(overrides)
    return SimpleNamespace(**args)


@pytest.mark.parametrize(
    ("sm_version", "overrides", "error"),
    [
        (90, {}, "SM100 or newer"),
        (100, {"sparse_attention_config": SimpleNamespace(algorithm="dsa")}, "dense MLA only"),
        (
            100,
            {"sparse_attention_config": SimpleNamespace(algorithm="skip_softmax")},
            "including skip_softmax",
        ),
        (100, {"enable_chunked_prefill": False}, "requires chunked prefill"),
        (
            100,
            {"kv_cache_config": SimpleNamespace(use_kv_cache_manager_v2=False)},
            "requires KVCacheManagerV2",
        ),
    ],
    ids=["pre_sm100", "sparse", "sparse_skip_softmax", "no_chunked_prefill", "kv_cache_manager_v1"],
)
def test_agg_helix_args_rejected_before_model_load(
    sm_version: int, overrides: dict[str, object], error: str
) -> None:
    with patch.object(py_executor_creator, "get_sm_version", return_value=sm_version):
        with pytest.raises((NotImplementedError, ValueError), match=error):
            _validate_agg_helix_args(_args(**overrides))


@pytest.mark.parametrize("use_kv_cache_manager_v2", [True, "auto"])
def test_agg_helix_args_accepted(use_kv_cache_manager_v2: bool | str) -> None:
    kv_cache_config = SimpleNamespace(use_kv_cache_manager_v2=use_kv_cache_manager_v2)
    with patch.object(py_executor_creator, "get_sm_version", return_value=100):
        _validate_agg_helix_args(_args(kv_cache_config=kv_cache_config))


@pytest.mark.skipif(
    not backend_utils.IS_FLASHINFER_AVAILABLE, reason="Requires the FlashInfer attention backend"
)
@pytest.mark.parametrize("mode,backend", [("beam", "flashinfer"), ("speculative", "FlashInfer")])
def test_flashinfer_helix_rejected_before_model_preparation(
    mode: str, backend: str, tmp_path
) -> None:
    LlamaConfig().save_pretrained(tmp_path)
    args = TorchLlmArgs(
        model=str(tmp_path),
        attn_backend=backend,
        context_parallel_size=2,
        cp_config={"cp_type": "HELIX", "tokens_per_block": 32},
        kv_cache_config=KvCacheConfig(tokens_per_block=32),
        max_beam_width=2 if mode == "beam" else 1,
        speculative_config=(MTPDecodingConfig(max_draft_len=1) if mode == "speculative" else None),
    )
    with (
        patch.object(
            py_executor_creator,
            "_load_config_and_create_checkpoint_loader",
            return_value=(args, Mock(), True),
        ),
        patch.object(
            py_executor_creator,
            "get_guided_decoding_config",
            side_effect=RuntimeError("model preparation reached"),
        ) as prepare,
    ):
        with pytest.raises(ValueError, match="FlashInfer HELIX generation"):
            py_executor_creator._create_py_executor_impl(args, Mock(), [])
    prepare.assert_not_called()


@pytest.mark.parametrize(
    "backend,cp_size,beam_width,available",
    [
        ("FLASHINFER", 1, 2, True),
        ("TRTLLM", 2, 2, True),
        ("FLASHINFER", 2, 1, True),
        ("FLASHINFER", 2, 2, False),
    ],
    ids=["no-helix", "trtllm", "single-beam", "unavailable-fallback"],
)
def test_flashinfer_helix_startup_guard_keeps_supported_paths(
    backend: str,
    cp_size: int,
    beam_width: int,
    available: bool,
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    LlamaConfig().save_pretrained(tmp_path)
    args = TorchLlmArgs(
        model=str(tmp_path),
        attn_backend=backend,
        context_parallel_size=cp_size,
        cp_config=({"cp_type": "HELIX", "tokens_per_block": 32} if cp_size > 1 else None),
        kv_cache_config=KvCacheConfig(tokens_per_block=32),
        max_beam_width=beam_width,
    )
    if not available:
        monkeypatch.setattr(py_executor_creator, "IS_FLASHINFER_AVAILABLE", False)
        monkeypatch.delattr(py_executor_creator, "FlashInferAttention", raising=False)
    with (
        patch.object(backend_utils, "IS_FLASHINFER_AVAILABLE", available),
        patch.object(
            py_executor_creator,
            "_load_config_and_create_checkpoint_loader",
            return_value=(args, Mock(), True),
        ),
        patch.object(
            py_executor_creator,
            "get_guided_decoding_config",
            side_effect=RuntimeError("model preparation reached"),
        ),
    ):
        with pytest.raises(RuntimeError, match="model preparation reached"):
            py_executor_creator._create_py_executor_impl(args, Mock(), [])

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The sharded head selects the latent chunk map for its cuBLAS runtime without a GPU."""

import ctypes
import importlib
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.cpu_only


@pytest.mark.parametrize(
    "version,expected_bounds",
    [(130800, (28,)), (131000, ())],
    ids=["cublas-13.8", "cublas-13.10"],
)
def test_latent_split_tracks_the_cublas_runtime(
    monkeypatch: pytest.MonkeyPatch, version: int, expected_bounds: tuple[int, ...]
) -> None:
    head_shard = importlib.import_module(
        "tensorrt_llm._torch.modeling_v2.models.kimi_k31."
        "kimi_k31_pro_mxfp4__sm_103__tep.ops.moe.moe_head_shard"
    )

    def get_version() -> int:
        return version

    def load_library(_name: str) -> SimpleNamespace:
        return SimpleNamespace(cublasLtGetVersion=get_version)

    try:
        with monkeypatch.context() as loader_patch:
            loader_patch.setattr(ctypes, "CDLL", load_library)
            importlib.reload(head_shard)
            for rows in (33, 48):
                config = head_shard.shard_config(rows)
                assert config is not None
                assert config[2] == expected_bounds
                assert config[3] == (19, 38)
            for rows, unchanged_bounds in ((49, ()), (96, (28,)), (97, ())):
                config = head_shard.shard_config(rows)
                assert config is not None
                assert config[2] == unchanged_bounds
            assert head_shard.shard_config(32) is None
    finally:
        importlib.reload(head_shard)

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Lightweight CPU test bootstrap for tensorrt_llm.serve.grpc_frontend unit tests."""

from __future__ import annotations

import importlib.util
import os
import sys
import types
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[4])
_PKG_DIR = os.path.join(_REPO_ROOT, "tensorrt_llm")
if "tensorrt_llm" not in sys.modules:
    _pkg = types.ModuleType("tensorrt_llm")
    _pkg.__path__ = [_PKG_DIR]
    _pkg.__version__ = "0.0.0-cpu-test"
    sys.modules["tensorrt_llm"] = _pkg


def _load_grpc_client_conftest() -> types.ModuleType:
    name = "_trtllm_engine_grpc_client_conftest"
    if name in sys.modules:
        return sys.modules[name]
    path = Path(__file__).resolve().parents[2] / "llmapi" / "engine_client" / "grpc" / "conftest.py"
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


_client_conftest = _load_grpc_client_conftest()
MockEngineGrpcServer = _client_conftest.MockEngineGrpcServer
MockTokenizer = _client_conftest.MockTokenizer
make_full_capabilities = _client_conftest.make_full_capabilities

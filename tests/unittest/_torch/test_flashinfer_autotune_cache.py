# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The per-rank FlashInfer autotune cache file: what each ``autotune`` call hands FlashInfer."""

import sys
import types

import pytest

from tensorrt_llm._torch import flashinfer_autotune_cache as fac

pytestmark = pytest.mark.cpu_only


@pytest.fixture
def calls(monkeypatch):
    seen = []
    fake = types.ModuleType("flashinfer")
    fake.autotune = lambda tune_mode=True, cache=None, *a, **k: seen.append((tune_mode, cache, k))
    monkeypatch.setitem(sys.modules, "flashinfer", fake)
    monkeypatch.setattr(fac, "mpi_rank", lambda: 3)
    monkeypatch.setattr(fac, "_STATE", {"loaded": None, "logged": False, "bundled": None})
    monkeypatch.setattr(fac, "_RANK_FILES", {})
    for env in (fac.CACHE_DIR_ENV, fac.FROZEN_ENV):
        monkeypatch.delenv(env, raising=False)
    return seen


def test_learning_mode_tunes_into_this_ranks_file(calls, monkeypatch, tmp_path):
    monkeypatch.setenv(fac.CACHE_DIR_ENV, str(tmp_path))
    fac.autotune(tune_mode=True)
    fac.autotune(tune_mode=True)
    path = str(tmp_path / "rank3.json")
    assert calls == [(True, path, {}), (True, path, {})]


def test_frozen_mode_loads_the_file_once_and_never_tunes(calls, monkeypatch, tmp_path):
    monkeypatch.setenv(fac.CACHE_DIR_ENV, str(tmp_path))
    monkeypatch.setenv(fac.FROZEN_ENV, "1")
    fac.autotune(tune_mode=True)
    fac.autotune(tune_mode=True)
    fac.autotune(tune_mode=False, skip_ops="mxfp8_gemm")
    path = str(tmp_path / "rank3.json")
    assert calls == [
        (False, path, {}),
        (False, None, {}),
        (False, None, {"skip_ops": "mxfp8_gemm"}),
    ]

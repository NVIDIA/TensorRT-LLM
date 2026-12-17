# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The MSA v1 JIT helpers that need no GPU: the cache root and the atomic publication of generated files."""

import threading
from pathlib import Path

import pytest
from msa_v1_q8kv4 import _build_utils
from msa_v1_q8kv4.attention.decode.q8kv4 import jit as attention_jit
from msa_v1_q8kv4.indexer.decode.q8kv4 import jit as indexer_jit

pytestmark = pytest.mark.cpu_only

_TIMEOUT_S = 10


def test_the_cache_root_follows_torch_extensions_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(tmp_path))
    root = _build_utils.cache_root()
    assert root == tmp_path / "mv2_m31_msa_v1"
    assert root.is_dir()


@pytest.mark.parametrize("jit", [attention_jit, indexer_jit], ids=["attention", "indexer"])
def test_generated_files_are_published_whole(tmp_path: Path, jit):
    path = tmp_path / "kernel.cu"
    jit._write_text_if_changed(path, "first")
    mtime = path.stat().st_mtime_ns
    jit._write_text_if_changed(path, "first")
    assert path.stat().st_mtime_ns == mtime
    jit._write_text_if_changed(path, "second")
    assert path.read_text() == "second"
    assert [p.name for p in tmp_path.iterdir()] == ["kernel.cu"]


@pytest.mark.parametrize("jit", [attention_jit, indexer_jit], ids=["attention", "indexer"])
def test_readers_see_the_old_file_until_publication(tmp_path: Path, monkeypatch, jit):
    path = tmp_path / "kernel.cu"
    jit._write_text_if_changed(path, "first")

    replace = jit.os.replace
    staged = threading.Event()
    publish = threading.Event()

    def paused_replace(source, destination):
        staged.set()
        assert publish.wait(_TIMEOUT_S)
        replace(source, destination)

    monkeypatch.setattr(jit.os, "replace", paused_replace)
    writer = threading.Thread(target=jit._write_text_if_changed, args=(path, "second"))
    writer.start()
    try:
        # The writer stages the new content and stops before publishing it.
        assert staged.wait(_TIMEOUT_S)
        assert path.read_text() == "first"
    finally:
        publish.set()
        writer.join(_TIMEOUT_S)
    assert not writer.is_alive()
    assert path.read_text() == "second"

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The DEP megakernel builder's prebuilt directory (``mk/build.py``) on the host only.

``mk/build.py`` is loaded from its file with the retired-variable helper loaded from its own
file. The tests pin:

* without ``MUSESPARK_OPEN_DEP_MK_EXT_DIR`` no prebuilt library is looked up;
* a library of this tree's key is loaded from the directory;
* a directory that holds no library of this tree's key raises, naming the key the sources give
  and the keys the directory holds, and saying the libraries must be built from this tree;
* the retired ``MUSESPARK_OPEN_DEP_MK_EXT_REQUIRE`` raises and names the directory variable;
* the key covers every source and header byte.
"""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu_only

_ROOT = Path(__file__).resolve().parents[7]
_MK_DIR = (
    _ROOT / "tensorrt_llm/_torch/_experimental/modeling_v2/models/musespark_open"
    "/muse_spark_open_816b_a42b_nvfp4__sm_107__dep/mk"
)
_RETIRED = "tensorrt_llm._torch.retired_env"


def _file_module(name: str, path: Path) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


RETIRED_ENV = _file_module(_RETIRED, _ROOT / "tensorrt_llm/_torch/retired_env.py")


def _load_build() -> types.ModuleType:
    saved = sys.modules.get(_RETIRED)
    sys.modules[_RETIRED] = RETIRED_ENV
    try:
        return _file_module("_dep_mk_build_under_test", _MK_DIR / "build.py")
    finally:
        if saved is None:
            sys.modules.pop(_RETIRED, None)
        else:
            sys.modules[_RETIRED] = saved


BUILD = _load_build()
NAME = BUILD.extension_name("glue", "lean", "107a")
GLUE = [_MK_DIR / "glue" / "glue.cu"]


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv(BUILD.PREBUILT_ENV, raising=False)
    for name in BUILD.RETIRED_ENVS:
        monkeypatch.delenv(name, raising=False)


def test_without_the_directory_nothing_is_looked_up():
    assert BUILD._prebuilt(NAME, "0123456789abcdef") is None


def test_a_library_of_this_key_is_loaded_from_the_directory(monkeypatch, tmp_path):
    key = BUILD.library_key(GLUE, "lean", "107a")
    library = tmp_path / f"{NAME}-{key}.so"
    library.write_bytes(b"")
    monkeypatch.setenv(BUILD.PREBUILT_ENV, str(tmp_path))
    assert BUILD._prebuilt(NAME, key) == library


@pytest.mark.parametrize("held", [[], ["aaaaaaaaaaaaaaaa", "bbbbbbbbbbbbbbbb"]])
def test_a_directory_without_this_key_names_the_expected_key(monkeypatch, tmp_path, held):
    key = BUILD.library_key(GLUE, "lean", "107a")
    for other in held:
        (tmp_path / f"{NAME}-{other}.so").write_bytes(b"")
    (tmp_path / f"{BUILD.extension_name('glue', 'check', '107a')}-cccccccccccccccc.so").write_bytes(
        b""
    )
    monkeypatch.setenv(BUILD.PREBUILT_ENV, str(tmp_path))
    with pytest.raises(RuntimeError) as err:
        BUILD._prebuilt(NAME, key)
    message = str(err.value)
    assert f"library key {key}" in message
    assert "must be built from this tree" in message
    if held:
        assert f"holds the keys {', '.join(held)}." in message
    else:
        assert f"holds no {NAME} library." in message
    assert "cccccccccccccccc" not in message


def test_the_retired_require_switch_raises(monkeypatch):
    monkeypatch.setenv("MUSESPARK_OPEN_DEP_MK_EXT_REQUIRE", "1")
    with pytest.raises(
        RETIRED_ENV.RetiredEnvError,
        match="MUSESPARK_OPEN_DEP_MK_EXT_REQUIRE is retired: use MUSESPARK_OPEN_DEP_MK_EXT_DIR",
    ):
        BUILD._prebuilt(NAME, "0123456789abcdef")


def test_the_key_covers_every_source_and_header_byte(tmp_path):
    source = tmp_path / "glue.cu"
    source.write_bytes((_MK_DIR / "glue" / "glue.cu").read_bytes())
    key = BUILD.library_key([source], "lean", "107a")
    assert key == BUILD.library_key(GLUE, "lean", "107a")
    assert key != BUILD.library_key([source], "check", "107a")
    source.write_bytes(source.read_bytes() + b"\n")
    assert key != BUILD.library_key([source], "lean", "107a")

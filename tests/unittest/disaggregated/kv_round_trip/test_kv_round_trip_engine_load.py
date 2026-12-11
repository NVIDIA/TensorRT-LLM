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
"""The return path engine library is the prebuilt file of the package, and anything else refuses at start.

The return path transport opens ``tensorrt_llm/libs/libtensorrt_llm_kv_round_trip_return.so`` and nothing else: there is
no compile path. A missing file, a file that is not a shared library, a library without the return path symbols, of
another ABI version or of the other build kind (host vs device), and a missing libzmq all raise ``ReturnPathLoadError``
when the Return path transport is built at executor start. Stub libraries are compiled with the host C++ compiler.
"""

import os
import subprocess

import pytest
import return_path_fakes as P

pytestmark = pytest.mark.cpu_only

return_path_native = P.return_path_native
transport_return_path = P.transport_return_path
needs_cxx = pytest.mark.skipif(P.HOST_CXX is None, reason="needs a host C++ compiler")


def _stub(tmp_path, name: str, body: str) -> str:
    """A shared library from the C source ``body``."""
    src = tmp_path / f"{name}.c"
    src.write_text(body)
    out = str(tmp_path / f"{name}.so")
    subprocess.run(
        [P.HOST_CXX, "-x", "c", "-shared", "-fPIC", "-o", out, str(src)],
        check=True,
        capture_output=True,
    )
    return out


def _abi(version: int, with_cuda: int) -> str:
    return (
        f"int return_path_version(void) {{ return {version}; }}\n"
        f"int return_path_with_cuda(void) {{ return {with_cuda}; }}\n"
    )


@pytest.fixture
def libs_dir(tmp_path, monkeypatch):
    """A package directory of its own: ``library_path()`` points into ``tmp_path/libs``."""
    monkeypatch.setattr(return_path_native, "_PACKAGE_DIR", str(tmp_path))
    (tmp_path / "libs").mkdir()
    return tmp_path / "libs"


@pytest.fixture(autouse=True)
def _no_host_library():
    old = return_path_native._host_library
    return_path_native.use_host_library(None)
    yield
    return_path_native.use_host_library(old)


def _process_transport():
    """The return path transport as ``create_return_path_transport`` builds it (device engine, no injected roles)."""
    return transport_return_path.ReturnPathProcessTransport(
        instance_name="i", instance_rank=0, device_id=0
    )


def test_the_library_is_the_fixed_file_of_the_package():
    round_trip_dir = os.path.dirname(os.path.abspath(return_path_native.__file__))
    package = os.path.abspath(os.path.join(round_trip_dir, *[os.pardir] * 4))
    assert os.path.basename(package) == "tensorrt_llm"
    assert return_path_native.library_path() == os.path.join(
        package, "libs", "libtensorrt_llm_kv_round_trip_return.so"
    )
    assert return_path_native.LIBRARY_NAME == "libtensorrt_llm_kv_round_trip_return.so"


def test_there_is_no_compile_path():
    for name in ("subprocess", "_compile", "_nvcc", "_build_dir", "ReturnPathBuildError"):
        assert not hasattr(return_path_native, name), name


def test_a_missing_library_refuses_the_return_path_transport_at_start(libs_dir, monkeypatch):
    with pytest.raises(return_path_native.ReturnPathLoadError, match="which is missing"):
        _process_transport()
    monkeypatch.setattr(transport_return_path, "check_pools_exportable", lambda sender: None)
    with pytest.raises(return_path_native.ReturnPathLoadError, match="which is missing"):
        transport_return_path.create_return_path_transport(device_id=0)


def test_a_file_that_is_not_a_library_refuses(libs_dir):
    (libs_dir / return_path_native.LIBRARY_NAME).write_bytes(b"not an ELF file")
    with pytest.raises(
        return_path_native.ReturnPathLoadError,
        match="does not load or is not the return path engine",
    ):
        _process_transport()


@needs_cxx
def test_a_library_without_the_return_path_symbols_refuses(tmp_path, libs_dir):
    os.replace(
        _stub(tmp_path, "other", "int other(void) { return 0; }\n"),
        libs_dir / return_path_native.LIBRARY_NAME,
    )
    with pytest.raises(
        return_path_native.ReturnPathLoadError, match="is not the return path engine"
    ):
        _process_transport()


@needs_cxx
def test_a_library_missing_one_entry_point_refuses(tmp_path, libs_dir):
    os.replace(
        _stub(tmp_path, "partial", _abi(return_path_native.ABI_VERSION, 1)),
        libs_dir / return_path_native.LIBRARY_NAME,
    )
    with pytest.raises(return_path_native.ReturnPathLoadError, match="lacks a symbol"):
        _process_transport()


@needs_cxx
def test_a_library_of_another_abi_version_refuses(tmp_path, libs_dir):
    os.replace(
        _stub(tmp_path, "old", _abi(return_path_native.ABI_VERSION - 1, 1)),
        libs_dir / return_path_native.LIBRARY_NAME,
    )
    with pytest.raises(
        return_path_native.ReturnPathLoadError,
        match=f"ABI version {return_path_native.ABI_VERSION - 1}",
    ):
        _process_transport()


@needs_cxx
def test_a_host_build_in_place_of_the_device_library_refuses(tmp_path, libs_dir):
    os.replace(
        _stub(tmp_path, "host", _abi(return_path_native.ABI_VERSION, 0)),
        libs_dir / return_path_native.LIBRARY_NAME,
    )
    with pytest.raises(return_path_native.ReturnPathLoadError, match="is not a device build"):
        _process_transport()


def test_the_host_build_needs_a_registered_library():
    with pytest.raises(
        return_path_native.ReturnPathLoadError, match="no host test engine library registered"
    ):
        return_path_native.load(False)


@needs_cxx
def test_a_device_build_registered_as_the_host_library_refuses(tmp_path):
    return_path_native.use_host_library(
        _stub(tmp_path, "dev", _abi(return_path_native.ABI_VERSION, 1))
    )
    with pytest.raises(return_path_native.ReturnPathLoadError, match="is not a host build"):
        return_path_native.load(False)


@P.ENGINE_SKIP
def test_a_missing_libzmq_refuses(tmp_path, monkeypatch):
    engine = P.build_host_engine(str(tmp_path), testing=False)
    monkeypatch.setattr(
        return_path_native, "zmq_library", lambda: str(tmp_path / "libzmq-missing.so")
    )
    return_path_native.use_host_library(engine)
    with pytest.raises(return_path_native.ReturnPathLoadError, match="need libzmq"):
        return_path_native.load(False)
    monkeypatch.undo()
    return_path_native.use_host_library(engine)
    lib = return_path_native.load(False)
    assert (
        lib.return_path_version() == return_path_native.ABI_VERSION
        and lib.return_path_with_cuda() == 0
    )
    assert not hasattr(
        lib, "return_path_test_set_fault"
    )  # the fault hooks are in the testing build only

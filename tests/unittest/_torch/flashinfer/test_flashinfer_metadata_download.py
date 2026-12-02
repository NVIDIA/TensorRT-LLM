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

import builtins
import hashlib
import inspect
import multiprocessing
import os
import sys
import threading
import weakref
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from functools import partial
from pathlib import Path
from queue import Queue
from types import SimpleNamespace
from typing import IO, Any, cast

import flashinfer
import pytest

from tensorrt_llm._torch import flashinfer_utils
from tensorrt_llm._torch.flashinfer_metadata import install_fmha_metadata_lock_timeout

pytestmark = pytest.mark.cpu_only


class _MetadataHttpBody:
    def __init__(self, data: bytes, chunks: Callable[[], Iterator[bytes]] | None) -> None:
        self.data = data
        self.chunks = chunks

    def stream(self, *args: object, **kwargs: object) -> Iterator[bytes]:
        if self.chunks is None:
            yield self.data
        else:
            yield from self.chunks()

    def close(self) -> None:
        pass

    def release_conn(self) -> None:
        pass


@pytest.fixture
def flashinfer_metadata(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> Iterator[SimpleNamespace]:
    import flashinfer
    import requests
    import urllib3
    from flashinfer.artifacts import ArtifactPath, CheckSumHash
    from flashinfer.jit import cubin_loader, env
    from flashinfer.jit.attention import modules

    root = tmp_path / "artifacts"
    prefix = "test/fmha"
    header = root / prefix / "include" / "flashInferMetaInfo.h"
    checksum = root / prefix / "checksums.txt"
    header.parent.mkdir(parents=True)
    content = b"test metadata\n"
    checksums = f"{hashlib.sha256(content).hexdigest()}  include/{header.name}\n".encode()
    state = SimpleNamespace(
        root=root,
        header=header,
        checksum=checksum,
        content=content,
        header_sha256=hashlib.sha256(content).hexdigest(),
        header_url=f"https://example.com/{prefix}/include/{header.name}",
        checksums=checksums,
        requests=[],
        responses=[],
        reads=[],
        preparations=[],
        module=object(),
        checksum_response=lambda: checksums,
        header_response=lambda: content,
        checksum_stream=None,
        header_stream=None,
        header_status=200,
        response_type=requests.Response,
    )
    monkeypatch.setattr(ArtifactPath, "TRTLLM_GEN_FMHA", prefix)
    monkeypatch.setattr(CheckSumHash, "TRTLLM_GEN_FMHA", hashlib.sha256(checksums).hexdigest())
    monkeypatch.setattr(env, "FLASHINFER_CUBIN_DIR", root)
    monkeypatch.setattr(cubin_loader, "FLASHINFER_CUBIN_DIR", root)
    monkeypatch.setattr(cubin_loader, "FLASHINFER_CUBINS_REPOSITORY", "https://example.com")
    monkeypatch.delenv("FLASHINFER_NO_DOWNLOAD", raising=False)
    monkeypatch.delenv("FLASHINFER_CUBIN_CHECKSUM_DISABLED", raising=False)

    def response_body(pool: object, method: str, url: str, **kwargs: object) -> _MetadataHttpBody:
        source = url if url.startswith("https://") else f"https://example.com{url}"
        state.requests.append(source)
        if source.endswith(f"/{prefix}/checksums.txt"):
            data = state.checksum_response()
            stream = state.checksum_stream
            status = 200
        else:
            assert source.endswith(f"/{prefix}/include/{header.name}")
            data = state.header_response()
            stream = state.header_stream
            status = state.header_status

        result = _MetadataHttpBody(data, stream)
        result.status = status
        result.headers = {}
        result.reason = ""
        result._original_response = None
        return result

    def response() -> requests.Response:
        result = state.response_type()
        state.responses.append(weakref.ref(result))
        return result

    def compile_spec(*args: object, **kwargs: object) -> SimpleNamespace:
        state.preparations.append(args[0])
        return SimpleNamespace(
            build_and_load=lambda: state.module,
            get_library_paths=lambda: [],
        )

    original_open = builtins.open

    def read_artifact(path: Any, *args: Any, **kwargs: Any) -> IO[bytes] | IO[str]:
        mode = args[0] if args else kwargs.get("mode", "r")
        if (
            mode == "rb"
            and isinstance(path, (str, os.PathLike))
            and Path(path) in (header, checksum)
        ):
            state.reads.append(Path(path))
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(urllib3.connectionpool.HTTPConnectionPool, "urlopen", response_body)
    monkeypatch.setattr(requests.adapters, "Response", response)
    monkeypatch.setattr(modules, "gen_jit_spec", compile_spec)
    monkeypatch.setattr(builtins, "open", read_artifact)
    getter = flashinfer.decode.get_trtllm_gen_fmha_module
    getter.cache_clear()
    try:
        yield state
    finally:
        getter.cache_clear()


@pytest.fixture
def metadata_contention(monkeypatch: pytest.MonkeyPatch) -> Iterator[SimpleNamespace]:
    """Gate each poll through waits; 10000 advances cleanup beyond every deadline."""
    from filelock import FileLock

    state = SimpleNamespace(elapsed=0, waits=Queue())
    gates = []
    mutex = threading.Lock()
    released = False

    def wait_for_metadata(seconds: float) -> None:
        with mutex:
            if released:
                return
            gate = threading.Event()
            gates.append(gate)
            state.waits.put(gate)
        assert gate.wait(10), "metadata contender was not resumed"

    def release_all() -> None:
        nonlocal released
        with mutex:
            released = True
            for gate in gates:
                gate.set()

    def clock_time() -> float:
        with mutex:
            state.elapsed += 0.000001
            return state.elapsed

    state.release_all = release_all
    clock = SimpleNamespace(
        monotonic=clock_time,
        perf_counter=clock_time,
        sleep=wait_for_metadata,
    )
    state.clock = clock
    for lock_class in FileLock.__mro__:
        module = sys.modules[lock_class.__module__]
        if hasattr(module, "time"):
            monkeypatch.setattr(module, "time", clock)
    try:
        yield state
    finally:
        state.elapsed = 10000
        release_all()


@pytest.mark.parametrize("lock_timeout", [0, 1, 30, -1])
def test_flashinfer_metadata_honors_explicit_lock_timeout(
    flashinfer_metadata: SimpleNamespace,
    metadata_contention: SimpleNamespace,
    lock_timeout: int,
) -> None:
    from filelock import FileLock
    from flashinfer.jit import cubin_loader

    artifacts = flashinfer_metadata
    contention = metadata_contention
    owner = FileLock(f"{artifacts.header}.lock")
    owner.acquire()
    with ThreadPoolExecutor(max_workers=1) as executor:
        waiter = executor.submit(
            cubin_loader.download_file,
            artifacts.header_url,
            str(artifacts.header),
            lock_timeout=lock_timeout,
            expected_sha256=artifacts.header_sha256,
        )
        waiter.add_done_callback(lambda future: contention.waits.put(None))
        try:
            waiting = contention.waits.get(timeout=10)
            if lock_timeout == 0:
                assert waiting is None, "nonblocking metadata download waited"
            else:
                assert waiting is not None, "metadata download did not wait"
                if lock_timeout > 0:
                    contention.elapsed = lock_timeout - 0.1
                    waiting.set()
                    waiting = contention.waits.get(timeout=10)
                    assert waiting is not None, "explicit metadata timeout expired early"
                contention.elapsed = 301 if lock_timeout < 0 else lock_timeout + 1
                waiting.set()
                resumed = contention.waits.get(timeout=10)
                if lock_timeout < 0:
                    assert resumed is not None, "infinite metadata wait expired"
                    owner.release()
                    contention.release_all()
                else:
                    assert resumed is None, "explicit metadata timeout was extended"
            assert waiter.result(timeout=10) is (lock_timeout < 0)
        finally:
            owner.release()
            contention.elapsed = 10000
            contention.release_all()


@pytest.mark.parametrize(
    "lock_timeout",
    [
        pytest.param(float("nan"), id="nan"),
        pytest.param(Decimal("sNaN"), id="decimal-nan"),
        pytest.param(True, id="boolean"),
        pytest.param(None, id="none"),
        pytest.param(-1, id="indefinite"),
    ],
)
def test_flashinfer_metadata_preserves_explicit_lock_contract(
    monkeypatch: pytest.MonkeyPatch,
    flashinfer_metadata: SimpleNamespace,
    metadata_contention: SimpleNamespace,
    lock_timeout: float | Decimal | bool | None,
) -> None:
    from filelock import FileLock
    from flashinfer.jit import cubin_loader

    artifacts = flashinfer_metadata

    class WaitObserved(Exception):
        pass

    def observe_wait(seconds: float) -> None:
        raise WaitObserved

    monkeypatch.setattr(metadata_contention.clock, "sleep", observe_wait)

    def outcome(operation: Callable[[], object]) -> type[Exception]:
        try:
            operation()
        except Exception as error:
            return type(error)
        raise AssertionError("contended lock unexpectedly acquired")

    lock_path = f"{artifacts.header}.lock"

    def native_wait() -> None:
        with FileLock(lock_path, timeout=lock_timeout):
            pass

    def download() -> bool | None:
        return cubin_loader.download_file(
            artifacts.header_url,
            str(artifacts.header),
            lock_timeout=lock_timeout,
            expected_sha256=artifacts.header_sha256,
        )

    with FileLock(lock_path):
        expected = outcome(native_wait)
        assert outcome(download) is expected
    assert not artifacts.requests


def test_flashinfer_metadata_preserves_local_path_source(
    flashinfer_metadata: SimpleNamespace,
) -> None:
    from flashinfer.jit import cubin_loader

    artifacts = flashinfer_metadata
    source = artifacts.root / "local-metadata.h"
    source.write_bytes(artifacts.content)
    assert cubin_loader.download_file(
        source,
        str(artifacts.header),
        expected_sha256=artifacts.header_sha256,
    )
    assert artifacts.header.read_bytes() == artifacts.content
    assert not artifacts.requests


@pytest.mark.parametrize("destination_state", ["directory", "peer-ready"])
def test_flashinfer_metadata_local_mirror_preserves_copy_failure(
    monkeypatch: pytest.MonkeyPatch,
    flashinfer_metadata: SimpleNamespace,
    destination_state: str,
) -> None:
    from flashinfer.jit import cubin_loader

    artifacts = flashinfer_metadata
    relative = artifacts.header.relative_to(artifacts.root).as_posix()
    mirror = artifacts.root.parent / "mirror"
    source = mirror / relative
    source.parent.mkdir(parents=True)
    source.write_bytes(artifacts.content)
    monkeypatch.setattr(cubin_loader, "FLASHINFER_CUBINS_REPOSITORY", str(mirror))
    expected_sha256 = artifacts.header_sha256
    if destination_state == "directory":
        artifacts.header.mkdir()
        assert cubin_loader.get_artifact(relative, expected_sha256) == b""
        artifacts.header.rmdir()
    else:
        original_replace = os.replace

        def failed_publication(source: str, destination: str) -> None:
            if Path(destination) == artifacts.header:
                artifacts.header.write_bytes(artifacts.content)
                raise PermissionError("local publication failed after peer publication")
            return original_replace(source, destination)

        with monkeypatch.context() as publication:
            publication.setattr(os, "replace", failed_publication)
            assert cubin_loader.get_artifact(relative, expected_sha256) == artifacts.content
    assert cubin_loader.get_artifact(relative, expected_sha256) == artifacts.content
    assert artifacts.header.read_bytes() == artifacts.content
    assert not artifacts.requests


@pytest.mark.parametrize("mode", ["prewarmed", "offline", "checksum-disabled"])
def test_flashinfer_metadata_reuses_read_only_cache_without_extra_preparation(
    monkeypatch: pytest.MonkeyPatch,
    flashinfer_metadata: SimpleNamespace,
    mode: str,
) -> None:
    artifacts = flashinfer_metadata
    artifacts.header.write_bytes(artifacts.content)
    artifacts.checksum.write_bytes(artifacts.checksums)
    if mode == "offline":
        monkeypatch.setenv("FLASHINFER_NO_DOWNLOAD", "1")
    elif mode == "checksum-disabled":
        artifacts.header.write_bytes(b"alternative cached metadata\n")
        monkeypatch.setenv("FLASHINFER_CUBIN_CHECKSUM_DISABLED", "1")
    for path in (artifacts.header, artifacts.checksum):
        path.chmod(0o444)
    directories = [artifacts.header.parent, artifacts.checksum.parent, artifacts.root]
    for directory in directories:
        directory.chmod(0o555)
    try:
        flashinfer.decode.get_trtllm_gen_fmha_module()
        assert len(artifacts.preparations) == 1
        reads = list(artifacts.reads)
        flashinfer.decode.get_trtllm_gen_fmha_module()
        assert artifacts.reads == reads
        assert len(artifacts.preparations) == 1
        assert not artifacts.requests
        assert {path for path in artifacts.root.rglob("*") if path.is_file()} == {
            artifacts.header,
            artifacts.checksum,
        }
    finally:
        for directory in directories:
            directory.chmod(0o755)


def test_flashinfer_metadata_offline_miss_keeps_dependency_error(
    monkeypatch: pytest.MonkeyPatch, flashinfer_metadata: SimpleNamespace
) -> None:
    monkeypatch.setenv("FLASHINFER_NO_DOWNLOAD", "1")
    with pytest.raises(RuntimeError, match="checksums.txt"):
        flashinfer.decode.get_trtllm_gen_fmha_module()
    assert not flashinfer_metadata.requests
    assert not flashinfer_metadata.preparations


@pytest.mark.parametrize("stalled_artifact", ["checksum", "header"])
def test_flashinfer_metadata_download_waits_for_native_peer(
    flashinfer_metadata: SimpleNamespace,
    metadata_contention: SimpleNamespace,
    stalled_artifact: str,
) -> None:
    artifacts, clock = flashinfer_metadata, metadata_contention
    entered, release = threading.Event(), threading.Event()

    def slow_response() -> bytes:
        entered.set()
        assert release.wait(10), "metadata owner was not released"
        return artifacts.checksums if stalled_artifact == "checksum" else artifacts.content

    setattr(artifacts, f"{stalled_artifact}_response", slow_response)
    with ThreadPoolExecutor(max_workers=2) as executor:
        owner = executor.submit(flashinfer.decode.get_trtllm_gen_fmha_module)
        try:
            assert entered.wait(10)
            waiter = executor.submit(flashinfer.decode.get_trtllm_gen_fmha_module)
            waiter.add_done_callback(lambda future: clock.waits.put(None))
            waiting = clock.waits.get(timeout=10)
            assert waiting is not None
            for elapsed in (31, 301, 501.5):
                clock.elapsed = elapsed
                waiting.set()
                waiting = clock.waits.get(timeout=10)
                assert waiting is not None, f"native metadata wait expired at {elapsed} seconds"
                assert not owner.done() and not waiter.done()
        finally:
            release.set()
            clock.release_all()
        assert owner.result(timeout=10) is artifacts.module
        assert waiter.result(timeout=10) is artifacts.module
    assert artifacts.header.read_bytes() == artifacts.content
    assert artifacts.requests.count(artifacts.header_url) == 1
    assert sum(source.endswith("/checksums.txt") for source in artifacts.requests) == 1
    reads, preparations = list(artifacts.reads), list(artifacts.preparations)
    assert flashinfer.decode.get_trtllm_gen_fmha_module() is artifacts.module
    assert artifacts.reads == reads and artifacts.preparations == preparations
    assert not list(artifacts.root.rglob("*.trtllm-download*"))


@pytest.mark.parametrize("artifact", ["checksum", "header", "kernel"])
def test_flashinfer_metadata_omitted_wait_has_native_total_bound(
    flashinfer_metadata: SimpleNamespace,
    metadata_contention: SimpleNamespace,
    artifact: str,
) -> None:
    from filelock import FileLock
    from flashinfer.jit import cubin_loader

    artifacts, clock = flashinfer_metadata, metadata_contention
    destination = (
        artifacts.header.with_suffix(".cubin")
        if artifact == "kernel"
        else getattr(artifacts, artifact)
    )
    bound = 30 if artifact == "kernel" else 600
    owner = FileLock(f"{destination}.lock")
    owner.acquire()
    with ThreadPoolExecutor(max_workers=1) as executor:
        waiter = executor.submit(
            cubin_loader.download_file,
            artifacts.header_url,
            str(destination),
            expected_sha256=artifacts.header_sha256,
        )
        waiter.add_done_callback(lambda future: clock.waits.put(None))
        try:
            waiting = clock.waits.get(timeout=10)
            assert waiting is not None
            clock.elapsed = bound - 0.1
            waiting.set()
            waiting = clock.waits.get(timeout=10)
            assert waiting is not None, "native lock wait expired early"
            clock.elapsed = bound + 1
            waiting.set()
            assert clock.waits.get(timeout=10) is None, "native lock wait exceeded its bound"
            assert waiter.result(timeout=10) is False
            assert not artifacts.requests
            assert not list(artifacts.root.rglob("*.trtllm-download*"))
        finally:
            owner.release()
            clock.elapsed = 10000
            clock.release_all()


@pytest.mark.parametrize("lock_timeout", [None, 0, 30, -1, Decimal("1"), object()])
@pytest.mark.parametrize("positional", [False, True])
def test_flashinfer_metadata_forwards_explicit_arguments_without_conversion(
    monkeypatch: pytest.MonkeyPatch,
    flashinfer_metadata: SimpleNamespace,
    lock_timeout: object,
    positional: bool,
) -> None:
    from flashinfer.jit import cubin_loader

    captured = []
    session, option = object(), object()

    def original(
        source: str,
        destination: str,
        retries: int = 7,
        delay: int = 8,
        timeout: int = 9,
        lock_timeout: object = 13,
        session: object = None,
        *,
        expected_sha256: str | None = None,
        extra_option: object = None,
    ) -> bool:
        captured.append(
            (retries, delay, timeout, lock_timeout, session, expected_sha256, extra_option)
        )
        return True

    monkeypatch.setattr(cubin_loader, "download_file", original)
    assert install_fmha_metadata_lock_timeout()
    artifacts = flashinfer_metadata
    arguments = [artifacts.header_url, str(artifacts.header)]
    keywords = dict(expected_sha256=artifacts.header_sha256, extra_option=option)
    if positional:
        arguments.extend([7, 8, 9, lock_timeout, session])
    else:
        keywords.update(lock_timeout=lock_timeout, session=session)
    forward = cast(Callable[..., bool | None], cubin_loader.download_file)
    assert forward(*arguments, **keywords) is True
    assert len(captured) == 1
    assert captured[0][:3] == (7, 8, 9)
    assert captured[0][3] is lock_timeout
    assert captured[0][4] is session and captured[0][6] is option
    assert captured[0][5] == artifacts.header_sha256


@pytest.mark.parametrize("mode", ["http", "local", "unconditional", "other-artifact"])
def test_flashinfer_metadata_changes_only_omitted_http_metadata_default(
    monkeypatch: pytest.MonkeyPatch,
    flashinfer_metadata: SimpleNamespace,
    mode: str,
) -> None:
    from flashinfer.jit import cubin_loader

    captured = []

    def original(
        source: object,
        destination: str,
        retries: int = 7,
        delay: int = 8,
        timeout: int = 9,
        lock_timeout: object = 13,
        session: object = None,
        *,
        expected_sha256: str | None = None,
    ) -> bool:
        captured.append((retries, delay, timeout, lock_timeout, source))
        return True

    monkeypatch.setattr(cubin_loader, "download_file", original)
    assert install_fmha_metadata_lock_timeout()
    installed = cubin_loader.download_file
    assert not install_fmha_metadata_lock_timeout()
    assert cubin_loader.download_file is installed
    artifacts = flashinfer_metadata
    source = artifacts.root / "local.h" if mode == "local" else artifacts.header_url
    destination = (
        artifacts.header.with_suffix(".cubin") if mode == "other-artifact" else artifacts.header
    )
    checksum = None if mode == "unconditional" else artifacts.header_sha256
    assert installed(source, str(destination), expected_sha256=checksum) is True
    assert captured == [(7, 8, 9, 600 if mode == "http" else 13, source)]


def test_flashinfer_metadata_incompatible_downloader_is_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from flashinfer.jit import cubin_loader

    def legacy(source: str, destination: str, lock_timeout: object = 30) -> bool:
        return True

    monkeypatch.setattr(cubin_loader, "download_file", legacy)
    assert not install_fmha_metadata_lock_timeout()
    assert cubin_loader.download_file is legacy


@pytest.mark.parametrize("failure_point", ["transfer", "publication"])
def test_flashinfer_metadata_native_lock_released_after_failure(
    monkeypatch: pytest.MonkeyPatch,
    flashinfer_metadata: SimpleNamespace,
    failure_point: str,
) -> None:
    import requests
    from filelock import FileLock

    artifacts = flashinfer_metadata
    original_replace = os.replace

    def failed_transfer(
        session: requests.Session, source: str, **kwargs: object
    ) -> requests.Response:
        raise OSError("metadata transport failed")

    def failed_publication(source: Any, destination: Any) -> None:
        if Path(destination) == artifacts.header:
            raise PermissionError("metadata publication failed")
        original_replace(source, destination)

    with monkeypatch.context() as failure:
        if failure_point == "transfer":
            failure.setattr(requests.Session, "get", failed_transfer)
        else:
            failure.setattr(os, "replace", failed_publication)
        with pytest.raises(OSError, match="metadata (transport|publication) failed") as retained:
            flashinfer.decode.get_trtllm_gen_fmha_module()
    probe = FileLock(f"{artifacts.header}.lock")
    with probe.acquire(timeout=0):
        assert retained.value.__traceback__ is not None
    artifacts.header_response = lambda: artifacts.content
    assert flashinfer.decode.get_trtllm_gen_fmha_module() is artifacts.module
    assert artifacts.header.read_bytes() == artifacts.content


@pytest.mark.parametrize("interrupt_point", ["transfer", "publication"])
def test_flashinfer_metadata_native_recovery_after_owner_exit(
    flashinfer_metadata: SimpleNamespace, interrupt_point: str
) -> None:
    artifacts = flashinfer_metadata
    artifacts.checksum.write_bytes(artifacts.checksums)
    context = multiprocessing.get_context("fork")
    ready, notify = context.Pipe(duplex=False)

    def interrupted_download() -> None:
        def stop_owner() -> bytes:
            notify.send("ready")
            threading.Event().wait()
            return artifacts.content

        if interrupt_point == "transfer":
            artifacts.header_response = stop_owner
        else:
            original_replace = os.replace

            def stop_after_publication(source: Any, destination: Any) -> None:
                original_replace(source, destination)
                if Path(destination) == artifacts.header:
                    stop_owner()

            os.replace = stop_after_publication
        flashinfer.decode.get_trtllm_gen_fmha_module()

    process = context.Process(target=interrupted_download)
    process.start()
    try:
        assert ready.poll(10), "owner did not reach interruption point"
        assert ready.recv() == "ready"
    finally:
        process.kill()
        process.join(10)
        ready.close()
        notify.close()
    assert not process.is_alive()
    assert artifacts.header.exists() is (interrupt_point == "publication")
    if interrupt_point == "publication":
        assert artifacts.header.read_bytes() == artifacts.content
        artifacts.header_response = lambda: pytest.fail("published metadata downloaded twice")
    assert flashinfer.decode.get_trtllm_gen_fmha_module() is artifacts.module
    assert artifacts.header.read_bytes() == artifacts.content


def test_flashinfer_metadata_installation_is_active() -> None:
    from flashinfer.jit import cubin_loader

    assert flashinfer_utils.IS_FLASHINFER_AVAILABLE
    assert getattr(cubin_loader.download_file, "_trtllm_fmha_metadata_lock_timeout", False)


@pytest.mark.parametrize("timeout_kind", ["positional-only", "keyword-only"])
def test_flashinfer_metadata_installs_only_keyword_compatible_timeouts(
    monkeypatch: pytest.MonkeyPatch,
    flashinfer_metadata: SimpleNamespace,
    timeout_kind: str,
) -> None:
    import requests
    from flashinfer.jit import cubin_loader

    native = inspect.unwrap(cubin_loader.download_file)

    def positional_adapter(
        source: str,
        destination: str,
        retries: int = 4,
        delay: int = 5,
        timeout: int = 10,
        lock_timeout: int = 30,
        /,
        session: requests.Session | None = None,
        *,
        expected_sha256: str | None = None,
    ) -> bool | None:
        return native(
            source,
            destination,
            retries,
            delay,
            timeout,
            lock_timeout,
            session,
            expected_sha256=expected_sha256,
        )

    def keyword_adapter(
        source: str,
        destination: str,
        retries: int = 4,
        delay: int = 5,
        timeout: int = 10,
        session: requests.Session | None = None,
        *,
        lock_timeout: int = 30,
        expected_sha256: str | None = None,
    ) -> bool | None:
        return native(
            source,
            destination,
            retries,
            delay,
            timeout,
            lock_timeout,
            session,
            expected_sha256=expected_sha256,
        )

    adapter = positional_adapter if timeout_kind == "positional-only" else keyword_adapter
    monkeypatch.setattr(cubin_loader, "download_file", adapter)
    artifacts = flashinfer_metadata
    relative = "test/fmha/include/flashInferMetaInfo.h"
    assert cubin_loader.get_artifact(relative, artifacts.header_sha256) == artifacts.content
    artifacts.header.unlink()
    installed = install_fmha_metadata_lock_timeout()
    assert installed is (timeout_kind == "keyword-only")
    if not installed:
        assert cubin_loader.download_file is adapter
    assert cubin_loader.get_artifact(relative, artifacts.header_sha256) == artifacts.content
    assert artifacts.header.read_bytes() == artifacts.content
    assert artifacts.requests == [artifacts.header_url, artifacts.header_url]


@pytest.mark.parametrize("defaulted_paths", ["source", "destination", "both"])
def test_flashinfer_metadata_preserves_defaulted_path_calls(
    monkeypatch: pytest.MonkeyPatch,
    flashinfer_metadata: SimpleNamespace,
    defaulted_paths: str,
) -> None:
    from flashinfer.jit import cubin_loader

    artifacts = flashinfer_metadata
    native = inspect.unwrap(cubin_loader.download_file)
    defaults: dict[str, Any] = {}
    arguments: dict[str, Any] = {"expected_sha256": artifacts.header_sha256}
    for name, value in (("source", artifacts.header_url), ("destination", str(artifacts.header))):
        if defaulted_paths == name or defaulted_paths == "both":
            defaults[name] = value
        else:
            arguments[name] = value
    adapter = partial(native, **defaults)
    monkeypatch.setattr(cubin_loader, "download_file", adapter)
    assert cubin_loader.download_file(**arguments)
    assert artifacts.header.read_bytes() == artifacts.content
    artifacts.header.unlink()
    assert install_fmha_metadata_lock_timeout()
    assert cubin_loader.download_file(**arguments)
    assert artifacts.header.read_bytes() == artifacts.content
    assert artifacts.requests == [artifacts.header_url, artifacts.header_url]


def test_flashinfer_metadata_missing_downloader_stays_inactive(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from flashinfer.jit import cubin_loader

    monkeypatch.delattr(cubin_loader, "download_file")
    assert not install_fmha_metadata_lock_timeout()
    assert not hasattr(cubin_loader, "download_file")


@pytest.mark.parametrize("destination_kind", ["opaque", "bytes"])
def test_flashinfer_metadata_unclassifiable_destination_is_delegated(
    monkeypatch: pytest.MonkeyPatch,
    flashinfer_metadata: SimpleNamespace,
    destination_kind: str,
) -> None:
    from flashinfer.jit import cubin_loader

    calls = []

    def adapter(
        source: str,
        destination: object,
        lock_timeout: object = 30,
        *,
        expected_sha256: str | None = None,
    ) -> bool:
        calls.append((source, destination, lock_timeout, expected_sha256))
        return True

    artifacts = flashinfer_metadata
    destination = (
        object() if destination_kind == "opaque" else bytes(str(artifacts.header), "utf-8")
    )
    monkeypatch.setattr(cubin_loader, "download_file", adapter)
    assert cubin_loader.download_file(
        artifacts.header_url, destination, expected_sha256=artifacts.header_sha256
    )
    assert install_fmha_metadata_lock_timeout()
    assert cubin_loader.download_file(
        artifacts.header_url, destination, expected_sha256=artifacts.header_sha256
    )
    assert calls == [(artifacts.header_url, destination, 30, artifacts.header_sha256)] * 2

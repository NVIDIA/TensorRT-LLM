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
import multiprocessing
import os
import sys
import threading
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from pathlib import Path
from queue import Queue
from types import SimpleNamespace

import pytest
import torch
from fmha_test_utils import FakeAttention

from tensorrt_llm._torch.attention.backends.fmha.fallback import FallbackFmha
from tensorrt_llm._torch.attention.backends.fmha.flashinfer_trtllm_gen import (
    FlashInferTrtllmGenFmha,
)
from tensorrt_llm._torch.attention.backends.fmha.interface import FmhaPhase
from tensorrt_llm._torch.attention.backends.interface import (
    AttentionForwardArgs,
    AttentionInputType,
    CustomAttentionMask,
    PredefinedAttentionMask,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from tensorrt_llm.bindings import DataType
from tensorrt_llm.quantization.mode import QuantMode

pytestmark = pytest.mark.cpu_only

_FLASHINFER_TRTLLM_GEN_MODULE = "tensorrt_llm._torch.attention.backends.fmha.flashinfer_trtllm_gen"


@pytest.fixture
def flashinfer_metadata(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> Iterator[SimpleNamespace]:
    import flashinfer
    import requests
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
        checksums=checksums,
        requests=[],
        reads=[],
        preparations=[],
        module=object(),
        header_response=lambda: content,
    )
    monkeypatch.setattr(ArtifactPath, "TRTLLM_GEN_FMHA", prefix)
    monkeypatch.setattr(CheckSumHash, "TRTLLM_GEN_FMHA", hashlib.sha256(checksums).hexdigest())
    monkeypatch.setattr(env, "FLASHINFER_CUBIN_DIR", root)
    monkeypatch.setattr(cubin_loader, "FLASHINFER_CUBIN_DIR", root)
    monkeypatch.delenv("FLASHINFER_NO_DOWNLOAD", raising=False)
    monkeypatch.delenv("FLASHINFER_CUBIN_CHECKSUM_DISABLED", raising=False)

    def response(session, source, **kwargs):
        state.requests.append(source)
        if source.endswith(f"/{prefix}/checksums.txt"):
            data = checksums
        else:
            assert source.endswith(f"/{prefix}/include/{header.name}")
            data = state.header_response()
        return SimpleNamespace(content=data, raise_for_status=lambda: None)

    def compile_spec(*args, **kwargs):
        state.preparations.append(args[0])
        return SimpleNamespace(
            build_and_load=lambda: state.module,
            get_library_paths=lambda: [],
        )

    original_read = cubin_loader.load_cubin

    def read_artifact(path, sha256):
        state.reads.append(Path(path))
        return original_read(path, sha256)

    monkeypatch.setattr(requests.Session, "get", response)
    monkeypatch.setattr(modules, "gen_jit_spec", compile_spec)
    monkeypatch.setattr(cubin_loader, "load_cubin", read_artifact)
    getter = flashinfer.decode.get_trtllm_gen_fmha_module
    getter.cache_clear()
    try:
        yield state
    finally:
        getter.cache_clear()


@pytest.fixture
def metadata_contention(monkeypatch: pytest.MonkeyPatch) -> Iterator[SimpleNamespace]:
    from filelock import FileLock

    from tensorrt_llm._torch import flashinfer_utils

    state = SimpleNamespace(elapsed=0, waits=Queue())
    gates = []
    mutex = threading.Lock()
    released = False

    def wait_for_metadata(seconds):
        with mutex:
            if released:
                return
            gate = threading.Event()
            gates.append(gate)
            state.waits.put(gate)
        assert gate.wait(10), "metadata contender was not resumed"

    def release_all():
        nonlocal released
        with mutex:
            released = True
            for gate in gates:
                gate.set()

    def clock_time():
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
    monkeypatch.setattr(
        flashinfer_utils,
        "time",
        clock,
        raising=False,
    )
    try:
        yield state
    finally:
        state.elapsed = 10000
        release_all()


def test_flashinfer_metadata_download_coordinates_direct_and_prewarm_callers(
    flashinfer_metadata: SimpleNamespace, metadata_contention: SimpleNamespace
) -> None:
    import flashinfer

    artifacts = flashinfer_metadata
    contention = metadata_contention
    started, complete = threading.Event(), threading.Event()

    def slow_header():
        started.set()
        assert complete.wait(10), "metadata transfer was not completed"
        return artifacts.content

    artifacts.header_response = slow_header
    with ThreadPoolExecutor(max_workers=2) as executor:
        direct = executor.submit(flashinfer.decode.get_trtllm_gen_fmha_module)
        try:
            assert started.wait(10), "direct decoder did not start downloading"
            prewarm = executor.submit(FlashInferTrtllmGenFmha.prewarm)
            prewarm.add_done_callback(lambda future: contention.waits.put(None))
            first_wait = contention.waits.get(timeout=10)
            assert first_wait is not None, "prewarm did not wait for shared metadata"
            contention.elapsed = 31
            first_wait.set()
            assert contention.waits.get(timeout=10) is not None, "metadata wait ended at 30 seconds"
            assert not direct.done()
        finally:
            complete.set()
            contention.release_all()
        assert direct.result(timeout=10) is artifacts.module
        prewarm.result(timeout=10)

    assert artifacts.header.read_bytes() == artifacts.content
    assert sum(source.endswith(artifacts.header.name) for source in artifacts.requests) == 1
    reads, preparations = list(artifacts.reads), list(artifacts.preparations)
    FlashInferTrtllmGenFmha.prewarm()
    assert flashinfer.decode.get_trtllm_gen_fmha_module() is artifacts.module
    assert artifacts.reads == reads
    assert artifacts.preparations == preparations


@pytest.mark.parametrize("cache_completed", [True, False], ids=["cache-completed", "deadline"])
def test_flashinfer_metadata_waiter_recovers_from_live_stalled_owner(
    flashinfer_metadata: SimpleNamespace,
    metadata_contention: SimpleNamespace,
    cache_completed: bool,
) -> None:
    import flashinfer

    artifacts = flashinfer_metadata
    contention = metadata_contention
    started, release_owner = threading.Event(), threading.Event()
    artifacts.checksum.write_bytes(artifacts.checksums)

    def stalled_header():
        started.set()
        assert release_owner.wait(10), "stalled owner was not released"
        return artifacts.content

    artifacts.header_response = stalled_header
    with ThreadPoolExecutor(max_workers=2) as executor:
        owner = executor.submit(flashinfer.decode.get_trtllm_gen_fmha_module)
        try:
            assert started.wait(10), "owner did not start downloading"
            waiter = executor.submit(FlashInferTrtllmGenFmha.prewarm)
            waiter.add_done_callback(lambda future: contention.waits.put(None))
            waiting = contention.waits.get(timeout=10)
            assert waiting is not None, "waiter did not reach the shared metadata"
            if cache_completed:
                artifacts.header.write_bytes(artifacts.content)
            else:
                contention.elapsed = 301
            waiting.set()
            assert contention.waits.get(timeout=10) is None, (
                "waiter ignored completed cache or deadline"
            )
            if cache_completed:
                waiter.result(timeout=10)
            else:
                with pytest.raises(AssertionError, match="flashInferMetaInfo.h not found"):
                    waiter.result(timeout=10)
            assert not owner.done()
        finally:
            release_owner.set()
            contention.elapsed = 10000
            contention.release_all()
        assert owner.result(timeout=10) is artifacts.module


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
            f"https://example.com/test/fmha/include/{artifacts.header.name}",
            str(artifacts.header),
            lock_timeout=lock_timeout,
            expected_sha256=hashlib.sha256(artifacts.content).hexdigest(),
        )
        waiter.add_done_callback(lambda future: contention.waits.put(None))
        try:
            waiting = contention.waits.get(timeout=10)
            if lock_timeout == 0:
                assert waiting is None, "nonblocking metadata download waited"
            else:
                assert waiting is not None, "metadata download did not wait"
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


def test_flashinfer_metadata_normalizes_decimal_timeout(
    flashinfer_metadata: SimpleNamespace,
) -> None:
    from flashinfer.jit import cubin_loader

    artifacts = flashinfer_metadata
    source = artifacts.root / "input-metadata.h"
    source.write_bytes(artifacts.content)
    assert cubin_loader.download_file(
        str(source),
        str(artifacts.header),
        lock_timeout=Decimal("1"),
        expected_sha256=hashlib.sha256(artifacts.content).hexdigest(),
    )
    assert artifacts.header.read_bytes() == artifacts.content
    assert not artifacts.requests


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

    def observe_wait(seconds):
        raise WaitObserved

    monkeypatch.setattr(metadata_contention.clock, "sleep", observe_wait)

    def outcome(operation):
        try:
            operation()
        except Exception as error:
            return type(error)
        raise AssertionError("contended lock unexpectedly acquired")

    lock_path = f"{artifacts.header}.lock"

    def native_wait():
        with FileLock(lock_path, timeout=lock_timeout):
            pass

    def download():
        return cubin_loader.download_file(
            f"https://example.com/test/fmha/include/{artifacts.header.name}",
            str(artifacts.header),
            lock_timeout=lock_timeout,
            expected_sha256=hashlib.sha256(artifacts.content).hexdigest(),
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
        expected_sha256=hashlib.sha256(artifacts.content).hexdigest(),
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
    expected_sha256 = hashlib.sha256(artifacts.content).hexdigest()
    if destination_state == "directory":
        artifacts.header.mkdir()
        assert cubin_loader.get_artifact(relative, expected_sha256) == b""
        artifacts.header.rmdir()
    else:
        original_replace = os.replace

        def failed_publication(source, destination):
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


def test_flashinfer_metadata_rechecks_after_transient_read_failure(
    monkeypatch: pytest.MonkeyPatch,
    flashinfer_metadata: SimpleNamespace,
    metadata_contention: SimpleNamespace,
) -> None:
    import flashinfer
    from filelock import FileLock

    artifacts = flashinfer_metadata
    contention = metadata_contention
    artifacts.checksum.write_bytes(artifacts.checksums)
    artifacts.header.write_bytes(artifacts.content)
    artifacts.header_response = lambda: b"unverified metadata\n"
    readable = threading.Event()
    original_open = builtins.open

    def read_file(path, *args, **kwargs):
        if path in (str(artifacts.header), artifacts.header) and not readable.is_set():
            raise OSError("temporarily unreadable metadata")
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", read_file)
    owner = FileLock(f"{artifacts.header}.lock")
    owner.acquire()
    with ThreadPoolExecutor(max_workers=1) as executor:
        waiter = executor.submit(flashinfer.decode.get_trtllm_gen_fmha_module)
        waiter.add_done_callback(lambda future: contention.waits.put(None))
        try:
            assert contention.waits.get(timeout=10) is not None, "getter did not wait for metadata"
            readable.set()
            owner.release()
            contention.release_all()
            assert waiter.result(timeout=10) is artifacts.module
        finally:
            readable.set()
            owner.release()
            contention.elapsed = 10000
            contention.release_all()
    assert artifacts.header.read_bytes() == artifacts.content
    assert not artifacts.requests


def test_flashinfer_metadata_repairs_uninspectable_symlink(
    monkeypatch: pytest.MonkeyPatch, flashinfer_metadata: SimpleNamespace
) -> None:
    artifacts = flashinfer_metadata
    artifacts.checksum.write_bytes(artifacts.checksums)
    artifacts.header.symlink_to(artifacts.root / "unavailable" / "metadata.h")
    original_stat = Path.stat

    def read_status(path, *args, **kwargs):
        if path == artifacts.header and kwargs.get("follow_symlinks", True) and path.is_symlink():
            raise PermissionError("metadata target is not inspectable")
        return original_stat(path, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", read_status)
    FlashInferTrtllmGenFmha.prewarm()
    assert artifacts.header.read_bytes() == artifacts.content
    assert not artifacts.header.is_symlink()
    assert sum(source.endswith(artifacts.header.name) for source in artifacts.requests) == 1


def test_flashinfer_metadata_revalidates_only_changed_cache(
    flashinfer_metadata: SimpleNamespace, metadata_contention: SimpleNamespace
) -> None:
    import flashinfer

    artifacts = flashinfer_metadata
    contention = metadata_contention
    artifacts.checksum.write_bytes(artifacts.checksums)
    artifacts.header.write_bytes(b"invalid metadata\n" * 65536)
    initial_status = artifacts.header.stat()
    started, release_owner = threading.Event(), threading.Event()

    def stalled_header():
        started.set()
        assert release_owner.wait(10), "stalled owner was not released"
        return artifacts.content

    artifacts.header_response = stalled_header
    with ThreadPoolExecutor(max_workers=2) as executor:
        owner = executor.submit(flashinfer.decode.get_trtllm_gen_fmha_module)
        try:
            assert started.wait(10), "owner did not start downloading"
            waiter = executor.submit(FlashInferTrtllmGenFmha.prewarm)
            waiter.add_done_callback(lambda future: contention.waits.put(None))
            waiting = contention.waits.get(timeout=10)
            assert waiting is not None, "waiter did not reach the shared metadata"
            reads = artifacts.reads.count(artifacts.header)
            for _ in range(2):
                waiting.set()
                waiting = contention.waits.get(timeout=10)
                assert waiting is not None, "waiter stopped before metadata was ready"
                assert artifacts.reads.count(artifacts.header) == reads
            replacement = artifacts.header.with_suffix(".replacement")
            replacement.write_bytes(artifacts.content)
            os.utime(replacement, ns=(initial_status.st_atime_ns, initial_status.st_mtime_ns))
            os.replace(replacement, artifacts.header)
            waiting.set()
            assert contention.waits.get(timeout=10) is None, "replacement metadata was not detected"
            waiter.result(timeout=10)
            assert not owner.done()
        finally:
            release_owner.set()
            contention.elapsed = 10000
            contention.release_all()
        assert owner.result(timeout=10) is artifacts.module


@pytest.mark.parametrize("interrupt_point", ["transfer", "publication"])
def test_flashinfer_metadata_recovers_after_downloader_is_killed(
    flashinfer_metadata: SimpleNamespace, interrupt_point: str
) -> None:
    import flashinfer

    artifacts = flashinfer_metadata
    artifacts.checksum.write_bytes(artifacts.checksums)
    context = multiprocessing.get_context("fork")
    previous_footprint = None
    for _ in range(2):
        ready, notify = context.Pipe(duplex=False)

        def interrupted_download():
            def stop_owner():
                notify.send("ready")
                threading.Event().wait()

            if interrupt_point == "transfer":
                artifacts.header_response = stop_owner
            else:
                original_replace = os.replace

                def stop_after_publication(source, destination):
                    original_replace(source, destination)
                    if Path(destination).read_bytes() == artifacts.content:
                        stop_owner()

                os.replace = stop_after_publication
            flashinfer.decode.get_trtllm_gen_fmha_module()

        process = context.Process(target=interrupted_download)
        process.start()
        try:
            assert ready.poll(10), "downloader did not reach interruption point"
            assert ready.recv() == "ready"
        finally:
            process.kill()
            process.join(10)
            ready.close()
            notify.close()
        assert not process.is_alive(), "downloader survived termination"
        footprint = {path.relative_to(artifacts.root) for path in artifacts.root.rglob("*")}
        if previous_footprint is not None:
            assert footprint == previous_footprint, (
                "interrupted transfers accumulated cache entries"
            )
        previous_footprint = footprint
        if interrupt_point == "publication":
            break

    if interrupt_point == "publication":

        def unexpected_transfer():
            raise AssertionError("completed metadata was downloaded again")

        artifacts.header_response = unexpected_transfer
    FlashInferTrtllmGenFmha.prewarm()
    assert artifacts.header.read_bytes() == artifacts.content
    assert not any(path.is_dir() for path in artifacts.header.parent.iterdir())


@pytest.mark.parametrize("failure_point", ["transfer", "publication"])
def test_flashinfer_metadata_download_releases_after_failure(
    monkeypatch: pytest.MonkeyPatch,
    flashinfer_metadata: SimpleNamespace,
    failure_point: str,
) -> None:
    import flashinfer

    artifacts = flashinfer_metadata

    def failed_transfer():
        raise OSError("metadata transport failed")

    original_replace = os.replace

    def failed_publication(source, destination):
        if Path(destination) == artifacts.header:
            raise PermissionError("metadata publication failed")
        return original_replace(source, destination)

    with monkeypatch.context() as failure:
        if failure_point == "transfer":
            artifacts.header_response = failed_transfer
        else:
            failure.setattr(os, "replace", failed_publication)
        with pytest.raises(OSError, match="metadata (transport|publication) failed"):
            FlashInferTrtllmGenFmha.prewarm()
    artifacts.header_response = lambda: artifacts.content
    with ThreadPoolExecutor(max_workers=1) as executor:
        assert (
            executor.submit(flashinfer.decode.get_trtllm_gen_fmha_module).result(timeout=10)
            is artifacts.module
        )
    assert artifacts.header.read_bytes() == artifacts.content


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
        FlashInferTrtllmGenFmha.prewarm()
        assert len(artifacts.preparations) == 1
        reads = list(artifacts.reads)
        FlashInferTrtllmGenFmha.prewarm()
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
        FlashInferTrtllmGenFmha.prewarm()
    assert not flashinfer_metadata.requests
    assert not flashinfer_metadata.preparations


def test_flashinfer_fp8_mode_remains_implementation_local() -> None:
    attn = FakeAttention()
    attn.quant_mode = int(QuantMode.from_description(use_fp8_kv_cache=True))
    fmha = FlashInferTrtllmGenFmha(attn)
    output = torch.empty(1, dtype=torch.bfloat16)

    assert fmha._use_fp8_context_fmha(output, AttentionInputType.context_only)
    assert fmha._use_fp8_context_fmha(output, AttentionInputType.mixed)
    assert not fmha._use_fp8_context_fmha(output, AttentionInputType.generation_only)


@pytest.mark.parametrize(
    "num_contexts,num_generations,dtype,expect_fallback",
    [
        (1, 0, torch.bfloat16, True),
        (4, 0, torch.bfloat16, True),
        (5, 0, torch.bfloat16, False),
        (1, 1, torch.bfloat16, False),
        (2, 9, torch.bfloat16, False),
        (2, 19, torch.bfloat16, False),
        (2, 38, torch.bfloat16, False),
        (4, 1, torch.bfloat16, False),
        (0, 1, torch.bfloat16, False),
        (1, 0, torch.float16, False),
    ],
)
@pytest.mark.parametrize("page_size,paged_context", [(32, False), (128, True)])
def test_small_context_fallback_preserves_mixed_batch_generation(
    monkeypatch: pytest.MonkeyPatch,
    num_contexts: int,
    num_generations: int,
    dtype: torch.dtype,
    expect_fallback: bool,
    page_size: int,
    paged_context: bool,
) -> None:
    monkeypatch.setattr(f"{_FLASHINFER_TRTLLM_GEN_MODULE}.get_sm_version", lambda: 100)
    attn = FakeAttention()
    attn.head_dim = 256
    attn.sparse_params = None
    attn.position_embedding_type = 0
    fmha = FlashInferTrtllmGenFmha(attn)
    manager = object.__new__(KVCacheManagerV2)
    manager.dtype = None
    manager._use_per_layer_page_tables = False
    manager.trtllm_gen_extra_tokens_per_block = frozenset({128})
    manager.impl = SimpleNamespace(get_page_index_upper_bound=lambda *args: 32)
    metadata = SimpleNamespace(
        num_contexts=num_contexts,
        num_generations=num_generations,
        helix_position_offsets=None,
        num_sparse_topk=0,
        use_spec_decoding=False,
        kv_cache_block_offsets=object(),
        kv_cache_manager=manager,
        tokens_per_block=page_size,
        use_paged_context_fmha=paged_context,
        is_cross=False,
        beam_width=1,
    )
    if num_contexts == 0:
        input_type = AttentionInputType.generation_only
        phases = (None, FmhaPhase.GENERATION)
    elif num_generations == 0:
        input_type = AttentionInputType.context_only
        phases = (None, FmhaPhase.CONTEXT)
    else:
        input_type = AttentionInputType.mixed
        phases = (None, FmhaPhase.CONTEXT, FmhaPhase.GENERATION)
    num_tokens = num_contexts + num_generations
    q = torch.empty((num_tokens, 3 * attn.head_dim), dtype=dtype)
    forward_args = AttentionForwardArgs(
        output=torch.empty((num_tokens, attn.head_dim), dtype=dtype),
        attention_input_type=input_type,
        is_fused_qkv=True,
    )

    expect_fallback = expect_fallback and not (paged_context and page_size == 128)
    for phase in phases:
        supported, reason = fmha._is_supported_with_reason(
            q, None, None, attn, metadata, forward_args, phase=phase
        )
        assert supported is not expect_fallback, reason
        if expect_fallback:
            assert "small-batch BF16 context attention" in reason

    # Reject P128 at the fallback boundary even if TRTLLM-Gen rejects for
    # another reason; generation-only and ordinary context remain usable.
    fallback = FallbackFmha(attn)
    for phase in phases:
        if paged_context and num_contexts and phase != FmhaPhase.GENERATION:
            with pytest.raises(RuntimeError, match="128-token KV pages"):
                fallback.is_supported(q, None, None, metadata, forward_args, phase=phase)
        else:
            assert fallback.is_supported(q, None, None, metadata, forward_args, phase=phase)


@pytest.mark.parametrize("kv_cache_dtype", [DataType.FP8, DataType.NVFP4])
@pytest.mark.parametrize(
    "attention_mask", [PredefinedAttentionMask.CAUSAL, CustomAttentionMask.CUSTOM]
)
@pytest.mark.parametrize(
    "dtype,sm_version",
    [(torch.bfloat16, 100), (torch.float16, 103)],
    ids=["small_bf16_batch", "sm103_fp16"],
)
def test_flashinfer_quantized_kv_context_avoids_fp16_bf16_fallback(
    monkeypatch: pytest.MonkeyPatch,
    kv_cache_dtype: DataType,
    dtype: torch.dtype,
    sm_version: int,
    attention_mask: PredefinedAttentionMask | CustomAttentionMask,
) -> None:
    monkeypatch.setattr(
        "tensorrt_llm._torch.attention.backends.fmha.flashinfer_trtllm_gen.get_sm_version",
        lambda: sm_version,
    )
    fmha = object.__new__(FlashInferTrtllmGenFmha)
    fmha.kv_factor = 2
    monkeypatch.setattr(fmha, "_get_total_num_blocks", lambda _: 0)
    attn = SimpleNamespace(
        is_mla_enable=False,
        sparse_params=None,
        position_embedding_type=0,
        head_dim=256,
        num_heads=32,
        num_kv_heads=2,
    )
    q_hidden_size = attn.num_heads * attn.head_dim
    qkv_hidden_size = q_hidden_size + 2 * attn.num_kv_heads * attn.head_dim
    q = torch.empty((1, qkv_hidden_size), dtype=dtype)
    metadata = SimpleNamespace(
        num_contexts=1,
        helix_position_offsets=None,
        num_sparse_topk=0,
        use_spec_decoding=False,
        is_spec_dec_tree=False,
        kv_cache_block_offsets=object(),
        kv_cache_manager=SimpleNamespace(dtype=kv_cache_dtype),
        is_cross=False,
        is_spec_decoding_enabled=False,
        tokens_per_block=64,
        beam_width=1,
    )
    forward_args = AttentionForwardArgs(
        output=torch.empty((1, q_hidden_size), dtype=dtype),
        attention_input_type=AttentionInputType.context_only,
        is_fused_qkv=True,
        update_kv_cache=True,
        attention_mask=attention_mask,
    )

    for phase in (None, FmhaPhase.CONTEXT):
        supported, reason = fmha._is_supported_with_reason(
            q,
            None,
            None,
            attn,
            metadata,
            forward_args,
            phase=phase,
        )

        if attention_mask == CustomAttentionMask.CUSTOM:
            assert not supported
            assert "unsupported attention mask" in reason
        else:
            assert supported, reason
            assert reason == ""


@pytest.mark.parametrize(
    "sm_version,expected",
    [(90, False), (100, True), (103, True), (107, True), (120, False)],
)
def test_flashinfer_availability_by_sm(
    monkeypatch: pytest.MonkeyPatch,
    sm_version: int,
    expected: bool,
) -> None:
    monkeypatch.setattr(f"{_FLASHINFER_TRTLLM_GEN_MODULE}.IS_FLASHINFER_AVAILABLE", True)
    monkeypatch.setattr(
        FlashInferTrtllmGenFmha, "_missing_fused_nanobind_ops", staticmethod(lambda: [])
    )
    monkeypatch.setattr(f"{_FLASHINFER_TRTLLM_GEN_MODULE}.get_sm_version", lambda: sm_version)
    attn = FakeAttention()
    attn.sparse_params = None

    assert FlashInferTrtllmGenFmha._is_available(attn) is expected


@pytest.mark.parametrize(
    "input_type",
    [AttentionInputType.context_only, AttentionInputType.generation_only],
    ids=["context", "generation"],
)
@pytest.mark.parametrize(
    "sm_version,tokens_per_block,extra_tokens_per_block,expected",
    [
        (107, 128, frozenset({128}), True),
        (107, 32, frozenset({128}), False),
        (107, 32, frozenset(), False),
        (103, 32, frozenset(), True),
        (103, 128, frozenset({128}), True),
    ],
    ids=[
        "sm107_extra_page_size",
        "sm107_default_page_size_with_extra",
        "sm107_default_page_size",
        "sm103_default_page_size",
        "sm103_extra_page_size",
    ],
)
def test_sm107_serves_only_extra_page_sizes(
    monkeypatch: pytest.MonkeyPatch,
    input_type: AttentionInputType,
    sm_version: int,
    tokens_per_block: int,
    extra_tokens_per_block: frozenset,
    expected: bool,
) -> None:
    """FP8-KV GQA 16:1 head-128 paged attention, the MiniMax-M3 Eagle3 draft layer shape."""
    monkeypatch.setattr(f"{_FLASHINFER_TRTLLM_GEN_MODULE}.get_sm_version", lambda: sm_version)
    fmha = object.__new__(FlashInferTrtllmGenFmha)
    fmha.kv_factor = 2
    monkeypatch.setattr(fmha, "_get_total_num_blocks", lambda _: 0)
    attn = SimpleNamespace(
        is_mla_enable=False,
        sparse_params=None,
        position_embedding_type=0,
        head_dim=128,
        num_heads=16,
        num_kv_heads=1,
    )
    is_context = input_type == AttentionInputType.context_only
    num_tokens = 4
    q_hidden_size = attn.num_heads * attn.head_dim
    qkv_hidden_size = q_hidden_size + 2 * attn.num_kv_heads * attn.head_dim
    q = torch.empty((num_tokens, qkv_hidden_size), dtype=torch.bfloat16)
    metadata = SimpleNamespace(
        num_contexts=1 if is_context else 0,
        num_generations=0 if is_context else 1,
        helix_position_offsets=None,
        num_sparse_topk=0,
        use_spec_decoding=False,
        is_spec_dec_tree=False,
        kv_cache_block_offsets=object(),
        kv_cache_manager=SimpleNamespace(
            dtype=DataType.FP8,
            trtllm_gen_extra_tokens_per_block=extra_tokens_per_block,
        ),
        is_cross=False,
        is_spec_decoding_enabled=False,
        tokens_per_block=tokens_per_block,
        beam_width=1,
    )
    forward_args = AttentionForwardArgs(
        output=torch.empty((num_tokens, q_hidden_size), dtype=torch.bfloat16),
        attention_input_type=input_type,
        is_fused_qkv=True,
        update_kv_cache=True,
    )

    phase = FmhaPhase.CONTEXT if is_context else FmhaPhase.GENERATION
    for requested_phase in (None, phase):
        supported, reason = fmha._is_supported_with_reason(
            q, None, None, attn, metadata, forward_args, phase=requested_phase
        )
        assert supported is expected, reason
        if not expected:
            assert "SM107" in reason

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

import errno
import json
import mmap
import os
import threading
import time
from pathlib import Path
from unittest import mock

import pytest

from tensorrt_llm._torch.models.checkpoints import HfWeightLoader
from tensorrt_llm._torch.models.checkpoints.base_weight_loader import ConsumableWeightsDict
from tensorrt_llm._torch.models.checkpoints.hf import weight_loader as wl
from tensorrt_llm._torch.models.checkpoints.hf.weight_loader import _LAZY_SAFETENSORS_MODEL_TYPES
from tensorrt_llm.mapping import Mapping

pytestmark = pytest.mark.cpu_only


class MyError(Exception):
    pass


@pytest.fixture(autouse=True)
def clean_weight_cache():
    HfWeightLoader._clear_weight_cache()
    yield
    HfWeightLoader._clear_weight_cache()


@pytest.mark.parametrize(
    "dir_name, safetensor_filenames, expected_safetensor_filenames, use_consolidated",
    [
        (
            "foo",
            [
                "model-00001-of-00002.safetensors",
                "model-000002-of-00002.safetensors",
                "consolidated.safetensors",
            ],
            ["model-00001-of-00002.safetensors", "model-000002-of-00002.safetensors"],
            False,
        ),
        # If use_consolidated specified explicitly.
        (
            "foo",
            [
                "model-00001-of-00002.safetensors",
                "model-000002-of-00002.safetensors",
                "consolidated.safetensors",
            ],
            ["consolidated.safetensors"],
            True,
        ),
        (
            "foo",
            [
                *(f"model-0000{i}-of-00010.safetensors" for i in range(1, 11)),
                "foo-consolidated.safetensors",
            ],
            [f"model-0000{i}-of-00010.safetensors" for i in range(1, 11)],
            False,
        ),
        # If there is only a consolidated safetensor, that one should still be used.
        (
            "foo",
            ["consolidated.safetensors"],
            ["consolidated.safetensors"],
            False,
        ),
        # If the directory contains "consolidated" in its name, but its contents are sharded tensors.
        (
            "consolidated-model",
            [
                "model-00001-of-00002.safetensors",
                "model-000002-of-00002.safetensors",
                "consolidated.safetensors",
            ],
            ["model-00001-of-00002.safetensors", "model-000002-of-00002.safetensors"],
            False,
        ),
    ],
)
def test_load_weights_ignores_consolidated_ckpt_when_sharded_ckpt_exists(
    tmp_path,
    dir_name: str,
    safetensor_filenames: list[str],
    expected_safetensor_filenames: list[str],
    use_consolidated: bool,
):
    checkpoint_dir = tmp_path / dir_name
    checkpoint_dir.mkdir()
    for filename in safetensor_filenames:
        (checkpoint_dir / filename).touch()
    expected_safetensor_filenames = set(
        str(checkpoint_dir / filename) for filename in expected_safetensor_filenames
    )

    loader = HfWeightLoader()
    with (
        mock.patch.object(
            loader, "_map_safetensors_files", side_effect=MyError
        ) as load_weights_in_parallel,
        mock.patch.object(loader, "prefetch_files") as prefetch_files,
        pytest.raises(MyError),
    ):
        loader.load_weights(
            checkpoint_dir=str(checkpoint_dir), mapping=Mapping(), use_consolidated=use_consolidated
        )

    prefetch_files.assert_called_once()
    prefetched_files = prefetch_files.call_args[0][0]
    assert set(prefetched_files) == expected_safetensor_filenames

    load_weights_in_parallel.assert_called_once()
    loaded_weight_files = load_weights_in_parallel.call_args[0][0]
    assert set(loaded_weight_files) == expected_safetensor_filenames


def test_prefetch_skipped_when_checkpoint_exceeds_cgroup_budget(tmp_path, monkeypatch):
    # The prefetch policy is gated on cgroup-aware availability: a checkpoint
    # that fits host-wide memory but exceeds the cgroup budget skips
    # prefetch while normal weight loading proceeds.
    from types import SimpleNamespace

    from tensorrt_llm._torch.models.checkpoints.hf import rank_striped_read_ahead as read_ahead
    from tensorrt_llm._torch.models.checkpoints.hf import weight_loader as wl

    GiB = 1 << 30
    monkeypatch.delenv("TRTLLM_HF_WEIGHT_CACHE", raising=False)
    monkeypatch.delenv("TLLM_OVERRIDE_LAYER_NUM", raising=False)
    monkeypatch.setattr(wl, "ENABLE_MULTI_DEVICE", False)
    monkeypatch.setattr(
        read_ahead.psutil,
        "virtual_memory",
        lambda: SimpleNamespace(available=256 * GiB),
    )
    monkeypatch.setattr(read_ahead, "cgroup_available_host_memory", lambda: 32 * GiB)

    checkpoint_dir = tmp_path / "foo"
    checkpoint_dir.mkdir()
    sparse_file = checkpoint_dir / "model.safetensors"
    sparse_file.touch()
    os.truncate(sparse_file, 64 * GiB)
    assert os.path.getsize(sparse_file) == 64 * GiB

    # The prefetch must observe the cgroup-aware budget, not host-wide.
    assert wl.effective_available_host_memory() == 32 * GiB

    loader = HfWeightLoader()
    with (
        mock.patch.object(
            loader,
            "_map_safetensors_files",
            return_value=ConsumableWeightsDict({"foo.weight": object()}),
        ) as load_weights_in_parallel,
        mock.patch.object(loader, "prefetch_files") as prefetch_files,
    ):
        weights = loader.load_weights(str(checkpoint_dir), mapping=Mapping())

    prefetch_files.assert_not_called()
    load_weights_in_parallel.assert_called_once()
    assert set(weights.keys()) == {"foo.weight"}
    status = loader.last_checkpoint_io_status
    assert status.selected == "prefetch"
    assert status.effective == "native"
    assert "exceed available host memory" in status.fallback_reason


def test_rank_striped_fallback_skips_prefetch_on_cgroup_budget(tmp_path, monkeypatch):
    # Rank-striped admission rejects the load on its cgroup budget. The
    # prefetch fallback runs, skips the prefetch, and normal loading proceeds
    # to completion.
    from types import SimpleNamespace

    from tensorrt_llm._torch.models.checkpoints.hf import rank_striped_read_ahead as read_ahead
    from tensorrt_llm._torch.models.checkpoints.hf import weight_loader as wl

    GiB = 1 << 30
    monkeypatch.delenv("TRTLLM_HF_WEIGHT_CACHE", raising=False)
    monkeypatch.setattr(wl, "ENABLE_MULTI_DEVICE", False)
    monkeypatch.setattr(
        read_ahead.psutil,
        "virtual_memory",
        lambda: SimpleNamespace(available=256 * GiB),
    )
    monkeypatch.setattr(read_ahead, "cgroup_available_host_memory", lambda: 32 * GiB)

    checkpoint_dir = tmp_path / "foo"
    checkpoint_dir.mkdir()
    sparse_file = checkpoint_dir / "model.safetensors"
    sparse_file.touch()
    os.truncate(sparse_file, 64 * GiB)

    loader = HfWeightLoader(checkpoint_io_policy="read_ahead")
    with (
        mock.patch.object(
            loader,
            "_map_safetensors_files",
            return_value=ConsumableWeightsDict({"foo.weight": object()}),
        ) as load_weights_in_parallel,
        mock.patch.object(loader, "prefetch_files") as prefetch_files,
    ):
        with loader.open_weight_session(str(checkpoint_dir), mapping=Mapping()) as weights:
            assert set(weights.keys()) == {"foo.weight"}

    prefetch_files.assert_not_called()
    load_weights_in_parallel.assert_called_once()
    status = loader.last_checkpoint_io_status
    assert status.selected == "prefetch"
    assert status.effective == "native"
    assert "exceed available host memory" in status.fallback_reason


def test_weight_cache_reuses_raw_weights_with_fresh_consumable_wrapper(tmp_path, monkeypatch):
    monkeypatch.setenv("TRTLLM_HF_WEIGHT_CACHE", "1")

    checkpoint_dir = tmp_path / "foo"
    checkpoint_dir.mkdir()
    (checkpoint_dir / "model.safetensors").touch()

    raw_weight = object()
    loader = HfWeightLoader()

    with (
        mock.patch.object(
            loader,
            "_map_safetensors_files",
            return_value=ConsumableWeightsDict({"foo.weight": raw_weight}),
        ) as load_weights_in_parallel,
        mock.patch.object(loader, "prefetch_files"),
    ):
        first = loader.load_weights(str(checkpoint_dir), mapping=Mapping())
        assert first["foo.weight"] is raw_weight
        assert isinstance(first, ConsumableWeightsDict)
        assert first.mark_consumed("foo") == 1
        assert len(first) == 0

        second = loader.load_weights(str(checkpoint_dir), mapping=Mapping())

    load_weights_in_parallel.assert_called_once()
    assert isinstance(second, ConsumableWeightsDict)
    assert second.checkpoint_dir is None
    assert second.checkpoint_prefix == ""
    assert second["foo.weight"] is raw_weight


def test_weight_cache_evicts_before_load_on_miss(tmp_path, monkeypatch):
    # On a cross-model miss with a full cache (max_entries=1), the old entry
    # must be evicted BEFORE the new weights load, so CPU never holds both the
    # old (cached) and new (loading) weights at once (no transient 2x peak).

    monkeypatch.setenv("TRTLLM_HF_WEIGHT_CACHE", "1")
    monkeypatch.setenv("TRTLLM_HF_WEIGHT_CACHE_MAX_ENTRIES", "1")

    dir_a = tmp_path / "a"
    dir_a.mkdir()
    (dir_a / "model.safetensors").touch()
    dir_b = tmp_path / "b"
    dir_b.mkdir()
    (dir_b / "model.safetensors").touch()

    loader = HfWeightLoader()
    with mock.patch.object(loader, "prefetch_files"):
        with mock.patch.object(
            loader,
            "_map_safetensors_files",
            return_value=ConsumableWeightsDict({"foo.weight": object()}),
        ):
            loader.load_weights(str(dir_a), mapping=Mapping())
        assert len(wl._WEIGHT_CACHE) == 1

        def assert_room_freed_before_load(*args, **kwargs):
            # The old (A) entry must already be gone by the time B loads.
            assert len(wl._WEIGHT_CACHE) == 0
            return ConsumableWeightsDict({"foo.weight": object()})

        with mock.patch.object(
            loader,
            "_map_safetensors_files",
            side_effect=assert_room_freed_before_load,
        ):
            loader.load_weights(str(dir_b), mapping=Mapping())

    assert len(wl._WEIGHT_CACHE) == 1


def test_weight_cache_skips_checkpoint_larger_than_host_memory(tmp_path, monkeypatch):
    # A checkpoint that host memory cannot keep resident loads like a miss
    # every time: it is neither fingerprinted nor stored, so no later load
    # verifies it either, and the old entry is still evicted before it loads.

    monkeypatch.setenv("TRTLLM_HF_WEIGHT_CACHE", "1")
    monkeypatch.setenv("TRTLLM_HF_WEIGHT_CACHE_MAX_ENTRIES", "1")

    small_dir = tmp_path / "small"
    small_dir.mkdir()
    (small_dir / "model.safetensors").touch()
    large_dir = tmp_path / "large"
    large_dir.mkdir()
    (large_dir / "model.safetensors").write_bytes(b"\0" * 4096)
    # Below the admission headroom: an empty checkpoint fits, 4 KiB does not.
    monkeypatch.setattr(wl, "effective_available_host_memory", lambda: 1 << 20)

    loader = HfWeightLoader()
    with mock.patch.object(loader, "prefetch_files"):
        with mock.patch.object(
            loader,
            "_map_safetensors_files",
            return_value=ConsumableWeightsDict({"foo.weight": object()}),
        ):
            loader.load_weights(str(small_dir), mapping=Mapping())
        assert len(wl._WEIGHT_CACHE) == 1

        def assert_room_freed_before_load(*args, **kwargs):
            assert len(wl._WEIGHT_CACHE) == 0
            return ConsumableWeightsDict({"foo.weight": object()})

        with (
            mock.patch.object(
                loader,
                "_map_safetensors_files",
                side_effect=assert_room_freed_before_load,
            ) as load_weights_in_parallel,
            mock.patch.object(HfWeightLoader, "_fingerprint") as fingerprint,
        ):
            loader.load_weights(str(large_dir), mapping=Mapping())
            loader.load_weights(str(large_dir), mapping=Mapping())

    assert load_weights_in_parallel.call_count == 2
    fingerprint.assert_not_called()
    assert len(wl._WEIGHT_CACHE) == 0


def test_weight_cache_disabled_by_default(tmp_path, monkeypatch):
    monkeypatch.delenv("TRTLLM_HF_WEIGHT_CACHE", raising=False)

    checkpoint_dir = tmp_path / "foo"
    checkpoint_dir.mkdir()
    (checkpoint_dir / "model.safetensors").touch()

    loader = HfWeightLoader()

    with (
        mock.patch.object(
            loader,
            "_map_safetensors_files",
            side_effect=[
                ConsumableWeightsDict({"foo.weight": object()}),
                ConsumableWeightsDict({"foo.weight": object()}),
            ],
        ) as load_weights_in_parallel,
        mock.patch.object(loader, "prefetch_files"),
    ):
        loader.load_weights(str(checkpoint_dir), mapping=Mapping())
        loader.load_weights(str(checkpoint_dir), mapping=Mapping())

    assert load_weights_in_parallel.call_count == 2


def test_weight_cache_detects_inplace_mutation_and_reloads(tmp_path, monkeypatch):
    # The cache shares raw tensors across loads (read-only by contract). A
    # consumer mutating one in place (e.g. an in-place transform in a weight
    # mapper) must be detected on the next hit: the poisoned entry is dropped
    # and the weights are reloaded from disk instead of silently corrupted.
    import torch

    monkeypatch.setenv("TRTLLM_HF_WEIGHT_CACHE", "1")

    checkpoint_dir = tmp_path / "foo"
    checkpoint_dir.mkdir()
    (checkpoint_dir / "model.safetensors").touch()

    loader = HfWeightLoader()

    def fresh_weights(*args, **kwargs):
        return ConsumableWeightsDict({"a.weight": torch.ones(64)})

    with (
        mock.patch.object(
            loader, "_map_safetensors_files", side_effect=fresh_weights
        ) as load_weights_in_parallel,
        mock.patch.object(loader, "prefetch_files"),
    ):
        first = loader.load_weights(str(checkpoint_dir), mapping=Mapping())
        first["a.weight"].neg_()  # in-place mutation through the shared tensor

        second = loader.load_weights(str(checkpoint_dir), mapping=Mapping())

    assert load_weights_in_parallel.call_count == 2  # poisoned hit -> reload
    assert torch.equal(second["a.weight"], torch.ones(64))  # clean weights


def _record_local_allgather(monkeypatch, record) -> None:
    """Make the local MPI communicator record each allgather of one rank."""

    def allgather(value):
        record("allgather")
        return [value]

    monkeypatch.setattr(wl, "ENABLE_MULTI_DEVICE", True)
    monkeypatch.setattr(wl, "mpi_disabled", lambda: False)
    monkeypatch.setattr(wl, "local_mpi_comm", lambda: mock.Mock(allgather=allgather))


def test_cache_hit_and_miss_issue_identical_collectives(tmp_path, monkeypatch):
    # Rank-local caches can diverge, so a hit on one rank and a miss on
    # another must enqueue the SAME collectives in the same order (the two
    # allgathers of the prefetch) or the job deadlocks. Record the sequence
    # each path produces and compare.
    monkeypatch.setenv("TRTLLM_HF_WEIGHT_CACHE", "1")
    monkeypatch.setattr(wl, "effective_available_host_memory", lambda: 1 << 60)

    checkpoint_dir = tmp_path / "foo"
    checkpoint_dir.mkdir()
    (checkpoint_dir / "model.safetensors").touch()

    loader = HfWeightLoader()
    sequences = {"miss": [], "hit": []}
    current: list = []

    _record_local_allgather(monkeypatch, lambda name: current.append(name))

    with (
        mock.patch.object(
            loader,
            "_map_safetensors_files",
            return_value=ConsumableWeightsDict({"foo.weight": object()}),
        ),
        mock.patch.object(loader, "prefetch_files"),
    ):
        current = sequences["miss"]
        loader.load_weights(str(checkpoint_dir), mapping=Mapping())
        current = sequences["hit"]
        loader.load_weights(str(checkpoint_dir), mapping=Mapping())

    assert sequences["miss"] == ["allgather", "allgather"]
    assert sequences["hit"] == sequences["miss"]  # divergence-safe ordering


def test_cache_skip_issues_the_miss_collectives(tmp_path, monkeypatch):
    # Ranks check host memory on their own, so near the limit one rank can
    # skip the cache while another misses: the skip must enqueue the same
    # collectives as a miss (the two allgathers of the prefetch).

    monkeypatch.setenv("TRTLLM_HF_WEIGHT_CACHE", "1")
    monkeypatch.setattr(wl, "effective_available_host_memory", lambda: 1 << 60)

    checkpoint_dir = tmp_path / "foo"
    checkpoint_dir.mkdir()
    (checkpoint_dir / "model.safetensors").write_bytes(b"\0" * 4096)

    loader = HfWeightLoader()
    sequences = {"miss": [], "skip": []}
    current: list = []

    _record_local_allgather(monkeypatch, lambda name: current.append(name))

    with (
        mock.patch.object(
            loader,
            "_map_safetensors_files",
            return_value=ConsumableWeightsDict({"foo.weight": object()}),
        ),
        mock.patch.object(loader, "prefetch_files"),
    ):
        current = sequences["miss"]
        loader.load_weights(str(checkpoint_dir), mapping=Mapping())
        HfWeightLoader._clear_weight_cache()
        # Below the admission headroom: the 4 KiB checkpoint does not fit.
        monkeypatch.setattr(wl, "effective_available_host_memory", lambda: 1 << 20)
        current = sequences["skip"]
        loader.load_weights(str(checkpoint_dir), mapping=Mapping())

    assert sequences["miss"] == ["allgather", "allgather"]
    assert sequences["skip"] == sequences["miss"]
    assert len(wl._WEIGHT_CACHE) == 0


def test_prefetch_one_file_reports_full_file_in_bounded_windows(tmp_path, monkeypatch):
    # Prefetch must never hold more than one window per thread in memory:
    # whole-file reads pinned up to hundreds of GB across ranks on slow
    # storage and OOMed the host. The madvise-populate path and the chunked
    # read fallback share the same window size, so this holds on whichever
    # path the host kernel supports; every byte must be reported exactly
    # once, including a trailing partial window.

    monkeypatch.setattr(wl, "_PREFETCH_CHUNK_SIZE_BYTES", mmap.PAGESIZE)
    file = tmp_path / "model.safetensors"
    payload = os.urandom(3 * mmap.PAGESIZE + 137)  # not a multiple of the window size
    file.write_bytes(payload)

    reported: list[int] = []
    HfWeightLoader()._prefetch_one_file(str(file), report_progress=reported.append)

    assert sum(reported) == len(payload)
    assert max(reported) <= mmap.PAGESIZE


def test_prefetch_one_file_chunked_fallback_when_populate_unsupported(tmp_path, monkeypatch):
    # Force the MADV_POPULATE_READ path to report "unsupported" so the chunked
    # readinto fallback is exercised even on kernels that support population.

    monkeypatch.setattr(wl, "_PREFETCH_CHUNK_SIZE_BYTES", mmap.PAGESIZE)
    monkeypatch.setattr(wl, "populate_file_pages", lambda *args, **kwargs: 0)
    file = tmp_path / "model.safetensors"
    payload = os.urandom(2 * mmap.PAGESIZE + 57)
    file.write_bytes(payload)

    reported: list[int] = []
    HfWeightLoader()._prefetch_one_file(str(file), report_progress=reported.append)

    assert sum(reported) == len(payload)
    assert max(reported) <= mmap.PAGESIZE


def test_prefetch_one_file_resumes_reads_after_partial_populate(tmp_path, monkeypatch):
    # If population stops early (e.g. a transient madvise failure), the
    # chunked reads must resume from that offset: every byte prefetched and
    # reported exactly once, none twice.

    monkeypatch.setattr(wl, "_PREFETCH_CHUNK_SIZE_BYTES", mmap.PAGESIZE)

    def partial_populate(file_name, window_bytes, on_window=None):
        if on_window is not None:
            on_window(mmap.PAGESIZE)
        return mmap.PAGESIZE

    monkeypatch.setattr(wl, "populate_file_pages", partial_populate)
    file = tmp_path / "model.safetensors"
    payload = os.urandom(3 * mmap.PAGESIZE + 137)
    file.write_bytes(payload)

    reported: list[int] = []
    HfWeightLoader()._prefetch_one_file(str(file), report_progress=reported.append)

    assert sum(reported) == len(payload)


def test_prefetch_one_file_raises_when_the_file_cannot_be_read():
    # The caller records the error, so a file that was not read does not
    # count as prefetched.
    with pytest.raises(FileNotFoundError):
        HfWeightLoader()._prefetch_one_file("/nonexistent/model.safetensors")


def test_prefetch_status_is_native_when_a_file_cannot_be_read(tmp_path, monkeypatch):
    # A file can become unreadable after the prefetch reads its size. The I/O
    # status must then report effective=native and give the read error.
    monkeypatch.delenv("TRTLLM_HF_WEIGHT_CACHE", raising=False)
    monkeypatch.delenv("TLLM_OVERRIDE_LAYER_NUM", raising=False)
    monkeypatch.setattr(wl, "ENABLE_MULTI_DEVICE", False)
    # CPU-only CI has no CUDA device from which local_mpi_rank can derive a rank.
    monkeypatch.setattr(wl, "local_mpi_rank", lambda: 0)
    monkeypatch.setattr(wl, "local_mpi_size", lambda: 1)

    checkpoint_dir = tmp_path / "foo"
    checkpoint_dir.mkdir()
    shard = checkpoint_dir / "model.safetensors"
    shard.write_bytes(b"\0" * 4096)

    def remove_the_shard_after_the_size_check():
        shard.unlink()
        return 1 << 40  # plenty of host memory

    # The prefetch reads the available host memory after the file sizes.
    monkeypatch.setattr(
        wl, "effective_available_host_memory", remove_the_shard_after_the_size_check
    )
    loader = HfWeightLoader()
    with (
        mock.patch.object(
            loader,
            "_map_safetensors_files",
            return_value=ConsumableWeightsDict({"foo.weight": object()}),
        ),
        mock.patch.object(wl.logger, "warning") as warning,
    ):
        loader.load_weights(str(checkpoint_dir), mapping=Mapping())

    status = loader.last_checkpoint_io_status
    assert status.selected == "prefetch"
    assert status.effective == "native"
    # The reason names the error type and errno. The warning gives the full error.
    assert status.fallback_reason == (
        f"reading the checkpoint files failed (FileNotFoundError, errno {errno.ENOENT})"
    )
    prefetch_warnings = [
        call.args[0] for call in warning.call_args_list if "Not prefetching" in call.args[0]
    ]
    assert len(prefetch_warnings) == 1 and str(shard) in prefetch_warnings[0]


class _TwoRankNode:
    """A node communicator of two local ranks, as local rank 0 sees it.

    Each allgather returns the value of this rank and the value of the peer.
    ``peer_values`` gives one function for each allgather. The function makes
    the value of the peer from the value of this rank.
    """

    def __init__(self, *peer_values):
        self.sent = []
        self._peer_values = iter(peer_values)

    @staticmethod
    def Get_rank():
        return 0

    @staticmethod
    def Get_size():
        return 2

    def allgather(self, value):
        self.sent.append(value)
        return [value, next(self._peer_values)(value)]


def _two_rank_prefetch_loader(tmp_path, monkeypatch, node) -> tuple[HfWeightLoader, Path]:
    """Return a prefetch loader whose local MPI communicator is ``node``, and its 4 KiB shard."""
    monkeypatch.delenv("TRTLLM_HF_WEIGHT_CACHE", raising=False)
    monkeypatch.delenv("TLLM_OVERRIDE_LAYER_NUM", raising=False)
    monkeypatch.setattr(wl, "ENABLE_MULTI_DEVICE", True)
    monkeypatch.setattr(wl, "mpi_disabled", lambda: False)
    monkeypatch.setattr(wl, "local_mpi_comm", lambda: node)
    monkeypatch.setattr(wl, "effective_available_host_memory", lambda: 1 << 40)
    shard = tmp_path / "model.safetensors"
    shard.write_bytes(b"\0" * 4096)
    return HfWeightLoader(checkpoint_io_policy="prefetch"), shard


@pytest.mark.parametrize("failing_rank", [0, 1])
def test_prefetch_preparation_error_reaches_every_local_rank(tmp_path, monkeypatch, failing_rank):
    # A rank that cannot read config.json joins both prefetch allgathers, so no
    # peer waits in one. Then every rank raises. The failing rank keeps its error.
    if failing_rank == 0:
        healthy_peer = wl._PrefetchObservation(
            error=None,
            lazy=False,
            files=(str(tmp_path / "model.safetensors"),),
            backing_files=((0, 0, 4096),),
            available_memory=1 << 40,
        )
        node = _TwoRankNode(lambda _observation: healthy_peer, lambda _reason: None)
        expected = pytest.raises(OSError, match="^rank-local config failure$")
    else:
        node = _TwoRankNode(
            lambda observation: observation._replace(error="OSError: rank-local config failure"),
            lambda _reason: None,
        )
        expected = pytest.raises(
            RuntimeError,
            match="^Local rank 1 failed to prepare the checkpoint prefetch: "
            "OSError: rank-local config failure$",
        )
    loader, _ = _two_rank_prefetch_loader(tmp_path, monkeypatch, node)
    if failing_rank == 0:

        def fail_config(_checkpoint_dir):
            raise OSError("rank-local config failure")

        monkeypatch.setattr(HfWeightLoader, "_checkpoint_model_type", staticmethod(fail_config))
    with (
        mock.patch.object(loader, "prefetch_files") as prefetch_files,
        mock.patch.object(loader, "_map_safetensors_files") as map_files,
        expected,
    ):
        loader.load_weights(str(tmp_path), mapping=Mapping())

    assert len(node.sent) == 2
    prefetch_files.assert_not_called()
    map_files.assert_not_called()


def test_prefetch_raises_on_every_local_rank_when_a_peer_lists_no_files(tmp_path, monkeypatch):
    # A peer that lists no SafeTensors file would load other files than this
    # rank. Both ranks join both allgathers, then raise.
    node = _TwoRankNode(
        lambda observation: observation._replace(files=(), backing_files=()), lambda _reason: None
    )
    loader, _ = _two_rank_prefetch_loader(tmp_path, monkeypatch, node)
    with (
        mock.patch.object(loader, "prefetch_files") as prefetch_files,
        mock.patch.object(loader, "_map_safetensors_files") as map_files,
        pytest.raises(RuntimeError, match="different checkpoint formats"),
    ):
        loader.load_weights(str(tmp_path), mapping=Mapping())

    assert len(node.sent) == 2
    prefetch_files.assert_not_called()
    map_files.assert_not_called()


@pytest.mark.parametrize("peer_change", ["files", "inode", "size"])
def test_prefetch_status_is_native_when_local_ranks_select_different_files(
    tmp_path, monkeypatch, peer_change
):
    # The ranks divide one ordered file list among them. When the lists or the
    # files behind them differ, no rank reads, and each rank maps its own files.
    def peer_observation(observation):
        if peer_change == "files":
            return observation._replace(
                files=(*observation.files, "/peer/other.safetensors"),
                backing_files=(*observation.backing_files, (0, 0, 1)),
            )
        ((device, inode, size),) = observation.backing_files
        if peer_change == "inode":
            return observation._replace(backing_files=((device, inode + 1, size),))
        return observation._replace(backing_files=((device, inode, size + 1),))

    node = _TwoRankNode(peer_observation, lambda reason: reason)
    loader, shard = _two_rank_prefetch_loader(tmp_path, monkeypatch, node)
    with (
        mock.patch.object(loader, "prefetch_files") as prefetch_files,
        mock.patch.object(
            loader, "_map_safetensors_files", return_value=ConsumableWeightsDict({})
        ) as map_files,
    ):
        loader.load_weights(str(tmp_path), mapping=Mapping())

    status = loader.last_checkpoint_io_status
    assert (status.selected, status.effective) == ("prefetch", "native")
    assert status.fallback_reason == "local ranks selected different checkpoint files"
    assert node.sent[1] == status.fallback_reason
    prefetch_files.assert_not_called()
    map_files.assert_called_once_with([str(shard)])


def test_prefetch_status_is_native_when_the_thread_pool_cannot_start(tmp_path, monkeypatch):
    # A thread pool that cannot start a thread raises RuntimeError. The rank
    # still joins the outcome allgather, and the model reads the files on demand.
    class _PoolWithoutThreads:
        def __init__(self, max_workers):
            del max_workers

        def __enter__(self):
            return self

        def __exit__(self, *exc_info):
            return False

        def submit(self, fn, *args):
            raise RuntimeError("can't start new thread")

    node = _TwoRankNode(lambda observation: observation, lambda _reason: None)
    loader, _ = _two_rank_prefetch_loader(tmp_path, monkeypatch, node)
    monkeypatch.setattr(wl, "ThreadPoolExecutor", _PoolWithoutThreads)
    with (
        mock.patch.object(
            loader, "_map_safetensors_files", return_value=ConsumableWeightsDict({})
        ) as map_files,
        mock.patch.object(wl.logger, "warning") as warning,
    ):
        loader.load_weights(str(tmp_path), mapping=Mapping())

    reason = "reading the checkpoint files failed (RuntimeError)"
    status = loader.last_checkpoint_io_status
    assert (status.effective, status.fallback_reason) == ("native", reason)
    assert node.sent[1] == reason
    map_files.assert_called_once()
    assert any("can't start new thread" in call.args[0] for call in warning.call_args_list)


def test_prefetch_without_mpi_reads_the_files_of_its_gpu(tmp_path, monkeypatch):
    # Without MPI, the processes of a node divide the files by GPU index. A
    # process on GPU 2 of 8 reads files 2 and 10 of 12. With one shard, it
    # reads no file and reports native: it cannot learn whether a peer read it.
    monkeypatch.delenv("TRTLLM_HF_WEIGHT_CACHE", raising=False)
    monkeypatch.delenv("TLLM_OVERRIDE_LAYER_NUM", raising=False)
    monkeypatch.setattr(wl, "ENABLE_MULTI_DEVICE", True)
    monkeypatch.setattr(wl, "mpi_disabled", lambda: True)
    monkeypatch.setattr(wl, "local_mpi_rank", lambda: 2)
    monkeypatch.setattr(wl.torch.cuda, "device_count", lambda: 8)
    monkeypatch.setattr(
        wl, "local_mpi_comm", mock.Mock(side_effect=AssertionError("must not use MPI"))
    )
    monkeypatch.setattr(wl, "effective_available_host_memory", lambda: 1 << 40)
    files = [str(tmp_path / f"model-{index:05d}.safetensors") for index in range(12)]
    loader = HfWeightLoader(checkpoint_io_policy="prefetch")
    with mock.patch.object(loader, "_prefetch_one_file") as prefetch_one_file:
        loader.prefetch_files(files)

    assert [call.args[0] for call in prefetch_one_file.call_args_list] == [files[2], files[10]]

    shard = tmp_path / "model.safetensors"
    shard.write_bytes(b"\0" * 4096)
    with (
        mock.patch.object(loader, "_prefetch_one_file") as prefetch_one_file,
        mock.patch.object(
            loader, "_map_safetensors_files", return_value=ConsumableWeightsDict({})
        ) as map_files,
    ):
        loader.load_weights(str(tmp_path), mapping=Mapping())

    status = loader.last_checkpoint_io_status
    assert (status.selected, status.effective) == ("prefetch", "native")
    assert status.fallback_reason == (
        "without MPI, the processes divide the files by GPU index, and this process has no file"
    )
    prefetch_one_file.assert_not_called()
    map_files.assert_called_once_with([str(shard)])


def test_prefetch_files_reads_every_file_after_a_failed_read(tmp_path, monkeypatch):
    # The rank has more files than threads. A failed read must not cancel
    # the queued reads of its other files. The process has the only GPU.
    monkeypatch.setattr(wl, "mpi_disabled", lambda: True)
    monkeypatch.setattr(wl, "local_mpi_rank", lambda: 0)
    monkeypatch.setattr(wl.torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(wl.multiprocessing, "cpu_count", lambda: 1)
    files = [str(tmp_path / f"model-{index:05d}.safetensors") for index in range(8)]
    read_files = []
    read_lock = threading.Lock()

    def read(file_name, _report_progress=None):
        with read_lock:
            read_files.append(file_name)
        if file_name == files[0]:
            raise OSError(errno.EIO, "cannot read the file", file_name)
        # The other reads take time, so that most of them are still queued
        # when the first read fails.
        time.sleep(0.05)

    loader = HfWeightLoader()
    with mock.patch.object(loader, "_prefetch_one_file", side_effect=read):
        with pytest.raises(OSError, match="cannot read the file"):
            loader.prefetch_files(files)

    assert sorted(read_files) == files


def test_prefetch_one_file_logs_partial_populate_once(tmp_path, monkeypatch):
    # A populate that consistently stops partway must be visible in the log
    # (once per process, with the populated byte count) — otherwise every
    # file silently pays for both a partial populate and a chunked read.

    monkeypatch.setattr(wl, "_PREFETCH_CHUNK_SIZE_BYTES", mmap.PAGESIZE)
    monkeypatch.setattr(wl, "_PREFETCH_FALLBACK_LOGGED", threading.Event())

    def partial_populate(file_name, window_bytes, on_window=None):
        if on_window is not None:
            on_window(mmap.PAGESIZE)
        return mmap.PAGESIZE

    monkeypatch.setattr(wl, "populate_file_pages", partial_populate)
    file = tmp_path / "model.safetensors"
    file.write_bytes(os.urandom(2 * mmap.PAGESIZE))

    with mock.patch.object(wl.logger, "info") as info:
        HfWeightLoader()._prefetch_one_file(str(file))
        HfWeightLoader()._prefetch_one_file(str(file))  # must not log again

    partial_logs = [c for c in info.call_args_list if "stopped after" in str(c)]
    assert len(partial_logs) == 1
    assert str(mmap.PAGESIZE) in str(partial_logs[0])


def test_prefetch_one_file_fallback_logs_once_across_threads(tmp_path, monkeypatch):
    # The once-per-process fallback log must stay single-shot when many files
    # fall back concurrently: the check-and-set is atomic under a lock.
    from concurrent.futures import ThreadPoolExecutor

    monkeypatch.setattr(wl, "_PREFETCH_CHUNK_SIZE_BYTES", mmap.PAGESIZE)
    monkeypatch.setattr(wl, "_PREFETCH_FALLBACK_LOGGED", threading.Event())

    num_threads = 8
    barrier = threading.Barrier(num_threads)

    def unsupported_populate(file_name, window_bytes, on_window=None):
        barrier.wait()  # line every thread up just before the guarded log
        return 0

    monkeypatch.setattr(wl, "populate_file_pages", unsupported_populate)
    files = []
    for i in range(num_threads):
        file = tmp_path / f"model-{i}.safetensors"
        file.write_bytes(os.urandom(mmap.PAGESIZE))
        files.append(str(file))

    loader = HfWeightLoader()
    with mock.patch.object(wl.logger, "info") as info:
        with ThreadPoolExecutor(max_workers=num_threads) as pool:
            list(pool.map(loader._prefetch_one_file, files))

    fallback_logs = [c for c in info.call_args_list if "chunked reads" in str(c)]
    assert len(fallback_logs) == 1


def test_read_file_in_chunks_no_buffer_when_nothing_to_read(tmp_path, monkeypatch):
    # When population covered the whole file, the fallback must return before
    # allocating its buffer: with this chunk size an allocation attempt would
    # raise MemoryError, so returning 0 proves the allocation was skipped.

    monkeypatch.setattr(wl, "_PREFETCH_CHUNK_SIZE_BYTES", 1 << 62)
    payload = os.urandom(mmap.PAGESIZE)
    file = tmp_path / "model.safetensors"
    file.write_bytes(payload)

    assert HfWeightLoader._read_file_in_chunks(str(file), offset=len(payload)) == 0


def test_prefetch_one_file_no_fallback_log_when_fully_populated(tmp_path, monkeypatch):
    monkeypatch.setattr(wl, "_PREFETCH_CHUNK_SIZE_BYTES", mmap.PAGESIZE)
    monkeypatch.setattr(wl, "_PREFETCH_FALLBACK_LOGGED", threading.Event())
    payload = os.urandom(2 * mmap.PAGESIZE)

    def full_populate(file_name, window_bytes, on_window=None):
        if on_window is not None:
            on_window(len(payload))
        return len(payload)

    monkeypatch.setattr(wl, "populate_file_pages", full_populate)
    file = tmp_path / "model.safetensors"
    file.write_bytes(payload)

    with mock.patch.object(wl.logger, "info") as info:
        HfWeightLoader()._prefetch_one_file(str(file))

    assert not [c for c in info.call_args_list if "chunked reads" in str(c)]


def test_prefetch_files_emits_progress_heartbeat(tmp_path, monkeypatch):
    # The heartbeat is what keeps a slow prefetch observable (and alive under
    # output-stall watchdogs); with the log interval forced to zero it must
    # fire for every chunk.

    monkeypatch.setattr(wl, "_PREFETCH_CHUNK_SIZE_BYTES", mmap.PAGESIZE)
    monkeypatch.setattr(wl, "_PREFETCH_LOG_INTERVAL_SEC", 0.0)
    # prefetch_files shards its input across the local ranks; pin to a single
    # rank so the asserted file set does not depend on how tests are launched.
    single_rank = mock.Mock(**{"Get_rank.return_value": 0, "Get_size.return_value": 1})
    files = []
    for i in range(3):
        file = tmp_path / f"model-0000{i}-of-00003.safetensors"
        file.write_bytes(os.urandom(4 * mmap.PAGESIZE))
        files.append(str(file))

    with mock.patch.object(wl.logger, "info") as info:
        HfWeightLoader().prefetch_files(files, single_rank)

    progress_logs = [call for call in info.call_args_list if "Prefetch progress" in str(call)]
    # Every chunk logs when the interval is zero: 3 files x 4 KB at a 1 KB
    # chunk size means at least 12 heartbeats (short reads only add more).
    assert len(progress_logs) >= 12


@pytest.mark.parametrize("policy", ["native", "prefetch"])
@pytest.mark.parametrize("model_type", ["kimi_k3", "glm5_next"])
def test_lazy_load_records_the_checkpoint_dir(tmp_path, monkeypatch, model_type, policy):
    """A model that re-opens shards itself needs the directory back.

    Kimi K3 streams its rank-local experts per shard file to avoid holding
    the whole mapping open. A lazy slice does not carry its file, and
    transformers 5.x no longer sets ``PretrainedConfig._name_or_path``, so
    without this the model silently fell back to the shared mapping and the
    step was OOM-killed.

    The prefetch policy reads a lazy checkpoint into the page cache first,
    as it does the other checkpoints. The native policy reads nothing in
    advance.
    """

    import safetensors.torch
    import torch

    # The prefetch decision must not depend on the memory of the test host.
    monkeypatch.setattr(wl, "effective_available_host_memory", lambda: 1 << 40)
    # The test runs in one process. Do not use MPI for the prefetch collectives.
    monkeypatch.setattr(wl, "ENABLE_MULTI_DEVICE", False)
    (tmp_path / "config.json").write_text(json.dumps({"model_type": model_type}))
    stored = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    shard = tmp_path / "model-00001-of-00001.safetensors"
    safetensors.torch.save_file({"w": stored}, shard)

    loader = HfWeightLoader(checkpoint_io_policy=policy)
    try:
        with mock.patch.object(loader, "prefetch_files") as prefetch_files:
            weights = loader.load_weights(str(tmp_path), Mapping())
        assert isinstance(weights, ConsumableWeightsDict)
        assert weights.checkpoint_dir == str(tmp_path)
        assert not torch.is_tensor(weights["w"])
        torch.testing.assert_close(weights["w"][:], stored, rtol=0, atol=0)
        if policy == "prefetch":
            prefetch_files.assert_called_once_with([str(shard)])
        else:
            prefetch_files.assert_not_called()
        assert loader.last_checkpoint_io_status.effective == policy
    finally:
        loader.cleanup()


@pytest.mark.parametrize("model_type", _LAZY_SAFETENSORS_MODEL_TYPES)
def test_requires_lazy_safetensors_for_every_listed_model_type(
    tmp_path: Path, model_type: str
) -> None:
    """Each model type in the table routes to the lazy (mmapped) load path."""
    (tmp_path / "config.json").write_text(json.dumps({"model_type": model_type}))
    assert HfWeightLoader._requires_lazy_safetensors(str(tmp_path)) is True


@pytest.mark.parametrize("config", [{"model_type": "llama"}, {}])
def test_requires_lazy_safetensors_is_false_for_other_checkpoints(
    tmp_path: Path, config: dict[str, str]
) -> None:
    """Any other model type, or no model type at all, takes the eager path."""
    (tmp_path / "config.json").write_text(json.dumps(config))
    assert HfWeightLoader._requires_lazy_safetensors(str(tmp_path)) is False


def test_requires_lazy_safetensors_is_false_without_a_config(tmp_path: Path) -> None:
    """A directory without config.json cannot opt in to lazy loading."""
    assert HfWeightLoader._requires_lazy_safetensors(str(tmp_path)) is False

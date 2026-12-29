# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
import gc
import glob
import json
import multiprocessing
import os
import re
import threading
import time
from collections import OrderedDict
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import Any, Callable, List, NamedTuple

import safetensors
import torch
import tqdm
from mpi4py import MPI as _MPI

from tensorrt_llm._errors import ModelLoadError
from tensorrt_llm._torch.mmap_utils import (SafetensorsPreader, is_nfs_file,
                                            populate_file_pages,
                                            read_safetensors_header_bytes,
                                            register_read_ahead_dir,
                                            safetensors_layout_is_valid,
                                            unregister_read_ahead_dir)
from tensorrt_llm._torch.models.checkpoints.base_weight_loader import (
    BaseWeightLoader, ConsumableWeightsDict)
from tensorrt_llm._torch.models.checkpoints.checkpoint_catalog import \
    CheckpointCatalog
from tensorrt_llm._torch.models.checkpoints.hf.checkpoint_catalog import (
    _read_safetensors_header, build_safetensors_checkpoint_catalog)
from tensorrt_llm._torch.models.checkpoints.hf.rank_striped_read_ahead import (
    RankStripedReadAheadSession, build_local_plan, close_node_communicator,
    coordinate_error, effective_available_host_memory, memory_admission)
from tensorrt_llm._torch.models.modeling_utils import (
    register_checkpoint_weight_loader, run_concurrently)
from tensorrt_llm._utils import (ENABLE_MULTI_DEVICE, local_mpi_comm,
                                 local_mpi_rank, local_mpi_size, mpi_comm,
                                 mpi_disabled)
from tensorrt_llm.checkpoint_format import CheckpointFormat
from tensorrt_llm.llmapi.llm_args import CheckpointIOPolicy
from tensorrt_llm.logger import logger
from tensorrt_llm.mapping import Mapping

_WEIGHT_CACHE_ENV = "TRTLLM_HF_WEIGHT_CACHE"
_WEIGHT_CACHE_MAX_ENTRIES_ENV = "TRTLLM_HF_WEIGHT_CACHE_MAX_ENTRIES"
_SUPPORTED_IO_POLICIES = (CheckpointIOPolicy.NATIVE,
                          CheckpointIOPolicy.PREFETCH,
                          CheckpointIOPolicy.READ_AHEAD)
# If the user requests ``MODEL_STREAMER``, `HfWeightLoader` can still be used
# to read a draft checkpoint.
_SUPPORTED_REQUESTED_IO_POLICIES = (
    CheckpointIOPolicy.AUTO,
    CheckpointIOPolicy.MODEL_STREAMER) + _SUPPORTED_IO_POLICIES
# The reason that `auto` records when it selects prefetch for a load that
# read-ahead supports. On NFS, prefetch reads a checkpoint that fits in host
# memory faster than read-ahead does.
_AUTO_NFS_PREFETCH_REASON = (
    "auto selects prefetch for a checkpoint on NFS that fits in the available "
    "memory of each node")
# Model families whose checkpoints are too large to materialize in host RAM;
# their models stream rank-local slices out of the lazy mmapped handles. The
# gate reads the raw config.json, so it names the checkpoint's own model_type.
_LAZY_SAFETENSORS_MODEL_TYPES = ("kimi_k3", "kimi_k31", "kimi_linear",
                                 "glm5_next", "glm5_next_text", "muse_spark",
                                 "nemotron4", "nemotron4_text", "inkling2")
# Default to a single cached checkpoint: each entry pins a full copy of the
# raw weights in CPU RAM, so callers wanting cross-model caching must opt in
# via TRTLLM_HF_WEIGHT_CACHE_MAX_ENTRIES.
_DEFAULT_WEIGHT_CACHE_MAX_ENTRIES = 1
_WEIGHT_CACHE_LOCK = threading.Lock()
_WEIGHT_CACHE: OrderedDict[tuple, tuple[dict[str, Any],
                                        dict[str, tuple]]] = OrderedDict()

# Prefetch warms the OS page cache with mmap + madvise(MADV_POPULATE_READ)
# (no user-space copy, no anonymous buffer), falling back to chunked reads
# through one bounded buffer per in-flight file where unsupported. Both paths
# work in fixed-size windows and emit a progress log at a fixed cadence so
# that a slow prefetch produces observable output instead of minutes of
# silence.
_PREFETCH_CHUNK_SIZE_BYTES = 64 * 1024 * 1024
_PREFETCH_LOG_INTERVAL_SEC = 60.0
# Log the chunked-read fallback once per process instead of once per file;
# the lock makes the check-and-set atomic across concurrent prefetch threads.
_PREFETCH_FALLBACK_LOGGED = threading.Event()
_PREFETCH_FALLBACK_LOG_LOCK = threading.Lock()
# Decoder layers only; other stacks (e.g. a vision encoder) are read everywhere.
_LAYER_IN_NAME = re.compile(r"^(?:(?:language_)?model\.){0,2}layers\.(\d+)\.")
_EXPERT_IN_NAME = re.compile(r"\.experts\.(\d+)\.")
# _LAYER_IN_NAME on the raw JSON header, where each tensor name follows a quote.
_LAYER_IN_HEADER = re.compile(
    rb'"(?:(?:language_)?model\.){0,2}layers\.(\d+)\.')


def _first_layer(path: str) -> int:
    """The lowest decoder layer a SafeTensors file holds, or -1 if it holds none."""
    fd = os.open(path, os.O_RDONLY)
    try:
        header = read_safetensors_header_bytes(fd, path)
    finally:
        os.close(fd)
    return min(map(int, _LAYER_IN_HEADER.findall(header)), default=-1)


def _join_reasons(reason: str | None, other: str | None) -> str | None:
    """Join two fallback reasons in their order, and do not repeat ``other``."""
    if not reason:
        return other
    if not other or other in reason:
        return reason
    return f"{reason}; {other}"


@contextmanager
def _gc_paused():
    """Pause the cyclic GC while ~1M header entries are created: the
    collections their allocations trigger rescan the whole process heap
    (9 s -> 3 s per rank for Kimi K3's 96 shards)."""
    enabled = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if enabled:
            gc.enable()


def _rank_read_set(mapping: Mapping, model) -> tuple | None:
    """The PP layers and EP slice this rank loads; None if it loads all."""
    config = getattr(model, "model_config", None)
    if config is None:
        return None
    num_layers = getattr(config.pretrained_config, "num_hidden_layers", None)
    layers = (frozenset(mapping.pp_layers(num_layers))
              if mapping.has_pp() and num_layers else None)
    # The MoE load balancer places experts by its own assignment.
    ep_size = mapping.moe_ep_size if config.moe_load_balancer is None else 1
    if layers is None and ep_size == 1:
        return None
    return (layers, num_layers, mapping.is_last_pp_rank(), ep_size,
            mapping.moe_ep_rank)


def _node_read_extents(stats, read_sets) -> list[tuple[str, int, int]]:
    """The (path, offset, length) ranges any of a node's ranks reads."""
    from tensorrt_llm._torch.moe.fused_moe.interface import \
        _compute_ep_partition

    def indices(name):  # (layer, expert), None where the name has none
        return tuple(match and int(match.group(1))
                     for match in (_LAYER_IN_NAME.search(name),
                                   _EXPERT_IN_NAME.search(name)))

    # Parse the headers directly: a validated checkpoint catalog of ~1M
    # tensors (Kimi K3) takes ~13 s per rank, the headers ~2 s.
    tensors = []  # (path, start, end, layer, expert)
    for path, _ in stats:
        _, header_bytes, header = _read_safetensors_header(path)
        for name, info in header.items():
            if name != "__metadata__":
                begin, end = info["data_offsets"]
                tensors.append((path, 8 + header_bytes + begin,
                                8 + header_bytes + end, *indices(name)))
    tensors.sort(key=lambda tensor: tensor[:2])
    num_experts = 1 + max(
        (tensor[4] for tensor in tensors if tensor[4] is not None), default=-1)

    def is_read(layer, expert, read_set) -> bool:
        layers, num_layers, is_last_stage, ep_size, ep_rank = read_set
        if layers is not None and layer is not None:
            if layer < num_layers and layer not in layers:
                return False
            # Layers past the decoder (e.g. MTP) live on the last stage.
            if layer >= num_layers and not is_last_stage:
                return False
        if ep_size > 1 and expert is not None:
            _, start, end = _compute_ep_partition(num_experts, ep_size, ep_rank)
            return start <= expert < end
        return True

    extents = []  # [path, start, end], coalesced in file order
    for path, start, end, layer, expert in tensors:
        if not any(is_read(layer, expert, s) for s in read_sets):
            continue
        if extents and extents[-1][0] == path and extents[-1][2] >= start:
            extents[-1][2] = end
        else:
            extents.append([path, start, end])
    return [(path, start, end - start) for path, start, end in extents]


class _LazySafetensorsWeights(ConsumableWeightsDict):
    """Keep lazy safetensors handles alive only while a load uses them."""

    def __init__(self, weights: dict[str, Any], handles: list[Any]) -> None:
        super().__init__(weights)
        self._handles = handles

    def clear(self) -> None:
        super().clear()
        self._handles.clear()


@dataclass
class _CheckpointIOStatus:
    requested: CheckpointIOPolicy
    selected: CheckpointIOPolicy
    activated: bool = False
    effective: str = "none"
    fallback_reason: str | None = None
    # Time `open_weight_session` took to hand out the weights: policy checks
    # across ranks, file mapping and starting the background readers, or the
    # load that replaces read-ahead.
    preparation_seconds: float = 0.0
    # Time `open_weight_session` took to close: waiting for every rank and
    # stopping the background readers. When read-ahead falls back on more
    # than one rank, it is the wait for the other ranks. Else it is 0.
    finalization_seconds: float = 0.0


class _PrefetchObservation(NamedTuple):
    """What one local rank found before the prefetch.

    The local ranks exchange these values in the first prefetch collective.
    """

    # The error that stopped the preparation of the rank, or None.
    error: str | None
    # Whether the model reads the checkpoint through lazy slices.
    lazy: bool
    # The SafeTensors files of the load, in load order.
    files: tuple[str, ...]
    # The device, inode and size of each file, or None when the rank cannot
    # read them.
    backing_files: tuple[tuple[int, int, int], ...] | None
    # The host memory that the rank can use.
    available_memory: int


@register_checkpoint_weight_loader(CheckpointFormat.MX)
@register_checkpoint_weight_loader(CheckpointFormat.MISTRAL)
@register_checkpoint_weight_loader(CheckpointFormat.MISTRAL_LARGE_3)
@register_checkpoint_weight_loader(CheckpointFormat.HF)
class HfWeightLoader(BaseWeightLoader):
    """
    Loads weights from SafeTensors/bin/pth files.
    """

    # Compatibility defaults for subclasses written before this class gained
    # checkpoint I/O state. Their constructors may not call super().__init__().
    _checkpoint_io_policy = CheckpointIOPolicy.PREFETCH
    _requested_checkpoint_io_policy = CheckpointIOPolicy.PREFETCH
    _selection_fallback_reason: str | None = None
    _partial_model_loading = False
    _last_checkpoint_io_status = _CheckpointIOStatus(
        requested=CheckpointIOPolicy.PREFETCH,
        selected=CheckpointIOPolicy.PREFETCH,
    )

    def __init__(self,
                 checkpoint_io_policy: CheckpointIOPolicy
                 | str = CheckpointIOPolicy.PREFETCH,
                 *,
                 requested_checkpoint_io_policy: CheckpointIOPolicy | str
                 | None = None,
                 selection_fallback_reason: str | None = None,
                 partial_model_loading: bool = False) -> None:
        self._partial_model_loading = partial_model_loading
        self._configure_checkpoint_io_policy(
            checkpoint_io_policy,
            requested_checkpoint_io_policy=requested_checkpoint_io_policy,
            selection_fallback_reason=selection_fallback_reason,
        )

    def _configure_checkpoint_io_policy(
        self,
        checkpoint_io_policy: CheckpointIOPolicy | str,
        *,
        requested_checkpoint_io_policy: CheckpointIOPolicy | str | None = None,
        selection_fallback_reason: str | None = None,
    ) -> None:
        """Apply a pre-materialization policy selection."""
        checkpoint_io_policy = CheckpointIOPolicy(checkpoint_io_policy)
        if checkpoint_io_policy not in _SUPPORTED_IO_POLICIES:
            supported = tuple(policy.value for policy in _SUPPORTED_IO_POLICIES)
            raise ValueError("checkpoint_io_policy must be one of "
                             f"{supported}, got {checkpoint_io_policy.value!r}")
        requested_checkpoint_io_policy = CheckpointIOPolicy(
            requested_checkpoint_io_policy or checkpoint_io_policy)
        if requested_checkpoint_io_policy not in _SUPPORTED_REQUESTED_IO_POLICIES:
            supported = tuple(policy.value
                              for policy in _SUPPORTED_REQUESTED_IO_POLICIES)
            raise ValueError("requested_checkpoint_io_policy must be one of "
                             f"{supported}, got "
                             f"{requested_checkpoint_io_policy.value!r}")
        self._checkpoint_io_policy = checkpoint_io_policy
        self._requested_checkpoint_io_policy = requested_checkpoint_io_policy
        self._selection_fallback_reason = selection_fallback_reason
        self._last_checkpoint_io_status = _CheckpointIOStatus(
            requested=requested_checkpoint_io_policy,
            selected=checkpoint_io_policy,
            fallback_reason=selection_fallback_reason)

    @property
    def checkpoint_io_policy(self) -> CheckpointIOPolicy:
        return self._checkpoint_io_policy

    @property
    def last_checkpoint_io_status(self) -> _CheckpointIOStatus:
        return replace(self._last_checkpoint_io_status)

    def record_session_timings(self,
                               *,
                               preparation_seconds: float,
                               finalization_seconds: float = 0.0) -> None:
        """Record how long the last weight session took to start and to finish.

        This loader's ``open_weight_session`` calls this, and
        ``last_checkpoint_io_status`` reports the times. The status object is
        replaced, not changed in
        place: a subclass that does not call ``__init__`` shares the
        class-level default status with all other such subclasses.

        Args:
            preparation_seconds: time the session took to hand out the weights
            finalization_seconds: time the session took to close; 0 when the
                session has nothing to finish
        """
        self._last_checkpoint_io_status = replace(
            self._last_checkpoint_io_status,
            preparation_seconds=preparation_seconds,
            finalization_seconds=finalization_seconds)

    def _reset_checkpoint_io_status(self) -> None:
        self._last_checkpoint_io_status = _CheckpointIOStatus(
            requested=self._requested_checkpoint_io_policy,
            selected=self._checkpoint_io_policy,
            fallback_reason=self._selection_fallback_reason,
        )

    def _log_checkpoint_io_status(self) -> None:
        status = self._last_checkpoint_io_status
        fallback_reason = (status.fallback_reason
                           or "none").replace("\r", "\\r").replace("\n", "\\n")
        logger.info(
            f"Checkpoint I/O policy: requested={status.requested}, "
            f"selected={status.selected}, activated={status.activated}, "
            f"effective={status.effective}, fallback_reason="
            f"{fallback_reason}.")

    @staticmethod
    def _is_weight_cache_enabled() -> bool:
        return os.environ.get(_WEIGHT_CACHE_ENV,
                              "0").lower() in ("1", "true", "yes", "on")

    @staticmethod
    def _weight_cache_max_entries() -> int:
        try:
            return max(
                0,
                int(
                    os.environ.get(_WEIGHT_CACHE_MAX_ENTRIES_ENV,
                                   _DEFAULT_WEIGHT_CACHE_MAX_ENTRIES)))
        except ValueError:
            logger.warning(
                f"Invalid {_WEIGHT_CACHE_MAX_ENTRIES_ENV} value; disabling HF weight cache."
            )
            return 0

    @staticmethod
    def _can_cache_weights(weight_files: List[str]) -> bool:
        """Whether host memory can keep these checkpoint files resident.

        SafeTensors weights are read from the file pages when a tensor is
        first accessed, so a cache entry does not keep a copy of them in RAM.
        Storing an entry and checking it on a hit both sample every tensor,
        which reads any page that is not resident from storage. For a
        checkpoint that does not fit in host memory, each store and each hit
        therefore reads most of the checkpoint from storage.

        Each rank applies the rank-striped read-ahead's ``memory_admission``
        to its own available host memory. Ranks near the limit may decide
        differently; they stay in step because a load that skips the cache
        runs the same collectives as a miss.
        """
        checkpoint_bytes = sum(os.path.getsize(f) for f in weight_files)
        available_bytes = effective_available_host_memory()
        admitted, headroom = memory_admission(checkpoint_bytes, available_bytes)
        if not admitted:
            logger.warning(
                "Not using the raw HF weight cache for this load: checkpoint "
                f"bytes ({checkpoint_bytes}) exceed available host memory "
                f"({available_bytes}) after startup headroom ({headroom}).")
        return admitted

    @staticmethod
    def _weight_files_cache_key(weight_files: List[str],
                                use_consolidated: bool) -> tuple:
        file_fingerprint = []
        for file_name in sorted(weight_files):
            stat = os.stat(file_name)
            file_fingerprint.append(
                (os.path.abspath(file_name), stat.st_size, stat.st_mtime_ns))
        return (tuple(file_fingerprint), use_consolidated)

    @staticmethod
    def _clear_weight_cache() -> None:
        with _WEIGHT_CACHE_LOCK:
            _WEIGHT_CACHE.clear()

    @staticmethod
    def _evict_to_make_room() -> None:
        """Evict LRU entries on a miss BEFORE the new load, so CPU never holds
        the old (cached) and new (loading) weights at once (a ~2x peak)."""
        max_entries = HfWeightLoader._weight_cache_max_entries()
        if max_entries <= 0:
            return
        with _WEIGHT_CACHE_LOCK:
            while len(_WEIGHT_CACHE) >= max_entries:
                _WEIGHT_CACHE.popitem(last=False)

    @staticmethod
    def _tensor_sig(t: torch.Tensor) -> tuple:
        """A cheap integrity fingerprint: shape, dtype and a sampled sum.

        Recomputing the same sum over the same (unmutated) memory is exactly
        deterministic, so plain equality detects in-place mutation. Sampling
        up to 1024 strided elements keeps this at microseconds per tensor.
        """
        flat = t.detach().reshape(-1)
        stride = max(1, flat.numel() // 1024)
        sample = flat[::stride][:1024]
        return (tuple(t.shape), str(t.dtype),
                float(torch.nan_to_num(sample.float()).sum()))

    @staticmethod
    def _fingerprint(weights: dict[str, Any]) -> dict[str, tuple]:
        return {
            key: HfWeightLoader._tensor_sig(value)
            for key, value in weights.items() if torch.is_tensor(value)
        }

    @staticmethod
    def _cache_loaded_weights(cache_key: tuple,
                              loaded_weights: dict[str, Any]) -> None:
        max_entries = HfWeightLoader._weight_cache_max_entries()
        if max_entries <= 0:
            return

        weights = dict(loaded_weights)
        # Fingerprint outside the lock; the cache shares tensors across loads
        # (read-only by contract), and the fingerprint turns a violation of
        # that contract into a detected, self-healing miss instead of
        # silently corrupted weights (see _get_cached_weights).
        sigs = HfWeightLoader._fingerprint(weights)
        # Room was already made by the caller-side evict-before-load in
        # _look_up_weight_cache (the load-bearing one for the memory peak).
        with _WEIGHT_CACHE_LOCK:
            _WEIGHT_CACHE[cache_key] = (weights, sigs)

    @staticmethod
    def _get_cached_weights(cache_key: tuple) -> ConsumableWeightsDict | None:
        with _WEIGHT_CACHE_LOCK:
            entry = _WEIGHT_CACHE.get(cache_key)
            if entry is None:
                return None
            weights, sigs = entry
            _WEIGHT_CACHE.move_to_end(cache_key)
        # Integrity check: cached tensors are shared, so an earlier consumer
        # mutating them in place (e.g. an in-place transform in a weight
        # mapper) would poison every later load. Detect it, name the culprit
        # keys, drop the entry and let the caller reload from disk.
        mutated = [
            key for key, sig in sigs.items()
            if HfWeightLoader._tensor_sig(weights[key]) != sig
        ]
        if mutated:
            logger.warning(
                "HF weight cache entry was mutated in place since it was "
                f"stored (keys: {mutated[:5]}{'...' if len(mutated) > 5 else ''}); "
                "dropping it and reloading from disk. Weight preprocessing "
                "must not mutate raw checkpoint tensors.")
            with _WEIGHT_CACHE_LOCK:
                if _WEIGHT_CACHE.get(cache_key) is entry:
                    del _WEIGHT_CACHE[cache_key]
            return None
        # Return a fresh dict wrapper because model loaders call
        # mark_consumed(). Tensor values are intentionally shared: this
        # cache targets read-only raw checkpoint tensors, not per-config
        # materialized module weights.
        return ConsumableWeightsDict(dict(weights))

    def _look_up_weight_cache(
        self, weight_files: List[str], use_consolidated: bool
    ) -> tuple[tuple | None, ConsumableWeightsDict | None]:
        """Look up the files in the optional raw-weight cache.

        On a miss, evict entries before the load, so that CPU never holds the
        old cached and the new loading weights at once. A checkpoint that host
        memory cannot keep resident gets no cache key. This runs no collective.

        Returns:
            The cache key and the cached weights. The key is None when the load
            must not store the weights. The weights are None on a miss.
        """
        if not self._is_weight_cache_enabled():
            return None, None
        if not self._can_cache_weights(weight_files):
            self._evict_to_make_room()
            return None, None
        cache_key = self._weight_files_cache_key(weight_files, use_consolidated)
        cached_weights = self._get_cached_weights(cache_key)
        if cached_weights is None:
            self._evict_to_make_room()
        else:
            logger.info("Reusing cached HF checkpoint weights.")
        return cache_key, cached_weights

    def _with_weight_cache(
        self,
        weight_files: List[str],
        use_consolidated: bool,
        load_fn,
        cache_lookup: tuple[tuple | None, ConsumableWeightsDict | None]
        | None = None
    ) -> ConsumableWeightsDict:
        """Wrap ``load_fn`` with the optional raw-weight cache.

        Key -> hit -> evict-before-load -> load -> store. ``cache_lookup`` is
        the result of `_look_up_weight_cache` for the same files, or None to
        look them up here.
        """
        if cache_lookup is None:
            cache_lookup = self._look_up_weight_cache(weight_files,
                                                      use_consolidated)
        cache_key, cached_weights = cache_lookup
        if cached_weights is not None:
            return cached_weights
        weights = load_fn()
        if cache_key is not None:
            self._cache_loaded_weights(cache_key, weights)
        return weights

    @staticmethod
    def _checkpoint_model_type(checkpoint_dir: str) -> str | None:
        """Return the ``model_type`` of the checkpoint's raw config.json.

        Return None when the checkpoint has no config.json. Other read and
        parse errors propagate, because a rank must not load the checkpoint in
        a different mode than its peers.
        """
        try:
            with open(os.path.join(checkpoint_dir, "config.json")) as f:
                return json.load(f).get("model_type")
        except FileNotFoundError:
            return None

    @staticmethod
    def _requires_lazy_safetensors(checkpoint_dir: str) -> bool:
        """Whether this checkpoint must stay mmapped instead of being read
        into host RAM.

        The listed model families ship checkpoints too large to materialize
        in host RAM (several hundred GiB to well over a TB; Kimi K3 is about
        1.5 TB), and their models stream rank-local slices (expert-parallel
        expert ranges) out of the lazy handles during `load_weights`.
        """
        return (HfWeightLoader._checkpoint_model_type(checkpoint_dir)
                in _LAZY_SAFETENSORS_MODEL_TYPES)

    def _load_lazy_safetensors(
            self,
            checkpoint_dir: str,
            use_consolidated: bool = False,
            *,
            file_backed: bool = False,
            weight_files: list[str] | None = None) -> dict[str, Any]:
        """Return a dict of name -> lazy safetensors slices.

        Values are PySafeSlice-like lazy slices (``SafetensorsPreader``):
        ``v[:]`` (or any indexing) reads only the requested bytes of the
        file. This lets a model's ``load_weights`` stream a huge checkpoint
        and read only its rank-local shard (e.g. Kimi K3 expert-parallel
        expert slices) without ever holding the full checkpoint in RAM.

        With `file_backed`, the values are `safetensors.safe_open` slices.
        Indexing such a slice gives a view of the file mapping. The view
        uses page cache that the ranks of a node share, not private memory.
        Use `file_backed` when the model keeps whole tensors on the host.

        ``weight_files`` gives the SafeTensors files that every rank of the
        load found, in load order. When it is None, this lists the files.
        """
        if weight_files is None:
            # Same sharded-vs-consolidated selection as the eager path: when
            # both flavors are present, keep only the requested one.
            weight_files = self._selected_safetensors_files(
                checkpoint_dir, use_consolidated)
        if not weight_files:
            raise ModelLoadError(f"No safetensors files in {checkpoint_dir}.")
        weights: dict[str, Any] = {}
        handles = []
        with _gc_paused():
            for file_name in weight_files:
                handle = (safetensors.safe_open(
                    file_name, framework="pt", device="cpu")
                          if file_backed else SafetensorsPreader(file_name))
                handles.append(handle)
                for name in handle.keys():
                    weights[name] = handle.get_slice(name)
        logger.info(f"Lazily opened {len(weight_files)} safetensors files "
                    f"({len(weights)} tensors) from {checkpoint_dir}")
        # The slices need their file handles, but the checkpoint loader
        # outlives this load through KV-cache construction. Keep ownership on
        # the returned container so the mappings are released with the other
        # transient source weights when ModelLoader.load() returns.
        lazy_weights = _LazySafetensorsWeights(weights, handles)
        # A lazy slice does not carry the file it came from, and a model that
        # wants to re-open shards itself (Kimi K3 streams rank-local experts
        # per shard file, precisely to avoid holding this mapping open) has no
        # other reliable source: transformers no longer sets
        # ``PretrainedConfig._name_or_path``.
        lazy_weights.checkpoint_dir = checkpoint_dir
        return lazy_weights

    def load_weights(self,
                     checkpoint_dir: str,
                     mapping: Mapping,
                     use_consolidated: bool = False,
                     **kwargs) -> dict[str, Any]:
        """Load synchronously without activating session-scoped read-ahead.

        The `read_ahead` policy falls back to `prefetch` here.
        """
        self._reset_checkpoint_io_status()
        status = self._last_checkpoint_io_status
        if self._checkpoint_io_policy == CheckpointIOPolicy.READ_AHEAD:
            status.selected = CheckpointIOPolicy.PREFETCH
            status.fallback_reason = (
                "rank-striped read-ahead requires open_weight_session() to "
                "overlap I/O with model materialization")
            message = (
                "Checkpoint I/O policy is falling back for a sessionless "
                f"load: requested={status.requested}, "
                f"selected={status.selected}, reason={status.fallback_reason}.")
            logger.info(message)
        weights = self._load_weights_native(
            checkpoint_dir,
            mapping,
            use_consolidated,
            _allow_prefetch=status.selected == CheckpointIOPolicy.PREFETCH,
            **kwargs)
        self._log_checkpoint_io_status()
        return weights

    @contextmanager
    def open_weight_session(self,
                            checkpoint_dir: str,
                            mapping: Mapping,
                            use_consolidated: bool = False,
                            **kwargs) -> Iterator[dict[str, Any]]:
        """Keep opt-in read-ahead alive through model materialization.

        Copy the yielded weights into the model inside the ``with`` block.
        Every rank must enter and leave the block, because starting and
        finishing read-ahead are collective. Afterwards,
        `last_checkpoint_io_status` reports the policy that took effect and
        how long the session took to start and to finish.
        """
        preparation_started = time.perf_counter()
        self._reset_checkpoint_io_status()
        status = self._last_checkpoint_io_status

        # prepare the weights: native or prefetch load, a fallback from
        # read-ahead, or read-ahead
        session: RankStripedReadAheadSession | None = None
        # The ranks of a read-ahead load exchange the result of the copy, also
        # when read-ahead falls back. Then no rank continues after a peer
        # failed.
        copy_communicator = None
        if self._checkpoint_io_policy != CheckpointIOPolicy.READ_AHEAD:
            weights = self._load_weights_native(
                checkpoint_dir,
                mapping,
                use_consolidated,
                _allow_prefetch=self._checkpoint_io_policy ==
                CheckpointIOPolicy.PREFETCH,
                **kwargs)
            self._log_checkpoint_io_status()
        else:
            active_communicator = self._active_communicator()
            mapping_error = None
            communicator_size = (None if active_communicator is None else
                                 active_communicator.Get_size())
            if (communicator_size is not None
                    and mapping.world_size != communicator_size):
                mapping_error = RuntimeError(
                    "Rank-striped read-ahead requires mapping.world_size to "
                    "match the active MPI communicator size "
                    f"({communicator_size}); received {mapping.world_size}.")
            coordinated_mapping_error = coordinate_error(
                active_communicator,
                "rank-striped mapping validation",
                mapping_error,
            )
            if coordinated_mapping_error is not None:
                weights = self._fallback_from_read_ahead(
                    checkpoint_dir,
                    mapping,
                    use_consolidated,
                    str(coordinated_mapping_error),
                    active_communicator=active_communicator,
                    allow_prefetch=False,
                    **kwargs,
                )
            elif mapping.world_size > 1 and active_communicator is None:
                weights = self._fallback_from_read_ahead(
                    checkpoint_dir,
                    mapping,
                    use_consolidated,
                    "distributed rank-striped read-ahead requires an active MPI communicator",
                    # Ray workers intentionally disable MPI. Keep the
                    # per-process prefetch in that supported mode.
                    allow_prefetch=mpi_disabled(),
                    **kwargs,
                )
            else:
                weights, session = self._start_rank_striped_read_ahead(
                    checkpoint_dir,
                    mapping,
                    use_consolidated,
                    active_communicator,
                    **kwargs,
                )
            if (session is None and communicator_size is not None
                    and communicator_size > 1):
                # The session finish runs this exchange when a session exists.
                copy_communicator = active_communicator
        preparation_seconds = time.perf_counter() - preparation_started
        self.record_session_timings(preparation_seconds=preparation_seconds)

        # hand the weights to the caller's with-block, then finish read-ahead
        body_error = None
        read_ahead_dir = os.path.abspath(checkpoint_dir)
        if session is not None:
            # The session reads the mapped files ahead. Keep their page cache
            # until the reader of this session finishes. A mapping that fails
            # raises before this line, so it leaves no registration.
            register_read_ahead_dir(read_ahead_dir)
        try:
            with self.keep_prefetched_page_cache(checkpoint_dir):
                yield weights
        except BaseException as error:
            body_error = error
            raise
        finally:
            if session is not None:
                finalization_started = time.perf_counter()
                try:
                    self._finish_read_ahead_session(session, body_error)
                finally:
                    unregister_read_ahead_dir(read_ahead_dir)
                    self.record_session_timings(
                        preparation_seconds=preparation_seconds,
                        finalization_seconds=time.perf_counter() -
                        finalization_started)
            elif copy_communicator is not None:
                finalization_started = time.perf_counter()
                try:
                    copy_error = coordinate_error(copy_communicator,
                                                  "model materialization",
                                                  body_error)
                finally:
                    self.record_session_timings(
                        preparation_seconds=preparation_seconds,
                        finalization_seconds=time.perf_counter() -
                        finalization_started)
                # Keep the error of the with-block. Without one, raise the
                # error of a peer.
                if body_error is None and copy_error is not None:
                    raise copy_error

    @contextmanager
    def keep_prefetched_page_cache(self, checkpoint_dir: str) -> Iterator[None]:
        """Keep the page cache of the files that the last load prefetched.

        Use this around the copy of the weights into the model. Some models
        drop the page cache of each checkpoint file that they finish, while
        the other ranks of the node still read that file. When the last load
        did not prefetch the files, this keeps nothing.

        Args:
            checkpoint_dir: checkpoint that the last load read
        """
        if (self._last_checkpoint_io_status.effective
                != CheckpointIOPolicy.PREFETCH):
            yield
            return
        directory = os.path.abspath(checkpoint_dir)
        register_read_ahead_dir(directory)
        try:
            yield
        finally:
            unregister_read_ahead_dir(directory)

    def _finish_read_ahead_session(self, session: RankStripedReadAheadSession,
                                   body_error: BaseException | None) -> None:
        """Finish read-ahead after the caller's with-block and record the outcome.

        Called by `open_weight_session` when its with-block ends.

        Raises:
            Exception: finishing failed and the with-block itself did not
                fail. When the with-block failed, its error is kept instead.
        """
        status = self._last_checkpoint_io_status
        try:
            read_error = session.finish(body_error)
        except Exception as error:
            status.effective = "none"
            if body_error is None:
                status.fallback_reason = str(error)
                self._log_checkpoint_io_status()
                raise
            status.fallback_reason = (
                "model materialization failed: "
                f"{type(body_error).__name__}: {body_error}")
            self._log_checkpoint_io_status()
            # Preserve the specific local error (for example, CUDA OOM) instead
            # of finish()'s rank-coordinated wrapper.
            logger.error(
                "Rank-striped model materialization failed; preserving "
                "the original exception. Coordinated session result: "
                f"{type(error).__name__}: {error}")
            return

        if read_error is None:
            status.effective = CheckpointIOPolicy.READ_AHEAD
        else:
            # Read-ahead is advisory. The native mmap/materialization
            # path succeeded, so never retry a partially mutated model.
            status.effective = CheckpointIOPolicy.NATIVE
            status.fallback_reason = str(read_error)
            logger.warning("Rank-striped read-ahead degraded after activation; "
                           "keeping the successfully materialized model: "
                           f"{read_error}")
        self._log_checkpoint_io_status()

    @staticmethod
    def _active_communicator():
        """Return the communicator used by the selected policy."""
        if not ENABLE_MULTI_DEVICE or mpi_disabled():
            return None
        return mpi_comm()

    @staticmethod
    def _selected_safetensors_files(checkpoint_dir: str,
                                    use_consolidated: bool) -> list[str]:
        weight_files = sorted(glob.glob(f"{checkpoint_dir}/*.safetensors"))
        filtered_weight_files = [
            path for path in weight_files
            if ("consolidated" in os.path.split(path)[1]) == use_consolidated
        ]
        return filtered_weight_files or weight_files

    def _files_with_key_prefixes(
            self, weight_files: list[str],
            key_prefixes: tuple[str, ...] | None) -> list[str]:
        """Return the files whose SafeTensors headers hold keys under ``key_prefixes``.

        Every file is returned if none holds such a key; an unreadable header raises ``ValueError``.
        """
        # The raw weight cache is keyed by file set; a full read lets the draft reuse the target's entry.
        if (not key_prefixes or not weight_files
                or (self._is_weight_cache_enabled()
                    and self._weight_cache_max_entries() > 0)):
            return weight_files
        selected = []
        for path in weight_files:
            _, _, header = _read_safetensors_header(path)
            if any(key != "__metadata__" and key.startswith(key_prefixes)
                   for key in header):
                selected.append(path)
        if not selected:
            return weight_files
        logger.debug(f"Reading {len(selected)} of {len(weight_files)} "
                     f"checkpoint files that hold {key_prefixes} keys.")
        return selected

    def build_checkpoint_catalog(
            self,
            checkpoint_dir: str,
            use_consolidated: bool = False) -> CheckpointCatalog | None:
        """Inspect the selected eager SafeTensors files without reading payloads."""
        if self._requires_lazy_safetensors(checkpoint_dir):
            return None
        if (self._partial_model_loading
                or int(os.environ.get("TLLM_OVERRIDE_LAYER_NUM", "0")) != 0):
            return None
        weight_files = self._selected_safetensors_files(checkpoint_dir,
                                                        use_consolidated)
        if not weight_files:
            return None
        return build_safetensors_checkpoint_catalog(weight_files)

    def _close_unactivated_session(
            self,
            session,
            node_communicator,
            active_communicator,
            phase: str,
            *,
            preserve_node_communicator: bool = False) -> None:
        cleanup_error = None
        try:
            if session is not None:
                cleanup_error = (session.cancel_reads()
                                 if preserve_node_communicator else
                                 session.cancel_and_close())
            elif not preserve_node_communicator:
                close_node_communicator(node_communicator)
        except Exception as error:
            cleanup_error = error
        coordinated_cleanup_error = coordinate_error(active_communicator, phase,
                                                     cleanup_error)
        if coordinated_cleanup_error is not None:
            raise coordinated_cleanup_error

    def _fallback_from_read_ahead(self,
                                  checkpoint_dir: str,
                                  mapping: Mapping,
                                  use_consolidated: bool,
                                  reason: str,
                                  active_communicator=None,
                                  node_communicator=None,
                                  session=None,
                                  *,
                                  allow_prefetch: bool | None = None,
                                  weight_files: list[str] | None = None,
                                  **kwargs) -> dict[str, Any]:
        """Load with the prefetch policy, or with native I/O, instead of read-ahead.

        Args:
            checkpoint_dir: checkpoint to read
            mapping: parallel mapping of this rank
            use_consolidated: whether to read the consolidated file
            reason: why read-ahead does not run
            active_communicator: communicator of the load, or None
            node_communicator: node communicator of the load, or None
            session: read-ahead session to close, or None
            allow_prefetch: whether the load can prefetch. None allows it
                unless a distributed load has no node communicator.
            weight_files: SafeTensors files that every rank of the load
                found, or None to list them again
            **kwargs: other arguments of `_load_weights_native`

        Returns:
            The weights of the checkpoint.
        """
        fallback_communicator = node_communicator
        if (fallback_communicator is None
                and (active_communicator is None
                     or active_communicator.Get_size() == 1)):
            fallback_communicator = active_communicator
        if allow_prefetch is None:
            allow_prefetch = not (mapping.world_size > 1
                                  and fallback_communicator is None)
        status = self._last_checkpoint_io_status
        status.selected = (CheckpointIOPolicy.PREFETCH
                           if allow_prefetch else CheckpointIOPolicy.NATIVE)
        status.activated = False
        status.fallback_reason = reason
        message = ("Checkpoint I/O policy is falling back before model "
                   f"materialization: requested={status.requested}, "
                   f"selected={status.selected}, reason={reason}.")
        if status.requested == CheckpointIOPolicy.READ_AHEAD:
            logger.warning(message)
        else:
            logger.info(message)
        try:
            self._close_unactivated_session(
                session,
                node_communicator,
                active_communicator,
                "rank-striped fallback reader cleanup",
                preserve_node_communicator=True,
            )
        except BaseException:
            try:
                close_node_communicator(node_communicator)
            except Exception as close_error:
                logger.error(
                    "Failed to close the rank-striped node communicator after "
                    "reader cleanup failed: "
                    f"{type(close_error).__name__}: {close_error}")
            raise

        def load_fallback() -> dict[str, Any]:
            return self._load_weights_native(
                checkpoint_dir,
                mapping,
                use_consolidated,
                _local_communicator=fallback_communicator,
                _allow_prefetch=allow_prefetch,
                _weight_files=weight_files,
                **kwargs)

        load_error = None
        try:
            weights = load_fallback()
        except BaseException as error:
            # The load runs its node collectives on every rank, also after a
            # local error. So every rank reaches the consensus below, and all
            # ranks raise the same error.
            load_error = error
            weights = None
        close_error = None
        try:
            close_node_communicator(node_communicator)
        except Exception as error:
            close_error = error
        coordinated_load_error = coordinate_error(active_communicator,
                                                  "rank-striped fallback load",
                                                  load_error)
        coordinated_close_error = coordinate_error(
            active_communicator, "rank-striped fallback cleanup", close_error)
        if coordinated_load_error is not None:
            status.effective = "none"
            status.fallback_reason = str(coordinated_load_error)
            self._log_checkpoint_io_status()
            if coordinated_close_error is not None:
                logger.error("Rank-striped cleanup also failed during the "
                             f"fallback load: {coordinated_close_error}")
            raise coordinated_load_error
        if coordinated_close_error is not None:
            status.effective = "none"
            status.fallback_reason = str(coordinated_close_error)
            self._log_checkpoint_io_status()
            raise coordinated_close_error
        assert weights is not None
        self._log_checkpoint_io_status()
        return weights

    def _start_rank_striped_read_ahead(
        self,
        checkpoint_dir: str,
        mapping: Mapping,
        use_consolidated: bool,
        active_communicator,
        **kwargs,
    ) -> tuple[dict[str, Any], RankStripedReadAheadSession | None]:
        """Load via read-ahead, or fall back to prefetch or native."""
        node_communicator = None
        split_error = None
        try:
            if (active_communicator is not None
                    and active_communicator.Get_size() > 1):
                node_communicator = active_communicator.Split_type(
                    _MPI.COMM_TYPE_SHARED)
        except Exception as error:
            split_error = error
        coordinated_split_error = coordinate_error(
            active_communicator, "rank-striped node communicator creation",
            split_error)
        if coordinated_split_error is not None:
            self._close_unactivated_session(
                None, node_communicator, active_communicator,
                "rank-striped node communicator cleanup")
            return self._fallback_from_read_ahead(checkpoint_dir, mapping,
                                                  use_consolidated,
                                                  str(coordinated_split_error),
                                                  active_communicator,
                                                  **kwargs), None

        weight_files = []
        stats = []
        available_memory = 0
        read_set = None
        on_nfs = False
        eligibility_reason = None
        preflight_error = None
        try:
            weight_files = self._files_with_key_prefixes(
                self._selected_safetensors_files(checkpoint_dir,
                                                 use_consolidated),
                kwargs.get("key_prefixes"))
            stats = [(path, os.stat(path)) for path in weight_files]
            if (self._requested_checkpoint_io_policy == CheckpointIOPolicy.AUTO
                    and stats):
                # Check one file of each device that holds the checkpoint.
                files_by_device = {stat.st_dev: path for path, stat in stats}
                on_nfs = all(map(is_nfs_file, files_by_device.values()))
            if not weight_files:
                eligibility_reason = "no SafeTensors checkpoint files were found"
            elif (self._is_weight_cache_enabled()
                  and self._weight_cache_max_entries() > 0):
                eligibility_reason = "the raw HF weight cache is enabled"
            elif (self._partial_model_loading
                  or int(os.environ.get("TLLM_OVERRIDE_LAYER_NUM", "0")) != 0):
                eligibility_reason = "partial model loading was requested"
            read_set = _rank_read_set(mapping, kwargs.get("model"))
            available_memory = effective_available_host_memory()
        except Exception as error:
            preflight_error = error

        coordinated_preflight_error = coordinate_error(
            active_communicator, "rank-striped preflight", preflight_error)
        if coordinated_preflight_error is not None:
            return self._fallback_from_read_ahead(
                checkpoint_dir, mapping, use_consolidated,
                str(coordinated_preflight_error), active_communicator,
                node_communicator, **kwargs), None

        local_rank = 0
        local_size = 1
        read_sets = [read_set]
        extents = []
        prefers_prefetch = False
        node_error = None
        try:
            backing_signature = tuple(
                (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)
                for _, stat in stats)
            if node_communicator is not None:
                local_rank = node_communicator.Get_rank()
                local_size = node_communicator.Get_size()
                observations = node_communicator.allgather(
                    (backing_signature, available_memory, read_set))
                if any(observation[0] != observations[0][0]
                       for observation in observations[1:]):
                    eligibility_reason = (
                        "node-local ranks resolved different backing files")
                available_memory = min(observation[1]
                                       for observation in observations)
                read_sets = [observation[2] for observation in observations]
            extents = [(path, 0, stat.st_size) for path, stat in stats]
            # Whole files stream fastest; narrow to the node's tensors only
            # when the checkpoint does not fit.
            fits, _ = memory_admission(sum(s.st_size for _, s in stats),
                                       available_memory)
            prefers_prefetch = eligibility_reason is None and fits and on_nfs
            if eligibility_reason is None and None not in read_sets and not fits:
                with _gc_paused():
                    extents = _node_read_extents(stats, read_sets)
        except Exception as error:
            node_error = error

        coordinated_node_error = coordinate_error(
            active_communicator, "rank-striped node preflight", node_error)
        if coordinated_node_error is not None:
            self._close_unactivated_session(
                None, node_communicator, active_communicator,
                "rank-striped node preflight cleanup")
            return self._fallback_from_read_ahead(checkpoint_dir, mapping,
                                                  use_consolidated,
                                                  str(coordinated_node_error),
                                                  active_communicator,
                                                  **kwargs), None

        file_sizes = [(path, stat.st_size) for path, stat in stats]
        checkpoint_bytes = sum(size for _, size in file_sizes)
        node_bytes = sum(length for _, _, length in extents)
        admitted, headroom = memory_admission(node_bytes, available_memory)
        if eligibility_reason is None and not admitted:
            eligibility_reason = (
                f"bytes this node reads ({node_bytes}) exceed available "
                f"host memory ({available_memory}) after startup headroom "
                f"({headroom})")

        discovery_signature = tuple(
            (os.path.basename(path), size) for path, size in file_sizes)
        local_selection = (discovery_signature, eligibility_reason,
                           prefers_prefetch)
        selections = ([local_selection] if active_communicator is None else
                      active_communicator.allgather(local_selection))
        if any(selection[0] != selections[0][0]
               for selection in selections[1:]):
            self._close_unactivated_session(
                None, node_communicator, active_communicator,
                "rank-striped discovery mismatch cleanup")
            raise RuntimeError(
                "SafeTensors checkpoint discovery must match "
                f"across model-load ranks; received {selections}.")
        fallback_reasons = [(rank, selection[1])
                            for rank, selection in enumerate(selections)
                            if selection[1] is not None]
        if fallback_reasons:
            rank, reason = fallback_reasons[0]
            return self._fallback_from_read_ahead(checkpoint_dir,
                                                  mapping,
                                                  use_consolidated,
                                                  f"rank {rank}: {reason}",
                                                  active_communicator,
                                                  node_communicator,
                                                  weight_files=weight_files,
                                                  **kwargs), None
        # Prefetch only when every rank prefers it, so that a node that needs
        # its narrowed share keeps read-ahead.
        if all(selection[2] for selection in selections):
            return self._fallback_from_read_ahead(checkpoint_dir,
                                                  mapping,
                                                  use_consolidated,
                                                  _AUTO_NFS_PREFETCH_REASON,
                                                  active_communicator,
                                                  node_communicator,
                                                  weight_files=weight_files,
                                                  **kwargs), None

        self._last_checkpoint_io_status.selected = CheckpointIOPolicy.READ_AHEAD
        session = None
        setup_error = None
        plan = None
        try:
            # Models load layer by layer, but shard names sort layer 10 before
            # layer 2: read ahead in layer order so the pages a rank needs next
            # are the ones read first, and the oldest pages are the first
            # evicted. Read the file headers for this only here, because a
            # fallback above does not use the order.
            first_layer = {path: _first_layer(path) for path, _ in stats}
            # An extent is (path, offset, length): order by the file's first
            # decoder layer, then by file, then by offset in it.
            extents.sort(key=lambda e: (first_layer[e[0]], e[0], e[1]))
            plan = build_local_plan(extents, local_rank, local_size)
            session = RankStripedReadAheadSession(
                active_communicator,
                node_communicator,
                plan,
                checkpoint_bytes=node_bytes).start()
        except Exception as error:
            setup_error = error
        coordinated_setup_error = coordinate_error(active_communicator,
                                                   "rank-striped reader setup",
                                                   setup_error)
        if coordinated_setup_error is not None:
            return self._fallback_from_read_ahead(checkpoint_dir,
                                                  mapping,
                                                  use_consolidated,
                                                  str(coordinated_setup_error),
                                                  active_communicator,
                                                  node_communicator,
                                                  session,
                                                  weight_files=weight_files,
                                                  **kwargs), None
        assert session is not None and plan is not None

        status = self._last_checkpoint_io_status
        status.activated = True
        logger.info("Rank-striped checkpoint read-ahead activated: "
                    f"local_rank={local_rank}, local_size={local_size}, "
                    f"workers={plan.workers}, assigned_bytes="
                    f"{plan.assigned_bytes}, checkpoint_bytes="
                    f"{checkpoint_bytes}.")

        weights = None
        mapping_error = None
        try:
            if self._requires_lazy_safetensors(checkpoint_dir):
                weights = self._load_lazy_safetensors(checkpoint_dir,
                                                      use_consolidated,
                                                      weight_files=weight_files)
            else:
                weights = self._map_safetensors_files(weight_files)
        except BaseException as error:
            mapping_error = error
        coordinated_mapping_error = coordinate_error(
            active_communicator, "rank-striped SafeTensors mapping",
            mapping_error)
        if coordinated_mapping_error is not None:
            cleanup_error = session.cancel_and_close()
            coordinated_cleanup_error = coordinate_error(
                active_communicator, "rank-striped mapping cleanup",
                cleanup_error)
            if coordinated_cleanup_error is not None:
                logger.error("Rank-striped cleanup also failed after mapping "
                             f"failure: {coordinated_cleanup_error}")
            status.effective = "none"
            status.fallback_reason = str(coordinated_mapping_error)
            self._log_checkpoint_io_status()
            raise coordinated_mapping_error
        assert weights is not None
        return weights, session

    def _native_safetensors_files(
            self, checkpoint_dir: str, use_consolidated: bool,
            key_prefixes: tuple[str, ...] | None) -> list[str]:
        """Return the SafeTensors files that a native or prefetch load reads."""
        weight_files = glob.glob(f"{checkpoint_dir}/*.safetensors")
        # Some model checkpoint directories contain not only the sharded safetensors, but one
        # consolidated tensor. In the presence of both, we favor the former unless specified explicitly, as there really is no need
        # to prefetch the (usually) ridiculously large consolidated tensor into memory in such a case.
        filtered_weight_files = [
            x for x in weight_files
            if ("consolidated" in os.path.split(x)[1]) == use_consolidated
        ]
        if len(filtered_weight_files) > 0:
            weight_files = filtered_weight_files
        try:
            weight_files = self._files_with_key_prefixes(
                weight_files, key_prefixes)
        except ValueError as error:
            # Ranks may select different files here. The prefetch compares the
            # files of the local ranks before it reads them.
            cause = "" if error.__cause__ is None else f" ({error.__cause__})"
            logger.warning_once(
                "Reading every checkpoint file because a SafeTensors header "
                f"could not be read: {error}{cause}.",
                key="hf_weight_loader_key_prefix_header")
        return weight_files

    def _load_weights_native(self,
                             checkpoint_dir: str,
                             mapping: Mapping,
                             use_consolidated: bool = False,
                             *,
                             _allow_prefetch: bool,
                             _local_communicator=None,
                             _weight_files: list[str] | None = None,
                             key_prefixes: tuple[str, ...] | None = None,
                             **kwargs) -> dict[str, Any]:
        """Load weights with the native or the prefetch I/O policy.

        With ``_allow_prefetch``, the SafeTensors files are read into the
        page cache first when they fit in the available host memory. Then
        every local rank must call this, because the prefetch runs
        collectives of the local ranks. The I/O status records the policy
        that read the checkpoint. When ``_weight_files`` is not None, it
        gives the SafeTensors files that every rank found, and the load does
        not list them again.
        """
        self._last_checkpoint_io_status.effective = CheckpointIOPolicy.NATIVE
        if _allow_prefetch:
            lazy, weight_files, cache_lookup = self._prefetch_checkpoint(
                checkpoint_dir, use_consolidated, key_prefixes, _weight_files,
                _local_communicator)
        else:
            lazy = self._requires_lazy_safetensors(checkpoint_dir)
            weight_files, cache_lookup = _weight_files, None
            if weight_files is None and not lazy:
                weight_files = self._native_safetensors_files(
                    checkpoint_dir, use_consolidated, key_prefixes)
        if lazy:
            return self._load_lazy_safetensors(checkpoint_dir,
                                               use_consolidated,
                                               weight_files=weight_files)
        if weight_files:
            return self._with_weight_cache(
                weight_files, use_consolidated,
                lambda: self._map_safetensors_files(weight_files), cache_lookup)

        bin_files = (glob.glob(f"{checkpoint_dir}/*.bin")
                     or glob.glob(f"{checkpoint_dir}/*.pth"))
        if bin_files:
            return self._with_weight_cache(
                bin_files, use_consolidated,
                lambda: self._load_weights_in_parallel(
                    bin_files, self._load_bin_or_path_file,
                    "Loading bin weights in parallel"))

        raise ModelLoadError(f"No weight files found in {checkpoint_dir}.")

    def _prefetch_checkpoint(
            self, checkpoint_dir: str, use_consolidated: bool,
            key_prefixes: tuple[str, ...] | None,
            weight_files: list[str] | None,
            local_communicator) -> tuple[bool, list[str], tuple | None]:
        """Prefetch the SafeTensors files when they fit in host memory.

        Every local rank must call this, because it runs two allgathers of the
        local ranks on every path. The first one exchanges what each rank
        found. The second one makes each rank wait for the reads of its peers.
        The ranks read the files only when they all found the same files: the
        same paths, devices, inodes and sizes. The files must also fit in the
        smallest available host memory of the ranks. A preparation error does
        not skip a collective. Every local rank raises it after the second
        allgather. The I/O status reports ``effective=prefetch`` only when each
        local rank read its share.

        Returns:
            Whether the model reads the checkpoint through lazy slices, the
            SafeTensors files in load order, and the raw weight cache lookup
            of the files or None.
        """
        group = local_communicator
        if group is None and ENABLE_MULTI_DEVICE and not mpi_disabled():
            group = local_mpi_comm()
        lazy, files, backing_files, cache_lookup = False, [], None, None
        available_memory, layer_override = 0, False
        skip_reason = local_error = None
        try:
            lazy = self._requires_lazy_safetensors(checkpoint_dir)
            if weight_files is None:
                weight_files = self._native_safetensors_files(
                    checkpoint_dir, use_consolidated, key_prefixes)
            files = sorted(weight_files)
            try:
                backing_files = tuple(
                    self._backing_file(path) for path in files)
            except OSError as error:
                skip_reason = self._prefetch_error_reason(
                    "cannot read the size of the checkpoint files", error)
            if not lazy and files and backing_files is not None:
                cache_lookup = self._look_up_weight_cache(
                    files, use_consolidated)
                if cache_lookup[1] is not None:
                    skip_reason = "the raw HF weight cache held the weights"
            available_memory = effective_available_host_memory()
            # The model loads only a subset of the layers.
            layer_override = int(os.environ.get("TLLM_OVERRIDE_LAYER_NUM",
                                                "0")) != 0
        except _MPI.Exception:
            raise
        except Exception as error:  # Every rank must join both allgathers.
            local_error = error
        observation = _PrefetchObservation(
            error=None if local_error is None else
            f"{type(local_error).__name__}: {local_error}",
            lazy=lazy,
            files=tuple(files),
            backing_files=backing_files,
            available_memory=available_memory)
        observations = ([observation]
                        if group is None else group.allgather(observation))
        group_error = self._prefetch_group_error(observations)
        if group_error is None and skip_reason is None:
            skip_reason = self._prefetch_skip_reason(observations,
                                                     backing_files,
                                                     layer_override)
            if skip_reason is None:
                skip_reason = self._read_prefetch_share(
                    files, sum(size for _, _, size in backing_files),
                    local_communicator)
            else:
                logger.info(
                    f"Not prefetching the checkpoint files: {skip_reason}.")
        skip_reasons = ([skip_reason]
                        if group is None else group.allgather(skip_reason))
        if group_error is not None:
            # A rank that failed raises its own error.
            raise group_error if local_error is None else local_error
        if skip_reason is None:
            skip_reason = next((f"local rank {rank}: {reason}"
                                for rank, reason in enumerate(skip_reasons)
                                if reason is not None), None)
        status = self._last_checkpoint_io_status
        if skip_reason is None:
            status.effective = CheckpointIOPolicy.PREFETCH
        else:
            status.fallback_reason = _join_reasons(status.fallback_reason,
                                                   skip_reason)
        return lazy, files, cache_lookup

    @staticmethod
    def _prefetch_group_error(
            observations: list[_PrefetchObservation]) -> RuntimeError | None:
        """Return the error that every local rank raises after the prefetch.

        Returns:
            The first preparation error of a rank. Else an error when the
            ranks found different checkpoint formats. Else None.
        """
        for rank, observation in enumerate(observations):
            if observation.error is not None:
                return RuntimeError(f"Local rank {rank} failed to prepare the "
                                    f"checkpoint prefetch: {observation.error}")
        formats = [(observation.lazy, bool(observation.files))
                   for observation in observations]
        if len(set(formats)) > 1:
            return RuntimeError(
                "The local ranks found different checkpoint formats. Each "
                "local rank gives (lazy slices, SafeTensors files found): "
                f"{formats}.")
        return None

    @staticmethod
    def _backing_file(path: str) -> tuple[int, int, int]:
        """Return the device, inode and size of the file at ``path``."""
        stat = os.stat(path)
        return stat.st_dev, stat.st_ino, stat.st_size

    @staticmethod
    def _prefetch_skip_reason(observations: list[_PrefetchObservation],
                              backing_files: tuple[tuple[int, int, int], ...],
                              layer_override: bool) -> str | None:
        """Return why the local ranks skip the read, or None to read the files.

        Args:
            observations: what each local rank found
            backing_files: device, inode and size of each file of this rank
            layer_override: whether ``TLLM_OVERRIDE_LAYER_NUM`` is set
        """
        # A rank that cannot read the backing files has its own skip reason.
        if (len({observation.files
                 for observation in observations}) > 1 or len({
                     observation.backing_files
                     for observation in observations
                     if observation.backing_files is not None
                 }) > 1):
            return "local ranks selected different checkpoint files"
        if not observations[0].files:
            return "no SafeTensors checkpoint files were found"
        if layer_override:
            return "TLLM_OVERRIDE_LAYER_NUM is set"
        prefetch_size = sum(size for _, _, size in backing_files)
        available_memory = min(observation.available_memory
                               for observation in observations)
        fits, headroom = memory_admission(prefetch_size, available_memory)
        if not fits:
            return (f"checkpoint files ({prefetch_size}) exceed "
                    f"available host memory ({available_memory}) "
                    f"after startup headroom ({headroom})")
        return None

    def _read_prefetch_share(self, weight_files: list[str], prefetch_size: int,
                             local_communicator) -> str | None:
        """Read the share of the files of this rank into the page cache.

        Returns:
            Why the read stopped, or None when this rank read its share.
        """
        logger.info(
            f"Prefetching {prefetch_size / (1024**3):.2f}GB checkpoint files.")
        try:
            if local_communicator is None:
                self.prefetch_files(weight_files)
            else:
                self.prefetch_files(weight_files, local_communicator)
        except _MPI.Exception:
            raise
        except (OSError, RuntimeError, MemoryError) as error:
            # The prefetch only fills the page cache, so a read error does
            # not stop the load. A thread pool that cannot start a thread
            # raises RuntimeError.
            return self._prefetch_error_reason(
                "reading the checkpoint files failed", error)
        return None

    @staticmethod
    def _prefetch_error_reason(cause: str, error: BaseException) -> str:
        """Log ``error`` in full, and return a skip reason for the I/O status.

        The reason names only the error type and the errno. The log gives the
        full error.
        """
        errno = getattr(error, "errno", None)
        error_name = type(error).__name__
        reason = (f"{cause} ({error_name})" if errno is None else
                  f"{cause} ({error_name}, errno {errno})")
        logger.warning(f"Not prefetching the checkpoint files: {cause}: "
                       f"{error_name}: {error}. The model reads the "
                       "checkpoint files on demand.")
        return reason

    def _map_safetensors_files(
            self, weight_files: List[str]) -> ConsumableWeightsDict:
        # One file after another: mapping is per-tensor Python, so threads
        # only contend for the GIL (26 threads took 5x as long as one).
        weights = {}
        for file in tqdm.tqdm(weight_files, desc="Mapping safetensors weights"):
            weights.update(self._load_safetensors_file(file))
        return ConsumableWeightsDict(weights)

    def _load_weights_in_parallel(self, weight_files: List[str], load_func,
                                  description: str) -> ConsumableWeightsDict:
        """
        Load weight files in parallel using the specified loading function.

        Args:
            weight_files: List of weight file paths
            load_func: Function to load individual weight files
            description: Description for the progress bar

        Returns:
            ConsumableWeightsDict containing all loaded weights
        """
        weights = {}
        pbar = tqdm.tqdm(total=len(weight_files), desc=description)

        # Note that the function is called with a tuple of arguments, hence we need to wrap the arguments in a tuple via [(w,) for w in weight_files]
        # specifically the comma right after the w is important to make it a tuple.
        run_concurrently(load_func, [(w, ) for w in weight_files],
                         reduce_func=weights.update,
                         pbar=pbar)

        return ConsumableWeightsDict(weights)

    @staticmethod
    def _load_safetensors_file(file: str) -> dict[str, torch.Tensor]:
        logger.info(f"Start to load safetensor file {file}")
        # One mapping per file and a view per tensor: load_file builds every
        # tensor separately, which costs tens of seconds per rank on
        # checkpoints with ~100k tensors.
        try:
            file_size, header_bytes, header = _read_safetensors_header(file)
        except ValueError as error:
            logger.warning(f"Cannot map {file} as per-tensor views ({error}); "
                           "loading it with safetensors.torch.load_file")
            return safetensors.torch.load_file(file)
        if not safetensors_layout_is_valid(header,
                                           file_size - 8 - header_bytes):
            return safetensors.torch.load_file(file)  # reports the bad layout
        dtypes = dict(getattr(safetensors.torch, "_TYPES", {}),
                      F8_E8M0=torch.float8_e8m0fnu)
        storage = torch.UntypedStorage.from_file(file,
                                                 shared=False,
                                                 nbytes=file_size)
        try:
            return {
                name:
                torch.empty(0, dtype=torch.uint8).set_(
                    storage, 8 + header_bytes + begin, (end - begin, )).view(
                        dtypes[info["dtype"]]).view(info["shape"])
                for name, info in header.items() if name != "__metadata__"
                for begin, end in [info["data_offsets"]]
            }
        # A dtype or tensor offset that a view cannot express.
        except (KeyError, TypeError, RuntimeError):
            return safetensors.torch.load_file(file)

    @staticmethod
    def _load_bin_or_path_file(file):
        try:
            part_weights = torch.load(file,
                                      weights_only=True,
                                      map_location='cpu',
                                      mmap=True)
        except Exception:
            logger.warning(
                f"Failed to load {file} with mmap=True, fallback to mmap=False")
            part_weights = torch.load(file,
                                      weights_only=True,
                                      map_location='cpu',
                                      mmap=False)
        finally:
            return part_weights

    def _prefetch_one_file(
            self,
            file_name: str,
            report_progress: Callable[[int], None] | None = None) -> None:
        """Read one file into the page cache.

        Raises:
            OSError: the file cannot be opened or read. The caller records
                the error, so the I/O status does not report a prefetch.
        """
        logger.info(f"Prefetching {file_name} to memory...")
        populated = populate_file_pages(file_name, _PREFETCH_CHUNK_SIZE_BYTES,
                                        report_progress)
        # Chunked reads resume from wherever population stopped: from
        # zero when MADV_POPULATE_READ is unsupported, reading nothing
        # when population already covered the whole file.
        read_back = self._read_file_in_chunks(file_name, populated,
                                              report_progress)
        # Gate the fallback log on bytes actually read so a fully
        # populated (or empty) file never logs, and name the cause:
        # a partial populate would otherwise silently pay for both a
        # populate and a chunked read of the remainder on every file.
        should_log = False
        if read_back > 0:
            with _PREFETCH_FALLBACK_LOG_LOCK:
                should_log = not _PREFETCH_FALLBACK_LOGGED.is_set()
                if should_log:
                    _PREFETCH_FALLBACK_LOGGED.set()
        if should_log:
            if populated == 0:
                logger.info("madvise(MADV_POPULATE_READ) did not populate "
                            f"{file_name} (kernel < 5.14, filesystem without "
                            "mmap support, or open/mmap failure; enable debug "
                            "logging for the errno); prefetching via chunked "
                            "reads.")
            else:
                logger.info("madvise(MADV_POPULATE_READ) stopped after "
                            f"{populated} bytes of {file_name} (enable debug "
                            "logging for the errno); finishing affected files "
                            "via chunked reads.")
        logger.info(f"Finished prefetching {file_name}.")

    @staticmethod
    def _read_file_in_chunks(
            file_name: str,
            offset: int,
            report_progress: Callable[[int], None] | None = None) -> int:
        # Read in fixed-size chunks into a reusable buffer instead of one
        # whole-file read: a whole-file read pins the entire file in
        # anonymous memory until it completes, and with up to 16 concurrent
        # multi-GB files per local rank, slow storage lets those buffers
        # accumulate into hundreds of GB across the local ranks, which can
        # OOM the host. Chunked reads warm the OS page cache identically
        # with a constant per-thread footprint. Returns the number of bytes
        # read, i.e. how much of the file population did not cover.
        total_read = 0
        with open(file_name, 'rb') as f:
            # Allocate the buffer only when there is something left to read:
            # when population covered the whole file (the common case on
            # capable kernels), eagerly allocating 64 MiB in each of up to 16
            # workers would transiently waste ~1 GiB per rank to read EOF.
            if offset >= os.fstat(f.fileno()).st_size:
                return 0
            buffer = memoryview(bytearray(_PREFETCH_CHUNK_SIZE_BYTES))
            f.seek(offset)
            while num_read := f.readinto(buffer):
                total_read += num_read
                if report_progress is not None:
                    report_progress(num_read)
        return total_read

    def prefetch_files(self, file_names: List[str], local_communicator=None):
        """
        Prefetch safetensors files to memory so that the weight loading will be much faster.
        When multiple ranks run in parallel, each rank will prefetch some files.
        If this rank cannot read one of its files, it reads its other files
        and then raises the ``OSError``.
        """
        # Find out the files to prefetch for the current rank.
        # Each rank loads files with indices local_rank, local_rank + local_mpi_size, local_rank + 2*local_mpi_size, etc.
        if (local_communicator is None and ENABLE_MULTI_DEVICE
                and not mpi_disabled()):
            # The prefetch collectives use the node communicator. Its rank
            # needs no GPU, unlike local_mpi_rank().
            local_communicator = local_mpi_comm()
        if local_communicator is not None:
            rank = local_communicator.Get_rank()
            size = local_communicator.Get_size()
        else:
            # Without MPI, no rank knows which files its peers read. So this
            # process reads every file.
            rank, size = ((0, 1) if mpi_disabled() else
                          (local_mpi_rank(), local_mpi_size()))
        local_file_names = file_names[rank::size]
        if len(local_file_names) == 0:
            return

        total_size = 0
        for file_name in local_file_names:
            try:
                total_size += os.path.getsize(file_name)
            except OSError:
                pass  # _prefetch_one_file raises the error of this file.
        progress_lock = threading.Lock()
        prefetched_size = 0
        last_log_time = time.monotonic()

        def report_progress(num_bytes: int) -> None:
            # Periodic heartbeat: on slow storage, prefetching can run for
            # tens of minutes without completing a single file, and log
            # silence gets the process killed by output-stall watchdogs.
            # Deliberately progress-gated: it proves liveness only while
            # bytes are actually moving, so a fully hung mount still goes
            # silent and such watchdogs retain the ability to kill it.
            nonlocal prefetched_size, last_log_time
            with progress_lock:
                prefetched_size += num_bytes
                now = time.monotonic()
                if now - last_log_time < _PREFETCH_LOG_INTERVAL_SEC:
                    return
                last_log_time = now
                current_size = prefetched_size
            logger.info(
                f"Prefetch progress: {current_size / (1024**3):.2f}GB / "
                f"{total_size / (1024**3):.2f}GB (this rank's share).")

        max_workers = min(multiprocessing.cpu_count() * 2, 16,
                          len(local_file_names))
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            reads = [
                executor.submit(self._prefetch_one_file, file_name,
                                report_progress)
                for file_name in local_file_names
            ]
        # The with block waits for all the reads. Thus a failed read does not
        # cancel the reads of the other files.
        for read in reads:
            read.result()

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Model Streamer helpers that `ModelLoader` calls for ``checkpoint_io_policy="model_streamer"``.

Run:ai Model Streamer streams checkpoint data to CPU and GPU, faster than the TRTLLM native loader.
It has several modes to load data to GPU:

- Non-distributed mode: each rank streams its required tensors from storage into CPU, then to GPU.
  - Requires: ``streamer.stream_files(..., is_distributed=False)``
- Intra-node distributed mode: ranks within a node cooperate: each rank streams a portion of the tensors
  and sends them to the other ranks for faster loading.
  - Requires all of the following:
    - ``torch.distributed`` is already initialized.
    - The default distributed group is initialized and has more than one rank.
    - ``streamer.stream_files(..., is_distributed=True)``.
    - ``RUNAI_STREAMER_DIST=1``.
      - Note that we can't use the default ``RUNAI_STREAMER_DIST=auto`` due to a bug. See also the TODO
        in ``tensorrt_llm/_torch/distributed/initialization.py``.
    - ``RUNAI_STREAMER_DIST_GLOBAL=0``.
    - The CUDA backend of the default distributed group must be "nccl".
    - Enough GPU memory for two GPU staging buffers.
- Global distributed mode: all the ranks across nodes cooperate: each rank streams a portion of the
  tensors and sends them to the other ranks for faster loading.
  - Requires all the conditions of the intra-node distributed mode, except that it needs
    ``RUNAI_STREAMER_DIST_GLOBAL=1``.

If any requirement of the two distributed modes is not met, ``streamer`` falls back to the
non-distributed mode, indicated via ``streamer.file_streamer.is_distributed == False``.

In this file, we use the non-distributed mode if RUNAI_STREAMER_DIST=0, and the intra-node distributed
mode otherwise, to help load tensors for TRTLLM.

An LLM model needs to implement a method ``plan_model_streamer_load()`` in order to load via
Model Streamer here.
"""

import contextlib
import json
import os
import socket
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Optional

import torch
import torch.distributed as dist
from packaging.version import Version
from safetensors import safe_open
from strenum import StrEnum
from torch import nn

from tensorrt_llm._torch.distributed.initialization import model_streamer_torch_distributed
from tensorrt_llm._utils import local_mpi_comm, mpi_comm, mpi_disabled, torch_comm
from tensorrt_llm.logger import logger

# The oldest runai-model-streamer version that this loader works with:
# - 0.17.0 is the first version whose ``SafetensorsStreamer.stream_files()``
#   accepts ``tensor_names`` (read only these tensors) and ``owned`` (return views
#   into the streamer's buffers instead of copies). We use both here.
# - 0.17.1 fixes a bug where ``stream_files()`` starts with rank discovery before
#   deciding on its param ``is_distributed=False``.
_MIN_MODEL_STREAMER_VERSION = Version("0.17.1")


@dataclass
class ModelStreamerPlan:
    """Tensor names and how to load them for the current rank.

    This dataclass is used to describe what tensors the LLM model needs on the
    current rank and provide callback functions to load and process them
    during and after Model Streamer weight streaming.

    The LLM model should return this dataclass from
    ``plan_model_streamer_load(checkpoint_keys)``.

    The returned dataclass will be used in `load_weights_with_model_streamer()`.

    Attributes:
        groups: ``(tensor names, load function)`` pairs. Some tensors need to
            be processed together during loading, e.g. ``gate_proj`` and
            ``up_proj`` are usually combined into a single tensor in TRTLLM.
            So those tensors form a group as listed here. Once all tensors
            have arrived, the loading framework will call the load function
            with a dict of all the tensors of the group as the argument.

            Notes:

            Put here only the names of the tensors the current rank needs.

            A tensor can appear in several groups. These groups will get the
            same tensor object, so its load functions must not change their
            tensors in place.

            Since the loading framework waits until all tensors from a group
            arrive to call the load function, you should put tensors within a
            group into the same batch (see `batch_index` for more details).

            The loading framework calls the load functions while Model Streamer
            may be in a distributed GPU streaming mode, so avoid calling
            collectives in load functions.

            Model Streamer uses the current CUDA stream to stage tensors for the
            next iteration, so you should use the current CUDA stream in the load
            function as well to avoid an explicit ``torch.cuda.synchronize()``.

        batch_index: An optional function to give a batch index to each tensor name.
            The loading framework uses it to stream the tensors in batches to limit
            the memory usage. Batches stream in increasing index order.
            If None, all tensors are streamed in one go.

            Note:

            All ranks of a node stream their tensors together, so this function
            must give each tensor name the same batch index on every rank.

        finish: If not None, called once after all tensors are streamed and the
            Model Streamer process group has ended.
            Use this callback function to do any post-processing specific to
            the Model Streamer load mode.

            Note:

            The ModelLoader still calls the model's ``post_load_weights()``
            afterwards.
    """

    groups: list[tuple[Collection[str], Callable[[dict[str, torch.Tensor]], None]]]
    batch_index: Optional[Callable[[str], int]] = None
    finish: Optional[Callable[[], None]] = None


class ModelStreamerMetricNames(StrEnum):
    """Names of the metrics that `load_weights_with_model_streamer` logs after a load."""

    # Time of streaming all batches, in seconds.
    SECONDS = "model_streamer_seconds"
    # Number of batches streamed, one `SafetensorsStreamer.stream_files()` call each.
    BATCHES = "model_streamer_batches"
    # Tensors and bytes streamed for all ranks on this node.
    NODE_TENSORS = "model_streamer_node_tensors"
    NODE_BYTES = "model_streamer_node_bytes"
    # Tensors that this rank needs, a subset of the node's tensors.
    RANK_TENSORS = "model_streamer_rank_tensors"


def _get_weight_source_map(
    checkpoint_dir: str, metadata_dir: Optional[str] = None
) -> dict[str, str]:
    """Map each tensor name in a safetensors checkpoint to the file that holds it.

    Args:
        checkpoint_dir: Local checkpoint directory, or an object-storage URI
            such as ``s3://bucket/model``.
        metadata_dir: Local copy of the checkpoint's non-weight files. Required
            for an object-storage URI, where it supplies the index file.

    When ``model.safetensors.index.json`` exists, its ``weight_map`` is the only
    source, as in Hugging Face Transformers. Otherwise the function reads the
    keys of every ``*.safetensors`` file, and skips ``consolidated*`` files when
    there are other shards, as the native reader does.

    Example return:
        {
            "model.embed_tokens.weight": "/ckpt/model-00001-of-00002.safetensors",
            "lm_head.weight": "/ckpt/model-00002-of-00002.safetensors",
            ...
        }

    Raises:
        ValueError: If two files without an index hold the same tensor name.
        FileNotFoundError: If the checkpoint has no safetensors file, or the
            index names a file that does not exist. For an object-storage
            checkpoint: if it has no ``model.safetensors.index.json``, or lacks
            a file that the index names.
    """
    # Imported here: tensorrt_llm.llmapi imports the model code that imports this module.
    from tensorrt_llm.llmapi.object_storage import is_object_storage_uri

    if is_object_storage_uri(checkpoint_dir):
        return _get_object_storage_weight_source_map(checkpoint_dir, metadata_dir)
    directory = Path(checkpoint_dir)
    index = directory / "model.safetensors.index.json"
    if index.is_file():
        with index.open() as index_file:
            weight_map = json.load(index_file)["weight_map"]
        paths = {name: str(directory / name) for name in set(weight_map.values())}
        weight_source_file_map = {key: paths[name] for key, name in weight_map.items()}
    else:
        all_shards = sorted(directory.glob("*.safetensors"))
        shards = [path for path in all_shards if "consolidated" not in path.name] or all_shards
        weight_source_file_map = {}
        for path in map(str, shards):
            with safe_open(path, framework="pt", device="cpu") as file:
                keys = set(file.keys())
            overlap = keys.intersection(weight_source_file_map)
            if overlap:
                raise ValueError(
                    f"Duplicate safetensors keys ({len(overlap)}): {sorted(overlap)[:10]}"
                )
            weight_source_file_map.update(dict.fromkeys(keys, path))
    paths = set(weight_source_file_map.values())
    if not paths or any(not os.path.isfile(path) for path in paths):
        raise FileNotFoundError(f"No complete safetensors checkpoint in {checkpoint_dir}")
    return weight_source_file_map


def _get_object_storage_weight_source_map(uri: str, metadata_dir: Optional[str]) -> dict[str, str]:
    """Map each tensor name to the object-storage URI of the file that holds it.

    Model Streamer reads the tensors from the bucket, so only the index file
    is read locally. The files are listed in the bucket to catch an index that
    names a file the bucket lacks. Without an index, finding the tensor names
    would need a read of every file header in the bucket.
    """
    if metadata_dir is None:
        raise ValueError(f"A local metadata directory is required to stream from {uri}")
    index = Path(metadata_dir) / "model.safetensors.index.json"
    if not index.is_file():
        raise FileNotFoundError(
            f"checkpoint_io_policy='model_streamer' needs model.safetensors.index.json "
            f"in {uri}, to find the file of each tensor"
        )
    with index.open() as index_file:
        weight_map: dict[str, str] = json.load(index_file)["weight_map"]
    if not weight_map:
        raise FileNotFoundError(f"The safetensors index of {uri} lists no tensors")

    try:
        from runai_model_streamer import list_safetensors
    except ImportError as error:
        raise ImportError(
            "Loading a model from object storage requires runai-model-streamer"
        ) from error
    listed = {name.rsplit("/", 1)[-1] for name in list_safetensors(uri)}
    missing = sorted(set(weight_map.values()) - listed)
    if missing:
        raise FileNotFoundError(
            f"{uri} lacks files that its safetensors index names: {missing[:10]}"
        )
    prefix = uri.rstrip("/") + "/"
    return {key: prefix + name for key, name in weight_map.items()}


def _world_allgather(obj: object) -> list:
    """All gather on all ranks.

    Send ``obj`` to every rank of the job, and return a list of every rank's object in
    rank order.
    """
    if mpi_disabled():
        # Ray workers have no MPI; TRTLLM's `TorchDist` serves all ranks.
        return torch_comm().allgather(obj)
    # Under MPI, gather over MPI: the Model Streamer process group does not
    # exist yet. A group that another component created outlives the load,
    # and a collective on it would make NCCL keep the communicator's GPU
    # buffers for the rest of the run.
    return mpi_comm().allgather(obj)


def _node_allgather(obj: object) -> list:
    """All gather on ranks of the current node.

    Send ``obj`` to every rank of this node, and return every node rank's object.
    """
    if mpi_disabled():
        # Ray workers have no MPI
        node_group = torch_comm().local_comm
        gathered: list = [None] * dist.get_world_size(group=node_group)
        dist.all_gather_object(gathered, obj, group=node_group)
        return gathered
    return local_mpi_comm().allgather(obj)


def _node_comm_size() -> int:
    """The number of ranks in this rank's node, see `_node_allgather()`."""
    if mpi_disabled():
        return torch_comm().local_world_size
    return local_mpi_comm().Get_size()


def _decide_distributed_mode(
    error: Optional[Exception],
    streamer_settings: Optional[tuple[str, int]],
    *,
    world_size: int,
) -> bool:
    """Check if all ranks can use Model Streamer, and decide whether to use the intra-node distributed mode.

    Each rank sends the following to every rank:
    - hostname
    - number of ranks in its node
    - error message if needs to raise
    - Model Streamer env var settings

    Error message is gathered so if one rank has an error, all ranks raise together. This keeps the
    other ranks from waiting minutes until a timeout.

    Args:
        error: the error of this rank before calling this function, or ``None``
        streamer_settings: this rank's ``RUNAI_STREAMER_DIST`` and
            ``RUNAI_STREAMER_DIST_GLOBAL``, e.g. ``("auto", 0)``; ``None`` if
            reading them failed
        world_size: the number of ranks, ``Mapping.world_size``

    Returns:
        Whether the ranks join the intra-node distributed streaming.

    """
    if world_size == 1:
        if error is not None:
            raise error
        return False

    error_msg = None if error is None else f"{type(error).__name__}: {error}"
    # Each rank sends the following to every rank:
    # - hostname, which Model Streamer uses to group ranks within a node
    # - number of ranks in its node, from TRTLLM's node communicator
    # - error message
    # - Model Streamer env var settings
    sendobj = (socket.gethostname(), _node_comm_size(), error_msg, streamer_settings)
    gathered: list[tuple[str, int, Optional[str], Optional[tuple[str, int]]]] = _world_allgather(
        sendobj
    )

    rank_hostnames = [entry[0] for entry in gathered]
    rank_node_sizes = [entry[1] for entry in gathered]
    rank_errs = [entry[2] for entry in gathered]
    rank_env_settings = [entry[3] for entry in gathered]

    # If one rank has an error, now all ranks receive the error message and can raise at once:
    if error is not None:
        raise error
    failed = [(rank, err) for rank, err in enumerate(rank_errs) if err is not None]
    if failed:
        rank, rank_error = failed[0]
        raise RuntimeError(
            f"{len(failed)} rank(s) failed before running Model Streamer, "
            f"for example rank {rank}: {rank_error}"
        )

    # All ranks must use the same Model Streamer env var settings.
    for setting_index, variable in enumerate(("RUNAI_STREAMER_DIST", "RUNAI_STREAMER_DIST_GLOBAL")):
        # value -> the first rank that has it
        value_to_first_rank: dict[str | int, int] = {}
        for rank, rank_setting in enumerate(rank_env_settings):
            value_to_first_rank.setdefault(rank_setting[setting_index], rank)
        if len(value_to_first_rank) > 1:
            examples = ", ".join(
                f"rank {rank} has {value!r}" for value, rank in value_to_first_rank.items()
            )
            raise RuntimeError(
                f"{variable} differs between ranks: {examples}. Set the same value on every rank."
            )
    streamer_dist_env, streamer_dist_global_env = streamer_settings

    # Counter counts how many times each hostname appears. It serves to find how many ranks are
    # under each hostname. It acts as a map:
    # {"hostname.1": 4, "hostname.2": 4, ...}
    ranks_per_node = Counter(rank_hostnames)

    # We currently only support either non-distributed mode or the intra-node distributed mode.
    # If there is more than one node and the env var is set to use global distributed mode
    # (aka collaborate on streaming across nodes), we raise an error.
    if len(ranks_per_node) > 1 and streamer_dist_global_env == 1:
        raise RuntimeError(
            "checkpoint_io_policy='model_streamer' collaborates on streaming only among the ranks "
            "within a node. RUNAI_STREAMER_DIST_GLOBAL is not supported."
        )

    # If at least one node has more than one GPU, and env var (``RUNAI_STREAMER_DIST``) allows,
    # we run the intra-node distributed mode. Otherwise, we run the non-distributed mode.
    use_distributed_mode = max(ranks_per_node.values()) > 1 and streamer_dist_env != "0"
    if not use_distributed_mode:
        return False

    # Model Streamer groups ranks within a node by hostname, while we gather the
    # tensor names of a node via TRTLLM's node communicator. Both must find the
    # same ranks. Otherwise, the ranks in one Model Streamer group request
    # different tensors and wait for each other until Model Streamer's broadcast
    # timeout.
    mismatched = [
        rank
        for rank, (rank_hostname, rank_node_size) in enumerate(zip(rank_hostnames, rank_node_sizes))
        if ranks_per_node[rank_hostname] != rank_node_size
    ]
    if mismatched:
        rank = mismatched[0]
        hostname, node_size = rank_hostnames[rank], rank_node_sizes[rank]
        raise RuntimeError(
            f"Rank {rank} has hostname {hostname!r}, as {ranks_per_node[hostname]} ranks do, but "
            f"TRTLLM's node communicator finds {node_size} rank(s) in its node. Model Streamer "
            "groups ranks within a node by hostname, so give each node a unique hostname, or set "
            "RUNAI_STREAMER_DIST=0 to use the non-distributed mode."
        )
    return True


def _gather_node_tensor_names(local_names: Collection[str]) -> set[str]:
    """Gather the tensor names that the ranks of this node need.

    Model Streamer streams the tensors of a node together, which is tested
    to be faster than:
    - Each rank uses Model Streamer to stream its own weights independently.
    - All ranks participate in streaming all the tensors of an LLM.

    Only ranks within the current node exchange their tensor names, via TRTLLM's
    node communicator. All ranks of a node must call this function when they join
    the intra-node distributed streaming.

    Example: if this rank needs ``{"a"}`` and the other rank of the node needs
    ``{"b"}``, it returns ``{"a", "b"}``.
    """
    return set().union(*_node_allgather(tuple(sorted(local_names))))


def _stream_batched_tensors(
    weight_source_file_map: Mapping[str, str],
    tensor_batches: Sequence[set[str]],
    consume_tensor: Callable[[str, torch.Tensor], None],
    *,
    is_distributed: bool,
) -> dict[str, float | int]:
    """Stream the batched tensors and give each arrived tensor to a callback.

    Args:
        weight_source_file_map: tensor name -> source safetensor file.
        tensor_batches: batches of tensors to stream. No batch is empty.
        consume_tensor: Called once for each streamed tensor to store and process
            the loaded tensor. The tensor passed to ``consume_tensor()`` is a
            view into a buffer that the streamer reuses, so the callback must
            copy the tensor it wants to keep onto the current CUDA stream, before
            the callback returns.
        is_distributed: Whether the ranks on this node collaborate on weight
            streaming. Every rank must pass the same value.

    Returns:
        time and data transmission metrics, keyed by `ModelStreamerMetricNames`
    """
    from runai_model_streamer import SafetensorsStreamer

    # Model Streamer sets RUNAI_STREAMER_PROCESS_GROUP_SIZE for this rank
    # when it is unset and never removes it. We will clean it up later.
    group_size_was_set: bool = "RUNAI_STREAMER_PROCESS_GROUP_SIZE" in os.environ
    node_tensors: int = 0
    node_bytes: int = 0
    start_time: float = time.perf_counter()
    try:
        with SafetensorsStreamer() as streamer:
            for cur_batch in tensor_batches:
                seen: set[str] = set()
                cur_files: list[str] = sorted({weight_source_file_map[name] for name in cur_batch})
                # ``owned=False`` lets the streamer return tensors as views of its staging buffers,
                # so we don't spend a tensor copy on a tensor that this rank does not need.
                streamer.stream_files(
                    cur_files,
                    device="cuda",
                    is_distributed=is_distributed,
                    tensor_names=cur_batch,
                    owned=False,
                )
                # After ``stream_files(is_distributed=True)`` is called, the streamer may fall back
                # to the non-distributed loading mode, indicated by
                # ``streamer.file_streamer.is_distributed``, separately on each rank.
                # To ensure all ranks' `file_streamer.is_distributed` are true, we all gather
                # them within the node with `_node_allgather()`.
                if is_distributed and not all(
                    _node_allgather(streamer.file_streamer.is_distributed)
                ):
                    raise RuntimeError(
                        "Model Streamer cannot enter distributed mode on all ranks of this node. "
                        "This happens when the free GPU memory of a rank is less than twice the largest "
                        "tensor of a batch. Set RUNAI_STREAMER_LOG_TO_STDERR=1 to see the reason that it "
                        "logs, or set RUNAI_STREAMER_DIST=0 to stream in the non-distributed mode."
                    )
                # process each streamed tensor
                for name, tensor in streamer.get_tensors():
                    if name not in cur_batch or name in seen:
                        raise ValueError(f"Unexpected or duplicate Model Streamer tensor: {name}")
                    seen.add(name)
                    node_bytes += tensor.numel() * tensor.element_size()
                    consume_tensor(name, tensor)
                    # No ``torch.cuda.synchronize()`` is needed here. ``consume_tensor()``
                    # queues its copy on the current CUDA stream before it returns.
                    # The streamer writes this buffer next with a copy on the same
                    # stream or with an NCCL broadcast, which waits for this stream.
                if seen != cur_batch:
                    omitted = cur_batch - seen
                    raise RuntimeError(
                        f"Model Streamer omitted {len(omitted)} tensors: {sorted(omitted)[:10]}"
                    )
                node_tensors += len(cur_batch)
    finally:
        if not group_size_was_set:
            os.environ.pop("RUNAI_STREAMER_PROCESS_GROUP_SIZE", None)
    return {
        ModelStreamerMetricNames.SECONDS: time.perf_counter() - start_time,
        ModelStreamerMetricNames.NODE_TENSORS: node_tensors,
        ModelStreamerMetricNames.NODE_BYTES: node_bytes,
        ModelStreamerMetricNames.BATCHES: len(tensor_batches),
    }


def _run_model_streamer(
    model: nn.Module,
    checkpoint_dir: str,
    *,
    rank: int,
    world_size: int,
    metadata_dir: Optional[str] = None,
) -> dict[str, float | int]:
    """Use Model Streamer to stream tensors from a checkpoint to ``model``.

    Each rank creates a `ModelStreamerPlan` from the ``model``'s method
    ``plan_model_streamer_load()`` that describes how to load the tensors needed
    by that rank. Ranks then gather the tensor names that each node needs.
    Each node streams its names while each rank in the node collaborates
    on streaming.

    Args:
        model: the LLM model that must have `ModelStreamerPlan` implemented
            and tensor memory already allocated on CUDA.
        checkpoint_dir: checkpoint directory of the model weights, or its
            object-storage URI.
        rank: The rank of this process, ``Mapping.rank``.
        world_size: The number of ranks, ``Mapping.world_size``.
        metadata_dir: Local copy of the non-weight files of an object-storage
            checkpoint; see `_get_weight_source_map()`.

    Returns:
        Time and data transmission metrics, keyed by `ModelStreamerMetricNames`.
    """
    pre_comm_error: Optional[Exception] = None
    local_names: set[str] = set()
    streamer_settings: Optional[tuple[str, int]] = None
    weight_source_file_map: dict[str, str] = {}
    # If planning fails, the plan stays empty and `_decide_distributed_mode()` raises.
    plan = ModelStreamerPlan(groups=[])
    try:
        # Read the Model Streamer env vars the same way as Model Streamer does:
        # unset RUNAI_STREAMER_DIST means "auto", and RUNAI_STREAMER_DIST_GLOBAL is an int.
        streamer_settings = (
            os.environ.get("RUNAI_STREAMER_DIST", "auto"),
            int(int(os.environ.get("RUNAI_STREAMER_DIST_GLOBAL", "0")) == 1),
        )
        weight_source_file_map = _get_weight_source_map(checkpoint_dir, metadata_dir)
        if not hasattr(model, "plan_model_streamer_load"):
            raise RuntimeError(f"Use Model Streamer on an unsupported model {type(model)}")
        # Query the model to get names of the tensors the current rank needs and the callback
        # functions to load them into the model.
        plan = model.plan_model_streamer_load(set(weight_source_file_map))
        for names, _ in plan.groups:
            if isinstance(names, str):
                raise TypeError(
                    f"A Model Streamer load group names its tensors as one str: {names!r}"
                )
            if not names:  # if a tensor group is empty
                raise ValueError("Every Model Streamer load group must name at least one tensor")
        # local_names: all tensor names involved in plan.groups, aka, all tensors this rank needs
        local_names = set().union(*(names for names, _ in plan.groups))
        missing = local_names - weight_source_file_map.keys()
        if missing:
            raise KeyError(
                f"Model Streamer checkpoint is missing {len(missing)} tensors: "
                f"{sorted(missing)[:10]}"
            )
    except Exception as error:
        # Record the error but don't raise yet, otherwise we might risk other ranks waiting
        # on the collective below until timeout.
        pre_comm_error = error

    # All ranks raise the same error here, or all ranks make the same decision.
    use_distributed_mode: bool = _decide_distributed_mode(
        pre_comm_error, streamer_settings, world_size=world_size
    )
    # Only ranks that join the intra-node distributed streaming need the tensor names
    # of their whole node.
    streamed_names: set[str] = (
        _gather_node_tensor_names(local_names) if use_distributed_mode else local_names
    )
    # batch_names: batch index -> the tensor names in that batch
    batch_names: dict[int, set[str]] = defaultdict(set)
    for tensor_name in sorted(streamed_names):
        index = 0 if plan.batch_index is None else plan.batch_index(tensor_name)
        batch_names[index].add(tensor_name)
    batches = [batch_names[index] for index in sorted(batch_names)]

    # For each group: the names of the tensors that have not arrived yet.
    pending_names: list[set[str]] = [set(names) for names, _ in plan.groups]
    # For each group: the tensors that have arrived.
    arrived_tensors: list[Optional[dict[str, torch.Tensor]]] = [{} for _ in plan.groups]
    tensor_name_to_group_indices: dict[str, list[int]] = defaultdict(list)
    for group_index, names in enumerate(pending_names):
        for name in names:
            tensor_name_to_group_indices[name].append(group_index)

    def consume(tensor_name: str, tensor: torch.Tensor) -> None:
        """Called by the Model Streamer streaming loop that feeds one tensor at a time."""
        group_indices = tensor_name_to_group_indices.get(tensor_name)
        if not group_indices:
            # Only another rank on this node needs this tensor.
            return
        # Model Streamer reuses the buffer that holds the tensor for the next
        # streaming iteration, so we have to make a copy here.
        kept = tensor.clone()
        for group_index in group_indices:
            arrived_tensors[group_index][tensor_name] = kept
            pending_names[group_index].discard(tensor_name)
            if not pending_names[group_index]:
                # All tensors of this group have arrived, so load them.
                load_group = plan.groups[group_index][1]
                load_group(arrived_tensors[group_index])
                # Free the tensors that the group no longer needs.
                arrived_tensors[group_index] = None

    # `model_streamer_torch_distributed()` sets up a context to initialize and clean up the distributed group
    # used for Model Streamer, so that this distributed group does not affect follow-up collectives and
    # communication in TRTLLM.
    with (
        model_streamer_torch_distributed(rank, world_size)
        if use_distributed_mode
        else contextlib.nullcontext()
    ):
        metrics = _stream_batched_tensors(
            weight_source_file_map, batches, consume, is_distributed=use_distributed_mode
        )
    # _stream_batched_tensors() raises when it does not deliver a named tensor.
    assert not any(pending_names), "a Model Streamer load group did not complete"
    if plan.finish is not None:
        plan.finish()
    metrics[ModelStreamerMetricNames.RANK_TENSORS] = len(local_names)
    return metrics


def check_model_streamer_support(model: nn.Module) -> None:
    """Raise when ``model`` cannot plan a Model Streamer load, or Model Streamer is missing.

    Raises:
        ValueError: The model has no ``plan_model_streamer_load()``.
        ImportError: runai-model-streamer is not installed, or it is older than
            the release that this loader needs.
    """
    if not callable(getattr(model, "plan_model_streamer_load", None)):
        raise ValueError(
            f"{type(model).__name__} does not support "
            "checkpoint_io_policy='model_streamer': it has no plan_model_streamer_load()"
        )
    try:
        installed = Version(version("runai-model-streamer"))
    except PackageNotFoundError:
        installed = None
    if installed is None or installed < _MIN_MODEL_STREAMER_VERSION:
        found = "it is not installed" if installed is None else f"found {installed}"
        raise ImportError(
            "checkpoint_io_policy='model_streamer' requires runai-model-streamer "
            f">={_MIN_MODEL_STREAMER_VERSION}, but {found}. "
            "Install it with: pip install 'tensorrt-llm[model-streamer]'"
        )


def load_weights_with_model_streamer(
    model: nn.Module,
    checkpoint_dir: str,
    *,
    rank: int,
    world_size: int,
    metadata_dir: Optional[str] = None,
) -> None:
    """Stream the checkpoint tensors that ``model`` needs into it with Model Streamer.

    The model's ``plan_model_streamer_load()`` names the tensors this rank
    needs and how to load them. Only the target model is streamed; a separate
    draft checkpoint is read with the regular checkpoint reader.

    Args:
        model: model with CUDA memory, to fill
        checkpoint_dir: checkpoint directory of the target model, or its
            object-storage URI
        rank: rank of this process, ``Mapping.rank``
        world_size: number of ranks, ``Mapping.world_size``
        metadata_dir: local copy of the non-weight files of an object-storage
            checkpoint; see `_get_weight_source_map()`
    """
    parameter = next(iter(model.parameters()), None)
    # Model Streamer writes to the current CUDA device, so make it the device
    # that holds the model's weights during the load.
    device = (
        torch.cuda.device(parameter.device)
        if parameter is not None and parameter.device.type == "cuda"
        else contextlib.nullcontext()
    )
    with device:
        streaming_metrics = _run_model_streamer(
            model, checkpoint_dir, rank=rank, world_size=world_size, metadata_dir=metadata_dir
        )
        if torch.cuda.is_available():
            # Finish the queued copies, so that post-load hooks read the loaded
            # weights and the caller's load timing includes them.
            torch.cuda.synchronize()

    # Log the same line as ``HfWeightLoader._log_checkpoint_io_status()``.
    logger.info(
        "Checkpoint I/O policy: requested=model_streamer, selected=model_streamer, "
        "activated=True, effective=model_streamer, fallback_reason=none."
    )
    metrics_text = ", ".join(
        f"{name}={value:.4f}" if isinstance(value, float) else f"{name}={value}"
        for name, value in streaming_metrics.items()
    )
    logger.info(f"Model Streamer metrics for rank {rank}: {metrics_text}")

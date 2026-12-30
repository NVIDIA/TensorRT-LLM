# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Transfer large CPU media tensors between local MPI ranks."""

import base64
import os
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, cast

import torch

from tensorrt_llm.inputs.multimodal_data import MEDIA_MODALITIES
from tensorrt_llm.logger import logger

from ..distributed import MPIDist
from ..shared_tensor import SharedTensorContainer
from ..shared_tensor.shared_tensor import DTYPE_MAPPING
from .request_inputs import ExecutorRequest

if TYPE_CHECKING:
    from .executor_request_queue import RequestQueueItem

_MIN_BYTES = 4 * 1024 * 1024
_SHM_DIR = b"/dev/shm"


@dataclass(frozen=True)
class _Reference:
    index: int


def _file_id(info: dict) -> tuple[int, int, int]:
    name = base64.b64decode(info["storage_handle"], validate=True)
    stat = os.stat(_SHM_DIR + name)
    return stat.st_dev, stat.st_ino, stat.st_size


@dataclass
class _Handle:
    info: dict
    shape: tuple[int, ...]
    stride: tuple[int, ...]
    dtype: torch.dtype
    count: int
    file_id: tuple[int, int, int]

    def attach(self) -> SharedTensorContainer:
        info = self.info
        if (
            tuple(info["tensor_size"]) != self.shape
            or tuple(info["tensor_stride"]) != self.stride
            or info["tensor_storage_offset"] != 0
            or info["storage_dtype"] != str(self.dtype)
            or info["storage_size"] != self.count
            or _file_id(info) != self.file_id
        ):
            raise ValueError("Shared media tensor does not match its export")
        return SharedTensorContainer.from_dict(info)


@dataclass
class _Envelope:
    requests: list["RequestQueueItem"]
    handles: list[_Handle]


def _map_media(
    requests: list["RequestQueueItem"], transform: Callable[[object], object]
) -> list["RequestQueueItem"]:
    def visit(value: object) -> object:
        if type(value) is dict:
            return {key: visit(item) for key, item in value.items()}
        if type(value) is list:
            return [visit(item) for item in value]
        if type(value) is tuple:
            return tuple(visit(item) for item in value)
        return transform(value)

    result = requests.copy()
    for i, item in enumerate(requests):
        request = getattr(item, "request", None)
        if not isinstance(request, ExecutorRequest):
            continue
        data = request.inputs.multimodal_data
        if not data or type(data) is not dict:
            continue
        media = {
            key: visit(data[key])
            for key in (*MEDIA_MODALITIES, "multimodal_embedding")
            if key in data
        }
        if media:
            inputs = replace(request.inputs, multimodal_data={**data, **media})
            result[i] = replace(item, request=ExecutorRequest(request.request, inputs))
    return result


class _Exports:
    def __init__(self, peers: int) -> None:
        self.peers = peers
        self.handles: list[_Handle] = []
        self.owners: list[SharedTensorContainer] = []
        self.references: dict[int, _Reference] = {}
        self.pending: list[dict] = []

    def export(self, value: object) -> object:
        if not (
            type(value) is torch.Tensor
            and value.device.type == "cpu"
            and value.layout == torch.strided
            and not value.is_nested
            and value.nbytes >= _MIN_BYTES
            and value.is_contiguous()
            and value.nbytes == value.untyped_storage().nbytes()
            and str(value.dtype) in DTYPE_MAPPING
            and not value.requires_grad
            and not value.is_neg()
            and not any(getattr(value, "names", ()))
            and not vars(value)
        ):
            return value
        if id(value) in self.references:
            return self.references[id(value)]

        # Check headroom for a full storage conversion, even if the frontend
        # already used filename sharing. Never move private request storage.
        space = os.statvfs(_SHM_DIR)
        if space.f_bavail * space.f_frsize < value.nbytes + space.f_frsize:
            raise OSError("Insufficient shared memory for request media")
        owner = SharedTensorContainer.from_tensor(value if value.is_shared() else value.clone())
        self.owners.append(owner)
        for _ in range(self.peers):
            self.pending.append(owner.dump_to_dict())
        info = self.pending[-1]
        ref = _Reference(len(self.handles))
        self.references[id(value)] = ref
        self.handles.append(
            _Handle(
                info, tuple(value.shape), value.stride(), value.dtype, value.numel(), _file_id(info)
            )
        )
        return ref

    def release(self, consumed: list[int]) -> None:
        for i, info in enumerate(self.pending):
            handle, peer = divmod(i, self.peers)
            if handle >= consumed[peer]:
                SharedTensorContainer.release_dict(info)
        # A failed broadcast can retain this frame in a traceback.
        self.owners.clear()


def _warn() -> None:
    logger.warning_once(
        "Cannot share request media. Check /dev/shm space and access. Broadcasting bytes.",
        key="request_media_broadcast",
    )


def _broadcast_media(dist: MPIDist, requests: list["RequestQueueItem"]) -> list["RequestQueueItem"]:
    root = dist.rank == 0
    exports = _Exports(dist.world_size - 1)
    consumed = [0] * exports.peers
    try:
        message: object = requests
        if root:
            try:
                peers = _map_media(requests, exports.export)
                if exports.handles:
                    message = _Envelope(peers, exports.handles)
            except Exception:
                _warn()

        received = dist.broadcast(message, root=0)
        if not isinstance(received, _Envelope):
            return cast(list["RequestQueueItem"], received)

        count = 0
        success = True
        if not root:
            copies = []
            try:
                for handle in received.handles:
                    container = handle.attach()
                    # from_dict consumes the export even if reconstruction fails.
                    count += 1
                    view = container.get_local_view()
                    if view.dtype != handle.dtype or tuple(view.shape) != handle.shape:
                        raise ValueError("Invalid shared media view")
                    # No consumer can write through to another rank, including rank zero.
                    copies.append(view.clone())
                requests = _map_media(
                    received.requests,
                    lambda x: copies[x.index] if isinstance(x, _Reference) else x,
                )
            except Exception:
                success = False

        votes = dist.allgather_ints([count, int(success)])
        consumed = [n for n, _ in votes[1:]]
        if all(ok for _, ok in votes):
            return requests
        if root:
            _warn()
    finally:
        exports.release(consumed)

    return cast(list["RequestQueueItem"], dist.broadcast(requests, root=0))

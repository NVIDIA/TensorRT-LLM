# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Convert external tensor descriptors without opening or consuming their leases."""

from __future__ import annotations

import base64
import binascii
import math
import os
import socket
import time
from collections.abc import Iterable, Iterator, Mapping, Sequence
from uuid import UUID

from tensorrt_llm._tensor_export import cpu_export_id, native_export_key
from tensorrt_llm.contracts.engine.v1 import bindings as pb
from tensorrt_llm.contracts.engine.v1.wire_codec import DTYPE_INFO
from tensorrt_llm.logger import logger

# SharedTensorContainer.dump_to_dict() uses the fixed rebuild registry keys.
_CUDA, _CPU, _LOCAL = 1, 2, 3
_MAX_IPC_HANDLE_BYTES = 4096
# PyTorch CudaIPCTypes.h defines the number of int64 counters per mapping.
_CUDA_IPC_REF_COUNTER_FILE_SIZE = 10000
_MAX_NATIVE_OFFSET = 2**63 - 1
_MAX_METADATA_DEPTH = 24
_TORCH_DTYPES = {f"torch.{info[1]}": dtype for dtype, info in DTYPE_INFO.items()}
_CUDA_FIELDS = frozenset(
    {
        "method_key",
        "tensor_size",
        "tensor_stride",
        "tensor_offset",
        "dtype",
        "storage_device",
        "storage_handle",
        "storage_size_bytes",
        "storage_offset_bytes",
        "requires_grad",
        "ref_counter_handle",
        "ref_counter_offset",
        "event_handle",
        "event_sync_required",
    }
)
_CPU_FIELDS = frozenset(
    {
        "method_key",
        "tensor_size",
        "tensor_stride",
        "tensor_storage_offset",
        "manager_handle",
        "storage_handle",
        "storage_size",
        "storage_dtype",
    }
)
_LOCAL_FIELDS = frozenset({"method_key", "local_token", "producer_pid"})
_NIXL_FIELDS = frozenset(
    {
        "transport",
        "dtype",
        "shape",
        "strides",
        "byte_size",
        "agent_name",
        "endpoint",
        "xfer_descriptor",
        "lease_id",
    }
)
_BLOB_FIELDS = frozenset({"transport", "dtype", "shape", "strides", "byte_size", "blob_id"})


class VerifiedTensorHandle(dict):
    """Dictionary-compatible descriptor restored from a typed wire handle."""

    __slots__ = ()


def _encode_metadata(dst: pb.common_pb2.ModelInputValue, value: object, depth: int = 0) -> None:
    if depth > _MAX_METADATA_DEPTH:
        raise ValueError("External tensor metadata nesting is too deep")
    if value is None:
        dst.null_value = True
    elif type(value) is bool:
        dst.boolean = value
    elif type(value) is int:
        dst.integer = value
    elif type(value) is float:
        dst.real = value
    elif type(value) is str:
        dst.text = value
    elif type(value) is bytes:
        dst.raw = value
    elif isinstance(value, Mapping):
        dst.mapping.SetInParent()
        _encode_properties(dst.mapping, value, depth + 1)
    elif isinstance(value, (list, tuple)):
        dst.sequence.is_tuple = isinstance(value, tuple)
        for item in value:
            _encode_metadata(dst.sequence.values.add(), item, depth + 1)
    else:
        raise TypeError(f"Unsupported external tensor metadata value: {type(value).__name__}")


def _encode_properties(
    dst: pb.common_pb2.ModelInputProperties, value: object, depth: int = 0
) -> None:
    if not isinstance(value, Mapping) or any(not isinstance(key, str) for key in value):
        raise TypeError("External tensor metadata must be a mapping with string keys")
    dst.SetInParent()
    for key, item in value.items():
        _encode_metadata(dst.values[key], item, depth)


def _decode_metadata(msg: pb.common_pb2.ModelInputValue, depth: int = 0) -> object:
    if depth > _MAX_METADATA_DEPTH:
        raise ValueError("External tensor metadata nesting is too deep")
    kind = msg.WhichOneof("value")
    if kind == "mapping":
        return _decode_properties(msg.mapping, depth + 1)
    if kind == "sequence":
        items = [_decode_metadata(item, depth + 1) for item in msg.sequence.values]
        return tuple(items) if msg.sequence.is_tuple else items
    if kind == "null_value":
        return None
    if kind is None:
        raise ValueError("External tensor metadata entry has no value")
    return getattr(msg, kind)


def _decode_properties(
    msg: pb.common_pb2.ModelInputProperties, depth: int = 0
) -> dict[str, object]:
    return {key: _decode_metadata(item, depth) for key, item in msg.values.items()}


def _check_fields(data: Mapping, required: frozenset[str], *optional: str) -> None:
    keys = data.keys()
    if not required <= keys or keys - required - set(optional) - {"metadata"}:
        raise TypeError("Unexpected or missing external tensor handle fields")


def _uint(value: object, field: str, bits: int = 64) -> int:
    if type(value) is not int or not 0 <= value < 2**bits:
        raise TypeError(f"External tensor {field} must be a uint{bits}")
    return value


def _dimensions(value: object, field: str) -> list[int]:
    if not isinstance(value, (list, tuple)):
        raise TypeError(f"External tensor {field} must be a sequence of integers")
    return [_uint(v, field) for v in value]


def _bool(value: object, field: str) -> bool:
    if type(value) is not bool:
        raise TypeError(f"External tensor {field} must be a bool")
    return value


def _text(value: object, field: str) -> str:
    if type(value) is not str or not value or not value.isprintable():
        raise TypeError(f"External tensor {field} must be a nonempty printable string")
    return value


def _bytes(value: object, field: str) -> bytes:
    if type(value) is not bytes:
        raise TypeError(f"External tensor {field} must be bytes")
    return value


def _from_base64(value: object, field: str) -> bytes:
    if type(value) is not str:
        raise TypeError(f"External tensor {field} must be a base64 string")
    try:
        raw = base64.b64decode(value, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError(f"Invalid base64 in external tensor {field}") from exc
    if _to_base64(raw) != value:
        raise ValueError(f"Noncanonical base64 in external tensor {field}")
    return raw


def _to_base64(value: bytes) -> str:
    return base64.b64encode(value).decode("ascii")


def _check_host(
    descriptor: pb.common_pb2.CudaIpcTensorHandle
    | pb.common_pb2.TorchShmTensorHandle
    | pb.common_pb2.LocalTensorHandle,
) -> None:
    if not descriptor.HasField("host_id"):
        raise ValueError("External tensor handle requires a host_id")
    if descriptor.host_id != socket.gethostname():
        raise ValueError("External tensor handle belongs to another host")


def _check_device_uuid(device_uuid: str) -> None:
    try:
        UUID(device_uuid.removeprefix("GPU-").removeprefix("MIG-"))
    except ValueError as exc:
        raise ValueError("Invalid CUDA IPC device_uuid") from exc


def _check_storage_bounds(
    shape: Sequence[int],
    strides: Sequence[int],
    itemsize: int,
    byte_size: int,
    offset: int,
    size: int,
) -> None:
    extent = 0
    if byte_size:
        extent = 1 + sum((n - 1) * s for n, s in zip(shape, strides))
    if (offset + extent) * itemsize > size:
        raise ValueError("External tensor view exceeds its storage")


def _check_storage(msg: pb.common_pb2.ExternalTensorHandle, offset: int, size: int) -> None:
    _check_storage_bounds(
        msg.shape, msg.strides, DTYPE_INFO[msg.dtype][2], msg.byte_size, offset, size
    )


def _native_dtype_itemsize(dtype_name: str) -> int:
    if dtype_name in _TORCH_DTYPES:
        return DTYPE_INFO[_TORCH_DTYPES[dtype_name]][2]
    if not dtype_name.startswith("torch."):
        raise ValueError(f"Unsupported external tensor dtype: {dtype_name}")
    attr = dtype_name.removeprefix("torch.")
    if not attr.isidentifier():
        raise ValueError(f"Unsupported external tensor dtype: {dtype_name}")
    import torch

    dtype = getattr(torch, attr, None)
    if not isinstance(dtype, torch.dtype) or dtype.itemsize <= 0:
        raise ValueError(f"Unsupported external tensor dtype: {dtype_name}")
    return dtype.itemsize


def _validate_handle(msg: pb.common_pb2.ExternalTensorHandle, *, for_release: bool = False) -> str:
    transport = msg.WhichOneof("transport")
    if transport is None:
        raise ValueError("External tensor handle requires a transport")
    if (
        not for_release
        and msg.HasField("expires_at_unix_ms")
        and msg.expires_at_unix_ms <= time.time_ns() // 1_000_000
    ):
        raise ValueError("External tensor handle has expired")
    if transport == "local":
        _check_host(msg.local)
        if msg.local.producer_pid != os.getpid():
            raise ValueError("Process-local tensor handle belongs to another process")
        if msg.dtype or msg.shape or msg.strides or msg.byte_size:
            raise ValueError("Invalid process-local tensor handle")
        return transport
    if msg.dtype not in DTYPE_INFO or len(msg.shape) != len(msg.strides):
        raise ValueError("Invalid external tensor dtype, shape or strides")
    itemsize = DTYPE_INFO[msg.dtype][2]
    if msg.byte_size != math.prod(msg.shape) * itemsize:
        raise ValueError("External tensor byte_size does not match its shape and dtype")
    if transport == "cuda_ipc":
        desc = msg.cuda_ipc
        _check_host(desc)
        if desc.HasField("device_uuid"):
            _check_device_uuid(desc.device_uuid)
        if desc.storage_device > 127:  # PyTorch c10::DeviceIndex is signed int8.
            raise ValueError("Invalid CUDA IPC storage_device")
        if not (
            1 <= len(desc.storage_handle) <= _MAX_IPC_HANDLE_BYTES
            and 1 <= len(desc.ref_counter_handle) <= _MAX_IPC_HANDLE_BYTES
        ):
            raise ValueError("Invalid CUDA IPC storage or reference counter handle")
        if desc.ref_counter_offset >= _CUDA_IPC_REF_COUNTER_FILE_SIZE:
            raise ValueError("Invalid CUDA IPC ref_counter_offset")
        if len(desc.event_handle) > _MAX_IPC_HANDLE_BYTES or (
            desc.event_sync_required and len(desc.event_handle) != 64
        ):
            raise ValueError("Invalid CUDA IPC event handle")
        if desc.byte_offset + desc.storage_size_bytes > _MAX_NATIVE_OFFSET:
            raise ValueError("CUDA IPC storage range exceeds native bounds")
        _check_storage(msg, desc.tensor_offset, desc.storage_size_bytes)
    elif transport == "shm_or_blob":
        blob = msg.shm_or_blob
        if blob.HasField("torch_shm"):
            desc = blob.torch_shm
            _check_host(desc)
            if blob.blob_id or blob.digest or not desc.manager_handle or not desc.storage_handle:
                raise ValueError("Invalid PyTorch shared storage handle")
            storage_size_bytes = desc.storage_size * itemsize
            if storage_size_bytes > _MAX_NATIVE_OFFSET:
                raise ValueError("PyTorch shared storage range exceeds native bounds")
            _check_storage(msg, desc.tensor_storage_offset, storage_size_bytes)
        elif not blob.blob_id or len(blob.digest) not in (0, 32):
            raise ValueError("Invalid external tensor blob handle")
        if blob.size != msg.byte_size:
            raise ValueError("External tensor blob size does not match byte_size")
    elif transport == "nixl":
        for field in ("agent_name", "endpoint", "lease_id"):
            _text(getattr(msg.nixl, field), field)
        if not msg.nixl.xfer_descriptor:
            raise ValueError("NIXL tensor handle requires a transfer descriptor")
    return transport


def encode_external_tensor_handle(
    value: object, *, for_release: bool = False
) -> pb.common_pb2.ExternalTensorHandle:
    """Encode a native shared tensor dict or a transport descriptor."""
    if isinstance(value, pb.common_pb2.ExternalTensorHandle):
        _validate_handle(value, for_release=for_release)
        if not for_release and value.HasField("metadata"):
            _decode_properties(value.metadata)
        return value
    if not isinstance(value, Mapping):
        raise TypeError("External tensor handle must be a mapping")
    method = value.get("method_key")
    if "method_key" in value:
        _uint(method, "method_key")
    msg = pb.common_pb2.ExternalTensorHandle()
    desc = None
    if "expires_at_unix_ms" in value:
        msg.expires_at_unix_ms = _uint(value["expires_at_unix_ms"], "expires_at_unix_ms")
    if method == _CUDA:
        _check_fields(value, _CUDA_FIELDS, "expires_at_unix_ms", "host_id", "device_uuid")
        desc = msg.cuda_ipc
        desc.storage_handle = _from_base64(value["storage_handle"], "storage_handle")
        desc.byte_offset = _uint(value["storage_offset_bytes"], "storage_offset_bytes")
        desc.storage_device = _uint(value["storage_device"], "storage_device", 32)
        desc.storage_size_bytes = _uint(value["storage_size_bytes"], "storage_size_bytes")
        desc.tensor_offset = _uint(value["tensor_offset"], "tensor_offset")
        desc.requires_grad = _bool(value["requires_grad"], "requires_grad")
        desc.ref_counter_handle = _from_base64(value["ref_counter_handle"], "ref_counter_handle")
        desc.ref_counter_offset = _uint(value["ref_counter_offset"], "ref_counter_offset")
        desc.event_handle = _from_base64(value["event_handle"], "event_handle")
        desc.event_sync_required = _bool(value["event_sync_required"], "event_sync_required")
        if "device_uuid" in value:
            desc.device_uuid = _text(value["device_uuid"], "device_uuid")
        _set_storage_metadata(msg, value, "dtype")
    elif method == _CPU:
        _check_fields(value, _CPU_FIELDS, "expires_at_unix_ms", "host_id", "trtllm_export_id")
        desc = msg.shm_or_blob.torch_shm
        desc.manager_handle = _from_base64(value["manager_handle"], "manager_handle")
        desc.storage_handle = _from_base64(value["storage_handle"], "storage_handle")
        desc.storage_size = _uint(value["storage_size"], "storage_size")
        desc.tensor_storage_offset = _uint(value["tensor_storage_offset"], "tensor_storage_offset")
        _set_storage_metadata(msg, value, "storage_dtype")
        msg.shm_or_blob.size = msg.byte_size
    elif method == _LOCAL:
        _check_fields(value, _LOCAL_FIELDS, "expires_at_unix_ms", "host_id")
        desc = msg.local
        desc.local_token = _uint(value["local_token"], "local_token")
        desc.producer_pid = _uint(value["producer_pid"], "producer_pid", 32)
    elif method is None and value.get("transport") in ("nixl", "shm_or_blob"):
        if value["transport"] == "nixl":
            _check_fields(value, _NIXL_FIELDS, "expires_at_unix_ms")
        else:
            _check_fields(value, _BLOB_FIELDS, "expires_at_unix_ms", "digest")
        _set_tensor_metadata(msg, value["dtype"], value["shape"], value["strides"])
        msg.byte_size = _uint(value["byte_size"], "byte_size")
        if value["transport"] == "nixl":
            msg.nixl.agent_name = _text(value["agent_name"], "agent_name")
            msg.nixl.endpoint = _text(value["endpoint"], "endpoint")
            msg.nixl.lease_id = _text(value["lease_id"], "lease_id")
            msg.nixl.xfer_descriptor = _bytes(value["xfer_descriptor"], "xfer_descriptor")
        else:
            msg.shm_or_blob.blob_id = _uint(value["blob_id"], "blob_id")
            msg.shm_or_blob.size = msg.byte_size
            if "digest" in value:
                digest = _bytes(value["digest"], "digest")
                if len(digest) != 32:
                    raise ValueError("External tensor blob digest must contain 32 bytes")
                msg.shm_or_blob.digest = digest
    else:
        raise TypeError("Unknown external tensor handle transport or method_key")

    if desc is not None:
        if "host_id" in value:
            desc.host_id = _text(value["host_id"], "host_id")
        else:
            desc.host_id = socket.gethostname()
            msg.inferred_host_id = True
    if not for_release and "metadata" in value:
        _encode_properties(msg.metadata, value["metadata"])
    if method == _CPU:
        # v1.3+ already carries this reserved property. Keep it separate from
        # layout in native dictionaries, including the release-only path.
        if "trtllm_export_id" in value and not for_release:
            _text(value["trtllm_export_id"], "trtllm_export_id")
        if export_id := cpu_export_id(value):
            msg.metadata.values["trtllm_export_id"].text = export_id
    _validate_handle(msg, for_release=for_release)
    return msg


def _set_tensor_metadata(
    msg: pb.common_pb2.ExternalTensorHandle, dtype: object, shape: object, strides: object
) -> None:
    name = _text(dtype, "dtype")
    if name not in _TORCH_DTYPES:
        raise ValueError(f"Unsupported external tensor dtype: {name}")
    msg.dtype = _TORCH_DTYPES[name]
    msg.shape.extend(_dimensions(shape, "shape"))
    msg.strides.extend(_dimensions(strides, "strides"))


def _set_storage_metadata(
    msg: pb.common_pb2.ExternalTensorHandle, value: Mapping, dtype_key: str
) -> None:
    _set_tensor_metadata(msg, value[dtype_key], value["tensor_size"], value["tensor_stride"])
    msg.byte_size = _uint(math.prod(msg.shape) * DTYPE_INFO[msg.dtype][2], "byte_size")


def decode_external_tensor_handle(
    msg: pb.common_pb2.ExternalTensorHandle, *, for_release: bool = False
) -> VerifiedTensorHandle:
    """Restore a native descriptor without importing torch or opening the handle."""
    transport = _validate_handle(msg, for_release=for_release)
    result = VerifiedTensorHandle()
    if not for_release and msg.HasField("metadata"):
        result["metadata"] = _decode_properties(msg.metadata)
    if msg.HasField("expires_at_unix_ms"):
        result["expires_at_unix_ms"] = msg.expires_at_unix_ms
    dtype = f"torch.{DTYPE_INFO[msg.dtype][1]}" if msg.dtype else None
    if transport == "cuda_ipc":
        desc = msg.cuda_ipc
        result.update(
            method_key=_CUDA,
            tensor_size=list(msg.shape),
            tensor_stride=list(msg.strides),
            dtype=dtype,
            tensor_offset=desc.tensor_offset,
            storage_device=desc.storage_device,
            storage_handle=_to_base64(desc.storage_handle),
            storage_size_bytes=desc.storage_size_bytes,
            storage_offset_bytes=desc.byte_offset,
            requires_grad=desc.requires_grad,
            ref_counter_handle=_to_base64(desc.ref_counter_handle),
            ref_counter_offset=desc.ref_counter_offset,
            event_handle=_to_base64(desc.event_handle),
            event_sync_required=desc.event_sync_required,
        )
        if desc.HasField("device_uuid"):
            result["device_uuid"] = desc.device_uuid
    elif transport == "shm_or_blob" and msg.shm_or_blob.HasField("torch_shm"):
        desc = msg.shm_or_blob.torch_shm
        if export_id := _wire_cpu_export_id(msg):
            result["trtllm_export_id"] = export_id
            if "metadata" in result:
                result["metadata"].pop("trtllm_export_id", None)
                if not result["metadata"]:
                    del result["metadata"]
        result.update(
            method_key=_CPU,
            tensor_size=list(msg.shape),
            tensor_stride=list(msg.strides),
            storage_dtype=dtype,
            tensor_storage_offset=desc.tensor_storage_offset,
            manager_handle=_to_base64(desc.manager_handle),
            storage_handle=_to_base64(desc.storage_handle),
            storage_size=desc.storage_size,
        )
    elif transport == "local":
        desc = msg.local
        result.update(
            method_key=_LOCAL, local_token=desc.local_token, producer_pid=desc.producer_pid
        )
    else:
        result.update(
            transport=transport,
            dtype=dtype,
            shape=list(msg.shape),
            strides=list(msg.strides),
            byte_size=msg.byte_size,
        )
        if transport == "nixl":
            result.update(
                agent_name=msg.nixl.agent_name,
                endpoint=msg.nixl.endpoint,
                xfer_descriptor=msg.nixl.xfer_descriptor,
                lease_id=msg.nixl.lease_id,
            )
        else:
            result["blob_id"] = msg.shm_or_blob.blob_id
            if msg.shm_or_blob.digest:
                result["digest"] = msg.shm_or_blob.digest
        return result
    if desc.HasField("host_id"):
        result["host_id"] = desc.host_id
    return result


def _wire_cpu_export_id(handle: pb.common_pb2.ExternalTensorHandle) -> str | None:
    entry = handle.metadata.values.get("trtllm_export_id")
    return entry.text if entry is not None and entry.text else None


def tensor_export_key(handle: object) -> tuple:
    """Identify a typed or native export without opening or validating storage."""
    if isinstance(handle, pb.common_pb2.ExternalTensorHandle):
        if handle.shm_or_blob.HasField("torch_shm"):
            if export_id := _wire_cpu_export_id(handle):
                return ("cpu", export_id)
            desc = handle.shm_or_blob.torch_shm
            return (
                "untagged_cpu",
                _to_base64(desc.manager_handle),
                _to_base64(desc.storage_handle),
            )
        if handle.HasField("cuda_ipc"):
            # Match native_export_key even when a prebuilt frame has its own index.
            cuda = handle.cuda_ipc
            return (
                "cuda",
                _to_base64(cuda.storage_handle),
                _to_base64(cuda.ref_counter_handle),
                cuda.ref_counter_offset,
            )
        if handle.HasField("request_export_index"):
            return ("index", handle.request_export_index)
    return native_export_key(handle)


def validate_cpu_exports(handles: Iterable[object]) -> None:
    """Reject ambiguous legacy copies before ownership can pass to another process.

    Storage identifies an ambiguity, never a second increment. Old senders can
    express aliases with a shared dictionary or a single request export index.
    """
    legacy = {}
    for handle in handles:
        key = tensor_export_key(handle)
        if key[0] != "untagged_cpu":
            continue
        alias = ("object", id(handle))
        if isinstance(handle, pb.common_pb2.ExternalTensorHandle) and handle.HasField(
            "request_export_index"
        ):
            alias = ("index", handle.request_export_index)
        if legacy.setdefault(key, alias) != alias:
            raise ValueError("CPU export copies require trtllm_export_id")


def is_external_tensor_handle(value: object) -> bool:
    return isinstance(value, pb.common_pb2.ExternalTensorHandle) or (
        isinstance(value, Mapping)
        and (
            (
                "method_key" in value
                and ("storage_handle" in value or "local_token" in value or "producer_pid" in value)
            )
            or (value.get("transport") == "nixl" and _NIXL_FIELDS.issubset(value))
            or (value.get("transport") == "shm_or_blob" and _BLOB_FIELDS.issubset(value))
        )
    )


def _collect_external_tensor_handles(*roots: object) -> Iterator[object]:
    stack = list(roots)
    seen: set[int] = set()
    while stack:
        value = stack.pop()
        if id(value) in seen:
            continue
        if isinstance(value, (Mapping, list, tuple, pb.common_pb2.ExternalTensorHandle)):
            seen.add(id(value))
        if is_external_tensor_handle(value):
            yield value
        elif isinstance(value, Mapping):
            stack.extend(value.values())
        elif isinstance(value, (list, tuple)):
            stack.extend(value)


def iter_verified_tensor_handles(*roots: object) -> Iterator[VerifiedTensorHandle]:
    """Yield every VerifiedTensorHandle without short-circuiting on handle-shaped POD dicts."""
    stack = list(roots)
    seen: set[int] = set()
    while stack:
        value = stack.pop()
        if isinstance(value, VerifiedTensorHandle):
            if id(value) not in seen:
                seen.add(id(value))
                yield value
        elif isinstance(value, Mapping):
            if id(value) not in seen:
                seen.add(id(value))
                stack.extend(value.values())
        elif isinstance(value, (list, tuple)):
            if id(value) not in seen:
                seen.add(id(value))
                stack.extend(value)


def request_tensor_handles(request: object) -> Iterator[object]:
    mm = getattr(request, "multimodal_params", None)
    dp = getattr(request, "disaggregated_params", None)
    if isinstance(mm, pb.request_pb2.MultimodalInput):
        from .codec import external_tensor_handles_in

        yield from external_tensor_handles_in(mm)
    yield from _collect_external_tensor_handles(
        mm.get("multimodal_data")
        if isinstance(mm, Mapping)
        else getattr(mm, "multimodal_data", None),
        mm.get("embeddings") if isinstance(mm, Mapping) else None,
        getattr(dp, "multimodal_embedding_handles", None),
        getattr(dp, "mrope_position_ids_handle", None),
        getattr(dp, "mrope_position_deltas_handle", None),
    )


def result_tensor_handles(result: object) -> Iterator[object]:
    yield from _collect_external_tensor_handles(
        getattr(result, "mm_embedding_handles", None),
        getattr(result, "mrope_position_ids_handle", None),
        getattr(result, "mrope_position_deltas_handle", None),
    )


def is_local_tensor_handle(value: object) -> bool:
    if isinstance(value, pb.common_pb2.ExternalTensorHandle):
        return value.HasField("local")
    return isinstance(value, Mapping) and value.get("method_key") == _LOCAL


def _validate_native_release_descriptor(value: object) -> VerifiedTensorHandle | None:
    """Validate a native shared-tensor dict for local cleanup without wire dtype restrictions."""
    if not isinstance(value, Mapping):
        raise TypeError("External tensor handle must be a mapping")
    if "method_key" not in value:
        if value.get("transport") in ("nixl", "shm_or_blob"):
            return None
        raise TypeError("Unknown external tensor handle transport or method_key")
    method = _uint(value["method_key"], "method_key")
    descriptor = VerifiedTensorHandle()
    if "expires_at_unix_ms" in value:
        descriptor["expires_at_unix_ms"] = _uint(value["expires_at_unix_ms"], "expires_at_unix_ms")
    if "host_id" in value:
        host_id = _text(value["host_id"], "host_id")
        if host_id != socket.gethostname():
            raise ValueError("External tensor handle belongs to another host")
    else:
        host_id = socket.gethostname()

    if method == _CUDA:
        _check_fields(value, _CUDA_FIELDS, "expires_at_unix_ms", "host_id", "device_uuid")
        storage_handle = _from_base64(value["storage_handle"], "storage_handle")
        ref_counter_handle = _from_base64(value["ref_counter_handle"], "ref_counter_handle")
        event_handle = _from_base64(value["event_handle"], "event_handle")
        storage_offset_bytes = _uint(value["storage_offset_bytes"], "storage_offset_bytes")
        storage_device = _uint(value["storage_device"], "storage_device", 32)
        storage_size_bytes = _uint(value["storage_size_bytes"], "storage_size_bytes")
        tensor_offset = _uint(value["tensor_offset"], "tensor_offset")
        requires_grad = _bool(value["requires_grad"], "requires_grad")
        ref_counter_offset = _uint(value["ref_counter_offset"], "ref_counter_offset")
        event_sync_required = _bool(value["event_sync_required"], "event_sync_required")
        dtype_name = _text(value["dtype"], "dtype")
        shape = _dimensions(value["tensor_size"], "shape")
        strides = _dimensions(value["tensor_stride"], "strides")
        if len(shape) != len(strides):
            raise ValueError("Invalid external tensor dtype, shape or strides")
        itemsize = _native_dtype_itemsize(dtype_name)
        byte_size = _uint(math.prod(shape) * itemsize, "byte_size")
        if storage_device > 127:  # PyTorch c10::DeviceIndex is signed int8.
            raise ValueError("Invalid CUDA IPC storage_device")
        if not (
            1 <= len(storage_handle) <= _MAX_IPC_HANDLE_BYTES
            and 1 <= len(ref_counter_handle) <= _MAX_IPC_HANDLE_BYTES
        ):
            raise ValueError("Invalid CUDA IPC storage or reference counter handle")
        if ref_counter_offset >= _CUDA_IPC_REF_COUNTER_FILE_SIZE:
            raise ValueError("Invalid CUDA IPC ref_counter_offset")
        if len(event_handle) > _MAX_IPC_HANDLE_BYTES or (
            event_sync_required and len(event_handle) != 64
        ):
            raise ValueError("Invalid CUDA IPC event handle")
        if storage_offset_bytes + storage_size_bytes > _MAX_NATIVE_OFFSET:
            raise ValueError("CUDA IPC storage range exceeds native bounds")
        _check_storage_bounds(
            shape, strides, itemsize, byte_size, tensor_offset, storage_size_bytes
        )
        descriptor.update(
            method_key=_CUDA,
            tensor_size=shape,
            tensor_stride=strides,
            dtype=dtype_name,
            tensor_offset=tensor_offset,
            storage_device=storage_device,
            storage_handle=_to_base64(storage_handle),
            storage_size_bytes=storage_size_bytes,
            storage_offset_bytes=storage_offset_bytes,
            requires_grad=requires_grad,
            ref_counter_handle=_to_base64(ref_counter_handle),
            ref_counter_offset=ref_counter_offset,
            event_handle=_to_base64(event_handle),
            event_sync_required=event_sync_required,
            host_id=host_id,
        )
        if "device_uuid" in value:
            device_uuid = _text(value["device_uuid"], "device_uuid")
            _check_device_uuid(device_uuid)
            descriptor["device_uuid"] = device_uuid
        return descriptor

    if method == _CPU:
        _check_fields(value, _CPU_FIELDS, "expires_at_unix_ms", "host_id", "trtllm_export_id")
        manager_handle = _from_base64(value["manager_handle"], "manager_handle")
        storage_handle = _from_base64(value["storage_handle"], "storage_handle")
        if not manager_handle or not storage_handle:
            raise ValueError("Invalid PyTorch shared storage handle")
        storage_size = _uint(value["storage_size"], "storage_size")
        tensor_storage_offset = _uint(value["tensor_storage_offset"], "tensor_storage_offset")
        dtype_name = _text(value["storage_dtype"], "storage_dtype")
        shape = _dimensions(value["tensor_size"], "shape")
        strides = _dimensions(value["tensor_stride"], "strides")
        if len(shape) != len(strides):
            raise ValueError("Invalid external tensor dtype, shape or strides")
        itemsize = _native_dtype_itemsize(dtype_name)
        byte_size = _uint(math.prod(shape) * itemsize, "byte_size")
        storage_size_bytes = storage_size * itemsize
        if storage_size_bytes > _MAX_NATIVE_OFFSET:
            raise ValueError("PyTorch shared storage range exceeds native bounds")
        _check_storage_bounds(
            shape, strides, itemsize, byte_size, tensor_storage_offset, storage_size_bytes
        )
        if export_id := cpu_export_id(value):
            descriptor["trtllm_export_id"] = export_id
        descriptor.update(
            method_key=_CPU,
            tensor_size=shape,
            tensor_stride=strides,
            storage_dtype=dtype_name,
            tensor_storage_offset=tensor_storage_offset,
            manager_handle=_to_base64(manager_handle),
            storage_handle=_to_base64(storage_handle),
            storage_size=storage_size,
            host_id=host_id,
        )
        return descriptor

    if method == _LOCAL:
        _check_fields(value, _LOCAL_FIELDS, "expires_at_unix_ms", "host_id")
        local_token = _uint(value["local_token"], "local_token")
        producer_pid = _uint(value["producer_pid"], "producer_pid", 32)
        if producer_pid != os.getpid():
            raise ValueError("Process-local tensor handle belongs to another process")
        descriptor.update(
            method_key=_LOCAL,
            local_token=local_token,
            producer_pid=producer_pid,
            host_id=host_id,
        )
        return descriptor

    raise TypeError("Unknown external tensor handle transport or method_key")


def release_external_tensor_handle(value: object, *, claimed: set[tuple] | None = None) -> None:
    """Reclaim a dropped export, sharing claims across aliases in one cleanup."""
    try:
        if isinstance(value, pb.common_pb2.ExternalTensorHandle):
            descriptor: VerifiedTensorHandle | None = decode_external_tensor_handle(
                value, for_release=True
            )
        else:
            descriptor = _validate_native_release_descriptor(value)
        if descriptor is not None and "method_key" in descriptor:
            from tensorrt_llm._torch.shared_tensor import SharedTensorContainer

            if claimed is not None:
                # Only a validated descriptor can claim the reference. Once native
                # release starts, even an exception may follow a counter decrement.
                key = native_export_key(descriptor)
                if key in claimed:
                    return
                claimed.add(key)
            SharedTensorContainer.release_dict(descriptor)
    except (KeyError, ValueError, TypeError, OSError, RuntimeError) as exc:
        logger.warning("Could not release external tensor handle: %s", exc)

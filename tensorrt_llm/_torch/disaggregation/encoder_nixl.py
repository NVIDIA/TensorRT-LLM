# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Single-use encoder handoffs using the native TRT-LLM NIXL transfer agent."""

import base64
import hashlib
import json
import math
import threading
import time
import uuid
import weakref
from contextlib import contextmanager
from dataclasses import dataclass

import torch

from tensorrt_llm._torch.shared_tensor import SharedTensorContainer
from tensorrt_llm.disaggregated_params import DisaggregatedParams
from tensorrt_llm.logger import logger

from .encoder_output import (
    EncodedMediaRef,
    EncoderCapacityError,
    EncoderInput,
    EncoderTransferRejected,
    EncoderUnavailableError,
    _capture_encoder_decode_state,
    _config_digest,
    _encoder_byte_limits,
    _encoder_input_params,
    _encoder_output_params,
    _input_digest,
    _release,
    _validate_handoff_metadata,
    take_encoder_exports,
)

BACKEND = "trtllm-nixl-encoder-v1"
_MAX_REFERENCE_BYTES = 64 * 1024
_MAX_RECEIVE_SLOTS = 8
_MAX_TENSORS = 64
_TTL_SECONDS = 300
_TIMEOUT_SECONDS = 30
_DTYPES = {
    str(dtype): dtype
    for dtype in (
        torch.float32,
        torch.float16,
        torch.bfloat16,
        torch.int32,
        torch.int64,
        torch.uint8,
    )
}
# An uncertain remote WRITE may still touch these buffers. Retain registrations
# and tensors until process exit; quarantined receives remain charged to quota.
_QUARANTINED = []

_STAGING_LOCK = threading.Lock()
_NEXT_STAGING_ALLOC_ID = 0
# device_index -> {pointer: (alloc_id, size_bytes)} for live cudaMalloc staging buffers.
_LIVE_STAGING_BY_DEVICE: dict[int, dict[int, tuple[int, int]]] = {}
# device_index -> {pointer: (alloc_id, size_bytes)} for buffers currently retained in _QUARANTINED.
_QUARANTINED_STAGING_BY_DEVICE: dict[int, dict[int, tuple[int, int]]] = {}


def _device_index(device: torch.device) -> int:
    if device.index is not None:
        return int(device.index)
    return int(torch.cuda.current_device()) if torch.cuda.is_available() else 0


def _record_live_staging(device_index: int, pointer: int, size: int) -> int:
    global _NEXT_STAGING_ALLOC_ID
    with _STAGING_LOCK:
        _NEXT_STAGING_ALLOC_ID += 1
        alloc_id = _NEXT_STAGING_ALLOC_ID
        _LIVE_STAGING_BY_DEVICE.setdefault(device_index, {})[pointer] = (alloc_id, size)
        return alloc_id


def _release_live_staging(device_index: int, pointer: int, alloc_id: int) -> None:
    with _STAGING_LOCK:
        bucket = _LIVE_STAGING_BY_DEVICE.get(device_index)
        if bucket is not None:
            entry = bucket.get(pointer)
            if entry is not None and entry[0] == alloc_id:
                del bucket[pointer]
            if not bucket:
                _LIVE_STAGING_BY_DEVICE.pop(device_index, None)
        q_bucket = _QUARANTINED_STAGING_BY_DEVICE.get(device_index)
        if q_bucket is not None:
            q_entry = q_bucket.get(pointer)
            if q_entry is not None and q_entry[0] == alloc_id:
                del q_bucket[pointer]
            if not q_bucket:
                _QUARANTINED_STAGING_BY_DEVICE.pop(device_index, None)


def _record_quarantined_tensors(tensors) -> None:
    entries: list[tuple[int, int, int]] = []
    for tensor in tensors or ():
        if isinstance(tensor, torch.Tensor) and tensor.is_cuda:
            nbytes = tensor.numel() * tensor.element_size()
            if nbytes > 0:
                entries.append((_device_index(tensor.device), int(tensor.data_ptr()), nbytes))
    if not entries:
        return
    with _STAGING_LOCK:
        for dev_idx, ptr, nbytes in entries:
            live_entry = _LIVE_STAGING_BY_DEVICE.get(dev_idx, {}).get(ptr)
            alloc_id = live_entry[0] if live_entry is not None else 0
            _QUARANTINED_STAGING_BY_DEVICE.setdefault(dev_idx, {})[ptr] = (alloc_id, nbytes)


def live_staging_allocations(device_index: int) -> tuple[int, int, int, int]:
    """Return ``(count, total_bytes, quarantined_count, quarantined_bytes)`` on ``device_index``."""
    with _STAGING_LOCK:
        live = list(_LIVE_STAGING_BY_DEVICE.get(device_index, {}).values())
        quarantined = list(_QUARANTINED_STAGING_BY_DEVICE.get(device_index, {}).values())
    return (
        len(live),
        sum(size for _, size in live),
        len(quarantined),
        sum(size for _, size in quarantined),
    )


def _encode(value):
    result = json.dumps(value, separators=(",", ":"), allow_nan=False).encode()
    if len(result) > _MAX_REFERENCE_BYTES:
        raise ValueError("encoder transfer metadata exceeds the size limit")
    return result


def _decode(value):
    if not value or len(value) > _MAX_REFERENCE_BYTES:
        raise ValueError("invalid encoder transfer metadata size")
    try:
        result = json.loads(value)
    except (ValueError, UnicodeError, RecursionError) as error:
        raise ValueError("invalid encoder transfer metadata") from error
    if not isinstance(result, dict):
        raise ValueError("encoder transfer metadata must be an object")
    return result


def _native_agent(name):
    from tensorrt_llm._torch.disaggregation.nixl.agent import NixlTransferAgent

    return NixlTransferAgent(name)


def _free_staging(
    runtime,
    pointer: int,
    device: torch.device,
    dev_idx: int | None = None,
    alloc_id: int | None = None,
) -> None:
    resolved_idx = _device_index(device) if dev_idx is None else dev_idx
    try:
        with torch.cuda.device(torch.device("cuda", resolved_idx)):
            error = runtime.cudaFree(pointer)[0]
        if int(error):
            logger.error(f"encoder staging cudaFree failed: {error}")
        elif alloc_id is not None:
            _release_live_staging(resolved_idx, int(pointer), alloc_id)
    except Exception as error:
        logger.error(f"encoder staging cleanup failed: {error}")


class _CudaStagingBuffer:
    """One cudaMalloc allocation, independent of PyTorch expandable segments."""

    def __init__(self, size: int, device: torch.device) -> None:
        from cuda.bindings import runtime

        dev_idx = _device_index(device)
        resolved_device = torch.device("cuda", dev_idx)
        with torch.cuda.device(resolved_device):
            error, pointer = runtime.cudaMalloc(size)
        if int(error):
            raise RuntimeError(f"encoder staging cudaMalloc failed: {error}")
        alloc_id = _record_live_staging(dev_idx, int(pointer), size)
        weakref.finalize(self, _free_staging, runtime, pointer, resolved_device, dev_idx, alloc_id)
        self.__cuda_array_interface__ = {
            "shape": (size,),
            "typestr": "|u1",
            "data": (int(pointer), False),
            "version": 3,
        }


def _empty_staging(shape, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    if device.type != "cuda":
        return torch.empty(shape, dtype=dtype, device=device)
    owner = _CudaStagingBuffer(math.prod(shape) * dtype.itemsize, device)
    return torch.as_tensor(owner, device=device).view(dtype).view(shape)


def _copy_staging(tensor: torch.Tensor, device: torch.device) -> torch.Tensor:
    if device.type != "cuda":
        return tensor.detach().to(device).contiguous().clone()
    return _empty_staging(tensor.shape, tensor.dtype, device).copy_(tensor)


def _descriptors(tensors, name):
    from tensorrt_llm._torch.disaggregation.base.agent import (
        MemoryDescs,
        MemoryType,
        RegMemoryDescs,
    )

    cuda = tensors[0].is_cuda
    if any(tensor.is_cuda != cuda for tensor in tensors):
        raise ValueError("encoder transfer tensors must share a memory type")
    kind = MemoryType.VRAM if cuda else MemoryType.DRAM
    descs = [(t.data_ptr(), t.numel() * t.element_size(), t.device.index or 0) for t in tensors]
    reg = RegMemoryDescs("VRAM" if cuda else "DRAM", [(*d, name) for d in descs])
    return reg, MemoryDescs(kind, descs), descs


@dataclass
class _Export:
    tensors: list
    metadata: dict
    created: float
    size: int


class NixlEncoderCache:
    """Native NIXL outputs with the same byte-budget settings as EncoderCache."""

    backend = BACKEND

    def __init__(
        self,
        endpoint,
        model_revision,
        *,
        device="cuda:0",
        agent_factory=_native_agent,
        request_transfer=None,
        max_tensor_bytes=None,
        max_cache_bytes=None,
        agent_pool_capacity=0,
    ):
        self._max_tensor_bytes, self._max_cache_bytes = _encoder_byte_limits(
            max_tensor_bytes, max_cache_bytes
        )
        if type(agent_pool_capacity) is not int or not 0 <= agent_pool_capacity <= 8:
            raise ValueError("encoder idle agent pool capacity must be between 0 and 8")
        if (
            not isinstance(model_revision, str)
            or len(model_revision) not in (40, 64)
            or any(c not in "0123456789abcdef" for c in model_revision)
        ):
            raise ValueError("NIXL encoder transfer requires a pinned model revision")
        if endpoint and ("://" in endpoint or "/" in endpoint):
            raise ValueError("encoder endpoint must be a reachable host:port")
        self.endpoint = endpoint
        self.model_revision = model_revision
        self.device = torch.device(device)
        self.name = f"trtllm-encoder-{uuid.uuid4().hex}"
        self._agent_factory = agent_factory
        self._request_transfer = request_transfer
        # Fail startup before advertising a backend that cannot initialize.
        probe = agent_factory(f"{self.name}-probe")
        probe.shutdown()
        self._lock = threading.Condition()
        self._active = 0
        self._exports = {}
        self._claims = {}
        self._used = 0
        self._receive_slots = 0
        self._quarantined_receive_slots = 0
        self._quarantined_receive_bytes = 0
        self.failed = False
        self._closed = False
        self._closing = False
        self._close_error = None
        # Cache only clean idle agents. Registrations and remote metadata remain
        # request-owned; overlapping receives always check out separate agents.
        self._agent_pool_capacity = agent_pool_capacity
        self._idle_agents = []

    @contextmanager
    def _operation(self, *, unavailable_error=EncoderUnavailableError):
        with self._lock:
            self._healthy(unavailable_error=unavailable_error)
            self._active += 1
        try:
            yield
        finally:
            with self._lock:
                self._active -= 1
                self._lock.notify_all()

    def _checkout_agent(self, role):
        with self._lock:
            if self._idle_agents:
                return self._idle_agents.pop()
        name = f"{self.name}-{role}-{uuid.uuid4().hex}"
        return name, self._agent_factory(name)

    def _agent_pool_has_room(self):
        # Caller holds the state lock; no native operations run under this lock.
        return (
            not self.failed
            and not self._closing
            and len(self._idle_agents) < self._agent_pool_capacity
        )

    def _recycle_agent(self, name, agent):
        with self._lock:
            if self._agent_pool_has_room():
                self._idle_agents.append((name, agent))
                return
        agent.shutdown()

    def _quarantine(self, *resources):
        with self._lock:
            self.failed = True
            _QUARANTINED.append(resources)
        for resource in resources:
            if isinstance(resource, _Export):
                _record_quarantined_tensors(resource.tensors)

    def _quarantine_receive(self, total, agent, tensors, registration):
        with self._lock:
            self._quarantined_receive_slots += 1
            self._quarantined_receive_bytes += total
            if (
                self._quarantined_receive_slots >= _MAX_RECEIVE_SLOTS
                or self._quarantined_receive_bytes >= self._max_cache_bytes
            ):
                self.failed = True
            _QUARANTINED.append((agent, tensors, registration))
        _record_quarantined_tensors(tensors)

    def _model_digest(self, llm):
        # The immutable revision is deployment-provided, independent of host paths.
        return hashlib.sha256(_encode([_config_digest(llm), self.model_revision])).hexdigest()

    def _discard(self, item):
        self._used -= item.size

    def _collect(self):
        for identity, item in list(self._exports.items()):
            if time.monotonic() - item.created > _TTL_SECONDS:
                self._discard(item)
                del self._exports[identity]

    def _healthy(self, *, unavailable_error=EncoderUnavailableError):
        if self.failed or self._closed or self._closing:
            raise unavailable_error("encoder NIXL transport unavailable; restart the engine")

    def publish(self, result, request: EncoderInput, llm) -> EncodedMediaRef:
        with self._operation():
            if not self.endpoint:
                raise ValueError("encoder producer requires an advertised endpoint")
            handles, mrope = take_encoder_exports(
                result.disaggregated_params, max_tensor_bytes=self._max_tensor_bytes
            )
            pending = [*handles, *(h for h in mrope if h is not None)]
            tensors = []
            reserved = False
            total = 0
            try:
                if not handles or (mrope[0] is None) != (mrope[1] is None):
                    raise ValueError("incomplete encoder output")
                if len(pending) > _MAX_TENSORS:
                    raise ValueError("too many encoder output tensors")
                views = []
                for handle in list(pending):
                    tensor = SharedTensorContainer.from_dict(handle).get_local_view()
                    pending.pop(0)
                    total += tensor.numel() * tensor.element_size()
                    if total > self._max_tensor_bytes:
                        raise ValueError("encoder output exceeds the tensor limit")
                    views.append(tensor)
                with self._lock:
                    self._healthy()
                    self._collect()
                    if self._used + total > self._max_cache_bytes:
                        raise EncoderCapacityError("encoder NIXL cache is full")
                    self._used += total
                    reserved = True
                tensors = [_copy_staging(view, self.device) for view in views]
                if self.device.type == "cuda":
                    torch.cuda.synchronize(self.device)
                views.clear()
                metadata = {
                    "input_digest": _input_digest(request),
                    "model_digest": self._model_digest(llm),
                    "hashes": result.disaggregated_params.multimodal_hashes,
                    "embedding_metadata": [h.get("metadata") for h in handles],
                    "has_mrope": mrope[0] is not None,
                    "tensors": [{"shape": list(t.shape), "dtype": str(t.dtype)} for t in tensors],
                }
                identity = uuid.uuid4().hex
                state = _encode(
                    {
                        "format": BACKEND,
                        "version": 1,
                        "endpoint": self.endpoint,
                        "id": identity,
                        "metadata": metadata,
                    }
                )
                reference = EncodedMediaRef(opaque_state=state)
                with self._lock:
                    self._healthy()
                    self._exports[identity] = _Export(tensors, metadata, time.monotonic(), total)
                return reference
            except Exception:
                if reserved:
                    with self._lock:
                        self._used -= total
                raise
            finally:
                _release(pending)

    def _reference(self, reference):
        value = _decode(reference.opaque_state)
        if value.get("format") != BACKEND:
            raise ValueError("unsupported encoder transfer format")
        identity = value.get("id")
        if (
            type(value.get("version")) is not int
            or value["version"] != 1
            or not isinstance(identity, str)
            or len(identity) != 32
            or any(c not in "0123456789abcdef" for c in identity)
        ):
            raise ValueError("invalid encoder transfer reference")
        endpoint = value.get("endpoint")
        if not isinstance(endpoint, str) or not endpoint or "://" in endpoint or "/" in endpoint:
            raise ValueError("invalid encoder endpoint")
        self._tensor_metadata(value.get("metadata"))
        return value

    def discard(self, reference):
        value = self._reference(reference)
        with self._lock:
            if value["endpoint"] != self.endpoint:
                raise ValueError("encoder handoff belongs to another producer")
            identity = value["id"]
            claimed = identity in self._claims
            item = self._claims.get(identity) if claimed else self._exports.get(identity)
            if item is None:
                return False
            if value.get("metadata") != item.metadata:
                raise ValueError("encoder handoff metadata mismatch")
            if claimed:
                return False
            del self._exports[identity]
            self._discard(item)
            return True

    def _claim(self, reference, destination):
        """Reserve a single-use export before importing any receiver metadata."""
        try:
            value = self._reference(reference)
            peer = _decode(destination)
            with self._lock:
                self._healthy(unavailable_error=EncoderTransferRejected)
                self._collect()
                item = self._exports.get(value["id"])
                if item is None:
                    raise ValueError("encoder handoff expired or was already consumed")
                if value.get("metadata") != item.metadata or value["endpoint"] != self.endpoint:
                    raise ValueError("encoder handoff metadata mismatch")
                descs = peer.get("descs")
                if not isinstance(descs, list) or len(descs) != len(item.tensors):
                    raise ValueError("invalid encoder receive descriptors")
                for desc, tensor in zip(descs, item.tensors):
                    if (
                        not isinstance(desc, list)
                        or len(desc) != 3
                        or any(type(n) is not int for n in desc)
                        or desc[0] <= 0
                        or desc[1] != tensor.numel() * tensor.element_size()
                        or desc[2] < 0
                    ):
                        raise ValueError("encoder receive buffer size mismatch")
                if (
                    peer.get("memory_type") not in ("VRAM", "DRAM")
                    or not isinstance(peer.get("name"), str)
                    or not peer["name"]
                ):
                    raise ValueError("invalid encoder receiver")
                try:
                    agent_desc = base64.b64decode(peer["agent"], validate=True)
                except (KeyError, ValueError, TypeError) as error:
                    raise ValueError("invalid encoder receiver agent") from error
                # Claimed exports stay charged to quota and cannot expire during preflight.
                del self._exports[value["id"]]
                self._claims[value["id"]] = item
            return value["id"], item, peer, agent_desc
        except ValueError as error:
            raise EncoderTransferRejected(str(error)) from error

    def transfer(self, reference, destination):
        """Write once with per-request registrations and completion status."""
        from tensorrt_llm._torch.disaggregation.base.agent import (
            MemoryDescs,
            MemoryType,
            TransferOp,
            TransferRequest,
        )

        with self._operation(unavailable_error=EncoderTransferRejected):
            identity, item, peer, agent_desc = self._claim(reference, destination)
            agent = None
            status = None
            registration = None
            registered = False
            submitted = False
            stage = "local encoder sender setup"
            try:
                name, agent = self._checkout_agent("send")
                registration, source, _ = _descriptors(item.tensors, name)
                agent.register_memory(registration)
                registered = True
                stage = "encoder receiver preflight"
                agent.load_remote_agent(peer["name"], agent_desc)
                target = MemoryDescs(
                    getattr(MemoryType, peer["memory_type"]),
                    [tuple(d) for d in peer["descs"]],
                )
                if not agent.check_remote_descs(peer["name"], target):
                    raise ValueError("encoder receive buffers are not registered")
                transfer = TransferRequest(TransferOp.WRITE, source, target, peer["name"])
                # Submission can post a WRITE and then raise before returning status.
                submitted = True
                status = agent.submit_transfer_requests(transfer)
                if not status.wait(_TIMEOUT_SECONDS * 1000):
                    raise RuntimeError("encoder NIXL write did not complete")
                status = None
                agent.invalidate_remote_agent(peer["name"])
                agent.deregister_memory(registration)
                registered = False
                with self._lock:
                    if self._agent_pool_has_room():
                        self._claims.pop(identity)
                        self._discard(item)
                        self._idle_agents.append((name, agent))
                        return
                agent.shutdown()
                with self._lock:
                    self._claims.pop(identity)
                    self._discard(item)
            except Exception as error:
                if submitted:
                    self._quarantine(agent, item, status)
                    raise
                try:
                    if agent is not None:
                        if registered and registration is not None:
                            agent.deregister_memory(registration)
                        # Retire all imported peer names, including a partial failed import.
                        agent.shutdown()
                except Exception:
                    self._quarantine(agent, item)
                    raise
                with self._lock:
                    self._claims.pop(identity)
                    self._discard(item)
                raise EncoderTransferRejected(f"{stage} failed before WRITE: {error}") from error
            finally:
                with self._lock:
                    self._claims.pop(identity, None)

    def _tensor_metadata(self, metadata):
        count = _validate_handoff_metadata(metadata)
        specs = metadata.get("tensors")
        if not isinstance(specs, list) or not 0 < len(specs) <= _MAX_TENSORS:
            raise ValueError("invalid encoder tensor count")
        if type(metadata.get("has_mrope")) is not bool or len(specs) != count + (
            2 if metadata["has_mrope"] else 0
        ):
            raise ValueError("invalid encoder embedding layout")
        shapes = []
        total = 0
        for spec in specs:
            if not isinstance(spec, dict):
                raise ValueError("invalid encoder tensor specification")
            dtype_name = spec.get("dtype")
            shape = spec.get("shape")
            dtype = _DTYPES.get(dtype_name) if isinstance(dtype_name, str) else None
            if (
                dtype is None
                or not isinstance(shape, list)
                or not 0 < len(shape) <= 8
                or any(type(n) is not int or n <= 0 for n in shape)
            ):
                raise ValueError("invalid encoder tensor shape or dtype")
            total += math.prod(shape) * dtype.itemsize
            shapes.append((shape, dtype))
        if total > self._max_tensor_bytes:
            raise ValueError("encoder receive exceeds the memory limit")
        return shapes, total

    def _receive(self, reference, value):
        shapes, total = self._tensor_metadata(value.get("metadata"))
        with self._lock:
            self._healthy()
            if self._used + total > self._max_cache_bytes:
                raise EncoderCapacityError("encoder receive cache is full")
            if self._receive_slots >= _MAX_RECEIVE_SLOTS:
                raise EncoderCapacityError(
                    "encoder receive slots exhausted; restart if transfers are quarantined"
                )
            self._used += total
            self._receive_slots += 1
        tensors = []
        agent = None
        registration = None
        registered = False
        attempted = False
        uncertain = False
        completed = False
        try:
            tensors = [_empty_staging(shape, dtype, self.device) for shape, dtype in shapes]
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            # NIXL metadata includes all registrations; isolate overlapping receives.
            name, agent = self._checkout_agent("receive")
            registration, _, descs = _descriptors(tensors, name)
            agent.register_memory(registration)
            registered = True
            destination = _encode(
                {
                    "name": name,
                    "agent": base64.b64encode(agent.get_local_agent_desc()).decode(),
                    "memory_type": "VRAM" if self.device.type == "cuda" else "DRAM",
                    "descs": descs,
                }
            )
            if self._request_transfer is None:
                raise EncoderUnavailableError("native encoder transfer transport is not configured")
            attempted = True
            self._request_transfer(value["endpoint"], reference, destination, _TIMEOUT_SECONDS + 10)
            completed = True
        except Exception as error:
            rejected = isinstance(error, EncoderTransferRejected)
            uncertain = attempted and not rejected
            raise
        finally:
            if uncertain:
                self._quarantine_receive(total, agent, tensors, registration)
            else:
                try:
                    if registered:
                        agent.deregister_memory(registration)
                    if agent is not None:
                        if completed:
                            self._recycle_agent(name, agent)
                        else:
                            agent.shutdown()
                except Exception:
                    self._quarantine_receive(total, agent, tensors, registration)
                    raise
                else:
                    with self._lock:
                        self._used -= total
                        self._receive_slots -= 1
        return tensors

    def prepare(
        self,
        reference,
        request,
        llm,
        sampling,
        disaggregated_params: DisaggregatedParams | None = None,
    ):
        params = _encoder_input_params(disaggregated_params)
        value = self._reference(reference)
        metadata = value["metadata"]
        if metadata.get("input_digest") != _input_digest(request):
            raise ValueError("encoder handoff does not match the request inputs")
        if metadata.get("model_digest") != self._model_digest(llm):
            raise ValueError("encoder handoff belongs to another model revision or configuration")
        embedding_metadata = metadata.get("embedding_metadata")
        count = len(embedding_metadata)
        # Reject lossy decoding before consuming the single-use handoff.
        prompt = request.prompt_text(llm.tokenizer)
        with self._operation():
            tensors = self._receive(reference, value)
        exports = []
        try:
            for tensor in tensors:
                # CUDA IPC exports require storage owned by PyTorch's allocator.
                exported = tensor.clone() if tensor.is_cuda else tensor
                exports.append(SharedTensorContainer.from_tensor(exported).dump_to_dict())
            for handle, layout in zip(exports[:count], embedding_metadata):
                if layout is not None:
                    handle["metadata"] = layout
            positions = {}
            if metadata.get("has_mrope"):
                positions = {
                    "mrope_position_ids_handle": exports[-2],
                    "mrope_position_deltas_handle": exports[-1],
                }
            params = _encoder_output_params(params, exports[:count], metadata["hashes"], positions)
            exports.clear()  # llm.preprocess owns the worker exports on entry.
            inputs = llm.preprocess({"prompt": prompt}, sampling, params)
            if params.request_type == "context_only":
                _capture_encoder_decode_state(
                    llm,
                    inputs,
                    {
                        "mrope_position_ids": tensors[-2],
                        "mrope_position_deltas": tensors[-1],
                    }
                    if metadata.get("has_mrope")
                    else {},
                )
            return inputs, params
        finally:
            _release(exports)

    def close(self):
        with self._lock:
            if self._closing:
                self._lock.wait_for(lambda: self._closed)
            if self._closed:
                if self._close_error is not None:
                    raise RuntimeError("encoder NIXL shutdown failed") from self._close_error
                return
            self._closing = True
        try:
            with self._lock:
                if not self._lock.wait_for(lambda: not self._active, _TIMEOUT_SECONDS + 10):
                    self.failed = True
                    raise RuntimeError("encoder NIXL operations did not drain during shutdown")
            # No active request can borrow or return agents after this drain.
            for _, agent in self._idle_agents:
                agent.shutdown()
            self._idle_agents.clear()
            with self._lock:
                if self.failed:
                    return
                for item in self._exports.values():
                    self._discard(item)
                self._exports.clear()
        except Exception as error:
            with self._lock:
                self.failed = True
                self._close_error = error
            raise
        finally:
            with self._lock:
                if self.failed:
                    _QUARANTINED.append(self)
                self._closed = True
                self._lock.notify_all()

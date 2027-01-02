# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Handwritten typed gRPC stubs and servicers for ``trtllm.engine.v1``.

Provides drop-in ``*Stub``, ``*Servicer``, and ``add_*Servicer_to_server`` symbols for
``SessionService``, ``ControlService``, and ``BlobService`` without committing generated
``*_pb2_grpc.py`` files or requiring ``grpcio-tools`` at build time. Works identically with both
synchronous ``grpc.Channel`` / ``grpc.Server`` and asynchronous ``grpc.aio.Channel`` /
``grpc.aio.Server``.
"""

from __future__ import annotations

import dataclasses
from collections.abc import AsyncIterable, AsyncIterator, Callable, Iterable, Iterator, Sequence
from typing import Literal, NoReturn

import grpc
from google.protobuf.message import Message as ProtoMessage

from . import bindings as pb

RpcCardinality = Literal["unary_unary", "unary_stream", "stream_unary", "stream_stream"]

SESSION_SERVICE_NAME = "trtllm.engine.v1.SessionService"
CONTROL_SERVICE_NAME = "trtllm.engine.v1.ControlService"
BLOB_SERVICE_NAME = "trtllm.engine.v1.BlobService"


@dataclasses.dataclass(frozen=True, slots=True)
class RpcMethodSpec:
    """Declarative specification for one ``trtllm.engine.v1`` gRPC method."""

    service_name: str
    method_name: str
    cardinality: RpcCardinality
    request_type: type[ProtoMessage]
    response_type: type[ProtoMessage]

    @property
    def full_path(self) -> str:
        """Full gRPC HTTP/2 path ``/<package>.<Service>/<Method>``."""
        return f"/{self.service_name}/{self.method_name}"


def _build_service_methods(
    service_name: str,
    entries: Sequence[tuple[str, RpcCardinality, type[ProtoMessage], type[ProtoMessage]]],
) -> dict[str, RpcMethodSpec]:
    return {
        method_name: RpcMethodSpec(
            service_name=service_name,
            method_name=method_name,
            cardinality=cardinality,
            request_type=request_type,
            response_type=response_type,
        )
        for method_name, cardinality, request_type, response_type in entries
    }


SESSION_SERVICE_METHODS: dict[str, RpcMethodSpec] = _build_service_methods(
    SESSION_SERVICE_NAME,
    (
        (
            "Stream",
            "stream_stream",
            pb.session_pb2.ClientMessage,
            pb.session_pb2.ServerMessage,
        ),
    ),
)

CONTROL_SERVICE_METHODS: dict[str, RpcMethodSpec] = _build_service_methods(
    CONTROL_SERVICE_NAME,
    (
        ("GetInfo", "unary_unary", pb.control_pb2.GetInfoRequest, pb.control_pb2.GetInfoResponse),
        ("Health", "unary_unary", pb.control_pb2.HealthRequest, pb.control_pb2.HealthResponse),
        ("GetLoad", "unary_unary", pb.control_pb2.GetLoadRequest, pb.control_pb2.LoadInfo),
        (
            "GetRuntimeMetadata",
            "unary_unary",
            pb.control_pb2.GetRuntimeMetadataRequest,
            pb.control_pb2.GetRuntimeMetadataResponse,
        ),
        (
            "GetKvCapacity",
            "unary_unary",
            pb.control_pb2.GetKvCapacityRequest,
            pb.control_pb2.KvCapacityResponse,
        ),
        (
            "GetIterationStats",
            "unary_unary",
            pb.control_pb2.GetIterationStatsRequest,
            pb.control_pb2.GetIterationStatsResponse,
        ),
        (
            "SubscribeKvEvents",
            "unary_stream",
            pb.control_pb2.SubscribeKvEventsRequest,
            pb.stats_pb2.KvEventBatch,
        ),
        (
            "GetKvEvents",
            "unary_unary",
            pb.control_pb2.GetKvEventsRequest,
            pb.stats_pb2.KvEventBatch,
        ),
        (
            "ReleaseHandoffs",
            "unary_unary",
            pb.control_pb2.ReleaseHandoffsRequest,
            pb.control_pb2.ReleaseHandoffsResponse,
        ),
        (
            "GetTransceiverState",
            "unary_unary",
            pb.control_pb2.GetTransceiverStateRequest,
            pb.control_pb2.GetTransceiverStateResponse,
        ),
        (
            "LoraLoad",
            "unary_unary",
            pb.control_pb2.LoraLoadRequest,
            pb.control_pb2.LoraLoadResponse,
        ),
        (
            "LoraUnload",
            "unary_unary",
            pb.control_pb2.LoraUnloadRequest,
            pb.control_pb2.LoraUnloadResponse,
        ),
        (
            "LoraList",
            "unary_unary",
            pb.control_pb2.LoraListRequest,
            pb.control_pb2.LoraListResponse,
        ),
        ("Admin", "unary_unary", pb.control_pb2.AdminRequest, pb.control_pb2.AdminResponse),
    ),
)

BLOB_SERVICE_METHODS: dict[str, RpcMethodSpec] = _build_service_methods(
    BLOB_SERVICE_NAME,
    (
        ("FetchBlob", "unary_stream", pb.control_pb2.FetchBlobRequest, pb.control_pb2.BlobChunk),
        (
            "UploadBlob",
            "stream_unary",
            pb.control_pb2.UploadBlobRequest,
            pb.control_pb2.UploadBlobResponse,
        ),
        (
            "ReleaseBlobs",
            "unary_unary",
            pb.control_pb2.ReleaseBlobsRequest,
            pb.control_pb2.ReleaseBlobsResponse,
        ),
    ),
)

SERVICE_METHODS: dict[str, dict[str, RpcMethodSpec]] = {
    SESSION_SERVICE_NAME: SESSION_SERVICE_METHODS,
    CONTROL_SERVICE_NAME: CONTROL_SERVICE_METHODS,
    BLOB_SERVICE_NAME: BLOB_SERVICE_METHODS,
}

_HANDLER_FACTORIES: dict[RpcCardinality, Callable[..., grpc.RpcMethodHandler]] = {
    "unary_unary": grpc.unary_unary_rpc_method_handler,
    "unary_stream": grpc.unary_stream_rpc_method_handler,
    "stream_unary": grpc.stream_unary_rpc_method_handler,
    "stream_stream": grpc.stream_stream_rpc_method_handler,
}


def _unimplemented(context: grpc.ServicerContext | grpc.aio.ServicerContext) -> NoReturn:
    context.set_code(grpc.StatusCode.UNIMPLEMENTED)
    context.set_details("Method not implemented!")
    raise NotImplementedError("Method not implemented!")


def _identity_bytes(payload: bytes) -> bytes:
    return payload


def _serialize_proto_or_bytes(
    msg: ProtoMessage | bytes | bytearray | memoryview,
    serializer: Callable[[ProtoMessage], bytes],
) -> bytes:
    if isinstance(msg, bytes):
        return msg
    if isinstance(msg, (bytearray, memoryview)):
        return bytes(msg)
    return serializer(msg)


def _make_stub_callable(
    channel: grpc.Channel | grpc.aio.Channel,
    spec: RpcMethodSpec,
    *,
    response_deserializer: Callable[[bytes], object] | None = None,
) -> object:
    factory = getattr(channel, spec.cardinality)
    deserializer = (
        response_deserializer
        if response_deserializer is not None
        else spec.response_type.FromString
    )
    try:
        return factory(
            spec.full_path,
            request_serializer=spec.request_type.SerializeToString,
            response_deserializer=deserializer,
            _registered_method=True,
        )
    except TypeError:
        return factory(
            spec.full_path,
            request_serializer=spec.request_type.SerializeToString,
            response_deserializer=deserializer,
        )


def _register_servicer(
    service_name: str,
    methods: dict[str, RpcMethodSpec],
    servicer: object,
    server: grpc.Server | grpc.aio.Server,
    *,
    method_overrides: dict[str, tuple[Callable[..., object], Callable[[object], bytes]]]
    | None = None,
) -> None:
    rpc_method_handlers: dict[str, grpc.RpcMethodHandler] = {}
    for name, spec in methods.items():
        if method_overrides is not None and name in method_overrides:
            handler_fn, resp_serializer = method_overrides[name]
        else:
            handler_fn = getattr(servicer, name)
            resp_serializer = spec.response_type.SerializeToString
        rpc_method_handlers[name] = _HANDLER_FACTORIES[spec.cardinality](
            handler_fn,
            request_deserializer=spec.request_type.FromString,
            response_serializer=resp_serializer,
        )
    generic_handler = grpc.method_handlers_generic_handler(service_name, rpc_method_handlers)
    server.add_generic_rpc_handlers((generic_handler,))
    add_registered = getattr(server, "add_registered_method_handlers", None)
    if callable(add_registered):
        add_registered(service_name, rpc_method_handlers)


class SessionServiceStub:
    """Client stub for ``trtllm.engine.v1.SessionService`` (sync or aio channel)."""

    def __init__(
        self,
        channel: grpc.Channel | grpc.aio.Channel,
        *,
        raw_stream_responses: bool = False,
    ) -> None:
        self.Stream = _make_stub_callable(
            channel,
            SESSION_SERVICE_METHODS["Stream"],
            response_deserializer=_identity_bytes if raw_stream_responses else None,
        )


class SessionServiceServicer:
    """Base servicer for ``trtllm.engine.v1.SessionService``."""

    def Stream(
        self,
        request_iterator: Iterable[ProtoMessage] | AsyncIterable[ProtoMessage],
        context: grpc.ServicerContext | grpc.aio.ServicerContext,
    ) -> Iterator[ProtoMessage] | AsyncIterator[ProtoMessage]:
        _unimplemented(context)


def _serialize_server_message_or_raw(
    msg: ProtoMessage | bytes | bytearray | memoryview,
) -> bytes:
    return _serialize_proto_or_bytes(msg, pb.session_pb2.ServerMessage.SerializeToString)


def _find_attr_owner_index(servicer: object, attr_name: str) -> int | None:
    """Return ``-1`` if ``attr_name`` is set directly on ``servicer``, else its MRO owner index."""
    try:
        inst_dict = vars(servicer)
    except TypeError:
        inst_dict = None
    if inst_dict is not None and attr_name in inst_dict:
        return -1
    for idx, cls in enumerate(type(servicer).__mro__):
        if attr_name in cls.__dict__:
            return idx
    return None


def add_SessionServiceServicer_to_server(
    servicer: SessionServiceServicer,
    server: grpc.Server | grpc.aio.Server,
) -> None:
    """Register a ``SessionServiceServicer`` on a sync or aio gRPC server.

    If ``servicer`` provides a callable ``_stream_raw_for_grpc`` attribute that is not shadowed
    by a more-derived ``Stream`` override on a subclass or instance, gRPC registration binds
    that fast path with a pass-through raw-bytes serializer so pre-serialized ``ServerMessage``
    wire bytes bypass an extra protobuf deserialize/re-serialize round-trip. Standard servicers
    without ``_stream_raw_for_grpc`` (or subclasses that override ``Stream`` without overriding
    ``_stream_raw_for_grpc``) keep the exact ``ServerMessage.SerializeToString`` serializer.
    """
    stream_raw = getattr(servicer, "_stream_raw_for_grpc", None)
    raw_owner = _find_attr_owner_index(servicer, "_stream_raw_for_grpc")
    stream_owner = _find_attr_owner_index(servicer, "Stream")
    use_raw = callable(stream_raw) and (
        raw_owner is not None and (stream_owner is None or raw_owner <= stream_owner)
    )
    if use_raw:
        _register_servicer(
            SESSION_SERVICE_NAME,
            SESSION_SERVICE_METHODS,
            servicer,
            server,
            method_overrides={"Stream": (stream_raw, _serialize_server_message_or_raw)},
        )
        return
    _register_servicer(SESSION_SERVICE_NAME, SESSION_SERVICE_METHODS, servicer, server)


class ControlServiceStub:
    """Client stub for ``trtllm.engine.v1.ControlService`` (sync or aio channel)."""

    def __init__(self, channel: grpc.Channel | grpc.aio.Channel) -> None:
        self.GetInfo = _make_stub_callable(channel, CONTROL_SERVICE_METHODS["GetInfo"])
        self.Health = _make_stub_callable(channel, CONTROL_SERVICE_METHODS["Health"])
        self.GetLoad = _make_stub_callable(channel, CONTROL_SERVICE_METHODS["GetLoad"])
        self.GetRuntimeMetadata = _make_stub_callable(
            channel, CONTROL_SERVICE_METHODS["GetRuntimeMetadata"]
        )
        self.GetKvCapacity = _make_stub_callable(channel, CONTROL_SERVICE_METHODS["GetKvCapacity"])
        self.GetIterationStats = _make_stub_callable(
            channel, CONTROL_SERVICE_METHODS["GetIterationStats"]
        )
        self.SubscribeKvEvents = _make_stub_callable(
            channel, CONTROL_SERVICE_METHODS["SubscribeKvEvents"]
        )
        self.GetKvEvents = _make_stub_callable(channel, CONTROL_SERVICE_METHODS["GetKvEvents"])
        self.ReleaseHandoffs = _make_stub_callable(
            channel, CONTROL_SERVICE_METHODS["ReleaseHandoffs"]
        )
        self.GetTransceiverState = _make_stub_callable(
            channel, CONTROL_SERVICE_METHODS["GetTransceiverState"]
        )
        self.LoraLoad = _make_stub_callable(channel, CONTROL_SERVICE_METHODS["LoraLoad"])
        self.LoraUnload = _make_stub_callable(channel, CONTROL_SERVICE_METHODS["LoraUnload"])
        self.LoraList = _make_stub_callable(channel, CONTROL_SERVICE_METHODS["LoraList"])
        self.Admin = _make_stub_callable(channel, CONTROL_SERVICE_METHODS["Admin"])


class ControlServiceServicer:
    """Base servicer for ``trtllm.engine.v1.ControlService``."""

    def GetInfo(
        self,
        request: ProtoMessage,
        context: grpc.ServicerContext | grpc.aio.ServicerContext,
    ) -> ProtoMessage:
        _unimplemented(context)

    def Health(
        self,
        request: ProtoMessage,
        context: grpc.ServicerContext | grpc.aio.ServicerContext,
    ) -> ProtoMessage:
        _unimplemented(context)

    def GetLoad(
        self,
        request: ProtoMessage,
        context: grpc.ServicerContext | grpc.aio.ServicerContext,
    ) -> ProtoMessage:
        _unimplemented(context)

    def GetRuntimeMetadata(
        self,
        request: ProtoMessage,
        context: grpc.ServicerContext | grpc.aio.ServicerContext,
    ) -> ProtoMessage:
        _unimplemented(context)

    def GetKvCapacity(
        self,
        request: ProtoMessage,
        context: grpc.ServicerContext | grpc.aio.ServicerContext,
    ) -> ProtoMessage:
        _unimplemented(context)

    def GetIterationStats(
        self,
        request: ProtoMessage,
        context: grpc.ServicerContext | grpc.aio.ServicerContext,
    ) -> ProtoMessage:
        _unimplemented(context)

    def SubscribeKvEvents(
        self,
        request: ProtoMessage,
        context: grpc.ServicerContext | grpc.aio.ServicerContext,
    ) -> Iterator[ProtoMessage] | AsyncIterator[ProtoMessage]:
        _unimplemented(context)

    def GetKvEvents(
        self,
        request: ProtoMessage,
        context: grpc.ServicerContext | grpc.aio.ServicerContext,
    ) -> ProtoMessage:
        _unimplemented(context)

    def ReleaseHandoffs(
        self,
        request: ProtoMessage,
        context: grpc.ServicerContext | grpc.aio.ServicerContext,
    ) -> ProtoMessage:
        _unimplemented(context)

    def GetTransceiverState(
        self,
        request: ProtoMessage,
        context: grpc.ServicerContext | grpc.aio.ServicerContext,
    ) -> ProtoMessage:
        _unimplemented(context)

    def LoraLoad(
        self,
        request: ProtoMessage,
        context: grpc.ServicerContext | grpc.aio.ServicerContext,
    ) -> ProtoMessage:
        _unimplemented(context)

    def LoraUnload(
        self,
        request: ProtoMessage,
        context: grpc.ServicerContext | grpc.aio.ServicerContext,
    ) -> ProtoMessage:
        _unimplemented(context)

    def LoraList(
        self,
        request: ProtoMessage,
        context: grpc.ServicerContext | grpc.aio.ServicerContext,
    ) -> ProtoMessage:
        _unimplemented(context)

    def Admin(
        self,
        request: ProtoMessage,
        context: grpc.ServicerContext | grpc.aio.ServicerContext,
    ) -> ProtoMessage:
        _unimplemented(context)


def add_ControlServiceServicer_to_server(
    servicer: ControlServiceServicer,
    server: grpc.Server | grpc.aio.Server,
) -> None:
    """Register a ``ControlServiceServicer`` on a sync or aio gRPC server."""
    _register_servicer(CONTROL_SERVICE_NAME, CONTROL_SERVICE_METHODS, servicer, server)


class BlobServiceStub:
    """Client stub for ``trtllm.engine.v1.BlobService`` (sync or aio channel)."""

    def __init__(self, channel: grpc.Channel | grpc.aio.Channel) -> None:
        self.FetchBlob = _make_stub_callable(channel, BLOB_SERVICE_METHODS["FetchBlob"])
        self.UploadBlob = _make_stub_callable(channel, BLOB_SERVICE_METHODS["UploadBlob"])
        self.ReleaseBlobs = _make_stub_callable(channel, BLOB_SERVICE_METHODS["ReleaseBlobs"])


class BlobServiceServicer:
    """Base servicer for ``trtllm.engine.v1.BlobService``."""

    def FetchBlob(
        self,
        request: ProtoMessage,
        context: grpc.ServicerContext | grpc.aio.ServicerContext,
    ) -> Iterator[ProtoMessage] | AsyncIterator[ProtoMessage]:
        _unimplemented(context)

    def UploadBlob(
        self,
        request_iterator: Iterable[ProtoMessage] | AsyncIterable[ProtoMessage],
        context: grpc.ServicerContext | grpc.aio.ServicerContext,
    ) -> ProtoMessage:
        _unimplemented(context)

    def ReleaseBlobs(
        self,
        request: ProtoMessage,
        context: grpc.ServicerContext | grpc.aio.ServicerContext,
    ) -> ProtoMessage:
        _unimplemented(context)


def add_BlobServiceServicer_to_server(
    servicer: BlobServiceServicer,
    server: grpc.Server | grpc.aio.Server,
) -> None:
    """Register a ``BlobServiceServicer`` on a sync or aio gRPC server."""
    _register_servicer(BLOB_SERVICE_NAME, BLOB_SERVICE_METHODS, servicer, server)


__all__ = [
    "BLOB_SERVICE_METHODS",
    "BLOB_SERVICE_NAME",
    "BlobServiceServicer",
    "BlobServiceStub",
    "CONTROL_SERVICE_METHODS",
    "CONTROL_SERVICE_NAME",
    "ControlServiceServicer",
    "ControlServiceStub",
    "RpcCardinality",
    "RpcMethodSpec",
    "SERVICE_METHODS",
    "SESSION_SERVICE_METHODS",
    "SESSION_SERVICE_NAME",
    "SessionServiceServicer",
    "SessionServiceStub",
    "add_BlobServiceServicer_to_server",
    "add_ControlServiceServicer_to_server",
    "add_SessionServiceServicer_to_server",
]

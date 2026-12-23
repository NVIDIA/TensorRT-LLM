# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native multimodal encoder outputs, identities, and local output storage."""

import fcntl
import hashlib
import json
import math
import os
import re
import threading
import time
import uuid
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from safetensors import safe_open
from safetensors.torch import save_file

from tensorrt_llm._torch.shared_tensor import SharedTensorContainer
from tensorrt_llm._torch.shared_tensor.shared_tensor import str_to_torch_dtype
from tensorrt_llm.disaggregated_params import DisaggregatedParams
from tensorrt_llm.inputs.encoded_media import ENCODER_IDENTITY_KEY, check_encoder_identity
from tensorrt_llm.inputs.model_config import resolve_top_level_model_type
from tensorrt_llm.inputs.multimodal import _validate_media_io_kwargs
from tensorrt_llm.logger import logger


@dataclass(frozen=True)
class EncodedMediaRef:
    """Framework-owned transferable output reference, independent of serving RPCs."""

    opaque_state: bytes


@dataclass(frozen=True)
class EncoderMedia:
    """Ordered original-media identity used to bind a prepared native output."""

    modality: str
    source_type: str
    source: str | bytes
    mime_type: str = ""
    uuid: str = ""


@dataclass(frozen=True)
class EncoderInput:
    """Native input context for encoder output publication and consumption."""

    prompt: str | None
    token_ids: tuple[int, ...] | None
    media: tuple[EncoderMedia, ...]

    def __post_init__(self) -> None:
        if (self.prompt is None) == (self.token_ids is None):
            raise ValueError("native encoder preparation requires prompt or token IDs")
        if not self.media:
            raise ValueError("native encoder preparation requires media")

    def prompt_text(self, tokenizer: Any) -> str:
        """Decode the prompt losslessly before preparing external embeddings."""
        if self.prompt is not None:
            return self.prompt
        ids = list(self.token_ids)
        prompt = tokenizer.decode(ids, skip_special_tokens=False)
        if tokenizer.encode(prompt, add_special_tokens=False) != ids:
            raise ValueError("encoder handoff requires lossless prompt token decoding")
        return prompt


class EncoderTransferRejected(ValueError):
    """Reject a transfer before WRITE; receiver buffers can be released."""


class EncoderCapacityError(RuntimeError):
    """Encoder output storage or receive capacity is temporarily exhausted."""


class EncoderUnavailableError(RuntimeError):
    """Encoder transport cannot accept work in its current health/lifecycle state."""


def _input_digest(inputs: EncoderInput) -> str:
    digest = hashlib.sha256()

    def field(value: bytes) -> None:
        digest.update(len(value).to_bytes(8, "big"))
        digest.update(value)

    field(b"prompt" if inputs.prompt is not None else b"token_ids")
    field(
        inputs.prompt.encode()
        if inputs.prompt is not None
        else json.dumps(inputs.token_ids).encode()
    )
    digest.update(len(inputs.media).to_bytes(8, "big"))
    for item in inputs.media:
        field(item.modality.encode())
        field(item.source_type.encode())
        field(item.source if isinstance(item.source, bytes) else item.source.encode())
        field(item.mime_type.encode())
        field(item.uuid.encode())
    return digest.hexdigest()


def _config_digest(llm: Any) -> str:
    processor = llm.input_processor
    config = processor.config.to_dict()
    config.pop("_name_or_path", None)
    image_processor = getattr(processor.processor, "image_processor", None)
    media_io_kwargs = processor.get_preferred_media_io_kwargs()
    _validate_media_io_kwargs(media_io_kwargs)
    identity = {
        "model": config,
        "processor_class": f"{type(processor).__module__}.{type(processor).__qualname__}",
        "media_io": media_io_kwargs,
        "image_processor": image_processor.to_dict() if image_processor is not None else None,
    }
    return hashlib.sha256(json.dumps(identity, sort_keys=True, default=str).encode()).hexdigest()


BACKEND = "trtllm-shared-safetensors-v1"
_MAX_TENSOR_BYTES = 1024 * 1024 * 1024
_MAX_CACHE_BYTES = 4 * 1024 * 1024 * 1024
_CACHE_FILE = re.compile(r"(?:[0-9a-f]{32}\.(?:safetensors|tmp)|[0-9a-f]{32}-[0-9a-f]{32}\.tmp)\Z")
_MAX_METADATA_BYTES = 64 * 1024
_TTL_SECONDS = 300
_EXPORT_LOCK = threading.Lock()


def _model_digest(llm: Any) -> str:
    checkpoint = getattr(llm, "_hf_model_dir", None)
    identity = [_config_digest(llm), str(Path(checkpoint).resolve()) if checkpoint else None]
    return hashlib.sha256(json.dumps(identity).encode()).hexdigest()


def _check_handoff_identity(
    processor: object, embedding_metadata: Sequence[dict[str, object] | None]
) -> None:
    """Reject rows from another vision encoder before the single-use handoff is consumed."""
    for index, item in enumerate(embedding_metadata):
        if isinstance(item, dict) and ENCODER_IDENTITY_KEY in item:
            check_encoder_identity(
                item[ENCODER_IDENTITY_KEY],
                lambda: getattr(processor, "encoder_identity", None),
                f"multimodal embedding {index}",
            )


def release_encoder_exports(handles: list[dict]) -> bool:
    """Release exported encoder tensors that no consumer will open.

    Logs each failure and goes on. Returns whether every release succeeded.
    """
    succeeded = True
    for handle in handles:
        try:
            SharedTensorContainer.release_dict(handle)
        except Exception as error:
            succeeded = False
            logger.error(f"Failed to release abandoned encoder export: {error}")
    return succeeded


def _encoder_byte_limits(
    max_tensor_bytes: int | None, max_cache_bytes: int | None
) -> tuple[int, int]:
    values = []
    for value, name, default in (
        (max_tensor_bytes, "TRTLLM_ENCODER_MAX_TENSOR_BYTES", _MAX_TENSOR_BYTES),
        (max_cache_bytes, "TRTLLM_ENCODER_MAX_CACHE_BYTES", _MAX_CACHE_BYTES),
    ):
        if value is None:
            raw = os.getenv(name)
            try:
                value = int(raw) if raw is not None else default
            except ValueError as error:
                raise ValueError(f"{name} must be a positive integer") from error
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
        values.append(value)
    if values[0] > values[1]:
        raise ValueError("encoder tensor limit must not exceed the cache limit")
    return values[0], values[1]


def take_encoder_exports(
    params: Any, *, max_tensor_bytes: int | None = None
) -> tuple[list[dict], list[dict | None]]:
    with _EXPORT_LOCK:
        embeddings = params.multimodal_embedding_handles or []
        mrope = [params.mrope_position_ids_handle, params.mrope_position_deltas_handle]
        if max_tensor_bytes is not None:
            total = 0
            for handle in [*embeddings, *(h for h in mrope if h is not None)]:
                shape = handle.get("tensor_size")
                if not isinstance(shape, (list, tuple)) or any(
                    type(n) is not int or n <= 0 for n in shape
                ):
                    raise ValueError("invalid native encoder tensor shape")
                total += (
                    math.prod(shape)
                    * str_to_torch_dtype(handle.get("dtype", handle.get("storage_dtype"))).itemsize
                )
                if total > max_tensor_bytes:
                    raise EncoderCapacityError("encoder output exceeds the tensor limit")
        params.multimodal_embedding_handles = None
        params.mrope_position_ids_handle = params.mrope_position_deltas_handle = None
    return embeddings, mrope


def _result_disaggregated_params(result: Any) -> Iterator[DisaggregatedParams]:
    params = getattr(result, "disaggregated_params", None)
    if params is not None:
        yield params
    outputs = getattr(result, "outputs", None)
    if outputs:
        output_params = getattr(outputs[0], "disaggregated_params", None)
        if output_params is not None and output_params is not params:
            yield output_params


def release_encoder_result(result: Any) -> bool:
    pending = {}
    for params in _result_disaggregated_params(result):
        embeddings, mrope = take_encoder_exports(params)
        for handle in [*embeddings, *(handle for handle in mrope if handle is not None)]:
            pending.setdefault(json.dumps(handle, sort_keys=True), handle)
    return release_encoder_exports(list(pending.values()))


class PrefillResultExports:
    """Reclaim native mRoPE exports omitted from portable prefill responses."""

    def __init__(
        self,
        params: DisaggregatedParams,
        multimodal_params: Any = None,
    ) -> None:
        # Request handles were consumed by the language worker, not abandoned.
        input_handles: list[Any] = [
            params.mrope_position_ids_handle,
            params.mrope_position_deltas_handle,
        ]
        mm_data = getattr(multimodal_params, "multimodal_data", None)
        mrope_config = mm_data.get("mrope_config") if isinstance(mm_data, dict) else None
        if isinstance(mrope_config, dict):
            for key in ("mrope_position_ids", "mrope_position_deltas"):
                value = mrope_config.get(key)
                if isinstance(value, dict):
                    input_handles.append(value)
        self._seen = {
            json.dumps(handle, sort_keys=True) for handle in input_handles if handle is not None
        }

    @staticmethod
    def has_exports(result: Any) -> bool:
        return any(
            params.mrope_position_ids_handle is not None
            or params.mrope_position_deltas_handle is not None
            for params in _result_disaggregated_params(result)
        )

    def release(self, result: Any) -> bool:
        pending = []
        with _EXPORT_LOCK:
            for params in _result_disaggregated_params(result):
                for handle in (
                    params.mrope_position_ids_handle,
                    params.mrope_position_deltas_handle,
                ):
                    if handle is None:
                        continue
                    key = json.dumps(handle, sort_keys=True)
                    if key not in self._seen:
                        self._seen.add(key)
                        pending.append(handle)
        return release_encoder_exports(pending)


def _encoder_input_params(params: DisaggregatedParams | None) -> DisaggregatedParams:
    if params is None:
        return DisaggregatedParams(request_type="context_and_generation")
    if params.request_type not in ("context_only", "context_and_generation"):
        raise ValueError("encoder handoffs require a prefill or aggregated request")
    return params


def _encoder_output_params(
    params: DisaggregatedParams,
    handles: list[dict],
    hashes: list[list[int]] | None,
    mrope: dict[str, dict],
) -> DisaggregatedParams:
    """Apply native hash validation and the missing-hash fallback to a handoff."""
    try:
        return replace(
            params,
            multimodal_embedding_handles=handles,
            multimodal_hashes=hashes,
            mrope_position_ids_handle=mrope.get("mrope_position_ids_handle"),
            mrope_position_deltas_handle=mrope.get("mrope_position_deltas_handle"),
        )
    except (AssertionError, TypeError) as error:
        raise ValueError(f"invalid encoder handoff parameters: {error}") from error


def _validate_handoff_metadata(metadata: Any) -> int:
    """Validate portable item layout and native hashes before taking ownership."""
    if not isinstance(metadata, dict):
        raise ValueError("invalid encoder handoff metadata")
    layouts = metadata.get("embedding_metadata")
    if (
        not isinstance(layouts, list)
        or not layouts
        or any(layout is not None and not isinstance(layout, dict) for layout in layouts)
    ):
        raise ValueError("invalid encoder embedding layout")
    if "hashes" not in metadata:
        raise ValueError("missing encoder handoff hashes")
    # Reuse the native hash contract, retaining None's missing-hash fallback.
    if metadata["hashes"] is not None:
        _encoder_output_params(DisaggregatedParams(), [{}] * len(layouts), metadata["hashes"], {})
    return len(layouts)


def _capture_encoder_decode_state(llm: Any, inputs: Any, mrope: dict) -> None:
    capture = getattr(llm.input_processor, "_capture_prepared_decode", None)
    if not callable(capture) or not mrope:
        return
    try:
        # Native embedding preparation bypasses the processor's __call__ wrapper.
        capture((inputs.prompt_token_ids, {"multimodal_data": {"mrope_config": mrope}}))
    except Exception:
        params = getattr(inputs, "multimodal_params", None)
        if params is not None:
            params.release_handles()
        raise


class EncoderCache:
    """Shared-file outputs isolated beneath a private parent directory.

    Native byte budgets default to 1 GiB per output and 4 GiB retained. Override
    through max_tensor_bytes/max_cache_bytes or TRTLLM_ENCODER_MAX_TENSOR_BYTES
    and TRTLLM_ENCODER_MAX_CACHE_BYTES on each producer and consumer.
    """

    backend = BACKEND

    def __init__(
        self,
        directory: str | Path,
        *,
        max_tensor_bytes: int | None = None,
        max_cache_bytes: int | None = None,
    ) -> None:
        self._max_tensor_bytes, self._max_cache_bytes = _encoder_byte_limits(
            max_tensor_bytes, max_cache_bytes
        )
        if not directory or not os.fspath(directory).strip():
            raise ValueError("encoder cache directory must be nonempty")
        parent = Path(directory).resolve()
        parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        if parent.stat().st_mode & 0o022:
            raise ValueError("encoder cache directory must not be group- or world-writable")
        self.root = parent / ".trtllm-encoder-cache-v1"
        if self.root.is_symlink():
            raise ValueError("encoder cache directory must not be a symlink")
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        if self.root.stat().st_mode & 0o022:
            raise ValueError("encoder cache directory must not be group- or world-writable")
        self.host = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        with self._lock():
            namespace = self.root / ".namespace"
            if not namespace.exists():
                namespace.write_text(uuid.uuid4().hex)
            self.namespace = namespace.read_text().strip()
            self._collect()

    @contextmanager
    def _lock(self):
        with (self.root / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            yield

    def _collect(self) -> int:
        used = 0
        for path in self.root.iterdir():
            if not _CACHE_FILE.fullmatch(path.name) or path.is_symlink():
                continue
            try:
                stat = path.stat()
                if time.time() - stat.st_mtime > _TTL_SECONDS:
                    path.unlink(missing_ok=True)
                else:
                    used += stat.st_size
            except FileNotFoundError:
                continue
        return used

    def publish(self, result: Any, request: Any, llm: Any):
        params = result.disaggregated_params
        if params is None or not params.multimodal_embedding_handles:
            raise RuntimeError("encoder did not return native embedding handles")
        embeddings, mrope = take_encoder_exports(params, max_tensor_bytes=self._max_tensor_bytes)
        if not embeddings:
            raise RuntimeError("encoder exports were already reclaimed")
        pending = [*embeddings, *(handle for handle in mrope if handle is not None)]
        tensors = {}
        try:
            if (mrope[0] is None) != (mrope[1] is None):
                raise RuntimeError("encoder returned an incomplete mRoPE pair")
            names = [f"embedding_{i}" for i in range(len(embeddings))]
            names += [
                name
                for name, handle in zip(("mrope_ids", "mrope_deltas"), mrope)
                if handle is not None
            ]
            total = 0
            for name in names:
                handle = pending[0]
                tensor = SharedTensorContainer.from_dict(handle).get_local_view()
                pending.pop(0)
                total += tensor.numel() * tensor.element_size()
                if total > self._max_tensor_bytes:
                    raise ValueError("encoder output exceeds the shared-cache tensor limit")
                tensors[name] = tensor.detach().cpu().contiguous().clone()
        finally:
            release_encoder_exports(pending)
        metadata = json.dumps(
            {
                "input_digest": _input_digest(request),
                "config_digest": _model_digest(llm),
                "hashes": params.multimodal_hashes,
                "embedding_metadata": [handle.get("metadata") for handle in embeddings],
            },
            separators=(",", ":"),
            allow_nan=False,
        )
        if len(metadata.encode()) > _MAX_METADATA_BYTES:
            raise ValueError("encoder output metadata exceeds the size limit")
        identity = uuid.uuid4().hex
        path = self.root / f"{identity}.safetensors"
        temporary = path.with_suffix(".tmp")
        try:
            # CPU storage has no outstanding exported CUDA reference. An unused
            # handoff can expire even if its downstream process disappears.
            with self._lock():
                used = self._collect()
                save_file(tensors, str(temporary), metadata={"handoff": metadata})
                size = temporary.stat().st_size
                if size > self._max_tensor_bytes + _MAX_METADATA_BYTES:
                    raise ValueError("serialized encoder output exceeds the size limit")
                if used + size > self._max_cache_bytes:
                    raise EncoderCapacityError("encoder shared cache is full")
                temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
        reference = {
            "format": BACKEND,
            "version": 1,
            "namespace": self.namespace,
            "host": self.host,
            "id": identity,
        }
        return EncodedMediaRef(
            opaque_state=json.dumps(reference, separators=(",", ":")).encode(),
        )

    def _path(self, reference: Any) -> Path:
        if len(reference.opaque_state) > 1024:
            raise ValueError("unsupported encoder handoff reference")
        try:
            value = json.loads(reference.opaque_state)
        except (ValueError, UnicodeError, RecursionError) as error:
            raise ValueError("invalid encoder handoff reference") from error
        if (
            not isinstance(value, dict)
            or value.get("format") != BACKEND
            or type(value.get("version")) is not int
            or value["version"] != 1
        ):
            raise ValueError("unsupported encoder handoff format or version")
        if value.get("namespace") != self.namespace or value.get("host") != self.host:
            raise ValueError(
                "encoder and consumer require the same host and shared cache directory"
            )
        identity = value.get("id", "")
        if (
            not isinstance(identity, str)
            or len(identity) != 32
            or any(c not in "0123456789abcdef" for c in identity)
        ):
            raise ValueError("invalid encoder handoff id")
        return self.root / f"{identity}.safetensors"

    def discard(self, reference: Any) -> bool:
        path = self._path(reference)
        with self._lock():
            if path.is_symlink():
                raise ValueError("invalid encoder handoff file")
            try:
                path.unlink()
            except FileNotFoundError:
                return False
            return True

    def prepare(
        self,
        reference: Any,
        request: Any,
        llm: Any,
        sampling: Any,
        disaggregated_params: DisaggregatedParams | None = None,
    ):
        params = _encoder_input_params(disaggregated_params)
        path = self._path(reference)
        identity = path.stem
        exports = []
        claimed = self.root / f"{identity}-{uuid.uuid4().hex}.tmp"
        try:
            prompt = request.prompt_text(llm.tokenizer)
            with self._lock():
                self._collect()
                if not path.is_file() or path.is_symlink():
                    raise ValueError("encoder handoff expired or was already consumed")
                if path.stat().st_size > self._max_tensor_bytes + _MAX_METADATA_BYTES:
                    raise ValueError("encoder handoff exceeds the size limit")
                with safe_open(str(path), framework="pt", device="cpu") as stored:
                    encoded_metadata = (stored.metadata() or {}).get("handoff")
                    if not isinstance(encoded_metadata, str):
                        raise ValueError("missing encoder handoff metadata")
                    if len(encoded_metadata.encode()) > _MAX_METADATA_BYTES:
                        raise ValueError("encoder handoff metadata exceeds the size limit")
                    metadata = json.loads(encoded_metadata)
                    count = _validate_handoff_metadata(metadata)
                    if metadata.get("input_digest") != _input_digest(request):
                        raise ValueError("encoder handoff does not match the request inputs")
                    if metadata.get("config_digest") != _model_digest(llm):
                        raise ValueError("encoder handoff belongs to another model configuration")
                    names = set(stored.keys())
                    mrope = {"mrope_ids", "mrope_deltas"}
                    expected = {f"embedding_{i}" for i in range(count)}
                    if names & mrope:
                        expected |= mrope
                    if names != expected:
                        raise ValueError("invalid encoder tensor layout")
                    _check_handoff_identity(llm.input_processor, metadata["embedding_metadata"])
                path.rename(claimed)
                opened = safe_open(str(claimed), framework="pt", device="cpu")
            with opened as stored:
                handles = []
                for i, item_metadata in enumerate(metadata["embedding_metadata"]):
                    handle = SharedTensorContainer.from_tensor(
                        stored.get_tensor(f"embedding_{i}").clone()
                    ).dump_to_dict()
                    exports.append(handle)
                    if item_metadata is not None:
                        handle["metadata"] = item_metadata
                    handles.append(handle)
                mrope = {}
                mrope_tensors = {}
                for key, field in (
                    ("mrope_ids", "mrope_position_ids_handle"),
                    ("mrope_deltas", "mrope_position_deltas_handle"),
                ):
                    if key in stored.keys():
                        tensor = stored.get_tensor(key).clone()
                        mrope_tensors[field.removesuffix("_handle")] = tensor
                        handle = SharedTensorContainer.from_tensor(tensor).dump_to_dict()
                        exports.append(handle)
                        mrope[field] = handle
            params = _encoder_output_params(params, handles, metadata["hashes"], mrope)
            exports.clear()  # llm.preprocess owns the worker exports on entry.
            inputs = llm.preprocess({"prompt": prompt}, sampling, params)
            if params.request_type == "context_only":
                _capture_encoder_decode_state(llm, inputs, mrope_tensors)
            return inputs, params
        finally:
            release_encoder_exports(exports)
            claimed.unlink(missing_ok=True)


def encoder_role(llm: Any, cache: EncoderCache | None) -> str:
    if cache is None or not getattr(llm.input_processor, "support_mm_disagg", False):
        return ""
    if resolve_top_level_model_type(llm.input_processor.config) != "qwen3_vl":
        return ""
    if any(
        getattr(llm.args, name, 1) != 1
        for name in ("tensor_parallel_size", "pipeline_parallel_size", "context_parallel_size")
    ):
        return ""
    if getattr(llm.args, "mm_encoder_only", False):
        return "encode"
    if getattr(llm.args, "disable_mm_encoder", False):
        return "consume"
    return ""

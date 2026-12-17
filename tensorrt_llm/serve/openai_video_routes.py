# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Video-generation route handlers for the OpenAI-compatible server.

Extracted from ``openai_server.py`` as a small mixin to keep that file
under the project's per-file line budget. ``OpenAIServer`` consumes this
mixin via subclassing; the handlers reach back into the server via
``self`` (e.g. ``self.generator``, ``self.media_storage_path``,
``self.create_error_response``, ``self.video_gen_tasks``), so behavior
is strictly unchanged from the inlined version.
"""

from __future__ import annotations

import asyncio
import contextvars
import json
import os
import shutil
import threading
import time
import traceback
import uuid
from http import HTTPStatus
from pathlib import Path
from typing import TYPE_CHECKING, Optional, Union, cast

from fastapi import Request
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import ValidationError

from tensorrt_llm.logger import logger
from tensorrt_llm.media.encoding import resolve_video_format, server_encodes_every_mp4
from tensorrt_llm.media.tensor_payload import is_tensor_format
from tensorrt_llm.serve._visual_gen_errors import render_visual_gen_validation_error
from tensorrt_llm.serve.openai_protocol import VideoGenerationRequest, VideoJob, VideoJobList
from tensorrt_llm.serve.visual_gen_metrics import (
    build_visual_gen_server_timings,
    build_visual_gen_timing_headers,
)
from tensorrt_llm.serve.visual_gen_utils import VIDEO_STORE

if TYPE_CHECKING:
    # Type-only: importing tensorrt_llm.visual_gen at runtime would pull the
    # whole visual_gen tree into every LLM serving process.
    from tensorrt_llm._utils import AdjustedSteadyClock
    from tensorrt_llm.llmapi import MultimodalEncoder
    from tensorrt_llm.llmapi.llm import LLM
    from tensorrt_llm.visual_gen.params import VisualGenParams
    from tensorrt_llm.visual_gen.visual_gen import VisualGen, VisualGenResult


def _video_content_type(suffix: str) -> str:
    """Map a video file suffix to its HTTP ``Content-Type``."""
    if suffix == ".mp4":
        return "video/mp4"
    if suffix == ".avi":
        return "video/x-msvideo"
    return "application/octet-stream"


# File suffixes the GET /v1/videos/{id}/content and DELETE
# /v1/videos/{id} routes try when the stored output_path is missing.
_KNOWN_VIDEO_OUTPUT_SUFFIXES = (".mp4", ".avi", ".safetensors", ".pt")

# The reference fields of a video request. Their multipart text form is a JSON
# object, not a scalar.
_REFERENCE_FIELDS = ("image_reference", "video_reference", "audio_reference")


def _resolve_tensor_only_format(fmt, extra_params, extra_param_specs):
    """Resolve ``format`` for a request whose result an encoder cannot carry.

    A pipeline marks such parameters with ``requires_tensor_output`` on their
    :class:`ExtraParamSchema` (Cosmos3 does so for ``action_mode``: a predicted
    trajectory has no representation in a video container). The rule keeps this
    route model-agnostic -- it reads the declaration, never the parameter's
    meaning:

    * ``auto`` resolves to ``safetensors``, so the default request returns
      everything it generated instead of silently dropping a modality;
    * an explicit tensor format passes through;
    * an explicit encoder format is a contradiction the caller stated -- two
      incompatible things in one request -- so it is rejected rather than
      guessed at.
    """
    if not extra_params or not extra_param_specs:
        return fmt
    triggered = sorted(
        key
        for key, spec in extra_param_specs.items()
        if getattr(spec, "requires_tensor_output", False) and extra_params.get(key) is not None
    )
    if not triggered:
        return fmt
    if is_tensor_format(fmt):
        return fmt
    if fmt == "auto":
        return _DEFAULT_TENSOR_FORMAT
    raise ValueError(
        f"format={fmt!r} cannot carry the result of {', '.join(triggered)}: a "
        f"video container holds only video. Use format='safetensors' or 'pt', "
        f"or omit format so 'auto' selects a payload that carries everything."
    )


def _preflight_encoder_format(fmt):
    """Pre-flight an encoder format string before any GPU work.

    Returns the resolved encoder format token, or ``None`` for tensor
    formats (which carry no encoder dependency). Raises ``ValueError``
    for both unsupported format strings and the missing-ffmpeg case on
    ``format='mp4'`` so the route's existing 400 handler renders the
    message; without this normalization the missing-ffmpeg
    ``RuntimeError`` would fall through to the generic 500 handler.
    """
    if is_tensor_format(fmt):
        return None
    try:
        return resolve_video_format(fmt)[0]
    except RuntimeError as exc:
        raise ValueError(str(exc)) from exc


_DEFAULT_TENSOR_FORMAT = "safetensors"


def _path_json_video_response(
    video_id: str, path: Union[str, Path], headers: Optional[dict[str, str]] = None
) -> JSONResponse:
    """Build the ``{id, output_path}`` path-transport envelope.

    Returns the server-side output path so a co-located client reads the file
    directly. ``headers`` (Server-Timing metrics) are attached to the response.
    """
    return JSONResponse(content={"id": video_id, "output_path": str(path)}, headers=headers)


def _release_references(params: VisualGenParams) -> None:
    """Drop the route's reference payloads once the engine holds its own copy.

    ``generate_async`` snapshots ``params`` before it returns, so a job that
    runs for minutes does not also keep the route's copy of its media.
    """
    for field in _REFERENCE_FIELDS:
        setattr(params, field, None)


def _take_stream_encoded_video(
    encoded: str, media_storage_path: Path, video_id: str, request_format: Optional[str]
) -> list[Path]:
    """Copy an MP4 the pipeline already encoded to this request's media path.

    The pipeline encodes only MP4, so any other requested format is an error. The copy is a new
    file created exclusively in the media directory: its owner group and permissions follow that
    directory as they do for a video encoded here, and an existing file of the same name is
    neither replaced nor removed. A media directory that is gone is created again private to the
    server. The encoder's directory is removed either way.
    """
    try:
        if is_tensor_format(request_format) or resolve_video_format(request_format)[0] != "mp4":
            raise RuntimeError(
                "The pipeline encoded the video as MP4, "
                f"but the request asked for {request_format!r}."
            )
        target = media_storage_path / f"{video_id}_0.mp4"
        os.makedirs(media_storage_path, mode=0o700, exist_ok=True)
        with open(encoded, "rb") as source:
            copy = open(target, "xb")
            try:
                with copy:
                    shutil.copyfileobj(source, copy)
            except BaseException:
                # The copy created the target, so it removes it when writing or closing it fails.
                target.unlink(missing_ok=True)
                raise
        return [target]
    finally:
        shutil.rmtree(os.path.dirname(encoded), ignore_errors=True)


async def _move_stream_encoded_video(
    output, media_storage_path: Path, video_id: str, request_format: Optional[str]
) -> Optional[list[Path]]:
    """:func:`_take_stream_encoded_video` on a worker thread, owned to its end.

    Returns ``None`` when the output carries frames to encode here instead. The copy owns the
    encoder's directory before this yields, so a release that follows finds nothing to remove.
    A cancelled caller still waits for the copy, queued or running, and then removes the copied
    file, so a cancellation (``delete_video``) leaves neither the MP4 nor the encoder's directory.
    """
    encoded = getattr(output, "_encoded_video_path", None)
    if encoded is None:
        return None
    output._encoded_video_path = None
    try:
        move = asyncio.get_running_loop().run_in_executor(
            None, _take_stream_encoded_video, encoded, media_storage_path, video_id, request_format
        )
    except BaseException:
        output._encoded_video_path = encoded
        raise
    return await _await_written_paths(move)


def _unlink_written_paths(written: "asyncio.Future") -> None:
    if written.cancelled() or written.exception() is not None:
        return
    for path in written.result() or ():
        Path(path).unlink(missing_ok=True)


def _remove_encoder_dir(result: "asyncio.Future") -> None:
    """Remove the directory of an MP4 nobody took, on a worker thread rather than the loop."""
    if result.cancelled() or result.exception() is not None:
        return
    encoded = getattr(result.result(), "_encoded_video_path", None)
    if encoded is not None:
        removal = asyncio.get_running_loop().run_in_executor(
            None, shutil.rmtree, os.path.dirname(encoded), True
        )
        _OWNED_RESULTS.add(removal)
        removal.add_done_callback(_OWNED_RESULTS.discard)


_OWNED_RESULTS: set[asyncio.Future] = set()


async def _await_written_paths(written: "asyncio.Future") -> Optional[list[Path]]:
    """Await a worker thread that writes files and returns their paths.

    A cancelled caller hands the files to a done-callback that removes them once the thread
    returns, and then outwaits the thread, so a ``delete_video`` that awaits the cancelled
    task finds nothing left. A second cancellation ends that wait early; the callback still
    removes the files.
    """
    try:
        return await asyncio.shield(written)
    except asyncio.CancelledError:
        _OWNED_RESULTS.add(written)
        written.add_done_callback(_unlink_written_paths)
        written.add_done_callback(_OWNED_RESULTS.discard)
        await asyncio.wait((written,))
        raise


def _unlink_paths(paths) -> None:
    for path in paths or ():
        Path(path).unlink(missing_ok=True)


class _VideoResult:
    """A submitted video request's result.

    For an MP4 request, one task awaits the handle for the request's whole life, shielded
    from the route's cancellation. A consumer that leaves calls :meth:`release`. The
    task drains late frames or cleans up the worker's MP4 directory if it has one.
    """

    def __init__(self, handle: "VisualGenResult", retain_result: bool) -> None:
        self.handle = handle
        self._task = None
        if retain_result:
            self._task = asyncio.get_running_loop().create_task(handle.aresult())
            _OWNED_RESULTS.add(self._task)
            self._task.add_done_callback(_OWNED_RESULTS.discard)

    async def get(self):
        if self._task is None:
            return await self.handle.aresult()
        return await asyncio.shield(self._task)

    def release(self) -> None:
        if self._task is not None:
            self._task.add_done_callback(_remove_encoder_dir)


class _Submission(asyncio.Future):
    """The handle of an MP4 request's ``generate_async`` call on a worker thread.

    The task awaiting it cancels it as soon as that task is cancelled, before the task resumes;
    ``cancel`` marks the call abandoned at that moment, so a thread that takes the call later
    skips it. A call that already started hands its handle to the loop: to the caller, or to
    cleanup when the caller has left.
    """

    def __init__(self, loop: asyncio.AbstractEventLoop) -> None:
        super().__init__(loop=loop)
        self._abandoned = threading.Event()

    def cancel(self, msg=None) -> bool:
        self._abandoned.set()
        return super().cancel(msg)

    def run(self, generator, prompt, params) -> None:
        """Worker thread: start the call unless the caller has left."""
        if self._abandoned.is_set():
            return
        try:
            handle = generator.generate_async(prompt, params)
        except BaseException as exc:
            self.get_loop().call_soon_threadsafe(self._fail, exc)
            return
        self.get_loop().call_soon_threadsafe(self._deliver, handle)

    def _deliver(self, handle: "VisualGenResult") -> None:
        if self.cancelled():
            _VideoResult(handle, retain_result=True).release()
        else:
            self.set_result(handle)

    def _fail(self, exc: BaseException) -> None:
        if not self.cancelled():
            self.set_exception(exc)


def _accepts_worker_mp4(encoder_format: Optional[str]) -> bool:
    """Whether the server takes an MP4 that the pipeline encoded, in place of the frames.

    ``encoder_format`` is :func:`_preflight_encoder_format`'s answer. An MP4 request takes it,
    unless the operator's feed setting keeps every MP4 on this server.
    """
    return encoder_format == "mp4" and not server_encodes_every_mp4()


async def _submit_video(
    generator, prompt, params: VisualGenParams, *, retain_result: bool
) -> _VideoResult:
    """``generator.generate_async`` on a worker thread.

    An MP4 request's call is skipped by a thread that takes it after the caller was cancelled,
    even before the caller resumes. A call that had started hands its handle to cleanup when the
    caller has left, whether it returns before or after the caller resumes.
    """
    if not retain_result:
        handle = await asyncio.to_thread(generator.generate_async, prompt, params)
        return _VideoResult(handle, retain_result=False)

    loop = asyncio.get_running_loop()
    submission = _Submission(loop)
    loop.run_in_executor(
        None, contextvars.copy_context().run, submission.run, generator, prompt, params
    )
    try:
        handle = await submission
    except asyncio.CancelledError:
        # The handle can arrive between the caller's cancellation and its resumption.
        if submission.done() and not submission.cancelled() and submission.exception() is None:
            _VideoResult(submission.result(), retain_result=True).release()
        raise
    return _VideoResult(handle, retain_result=True)


class _VideoRoutesMixin:
    """Mixin providing the eight video-generation endpoints.

    Concrete subclasses (``OpenAIServer``) supply ``self.generator``,
    ``self.media_storage_path``, ``self.video_gen_tasks``, ``self.model``,
    ``self._adjusted_steady_clock``, ``self._parse_visual_gen_params``, and
    ``self.create_error_response``.
    """

    generator: Union[LLM, MultimodalEncoder, VisualGen]
    media_storage_path: Path
    video_gen_tasks: dict[str, asyncio.Task[None]]
    model: str
    _adjusted_steady_clock: AdjustedSteadyClock

    async def openai_video_generation_sync(self, raw_request: Request) -> Response:
        """Synchronous video generation endpoint.

        Waits for video generation to complete before returning.
        Compatible with simple use cases where waiting is acceptable.

        Supports both JSON and multipart/form-data requests:
        - JSON: Send VideoGenerationRequest as application/json
        - Multipart: Send form fields + optional image_reference / video_reference / audio_reference files
        """
        request_received = raw_request.state.server_arrival_time
        # Prefixes this request's output files (``{video_id}_{i}``).
        video_id = f"video_{uuid.uuid4().hex}"
        # The video routes are registered only for a VisualGen generator.
        generator = cast("VisualGen", self.generator)
        result = None
        try:
            # ValueError here is the client's fault and returns 400; anything
            # further down falls through to the outer handler as a 500.
            try:
                # Parse request based on content-type
                request = await self._parse_video_generation_request(raw_request)
                path_error = self._reject_disabled_path(request.response_format)
                if path_error is not None:
                    return path_error
                params = await self._parse_visual_gen_params(request)
                request_format = _resolve_tensor_only_format(
                    request.format, params.extra_params, generator.extra_param_specs
                )
                resolved_encoder_fmt = _preflight_encoder_format(request_format)
                params._accepts_encoded_mp4 = _accepts_worker_mp4(resolved_encoder_fmt)
                logger.info(
                    f"Generating video: {video_id} with params: {params} and prompt: {request.prompt}"
                )
                sync_video_start = time.perf_counter()
                # Awaited, not fire-and-forget: bad media / bad params must
                # surface as a 400 rather than a failed job.
                result = await _submit_video(
                    generator, request.prompt, params, retain_result=resolved_encoder_fmt == "mp4"
                )
                _release_references(params)
                output = await result.get()
            except ValidationError as exc:
                return render_visual_gen_validation_error(exc, self.create_error_response)
            except ValueError as exc:
                logger.error(f"Video request error: {exc}")
                return self.create_error_response(str(exc), status_code=HTTPStatus.BAD_REQUEST)
            except MemoryError as exc:
                # Valid request that does not fit this deployment (decode /
                # allocation capacity) — a server condition, not client error.
                logger.error(f"Video request capacity error: {exc}")
                return self.create_error_response(
                    str(exc),
                    err_type="ServiceUnavailableError",
                    status_code=HTTPStatus.SERVICE_UNAVAILABLE,
                )

            stream_encoded = await _move_stream_encoded_video(
                output, self.media_storage_path, video_id, request_format
            )
            if stream_encoded is not None:
                latency = time.perf_counter() - sync_video_start
                total = self._adjusted_steady_clock.now() - request_received
                headers = build_visual_gen_timing_headers(
                    build_visual_gen_server_timings(output.metrics, total=total)
                )
                logger.info(
                    f"Video {video_id} generated and stream-encoded: latency={latency:.3f}s"
                )
                actual_path = stream_encoded[0]
                if request.response_format == "path":
                    return _path_json_video_response(video_id, actual_path, headers)
                return FileResponse(
                    str(actual_path),
                    media_type=_video_content_type(actual_path.suffix),
                    filename=actual_path.name,
                    headers=headers,
                )

            if output.video is None:
                return self.create_error_response(
                    message="Video generation failed",
                    err_type="InternalServerError",
                    status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
                )

            if is_tensor_format(request_format):
                ext = f".{request_format}"
                media_type = "application/octet-stream"
                # Match the encoder-format path: persist one file per batch
                # item, ship the first as the route's primary download
                # (OpenAI sync video API does not define a multi-file
                # response yet — TRTLLM-11579).
                batch_size = output.video.shape[0] if output.video.dim() == 5 else 1
                tensor_paths = [
                    self.media_storage_path / f"{video_id}_{i}{ext}" for i in range(batch_size)
                ]
                saved_paths = output.save(tensor_paths, format=request_format)
                target = saved_paths[0]
                latency = time.perf_counter() - sync_video_start
                logger.info(
                    f"Video {video_id} serialized as tensor: latency={latency:.3f}s "
                    f"generation={getattr(output.metrics, 'generation', 0.0):.3f}s"
                )
                total = self._adjusted_steady_clock.now() - request_received
                headers = build_visual_gen_timing_headers(
                    build_visual_gen_server_timings(output.metrics, total=total)
                )
                if request.response_format == "path":
                    return _path_json_video_response(video_id, target, headers)
                return FileResponse(
                    str(target), media_type=media_type, filename=target.name, headers=headers
                )

            # Encoder formats: one file per item; ship the first item as
            # the route's primary download (OpenAI sync video API does
            # not define a multi-file response yet — TRTLLM-11579).
            resolved_fmt = resolved_encoder_fmt
            batch_size = output.video.shape[0] if output.video.dim() == 5 else 1
            paths_in = [self.media_storage_path / f"{video_id}_{i}" for i in range(batch_size)]
            _save_kwargs = dict(
                format=resolved_fmt,
                frame_rate=output.frame_rate or request.frame_rate or params.frame_rate,
            )
            # Offload the blocking ffmpeg encode to a thread-pool executor so
            # the event loop can start the next request's diffusion while this
            # video encodes. Only overlaps when >=2 requests are in flight per
            # server (i.e. client num_workers > server count).
            saved_paths = await _await_written_paths(
                asyncio.get_running_loop().run_in_executor(
                    None, lambda: output.save(paths_in, **_save_kwargs)
                )
            )
            latency = time.perf_counter() - sync_video_start  # seconds
            metrics = output.metrics
            generation = metrics.generation if metrics is not None else 0.0
            denoise = metrics.denoise if metrics is not None else 0.0
            logger.info(
                f"Video {video_id} generated and encoded: "
                f"latency={latency:.3f}s generation={generation:.3f}s "
                f"denoise={denoise:.3f}s"
            )
            total = self._adjusted_steady_clock.now() - request_received
            headers = build_visual_gen_timing_headers(
                build_visual_gen_server_timings(metrics, total=total)
            )

            # TODO(TRTLLM-11579): the OpenAI Videos API does not yet define a
            # multi-file response, so we return only the first video as a file
            # download while persisting all of them to disk.
            actual_path = saved_paths[0]
            if request.response_format == "path":
                return _path_json_video_response(video_id, actual_path, headers)
            return FileResponse(
                str(actual_path),
                media_type=_video_content_type(actual_path.suffix),
                filename=actual_path.name,
                headers=headers,
            )

        except ValidationError as exc:
            return render_visual_gen_validation_error(exc, self.create_error_response)
        except Exception as e:
            logger.error(traceback.format_exc())
            return self.create_error_response(
                str(e),
                err_type="InternalServerError",
                status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
            )
        finally:
            if result is not None:
                result.release()

    async def _parse_video_generation_request(
        self,
        raw_request: Request,
    ) -> VideoGenerationRequest:
        """Parse a video generation request from JSON or multipart form data.

        Both content types funnel through ``VideoGenerationRequest`` for
        final validation so the wire contract is identical on either
        path: unknown top-level fields are rejected by
        ``extra="forbid"``, the paired ``width``/``height`` validator
        runs, and the ``fps`` alias is honored via the model's
        ``populate_by_name=True`` config.

        Multipart payloads come in as strings; Pydantic coerces them to
        the declared field types. ``extra_params`` accepts a
        JSON-encoded object as its string form so multipart callers can
        pass model-specific knobs.
        """
        content_type = raw_request.headers.get("content-type", "")

        if "application/json" in content_type:
            body = await raw_request.json()
            return VideoGenerationRequest(**body)

        if "multipart/form-data" in content_type:
            form = await raw_request.form()
            data = {}
            for key in form:
                if key in _REFERENCE_FIELDS:
                    # Preserve repeated uploads and JSON objects/lists in their
                    # per-slot wire order. FormData[key] keeps only the last part.
                    references = []
                    for value in form.getlist(key):
                        if hasattr(value, "file"):
                            references.append(value)
                            continue
                        if value == "":
                            continue
                        try:
                            reference = json.loads(value)
                        except json.JSONDecodeError as exc:
                            raise ValueError(
                                f"'{key}' must be an uploaded file or a JSON object/list string "
                                f'like {{"content": ..., "format": "url"}}; {exc}'
                            ) from exc
                        references.append(reference)
                    if len(references) == 1:
                        data[key] = references[0]
                    elif references:
                        data[key] = [
                            item
                            for reference in references
                            for item in (reference if isinstance(reference, list) else [reference])
                        ]
                    continue
                value = form[key]
                if hasattr(value, "file"):
                    data[key] = value
                    continue
                if key == "extra_params":
                    if value == "":
                        continue
                    try:
                        data[key] = json.loads(value)
                    except json.JSONDecodeError as exc:
                        raise ValueError(
                            f"'extra_params' must be a JSON object string; {exc}"
                        ) from exc
                    continue
                if value == "":
                    continue
                data[key] = value
            return VideoGenerationRequest(**data)

        raise ValueError(
            f"Unsupported content-type: {content_type}. Use 'application/json' or 'multipart/form-data'"
        )

    async def openai_video_generation_async(
        self,
        raw_request: Request,
    ) -> Response:
        """Asynchronous video generation endpoint (OpenAI Videos API compatible).

        Creates a video generation job and returns immediately with job metadata.
        The video is generated in the background and stored in media storage.
        Client can poll GET /v1/videos/{video_id} to check status and retrieve the video.

        Supports both JSON and multipart/form-data requests:
        - JSON: Send VideoGenerationRequest as application/json
        - Multipart: Send form fields + optional image_reference / video_reference / audio_reference files
        """
        request_received = raw_request.state.server_arrival_time
        # Prefixes this request's output files and keys its VIDEO_STORE entry.
        video_id = f"video_{uuid.uuid4().hex}"
        # The video routes are registered only for a VisualGen generator.
        generator = cast("VisualGen", self.generator)
        try:
            # Parse request based on content-type
            request = await self._parse_video_generation_request(raw_request)
            path_error = self._reject_disabled_path(request.response_format)
            if path_error is not None:
                return path_error

            params = await self._parse_visual_gen_params(request)
            # Synchronously validate the resolved params against the
            # loaded pipeline's extra-param specs / declared defaults
            # so unknown ``extra_params`` keys and similar engine-side
            # rejections surface as HTTP 400 here instead of becoming
            # a queued job whose background task later fails.
            from tensorrt_llm.visual_gen.params import validate_visual_gen_params

            validate_visual_gen_params(
                params,
                declared_defaults=generator.executor.default_generation_params,
                extra_param_specs=generator.executor.extra_param_specs,
                ref_slot_specs=generator.executor.ref_slot_specs,
            )
            request_format = _resolve_tensor_only_format(
                request.format, params.extra_params, generator.extra_param_specs
            )
            resolved_encoder_fmt = _preflight_encoder_format(request_format)
            params._accepts_encoded_mp4 = _accepts_worker_mp4(resolved_encoder_fmt)
            logger.info(
                f"Generating video: {video_id} with params: {params} and prompt: {request.prompt}"
            )

            # Awaited before the 202, so bad media / unknown extra_params are a
            # 400 rather than a queued job that later fails.
            result = await _submit_video(
                generator, request.prompt, params, retain_result=resolved_encoder_fmt == "mp4"
            )
            _release_references(params)

            # Persist the queued job before scheduling the background task so
            # that a fast-completing task can always look it up in VIDEO_STORE.
            video_job = VideoJob(
                created_at=int(time.time()),
                id=video_id,
                model=request.model or self.model,
                prompt=request.prompt,
                status="queued",
                duration=request.seconds,
                fps=params.frame_rate,
                size=f"{params.width}x{params.height}",
                response_format=request.response_format,
                request_started=request_received,
            )
            try:
                await VIDEO_STORE.upsert(video_id, video_job)
            except BaseException:
                result.release()
                raise

            # Start background task to await generation and save the result.
            task = asyncio.create_task(
                self._generate_video_background(
                    video_id=video_id,
                    request=request,
                    params=params,
                    request_format=request_format,
                    result=result,
                )
            )
            # However the task ends (done, failed, or cancelled before it ran), an MP4 it did not
            # move into place is removed.
            task.add_done_callback(lambda _t, r=result: r.release())
            self.video_gen_tasks[video_id] = task
            task.add_done_callback(lambda t, vid=video_id: self._on_video_task_done(vid, t))

            return JSONResponse(content=video_job.model_dump(), status_code=202)

        except ValidationError as exc:
            return render_visual_gen_validation_error(exc, self.create_error_response)
        except ValueError as e:
            logger.error(f"Async video request error: {e}")
            return self.create_error_response(str(e), status_code=HTTPStatus.BAD_REQUEST)
        except Exception as e:
            logger.error(traceback.format_exc())
            return self.create_error_response(
                str(e),
                err_type="InternalServerError",
                status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
            )

    async def _generate_video_background(
        self,
        video_id: str,
        request: VideoGenerationRequest,
        params: VisualGenParams,
        request_format: str,
        result: _VideoResult,
    ):
        """Background task to await generation and save to storage.

        ``request_format`` is the format already resolved by the route (see
        :func:`_resolve_tensor_only_format`), not ``request.format``: the
        resolution happens before the job is queued so a rejected request never
        becomes a background task.
        """
        # Files this task wrote and has not yet recorded on the job. ``delete_video`` finds
        # files through the job, so until the job names them this task removes them on any
        # exit, a cancellation included.
        unrecorded = None
        try:
            background_start = time.perf_counter()
            job = await VIDEO_STORE.get(video_id)
            if job:
                job.status = "generating"
                await VIDEO_STORE.upsert(video_id, job)
            output = await result.get()
            if output.video is None and getattr(output, "_encoded_video_path", None) is None:
                # Update job status to failed since we're in a background task
                job = await VIDEO_STORE.get(video_id)
                if job:
                    job.status = "failed"
                    job.completed_at = int(time.time())
                    job.error = "Video generation failed: output.video is None"
                    await VIDEO_STORE.upsert(video_id, job)
                return

            # Generation finished, postprocessing starts: expose the transition
            # so clients can measure pure generation time on their side. It comes
            # before the copy of a pipeline-encoded MP4, which is persistence too.
            job = await VIDEO_STORE.get(video_id)
            if job:
                job.status = "postprocessing"
                await VIDEO_STORE.upsert(video_id, job)

            stream_encoded = await _move_stream_encoded_video(
                output, self.media_storage_path, video_id, request_format
            )
            unrecorded = stream_encoded
            if stream_encoded is not None:
                saved_paths = stream_encoded
            elif is_tensor_format(request_format):
                # One tensor file per batch item, mirroring the encoder
                # path; the async job records all paths on
                # ``output_paths`` so subsequent GETs can find each item.
                batch_size = output.video.shape[0] if output.video.dim() == 5 else 1
                tensor_paths = [
                    self.media_storage_path / f"{video_id}_{i}.{request_format}"
                    for i in range(batch_size)
                ]
                unrecorded = tensor_paths
                saved_paths = output.save(tensor_paths, format=request_format)
            else:
                resolved_fmt, _ = resolve_video_format(request_format)
                batch_size = output.video.shape[0] if output.video.dim() == 5 else 1
                paths_in = [self.media_storage_path / f"{video_id}_{i}" for i in range(batch_size)]
                _save_kwargs = dict(
                    format=resolved_fmt,
                    frame_rate=output.frame_rate or request.frame_rate or params.frame_rate,
                )
                # Offload the blocking encode to a thread so the event loop
                # stays responsive during ``postprocessing`` — pollers can
                # observe the state and other requests progress meanwhile.
                # A cancel cannot stop the encode once the thread picked it up.
                saved_paths = await _await_written_paths(
                    asyncio.get_running_loop().run_in_executor(
                        None, lambda: output.save(paths_in, **_save_kwargs)
                    )
                )
            latency = time.perf_counter() - background_start  # seconds
            metrics = output.metrics
            generation = metrics.generation if metrics is not None else 0.0
            denoise = metrics.denoise if metrics is not None else 0.0
            logger.info(
                f"Video {video_id} async-generated and encoded: "
                f"latency={latency:.3f}s generation={generation:.3f}s "
                f"denoise={denoise:.3f}s"
            )
            unrecorded = saved_paths
            job = await VIDEO_STORE.get(video_id)
            if job:
                job.status = "completed"
                job.completed_at = int(time.time())
                # Store the first path on output_path for single-video
                # compatibility, and the full list on output_paths.
                job.output_path = str(saved_paths[0])
                job.output_paths = [str(p) for p in saved_paths]
                # Timings dict for the /content Server-Timing header (excluded
                # from the status wire). ``total`` spans POST arrival ->
                # completion.
                total = (
                    self._adjusted_steady_clock.now() - job.request_started
                    if job.request_started is not None
                    else None
                )
                job.timing_metrics = build_visual_gen_server_timings(metrics, total=total)
                await VIDEO_STORE.upsert(video_id, job)
                unrecorded = None

        except Exception as e:
            logger.error(traceback.format_exc())
            job = await VIDEO_STORE.get(video_id)
            if job:
                job.status = "failed"
                job.completed_at = int(time.time())
                job.error = str(e)
                await VIDEO_STORE.upsert(video_id, job)
        finally:
            _unlink_paths(unrecorded)

    async def list_videos(self, raw_request: Request) -> Response:
        """List all generated videos.

        GET /v1/videos
        Returns a list of generated video metadata (job details).
        """
        try:
            # List videos from storage
            video_jobs = await VIDEO_STORE.list_values()

            # Convert to API format
            response = VideoJobList(
                data=video_jobs,
            )
            # output_path/output_paths are Field(exclude=True) on VideoJob, so
            # model_dump() drops them from every listed job automatically.
            return JSONResponse(content=response.model_dump())

        except Exception as e:
            logger.error(traceback.format_exc())
            return self.create_error_response(
                str(e),
                err_type="InternalServerError",
                status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
            )

    async def get_video_metadata(self, video_id: str, raw_request: Request) -> Response:
        """Get video metadata by ID.

        GET /v1/videos/{video_id}
        Retrieves the metadata (job status and details) for a specific generated video.
        """
        try:
            logger.info(f"Getting video metadata: {video_id}")
            # Get metadata from storage
            job = await VIDEO_STORE.get(video_id)
            if not job:
                return self.create_error_response(
                    f"Video {video_id} not found",
                    err_type="NotFoundError",
                    status_code=HTTPStatus.NOT_FOUND,
                )

            # Ensure it's a video
            if job.object != "video":
                return self.create_error_response(
                    f"Resource {video_id} is not a video",
                    err_type="BadRequestError",
                    status_code=HTTPStatus.BAD_REQUEST,
                )

            # Status-only: output_path/output_paths are Field(exclude=True) on
            # VideoJob, so model_dump() drops them automatically (no path leak);
            # the fields stay on the job for /content resolution + delete.
            return JSONResponse(content=job.model_dump())

        except Exception as e:
            logger.error(traceback.format_exc())
            return self.create_error_response(
                str(e),
                err_type="InternalServerError",
                status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
            )

    async def get_video_content(self, video_id: str, raw_request: Request) -> Response:
        """Download video file by ID.

        GET /v1/videos/{video_id}/content
        Downloads the generated video file.
        """
        try:
            # Get metadata first to check status
            job = await VIDEO_STORE.get(video_id)
            if not job:
                return self.create_error_response(
                    f"Video {video_id} not found",
                    err_type="NotFoundError",
                    status_code=HTTPStatus.NOT_FOUND,
                )

            # Ensure it's a video and completed
            if job.object != "video":
                return self.create_error_response(
                    f"Resource {video_id} is not a video",
                    err_type="BadRequestError",
                    status_code=HTTPStatus.BAD_REQUEST,
                )

            if job.status != "completed":
                return self.create_error_response(
                    f"Video {video_id} is not ready (status: {job.status})",
                    err_type="BadRequestError",
                    status_code=HTTPStatus.BAD_REQUEST,
                )

            # Use the stored output path when present, otherwise probe the
            # well-known output suffixes for this video_id — try both the
            # bare ``{vid}{ext}`` and the batch-indexed ``{vid}_0{ext}``
            # names, matching the convention ``delete_video`` uses.
            video_path = None
            if job.output_path and os.path.exists(job.output_path):
                video_path = Path(job.output_path)
            else:
                for ext in _KNOWN_VIDEO_OUTPUT_SUFFIXES:
                    for name in (f"{video_id}{ext}", f"{video_id}_0{ext}"):
                        candidate = self.media_storage_path / name
                        if os.path.exists(candidate):
                            video_path = candidate
                            break
                    if video_path is not None:
                        break

            if video_path and os.path.exists(video_path):
                suffix = video_path.suffix.lstrip(".")
                # Same Server-Timing header as the sync route, rebuilt from the
                # timings the background task stored on the job.
                headers = build_visual_gen_timing_headers(job.timing_metrics)
                # When the original ``POST /v1/videos`` requested
                # ``response_format="path"``, return the server-side output
                # path as JSON instead of the bytes; the sync route honors
                # the same ``response_format`` value.
                if job.response_format == "path":
                    return _path_json_video_response(video_id, video_path, headers)
                if is_tensor_format(suffix):
                    media_type = "application/octet-stream"
                else:
                    media_type = _video_content_type(video_path.suffix)
                return FileResponse(
                    video_path,
                    media_type=media_type,
                    filename=video_path.name,
                    headers=headers,
                )
            else:
                return self.create_error_response(
                    f"Video {video_id} not found",
                    err_type="NotFoundError",
                    status_code=HTTPStatus.NOT_FOUND,
                )

        except Exception as e:
            logger.error(traceback.format_exc())
            return self.create_error_response(
                str(e),
                err_type="InternalServerError",
                status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
            )

    async def delete_video(self, video_id: str, raw_request: Request) -> Response:
        """Delete a video by ID.

        DELETE /v1/videos/{video_id}
        Deletes a generated video by its ID.
        """
        try:
            # Check if video exists
            job = await VIDEO_STORE.get(video_id)
            if not job:
                return self.create_error_response(
                    f"Video {video_id} not found",
                    err_type="NotFoundError",
                    status_code=HTTPStatus.NOT_FOUND,
                )

            # Ensure it's a video
            if job.object != "video":
                return self.create_error_response(
                    f"Resource {video_id} is not a video",
                    err_type="BadRequestError",
                    status_code=HTTPStatus.BAD_REQUEST,
                )

            # Cancel any in-flight generation task so it cannot recreate the
            # output file or pin memory after the delete returns.
            task = self.video_gen_tasks.pop(video_id, None)
            if task is not None and not task.done():
                task.cancel()
                try:
                    await task
                except (asyncio.CancelledError, Exception):
                    pass

            # Delete all generated video files (batch-aware).
            paths_to_delete: list[str] = []
            if job.output_paths:
                paths_to_delete.extend(job.output_paths)
            elif job.output_path:
                paths_to_delete.append(job.output_path)
            else:
                # Fall back to checking common extensions for either the
                # single-file name or the batch-indexed name.
                for ext in _KNOWN_VIDEO_OUTPUT_SUFFIXES:
                    for name in (f"{video_id}{ext}", f"{video_id}_0{ext}"):
                        candidate = self.media_storage_path / name
                        if os.path.exists(candidate):
                            paths_to_delete.append(str(candidate))
                            break
                    if paths_to_delete:
                        break

            for video_path in paths_to_delete:
                if os.path.exists(video_path):
                    os.remove(video_path)

            # Delete from store
            success = await VIDEO_STORE.pop(video_id)

            return JSONResponse(content={"deleted": success is not None})

        except Exception as e:
            logger.error(traceback.format_exc())
            return self.create_error_response(
                str(e),
                err_type="InternalServerError",
                status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
            )

    def _on_video_task_done(self, video_id: str, task: "asyncio.Task") -> None:
        """Drop a finished background task and surface its outcome.

        Pops ``video_id`` from ``video_gen_tasks`` to bound memory growth
        and logs any unexpected exception the task raised.
        """
        # Pop only if the slot still points at this task — delete_video may
        # have replaced or removed it already.
        if self.video_gen_tasks.get(video_id) is task:
            self.video_gen_tasks.pop(video_id, None)
        if task.cancelled():
            return
        exc = task.exception()
        if exc is not None:
            logger.error(f"Background video generation task for {video_id} failed: {exc!r}")

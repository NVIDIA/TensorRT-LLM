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
import base64
import contextlib
import json
import os
import time
import traceback
import uuid
from http import HTTPStatus
from pathlib import Path
from typing import TYPE_CHECKING, AsyncIterator, Optional, Union

from fastapi import Request
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from pydantic import ValidationError

from tensorrt_llm.logger import logger
from tensorrt_llm.media.encoding import resolve_video_format
from tensorrt_llm.media.tensor_payload import is_tensor_format
from tensorrt_llm.serve._visual_gen_errors import render_visual_gen_validation_error
from tensorrt_llm.serve.openai_protocol import VideoGenerationRequest, VideoJob, VideoJobList
from tensorrt_llm.serve.visual_gen_metrics import (
    build_visual_gen_server_timings,
    build_visual_gen_timing_headers,
)
from tensorrt_llm.serve.visual_gen_utils import VIDEO_STORE, params_for_log

if TYPE_CHECKING:
    # Type-only: importing tensorrt_llm.visual_gen at runtime would pull the
    # whole visual_gen tree into every LLM serving process.
    from tensorrt_llm.visual_gen.params import VisualGenParams
    from tensorrt_llm.visual_gen.visual_gen import VisualGenResult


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


def _release_references(params: VisualGenParams, request: VideoGenerationRequest) -> None:
    """Clear the reference fields of ``params`` and the ``extra_params`` of both arguments.

    Called after engine submission; ``generate_async`` snapshots ``params`` before it returns.
    Sets ``params.image_reference``, ``params.video_reference``, ``params.audio_reference``,
    ``params.extra_params`` and ``request.extra_params`` to ``None``, so these references,
    including media decoded into ``extra_params`` (for example per-camera videos), are not
    held by the route while the job runs. Other request fields are left as they are. Nothing
    after the engine submission reads ``extra_params``.
    """
    for field in _REFERENCE_FIELDS:
        setattr(params, field, None)
    params.extra_params = None
    request.extra_params = None


def _sse_event(payload: dict) -> str:
    return f"data: {json.dumps(payload)}\n\n"


class _VideoRoutesMixin:
    """Mixin providing the eight video-generation endpoints.

    Concrete subclasses (``OpenAIServer``) supply ``self.generator``,
    ``self.media_storage_path``, ``self.video_gen_tasks``, ``self.model``,
    ``self._adjusted_steady_clock``, ``self._parse_visual_gen_params``, and
    ``self.create_error_response``.
    """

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
        try:
            # ValueError here is the client's fault and returns 400; anything
            # further down falls through to the outer handler as a 500.
            try:
                # Parse request based on content-type
                request = await self._parse_video_generation_request(raw_request)
                path_error = self._reject_disabled_path(request.response_format)
                if path_error is not None:
                    return path_error
                if request.stream and request.response_format != "file":
                    raise ValueError(
                        "stream=true sends the video inline; response_format must be 'file'."
                    )
                params = await self._parse_visual_gen_params(request)
                request_format = _resolve_tensor_only_format(
                    request.format, params.extra_params, self.generator.extra_param_specs
                )
                resolved_encoder_fmt = _preflight_encoder_format(request_format)
                logger.info(
                    f"Generating video: {video_id} with params: {params_for_log(params)} "
                    f"and prompt: {request.prompt}"
                )
                if request.stream:
                    handle = await asyncio.to_thread(
                        self.generator.generate_async, request.prompt, params, True
                    )
                    _release_references(params, request)
                    return StreamingResponse(
                        self._video_stream_events(
                            video_id,
                            handle,
                            request_format,
                            resolved_encoder_fmt,
                            request.frame_rate or params.frame_rate,
                            request_received,
                        ),
                        media_type="text/event-stream",
                    )
                sync_video_start = time.perf_counter()
                # Awaited, not fire-and-forget: bad media / bad params must
                # surface as a 400 rather than a failed job.
                handle = await asyncio.to_thread(
                    self.generator.generate_async, request.prompt, params
                )
                _release_references(params, request)
                output = await handle.aresult()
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
            saved_paths = await asyncio.get_running_loop().run_in_executor(
                None, lambda: output.save(paths_in, **_save_kwargs)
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

    async def _video_stream_events(
        self,
        video_id: str,
        handle: "VisualGenResult",
        request_format: str,
        encoder_format: Optional[str],
        frame_rate: Optional[float],
        request_received: float,
    ) -> AsyncIterator[str]:
        """Server-sent events of a streaming video request.

        One ``video.chunk`` event per part, in order: ``index``, ``num_frames`` (frames in this
        part; a camera-rig model puts every camera's frames of the part one camera after the
        other), ``format`` and ``b64_data`` (the part encoded like a whole video in that
        format). Then ``video.completed`` with ``num_chunks`` and the server ``timings``, or one
        ``error`` event; the stream ends with ``data: [DONE]``.
        """
        loop = asyncio.get_running_loop()
        index = 0
        try:
            async for part in handle:
                if part.video is None:
                    continue
                base = self.media_storage_path / f"{video_id}_part{index}"
                if is_tensor_format(request_format):
                    path_in = base.with_suffix(f".{request_format}")
                    save_kwargs = dict(format=request_format)
                else:
                    path_in = base
                    save_kwargs = dict(
                        format=encoder_format, frame_rate=part.frame_rate or frame_rate
                    )
                path = await loop.run_in_executor(None, lambda: part.save(path_in, **save_kwargs))
                try:
                    data = await loop.run_in_executor(None, Path(path).read_bytes)
                finally:
                    Path(path).unlink(missing_ok=True)
                yield _sse_event(
                    {
                        "object": "video.chunk",
                        "id": video_id,
                        "index": index,
                        "num_frames": int(part.video.shape[1]),
                        "format": Path(path).suffix.lstrip("."),
                        "b64_data": base64.b64encode(data).decode("ascii"),
                    }
                )
                index += 1
            final = await handle.aresult()
            total = self._adjusted_steady_clock.now() - request_received
            yield _sse_event(
                {
                    "object": "video.completed",
                    "id": video_id,
                    "num_chunks": index,
                    "timings": build_visual_gen_server_timings(final.metrics, total=total),
                }
            )
        except Exception as exc:
            logger.error(f"Video stream {video_id} failed: {exc}")
            yield _sse_event({"object": "error", "id": video_id, "message": str(exc)})
        yield "data: [DONE]\n\n"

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
        try:
            # Parse request based on content-type
            request = await self._parse_video_generation_request(raw_request)
            path_error = self._reject_disabled_path(request.response_format)
            if path_error is not None:
                return path_error
            if request.stream:
                raise ValueError("stream=true is supported on /v1/videos/sync only.")

            params = await self._parse_visual_gen_params(request)
            # Validate the resolved params against the loaded pipeline's
            # extra-param specs / declared defaults before the job is
            # queued, so unknown ``extra_params`` keys and similar
            # engine-side rejections surface as HTTP 400 here instead of
            # becoming a queued job whose background task later fails.
            # Spec validators may inspect request media (for example
            # demux camera videos), so this runs in a worker thread.
            from tensorrt_llm.visual_gen.params import validate_visual_gen_params

            await asyncio.to_thread(
                validate_visual_gen_params,
                params,
                declared_defaults=self.generator.executor.default_generation_params,
                extra_param_specs=self.generator.executor.extra_param_specs,
                ref_slot_specs=self.generator.executor.ref_slot_specs,
            )
            request_format = _resolve_tensor_only_format(
                request.format, params.extra_params, self.generator.extra_param_specs
            )
            _preflight_encoder_format(request_format)
            logger.info(
                f"Generating video: {video_id} with params: {params_for_log(params)} "
                f"and prompt: {request.prompt}"
            )

            # Awaited before the 202, so bad media / unknown extra_params are a
            # 400 rather than a queued job that later fails.
            handle = await asyncio.to_thread(self.generator.generate_async, request.prompt, params)
            _release_references(params, request)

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
            await VIDEO_STORE.upsert(video_id, video_job)

            # Start background task to await generation and save the result.
            task = asyncio.create_task(
                self._generate_video_background(
                    video_id=video_id,
                    request=request,
                    params=params,
                    request_format=request_format,
                    handle=handle,
                )
            )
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
        handle: "VisualGenResult",
    ):
        """Background task to await generation and save to storage.

        ``request_format`` is the format already resolved by the route (see
        :func:`_resolve_tensor_only_format`), not ``request.format``: the
        resolution happens before the job is queued so a rejected request never
        becomes a background task.
        """
        try:
            background_start = time.perf_counter()
            job = await VIDEO_STORE.get(video_id)
            if job:
                job.status = "generating"
                await VIDEO_STORE.upsert(video_id, job)
            output = await handle

            if output.video is None:
                # Update job status to failed since we're in a background task
                job = await VIDEO_STORE.get(video_id)
                if job:
                    job.status = "failed"
                    job.completed_at = int(time.time())
                    job.error = "Video generation failed: output.video is None"
                    await VIDEO_STORE.upsert(video_id, job)
                return

            # Generation finished, postprocessing starts: expose the transition
            # so clients can measure pure generation time on their side.
            job = await VIDEO_STORE.get(video_id)
            if job:
                job.status = "postprocessing"
                await VIDEO_STORE.upsert(video_id, job)

            if is_tensor_format(request_format):
                # One tensor file per batch item, mirroring the encoder
                # path; the async job records all paths on
                # ``output_paths`` so subsequent GETs can find each item.
                batch_size = output.video.shape[0] if output.video.dim() == 5 else 1
                tensor_paths = [
                    self.media_storage_path / f"{video_id}_{i}.{request_format}"
                    for i in range(batch_size)
                ]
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
                save_future = asyncio.get_running_loop().run_in_executor(
                    None, lambda: output.save(paths_in, **_save_kwargs)
                )
                try:
                    saved_paths = await asyncio.shield(save_future)
                except asyncio.CancelledError:
                    # A cancel cannot stop the encode once the thread picked it
                    # up, and ``delete_video`` cleans up by path before this
                    # coroutine records them. Outwait the thread and remove what
                    # it wrote, so the cancellation leaves nothing behind.
                    with contextlib.suppress(Exception):
                        for path in await save_future:
                            Path(path).unlink(missing_ok=True)
                    raise
            latency = time.perf_counter() - background_start  # seconds
            metrics = output.metrics
            generation = metrics.generation if metrics is not None else 0.0
            denoise = metrics.denoise if metrics is not None else 0.0
            logger.info(
                f"Video {video_id} async-generated and encoded: "
                f"latency={latency:.3f}s generation={generation:.3f}s "
                f"denoise={denoise:.3f}s"
            )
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

        except Exception as e:
            logger.error(traceback.format_exc())
            job = await VIDEO_STORE.get(video_id)
            if job:
                job.status = "failed"
                job.completed_at = int(time.time())
                job.error = str(e)
                await VIDEO_STORE.upsert(video_id, job)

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

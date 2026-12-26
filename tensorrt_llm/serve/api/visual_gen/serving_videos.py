# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""VisualGen video-generation endpoints: ``VideoServing`` and its module helpers.

Mounted by ``tensorrt_llm.serve.api.visual_gen.api_router`` on
``app.state.visual_gen_serving_videos``.
"""

from __future__ import annotations

import asyncio
import contextlib
import errno
import json
import os
import re
import shutil
import tempfile
import time
import traceback
import uuid
from http import HTTPStatus
from pathlib import Path
from typing import TYPE_CHECKING, Callable, NoReturn, Optional, Union

from fastapi import Request
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import ValidationError
from typing_extensions import Unpack

from tensorrt_llm import _visual_gen_work_log as work_log
from tensorrt_llm.logger import logger
from tensorrt_llm.media.encoding import _resolve_batch_paths, _video_container, resolve_video_format
from tensorrt_llm.media.tensor_payload import is_tensor_format
from tensorrt_llm.serve import envs
from tensorrt_llm.serve.api.visual_gen.errors import render_visual_gen_validation_error
from tensorrt_llm.serve.api.visual_gen.metrics import (
    build_visual_gen_server_timings,
    build_visual_gen_timing_headers,
)
from tensorrt_llm.serve.api.visual_gen.protocol import (
    VideoGenerationRequest,
    VideoJob,
    VideoJobList,
)
from tensorrt_llm.serve.api.visual_gen.serving_base import (
    VisualGenBaseServing,
    VisualGenServingArgs,
)
from tensorrt_llm.serve.api.visual_gen.utils import VIDEO_STORE

if TYPE_CHECKING:
    # Type-only: importing tensorrt_llm.visual_gen at runtime would pull the
    # whole visual_gen tree into every LLM serving process.
    from tensorrt_llm.visual_gen.output import VisualGenOutput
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

# Strict integer fields of a video request. A multipart form carries them as
# text, so the parser converts integer text and leaves anything else to fail
# validation as it would in JSON.
_MULTIPART_STRICT_INT_FIELDS = ("x264_crf",)

# Job statuses that do not change again.
_ENDED_VIDEO_STATUSES = ("completed", "failed")

# The longest time, in milliseconds, that GET /v1/videos/{id} holds a request
# with the ``wait_ms`` query parameter.
_MAX_STATUS_WAIT_MS = 25_000


def _status_wait_seconds(raw_request: Request) -> float:
    """Return the hold that the ``wait_ms`` query parameter asks for, in seconds.

    The hold is zero when the parameter is absent. A value above
    ``_MAX_STATUS_WAIT_MS`` gets ``_MAX_STATUS_WAIT_MS``.

    Raises:
        ValueError: The value is not a non-negative integer.
    """
    value = raw_request.query_params.get("wait_ms")
    if value is None:
        return 0.0
    try:
        wait_ms = int(value)
    except ValueError:
        wait_ms = -1
    if wait_ms < 0:
        raise ValueError(f"wait_ms must be a non-negative integer, got {value!r}")
    return min(wait_ms, _MAX_STATUS_WAIT_MS) / 1000.0


def _resolve_tensor_only_format(fmt, extra_params, extra_param_specs):
    """Resolve ``format`` for a request whose result an encoder cannot carry.

    A pipeline marks such parameters with ``requires_tensor_output`` on their
    :class:`ExtraParamSchema` (Cosmos3 does so for ``action_mode``: a predicted
    trajectory has no representation in a video container). The rule keeps this
    route model-agnostic -- it reads the declaration, never the parameter's
    meaning. A parameter can instead declare ``tensor_output_values`` when only
    particular values require tensors (for example, latent rather than decoded output):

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
        if extra_params.get(key) is not None
        and (
            getattr(spec, "requires_tensor_output", False)
            or extra_params[key] in (getattr(spec, "tensor_output_values", None) or ())
        )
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


def _check_request_x264(
    request: VideoGenerationRequest, request_format: str, encoder_format: Optional[str]
) -> None:
    """Reject libx264 settings on a request whose output is not an MP4.

    ``request_format`` is the format after :func:`_resolve_tensor_only_format`.
    ``encoder_format`` is the format :func:`_preflight_encoder_format` resolved from it:
    ``None`` for a tensor payload, ``avi`` when ``auto`` finds no ffmpeg.
    """
    if (
        request.x264_preset is not None or request.x264_crf is not None
    ) and encoder_format != "mp4":
        raise ValueError(
            f"x264_preset and x264_crf apply to MP4 output only; this request's output is "
            f"{encoder_format or request_format!r}."
        )


def _x264_save_kwargs(request: VideoGenerationRequest) -> dict:
    """The request's libx264 settings as ``VisualGenOutput.save`` keywords."""
    return dict(x264_preset=request.x264_preset, x264_crf=request.x264_crf)


def _refuse_occupied_path(path) -> NoReturn:
    """Refuse a save whose output path is taken; only the server log names the path."""
    logger.error(f"Video output path already exists: {path}")
    raise FileExistsError("The video output file already exists; nothing was written.")


def _refuse_occupied_paths(paths: list) -> None:
    """Refuse the save before it starts when one of its final names is taken."""
    for path in paths:
        if os.path.lexists(path):
            _refuse_occupied_path(path)


def _publication_failed(error: OSError) -> NoReturn:
    """Fail a save whose staging or publication failed; only the server log names the paths.

    Called inside the handler of ``error``, so the log keeps where it came from.
    """
    logger.error(
        f"Video output could not be staged or published: {error}\n{traceback.format_exc()}"
    )
    raise OSError("The video output could not be written.") from None


# Characters that can stand right before or after a path in ffmpeg's error text.
_PATH_EDGE = "\\s'\"(),:;=\\[\\]<>`|@"


def _mask_ffmpeg_paths(message: str, stage: Path) -> str:
    """Replace the staging and temporary directories in an ffmpeg failure, in one pass.

    Only a whole directory is replaced: it starts the text or follows a space, quote, bracket or
    separator, and ends at a slash or one of those. The longest directory is tried first, and a
    label is never rewritten. A root temporary directory is left alone, since every path is
    under it.
    """
    temp = tempfile.gettempdir()
    masks = {}
    for path, mask in (
        (temp, "<temp-dir>"),
        (os.path.realpath(temp), "<temp-dir>"),
        (str(stage), "<output-dir>"),
    ):
        directory = path.rstrip(os.sep)
        if directory:
            masks[directory] = mask
    directories = "|".join(re.escape(d) for d in sorted(masks, key=len, reverse=True))
    pattern = re.compile(rf"(?<![^{_PATH_EDGE}])(?:{directories})(?=[/{_PATH_EDGE}]|$)")
    return pattern.sub(lambda match: masks[match.group(0)], message)


# ``os.link`` errors that mean the file system has no hard links, not that the name is taken.
_NO_HARD_LINK_ERRNOS = frozenset({errno.EPERM, errno.ENOTSUP, errno.EOPNOTSUPP, errno.ENOSYS})


def _unlink_if_same_file(path: Path, ours: Callable[[], os.stat_result]) -> None:
    """Remove ``path`` only while it is still the file ``ours`` stats.

    A ``path`` already gone is left so silently; one that cannot be checked is logged.
    """
    try:
        current = os.lstat(path)
    except FileNotFoundError:
        return  # already gone: nothing is left
    except OSError as e:
        logger.warning(f"Video output rollback left {path}: {e}")
        return
    try:
        if os.path.samestat(current, ours()):
            os.unlink(path)
    except OSError as e:
        if not (isinstance(e, FileNotFoundError) and e.filename == str(path)):
            logger.warning(f"Video output rollback left {path}: {e}")


def _close_logged(fd: int) -> None:
    """Close a descriptor the save opened; a failure cannot undo a publication, so it is logged."""
    try:
        os.close(fd)
    except OSError as e:
        logger.warning(f"Video output descriptor close failed: {e}")


def _publish(staged: Path, final: Path, pins: contextlib.ExitStack) -> Callable[[], os.stat_result]:
    """Publish ``staged`` as ``final`` without replacing an entry; return how to stat it later.

    Where the file system has no hard links, the name is first created exclusively and the
    staged file then replaces that reservation. If that replace fails, it is tried once more
    with the reservation closed, for a file system that refuses to replace an open file but
    allows renaming the open source; the reserved name is then known by the identity taken
    before the close. The staged file stays open in ``pins``, so its
    inode cannot be reused while a rollback may still compare against it. A batch on that path
    holds one descriptor per published file, plus one while a name is reserved; no fewer can
    keep each published file's identity until the batch commits or rolls back. A link or
    replace that took effect and still raised (a lost reply on network storage, or a replayed
    link that then found its own entry) is undone while the final name is still the staged
    file.
    """
    try:
        os.link(staged, final)
        return lambda: os.lstat(staged)
    except OSError as e:
        _unlink_if_same_file(final, lambda: os.lstat(staged))
        if isinstance(e, FileExistsError):
            _refuse_occupied_path(final)
        if e.errno not in _NO_HARD_LINK_ERRNOS:
            _publication_failed(e)
    try:
        pin = os.open(staged, os.O_RDONLY)
    except OSError as e:
        _publication_failed(e)
    pins.callback(_close_logged, pin)
    try:
        reserved = os.open(final, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        _refuse_occupied_path(final)
    except OSError as e:
        _publication_failed(e)
    closed = False
    try:
        reserved_stat = os.fstat(reserved)
        try:
            os.replace(staged, final)
        except OSError:
            _close_logged(reserved)
            closed = True
            os.replace(staged, final)
    except OSError as e:
        if closed:
            _unlink_if_same_file(final, lambda: reserved_stat)
        else:
            _unlink_if_same_file(final, lambda: os.fstat(reserved))
        _unlink_if_same_file(final, lambda: os.fstat(pin))
        _publication_failed(e)
    finally:
        if not closed:
            _close_logged(reserved)
    return lambda: os.fstat(pin)


def _save_staged(paths: list, save: Callable[[list], list]) -> list:
    """Save into a private directory, then publish each file without replacing any entry.

    ``save`` gets ``paths``' file names inside a new directory beside them, so nothing is written
    at or through a final name. :func:`_publish` then puts each file it wrote under its final
    name; a name another writer took meanwhile (a file or a link, even a dangling one) is
    refused. On any failure, the private directory is removed, and so is each final name this
    call published while it is still this call's file. A writer that swaps a final name between
    that check and the unlink, or swaps a reserved name before it is replaced (including while
    a retried replace has the reservation closed), is not guarded against. An OS error of the
    staging, the save into it or the publication reaches the client without its paths, and an
    ffmpeg failure without the staging or temporary directory, or without its reason where
    ffmpeg printed the staging directory in another form; other paths in an error from the save
    are not removed.
    """
    parent = Path(paths[0]).parent
    try:
        parent.mkdir(parents=True, exist_ok=True)
        stage = Path(tempfile.mkdtemp(prefix=".visual_gen_save_", dir=parent))
    except OSError as e:
        _publication_failed(e)
    published: list[tuple[Path, Callable[[], os.stat_result]]] = []
    try:
        # The pins are closed when this block ends, after any rollback and before the staging
        # directory is removed, so that removal has descriptors to work with.
        with contextlib.ExitStack() as pins:
            try:
                try:
                    written = save([stage / Path(p).name for p in paths])
                except OSError as e:
                    _publication_failed(e)
                except RuntimeError as e:
                    # ffmpeg's error names its output file, which is in the staging directory,
                    # and can name the encoder's temporary files. ffmpeg rewrites some characters
                    # of a path it prints, so a diagnostic that still names the staging
                    # directory after masking is withheld.
                    message = str(e)
                    if message.startswith("ffmpeg encoding failed:"):
                        masked = _mask_ffmpeg_paths(message, stage)
                        if stage.name in masked:
                            masked = "ffmpeg encoding failed; the reason is in the server log."
                        if masked != message:
                            logger.error(f"Video encode failed: {message}")
                            raise RuntimeError(masked) from None
                    raise
                for staged in written:
                    staged = Path(staged)
                    final = parent / staged.name
                    published.append((final, _publish(staged, final, pins)))
                return [final for final, _ in published]
            except BaseException:
                for final, ours in published:
                    _unlink_if_same_file(final, ours)
                raise
    finally:
        shutil.rmtree(stage, ignore_errors=True)
        if os.path.lexists(stage):
            logger.warning(f"Video output staging directory left behind: {stage}")


def _save_video_files(output: "VisualGenOutput", paths_in: list, save_kwargs: dict) -> list:
    """Encode one request's videos under new names; a taken name is refused before any encode.

    See :func:`_save_staged` for how the files are written and published.
    """
    fmt = save_kwargs.get("format")
    targets = _resolve_batch_paths(
        [str(p) for p in paths_in], len(paths_in), f".{fmt}" if fmt else ".mp4"
    )
    _refuse_occupied_paths([_video_container(p, fmt)[1] for p in targets])
    return _save_staged(paths_in, lambda staged: output.save(staged, **save_kwargs))


def _save_tensor_files(output: "VisualGenOutput", paths: list, fmt: str) -> list:
    """Write one request's tensor payloads under new names; a taken name is refused first.

    See :func:`_save_staged` for how the files are written and published.
    """
    _refuse_occupied_paths(paths)
    return _save_staged(paths, lambda staged: output.save(staged, format=fmt))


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


def _log_video_request(video_id: str, params: VisualGenParams, prompt: object) -> None:
    logger.info(f"Generating video: {video_id} with params: {params} and prompt: {prompt}")


def _log_engine_request(video_id: str, handle: "VisualGenResult") -> None:
    """Name the engine request that runs this job; the worker's per-request lines carry its id."""
    logger.info(
        work_log.format_work_record(
            work_log.REQUEST_TAG, {"job_id": video_id, "request_id": handle.request_id}
        )
    )


class VideoServing(VisualGenBaseServing):
    """Video generation endpoints (sync, async jobs, listing, metadata, content, delete)."""

    def __init__(self, **kwargs: Unpack[VisualGenServingArgs]) -> None:
        super().__init__(**kwargs)
        self.video_gen_tasks: dict[str, asyncio.Task] = {}
        # One event for each async job that has not ended. The event is set
        # when the job ends, which releases the held status requests.
        self._video_job_ended: dict[str, asyncio.Event] = {}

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
                params = await self._parse_visual_gen_params(request)
                request_format = _resolve_tensor_only_format(
                    request.format, params.extra_params, self.generator.extra_param_specs
                )
                resolved_encoder_fmt = _preflight_encoder_format(request_format)
                _check_request_x264(request, request_format, resolved_encoder_fmt)
                logger.info(
                    f"Generating video: {video_id} with params: {params} and prompt: {request.prompt}"
                )
                sync_video_start = time.perf_counter()
                # Awaited, not fire-and-forget: bad media / bad params must
                # surface as a 400 rather than a failed job.
                handle = await self._generate(request.prompt, params)
                _log_engine_request(video_id, handle)
                _release_references(params)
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
                saved_paths = _save_tensor_files(output, tensor_paths, request_format)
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
                **_x264_save_kwargs(request),
            )
            # Offload the blocking ffmpeg encode to a thread-pool executor so
            # the event loop can start the next request's diffusion while this
            # video encodes. Only overlaps when >=2 requests are in flight per
            # server (i.e. client num_workers > server count).
            saved_paths = await asyncio.get_running_loop().run_in_executor(
                None, lambda: _save_video_files(output, paths_in, _save_kwargs)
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
        the declared field types, except ``x264_crf``, which is strict: the
        parser converts a base-10 integer string to an int first, and the
        model rejects any other string. ``extra_params`` accepts a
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
                if key in _MULTIPART_STRICT_INT_FIELDS and re.fullmatch(
                    r"\s*[+-]?[0-9]+\s*", value
                ):
                    value = int(value)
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

            params = await self._parse_visual_gen_params(request)
            # Without reference media, ``generate_async`` does little work
            # before it queues the request, so it can run on the event loop.
            inline = envs.TRTLLM_VIDEO_SUBMIT_INLINE and all(
                getattr(params, field, None) is None for field in _REFERENCE_FIELDS
            )
            if not inline:
                # Synchronously validate the resolved params against the
                # loaded pipeline's extra-param specs / declared defaults
                # so unknown ``extra_params`` keys and similar engine-side
                # rejections surface as HTTP 400 here instead of becoming
                # a queued job whose background task later fails.
                from tensorrt_llm.visual_gen.params import validate_visual_gen_params

                validate_visual_gen_params(
                    params,
                    declared_defaults=self.generator.executor.default_generation_params,
                    extra_param_specs=self.generator.executor.extra_param_specs,
                    ref_slot_specs=self.generator.executor.ref_slot_specs,
                )
            request_format = _resolve_tensor_only_format(
                request.format, params.extra_params, self.generator.extra_param_specs
            )
            _check_request_x264(request, request_format, _preflight_encoder_format(request_format))

            # Awaited before the 202, so bad media / unknown extra_params are a
            # 400 rather than a queued job that later fails.
            if inline:
                # ``generate_async`` runs the same check of ``params`` before it
                # queues the request. The log line comes after the submit.
                handle = self.generator.generate_async(request.prompt, params)
                _log_video_request(video_id, params, request.prompt)
            else:
                _log_video_request(video_id, params, request.prompt)
                handle = await self._generate(request.prompt, params)
            _log_engine_request(video_id, handle)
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
            await VIDEO_STORE.upsert(video_id, video_job)
            self._video_job_ended[video_id] = asyncio.Event()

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
                saved_paths = _save_tensor_files(output, tensor_paths, request_format)
            else:
                resolved_fmt, _ = resolve_video_format(request_format)
                batch_size = output.video.shape[0] if output.video.dim() == 5 else 1
                paths_in = [self.media_storage_path / f"{video_id}_{i}" for i in range(batch_size)]
                _save_kwargs = dict(
                    format=resolved_fmt,
                    frame_rate=output.frame_rate or request.frame_rate or params.frame_rate,
                    **_x264_save_kwargs(request),
                )
                # Offload the blocking encode to a thread so the event loop
                # stays responsive during ``postprocessing`` — pollers can
                # observe the state and other requests progress meanwhile.
                save_future = asyncio.get_running_loop().run_in_executor(
                    None, lambda: _save_video_files(output, paths_in, _save_kwargs)
                )
                try:
                    saved_paths = await asyncio.shield(save_future)
                except asyncio.CancelledError:
                    # A cancel cannot stop the encode once the thread picked it
                    # up, and ``delete_video`` cleans up by path before this
                    # coroutine records them. Outwait the thread and remove what
                    # it wrote, so the cancellation leaves nothing behind.
                    try:
                        for path in await save_future:
                            Path(path).unlink(missing_ok=True)
                    except Exception:
                        pass
                    raise
            latency = time.perf_counter() - background_start  # seconds
            metrics = output.metrics
            generation = metrics.generation if metrics is not None else 0.0
            denoise = metrics.denoise if metrics is not None else 0.0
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
            # Release the held status requests before the log line is written.
            self._end_video_job(video_id)
            logger.info(
                f"Video {video_id} async-generated and encoded: "
                f"latency={latency:.3f}s generation={generation:.3f}s "
                f"denoise={denoise:.3f}s"
            )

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
        With ``wait_ms=<milliseconds>``, the response waits until the job ends or
        the time passes.
        """
        try:
            logger.info(f"Getting video metadata: {video_id}")
            try:
                wait_s = _status_wait_seconds(raw_request)
            except ValueError as e:
                return self.create_error_response(
                    str(e),
                    err_type="BadRequestError",
                    status_code=HTTPStatus.BAD_REQUEST,
                )
            # Get metadata from storage
            job = await VIDEO_STORE.get(video_id)
            ended = self._video_job_ended.get(video_id)
            if (
                wait_s > 0
                and ended is not None
                and job is not None
                and job.status not in _ENDED_VIDEO_STATUSES
            ):
                with contextlib.suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(ended.wait(), timeout=wait_s)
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
            # bare ``{vid}{ext}`` and the batch-indexed ``{vid}_0{ext}`` names.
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
                # The task may have recorded what it wrote before the cancel reached it.
                job = await VIDEO_STORE.get(video_id) or job

            # Delete only the files the job recorded writing (batch-aware), never
            # a file that was already at one of its default names.
            for video_path in job.output_paths:
                if os.path.exists(video_path):
                    os.remove(video_path)

            # Delete from store
            success = await VIDEO_STORE.pop(video_id)

            return JSONResponse(content={"deleted": success is not None})

        except Exception as e:
            logger.error(traceback.format_exc())
            # An OS error names the file it failed on; only the server log gets it.
            message = (
                "The video output file could not be deleted." if isinstance(e, OSError) else str(e)
            )
            return self.create_error_response(
                message,
                err_type="InternalServerError",
                status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
            )

    def _end_video_job(self, video_id: str) -> None:
        """Release the status requests that wait for ``video_id`` to end."""
        ended = self._video_job_ended.pop(video_id, None)
        if ended is not None:
            ended.set()

    def _on_video_task_done(self, video_id: str, task: "asyncio.Task") -> None:
        """Drop a finished background task and surface its outcome.

        Pops ``video_id`` from ``video_gen_tasks`` to bound memory growth
        and logs any unexpected exception the task raised.
        """
        # A failed or cancelled job ends here.
        self._end_video_job(video_id)
        # Pop only if the slot still points at this task — delete_video may
        # have replaced or removed it already.
        if self.video_gen_tasks.get(video_id) is task:
            self.video_gen_tasks.pop(video_id, None)
        if task.cancelled():
            return
        exc = task.exception()
        if exc is not None:
            logger.error(f"Background video generation task for {video_id} failed: {exc!r}")

# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Generic I/O interfaces for the supported multimodal modalities."""

import asyncio
import base64
import copy
import errno
import functools
import ipaddress
import math
import os
import socket
import sys
import tempfile
import threading
from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import Executor, ProcessPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar, copy_context
from io import BytesIO
from pathlib import Path
from stat import S_ISREG
from types import MappingProxyType
from typing import (
    TYPE_CHECKING,
    Any,
    BinaryIO,
    ClassVar,
    Dict,
    Generic,
    List,
    Mapping,
    Optional,
    Protocol,
    Tuple,
    Type,
    TypeVar,
    Union,
)
from urllib.parse import unquote, urljoin, urlparse

import aiohttp
import numpy as np
import requests
import soundfile
import torch
import urllib3
import urllib3.connection
import urllib3.exceptions
import urllib3.util.connection
from blake3 import blake3
from packaging.version import Version
from PIL import Image
from requests.adapters import HTTPAdapter
from typing_extensions import Self

from tensorrt_llm.inputs.media_budget import (
    _decoded_audio_data_bytes,
    _decoded_image_bytes,
    _DecodedMediaReservation,
)
from tensorrt_llm.inputs.multimodal_data import (
    AudioData,
    ImageData,
    MediaModality,
    MultimodalHasher,
    VideoData,
)
from tensorrt_llm.inputs.video import (
    _EncodedVideoFramePlan,
    uniform_video_frame_indices,
    validate_video_frame_indices,
    video_frame_budget,
)
from tensorrt_llm.logger import logger
from tensorrt_llm.metrics.perf_utils import (
    _record_input_processing,
    _start_input_processing,
    _time_input_processing,
)

if TYPE_CHECKING:
    import cv2


class MediaFetchError(RuntimeError):
    """A transient failure while fetching remote media."""


class _DecodedMemoryReservation(Protocol):
    def check_cancelled(self) -> None: ...

    def shrink(self, retained_bytes: int) -> None: ...

    def commit(self, retained_bytes: int) -> None: ...

    def release(self) -> None: ...


_DecodedMemoryReserver = Callable[[int, int], _DecodedMemoryReservation]
VideoFrameSelector = Callable[[int, float, int], list[int]]


def _cancel_decode(reservation: _DecodedMemoryReservation | None) -> None:
    # The traceback may keep buffers alive. Stop sibling allocations before
    # returning the reservation, even if the event loop has not seen the error.
    if isinstance(reservation, _DecodedMediaReservation):
        reservation.cancel()


def _abort_decode(reservation: _DecodedMemoryReservation | None) -> None:
    _cancel_decode(reservation)
    if reservation is not None:
        reservation.release()


def _decoded_video_bytes(video: Any) -> int:
    """Return bytes retained by decoded video frames and optional audio."""
    if not isinstance(video, VideoData):
        raise TypeError(f"unsupported decoded video type: {type(video).__name__}")

    if isinstance(video.frames, np.ndarray):
        total = video.frames.nbytes
    elif isinstance(video.frames, list):
        total = 0
        for frame in video.frames:
            if isinstance(frame, torch.Tensor):
                total += frame.numel() * frame.element_size()
            elif isinstance(frame, np.ndarray):
                total += frame.nbytes
            elif isinstance(frame, Image.Image):
                total += frame.width * frame.height * len(frame.getbands())
            else:
                raise TypeError(f"unsupported decoded video frame type: {type(frame).__name__}")
    else:
        raise TypeError(f"unsupported decoded video frames type: {type(video.frames).__name__}")

    if video.audio is not None:
        total += _decoded_audio_data_bytes(video.audio)
    return total


def rgba_to_rgb(
    image: Image.Image, background_color: Union[tuple[int, int, int], list[int]] = (255, 255, 255)
) -> Image.Image:
    """Convert an RGBA image to RGB with filled background color.

    Uses white (255, 255, 255) as the default background color because:
    1. It's the most neutral and commonly expected background for images
    2. Maintains backward compatibility with existing code
    """
    if image.mode != "RGBA":
        raise ValueError(f"Expected image mode to be 'RGBA', but got '{image.mode}'")
    converted = Image.new("RGB", image.size, background_color)
    converted.paste(image, mask=image.getchannel("A"))
    return converted


def convert_image_mode(image: Image.Image, to_mode: str) -> Image.Image:
    """Convert image to specified mode with proper handling of RGBA to RGB conversion."""
    if image.mode == to_mode:
        return image
    elif image.mode == "RGBA" and to_mode == "RGB":
        return rgba_to_rgb(image)
    else:
        return image.convert(to_mode)


# Output representations supported by `ImageMediaIO`:
# `"pt"` -> `torch.Tensor`, `"np"` -> uint8 HWC `numpy.ndarray`,
# `"pil"` -> `PIL.Image.Image`.
_SUPPORTED_IMAGE_FORMATS = ("pt", "np", "pil")

# Output representations supported by `VideoMediaIO`. See
# `_load_video_by_cv2` for the per-format contract.
_SUPPORTED_VIDEO_FORMATS = ("pt", "np", "pil")

# One aiohttp session per event loop. Media loading can run on multiple live
# loops in one process. Live sessions must only be used and closed from their
# owning loop; closed-loop entries are disposed on the next lookup.
_aiohttp_sessions: dict[asyncio.AbstractEventLoop, aiohttp.ClientSession] = {}
_aiohttp_sessions_lock = threading.Lock()


async def _get_aiohttp_session() -> aiohttp.ClientSession:
    """Return the aiohttp session owned by the current event loop."""
    current_loop = asyncio.get_running_loop()
    with _aiohttp_sessions_lock:
        stale_sessions = [
            _aiohttp_sessions.pop(loop) for loop in list(_aiohttp_sessions) if loop.is_closed()
        ]
        session = _aiohttp_sessions.get(current_loop)
        if session is None or session.closed:
            connector = aiohttp.TCPConnector(resolver=_ValidatingResolver())
            session = aiohttp.ClientSession(connector=connector)
            _aiohttp_sessions[current_loop] = session
    for stale_session in stale_sessions:
        await stale_session.close()
    return session


async def _close_aiohttp_session() -> None:
    """Close and forget the media session owned by the current event loop."""
    current_loop = asyncio.get_running_loop()
    with _aiohttp_sessions_lock:
        session = _aiohttp_sessions.pop(current_loop, None)
    if session is not None and not session.closed:
        await session.close()


# Maximum allowed response size and encoded video input size (200 MiB).
_MAX_RESPONSE_BYTES = 200 * 1024 * 1024

# Chunk size used while enforcing the response size cap.
_RESPONSE_CHUNK_BYTES = 1024 * 1024

# Maximum number of redirects allowed for remote fetches.
_MAX_REDIRECTS = 5

# Maximum number of decoded audio samples (frames x channels) per audio input.
# Compressed formats such as FLAC can expand a few hundred kilobytes into
# gigabytes of samples, so decoded audio needs its own limit. The value is the
# sample count of _MAX_RESPONSE_BYTES of 16-bit PCM, about 100 Mi samples, or
# 400 MiB as float32.
_MAX_AUDIO_SAMPLES = _MAX_RESPONSE_BYTES // 2
_AUDIO_DTYPE = np.dtype(np.float32)

# Frame count that libsndfile reports when a file does not state its length,
# such as a FLAC stream whose STREAMINFO total is 0.
_SF_UNKNOWN_FRAMES = 2**63 - 1

_REDIRECT_STATUSES = (301, 302, 303, 307, 308)

# Opt-in switch relaxing the requirement that media URLs resolve to global
# (public) IP addresses. Set TRTLLM_MEDIA_ALLOW_PRIVATE_URLS=1 to allow
# http(s) media URLs that resolve to private, loopback, or link-local
# addresses — needed for airgapped / intranet deployments where media is
# served from hosts that have no public address. Default OFF: with the
# switch unset, non-global addresses are rejected as SSRF protection.
# Enabling it lets clients steer server-side fetches at internal services
# (including cloud metadata endpoints), so only set it when every client
# of the server is trusted or egress is filtered at the network level.
# Multicast addresses are rejected either way. Read per call so tests and
# long-lived processes observe changes without re-import.
_ALLOW_PRIVATE_URLS_ENV = "TRTLLM_MEDIA_ALLOW_PRIVATE_URLS"


def _allow_private_urls() -> bool:
    if os.environ.get(_ALLOW_PRIVATE_URLS_ENV, "0") != "1":
        return False
    logger.warning_once(
        f"{_ALLOW_PRIVATE_URLS_ENV}=1: media URLs resolving to private/loopback "
        "addresses are allowed; server-side SSRF protection for media fetches "
        "is relaxed.",
        key="media_allow_private_urls",
    )
    return True


def _validate_resolved_address(address: str) -> None:
    try:
        ip = ipaddress.ip_address(address)
    except ValueError as exc:
        raise MediaFetchError(f"DNS resolver returned an invalid address: {address!r}") from exc
    if ip.is_multicast:
        raise RuntimeError(f"URL resolves to a multicast address ({ip})")
    if not ip.is_global and not _allow_private_urls():
        raise RuntimeError(
            f"URL resolves to a non-public address ({ip}); set "
            f"{_ALLOW_PRIVATE_URLS_ENV}=1 to allow private media URLs "
            f"in trusted network environments"
        )


def _dns_resolution_error(host: str, error: OSError) -> RuntimeError:
    if isinstance(error, socket.gaierror) and error.errno == socket.EAI_AGAIN:
        return MediaFetchError(f"Could not resolve hostname {host!r}")
    return RuntimeError(f"Could not resolve hostname {host!r}")


class _ValidatingResolver(aiohttp.abc.AbstractResolver):
    """Reject unsafe addresses in the DNS result used by the TCP connector."""

    def __init__(self) -> None:
        self._resolver = aiohttp.DefaultResolver()

    async def resolve(
        self, host: str, port: int = 0, family: int = socket.AF_INET
    ) -> List[Dict[str, Any]]:
        try:
            addresses = await self._resolver.resolve(host, port, family)
        except OSError as exc:
            raise _dns_resolution_error(host, exc) from exc
        for address in addresses:
            _validate_resolved_address(address["host"])
        return addresses

    async def close(self) -> None:
        await self._resolver.close()


def _open_validated_connection(conn: urllib3.connection.HTTPConnection) -> socket.socket:
    """Resolve target addresses, validate every IP, and connect directly."""
    host = getattr(conn, "_dns_host", conn.host)
    if host.startswith("["):
        host = host.strip("[]")

    try:
        host.encode("idna")
    except UnicodeError:
        raise urllib3.exceptions.LocationParseError(f"'{host}', label empty or too long") from None

    family = urllib3.util.connection.allowed_gai_family()
    try:
        infos = socket.getaddrinfo(host, conn.port, family, socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise _dns_resolution_error(host, exc) from exc

    if not infos:
        raise urllib3.exceptions.NewConnectionError(
            conn, "Failed to establish a new connection: getaddrinfo returns an empty list"
        )

    for _af, _socktype, _proto, _canonname, sockaddr in infos:
        _validate_resolved_address(str(sockaddr[0]))

    err: Optional[OSError] = None
    connected_sock: Optional[socket.socket] = None
    try:
        for af, socktype, proto, _canonname, sockaddr in infos:
            sock: Optional[socket.socket] = None
            try:
                sock = socket.socket(af, socktype, proto)
                if conn.socket_options is not None:
                    for opt in conn.socket_options:
                        sock.setsockopt(*opt)
                if conn.timeout is None or isinstance(conn.timeout, (int, float)):
                    sock.settimeout(conn.timeout)
                if conn.source_address:
                    sock.bind(conn.source_address)
                sock.connect(sockaddr)
                connected_sock = sock
                break
            except OSError as exc:
                err = exc
                if sock is not None:
                    sock.close()

        if connected_sock is not None:
            err = None
            sys.audit("http.client.connect", conn, conn.host, conn.port)
            return connected_sock

        if isinstance(err, TimeoutError):
            raise urllib3.exceptions.ConnectTimeoutError(
                conn,
                f"Connection to {conn.host} timed out. (connect timeout={conn.timeout})",
            ) from err
        raise urllib3.exceptions.NewConnectionError(
            conn,
            f"Failed to establish a new connection: {err}",
        ) from err
    finally:
        err = None


class _ValidatingHTTPConnection(urllib3.connection.HTTPConnection):
    """HTTP connection that validates resolved IP addresses before connect."""

    def _new_conn(self) -> socket.socket:
        return _open_validated_connection(self)


class _ValidatingHTTPSConnection(urllib3.connection.HTTPSConnection):
    """HTTPS connection that validates resolved IP addresses before connect."""

    def _new_conn(self) -> socket.socket:
        return _open_validated_connection(self)


class _ValidatingHTTPConnectionPool(urllib3.HTTPConnectionPool):
    ConnectionCls = _ValidatingHTTPConnection


class _ValidatingHTTPSConnectionPool(urllib3.HTTPSConnectionPool):
    ConnectionCls = _ValidatingHTTPSConnection


class _ValidatingConnectionAdapter(HTTPAdapter):
    """HTTPAdapter whose direct pools validate resolved IP addresses before connect."""

    def init_poolmanager(
        self,
        connections: int,
        maxsize: int,
        block: bool = False,
        **pool_kwargs: Any,
    ) -> None:
        super().init_poolmanager(connections, maxsize, block=block, **pool_kwargs)
        self.poolmanager.pool_classes_by_scheme = {
            "http": _ValidatingHTTPConnectionPool,
            "https": _ValidatingHTTPSConnectionPool,
        }


def _validate_url(url: str) -> None:
    """Validate that *url* points to a public, non-internal HTTP(S) resource.

    Raises ``RuntimeError`` for URLs that target non-global addresses or that
    use a scheme other than http / https. Setting
    ``TRTLLM_MEDIA_ALLOW_PRIVATE_URLS=1`` skips the non-global-address
    rejection (scheme, hostname, and multicast checks still apply); see
    ``_ALLOW_PRIVATE_URLS_ENV`` above for the security tradeoff.

    Backslashes are always rejected because the validator and HTTP client can
    interpret the URL authority differently.

    Direct synchronous fetches and async fetches repeat the address check
    before opening their TCP connection, so the connected address always
    passes validation.
    """
    if "\\" in url:
        raise RuntimeError("Backslashes are not allowed in media URLs")
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise RuntimeError(f"Only http and https URLs are allowed, got: {parsed.scheme!r}")

    hostname = parsed.hostname
    if not hostname:
        raise RuntimeError("URL has no hostname")

    # Resolve to IP and check address range.
    try:
        infos = socket.getaddrinfo(hostname, None, proto=socket.IPPROTO_TCP)
    except socket.gaierror as exc:
        raise _dns_resolution_error(hostname, exc) from exc

    for _family, _type, _proto, _canon, sockaddr in infos:
        _validate_resolved_address(sockaddr[0])


def _buffer_requests_response(resp: "requests.Response") -> "requests.Response":
    """Read a requests response with a hard size limit."""
    content = BytesIO()
    total = 0
    try:
        for chunk in resp.iter_content(chunk_size=_RESPONSE_CHUNK_BYTES):
            if not chunk:
                continue
            total += len(chunk)
            if total > _MAX_RESPONSE_BYTES:
                raise RuntimeError("Response exceeds maximum allowed size")
            content.write(chunk)
    except Exception:
        resp.close()
        raise

    data = content.getvalue()
    resp._content = data
    resp.raw = BytesIO(data)
    return resp


def _safe_request_get(url: str, *, stream: bool = False, timeout: int = 30) -> "requests.Response":
    """``requests.get`` wrapper that validates URLs and bounds response size."""
    del stream  # Kept for API compatibility; responses are always bounded.

    current_url = url
    _validate_url(current_url)

    for redirect_count in range(_MAX_REDIRECTS + 1):
        with requests.Session() as session:
            session.mount("https://", _ValidatingConnectionAdapter())
            session.mount("http://", _ValidatingConnectionAdapter())
            resp = session.get(
                current_url,
                stream=True,
                timeout=timeout,
                allow_redirects=False,
            )
            if resp.status_code not in _REDIRECT_STATUSES:
                try:
                    resp.raise_for_status()
                except Exception:
                    resp.close()
                    raise
                return _buffer_requests_response(resp)

            if redirect_count == _MAX_REDIRECTS:
                resp.close()
                raise RuntimeError("Too many redirects")

            redirect_url = resp.headers.get("Location", "")
            next_url = urljoin(current_url, redirect_url)
            resp.close()

        _validate_url(next_url)
        current_url = next_url

    raise RuntimeError("Too many redirects")


async def _read_aiohttp_content(response: aiohttp.ClientResponse) -> bytes:
    """Read an aiohttp response to EOF with a hard size limit."""
    content = BytesIO()
    total = 0
    while True:
        chunk = await response.content.read(_RESPONSE_CHUNK_BYTES)
        if not chunk:
            return content.getvalue()
        total += len(chunk)
        if total > _MAX_RESPONSE_BYTES:
            raise RuntimeError("Response exceeds maximum allowed size")
        content.write(chunk)


async def _safe_aiohttp_get(
    url: str, timeout_sec: int = 30, *, session: Optional[aiohttp.ClientSession] = None
) -> bytes:
    """Aiohttp GET wrapper that validates every redirect hop before following."""
    await asyncio.to_thread(_validate_url, url)
    timeout = aiohttp.ClientTimeout(total=timeout_sec)
    if session is None:
        session = await _get_aiohttp_session()
    current_url = url
    for _ in range(_MAX_REDIRECTS + 1):
        try:
            async with session.get(current_url, timeout=timeout, allow_redirects=False) as response:
                if response.status in _REDIRECT_STATUSES:
                    redirect_url = response.headers.get("Location", "")
                    current_url = urljoin(current_url, redirect_url)
                    await asyncio.to_thread(_validate_url, current_url)
                    continue
                maybe_coro = response.raise_for_status()
                if asyncio.iscoroutine(maybe_coro):
                    await maybe_coro
                return await _read_aiohttp_content(response)
        except MediaFetchError:
            raise
        except aiohttp.ClientResponseError as error:
            if error.status in (408, 429) or error.status >= 500:
                raise MediaFetchError(
                    f"remote media server returned HTTP {error.status}"
                ) from error
            raise
        except (aiohttp.InvalidURL, aiohttp.ClientSSLError):
            raise
        except (aiohttp.ClientError, asyncio.TimeoutError) as error:
            raise MediaFetchError(f"remote media fetch failed: {error}") from error
    raise RuntimeError("Too many redirects")


def _load_and_convert_image(image, reserver: _DecodedMemoryReserver | None = None):
    image = Image.open(image)
    if reserver is None:
        image.load()
        return convert_image_mode(image, "RGB")

    pixels = image.width * image.height
    rgb_bytes = pixels * 3
    peak_bytes = 2 * rgb_bytes
    if image.mode in ("RGBA", "F"):
        # A four-byte source, the RGB result and an alpha mask or grayscale intermediate.
        peak_bytes = 8 * pixels
    elif image.mode == "I" or (image.mode != "RGB" and len(image.getbands()) == 4):
        peak_bytes = 7 * pixels
    reservation = reserver(peak_bytes, rgb_bytes)
    try:
        image.load()
        reservation.check_cancelled()
        actual = image.width * image.height * 3
        if actual > rgb_bytes:
            raise ValueError(
                f"Decoded RGB image requires {actual} bytes, exceeding the header allocation of {rgb_bytes} bytes"
            )
        result = convert_image_mode(image, "RGB")
        reservation.commit(actual if result is image else _decoded_image_bytes(result))
        return result
    except BaseException:
        _abort_decode(reservation)
        raise


def _jpeg_frame_header(data: bytes) -> Optional[Tuple[int, int, int, int]]:
    """Return ``(precision, height, width, components)`` of a common JPEG frame.

    Only accepts the APPn, COM, DQT, DHT, and DRI segments that may precede a
    baseline, extended, or progressive Huffman frame header. Any other layout
    returns ``None`` so that Pillow keeps handling it.
    """
    if data[:2] != b"\xff\xd8":
        return None
    pos = 2
    while pos + 4 <= len(data):
        if data[pos] != 0xFF:
            return None
        marker = data[pos + 1]
        if marker == 0xFF:  # Fill byte before a marker.
            pos += 1
            continue
        length = int.from_bytes(data[pos + 2 : pos + 4], "big")
        if marker in (0xC0, 0xC1, 0xC2):  # SOF0/SOF1/SOF2 (baseline, extended, progressive).
            if length < 8 or pos + 10 > len(data):
                return None
            return (
                data[pos + 4],
                int.from_bytes(data[pos + 5 : pos + 7], "big"),
                int.from_bytes(data[pos + 7 : pos + 9], "big"),
                data[pos + 9],
            )
        # APP0-APP15, DHT, DQT, DRI, COM.
        if length < 2 or not (0xE0 <= marker <= 0xEF or marker in (0xC4, 0xDB, 0xDD, 0xFE)):
            return None
        pos += 2 + length
    return None


def _decode_jpeg_image(data: bytes) -> Optional[torch.Tensor]:
    """Decode an 8-bit RGB or grayscale JPEG to a uint8 RGB ``(3, H, W)`` tensor.

    torchvision decodes straight into a tensor, and `_jpeg_frame_header`
    stands in for a Pillow header parse, which would hold the GIL. Like the
    Pillow path, EXIF orientation is not applied.

    Returns ``None`` for every other input, including images larger than
    ``Image.MAX_IMAGE_PIXELS``, so the caller keeps the Pillow path and its
    decompression-bomb check.
    """
    header = _jpeg_frame_header(data)
    if header is None:
        return None
    precision, height, width, components = header
    max_pixels = Image.MAX_IMAGE_PIXELS
    if (
        precision != 8
        or components not in (1, 3)
        or height == 0
        or width == 0
        or (max_pixels is not None and height * width > max_pixels)
    ):
        return None

    from torchvision.io import ImageReadMode, decode_image

    try:
        decoded = decode_image(
            torch.frombuffer(bytearray(data), dtype=torch.uint8),
            mode=ImageReadMode.UNCHANGED,
            apply_exif_orientation=False,
        )
    except RuntimeError:
        # Let Pillow decode the input or raise its usual error.
        return None
    if decoded.shape[0] != components:
        return None
    return decoded.expand(3, -1, -1) if components == 1 else decoded


def _audio_frame_to_array(frame, mono: bool) -> np.ndarray:
    """Convert a PyAV audio frame to a NumPy array, averaging channels if mono."""
    chunk = frame.to_ndarray()
    if mono and chunk.ndim > 1:
        chunk = chunk.mean(axis=0)
    return chunk


def extract_audio_from_video(
    source: Union[str, BytesIO],
    *,
    sr: Optional[float] = None,
    mono: bool = True,
    decoded_memory_reserver: Optional[_DecodedMemoryReserver] = None,
) -> Tuple[np.ndarray, int]:
    """Extract the audio track from a video file using PyAV.

    Args:
        source: File path, URL, or BytesIO containing the video.
        sr: Target sample rate. If `None`, the native sample rate is kept.
        mono: If `True` (default), average channels to produce a mono waveform.
        decoded_memory_reserver: Shared budget for retained chunks and the final
            concatenation buffer. Codec and resampler working memory is excluded.

    Returns:
        `(waveform, sample_rate)` where *waveform* is a 1-D float32
        NumPy array and *sample_rate* is an integer in Hz.

    Raises:
        ValueError: If the video has no audio stream or the data is corrupt.
    """
    if os.environ.get("TRTLLM_ENABLE_PYAV", "0") != "1":
        raise RuntimeError(
            "PyAV is required for audio extraction from video. "
            "Set the environment variable TRTLLM_ENABLE_PYAV=1 to enable it."
        )
    try:
        import av
    except ImportError:
        raise ImportError("PyAV is required for audio extraction from video but is not installed.")

    chunks: List[np.ndarray] = []
    reservations: List[Tuple[_DecodedMemoryReservation, int]] = []
    concatenation_reservation: Optional[_DecodedMemoryReservation] = None

    def append_frame(frame) -> None:
        retained_bytes = None
        if decoded_memory_reserver is not None:
            channels = 1 if mono else len(frame.layout.channels)
            retained_bytes = frame.samples * channels * np.dtype(np.float32).itemsize
            reservation = decoded_memory_reserver(retained_bytes, retained_bytes)
            reservations.append((reservation, retained_bytes))
        chunk = _audio_frame_to_array(frame, mono)
        if retained_bytes is not None and (
            chunk.dtype != np.float32 or chunk.nbytes != retained_bytes
        ):
            raise ValueError("Decoded audio chunk does not match its float32 reservation")
        chunks.append(chunk)

    try:
        try:
            with av.open(source) as container:
                if not container.streams.audio:
                    raise ValueError("No audio stream found in the video.")
                stream = container.streams.audio[0]
                stream.thread_type = "AUTO"
                native_sr = stream.rate
                target_sr = int(sr) if sr is not None else native_sr

                target_layout = "mono" if mono else stream.layout.name
                needs_resampling = (
                    not math.isclose(float(target_sr), float(native_sr), rel_tol=0.0, abs_tol=1e-6)
                    or stream.format.name != "fltp"
                    or stream.layout.name != target_layout
                )
                resampler = (
                    av.AudioResampler(
                        format="fltp",
                        layout=target_layout,
                        rate=target_sr,
                    )
                    if needs_resampling
                    else None
                )
                for frame in container.decode(stream):
                    if needs_resampling:
                        for out_frame in resampler.resample(frame):
                            append_frame(out_frame)
                    else:
                        append_frame(frame)
        except ValueError:
            raise
        except Exception as e:
            raise ValueError(
                "Invalid or corrupted video data when extracting audio. "
                "Ensure the input is a valid video file."
            ) from e

        if not chunks:
            raise ValueError("No audio frames decoded from the video.")

        if decoded_memory_reserver is not None:
            concatenation_reservation = decoded_memory_reserver(
                sum(chunk.nbytes for chunk in chunks), 0
            )
        audio = np.concatenate(chunks, axis=-1).astype(np.float32, copy=False)
        chunks.clear()
        if concatenation_reservation is not None:
            concatenation_reservation.release()
            concatenation_reservation = None
        # The waveform replaces the chunks without changing retained-byte ownership.
        for reservation, retained_bytes in reservations:
            reservation.commit(retained_bytes)

        return audio, target_sr
    except BaseException:
        if reservations:
            _cancel_decode(reservations[-1][0])
        raise
    finally:
        chunks.clear()
        if concatenation_reservation is not None:
            concatenation_reservation.release()
        for reservation, _ in reservations:
            reservation.release()


def _get_cv2():
    """Import OpenCV on demand for the optional cv2-backed video decode path."""
    try:
        import cv2
    except ImportError as exc:
        raise ImportError(
            "OpenCV (cv2) is required for video decoding but is not installed. "
            "Install it with `pip install opencv-python-headless`."
        ) from exc
    return cv2


# --- Reference-payload classification ----------------------------------------
# The serve boundary routes a metadata-free reference payload (JSON base64
# carries no filename or MIME type; multipart metadata is client-typed) to the
# image or video slot by its container signature. Routing only, never
# acceptance: for both modalities the worker's decoder is what accepts, and
# its failure is reported as a client error. So the signature can never
# disagree with what actually decodes, and the boundary never spends a full
# decode — on an async request path — to answer a routing question.


# ISO-BMFF brands that mark a still image or image sequence (HEIF/AVIF/AVC
# image). `ftyp` identifies the ISO-BMFF *family*, not video — HEIC photos
# (the iOS camera default) share it with MP4 — so these are split out and
# rejected at the boundary instead of being sent to a video decoder that
# cannot use them.
#
# Deliberately NOT an exhaustive image registry: an unfamiliar ISO-BMFF
# still-image brand simply stays a video candidate and gets a 400 from the
# worker's decoder, which is safe. Registered names per MP4RA
# (https://mp4ra.org/registered-types/brands).
_ISOBMFF_IMAGE_BRANDS = frozenset(
    {
        b"mif1",
        b"mif2",
        b"msf1",  # MIAF image / image sequence
        b"heic",
        b"heix",
        b"heim",
        b"heis",  # HEVC image
        b"hevc",
        b"hevx",
        b"hevm",
        b"hevs",  # HEVC image sequence
        b"avif",
        b"avis",  # AVIF image / sequence
        b"avci",
        b"avcs",  # AVC image / sequence
    }
)

# ISO-BMFF audio: an `.m4a` is an MP4 whose brand says audio-only. Without
# these it falls through to the video default, which is how an audio file ends
# up classified as video.
_ISOBMFF_AUDIO_BRANDS = frozenset(
    {
        b"M4A ",
        b"M4B ",  # iTunes audio / audiobook
        b"F4A ",
        b"F4B ",  # Flash audio / audiobook
    }
)

# Work bound, not a format rule. The declared box size is client-controlled,
# so without a ceiling the scan below costs O(payload): 1.6 s of interpreter
# time for a 64 MB buffer, on the serving event loop. This admits 1020
# compatible brands against a registry holding a few hundred in total, so no
# encoder output comes near it; real boxes are tens of bytes.
_MAX_FTYP_BOX_BYTES = 4096


def _read_isobmff_box(reader: BinaryIO, end: int) -> tuple[bytes, int, int] | None:
    """Read a box header at the current offset within its parent extent."""
    start = reader.tell()
    if end - start < 8:
        return None
    header = reader.read(8)
    if len(header) != 8:
        return None
    size = int.from_bytes(header[:4], "big")
    if size == 1:
        if end - start < 16:
            return None
        extended_size = reader.read(8)
        if len(extended_size) != 8:
            return None
        size = int.from_bytes(extended_size, "big")
    elif size == 0:
        size = end - start
    payload_start = reader.tell()
    box_end = start + size
    if not payload_start <= box_end <= end:
        return None
    return header[4:], payload_start, box_end


def _isobmff_brands(data) -> Optional[frozenset]:
    """Brands declared by a leading ``ftyp`` box, or ``None`` if undeterminable.

    Layout per ISO/IEC 14496-12 — ``size`` [0:4], ``'ftyp'`` [4:8], then::

        normal    major [8:12]   minor [12:16]  compatible from 16
        size == 1 largesize [8:16], major [16:20], minor [20:24], compat from 24

    ``None`` means "do not classify" and callers must treat the payload as
    unrecognized rather than assuming video: the box is malformed, extends
    past the payload, or exceeds the scan bound, and a partial scan could
    miss an image brand late in the compatible-brand list.
    """
    buf = bytes(data[:_MAX_FTYP_BOX_BYTES])
    box = _read_isobmff_box(BytesIO(buf), len(data))
    if box is None or box[2] > _MAX_FTYP_BOX_BYTES:
        return None
    _, brands_at, box_end = box
    # `FileTypeBox` is a major brand plus a mandatory `minor_version`,
    # followed by whole compatible brands. A short or misaligned box is
    # malformed; reject it rather than rounding down to what parses.
    if box_end < brands_at + 8 or (box_end - brands_at) % 4:
        return None

    brands = {buf[brands_at : brands_at + 4]}
    # Skip the 4-byte minor_version between the major and compatible brands.
    for off in range(brands_at + 8, box_end - 3, 4):
        brands.add(buf[off : off + 4])
    return frozenset(brands)


def is_isobmff_image_bytes(data) -> bool:
    """True when the payload is an ISO-BMFF still image (HEIF/AVIF/AVC image).

    Lets the boundary say "this format is unsupported, convert it" instead of
    "this file is corrupt" — the payload is perfectly valid, we just do not
    decode it.
    """
    if bytes(data[4:8]) != b"ftyp":
        return False
    brands = _isobmff_brands(data)
    return bool(brands and brands & _ISOBMFF_IMAGE_BRANDS)


def sniff_media_kind(data) -> Optional[str]:
    """Classify a reference payload by container signature.

    Returns ``"image"`` (PNG/JPEG, or an ISO-BMFF still-image brand such as
    HEIF/AVIF), ``"video"`` (other ISO-BMFF/MP4 family, or AVI), or ``None``
    for anything unrecognized.
    """
    header = bytes(data[:12])
    if header.startswith(b"\x89PNG\r\n\x1a\n") or header.startswith(b"\xff\xd8\xff"):
        return "image"
    if header[4:8] == b"ftyp":
        brands = _isobmff_brands(data)
        if not brands:
            # Box unreadable (truncated / malformed / past the work bound):
            # classify nothing rather than defaulting to video on a partial scan.
            return None
        # AVIF requires `avif`/`avis` among the *compatible* brands, so the
        # major brand alone is not sufficient to identify still images.
        if brands & _ISOBMFF_IMAGE_BRANDS:
            return "image"
        if brands & _ISOBMFF_AUDIO_BRANDS:
            return "audio"
        return "video"
    if header.startswith(b"RIFF"):
        # RIFF carries both; the form type at [8:12] is what separates them.
        if header[8:12] == b"AVI ":
            return "video"
        if header[8:12] == b"WAVE":
            return "audio"
        return None
    if header.startswith(b"OggS") or header.startswith(b"fLaC") or header.startswith(b"ID3"):
        return "audio"
    if _is_mpeg_audio_sync(header):
        return "audio"
    return None


def _is_mpeg_audio_sync(header: bytes) -> bool:
    """True for a bare MPEG audio / ADTS AAC frame — an MP3 with no ID3 tag.

    The sync word is eleven set bits, so the second byte carries three bits of
    version/layer alongside it; matching the mask rather than a byte list keeps
    every MPEG-1/2/2.5 layer and ADTS variant in scope.
    """
    return len(header) >= 2 and header[0] == 0xFF and (header[1] & 0xE0) == 0xE0


def _select_cv2_stream_buffered_backend() -> Optional[int]:
    """Return a VideoCapture backend that can read from a Python `BytesIO`.

    Returns `None` if no such backend is available in this OpenCV build —
    the caller falls back to the tempfile path. The `videoio_registry`
    stream-buffered API was introduced in OpenCV 4.13.0, so older builds
    are gated out by a version check.

    Plugin-provided backends must implement the stream-buffered API at
    version 1.2+; older plugins exist that load fine but crash on stream
    open. Built-in backends (the FFMPEG path in the PyPI wheels) are always
    safe to use.
    """
    cv2 = _get_cv2()

    # The stream-buffered API was introduced in OpenCV 4.13.0. Older builds
    # don't have `cv2.videoio_registry.getStreamBufferedBackends`, so signal
    # "no usable backend" and let the caller fall back to the tempfile path.
    if Version(cv2.__version__) < Version("4.13.0"):
        return None

    vr = cv2.videoio_registry

    # `getStreamBufferedBackends()` enumerates every backend in this OpenCV
    # build that *claims* to support stream-buffered reads. We filter that
    # list down to one that's safe to use:
    #   1. `hasBackend(backend)` — the backend's shared library is actually
    #      loadable in this process (a backend can be enumerated by the
    #      registry but missing at link time on a stripped build).
    #   2. For plugin (non-built-in) backends, check the plugin's announced
    #      stream-buffered API/ABI version. Plugins reporting ABI<1 or
    #      (ABI==1, API<2) load fine but segfault on stream open in the
    #      wild — skip them. Built-in backends (FFMPEG in the PyPI wheels)
    #      have no plugin-version concept and are always safe.
    # The first surviving backend is returned. Order is OpenCV's preference.
    for backend in vr.getStreamBufferedBackends():
        if not vr.hasBackend(backend):
            continue
        if not vr.isBackendBuiltIn(backend):
            _, abi, api = vr.getStreamBufferedBackendPluginVersion(backend)
            if abi < 1 or (abi == 1 and api < 2):
                continue
        return backend
    return None


# Prefer /dev/shm (tmpfs, RAM-backed) over the system tempdir to avoid a disk
# round-trip; falls back to `None` (system default) when unavailable. Only
# consumed as the `dir=` argument to `tempfile.NamedTemporaryFile`, so the
# B108 predictable-path concern does not apply.
_VIDEO_TEMPFILE_DIR: Optional[str] = (  # nosec B108
    "/dev/shm"  # nosec B108
    if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK)  # nosec B108
    else None
)


# A keyframe seek pays off only when it skips a long run of decodes. Shorter
# gaps are cheaper to decode through than to restart from a keyframe.
_VIDEO_SEEK_MIN_SKIP_FRAMES = 64
# Require the estimated decode work to fit within this fraction of a sequential scan.
_VIDEO_SEEK_MAX_DECODE_RATIO = 0.5
# Only box headers, bounded index tables and, in the listed sync samples, the
# leading NAL unit headers and the parameter sets among them are read. An 8 MiB
# `ctts` table with one entry per frame can describe over 9 hours at 30 fps.
_ISO_MAX_BOXES = 4096
_ISO_MAX_TABLE_BYTES = 8 * 1024 * 1024
# Parameter sets, SEI and delimiters precede the first slice of a sample.
_ISO_MAX_LEADING_NAL_UNITS = 16
# The SPS and PPS units of a sample are copied to compare them. Real ones take
# far less; an `avcC` or `hvcC` box cannot hold one of 64 KiB.
_ISO_MAX_PARAMETER_SET_BYTES = 64 * 1024
# Every listed sync sample is read: over 9 hours of one keyframe every 2 s.
_ISO_MAX_SYNC_SAMPLES = 16384


def _iso_video_seek_anchors(
    reader: BinaryIO, frame_count: int, targets: Sequence[int]
) -> list[int] | None:
    """Estimate seek anchors from the sync samples of a flat, constant-rate video.

    Map decode ordinals onto a contiguous presentation grid, then find the
    last sync frame at or before each target's initial seek estimate. Return
    None if the index cannot describe that grid, if an edit list hides frames,
    if FFmpeg could decode another track or seek to samples `stss` does not
    list, or if that sync sample or the next one, where a seek can start, does
    not start with an H.264 or HEVC IDR picture. FFmpeg keeps the parameter
    sets it parsed before a seek, so also return None if a sync sample after
    the first two frames carries an SPS or a PPS before its first slice, unless
    every such sample and every seek start carry the same ones, or if one of
    them carries more parameter-set bytes, or `stss` lists more samples, than
    the limits allow. A seek does not see a parameter-set change in a sample
    that is not a keyframe. The reader has its own cursor.
    """
    try:
        reader.seek(0, os.SEEK_END)
        source_end = reader.tell()
        headers = 0

        def read_at(start: int, size: int, end: int) -> bytes:
            if size < 0 or start + size > end:
                raise ValueError("short MP4 metadata")
            reader.seek(start)
            data = reader.read(size)
            if len(data) != size:
                raise ValueError("short MP4 metadata")
            return data

        def read_table(extent: Tuple[int, int]) -> bytes:
            start, end = extent
            if end - start > _ISO_MAX_TABLE_BYTES:
                raise ValueError("MP4 table too large")
            return read_at(start, end - start, end)

        def read_entries(extent: Tuple[int, int], dtype: str, width: int = 1) -> np.ndarray:
            # A version 0 full box: an entry count, then fixed-size entries.
            payload = read_table(extent)
            values = np.frombuffer(payload, dtype=dtype, offset=8).astype(np.int64)
            if payload[:4] != bytes(4) or not 0 < len(values) == width * int.from_bytes(
                payload[4:8], "big"
            ):
                raise ValueError("invalid MP4 table")
            return values.reshape(-1, width) if width > 1 else values

        def timescale(extent: Tuple[int, int]) -> int:
            # `mvhd` and `mdhd` hold version 0 or 1 dates, then the timescale.
            header = read_at(extent[0], 24, extent[1])
            value = int.from_bytes(header[20:24] if header[0] == 1 else header[12:16], "big")
            if header[0] > 1 or not 0 < value < 1 << 31:
                raise ValueError("invalid MP4 timescale")
            return value

        def boxes(start: int, end: int) -> list[tuple[bytes, int, int]]:
            nonlocal headers
            result = []
            while start < end:
                headers += 1
                if headers > _ISO_MAX_BOXES:
                    raise ValueError("too many MP4 boxes")
                reader.seek(start)
                box = _read_isobmff_box(reader, end)
                if box is None:
                    raise ValueError("invalid MP4 box")
                result.append(box)
                start = box[2]
            return result

        def one(children: list[tuple[bytes, int, int]], kind: bytes) -> tuple[int, int]:
            matches = [(start, end) for tag, start, end in children if tag == kind]
            if len(matches) != 1:
                raise ValueError("missing or ambiguous MP4 box")
            return matches[0]

        top = boxes(0, source_end)
        ftyp = one(top, b"ftyp")
        if ftyp[1] - ftyp[0] < 8 or (ftyp[1] - ftyp[0]) % 4:
            return None
        movie = boxes(*one(top, b"moov"))
        if any(tag == b"moof" for tag, _, _ in top) or any(tag == b"mvex" for tag, _, _ in movie):
            return None
        video_tracks = []
        for tag, start, end in movie:
            if tag != b"trak":
                continue
            track = boxes(start, end)
            media = boxes(*one(track, b"mdia"))
            hdlr_start, hdlr_end = one(media, b"hdlr")
            handler = read_at(hdlr_start, 12, hdlr_end)
            if handler[:4] != b"\0\0\0\0":
                return None
            if handler[8:12] == b"vide":
                video_tracks.append((track, media))
            # FFmpeg makes a track that is not audio a video stream when its
            # sample entry names a video codec, and OpenCV decodes the first one.
            elif handler[8:12] != b"soun" and not video_tracks:
                return None
        if len(video_tracks) != 1:
            return None
        track, media = video_tracks[0]
        table = boxes(*one(boxes(*one(media, b"minf")), b"stbl"))
        # FFmpeg also seeks to partial sync samples and to random access sample
        # groups, which the IDR check below does not read.
        if any(tag in (b"stps", b"sbgp") for tag, _, _ in table):
            return None
        sync = one(table, b"stss")

        timing = read_table(one(table, b"stts"))
        if len(timing) != 16 or timing[:8] != b"\0\0\0\0\0\0\0\1":
            return None
        count = int.from_bytes(timing[8:12], "big")
        delta = int.from_bytes(timing[12:16], "big")
        if count != frame_count or delta <= 0:
            return None

        # A frame's presentation ordinal is its decode ordinal plus its
        # composition offset in frames (constant within a `ctts` run), counted
        # from the earliest presentation slot.
        run_ends = np.array([count], dtype=np.int64)
        run_shifts = np.zeros(1, dtype=np.int64)
        earliest = 0  # composition time of the first presented frame
        composition = [(start, end) for tag, start, end in table if tag == b"ctts"]
        if composition:
            if len(composition) != 1:
                return None
            payload = read_table(composition[0])
            if len(payload) < 8 or payload[0] > 1 or payload[1:4] != b"\0\0\0":
                return None
            entries = int.from_bytes(payload[4:8], "big")
            if not 0 < entries <= count or len(payload) != 8 + 8 * entries:
                return None
            values = np.frombuffer(payload, dtype=">u4", offset=8).reshape(-1, 2)
            runs = values[:, 0].astype(np.int64)
            offsets = values[:, 1]
            if payload[0] == 1:
                offsets = offsets.view(">i4")
            offsets = offsets.astype(np.int64)
            if np.any(runs == 0) or runs.sum() != count or np.any(offsets % delta):
                return None
            run_shifts = offsets // delta
            run_ends = np.cumsum(runs)
            starts = run_ends - runs + run_shifts
            order = np.argsort(starts)
            if np.any(starts[order][1:] != (starts + runs)[order][:-1]):
                return None
            earliest = int(starts.min()) * delta
            run_shifts -= starts.min()

        # FFmpeg drops the frames an edit list hides, which the frame count
        # still includes, so the last seek would fail. Allow one plain edit
        # from the first presented frame through the last.
        if any(tag == b"edts" for tag, _, _ in track):
            edit = read_table(one(boxes(*one(track, b"edts")), b"elst"))
            field = 8 if edit[:1] == b"\1" else 4
            if edit[0] > 1 or edit[4:8] != b"\0\0\0\1" or len(edit) != 12 + 2 * field:
                return None
            duration = int.from_bytes(edit[8 : 8 + field], "big")
            start_time = int.from_bytes(edit[8 + field : 8 + 2 * field], "big", signed=True)
            duration = duration * timescale(one(media, b"mdhd")) // timescale(one(movie, b"mvhd"))
            if (
                edit[8 + 2 * field :] != b"\0\1\0\0"
                or start_time != earliest
                or earliest + (count - 1) * delta >= start_time + duration
            ):
                return None

        # OpenCV's FFmpeg backend first tries a seek 16 frames before the
        # target. It can back off further, so the plan estimates decode work.
        latest = np.asarray(targets, dtype=np.int64) - 16
        samples = read_entries(sync, ">u4") - 1
        if (
            len(samples) > _ISO_MAX_SYNC_SAMPLES
            or samples[0] < 0
            or samples[-1] >= count
            or np.any(np.diff(samples) <= 0)
        ):
            return None
        sync_frames = samples + run_shifts[np.searchsorted(run_ends, samples, side="right")]
        order = np.argsort(sync_frames, kind="stable")
        sync_frames = sync_frames[order]
        position = np.searchsorted(sync_frames, latest, side="right") - 1

        # A listed sync sample can be a recovery point or a mislabeled P-frame.
        # Seeking to one returns stale pixels, or no frame at all, and OpenCV
        # then backs off and decodes to the end of the file again. FFmpeg picks
        # the start on the decode timeline, so the anchor and the next sync
        # sample must each start an IDR picture.
        checked = np.concatenate([position, position[position >= 0] + 1])
        checked = samples[order[np.unique(checked[(checked >= 0) & (checked < len(order))])]]
        # A sync sample that a seek skips can change the parameter sets of the
        # pictures after it, and FFmpeg keeps the sets it parsed before the
        # seek. Frames 0 and 1 are decoded first, so read every later one too.
        walked = np.union1d(checked, samples[samples > 1])
        stsd = one(table, b"stsd")
        ((entry, entry_start, entry_end),) = boxes(stsd[0] + 8, stsd[1])
        hevc = entry in (b"hev1", b"hvc1")
        if read_at(stsd[0], 8, stsd[1]) != bytes(7) + b"\1" or not (
            hevc or entry in (b"avc1", b"avc3")
        ):
            return None
        # The visual sample entry's fixed fields take 78 bytes.
        config = one(boxes(entry_start + 78, entry_end), b"hvcC" if hevc else b"avcC")
        length_size = (read_at(config[0] + (21 if hevc else 4), 1, config[1])[0] & 3) + 1
        stsz = one(table, b"stsz")
        # After version and flags, `stsz` has a zero default size and one size per sample.
        sizes = read_entries((stsz[0] + 4, stsz[1]), ">u4")
        chunk_tables = [
            (tag, (start, end)) for tag, start, end in table if tag in (b"stco", b"co64")
        ]
        if len(chunk_tables) != 1:
            return None
        chunk_tag, chunk_table = chunk_tables[0]
        offsets = read_entries(chunk_table, ">u8" if chunk_tag == b"co64" else ">u4")
        first_chunk, per_chunk, _ = read_entries(one(table, b"stsc"), ">u4", 3).T
        run_chunks = np.diff(first_chunk, append=len(offsets) + 1)
        run_samples = run_chunks * per_chunk
        if (
            length_size == 3
            or len(sizes) != count
            or sizes.sum() > source_end
            or first_chunk[0] != 1
            or np.any(run_chunks <= 0)
            or np.any(per_chunk == 0)
            or run_samples.sum() != count
        ):
            return None
        run_first = np.cumsum(run_samples) - run_samples
        run = np.searchsorted(run_first, walked, side="right") - 1
        within = walked - run_first[run]
        sample_starts = np.cumsum(sizes) - sizes
        starts = (
            offsets[first_chunk[run] - 1 + within // per_chunk[run]]
            + sample_starts[walked]
            - sample_starts[walked - within % per_chunk[run]]
        )
        seek_starts = set(checked.tolist())
        parameter_sets = (33, 34) if hevc else (7, 8)  # SPS and PPS; a VPS does not count
        later_sets = set()  # the SPS and PPS units of a sync sample after frames 0 and 1
        start_sets = set()  # and of a sample a seek can start from
        for sample, start, end in zip(
            walked.tolist(), starts.tolist(), (starts + sizes[walked]).tolist()
        ):
            if start < 0 or end > source_end:
                return None
            # Skip parameter sets, SEI and delimiters to the first slice.
            carried = b""
            for _ in range(_ISO_MAX_LEADING_NAL_UNITS):
                unit = read_at(start, length_size + 2, end)
                size = length_size + int.from_bytes(unit[:length_size], "big")
                head = unit[length_size:]
                if size < length_size + 2 or start + size > end:
                    return None
                kind = (head[0] >> 1) & 63 if hevc else head[0] & 31
                if not (kind >= 32 if hevc else 6 <= kind <= 18):
                    break
                if kind in parameter_sets:
                    if len(carried) + size > _ISO_MAX_PARAMETER_SET_BYTES:
                        return None
                    carried += read_at(start, size, end)
                start += size
            else:
                return None
            if sample > 1 and carried:
                later_sets.add(carried)
            if sample in seek_starts:
                start_sets.add(carried)
            # In order, a picture is decoded with the sets of every keyframe
            # before it; after a seek, with those of frames 0 and 1 and of the
            # seek start. They are the same only when all of these are alike.
            if later_sets and len(later_sets | start_sets) > 1:
                return None
            if sample not in seek_starts:
                continue
            # H.264 IDR (5) with nal_ref_idc set, or HEVC IDR (19, 20) in layer
            # 0. HEVC CRA and BLA can drop leading pictures, so they do not count.
            if hevc:
                idr = (head[0] >> 1) in (19, 20) and (head[0] & 1) == (head[1] >> 3) == 0
            else:
                idr = (head[0] & 0x9F) == 5 and (head[0] & 0x60) != 0
            if not idr:
                return None
        return np.where(position >= 0, sync_frames[np.maximum(position, 0)], -1).tolist()
    except (OSError, ValueError, IndexError, OverflowError):
        return None


def _has_video_seek_gap(indices: Sequence[int]) -> bool:
    return any(b - a >= _VIDEO_SEEK_MIN_SKIP_FRAMES for a, b in zip(indices, indices[1:]))


def _plan_video_seeks(
    indices: Sequence[int], anchors: Sequence[int], first_frame: int
) -> dict[int, int] | None:
    """Map current positions to targets when the estimated decode is cheap."""
    seeks: dict[int, int] = {}
    sequential_frames = indices[-1] + 1
    frame_idx = min(first_frame, sequential_frames)
    decoded = frame_idx
    for target, anchor in zip(indices, anchors):
        if target < frame_idx:
            continue
        if anchor - frame_idx >= _VIDEO_SEEK_MIN_SKIP_FRAMES:
            seeks[frame_idx] = target
            decoded += target - anchor + 1
        else:
            decoded += target - frame_idx + 1
        frame_idx = target + 1
    if decoded > _VIDEO_SEEK_MAX_DECODE_RATIO * sequential_frames:
        return None
    return seeks or None


def _cv2_seek_and_grab(
    capture: "cv2.VideoCapture", target: int, first_pts: float, first_msec: float, fps: float
) -> bool:
    """Seek `capture` to frame `target`, grab it and verify the decoder landed there.

    The position must read `target` before and `target + 1` after the grab, and
    the frame's PTS and time must continue the first frame's on a constant-rate
    grid. Returns False on any mismatch, non-finite value or OpenCV error; the
    capture position is then unknown.
    """
    cv2 = _get_cv2()
    try:
        if not (
            capture.set(cv2.CAP_PROP_POS_FRAMES, target)
            and capture.get(cv2.CAP_PROP_POS_FRAMES) == target
            and capture.grab()
        ):
            return False
        msec = capture.get(cv2.CAP_PROP_POS_MSEC)
        return (
            capture.get(cv2.CAP_PROP_POS_FRAMES) == target + 1
            and capture.get(cv2.CAP_PROP_PTS) == first_pts + target
            and math.isfinite(msec)
            and abs(msec - first_msec - target * 1000 / fps) <= 1
        )
    except cv2.error:
        return False


# Protect the index list of a memory-bounded call when dimensions are tiny or missing.
_MAX_VIDEO_FRAME_INDICES = 32 * 1024


def _check_video_frame_bytes(peak_bytes: int, limit: int | None) -> None:
    if limit is not None and peak_bytes > limit:
        raise ValueError(
            f"Decoded video frame buffers require {peak_bytes} bytes, "
            f"exceeding the limit of {limit} bytes. Check the per-clip limit in "
            "--media_io_kwargs (video.max_decoded_frame_bytes) and the fixed request peak."
        )


def _select_video_frame_indices(
    frame_count: int,
    source_fps: float,
    num_frames: int,
    fps: float,
    select_video_frames: Optional[VideoFrameSelector],
    *,
    peak_bytes_per_frame: int = 0,
    max_decoded_frame_bytes: int | None = None,
    decoded_memory_reserver: Optional[_DecodedMemoryReserver] = None,
) -> list[int]:
    bounded = max_decoded_frame_bytes is not None or decoded_memory_reserver is not None
    count = video_frame_budget(frame_count, source_fps, num_frames, fps)
    cap = count
    if bounded and select_video_frames is not None:
        limit = _MAX_VIDEO_FRAME_INDICES
        if max_decoded_frame_bytes is not None and peak_bytes_per_frame:
            _check_video_frame_bytes(peak_bytes_per_frame, max_decoded_frame_bytes)
            limit = int(min(limit, max_decoded_frame_bytes // peak_bytes_per_frame))
        # Let the rule signal overflow instead of silently truncating its selection.
        cap = min(count, limit + 1)
        if count > cap and isinstance(select_video_frames, _EncodedVideoFramePlan):
            cap = min(count, select_video_frames._first_excess_count(limit))

    indices = None
    if select_video_frames is not None:
        indices = select_video_frames(frame_count, source_fps, cap)
        validate_video_frame_indices(indices, frame_count, cap)
        count = len(indices)

    if bounded and count > _MAX_VIDEO_FRAME_INDICES:
        raise ValueError(
            f"Video frame count {count} exceeds the index limit of {_MAX_VIDEO_FRAME_INDICES} "
            "frames. Reduce video.num_frames or video.fps."
        )
    _check_video_frame_bytes(count * peak_bytes_per_frame, max_decoded_frame_bytes)
    return indices if indices is not None else uniform_video_frame_indices(frame_count, count)


def _load_video_by_cv2(
    video: Union[str, bytes],
    num_frames: int = 10,
    fps: int = 30,
    format: str = "np",
    device: str = "cpu",
    extract_audio: bool = False,
    cv2_backend: Optional[int] = None,
    raw_bytes_hash: Optional[str] = None,
    max_decoded_frame_bytes: Optional[int] = None,
    decoded_memory_reserver: Optional[_DecodedMemoryReserver] = None,
    enable_fast_seek: bool = False,
    select_video_frames: Optional[VideoFrameSelector] = None,
) -> VideoData:
    """Decode a video and return the sampled frames and source metadata.

    `video` is either a file path / URL (`str`) or raw mp4 bytes. When
    bytes are passed the caller must also pass `cv2_backend` (a
    stream-buffered backend id from `_select_cv2_stream_buffered_backend`);
    cv2.VideoCapture is then opened over a `BytesIO` via that backend, no
    tempfile required. Callers that have no stream-buffered backend
    available should spill to a tempfile themselves and pass a path.

    Frames are decoded in order unless `enable_fast_seek` is set. Then
    sparse, indexed H.264 and HEVC MP4s can seek with FFmpeg when each seek
    starts at an IDR picture. A file whose later keyframes carry an SPS or a
    PPS seeks only when those keyframes and every seek start carry the same
    ones. A seek does not see a parameter-set change in a sample that is not a
    keyframe, so such a stream can return other pixels than an in-order decode.
    A failed position check restarts decoding sequentially. Enable it only for
    trusted inputs: header checks cannot stop a crafted file from making one
    seek decode most of the file again.
    A result that keeps frames from a seek has `decode_mode="fast_seek"`,
    which the cache key adds to `raw_bytes_hash`.

    `format` controls the return type:
      `"pt"`  - list[torch.Tensor], dtype=float32, shape=(C, H, W), range
                [0, 1]; rescaled and permuted to CHW here.
      `"np"`  - np.ndarray of shape (N, H, W, 3), dtype=uint8; a single
                contiguous 4D buffer that HF video processors pass through
                without an extra frame-by-frame copy.
      `"pil"` - list[PIL.Image], one per sampled frame.

    With a byte limit or a memory reserver, the loader bounds index allocation.
    It checks the byte limit against the declared dimensions and again against
    the decoded dimensions before allocating the frame stack. This covers buffers allocated
    here, not codec state, compressed input, Python overhead, or the process's
    complete memory peak. The reserver receives peak and retained byte estimates
    and may wait for sibling conversions to release their temporary buffers.
    """
    assert format in ("pt", "np", "pil"), "format must be one of 'pt', 'np', 'pil'"

    cv2 = _get_cv2()

    # Open the source. Two cases:
    #   (a) `video` is a file path / URL str -> hand it straight to cv2.
    #   (b) `video` is mp4 bytes -> feed cv2 from an in-memory BytesIO via
    #       the caller-supplied stream-buffered backend. The buffer is held
    #       alive in `video_buf` because cv2 keeps a non-owning view into it.
    video_buf: Optional[BytesIO] = None

    def open_capture() -> "cv2.VideoCapture":
        nonlocal video_buf
        if isinstance(video, (bytes, bytearray, memoryview)):
            if cv2_backend is None:
                raise ValueError(
                    "cv2_backend must be provided when `video` is bytes; "
                    "callers without a stream-buffered backend should spill "
                    "the bytes to a tempfile and pass the path instead."
                )
            video_buf = BytesIO(bytes(video))
            capture = cv2.VideoCapture(video_buf, cv2_backend, [])
        else:
            capture = cv2.VideoCapture(video)
        if not capture.isOpened():
            capture.release()
            src_repr = f"<{len(video)} bytes>" if video_buf is not None else f"'{video}'"
            raise ValueError(
                f"Video {src_repr} could not be opened. Make sure opencv is installed with video support."
            )
        return capture

    def peak_item_size() -> int:
        if format == "pt":
            # The uint8 stack and one float32 tensor. A device transfer adds another tensor.
            copies = 1 if torch.device(device).type == "cpu" else 2
            return np.dtype(np.uint8).itemsize + copies * np.dtype(np.float32).itemsize
        # The RGB stack plus PIL copies or a compact truncated ndarray.
        return 2 * np.dtype(np.uint8).itemsize

    vidcap = open_capture()
    decoded_memory_reservation: Optional[_DecodedMemoryReservation] = None
    try:
        frame_count = vidcap.get(cv2.CAP_PROP_FRAME_COUNT)
        original_fps = vidcap.get(cv2.CAP_PROP_FPS)
        if not 1 <= frame_count <= np.iinfo(np.int32).max:
            raise ValueError(f"Invalid video frame count: {frame_count}")
        frame_count = int(frame_count)
        # Retain clocks representable as distinct frames on a microsecond timeline.
        if not 0 < original_fps <= 1_000_000:
            raise ValueError(f"Invalid video FPS: {original_fps}")
        duration = frame_count / original_fps
        if not 0 < duration <= np.iinfo(np.int32).max:
            raise ValueError(f"Video duration exceeds the signed 32-bit seconds range: {duration}")
        item_size = 0
        if max_decoded_frame_bytes is not None or decoded_memory_reserver is not None:
            item_size = peak_item_size()
        peak_bytes_per_frame = 0
        if max_decoded_frame_bytes is not None:
            # Some codecs report zero until the first decode. Check the actual size again below.
            width = max(1, int(vidcap.get(cv2.CAP_PROP_FRAME_WIDTH)))
            height = max(1, int(vidcap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
            peak_bytes_per_frame = width * height * 3 * item_size
        indices = _select_video_frame_indices(
            frame_count,
            original_fps,
            num_frames,
            fps,
            select_video_frames,
            peak_bytes_per_frame=peak_bytes_per_frame,
            max_decoded_frame_bytes=max_decoded_frame_bytes,
            decoded_memory_reserver=decoded_memory_reserver,
        )
        num_frames_to_sample = len(indices)

        # Defer allocating the stacked buffer until the first frame is actually
        # decoded: container metadata (CAP_PROP_FRAME_WIDTH/HEIGHT) can be 0
        # or stale before the first decode for some codecs.
        stacked_rgb: Optional[np.ndarray] = None
        H = W = None

        target_counts = Counter(indices)
        max_idx = indices[-1]
        bgr_scratch: Optional[np.ndarray] = None
        valid_indices: list[int] = []
        # Log at most once per decode to avoid spamming when a whole stream is
        # affected (e.g. every frame retrieves with a drifted shape).
        skip_warned = False
        seek_plan = None
        # Custom capture options can discard frames and change sequential frame ordinals.
        if (
            enable_fast_seek
            and not os.environ.get("OPENCV_FFMPEG_CAPTURE_OPTIONS")
            and hasattr(cv2, "CAP_PROP_PTS")
            and _has_video_seek_gap(indices)
        ):
            try:
                if vidcap.get(cv2.CAP_PROP_BACKEND) == cv2.CAP_FFMPEG:
                    # Read the index through a cursor the decoder does not use.
                    with (
                        BytesIO(video_buf.getvalue())
                        if video_buf is not None
                        else open(video, "rb")
                    ) as reader:
                        anchors = _iso_video_seek_anchors(reader, frame_count, indices)
                    if anchors is not None:
                        seek_plan = _plan_video_seeks(indices, anchors, first_frame=2)
            except (OSError, cv2.error):
                seek_plan = None

        first_msec = first_pts = 0.0
        frame_idx = 0
        while frame_idx <= max_idx:
            if decoded_memory_reservation is not None:
                decoded_memory_reservation.check_cancelled()
            target = seek_plan.get(frame_idx) if seek_plan is not None else None
            if target is not None:
                if not _cv2_seek_and_grab(vidcap, target, first_pts, first_msec, original_fps):
                    if decoded_memory_reservation is not None:
                        decoded_memory_reservation.check_cancelled()
                    logger.warning_once(
                        f"Video seek to frame {target} failed its position check. "
                        "Decoding the video sequentially.",
                        key="video_seek_position_check",
                    )
                    vidcap.release()
                    stacked_rgb = bgr_scratch = None
                    valid_indices.clear()
                    skip_warned = False
                    if decoded_memory_reservation is not None:
                        decoded_memory_reservation.release()
                        decoded_memory_reservation = None
                    vidcap = open_capture()
                    seek_plan = None
                    frame_idx = 0
                    continue
                frame_idx = target
            elif not vidcap.grab():
                break
            if decoded_memory_reservation is not None:
                decoded_memory_reservation.check_cancelled()
            if seek_plan is not None and frame_idx < 2:
                # Require the first two frames to establish a constant-rate grid.
                try:
                    msec = vidcap.get(cv2.CAP_PROP_POS_MSEC)
                    pts = vidcap.get(cv2.CAP_PROP_PTS)
                    if not (math.isfinite(msec) and math.isfinite(pts)):
                        seek_plan = None
                    elif frame_idx == 0:
                        first_msec, first_pts = msec, pts
                    elif not (
                        pts == first_pts + 1 and abs(msec - first_msec - 1000 / original_fps) <= 1
                    ):
                        seek_plan = None
                except cv2.error:
                    seek_plan = None
            if frame_idx in target_counts:
                # Reuse a single BGR buffer across retrieves; cv2 replaces its
                # contents in place when the argument is shape-compatible.
                ok, bgr_scratch = vidcap.retrieve(bgr_scratch)
                if decoded_memory_reservation is not None:
                    decoded_memory_reservation.check_cancelled()
                if ok:
                    fh, fw = bgr_scratch.shape[:2]
                    if stacked_rgb is None:
                        H, W = fh, fw
                        frame_values = num_frames_to_sample * H * W * 3
                        retained_frame_bytes = frame_values * (4 if format == "pt" else 1)
                        peak_decoded_frame_bytes = frame_values * (item_size or peak_item_size())
                        _check_video_frame_bytes(peak_decoded_frame_bytes, max_decoded_frame_bytes)
                        if decoded_memory_reserver is not None:
                            decoded_memory_reservation = decoded_memory_reserver(
                                peak_decoded_frame_bytes, retained_frame_bytes
                            )
                        stacked_rgb = np.empty((num_frames_to_sample, H, W, 3), dtype=np.uint8)
                    if (fh, fw) == (H, W):
                        # Retrieve each selected source frame once, preserving repeated indices.
                        for _ in range(target_counts[frame_idx]):
                            cv2.cvtColor(
                                bgr_scratch,
                                cv2.COLOR_BGR2RGB,
                                dst=stacked_rgb[len(valid_indices)],
                            )
                            valid_indices.append(frame_idx)
                    elif not skip_warned:
                        logger.warning(
                            f"Skipping frame {frame_idx} and subsequent size-drifted frames: "
                            f"shape={(fh, fw)} differs from first decoded shape=({H}, {W})."
                        )
                        skip_warned = True
                elif not skip_warned:
                    logger.warning(
                        f"Skipping frame {frame_idx} and subsequent retrieve failures: retrieve returned ok=False."
                    )
                    skip_warned = True
            frame_idx += 1
        bgr_scratch = None
        if decoded_memory_reservation is not None:
            decoded_memory_reservation.check_cancelled()
        vidcap.release()

        if stacked_rgb is None or not valid_indices:
            raise ValueError("Video has no readable frames.")
        # A frame at or after the first seek target was decoded after a seek.
        seek_frames_kept = seek_plan is not None and valid_indices[-1] >= min(seek_plan.values())
        if format == "np" and len(valid_indices) < num_frames_to_sample:
            stacked_rgb = stacked_rgb[: len(valid_indices)].copy()
        else:
            stacked_rgb = stacked_rgb[: len(valid_indices)]

        if format == "pt":
            src_nchw = torch.from_numpy(stacked_rgb).permute(0, 3, 1, 2)
            tensor_nchw = torch.empty(src_nchw.shape, dtype=torch.float32, device="cpu")
            tensor_nchw.copy_(src_nchw)
            tensor_nchw.mul_(1.0 / 255.0)
            if torch.device(device).type != "cpu":
                tensor_nchw = tensor_nchw.to(device)
            loaded_frames = list(torch.unbind(tensor_nchw, dim=0))
            del tensor_nchw
            del src_nchw
            del stacked_rgb
        elif format == "np":
            loaded_frames = stacked_rgb
        else:  # "pil"
            loaded_frames = [Image.fromarray(frame) for frame in stacked_rgb]
            del stacked_rgb

        metadata = {
            "total_num_frames": frame_count,
            "fps": original_fps,
            "duration": duration,
            "video_backend": "opencv",
            "frames_indices": valid_indices,
        }
    except BaseException:
        _abort_decode(decoded_memory_reservation)
        raise
    finally:
        # Release the OpenCV handle before any downstream re-open (e.g. PyAV
        # audio extraction on Windows) and to avoid leaking descriptors.
        vidcap.release()

    video_data = VideoData(
        frames=loaded_frames,
        metadata=metadata,
        raw_bytes_hash=raw_bytes_hash,
        decode_mode="fast_seek" if seek_frames_kept else None,
    )
    try:
        frame_bytes = (
            _decoded_video_bytes(video_data) if decoded_memory_reservation is not None else 0
        )
        if extract_audio:
            if decoded_memory_reservation is not None:
                decoded_memory_reservation.shrink(frame_bytes)
            # extract_audio_from_video accepts Union[str, BytesIO]. When the
            # in-memory cv2 path was taken, `video` is still the original
            # bytes parameter — wrap in a fresh BytesIO (the one consumed by
            # cv2 is at end-of-stream). When the tempfile fallback was used,
            # `video` is the file path string and is passed through as-is.
            audio_source = (
                BytesIO(bytes(video))
                if isinstance(video, (bytes, bytearray, memoryview))
                else video
            )
            try:
                audio_samples, audio_sample_rate = extract_audio_from_video(
                    audio_source, decoded_memory_reserver=decoded_memory_reserver
                )
                video_data.audio = AudioData(samples=audio_samples, sample_rate=audio_sample_rate)
            except ValueError as e:
                if "No audio stream found" in str(e):
                    logger.warning("Video has no audio track, skipping audio extraction.")
                else:
                    raise
        if decoded_memory_reservation is not None:
            decoded_memory_reservation.commit(frame_bytes)
    except BaseException:
        _abort_decode(decoded_memory_reservation)
        raise
    return video_data


def _normalize_file_uri(uri: str) -> str:
    """Strip the file:// scheme and unquote percent-encoded characters."""
    parsed = urlparse(uri)
    if parsed.scheme == "file":
        return unquote(parsed.path)
    return uri


# Directory from which request-supplied local media paths may be read.
# A server request may name a `file://` URI or a bare path (a chat media part,
# or a VisualGen reference with format='path'); such a reference is read from
# the server's own filesystem, so it is accepted only when
# TRTLLM_MEDIA_ALLOWED_INPUT_DIR names a directory and the resolved path lies
# inside it. Unset (the default) refuses every local reference. The offline
# Python API does not go through this check.
_MEDIA_ALLOWED_INPUT_DIR_ENV = "TRTLLM_MEDIA_ALLOWED_INPUT_DIR"
# The variable's former name, no longer read; see `log_allowed_local_media_path`.
_FORMER_MEDIA_ALLOWED_INPUT_DIR_ENV = "TRTLLM_MEDIA_ALLOWED_LOCAL_PATH"

# Flags for the single open of a request-supplied local file. Each is left
# out on a platform that lacks it; the fstat checks on the open descriptor
# apply either way.
_O_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
_O_NONBLOCK = getattr(os, "O_NONBLOCK", 0)
_O_CLOEXEC = getattr(os, "O_CLOEXEC", 0)


def is_local_media_url(url: str) -> bool:
    """Whether *url* names a server-side file (a `file://` URI or a bare path)."""
    return urlparse(url).scheme in ("", "file")


# A directory where ``readlink`` on a descriptor's entry gives the location of
# the open file. ``None`` where the platform has none; `open_allowed_local_media`
# then skips its post-open location check.
_FD_LINK_DIR = "/proc/self/fd" if os.path.isdir("/proc/self/fd") else None


def open_allowed_local_media(url: str, *, max_bytes: Optional[int] = None) -> int:
    """Open a request-supplied local media reference; return its read-only descriptor.

    Raises ``ValueError`` unless ``TRTLLM_MEDIA_ALLOWED_INPUT_DIR`` names a
    directory, the reference resolves (symlinks and ``..`` included) to a path
    inside it, and that path is a regular file within the media size limit
    (``max_bytes`` when set, capped at ``_MAX_RESPONSE_BYTES``). A
    reference refused for its location gets the same message whether or not it
    exists, and so does one refused because the variable does not name a
    directory; that misconfiguration is logged on the server.

    The file is opened once, without following a symlink in its final
    component, and the regular-file and size checks run on the open descriptor.
    An entry swapped for a symlink, FIFO or device after the path was resolved
    is therefore refused instead of opened. Where ``/proc/self/fd`` reports the
    location of an open file, that location is checked against the directory
    as well, so a directory on the path swapped for a symlink after resolution
    is refused too. The caller owns the descriptor and closes it. Blocking;
    call it on an executor.
    """
    limit = _MAX_RESPONSE_BYTES if max_bytes is None else min(max_bytes, _MAX_RESPONSE_BYTES)
    refused = ValueError(
        "Local media paths are not accepted by this server. Send the media as "
        "an http(s) or base64 data URL, or start the server with "
        f"{_MEDIA_ALLOWED_INPUT_DIR_ENV}=<directory> to allow files under "
        "that directory."
    )
    allowed_root = os.environ.get(_MEDIA_ALLOWED_INPUT_DIR_ENV, "")
    if not allowed_root:
        raise refused
    parsed = urlparse(url)
    if parsed.scheme == "file" and parsed.netloc not in ("", "localhost"):
        raise refused
    root = os.path.realpath(allowed_root)
    if not os.path.isdir(root):
        # Operator configuration: report it in the server log, not to the client.
        logger.warning(
            "%s=%r is not a directory; refusing the local media reference.",
            _MEDIA_ALLOWED_INPUT_DIR_ENV,
            allowed_root,
        )
        raise refused
    resolved = os.path.realpath(_normalize_file_uri(url))
    if os.path.commonpath([root, resolved]) != root:
        raise refused
    # `resolved` has no symlink left, so one met here appeared after resolution.
    # O_NONBLOCK keeps a FIFO from blocking the open; the fstat below rejects it.
    try:
        fd = os.open(resolved, os.O_RDONLY | _O_NOFOLLOW | _O_NONBLOCK | _O_CLOEXEC)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise refused from exc
        raise ValueError(f"Local media file could not be read: {url!r}") from exc
    try:
        stat = os.fstat(fd)
        # The containment check above looked at the path; this one looks at
        # the file that was opened. O_NOFOLLOW guards only the last component,
        # so a directory on the path that became a symlink in between was
        # followed, and the open file then lies outside the root. It runs
        # before the type and size checks, so a file outside the root gets the
        # same refusal whatever it is.
        if _FD_LINK_DIR is not None:
            opened = os.readlink(f"{_FD_LINK_DIR}/{fd}")
            if not os.path.isabs(opened) or os.path.commonpath([root, opened]) != root:
                raise refused
        if not S_ISREG(stat.st_mode):
            raise ValueError(f"Local media path is not a regular file: {url!r}")
        _check_media_size(stat.st_size, limit)
    except OSError as exc:
        os.close(fd)
        raise ValueError(f"Local media file could not be read: {url!r}") from exc
    except BaseException:
        os.close(fd)
        raise
    return fd


def _read_open_media(fd: int, url: str, *, max_bytes: Optional[int] = None) -> bytes:
    """Read the regular file behind ``fd`` from the start, bounded by the media size limit."""
    limit = _MAX_RESPONSE_BYTES if max_bytes is None else min(max_bytes, _MAX_RESPONSE_BYTES)
    try:
        # A file that grew past the limit since the open is refused unread.
        size = os.fstat(fd).st_size
        _check_media_size(size, limit)
        # Read the reported size plus one byte, so a file that grew since the
        # fstat is noticed; only then spend the remaining budget on it.
        budget = limit + 1
        chunk_size = size + 1
        chunks: list[bytes] = []
        while budget > 0:
            chunk = os.read(fd, min(chunk_size, budget))
            if not chunk:
                break
            chunks.append(chunk)
            budget -= len(chunk)
            chunk_size = 1 << 20
    except OSError as exc:
        raise ValueError(f"Local media file could not be read: {url!r}") from exc
    data = b"".join(chunks)
    _check_media_size(len(data), limit)
    return data


def read_allowed_local_media(url: str, *, max_bytes: Optional[int] = None) -> bytes:
    """Read a request-supplied local media file under the allowed-directory policy.

    `open_allowed_local_media` followed by a bounded read of the open file, for
    a caller that wants the bytes rather than a decoded object. Pass
    ``max_bytes`` to tighten the per-file size limit below
    ``_MAX_RESPONSE_BYTES``. Blocking; call it on an executor.
    """
    fd = (
        open_allowed_local_media(url)
        if max_bytes is None
        else open_allowed_local_media(url, max_bytes=max_bytes)
    )
    try:
        return _read_open_media(fd, url, max_bytes=max_bytes)
    finally:
        os.close(fd)


def log_allowed_local_media_path() -> None:
    """Log the local media policy once, at server start.

    Unset ``TRTLLM_MEDIA_ALLOWED_INPUT_DIR`` is the default and is not
    logged. A value that is not a directory is reported here, since every
    request naming a local file would otherwise fail with a generic error
    while the operator sees nothing at startup. So is a set
    ``TRTLLM_MEDIA_ALLOWED_LOCAL_PATH``, which is not read.
    """
    if os.environ.get(_FORMER_MEDIA_ALLOWED_INPUT_DIR_ENV):
        logger.warning(
            "%s is no longer read; set %s instead.",
            _FORMER_MEDIA_ALLOWED_INPUT_DIR_ENV,
            _MEDIA_ALLOWED_INPUT_DIR_ENV,
        )
    allowed_root = os.environ.get(_MEDIA_ALLOWED_INPUT_DIR_ENV, "")
    if not allowed_root:
        return
    if os.path.isdir(os.path.realpath(allowed_root)):
        logger.info(
            "Request media may name local files under %r (%s).",
            allowed_root,
            _MEDIA_ALLOWED_INPUT_DIR_ENV,
        )
    else:
        logger.warning(
            "%s=%r is not a directory; every request naming a local media file will be refused.",
            _MEDIA_ALLOWED_INPUT_DIR_ENV,
            allowed_root,
        )


def _check_media_size(size: int, max_bytes: int) -> None:
    if size > max_bytes:
        raise ValueError(f"Media input exceeds maximum allowed size of {max_bytes} bytes.")


def _decode_base64_with_limit(data: str) -> bytes:
    """Decode base64 media under the shared encoded-input size limit."""
    max_encoded_chars = 4 * ((_MAX_RESPONSE_BYTES + 2) // 3)
    if len(data) > max_encoded_chars:
        raise ValueError(
            f"Base64 media input exceeds maximum allowed size of {_MAX_RESPONSE_BYTES} decoded bytes."
        )
    decoded = base64.b64decode(data)
    _check_media_size(len(decoded), _MAX_RESPONSE_BYTES)
    return decoded


class _BoundedAudioSoundFile(soundfile.SoundFile):
    def seekable(self) -> bool:
        # libsndfile reports unknown-length FLAC as a huge sentinel. soundfile
        # seeks after each read on seekable files, including a short final read;
        # that seek fails when the header has no frame count. Read sequentially.
        return self.frames != _SF_UNKNOWN_FRAMES and super().seekable()


def _read_audio_with_limit(source: Any) -> Tuple[np.ndarray, int]:
    """Decode audio to float32 with a cap on the number of samples.

    A file whose header reports more than ``_MAX_AUDIO_SAMPLES`` samples is
    rejected before any samples are read. For a file of unknown length, the
    read stops at one frame beyond the limit, so an oversized payload is
    rejected before it is fully decoded.
    """
    too_many_samples = (
        f"Audio input decodes to more than {_MAX_AUDIO_SAMPLES} samples "
        f"(frames x channels), the maximum allowed."
    )
    with _BoundedAudioSoundFile(source) as audio_file:
        # libsndfile refuses to open a file with fewer than one channel.
        max_frames = _MAX_AUDIO_SAMPLES // audio_file.channels
        if audio_file.frames != _SF_UNKNOWN_FRAMES and audio_file.frames > max_frames:
            raise ValueError(too_many_samples)
        data = audio_file.read(frames=max_frames + 1, dtype=_AUDIO_DTYPE.name)
        samplerate = audio_file.samplerate
    if len(data) > max_frames:
        raise ValueError(too_many_samples)
    return data, samplerate


def _stat_regular_file(target: Path | str | int, location: str) -> os.stat_result:
    """Stat a path or an open descriptor and refuse anything but a regular file."""
    try:
        stat = os.stat(target)  # follows symlinks, so a link to a device is caught
    except OSError as exc:
        raise ValueError(f"file could not be read: {exc}") from exc

    if not S_ISREG(stat.st_mode):
        raise ValueError(
            f"path is not a regular file: {location!r}. Character devices, "
            "FIFOs and directories cannot be read as media."
        )
    return stat


def _safe_read_local_file(location: str, *, max_bytes: int | None = None) -> bytes:
    """Read a local file, refusing anything that has no end.

    Takes a bare path or a ``file://`` URI.

    The counterpart of :func:`_safe_request_get` for the local branch, and it
    guards the one case that is unbounded rather than merely large: reading a
    character device never reaches EOF and reading a FIFO blocks, so either
    turns a caller into a denial of service. A regular file is finite, which is
    the property required here.

    When ``max_bytes`` is set, check the file size before reading and bound
    the read to one byte beyond the limit in case the file grows. Other
    callers retain the uncapped default.
    """
    path = Path(_normalize_file_uri(location))
    stat = _stat_regular_file(path, location)
    if max_bytes is not None:
        _check_media_size(stat.st_size, max_bytes)
    try:
        with path.open("rb") as source:
            # Allocate for the observed size; use the remaining budget only if the file grows.
            data = source.read(-1 if max_bytes is None else stat.st_size + 1)
            if max_bytes is not None and len(data) > stat.st_size:
                data += source.read(max_bytes + 1 - len(data))
    except OSError as exc:
        raise ValueError(f"file could not be read: {exc}") from exc
    if max_bytes is not None:
        _check_media_size(len(data), max_bytes)
    return data


def local_file_identity(target: str | int, location: str) -> tuple[int, ...]:
    """Return the values that change when a regular file is replaced or rewritten."""
    stat = _stat_regular_file(target, location)
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def hash_local_file(
    location: str | Path, hashed: bool = True
) -> tuple[str, bytes | None, tuple[int, ...] | None]:
    """Hash a path or ``file://`` URI in chunks, without loading the file.

    Returns the resolved path, the BLAKE3 digest and the identity of the opened file.
    With ``hashed`` false the file is not opened and the last two are None.
    """
    path = os.path.realpath(
        location if isinstance(location, Path) else _normalize_file_uri(location)
    )
    _stat_regular_file(path, path)  # Never open a FIFO.
    if not hashed:
        return path, None, None
    digest = blake3()
    try:
        fd = os.open(path, os.O_RDONLY | _O_NONBLOCK | _O_CLOEXEC)
        try:
            identity = local_file_identity(fd, path)
            while chunk := os.read(fd, _RESPONSE_CHUNK_BYTES):
                digest.update(chunk)
        finally:
            os.close(fd)
    except OSError as exc:
        raise ValueError(f"file could not be read: {exc}") from exc
    return path, digest.digest(), identity


def _parse_data_uri(path: str, mime_prefix: str | None) -> tuple[str, str]:
    spec, payload = path.split(",", 1)
    # The media type can carry `name=value` parameters before the base64 marker.
    media_type, *parameters = spec.split(";")
    if parameters[-1:] != ["base64"] or not all("=" in p for p in parameters[:-1]):
        raise NotImplementedError("Only base64 data URLs are supported for now.")
    if mime_prefix and media_type and not media_type.lower().startswith(mime_prefix):
        raise ValueError(
            f"data URI declares media type {media_type!r}, which does not "
            f"match the expected {mime_prefix}* type for this content part"
        )
    return media_type, payload


def decode_base64_image(item: Any) -> bytes | None:
    """Return the bytes of a base64 string that names no path and holds an image."""
    if not isinstance(item, str) or os.path.lexists(item):
        return None
    try:
        # Like the HF loaders, ignore the line breaks of wrapped base64.
        data = base64.b64decode("".join(item.split()), validate=True)
        Image.open(BytesIO(data)).close()  # Reads the header only.
    except (ValueError, OSError):
        return None
    return data


def read_media_bytes(item: str | Path | bytes, *, limited: bool = False) -> bytes:
    """Read one encoded offline media item.

    Downloads are limited in size. The caller's own bytes, files and data URIs
    are read whole unless `limited` is set, as for video: an item over the
    encoded size limit is then rejected before it is read or decoded. The
    decoder determines the format of data URI payloads from their bytes.
    """
    max_bytes = _MAX_RESPONSE_BYTES if limited else None
    if isinstance(item, bytes):
        if max_bytes is not None:
            _check_media_size(len(item), max_bytes)
        return item
    if isinstance(item, Path):
        # A path is a local file even when its name looks like a URL.
        return _safe_read_local_file(str(item), max_bytes=max_bytes)
    parsed = urlparse(item)
    if parsed.scheme in ("http", "https"):
        return _safe_request_get(item).content
    if parsed.scheme == "data":
        _, payload = _parse_data_uri(parsed.path, None)
        return _decode_base64_with_limit(payload) if limited else base64.b64decode(payload)
    if parsed.scheme in ("", "file"):
        return _safe_read_local_file(item, max_bytes=max_bytes)
    raise ValueError(f"Unsupported URL scheme: {parsed.scheme!r}")


_MediaT = TypeVar("_MediaT")


class BaseMediaIO(ABC, Generic[_MediaT]):
    """Per-modality I/O interface.

    Subclasses decode the bytes supplied by the common locator loader.
    """

    # Executor used by `async_load` to run blocking decode work off the
    # event loop. `None` selects the asyncio loop's default executor.
    # Servers can publish a dedicated pool via `set_executor` so
    # media decoding does not contend with unrelated `to_thread` callers.
    _executor: ClassVar[Optional[Executor]] = None
    _request_executor: ClassVar[ContextVar[Optional[Executor]]] = ContextVar(
        "media_io_executor", default=None
    )
    _work_tracker: ClassVar[ContextVar[Optional[Callable[[asyncio.Future], None]]]] = ContextVar(
        "media_io_work_tracker", default=None
    )
    _modality: ClassVar[str] = "other"

    # Required MIME type prefix for `data:` URIs handled by this modality
    # (e.g. `"image/"`). A data URI whose declared media type falls outside
    # this prefix is rejected rather than decoded. URIs that omit the media
    # type are accepted for backward compatibility. `None` disables the check.
    _data_uri_mime_prefix: ClassVar[Optional[str]] = None

    @classmethod
    def set_executor(cls, executor: Executor) -> None:
        """Publish a shared executor for blocking decode work.

        Affects every existing and future subclass instance. Calling more
        than once replaces the previously configured executor.
        """
        BaseMediaIO._executor = executor

    @classmethod
    def clear_executor(cls, executor: Executor) -> None:
        """Stop publishing ``executor``; later decode work uses the loop's default.

        Does nothing when another executor has been published since, as
        another server in the same process may have done.
        """
        if BaseMediaIO._executor is executor:
            BaseMediaIO._executor = None

    @classmethod
    @contextmanager
    def use_executor(
        cls,
        executor: Optional[Executor],
        *,
        on_submit: Optional[Callable[[asyncio.Future], None]] = None,
    ) -> Iterator[None]:
        """Scope decode work to a server-owned executor without replacing other servers' pools."""
        token = BaseMediaIO._request_executor.set(executor)
        tracker_token = BaseMediaIO._work_tracker.set(on_submit)
        try:
            yield
        finally:
            BaseMediaIO._work_tracker.reset(tracker_token)
            BaseMediaIO._request_executor.reset(token)

    @classmethod
    def create(
        cls,
        default_kwargs: Optional[Dict[str, Any]],
        runtime_kwargs: Optional[Dict[str, Any]],
    ) -> Self:
        """Merge per-modality kwargs and return a configured instance."""
        merged = cls.merge_kwargs(default_kwargs, runtime_kwargs)
        logger.debug("effective %s kwargs keys: %s", cls.__name__, sorted(merged))
        return cls(**merged)

    @classmethod
    def merge_kwargs(
        cls,
        default_kwargs: Optional[Dict[str, Any]],
        runtime_kwargs: Optional[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Shallow-merge default and runtime kwargs; runtime wins per key."""
        merged: Dict[str, Any] = dict(default_kwargs or {})
        if runtime_kwargs:
            merged.update(runtime_kwargs)
        return merged

    _sourced = False

    def sourced(self) -> Self:
        """Return a copy for the hashing wrapper.

        Its `load_bytes` returns an internal `ImageData` or `AudioData` with the digest
        of the encoded bytes. A loader that hands media to a caller stays plain.
        `VideoMediaIO` always records the digest and ignores this setting.
        """
        loader = copy.copy(self)
        loader._sourced = True
        return loader

    @abstractmethod
    def load_bytes(self, data: bytes) -> _MediaT:
        """Decode media from raw bytes."""
        ...

    def with_base64_limit(self) -> Self:
        """Return a loader whose `load_base64` enforces `_MAX_RESPONSE_BYTES`."""
        return self

    def load_base64(self, media_type: str, data: str) -> _MediaT:
        """Decode base64 media of at most the encoded size limit."""
        return self.load_bytes(_decode_base64_with_limit(data))

    def load_file(self, url: str) -> _MediaT:
        """Read and decode a local file URL or bare path."""
        return self.load_bytes(_safe_read_local_file(url))

    async def _download(self, url: str) -> bytes:
        session = await _get_aiohttp_session()
        with _time_input_processing("download", self._modality):
            return await _safe_aiohttp_get(url, session=session)

    async def _fetch_request_bytes(self, url: str) -> bytes:
        """Fetch encoded media under the serving size and path policies."""
        parsed = urlparse(url)
        if parsed.scheme in ("http", "https"):
            return await self._download(url)
        if is_local_media_url(url):
            return await self._run_in_executor(read_allowed_local_media, url)
        raise ValueError(f"Unsupported URL scheme: {parsed.scheme!r}")

    async def async_load(self, url: str) -> _MediaT:
        """Fetch and decode media from a URL.

        Dispatches on scheme: http/https (remote fetch), data: (inline
        base64), or file:// / bare path (local file). Blocking decode work
        runs on the executor published via `set_executor`, falling
        back to the asyncio loop's default executor when none is set.
        """
        parsed = urlparse(url)
        if parsed.scheme in ("http", "https"):
            data = await self._download(url)
            return await self._run_in_executor(self.load_bytes, data)
        elif parsed.scheme == "data":
            media_type, b64_data = _parse_data_uri(parsed.path, self._data_uri_mime_prefix)
            return await self._run_in_executor(self.load_base64, media_type, b64_data)
        elif parsed.scheme in ("", "file"):
            # No path policy here: this branch serves the offline API, which
            # reads the caller's own files. A URL taken from a server request
            # must go through `async_load_allowed_local_file` instead, which
            # confines it to TRTLLM_MEDIA_ALLOWED_INPUT_DIR and never looks
            # the request's path up again.
            return await self._run_in_executor(self.load_file, url)
        else:
            raise ValueError(f"Unsupported URL scheme: {parsed.scheme!r}")

    async def async_load_bytes(self, data: bytes) -> _MediaT:
        """Decode in-memory media without blocking the event loop."""
        return await self._run_in_executor(self.load_bytes, data)

    async def async_load_allowed_local_file(self, url: str) -> _MediaT:
        """Decode a request-supplied local file under the allowed-directory policy.

        Opens the file with `open_allowed_local_media`, reads its bytes into
        memory under the media size limit, and decodes them in the same
        executor step. The read uses the checked descriptor and does not
        resolve the request's path again.
        """
        return await self._run_in_executor(self._load_allowed_local_file, url)

    def _load_allowed_local_file(self, url: str) -> _MediaT:
        fd = open_allowed_local_media(url)
        try:
            # The file can grow after the size check at open; the read is bounded.
            return self.load_bytes(_read_open_media(fd, url))
        finally:
            os.close(fd)

    @classmethod
    async def _run_in_executor(
        cls, fn: Callable[..., _MediaT], *args: Any, **kwargs: Any
    ) -> _MediaT:
        """Run a blocking decode callable on the configured executor."""
        if kwargs:
            fn = functools.partial(fn, **kwargs)
        loop = asyncio.get_event_loop()
        executor = BaseMediaIO._request_executor.get() or BaseMediaIO._executor
        queued = _start_input_processing()
        if queued is None or isinstance(executor, ProcessPoolExecutor):
            future = loop.run_in_executor(executor, fn, *args)
        else:
            modality = cls._modality

            def decode() -> _MediaT:
                _record_input_processing("decode_queue", queued, modality)
                with _time_input_processing("decode", modality):
                    return fn(*args)

            # run_in_executor does not propagate request ContextVars to workers.
            future = loop.run_in_executor(executor, copy_context().run, decode)
        tracker = BaseMediaIO._work_tracker.get()
        if tracker is not None:
            tracker(future)
            # Cancelling the waiter must not report completion before the thread exits.
            return await asyncio.shield(future)
        return await future


class ImageMediaIO(BaseMediaIO[Union[Image.Image, torch.Tensor, np.ndarray]]):
    """I/O for the image modality."""

    _data_uri_mime_prefix: ClassVar[Optional[str]] = "image/"
    _modality = "image"

    def __init__(
        self,
        format: str = "pil",
        device: str = "cpu",
        decoded_memory_reserver: _DecodedMemoryReserver | None = None,
    ) -> None:
        self._decoded_memory_reserver = decoded_memory_reserver
        if format not in _SUPPORTED_IMAGE_FORMATS:
            raise ValueError(f"format must be one of {_SUPPORTED_IMAGE_FORMATS}, got {format!r}")
        self._format = format
        self._device = device

    def _postprocess(self, image: Image.Image) -> Union[Image.Image, torch.Tensor, np.ndarray]:
        if self._format == "pt":
            from torchvision.transforms import ToTensor

            return ToTensor()(image).to(device=self._device)
        if self._format == "np":
            # uint8 HWC array; the downstream HF processor rescales/permutes.
            return np.asarray(image)
        return image

    def _postprocess_decoded(self, image: torch.Tensor) -> Union[torch.Tensor, np.ndarray]:
        """Match `_postprocess` for a uint8 RGB ``(3, H, W)`` tensor.

        Keeps torch calls to a minimum: each one releases and re-acquires the
        GIL, which is slow while other threads are running Python code.
        """
        if self._format == "np":
            # torchvision decodes into an HWC buffer, so RGB needs no copy here.
            return np.ascontiguousarray(image.numpy().transpose(1, 2, 0))
        return (
            image.to(dtype=torch.get_default_dtype(), memory_format=torch.contiguous_format)
            .div_(255)
            .to(device=self._device)
        )

    # Whether `load_base64` enforces `_MAX_RESPONSE_BYTES`.
    _limit_base64 = False

    def with_base64_limit(self) -> Self:
        """Return a copy whose `load_base64` enforces `_MAX_RESPONSE_BYTES`."""
        loader = copy.copy(self)
        loader._limit_base64 = True
        return loader

    def load_bytes(self, data: bytes) -> Union[Image.Image, torch.Tensor, np.ndarray, ImageData]:
        image = None
        if self._format in ("np", "pt"):
            decoded = _decode_jpeg_image(data)
            if decoded is not None:
                image = self._postprocess_decoded(decoded)
        if image is None:
            try:
                pil_image = _load_and_convert_image(BytesIO(data), self._decoded_memory_reserver)
            except OSError:
                raise ValueError("Invalid image data") from None
            image = self._postprocess(pil_image)
        if self._sourced:
            return ImageData(image, MultimodalHasher.source_digest(data).hex())
        return image

    def load_base64(
        self, media_type: str, data: str
    ) -> Union[Image.Image, torch.Tensor, np.ndarray]:
        if self._limit_base64:
            return super().load_base64(media_type, data)
        return self.load_bytes(base64.b64decode(data))


class AudioMediaIO(BaseMediaIO[tuple[np.ndarray, int] | AudioData]):
    """I/O for the audio modality."""

    _data_uri_mime_prefix: ClassVar[Optional[str]] = "audio/"
    _modality = "audio"

    def __init__(
        self, decoded_memory_reserver: Optional[_DecodedMemoryReserver] = None, **kwargs
    ) -> None:
        self._decoded_memory_reserver = decoded_memory_reserver
        if kwargs:
            logger.warning(
                "AudioMediaIO received unexpected kwargs %s; kwargs will be ignored.",
                sorted(kwargs),
            )

    def load_bytes(self, data: bytes) -> tuple[np.ndarray, int] | AudioData:
        try:
            audio = self._read(BytesIO(data))
        except soundfile.LibsndfileError:
            raise ValueError("Invalid audio data") from None
        if self._sourced:
            return AudioData(*audio, raw_bytes_hash=MultimodalHasher.source_digest(data).hex())
        return audio

    def _read(self, source: Union[BytesIO, str]) -> Tuple[np.ndarray, int]:
        if self._decoded_memory_reserver is None:
            return _read_audio_with_limit(source)

        reservation = None
        try:
            # Read metadata and samples from the same handle. Reserve the decoded
            # output before allocation; libsndfile's internal buffers are excluded.
            with _BoundedAudioSoundFile(source) as audio:
                frames, channels = audio.frames, audio.channels
                if frames < 0 or channels < 1:
                    raise ValueError("invalid audio frame or channel count")
                if frames == _SF_UNKNOWN_FRAMES:
                    return self._read_unknown_length(audio, channels)
                if frames * channels > _MAX_AUDIO_SAMPLES:
                    raise ValueError(
                        f"Audio input decodes to more than {_MAX_AUDIO_SAMPLES} samples "
                        f"(frames x channels), the maximum allowed. Got {frames * channels} samples."
                    )
                decoded_bytes = frames * channels * _AUDIO_DTYPE.itemsize
                reservation = self._decoded_memory_reserver(decoded_bytes, decoded_bytes)
                shape = (frames,) if channels == 1 else (frames, channels)
                samples = np.empty(shape, dtype=_AUDIO_DTYPE)
                decoded = audio.read(frames=frames, out=samples)
                if decoded.shape != samples.shape:
                    # Compressed headers may overestimate frames. Drop the decoder's
                    # view before shrinking the owning allocation and its budget.
                    decoded_shape = decoded.shape
                    decoded = None
                    samples.resize(decoded_shape)
                sample_rate = audio.samplerate
            reservation.commit(samples.nbytes)
            return samples, sample_rate
        except BaseException:
            _cancel_decode(reservation)
            raise
        finally:
            samples = decoded = None
            if reservation is not None:
                reservation.release()

    def _read_unknown_length(
        self, audio: soundfile.SoundFile, channels: int
    ) -> Tuple[np.ndarray, int]:
        """Read an unknown-length stream in bounded, budgeted chunks."""
        reserver = self._decoded_memory_reserver
        assert reserver is not None
        max_frames = _MAX_AUDIO_SAMPLES // channels
        too_many_samples = (
            f"Audio input decodes to more than {_MAX_AUDIO_SAMPLES} samples "
            f"(frames x channels), the maximum allowed."
        )
        chunks: List[np.ndarray] = []
        reservations: List[Tuple[_DecodedMemoryReservation, int]] = []
        concatenation_reservation: Optional[_DecodedMemoryReservation] = None
        total_frames = 0
        try:
            while True:
                chunk_frames = min(16384, max_frames + 1 - total_frames)
                chunk_bytes = chunk_frames * channels * _AUDIO_DTYPE.itemsize
                reservation = reserver(chunk_bytes, chunk_bytes)
                reservations.append((reservation, 0))
                shape = (chunk_frames,) if channels == 1 else (chunk_frames, channels)
                samples = np.empty(shape, dtype=_AUDIO_DTYPE)
                decoded = audio.read(frames=chunk_frames, out=samples)
                read_frames = len(decoded)
                if total_frames + read_frames > max_frames:
                    raise ValueError(
                        f"{too_many_samples} Read {(total_frames + read_frames) * channels} samples."
                    )
                if read_frames != chunk_frames:
                    decoded = None
                    samples.resize((read_frames,) if channels == 1 else (read_frames, channels))
                    reservation.shrink(samples.nbytes)
                if read_frames:
                    chunks.append(samples)
                    reservations[-1] = (reservation, samples.nbytes)
                total_frames += read_frames
                if read_frames < chunk_frames:
                    break

            if chunks:
                total_bytes = sum(size for _, size in reservations)
                concatenation_reservation = reserver(total_bytes, 0)
                result = np.concatenate(chunks)
                chunks.clear()
                concatenation_reservation.release()
                concatenation_reservation = None
            else:
                shape = (0,) if channels == 1 else (0, channels)
                result = np.empty(shape, dtype=_AUDIO_DTYPE)
            for reservation, size in reservations:
                reservation.commit(size)
            return result, audio.samplerate
        except BaseException:
            if reservations:
                _cancel_decode(reservations[-1][0])
            raise
        finally:
            chunks.clear()
            if concatenation_reservation is not None:
                concatenation_reservation.release()
            for reservation, _ in reservations:
                reservation.release()


class VideoMediaIO(BaseMediaIO[VideoData]):
    """Video I/O with a 200 MiB encoded-input limit and coupled sampling kwargs."""

    _data_uri_mime_prefix: ClassVar[Optional[str]] = "video/"
    _modality = "video"

    def __init__(
        self,
        num_frames: int = 10,
        fps: int = 30,
        format: str = "np",
        device: str = "cpu",
        extract_audio: bool = False,
        max_decoded_frame_bytes: Optional[int] = None,
        decoded_memory_reserver: Optional[_DecodedMemoryReserver] = None,
        enable_fast_seek: bool = False,
        select_video_frames: Optional[VideoFrameSelector] = None,
    ) -> None:
        if format not in _SUPPORTED_VIDEO_FORMATS:
            raise ValueError(f"format must be one of {_SUPPORTED_VIDEO_FORMATS}, got {format!r}")
        if max_decoded_frame_bytes is not None and max_decoded_frame_bytes <= 0:
            raise ValueError("max_decoded_frame_bytes must be positive")
        # A JSON string such as "false" is truthy and would turn the seek on.
        if not isinstance(enable_fast_seek, bool):
            raise ValueError(f"enable_fast_seek must be a boolean, got {enable_fast_seek!r}")
        self._num_frames = num_frames
        self._fps = fps
        self._format = format
        self._device = device
        self._extract_audio = extract_audio
        self._max_decoded_frame_bytes = max_decoded_frame_bytes
        self._decoded_memory_reserver = decoded_memory_reserver
        self._enable_fast_seek = enable_fast_seek
        self._select_video_frames = select_video_frames

    @classmethod
    def merge_kwargs(
        cls,
        default_kwargs: Optional[Dict[str, Any]],
        runtime_kwargs: Optional[Dict[str, Any]],
    ) -> Dict[str, Any]:
        merged = super().merge_kwargs(default_kwargs, runtime_kwargs)
        limit = (default_kwargs or {}).get("max_decoded_frame_bytes")
        if limit is not None:
            requested = merged.get("max_decoded_frame_bytes")
            merged["max_decoded_frame_bytes"] = (
                limit if requested is None else min(limit, requested)
            )
        # `fps` and `num_frames` together determine the time window of the
        # sampled clip. If a request overrides one without the other, keeping
        # the server's value for the unmentioned key produces a clip that
        # likely does not match the client's intent. Drop the unmentioned
        # default so the loader falls back to its built-in for that key.
        if runtime_kwargs:
            if "num_frames" in runtime_kwargs and "fps" not in runtime_kwargs:
                merged.pop("fps", None)
            elif "fps" in runtime_kwargs and "num_frames" not in runtime_kwargs:
                merged.pop("num_frames", None)
        return merged

    def load_bytes(self, data: bytes) -> VideoData:
        _check_media_size(len(data), _MAX_RESPONSE_BYTES)
        # In-memory fast path when cv2 has a stream-buffered backend; spill
        # to a tempfile otherwise so cv2 can open it by path. The tempfile
        # is unlinked on context exit; the inode survives until cv2 closes
        # its own fd (Linux semantics), so the decode inside the `with`
        # block reads safely.
        raw_bytes_hash = MultimodalHasher.source_digest(data).hex()
        cv2_backend = _select_cv2_stream_buffered_backend()
        if cv2_backend is not None:
            return _load_video_by_cv2(
                data,
                self._num_frames,
                self._fps,
                self._format,
                self._device,
                extract_audio=self._extract_audio,
                cv2_backend=cv2_backend,
                raw_bytes_hash=raw_bytes_hash,
                max_decoded_frame_bytes=self._max_decoded_frame_bytes,
                decoded_memory_reserver=self._decoded_memory_reserver,
                enable_fast_seek=self._enable_fast_seek,
                select_video_frames=self._select_video_frames,
            )
        with tempfile.NamedTemporaryFile(suffix=".mp4", dir=_VIDEO_TEMPFILE_DIR) as tmp:
            tmp.write(data)
            tmp.flush()
            return _load_video_by_cv2(
                tmp.name,
                self._num_frames,
                self._fps,
                self._format,
                self._device,
                extract_audio=self._extract_audio,
                raw_bytes_hash=raw_bytes_hash,
                max_decoded_frame_bytes=self._max_decoded_frame_bytes,
                decoded_memory_reserver=self._decoded_memory_reserver,
                enable_fast_seek=self._enable_fast_seek,
                select_video_frames=self._select_video_frames,
            )

    def load_file(self, url: str) -> VideoData:
        return self.load_bytes(_safe_read_local_file(url, max_bytes=_MAX_RESPONSE_BYTES))


MEDIA_IO_REGISTRY: Mapping[MediaModality, Type[BaseMediaIO]] = MappingProxyType(
    {
        "image": ImageMediaIO,
        "video": VideoMediaIO,
        "audio": AudioMediaIO,
    }
)

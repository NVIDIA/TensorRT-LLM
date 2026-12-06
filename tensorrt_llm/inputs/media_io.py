# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Generic I/O interfaces for the supported multimodal modalities."""

import asyncio
import base64
import errno
import functools
import ipaddress
import math
import os
import socket
import struct
import tempfile
import threading
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import Executor, ProcessPoolExecutor
from contextlib import closing, contextmanager
from contextvars import ContextVar, copy_context
from dataclasses import dataclass
from io import BufferedIOBase, BytesIO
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
from blake3 import blake3
from packaging.version import Version
from PIL import Image

from tensorrt_llm.inputs.multimodal_data import AudioData, MediaModality, VideoData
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
        samples = video.audio.samples
        if isinstance(samples, torch.Tensor):
            total += samples.numel() * samples.element_size()
        elif isinstance(samples, np.ndarray):
            total += samples.nbytes
        else:
            raise TypeError(f"unsupported decoded audio type: {type(samples).__name__}")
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
    converted.paste(image, mask=image.split()[3])  # 3 is the alpha channel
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
# 800 MiB as float64.
_MAX_AUDIO_SAMPLES = _MAX_RESPONSE_BYTES // 2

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


def _validate_url(url: str) -> None:
    """Validate that *url* points to a public, non-internal HTTP(S) resource.

    Raises ``RuntimeError`` for URLs that target non-global addresses or that
    use a scheme other than http / https. Setting
    ``TRTLLM_MEDIA_ALLOW_PRIVATE_URLS=1`` skips the non-global-address
    rejection (scheme, hostname, and multicast checks still apply); see
    ``_ALLOW_PRIVATE_URLS_ENV`` above for the security tradeoff.

    Async fetches repeat the address check in the resolver used by their TCP
    connector, so the address admitted here cannot be replaced with an unsafe
    one before connection.
    """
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
        resp = requests.get(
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


def _load_and_convert_image(image):
    image = Image.open(image)
    image.load()
    return convert_image_mode(image, "RGB")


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
        if decoded_memory_reserver is not None:
            channels = 1 if mono else len(frame.layout.channels)
            retained_bytes = frame.samples * channels * np.dtype(np.float32).itemsize
            reservation = decoded_memory_reserver(retained_bytes, retained_bytes)
            reservations.append((reservation, retained_bytes))
        chunk = _audio_frame_to_array(frame, mono)
        if decoded_memory_reserver is not None and (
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


def _read_isobmff_box(reader: BinaryIO, box_start: int, parent_end: int) -> tuple[bytes, int, int]:
    """Return the box type and payload extent within its parent."""
    reader.seek(box_start)
    header = reader.read(min(8, parent_end - box_start))
    if len(header) != 8:
        raise ValueError("truncated ISO-BMFF box header")
    size = int.from_bytes(header[:4], "big")
    kind = header[4:]
    if size == 1:
        extended = reader.read(min(8, parent_end - box_start - 8))
        if len(extended) != 8:
            raise ValueError("truncated ISO-BMFF extended size")
        size = int.from_bytes(extended, "big")
    elif size == 0:
        size = parent_end - box_start

    payload_start = reader.tell()
    box_end = box_start + size
    if box_end < payload_start or box_end > parent_end:
        raise ValueError("invalid ISO-BMFF box extent")
    if kind == b"ftyp" and (
        size > _MAX_FTYP_BOX_BYTES or box_end - payload_start < 8 or (box_end - payload_start) % 4
    ):
        raise ValueError("invalid or oversized ISO-BMFF file type box")
    return kind, payload_start, box_end


def _isobmff_brands(data: bytes | bytearray | memoryview) -> frozenset[bytes] | None:
    """Read major and compatible brands from a bounded, complete leading file type box."""
    # The largest box header is 16 bytes. Copy brand data only after its extent is known.
    try:
        kind, brands_at, box_end = _read_isobmff_box(BytesIO(bytes(data[:16])), 0, len(data))
    except ValueError:
        return None
    if kind != b"ftyp":
        return None
    payload = bytes(data[brands_at:box_end])
    brands = {payload[:4]}
    # Skip the minor version between the major and compatible brands.
    for off in range(8, len(payload), 4):
        brands.add(payload[off : off + 4])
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


# Avoid indexing dense selections. Estimate the cost of the extra capture and
# each discontiguous byte range in units of sequentially decoded pictures.
_VIDEO_SEEK_SETUP_FRAMES = 96
_VIDEO_SEEK_OVERHEAD_FRAMES = 2
_VIDEO_DECODE_THREADS = 16
_VIDEO_SEEK_READ_AHEAD = _VIDEO_DECODE_THREADS + 16  # Maximum AVC reorder depth.
_VERIFIED_OPENCV = ("5.0.0", "5.1.0")
_VIDEO_SEEK_MAX_DECODE_RATIO = 1 / 3
_VIDEO_SEEK_MAX_WINDOW_BYTES = 8 * 1024 * 1024
# 4096 box headers cover ordinary flat MP4s. An 8 MiB ctts with one entry
# per sample describes over 9.7 hours at 30 fps.
_ISO_MAX_BOXES = 4096
_ISO_MAX_TABLE_BYTES = 8 * 1024 * 1024
# Bound the working set for sample-level arrays and reads of interleaved media.
_ISO_MAX_SAMPLES = 1 << 20
_ISO_SCAN_BLOCK_BYTES = 1 << 20
_ISO_MAX_GOP_FRAMES = 256
_ISO_MAX_SAMPLE_ENTRY_BYTES = 64 << 10
_ISO_IDENTITY_MATRIX = bytes.fromhex(
    "00010000 00000000 00000000 00000000 00010000 00000000 00000000 00000000 40000000"
)


@dataclass(frozen=True)
class _VideoSeekIndex:
    sync: np.ndarray
    offsets: np.ndarray
    sizes: np.ndarray
    presentation: np.ndarray
    sample_entry: bytes
    timescale: int
    delta: int
    first_cts: int


def _is_local_avc_sei(nal: bytes) -> bool:
    """Recognize buffering period, picture timing and recovery point messages."""
    # SEI payload sizes count RBSP bytes, excluding emulation-prevention bytes.
    rbsp = nal[1:].replace(b"\x00\x00\x03", b"\x00\x00")
    end = len(rbsp) - 1
    if end <= 0 or rbsp[end] != 0x80:
        return False
    pos = 0
    while pos < end:
        # An extended payload type (leading 0xff) is outside the allowed set.
        if rbsp[pos] not in (0, 1, 6):
            return False
        pos += 1
        size = 0
        while pos < end and rbsp[pos] == 0xFF:
            size += 255
            pos += 1
        if pos == end:
            return False
        pos += 1 + size + rbsp[pos]
    return pos == end


def _check_avc_samples(
    reader: BinaryIO, offsets: np.ndarray, sizes: np.ndarray, sync: np.ndarray
) -> None:
    """Accept one coded AVC slice per sample, with parameter sets carried by avcC."""
    is_sync = np.zeros(len(sizes), dtype=bool)
    is_sync[sync] = True
    ends = offsets + sizes
    initial_sei: set[bytes] = set()
    first = 0
    while first < len(sizes):
        start = int(offsets[first])
        limit = np.searchsorted(ends, start + _ISO_SCAN_BLOCK_BYTES, side="right")
        # Finish sample zero before comparing later SEI units against its metadata.
        stop = max(first + 1, int(limit)) if first else 1
        size = int(ends[stop - 1]) - start
        reader.seek(start)
        block = reader.read(size)
        if len(block) != size:
            raise ValueError("truncated video sample data")
        # View a four-byte length field at any byte offset, including unaligned starts.
        lengths = np.ndarray((len(block) - 3,), dtype=">u4", buffer=block, strides=(1,))
        data = np.frombuffer(block, dtype=np.uint8)
        nal = offsets[first:stop] - start
        end = ends[first:stop] - start
        expected_idr = is_sync[first:stop]
        seen_slice = np.zeros(stop - first, dtype=bool)
        for _ in range(16):
            if np.any(nal + 5 > end):
                raise ValueError("truncated AVC NAL header")
            length = lengths[nal]
            header = data[nal + 4]
            kind = header & 0x1F
            next_nal = nal + 4 + length
            # End-of-sequence and end-of-stream can consist of the NAL header alone.
            header_only = (kind == 10) | (kind == 11)
            if (
                np.any(length < np.where(header_only, 1, 2))
                or np.any(next_nal > end)
                or np.any(header & 0x80)
            ):
                raise ValueError("invalid AVC sample extent or NAL header")
            coded = (kind == 1) | (kind == 5)
            if np.any(coded & seen_slice) or np.any(data[nal[coded] + 5] & 0x80 == 0):
                raise ValueError("expected one AVC slice starting at macroblock zero")
            if np.any(coded & ((kind == 5) != expected_idr)) or np.any(
                (kind == 5) & (header & 0x60 == 0)
            ):
                raise ValueError("sync sample table disagrees with AVC IDRs")
            sei = kind == 6
            prefix = ~seen_slice & ((kind == 9) | sei)
            suffix = seen_slice & (kind >= 10) & (kind <= 12)
            if np.any(~(coded | prefix | suffix)):
                raise ValueError("unsupported in-band AVC metadata or NAL type")
            for lo, hi in zip(nal[sei] + 4, next_nal[sei]):
                unit = block[lo:hi]
                if first == 0:
                    initial_sei.add(unit)
                elif unit not in initial_sei and not _is_local_avc_sei(unit):
                    raise ValueError("unsupported AVC SEI message")
            seen_slice |= coded
            more = next_nal < end
            if np.any(~more & ~seen_slice):
                raise ValueError("missing AVC slice")
            if not np.any(more):
                break
            nal, end = next_nal[more], end[more]
            expected_idr, seen_slice = expected_idr[more], seen_slice[more]
        else:
            raise ValueError("too many AVC NAL units in a sample")
        first = stop


def _read_avc_sample_index(reader: BinaryIO, frame_count: int) -> _VideoSeekIndex | None:
    """Read the sample extents and presentation timeline of a closed-GOP AVC track."""
    try:
        source_end = reader.seek(0, os.SEEK_END)
        headers = 0

        def read_at(offset: int, size: int, limit: int) -> bytes:
            if offset + size > limit:
                raise ValueError("truncated MP4 metadata")
            reader.seek(offset)
            data = reader.read(size)
            if len(data) != size:
                raise ValueError("truncated MP4 metadata")
            return data

        def read_table(extent: tuple[int, int]) -> bytes:
            offset, limit = extent
            if limit - offset > _ISO_MAX_TABLE_BYTES:
                raise ValueError("MP4 table too large")
            return read_at(offset, limit - offset, limit)

        def boxes(offset: int, limit: int) -> list[tuple[bytes, int, int]]:
            nonlocal headers
            children = []
            while offset < limit:
                headers += 1
                if headers > _ISO_MAX_BOXES:
                    raise ValueError("too many MP4 boxes")
                box = _read_isobmff_box(reader, offset, limit)
                children.append(box)
                offset = box[2]
            return children

        def one(children: list[tuple[bytes, int, int]], kind: bytes) -> tuple[int, int]:
            matches = [(lo, hi) for tag, lo, hi in children if tag == kind]
            if len(matches) != 1:
                raise ValueError(f"expected one {kind!r} box, found {len(matches)}")
            return matches[0]

        def entry_count(header: bytes, max_version: int = 0) -> int:
            if len(header) < 8 or header[0] > max_version or header[1:4] != bytes(3):
                raise ValueError("truncated or unsupported MP4 table header")
            return int.from_bytes(header[4:8], "big")

        def single_entry(extent: tuple[int, int]) -> tuple[bytes, int, int]:
            offset, limit = extent
            if entry_count(read_at(offset, 8, limit)) != 1:
                raise ValueError("expected a single MP4 table entry")
            children = boxes(offset + 8, limit)
            if len(children) != 1:
                raise ValueError("MP4 table entry count disagrees with its contents")
            return children[0]

        def timescale(extent: tuple[int, int]) -> int:
            offset, limit = extent
            version = read_at(offset, 1, limit)[0]
            if version > 1:
                raise ValueError("unsupported MP4 timescale header")
            scale = int.from_bytes(read_at(offset + (20 if version else 12), 4, limit), "big")
            if not 0 < scale < 2**31:
                raise ValueError("invalid MP4 timescale")
            return scale

        top = boxes(0, source_end)
        one(top, b"ftyp")
        movie = boxes(*one(top, b"moov"))
        if any(tag == b"moof" for tag, _, _ in top) or any(tag == b"mvex" for tag, _, _ in movie):
            raise ValueError("fragmented MP4")
        video_tracks = []
        for movie_kind, track_start, track_end in movie:
            if movie_kind != b"trak":
                continue
            track_boxes = boxes(track_start, track_end)
            media_boxes = boxes(*one(track_boxes, b"mdia"))
            hdlr_start, hdlr_end = one(media_boxes, b"hdlr")
            handler = read_at(hdlr_start, 12, hdlr_end)
            if handler[:4] != bytes(4):
                raise ValueError("unsupported MP4 handler")
            media_info = boxes(*one(media_boxes, b"minf"))
            data_ref = one(boxes(*one(media_info, b"dinf")), b"dref")
            ref_kind, ref_start, ref_end = single_entry(data_ref)
            if (
                ref_kind != b"url "
                or ref_end - ref_start != 4
                or read_at(ref_start, 4, ref_end) != b"\0\0\0\1"
            ):
                raise ValueError("external MP4 data references are unsupported")
            sample_table = boxes(*one(media_info, b"stbl"))
            stsd_start, stsd_end = one(sample_table, b"stsd")
            codec, desc_start, desc_end = single_entry((stsd_start, stsd_end))
            if read_at(desc_start + 6, 2, desc_end) != b"\0\1":
                raise ValueError("invalid sample description data reference")
            if handler[8:12] == b"soun" and codec == b"mp4a":
                continue
            if handler[8:12] != b"vide" or codec != b"avc1":
                raise ValueError("expected AVC video and optional AAC audio")
            tkhd_start, tkhd_end = one(track_boxes, b"tkhd")
            track_version = read_at(tkhd_start, 1, tkhd_end)[0]
            if track_version > 1:
                raise ValueError("unsupported MP4 track header")
            matrix = read_at(tkhd_start + (52 if track_version else 40), 36, tkhd_end)
            if matrix != _ISO_IDENTITY_MATRIX:
                raise ValueError("transformed video track")
            # VisualSampleEntry has 78 fixed bytes before its child boxes.
            if desc_start + 78 > desc_end:
                raise ValueError("truncated AVC sample description")
            entry_start = stsd_start + 8  # FullBox header and entry_count precede the box.
            if desc_end - entry_start > _ISO_MAX_SAMPLE_ENTRY_BYTES:
                raise ValueError("oversized AVC sample description")
            config_start, config_end = one(boxes(desc_start + 78, desc_end), b"avcC")
            config = read_at(config_start, config_end - config_start, config_end)
            if len(config) < 7 or config[0] != 1 or config[4] & 3 != 3:
                raise ValueError("expected AVC with four-byte NAL lengths")
            cursor = 5
            for nal_type, count_mask in ((7, 31), (8, 255)):  # SPS list, then PPS list.
                if cursor >= len(config) or not (config[cursor] & count_mask):
                    raise ValueError("missing AVC parameter sets")
                parameter_count = config[cursor] & count_mask
                cursor += 1
                for _ in range(parameter_count):
                    length = int.from_bytes(config[cursor : cursor + 2], "big")
                    cursor += 2
                    if (
                        length < 2
                        or cursor + length > len(config)
                        or config[cursor] & 0x9F != nal_type
                    ):
                        raise ValueError("invalid AVC parameter set")
                    cursor += length
            sample_entry = read_at(entry_start, desc_end - entry_start, desc_end)
            video_tracks.append((track_boxes, media_boxes, sample_table, sample_entry))

        if len(video_tracks) != 1:
            raise ValueError("expected a single video track")
        track, media, table, avc_entry = video_tracks[0]
        scale = timescale(one(media, b"mdhd"))
        if any(tag in (b"stps", b"sgpd", b"sbgp", b"stz2") for tag, _, _ in table):
            raise ValueError("unsupported partial sync samples, sample groups or compact sizes")

        timing = read_table(one(table, b"stts"))
        if entry_count(timing) != 1 or len(timing) != 16:
            raise ValueError("expected a constant sample duration")
        count = int.from_bytes(timing[8:12], "big")
        delta = int.from_bytes(timing[12:16], "big")
        if count != frame_count or not 0 < delta < 2**31 or not 0 < count <= _ISO_MAX_SAMPLES:
            raise ValueError("inconsistent MP4 sample timing")

        sync = read_table(one(table, b"stss"))
        entries = entry_count(sync)
        if not 0 < entries <= count or len(sync) != 8 + 4 * entries:
            raise ValueError("invalid sync sample count")
        samples = np.frombuffer(sync, dtype=">u4", offset=8).astype(np.int64) - 1
        if samples[0] != 0 or samples[-1] >= count or np.any(np.diff(samples) <= 0):
            raise ValueError("invalid sync sample ordinals")

        if np.max(np.diff(samples, append=count)) > _ISO_MAX_GOP_FRAMES:
            raise ValueError("video GOP exceeds the seek distance limit")

        def chunk_table(kind: bytes, dtype: str, columns: int = 1) -> np.ndarray:
            raw = read_table(one(table, kind))
            n_entries = entry_count(raw)
            if n_entries == 0 or len(raw) != 8 + n_entries * np.dtype(dtype).itemsize * columns:
                raise ValueError(f"invalid {kind!r} entry count")
            return np.frombuffer(raw, dtype=dtype, offset=8).reshape(n_entries, columns)

        mdat_start, mdat_end = one(top, b"mdat")
        offset_kind = b"co64" if any(tag == b"co64" for tag, _, _ in table) else b"stco"
        if offset_kind == b"co64" and any(tag == b"stco" for tag, _, _ in table):
            raise ValueError("ambiguous chunk offsets")
        offsets = chunk_table(offset_kind, ">u8" if offset_kind == b"co64" else ">u4").ravel()
        if np.any(offsets < mdat_start) or np.any(offsets >= mdat_end):
            raise ValueError("video chunk lies outside media data")
        # The enclosing file size bounds the conversion from uint64 to int64.
        available = np.diff(offsets.astype(np.int64), append=mdat_end)

        chunk_runs = chunk_table(b"stsc", ">u4", 3)
        first_chunks = chunk_runs[:, 0].astype(np.int64)
        run_lengths = np.diff(first_chunks, append=len(offsets) + 1)
        if (
            first_chunks[0] != 1
            or np.any(run_lengths <= 0)
            or np.any(chunk_runs[:, 1] == 0)
            or np.any(chunk_runs[:, 2] != 1)
        ):
            raise ValueError("invalid sample-to-chunk mapping")
        samples_per_chunk = np.repeat(chunk_runs[:, 1].astype(np.int64), run_lengths)
        if samples_per_chunk.sum() != count:
            raise ValueError("chunks do not cover the video sample table")

        sizes = read_table(one(table, b"stsz"))
        if len(sizes) < 12 or sizes[:4] != bytes(4) or int.from_bytes(sizes[8:12], "big") != count:
            raise ValueError("sample sizes disagree with sample timing")
        fixed_size = int.from_bytes(sizes[4:8], "big")
        if fixed_size:
            if len(sizes) != 12:
                raise ValueError("invalid fixed sample size")
            sample_bytes = np.full(count, fixed_size, dtype=np.int64)
        else:
            if len(sizes) != 12 + count * 4:
                raise ValueError("invalid variable sample sizes")
            sample_bytes = np.frombuffer(sizes, dtype=">u4", offset=12).astype(np.int64)
        if np.any(sample_bytes < 6) or np.any(sample_bytes > _VIDEO_SEEK_MAX_WINDOW_BYTES):
            raise ValueError("undersized or oversized AVC sample")

        first_samples = np.cumsum(samples_per_chunk) - samples_per_chunk
        byte_prefix = np.empty(count + 1, dtype=np.int64)
        byte_prefix[0] = 0
        np.cumsum(sample_bytes, out=byte_prefix[1:])
        chunk_bytes = np.diff(byte_prefix[np.append(first_samples, count)])
        if np.any(chunk_bytes > available):
            raise ValueError("overlapping or truncated video chunks")
        chunk_base = offsets.astype(np.int64) - byte_prefix[first_samples]
        sample_offsets = byte_prefix[:-1] + np.repeat(chunk_base, samples_per_chunk)

        # Each ctts run shifts consecutive decode ordinals by the same number
        # of frames. Subtract the first CTS to obtain presentation ordinals.
        first_cts = 0
        presentation = np.arange(count, dtype=np.int64)
        if any(tag == b"ctts" for tag, _, _ in table):
            payload = read_table(one(table, b"ctts"))
            entries = entry_count(payload, max_version=1)
            if not 0 < entries <= count or len(payload) != 8 + 8 * entries:
                raise ValueError("invalid composition offset table")
            values = np.frombuffer(payload, dtype=">u4", offset=8).reshape(-1, 2)
            runs = values[:, 0].astype(np.int64)
            # FFmpeg reads both ctts versions as signed offsets.
            composition_offsets = values[:, 1].view(">i4").astype(np.int64)
            if np.any(runs == 0) or runs.sum() != count or np.any(composition_offsets % delta):
                raise ValueError("composition offsets disagree with sample timing")
            shifts = composition_offsets // delta
            presentation += np.repeat(shifts, runs)
            first_slot = int(np.min(presentation))
            first_cts = first_slot * delta
            presentation -= first_slot
            if np.max(presentation) >= count or len(np.unique(presentation)) != count:
                raise ValueError("composition timeline has gaps or overlaps")
            gop_last = np.append(samples[1:], count) - 1
            if (
                not np.array_equal(presentation[samples], samples)
                or np.any(np.minimum.reduceat(presentation, samples) != samples)
                or np.any(np.maximum.reduceat(presentation, samples) != gop_last)
            ):
                raise ValueError("presentation order crosses a sync sample boundary")

        if any(tag == b"edts" for tag, _, _ in track):
            edit_extent = one(boxes(*one(track, b"edts")), b"elst")
            if edit_extent[1] - edit_extent[0] not in (20, 28):
                raise ValueError("expected a single edit")
            edit = read_table(edit_extent)
            if (
                entry_count(edit, max_version=1) != 1
                or len(edit) != (28 if edit[0] else 20)
                or edit[-4:] != b"\0\1\0\0"
            ):
                raise ValueError("expected a single normal-rate edit")
            width = 8 if edit[0] else 4
            duration = int.from_bytes(edit[8 : 8 + width], "big")
            media_time = int.from_bytes(edit[8 + width : -4], "big", signed=True)
            movie_scale = timescale(one(movie, b"mvhd"))
            end_time = media_time + (duration * scale + movie_scale // 2) // movie_scale
            last_cts = first_cts + (count - 1) * delta
            if media_time != first_cts or media_time < 0 or last_cts >= end_time:
                raise ValueError("edit does not expose the full video presentation timeline")

        return _VideoSeekIndex(
            samples, sample_offsets, sample_bytes, presentation, avc_entry, scale, delta, first_cts
        )
    except (OSError, ValueError, OverflowError) as exc:
        logger.debug(f"Video sample index rejected: {exc}")
        return None


def _can_skip_video_frames(indices: Sequence[int]) -> bool:
    # Even one contiguous range must open a capture and decode every requested picture.
    minimum_cost = _VIDEO_SEEK_SETUP_FRAMES + _VIDEO_SEEK_OVERHEAD_FRAMES + len(indices)
    return minimum_cost <= (indices[-1] + 1) * _VIDEO_SEEK_MAX_DECODE_RATIO


def _cv2_can_seek() -> bool:
    version = _get_cv2().__version__
    if version in _VERIFIED_OPENCV:
        return True
    logger.info_once(
        f"Sampled video decoding is disabled for OpenCV {version}. Using sequential decoding.",
        key="video_unverified_opencv",
    )
    return False


def _plan_video_seeks(
    indices: Sequence[int], index: _VideoSeekIndex
) -> list[tuple[int, int]] | None:
    """Select complete closed GOPs so the decoder can verify every presentation slot."""
    gops = np.unique(np.searchsorted(index.sync, indices, side="right") - 1)
    if gops[0] != 0:
        logger.debug("Sampled video skipped: first interval omits initial decoder state")
        return None
    ranges: list[tuple[int, int]] = []
    selected_bytes = 0
    for gop in gops:
        start = int(index.sync[gop])
        end = int(index.sync[gop + 1]) if gop + 1 < len(index.sync) else len(index.sizes)
        gop_bytes = int(index.sizes[start:end].sum())
        if gop_bytes > _VIDEO_SEEK_MAX_WINDOW_BYTES:
            logger.debug("Sampled video skipped: compressed GOP exceeds byte limit")
            return None
        selected_bytes += gop_bytes
        if ranges and ranges[-1][1] == start:
            ranges[-1] = (ranges[-1][0], end)
        else:
            ranges.append((start, end))

    cost = _VIDEO_SEEK_SETUP_FRAMES + sum(
        end - start + _VIDEO_SEEK_OVERHEAD_FRAMES for start, end in ranges
    )
    if cost > (indices[-1] + 1) * _VIDEO_SEEK_MAX_DECODE_RATIO:
        logger.debug(f"Sampled video skipped: cost {cost} for {indices[-1] + 1} sequential frames")
        return None
    if selected_bytes > index.sizes[: ranges[-1][1]].sum() * _VIDEO_SEEK_MAX_DECODE_RATIO:
        logger.debug("Sampled video skipped: selected GOPs exceed the compressed byte budget")
        return None
    logger.debug(f"Sampled video planned {len(ranges)} IDR ranges, estimated cost {cost} frames")
    return ranges


class _VideoSeekFailed(Exception):
    """The selected samples could not be decoded on their original presentation grid."""


def _mp4_box(kind: bytes, payload: bytes) -> bytes:
    return struct.pack(">I4s", 8 + len(payload), kind) + payload


def _mp4_table(kind: bytes, count: int, entries: bytes, version: int = 0) -> bytes:
    return _mp4_box(kind, struct.pack(">II", version << 24, count) + entries)


class _IndexedVideoStream(BufferedIOBase):
    """A seekable flat MP4 view. Chunk offsets point into the unchanged source file."""

    def __init__(self, reader: BinaryIO, index: _VideoSeekIndex, selected: np.ndarray) -> None:
        self.reader = reader
        source_size = reader.seek(0, os.SEEK_END)
        # The original file is the payload of a single mdat in this view. OpenCV's
        # MOV demuxer seeks to the original compressed samples via the co64 table.
        ftyp = _mp4_box(b"ftyp", b"isom\0\0\0\0isomavc1")
        count = len(selected)
        sizes = index.sizes[selected]

        stsd = _mp4_table(b"stsd", 1, index.sample_entry)
        stts = _mp4_table(b"stts", 1, struct.pack(">II", count, index.delta))
        # Each selected range is complete on both timelines, so their
        # concatenation preserves the composition offset of every sample.
        shifts = (index.presentation[selected] - selected) * index.delta + index.first_cts
        runs = np.flatnonzero(np.diff(shifts, prepend=shifts[0] - 1))
        composition = np.column_stack((np.diff(runs, append=count), shifts[runs]))
        ctts = _mp4_table(b"ctts", len(runs), composition.astype(">i4").tobytes(), version=1)
        sync = np.flatnonzero(np.isin(selected, index.sync)) + 1
        stss = _mp4_table(b"stss", len(sync), sync.astype(">u4").tobytes())
        stsc = _mp4_table(b"stsc", 1, struct.pack(">III", 1, 1, 1))
        stsz = _mp4_box(b"stsz", struct.pack(">III", 0, 0, count) + sizes.astype(">u4").tobytes())
        offset_bytes = count * 8
        co64 = _mp4_table(b"co64", count, bytes(offset_bytes))
        stbl = _mp4_box(b"stbl", stsd + stts + ctts + stss + stsc + stsz + co64)

        dref = _mp4_table(b"dref", 1, _mp4_box(b"url ", struct.pack(">I", 1)))
        vmhd = _mp4_box(b"vmhd", struct.pack(">I", 1) + bytes(8))
        minf = _mp4_box(b"minf", vmhd + _mp4_box(b"dinf", dref) + stbl)
        duration = count * index.delta
        timing = struct.pack(">IQQIQ", 1 << 24, 0, 0, index.timescale, duration)
        mdhd = _mp4_box(b"mdhd", timing + bytes(4))
        hdlr = _mp4_box(b"hdlr", bytes(8) + b"vide" + bytes(13))
        mdia = _mp4_box(b"mdia", mdhd + hdlr + minf)
        tkhd = _mp4_box(
            b"tkhd",
            struct.pack(">IQQIIQ", (1 << 24) | 3, 0, 0, 1, 0, duration)
            + bytes(16)
            + _ISO_IDENTITY_MATRIX
            + bytes(8),
        )
        mvhd = _mp4_box(
            b"mvhd",
            timing
            + struct.pack(">IH", 1 << 16, 1 << 8)
            + bytes(10)
            + _ISO_IDENTITY_MATRIX
            + bytes(24)
            + struct.pack(">I", 2),
        )
        movie = _mp4_box(b"moov", mvhd + _mp4_box(b"trak", tkhd + mdia))
        mdat_header = struct.pack(">I4sQ", 1, b"mdat", source_size + 16)
        # co64 ends the movie. Fill its offsets once the leading index size is
        # known, so probing never needs to scan media to reach the sample table.
        media_start = len(ftyp) + len(movie) + len(mdat_header)
        offsets = index.offsets[selected] + media_start
        self.prefix = ftyp + movie[:-offset_bytes] + offsets.astype(">u8").tobytes() + mdat_header
        self.media_end = media_start + source_size
        self.position = 0
        self.sample_ends = offsets + sizes
        self.allow_through(0)

    def allow_through(self, ordinal: int) -> None:
        # A decoder can buffer thread-delayed pictures and B-frames. Limit the
        # media exposed to each native call even if a coded picture is damaged.
        last = min(ordinal + _VIDEO_SEEK_READ_AHEAD, len(self.sample_ends) - 1)
        self.read_limit = int(self.sample_ends[last])

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = os.SEEK_SET) -> int:
        if whence == os.SEEK_CUR:
            offset += self.position
        elif whence == os.SEEK_END:
            offset += self.media_end
        if offset < 0:
            raise ValueError("negative video stream position")
        self.position = offset
        return offset

    def read(self, size: int) -> bytes:
        pos = self.position
        if pos < len(self.prefix):
            data = self.prefix[pos : pos + size]
        else:
            self.reader.seek(pos - len(self.prefix))
            data = self.reader.read(max(0, min(size, self.read_limit - pos)))
        self.position += len(data)
        return data


def _sampled_video_frames(
    video: str | bytes,
    capture: "cv2.VideoCapture",
    frame_count: int,
    indices: Sequence[int],
    check_cancelled: Callable[[], None],
) -> Iterator[tuple[int, "cv2.VideoCapture"]]:
    """Decode strictly increasing presentation indices from verified, independent GOPs."""
    if not _can_skip_video_frames(indices):
        logger.debug("Sampled video skipped: dense frame selection")
        return
    if os.getenv("OPENCV_FFMPEG_READ_ATTEMPTS") or os.getenv("OPENCV_FFMPEG_CAPTURE_OPTIONS"):
        logger.debug("Sampled video skipped: custom FFmpeg packet handling")
        return
    cv2 = _get_cv2()
    try:
        if not _cv2_can_seek():
            return
        if capture.get(cv2.CAP_PROP_BACKEND) != cv2.CAP_FFMPEG:
            logger.debug("Sampled video skipped: capture backend is not FFmpeg")
            return
        if _select_cv2_stream_buffered_backend() != cv2.CAP_FFMPEG:
            logger.debug("Sampled video skipped: FFmpeg stream reader is unavailable")
            return
        if capture.get(cv2.CAP_PROP_ORIENTATION_META):
            logger.debug("Sampled video skipped: rotated video")
            return
        reader = open(video, "rb") if isinstance(video, str) else BytesIO(video)
    except (cv2.error, OSError) as exc:
        logger.debug(f"Sampled video preflight unavailable: {exc}")
        return
    with reader:
        index = _read_avc_sample_index(reader, frame_count)
        if index is None:
            return
        ranges = _plan_video_seeks(indices, index)
        if ranges is None:
            return
        # A skipped sample can change decoder state, even if its GOP is omitted.
        end = ranges[-1][1]
        try:
            _check_avc_samples(
                reader, index.offsets[:end], index.sizes[:end], index.sync[index.sync < end]
            )
        except (OSError, ValueError) as exc:
            logger.debug(f"Video sample index rejected: {exc}")
            return
        selected = np.concatenate([np.arange(start, end) for start, end in ranges])
        wanted = iter(indices)
        target = next(wanted)
        try:
            view = _IndexedVideoStream(reader, index, selected)
            threads = int(capture.get(cv2.CAP_PROP_N_THREADS))
            if not 0 < threads <= _VIDEO_DECODE_THREADS:
                threads = _VIDEO_DECODE_THREADS
            sampled = cv2.VideoCapture(view, cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, threads])
            try:
                if not sampled.isOpened() or sampled.get(cv2.CAP_PROP_FRAME_COUNT) != len(selected):
                    raise _VideoSeekFailed("OpenCV could not open the selected sample index")
                origin = 0.0
                for ordinal, original in enumerate(selected):
                    check_cancelled()
                    view.allow_through(ordinal)
                    if not sampled.grab():
                        raise _VideoSeekFailed(f"OpenCV reached EOF before frame {original}")
                    pts = sampled.get(cv2.CAP_PROP_PTS)
                    if ordinal == 0:
                        origin = pts
                    if pts - origin != ordinal:
                        raise _VideoSeekFailed(f"unexpected PTS {pts} at frame {original}")
                    if original == target:
                        check_cancelled()
                        yield target, sampled
                        target = next(wanted, -1)
            finally:
                sampled.release()
        except (cv2.error, OSError) as exc:
            raise _VideoSeekFailed(str(exc)) from exc


def _decode_sequential_frames(
    capture: "cv2.VideoCapture",
    indices: Sequence[int],
    store_frame: Callable[[int, "cv2.VideoCapture"], bool],
    check_cancelled: Callable[[], None],
) -> None:
    targets = set(indices)
    for ordinal in range(indices[-1] + 1):
        check_cancelled()
        if not capture.grab():
            break
        check_cancelled()
        if ordinal in targets:
            store_frame(ordinal, capture)


def _decode_video_frames(
    video: str | bytes,
    capture: "cv2.VideoCapture",
    frame_count: int,
    indices: Sequence[int],
    store_frame: Callable[[int, "cv2.VideoCapture"], bool],
    check_cancelled: Callable[[], None],
    reset_output: Callable[[], None],
) -> None:
    """Decode a nonempty, strictly increasing list of original presentation ordinals."""
    if (
        not len(indices)
        or indices[0] < 0
        or indices[-1] >= frame_count
        or any(left >= right for left, right in zip(indices, indices[1:]))
    ):
        raise ValueError("video frame indices must be strictly increasing and in range")
    cv2 = _get_cv2()
    try:
        with closing(
            _sampled_video_frames(video, capture, frame_count, indices, check_cancelled)
        ) as frames:
            sampled = False
            for ordinal, sampled_capture in frames:
                if not store_frame(ordinal, sampled_capture):
                    raise _VideoSeekFailed(f"could not retain sampled frame {ordinal}")
                sampled = True
            if sampled:
                return
    except (_VideoSeekFailed, cv2.error) as exc:
        logger.warning_once(
            f"Sampled video decode failed ({exc}); decoding sequentially", key="video_seek_fallback"
        )
        logger.debug(f"Sampled video fallback: {exc}")
        reset_output()
    _decode_sequential_frames(capture, indices, store_frame, check_cancelled)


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
) -> VideoData:
    """Decode a video and return the sampled frames and source metadata.

    `video` is either a file path / URL (`str`) or raw mp4 bytes. When
    bytes are passed the caller must also pass `cv2_backend` (a
    stream-buffered backend id from `_select_cv2_stream_buffered_backend`);
    cv2.VideoCapture is then opened over a `BytesIO` via that backend, no
    tempfile required. Callers that have no stream-buffered backend
    available should spill to a tempfile themselves and pass a path.

    For sparse H.264 MP4 requests on OpenCV 5.0.0 and 5.1.0 with the FFmpeg
    stream reader, OpenCV reads whole closed GOPs at their original byte offsets.
    A read or timestamp failure discards partial output and retries sequentially.
    For an intact, conforming file that sequential OpenCV reads to completion,
    the two paths return the same frame indices and RGB pixels. The sampled path
    may reach frames that sequential OpenCV cannot when audio outlasts video,
    an audio table is broken, or a skipped GOP contains undecodable data. It
    keeps container indices if FFmpeg drops a picture in a skipped GOP and may
    conceal a damaged picture in a selected GOP using a different previous picture.

    `format` controls the return type:
      `"pt"`  - list[torch.Tensor], dtype=float32, shape=(C, H, W), range
                [0, 1]; rescaled and permuted to CHW here.
      `"np"`  - np.ndarray of shape (N, H, W, 3), dtype=uint8; a single
                contiguous 4D buffer that HF video processors pass through
                without an extra frame-by-frame copy.
      `"pil"` - list[PIL.Image], one per sampled frame.

    When `max_decoded_frame_bytes` or `decoded_memory_reserver` is set, the
    counted peak frame buffers are sized from the first decoded frame and
    checked before the frame stack is allocated. This covers buffers allocated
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

    if isinstance(video, (bytes, bytearray, memoryview)):
        if cv2_backend is None:
            raise ValueError(
                "cv2_backend must be provided when `video` is bytes; "
                "callers without a stream-buffered backend should spill "
                "the bytes to a tempfile and pass the path instead."
            )
        video_buf = BytesIO(bytes(video))
        vidcap = cv2.VideoCapture(video_buf, cv2_backend, [])
    else:
        vidcap = cv2.VideoCapture(video)

    decoded_memory_reservation: Optional[_DecodedMemoryReservation] = None
    try:
        if not vidcap.isOpened():
            src_repr = (
                f"<{len(video)} bytes>"
                if isinstance(video, (bytes, bytearray, memoryview))
                else f"'{video}'"
            )
            raise ValueError(
                f"Video {src_repr} could not be opened. Make sure opencv is installed with video support."
            )

        frame_count = int(vidcap.get(cv2.CAP_PROP_FRAME_COUNT))
        original_fps = vidcap.get(cv2.CAP_PROP_FPS)

        if frame_count <= 0 or original_fps <= 0:
            raise ValueError("Video has no frames or invalid FPS.")

        duration = frame_count / original_fps
        num_frames_to_sample = frame_count
        if num_frames > 0:
            num_frames_to_sample = min(num_frames, frame_count)
        if fps > 0:
            num_frames_to_sample = min(num_frames_to_sample, math.floor(duration * fps))
        num_frames_to_sample = max(1, num_frames_to_sample)  # at least one sample

        indices = np.linspace(0, frame_count - 1, num_frames_to_sample, dtype=int).tolist()

        # Defer allocating the stacked buffer until the first frame is actually
        # decoded: container metadata (CAP_PROP_FRAME_WIDTH/HEIGHT) can be 0
        # or stale before the first decode for some codecs.
        stacked_rgb: Optional[np.ndarray] = None
        H = W = None

        bgr_scratch: Optional[np.ndarray] = None
        valid_indices: list[int] = []
        # Log at most once per decode to avoid spamming when a whole stream is
        # affected (e.g. every frame retrieves with a drifted shape).
        skip_warned = False

        def check_cancelled() -> None:
            if decoded_memory_reservation is not None:
                decoded_memory_reservation.check_cancelled()

        def store_frame(frame_idx: int, capture: "cv2.VideoCapture") -> bool:
            nonlocal bgr_scratch, stacked_rgb, H, W, decoded_memory_reservation, skip_warned
            # Reuse a single BGR buffer across retrieves; cv2 replaces its
            # contents in place when the argument is shape-compatible.
            ok, bgr_scratch = capture.retrieve(bgr_scratch)
            if decoded_memory_reservation is not None:
                decoded_memory_reservation.check_cancelled()
            if ok:
                fh, fw = bgr_scratch.shape[:2]
                if stacked_rgb is None:
                    H, W = fh, fw
                    frame_values = num_frames_to_sample * H * W * 3
                    retained_frame_bytes = frame_values * (4 if format == "pt" else 1)
                    if format == "pt":
                        # uint8 RGB stack + one float32 CHW tensor. A
                        # non-CPU destination briefly adds another tensor.
                        peak_item_size = np.dtype(np.uint8).itemsize + np.dtype(np.float32).itemsize
                        peak_item_size += (
                            np.dtype(np.float32).itemsize
                            if torch.device(device).type != "cpu"
                            else 0
                        )
                    else:
                        # RGB stack plus PIL copies or a compact truncated ndarray.
                        peak_item_size = 2 * np.dtype(np.uint8).itemsize
                    peak_decoded_frame_bytes = frame_values * peak_item_size
                    if (
                        max_decoded_frame_bytes is not None
                        and peak_decoded_frame_bytes > max_decoded_frame_bytes
                    ):
                        raise ValueError(
                            "Decoded video frame buffers require "
                            f"{peak_decoded_frame_bytes} bytes, "
                            f"exceeding the limit of {max_decoded_frame_bytes} bytes."
                        )
                    if decoded_memory_reserver is not None:
                        decoded_memory_reservation = decoded_memory_reserver(
                            peak_decoded_frame_bytes, retained_frame_bytes
                        )
                    stacked_rgb = np.empty((num_frames_to_sample, H, W, 3), dtype=np.uint8)
                if (fh, fw) == (H, W):
                    cv2.cvtColor(
                        bgr_scratch,
                        cv2.COLOR_BGR2RGB,
                        dst=stacked_rgb[len(valid_indices)],
                    )
                    valid_indices.append(frame_idx)
                    return True
                if not skip_warned:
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
            return False

        def reset_output() -> None:
            nonlocal stacked_rgb, bgr_scratch, skip_warned, decoded_memory_reservation
            valid_indices.clear()
            stacked_rgb = bgr_scratch = None
            skip_warned = False
            if decoded_memory_reservation is not None:
                decoded_memory_reservation.release()
                decoded_memory_reservation = None

        source = video_buf.getvalue() if video_buf is not None else video
        _decode_video_frames(
            source, vidcap, frame_count, indices, store_frame, check_cancelled, reset_output
        )
        bgr_scratch = None
        if decoded_memory_reservation is not None:
            decoded_memory_reservation.check_cancelled()
        vidcap.release()

        if stacked_rgb is None or not valid_indices:
            raise ValueError("Video has no readable frames.")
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
            "frames_indices": valid_indices,
        }
    except BaseException:
        if decoded_memory_reservation is not None:
            decoded_memory_reservation.release()
        raise
    finally:
        # Release the OpenCV handle before any downstream re-open (e.g. PyAV
        # audio extraction on Windows) and to avoid leaking descriptors.
        vidcap.release()

    video_data = VideoData(
        frames=loaded_frames,
        metadata=metadata,
        raw_bytes_hash=raw_bytes_hash,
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
        if decoded_memory_reservation is not None:
            decoded_memory_reservation.release()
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


# A directory whose entries name this process's open descriptors. A decoder
# handed ``<dir>/<fd>`` reads the file that is already open and checked, so the
# request's own path is never looked up again and nothing is copied. ``None``
# where the platform has no such directory; the open file is then read into
# memory and decoded from bytes.
_DESCRIPTOR_DIR = next((d for d in ("/proc/self/fd", "/dev/fd") if os.path.isdir(d)), None)

# A directory where ``readlink`` on a descriptor's entry gives the location of
# the open file. ``None`` where the platform has none; `open_allowed_local_media`
# then skips its post-open location check.
_FD_LINK_DIR = "/proc/self/fd" if os.path.isdir("/proc/self/fd") else None


def open_allowed_local_media(url: str) -> int:
    """Open a request-supplied local media reference; return its read-only descriptor.

    Raises ``ValueError`` unless ``TRTLLM_MEDIA_ALLOWED_INPUT_DIR`` names a
    directory, the reference resolves (symlinks and ``..`` included) to a path
    inside it, and that path is a regular file within the media size limit. A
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
        _check_media_size(stat.st_size, _MAX_RESPONSE_BYTES)
    except OSError as exc:
        os.close(fd)
        raise ValueError(f"Local media file could not be read: {url!r}") from exc
    except BaseException:
        os.close(fd)
        raise
    return fd


def _read_open_media(fd: int, url: str) -> bytes:
    """Read the regular file behind ``fd`` from the start, bounded by the media size limit."""
    try:
        # Read the reported size plus one byte, so a file that grew since the
        # fstat is noticed; only then spend the remaining budget on it.
        budget = _MAX_RESPONSE_BYTES + 1
        chunk_size = os.fstat(fd).st_size + 1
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
    _check_media_size(len(data), _MAX_RESPONSE_BYTES)
    return data


def read_allowed_local_media(url: str) -> bytes:
    """Read a request-supplied local media file under the allowed-directory policy.

    `open_allowed_local_media` followed by a bounded read of the open file, for
    a caller that wants the bytes rather than a decoded object. Blocking; call
    it on an executor.
    """
    fd = open_allowed_local_media(url)
    try:
        return _read_open_media(fd, url)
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
    """Decode audio like ``soundfile.read`` with a cap on decoded samples.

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
        data = audio_file.read(frames=max_frames + 1)
        samplerate = audio_file.samplerate
    if len(data) > max_frames:
        raise ValueError(too_many_samples)
    return data, samplerate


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
    try:
        stat = path.stat()  # follows symlinks, so a link to a device is caught
    except OSError as exc:
        raise ValueError(f"file could not be read: {exc}") from exc

    if not S_ISREG(stat.st_mode):
        raise ValueError(
            f"path is not a regular file: {location!r}. Character devices, "
            "FIFOs and directories cannot be read as media."
        )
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


_MediaT = TypeVar("_MediaT")


class BaseMediaIO(ABC, Generic[_MediaT]):
    """Per-modality I/O interface.

    Subclass per modality and override `load_bytes`, `load_base64`, and
    `load_file` to implement modality-specific decoding. URL scheme dispatch
    and async coordination live here on the base class and are shared by all
    modalities.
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
    ) -> "BaseMediaIO[_MediaT]":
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

    @abstractmethod
    def load_bytes(self, data: bytes) -> _MediaT:
        """Decode media from raw bytes."""
        ...

    @abstractmethod
    def load_base64(self, media_type: str, data: str) -> _MediaT:
        """Decode media from a base64-encoded string."""
        ...

    @abstractmethod
    def load_file(self, url: str) -> _MediaT:
        """Load media from a local file URL or bare path.

        Receives the original URL string (not a parsed path) so that
        subclasses can apply their own normalization — e.g. unquoting
        `file://` URIs, or passing the string through verbatim to a
        decoder that handles bare paths.
        """
        ...

    async def async_load(self, url: str) -> _MediaT:
        """Fetch and decode media from a URL.

        Dispatches on scheme: http/https (remote fetch), data: (inline
        base64), or file:// / bare path (local file). Blocking decode work
        runs on the executor published via `set_executor`, falling
        back to the asyncio loop's default executor when none is set.
        """
        parsed = urlparse(url)
        if parsed.scheme in ("http", "https"):
            session = await _get_aiohttp_session()
            with _time_input_processing("download", self._modality):
                data = await _safe_aiohttp_get(url, session=session)
            return await self._run_in_executor(self.load_bytes, data)
        elif parsed.scheme == "data":
            data_spec, b64_data = parsed.path.split(",", 1)
            parts = data_spec.split(";", 1)
            media_type = parts[0]
            encoding = parts[1] if len(parts) > 1 else ""
            if encoding != "base64":
                raise NotImplementedError("Only base64 data URLs are supported for now.")
            prefix = self._data_uri_mime_prefix
            if prefix and media_type and not media_type.lower().startswith(prefix):
                raise ValueError(
                    f"data URI declares media type {media_type!r}, which does not "
                    f"match the expected {prefix}* type for this content part"
                )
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

        Opens the file with `open_allowed_local_media` and decodes it in the
        same executor step. The decoder reads it through the descriptor's own
        path (``/proc/self/fd/<n>``), the way `load_file` reads any local file,
        so the request's path is never looked up again and nothing is copied.
        Where the platform has no such path the open file is read into memory
        and decoded from bytes.
        """
        return await self._run_in_executor(self._load_allowed_local_file, url)

    def _load_allowed_local_file(self, url: str) -> _MediaT:
        fd = open_allowed_local_media(url)
        try:
            if _DESCRIPTOR_DIR is None:
                return self.load_bytes(_read_open_media(fd, url))
            return self.load_file(f"{_DESCRIPTOR_DIR}/{fd}")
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

    def __init__(self, format: str = "pil", device: str = "cpu") -> None:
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

    def load_bytes(self, data: bytes) -> Union[Image.Image, torch.Tensor, np.ndarray]:
        if self._format in ("np", "pt"):
            decoded = _decode_jpeg_image(data)
            if decoded is not None:
                return self._postprocess_decoded(decoded)
        return self._postprocess(_load_and_convert_image(BytesIO(data)))

    def load_base64(
        self, media_type: str, data: str
    ) -> Union[Image.Image, torch.Tensor, np.ndarray]:
        return self.load_bytes(base64.b64decode(data))

    def load_file(self, url: str) -> Union[Image.Image, torch.Tensor, np.ndarray]:
        return self._postprocess(_load_and_convert_image(Path(_normalize_file_uri(url))))


class AudioMediaIO(BaseMediaIO[Tuple[np.ndarray, int]]):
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

    def load_bytes(self, data: bytes) -> Tuple[np.ndarray, int]:
        return self._read(BytesIO(data))

    def load_base64(self, media_type: str, data: str) -> Tuple[np.ndarray, int]:
        return self.load_bytes(_decode_base64_with_limit(data))

    def load_file(self, url: str) -> Tuple[np.ndarray, int]:
        # Strip `file://` and unquote the path for `file:` URIs; pass
        # empty-scheme URLs through verbatim.
        parsed = urlparse(url)
        path = _normalize_file_uri(url) if parsed.scheme == "file" else url
        return self._read(path)

    def _read(self, source: Union[BytesIO, str]) -> Tuple[np.ndarray, int]:
        if self._decoded_memory_reserver is None:
            return _read_audio_with_limit(source)

        reservation = None
        try:
            # Read metadata and samples from the same handle. Reserve the float64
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
                        f"(frames x channels), the maximum allowed."
                    )
                decoded_bytes = frames * channels * np.dtype(np.float64).itemsize
                reservation = self._decoded_memory_reserver(decoded_bytes, decoded_bytes)
                shape = (frames,) if channels == 1 else (frames, channels)
                samples = np.empty(shape, dtype=np.float64)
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
                chunk_bytes = chunk_frames * channels * np.dtype(np.float64).itemsize
                reservation = reserver(chunk_bytes, chunk_bytes)
                reservations.append((reservation, 0))
                shape = (chunk_frames,) if channels == 1 else (chunk_frames, channels)
                samples = np.empty(shape, dtype=np.float64)
                decoded = audio.read(frames=chunk_frames, out=samples)
                read_frames = len(decoded)
                if total_frames + read_frames > max_frames:
                    raise ValueError(too_many_samples)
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
                result = np.empty(shape, dtype=np.float64)
            for reservation, size in reservations:
                reservation.commit(size)
            return result, audio.samplerate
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
    ) -> None:
        if format not in _SUPPORTED_VIDEO_FORMATS:
            raise ValueError(f"format must be one of {_SUPPORTED_VIDEO_FORMATS}, got {format!r}")
        if max_decoded_frame_bytes is not None and max_decoded_frame_bytes <= 0:
            raise ValueError("max_decoded_frame_bytes must be positive")
        self._num_frames = num_frames
        self._fps = fps
        self._format = format
        self._device = device
        self._extract_audio = extract_audio
        self._max_decoded_frame_bytes = max_decoded_frame_bytes
        self._decoded_memory_reserver = decoded_memory_reserver

    @classmethod
    def merge_kwargs(
        cls,
        default_kwargs: Optional[Dict[str, Any]],
        runtime_kwargs: Optional[Dict[str, Any]],
    ) -> Dict[str, Any]:
        merged = super().merge_kwargs(default_kwargs, runtime_kwargs)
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
        raw_bytes_hash = blake3(data).hexdigest()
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
            )

    def load_base64(self, media_type: str, data: str) -> VideoData:
        return self.load_bytes(_decode_base64_with_limit(data))

    def load_file(self, url: str) -> VideoData:
        return self.load_bytes(_safe_read_local_file(url, max_bytes=_MAX_RESPONSE_BYTES))


MEDIA_IO_REGISTRY: Mapping[MediaModality, Type[BaseMediaIO]] = MappingProxyType(
    {
        "image": ImageMediaIO,
        "video": VideoMediaIO,
        "audio": AudioMediaIO,
    }
)

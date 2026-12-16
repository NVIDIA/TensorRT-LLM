# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Cosmos3 Sim: the chunked, causal rollout pipeline.

``Cosmos3SimPipeline`` is registered under the ``_class_name`` of each checkpoint it
serves (``Cosmos3NanoSimBimanualPipeline``). The exact name is what keeps
``AutoPipeline`` from routing such a checkpoint to the bidirectional
``Cosmos3OmniMoTPipeline`` through its ``"Cosmos3" in class_name`` fallback, where
it would load and produce wrong video.
"""

from __future__ import annotations

import contextlib
import itertools
import time
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Callable, Iterator, Optional, Sequence, Union, cast

import PIL.Image
import torch
import torch.distributed as dist
from diffusers.utils.torch_utils import randn_tensor

from tensorrt_llm._utils import nvtx_range, prefer_pinned
from tensorrt_llm.logger import logger

from ...attention.backends.interface import AttentionBackend
from ...cache import BlockCausalKVCacheManager, RolloutSpec
from ...cuda_graph_runner import CUDAGraphRunner, CUDAGraphRunnerConfig
from ...output import CudaPhaseTimer, PipelineOutput
from ...pipeline import (
    AdvanceResult,
    ExtraParamSchema,
    RefSlotSpec,
    SessionCapabilities,
    SessionInputSpec,
    SessionStreamSpec,
)
from ...pipeline_registry import register_pipeline
from ...quantization.transformer_quant_dispatcher import TransformerQuantSchedule
from ...utils import (
    make_noise_generator,
    postprocess_video_tensor,
    synchronize_media_prepare_status,
)
from ..wan.vae_loader import TRTLLM_USE_DIFFUSER_VAE_ENV, _use_diffuser_vae_env, load_wino_vae
from . import pipeline_cosmos3
from .action import (
    ACTION_MODE_FORWARD_DYNAMICS,
    crop_action_latent,
    normalize_action_mode,
    resolve_domain_id,
)
from .defaults import COSMOS3_EXTRA_SPECS, VIDEO_RES_SIZE_INFO, resolve_raw_action_dim
from .guardrails import check_video_safety
from .parameter_resolver import Cosmos3RolloutSettings
from .pipeline_cosmos3 import (
    COSMOS3_VIDEO_GUARDRAIL_OFFLOAD_COMPONENT,
    Cosmos3OmniMoTPipeline,
    _ResolvedRequest,
)
from .sampling import FixedStochasticSchedule, SigmaGrid
from .transfer import resolve_transfer_config
from .transformer_cosmos3 import Cosmos3VFMTransformer, uses_static_fp8

if TYPE_CHECKING:
    from ...config import DiffusionPipelineConfig
    from ...executor import DiffusionRequest
    from ...slot_pool import DeliverySlot, StreamBuffer
    from ..wan.wino_vae import WinoVae

# Tokens per K/V cache page. The cache takes any power of two; the attention kernels
# decide: trtllm-gen ships its paged context kernels for 32-token pages, cuDNN's paged
# graph takes any size. The pool is built only after the backend confirms the size.
KV_TOKENS_PER_PAGE = 32

# Chunks of frames a conv's frame buffer holds in the VAE that decodes on the rollout's
# GPU, where that memory comes out of the K/V cache.
ROLLOUT_GPU_FRAME_BUFFER_CHUNKS = 1

PIPELINE_CONFIG_DEFAULTS = {
    # Fraction of the GPU memory left after the warmup peak that the K/V cache takes.
    # Without warmup: of the memory free when the first request starts, before that
    # request's prompt pass, graphs and decode buffers exist.
    "kv_cache_free_gpu_memory_fraction": 0.9,
    # Latent frames a generated frame attends to, counting the attention sinks and the
    # frame itself. None: what the checkpoint declares.
    "kv_cache_inference_size": None,
    # Leading latent frames kept visible once the window slides past them. Needs a
    # window. None: what the checkpoint declares.
    "attention_sink_size": None,
    # GPU that decodes finished chunks, e.g. "cuda:1"; the generator's GPU then holds the
    # VAE's encoder alone. None: the generator's own.
    "vae_decode_device": None,
}
"""The ``pipeline_config`` keys of the Sim pipeline. All are fixed for the engine's
lifetime: the cache is sized at warmup, or by the first request when warmup is skipped,
and CUDA graphs are captured over its layout: by warmup for the frame sizes it runs,
or with warmup skipped by the first request of each frame size."""

SIM_EXTRA_PARAMS = (
    "use_duration_template",
    "use_resolution_template",
    "use_system_prompt",
    "use_guardrails",
    "enable_audio",
    "output_type",
    "action_mode",
    "domain_name",
    "domain_id",
    "raw_action_dim",
    "action_chunk_size",
    "action",
    "action_resolution",
    "action_fps",
)
"""The Cosmos3 request parameters a rollout takes. The family's other parameters belong
to inputs it refuses (transfer controls, a reference video, the policy mode's state row)
or select a sampling schedule, which a Sim checkpoint fixes."""


def _validate_audio_off(value: Any) -> None:
    if value:
        raise ValueError("Cosmos3 Sim does not generate audio; enable_audio must be false")


def _validate_domain_ids(value: Any) -> None:
    ids = value if isinstance(value, (list, tuple)) else [value]
    if not ids or any(isinstance(d, bool) or not isinstance(d, int) for d in ids):
        raise ValueError("domain_id must be an integer or a non-empty list of integers")


def _validate_domain_names(value: Any) -> None:
    names = value if isinstance(value, (list, tuple)) else [value]
    if not names or any(not isinstance(n, str) for n in names):
        raise ValueError("domain_name must be a string or a non-empty list of strings")


def split_row_domain_ids(domain_id: Any) -> tuple[Any, Optional[tuple[int, ...]]]:
    """A request's ``domain_id`` is one id or one id per action row. Returns the id
    the generic resolution should see (the first row's) and the per-row tuple, or
    ``(domain_id, None)`` for a single id."""
    if not isinstance(domain_id, (list, tuple)):
        return domain_id, None
    if not domain_id:
        raise ValueError("Cosmos3 Sim domain_id list must not be empty.")
    row_ids = tuple(int(d) for d in domain_id)
    return row_ids[0], row_ids


def _gpu_index(device: torch.device) -> int:
    """The GPU a CUDA device names; ``cuda`` without an index is the current one."""
    return torch.cuda.current_device() if device.index is None else device.index


def domain_runs(row_ids: Sequence[int], lead_rows: int = 0) -> list[tuple[int, int]]:
    """``(row_count, domain_id)`` of each stretch of consecutive action rows that share
    an embodiment, in row order. ``lead_rows`` more rows ahead of the first stretch
    take its embodiment."""
    runs = [(sum(1 for _ in rows), int(domain)) for domain, rows in itertools.groupby(row_ids)]
    if not runs:
        raise ValueError("Cosmos3 Sim got no embodiment for its action rows.")
    runs[0] = (runs[0][0] + lead_rows, runs[0][1])
    return runs


def largest_tier_frame(resolution: Optional[str]) -> tuple[int, int]:
    """``(height, width)`` of the biggest frame of a resolution tier: the warmup shape
    when the serving config lists no warmup resolutions. Raises for ``None`` (the
    checkpoint declares no tier) and for a tier without a frame-size table."""
    sizes = VIDEO_RES_SIZE_INFO.get(resolution)
    if sizes is None:
        raise ValueError(
            f"Cosmos3 Sim: the checkpoint's resolution tier is {resolution!r}, "
            f"which is not one of {sorted(VIDEO_RES_SIZE_INFO)}; list the first-frame "
            "sizes to warm up under compilation_config.resolutions."
        )
    shapes = [(h, w) for (w, h) in sizes.values()]
    return max(shapes, key=lambda hw: hw[0] * hw[1])


class _ChunkDecoder:
    """Pixel frames of a rollout, decoded chunk by chunk as the chunks finish. Each
    chunk's uint8 frames are copied into one host buffer (pinned when
    ``prefer_pinned()``), so the decoded pixels take no GPU memory past one chunk's;
    ``finish`` returns that buffer, ``[1, T, H, W, 3]``. The VAE takes the rollout's
    latents as they are: the checkpoint's latent statistics are folded into it.

    With ``stream`` ``None`` the VAE runs on the caller's current stream, between one
    chunk's last denoising step and the next chunk's first. With ``stream`` on another
    GPU, which holds its own copy of the VAE, each chunk's latents are copied there as
    they finish and the VAE runs on that stream."""

    def __init__(
        self, vae: WinoVae, stream: Optional[torch.cuda.Stream], num_pixel_frames: int
    ) -> None:
        self.vae = vae
        self.stream = stream
        self.num_pixel_frames = num_pixel_frames
        self.host: Optional[torch.Tensor] = None
        self.written = 0
        with self._on_decode_stream():
            vae.decode_stream_start()
        self.open = True

    @contextlib.contextmanager
    def _on_decode_stream(self) -> Iterator[None]:
        if self.stream is None:
            yield
            return
        with torch.cuda.device(self.stream.device), torch.cuda.stream(self.stream):
            yield

    @contextlib.contextmanager
    def _decoded(self, chunk: torch.Tensor) -> Iterator[torch.Tensor]:
        """The uint8 frames ``[1, T, H, W, 3]`` of one chunk of latents, on the decoding
        GPU. The decoding stream is current inside, so what the caller queues there is
        ordered after the decode."""
        stream, ready = self.stream, None
        if stream is not None:
            ready = torch.cuda.Event()
            ready.record(torch.cuda.current_stream())
        with self._on_decode_stream():
            if stream is not None and ready is not None:
                ready.wait()
                if chunk.device != stream.device:
                    # A copy between GPUs runs on the source GPU's current stream, the
                    # one the chunk's memory is reused from, so it is read before reuse.
                    chunk = chunk.to(stream.device, non_blocking=True)
                else:
                    # The decoding stream reads the caller's memory: it goes back to the
                    # caller's pool only after that read.
                    chunk.record_stream(stream)
            yield postprocess_video_tensor(self.vae.decode_stream_step(chunk))

    def submit(self, chunk: torch.Tensor) -> None:
        with self._decoded(chunk) as frames:
            if self.host is None:
                _, _, height, width, channels = frames.shape
                self.host = torch.empty(
                    (1, self.num_pixel_frames, height, width, channels),
                    dtype=frames.dtype,
                    pin_memory=prefer_pinned(),
                )
            t = frames.shape[1]
            # The copy is queued on the decoding stream; the frames' memory goes back
            # to that stream's pool and is reused only by work ordered after the copy.
            self.host[:, self.written : self.written + t].copy_(frames, non_blocking=True)
            self.written += t

    def write(
        self, chunk: torch.Tensor, buffer: "StreamBuffer", check: Optional[Callable] = None
    ) -> torch.Tensor:
        """Decode one chunk straight into ``buffer``, a stream's buffer in a session's
        delivery slot, and return the view written. The copy is queued on the decoding
        stream. ``check``, when given, takes the frames in host memory as a NumPy array
        ``[T, H, W, 3]`` and returns the frames to deliver, or ``None`` to refuse them
        (``ValueError``)."""
        with self._decoded(chunk) as frames:
            view = buffer.view(tuple(frames.shape), frames.dtype)
            if check is None:
                view.copy_(frames, non_blocking=True)
                return view
            checked = check(frames[0].cpu().numpy())
            if checked is None:
                raise ValueError("Cosmos3 Sim session: the video was blocked by the guardrails")
            view[0].copy_(torch.from_numpy(checked))
            return view

    def close(self) -> None:
        """End the VAE's clip and wait for the decoding stream. No effect once closed."""
        if not self.open:
            return
        self.open = False
        with self._on_decode_stream():
            self.vae.decode_stream_end()
            torch.cuda.current_stream().synchronize()

    def finish(self) -> torch.Tensor:
        self.close()  # the CPU reads the host buffer next
        if self.written != self.num_pixel_frames:
            raise RuntimeError(
                f"Cosmos3 Sim chunk decode wrote {self.written} of "
                f"{self.num_pixel_frames} pixel frames."
            )
        video, self.host = self.host, None
        return video


class _ChunkOutput:
    """Where a rollout's chunks go as they finish: to the chunk decoder, into the
    request's latents for a decode after the rollout, or nowhere on a rank that decodes
    nothing. A failed decode is held until ``finish`` when other ranks run the rollout
    (see ``Cosmos3SimPipeline._decode_failure``); the chunks after it are not decoded."""

    def __init__(
        self, pipe: "Cosmos3SimPipeline", latents: Optional[torch.Tensor], num_latent_frames: int
    ) -> None:
        # The request's latents, on a rank that decodes them after the rollout.
        self.latents = latents
        self.failure = pipe._decode_failure
        self.decoder: Optional[_ChunkDecoder] = None
        self.error: Optional[Exception] = None
        try:
            self.decoder = pipe._start_chunk_decode(num_latent_frames)
        except Exception as error:
            self.error = self.failure(error)

    def put(self, f0: int, f1: int, chunk: torch.Tensor) -> None:
        if self.latents is not None:
            self.latents[:, :, f0:f1] = chunk
        elif self.decoder is not None and self.error is None:
            try:
                self.decoder.submit(chunk)
            except Exception as error:
                self.error = self.failure(error)

    def finish(self) -> Optional[torch.Tensor]:
        """The decoded video, ``None`` when nothing was decoded during the rollout;
        raises a held decode failure."""
        if self.error is not None:
            raise self.error
        return None if self.decoder is None else self.decoder.finish()

    def close(self) -> None:
        if self.decoder is not None:
            self.decoder.close()


@dataclass
class _RolloutInputs:
    """What a request gives its rollout, prepared before the K/V cache is touched."""

    latent_shape: tuple[int, int, int, int]
    """``(C, T, H, W)`` of the video's latents."""
    first_frame: Optional[torch.Tensor]
    """Latent frame 0 ``[1, C, 1, H, W]`` when the request gives it (forward dynamics);
    ``None`` for a prompt alone."""
    action_hidden: torch.Tensor
    """Action tokens ``[1, T * A, hidden_size]``, frame-major (``_sim_action_hidden``)."""
    actions: Optional[torch.Tensor]
    """The request's action rows ``[1, rows, action_dim]``, padded to the model's row
    width; ``None`` without an action stream."""
    raw_action_dim: Optional[int]
    """Values per action row as the request sent them."""
    latents: Optional[torch.Tensor]
    """Uninitialized storage ``[1, C, T, H, W]`` for the rollout's frames on a rank that
    decodes them after the rollout; ``None`` on every other rank."""


@dataclass
class _SimRollout:
    """One open rollout: the request, the opened K/V cache and what every chunk needs."""

    request: _ResolvedRequest
    first_frame: Optional[torch.Tensor]
    """Latent frame 0 ``[1, C, 1, H, W]`` when the request gives it (forward dynamics):
    it keeps its latent and is not denoised. ``None`` for a prompt alone."""
    seed: int
    kv_cache: BlockCausalKVCacheManager
    text_len: int
    latent_shape: tuple[int, int, int]
    steps: FixedStochasticSchedule
    offload: Callable[[str], contextlib.AbstractContextManager]
    """The offloader's context for a named component, entered around that component's
    forward."""
    null_actions: bool
    """The request has no action stream: every frame's action rows are the null action.
    With a stream only frame 0's are."""
    spec: RolloutSpec
    """The cache geometry the rollout was opened with."""


@dataclass
class _SimSession:
    """One open session: its rollout, the decoder of its chunks and where it stands."""

    rollout: Optional[_SimRollout]
    """``None`` once the session is closed."""
    decoder: Optional[_ChunkDecoder]
    """Decodes each chunk into the delivery slot; ``None`` on a rank given no slot."""
    domain_id: int
    """The embodiment the session opened with: its weights project the action rows
    the ``domain_name`` input names no embodiment for."""
    action_width: int
    """Values per action row."""
    use_guardrails: bool
    next_frame: int
    """First latent frame of the next advance."""
    remaining: Optional[int]
    """Advances the session may still run; ``None``: no limit."""


@register_pipeline(
    "Cosmos3NanoSimBimanualPipeline",
    hf_ids=["nvidia/Cosmos3-Nano-Sim-Bimanual"],
    defaults=PIPELINE_CONFIG_DEFAULTS,
    doc="Cosmos3 Nano Sim: chunked causal world model with a rolling K/V cache.",
)
class Cosmos3SimPipeline(Cosmos3OmniMoTPipeline):
    """Cosmos3 Nano Sim checkpoints: the video generated chunk by chunk over a K/V
    cache. A request is a prompt alone, or forward dynamics: a first frame and an
    action trajectory. It returns the video, and for forward dynamics the trajectory
    with it."""

    @property
    def _tf(self) -> Cosmos3VFMTransformer:
        """The loaded generator transformer."""
        return cast(Cosmos3VFMTransformer, self.transformer)

    @property
    def sim(self) -> Cosmos3RolloutSettings:
        """The checkpoint's rollout settings under the serving config's history window;
        available once ``load_standard_components`` has read them."""
        if self._sim is None:
            raise RuntimeError("Cosmos3 Sim pipeline: the checkpoint has not been loaded yet.")
        return self._sim

    @sim.setter
    def sim(self, sim: Cosmos3RolloutSettings) -> None:
        self._sim = sim

    @staticmethod
    def _check_serving_config(pipeline_config: DiffusionPipelineConfig) -> None:
        """Refuse a serving config the rollout cannot run."""
        if uses_static_fp8(pipeline_config.model_configs["transformer"]):
            raise ValueError(
                "Cosmos3 Sim does not support static FP8 checkpoints: the chunk forward reads "
                "one fused QKV projection and static FP8 keeps Q, K and V separate. Use the "
                "BF16 checkpoint."
            )
        # The rollout runs every step of every chunk on one transformer: it has no
        # per-step variant to switch to.
        schedule = TransformerQuantSchedule.from_config(
            pipeline_config.model_configs["transformer"]
        )
        if schedule.linear:
            raise ValueError(
                "Cosmos3 Sim does not support quant_config.ignore_steps "
                f"({sorted(schedule.linear)}): every step of a rollout runs at one precision."
            )
        if schedule.attention:
            raise ValueError(
                "Cosmos3 Sim does not support attention_config.quant_attention_config."
                f"ignore_steps ({sorted(schedule.attention)}): every step of a rollout runs "
                "at one precision."
            )
        mapping = getattr(pipeline_config, "visual_gen_mapping", None)
        if mapping is not None and mapping.tp_size > 1:
            raise ValueError(
                f"Cosmos3 Sim does not support tensor parallelism (tp_size={mapping.tp_size}): "
                "the prompt tower must run without collectives. Use Ulysses parallelism."
            )
        if mapping is not None and mapping.cfg_size > 1:
            raise ValueError(
                f"Cosmos3 Sim does not support CFG parallelism (cfg_size={mapping.cfg_size}): "
                "a rollout has one prompt and no guidance pass to split."
            )
        settings = {**PIPELINE_CONFIG_DEFAULTS, **pipeline_config.extra_attrs}
        fraction = settings["kv_cache_free_gpu_memory_fraction"]
        if (
            isinstance(fraction, bool)
            or not isinstance(fraction, (int, float))
            or not 0.0 < fraction <= 1.0
        ):
            raise ValueError(
                "pipeline_config.kv_cache_free_gpu_memory_fraction must be in (0, 1], got "
                f"{fraction!r}."
            )
        decode_device = settings["vae_decode_device"]
        if decode_device is not None:
            try:
                device = torch.device(decode_device)
            except (RuntimeError, TypeError) as error:
                raise ValueError(
                    f"pipeline_config.vae_decode_device {decode_device!r} names no device: {error}"
                ) from error
            if device.type != "cuda":
                raise ValueError(
                    "pipeline_config.vae_decode_device must be a CUDA device, got "
                    f"{decode_device!r}."
                )
            count = torch.cuda.device_count()
            if device.index is not None and device.index >= count:
                raise ValueError(
                    f"pipeline_config.vae_decode_device is {decode_device!r}, and this process "
                    f"sees {count} CUDA device(s)."
                )
        # The rollout encodes and decodes with WinoVae, which the debug switch replaces.
        if _use_diffuser_vae_env():
            raise ValueError(
                "Cosmos3 Sim runs on WinoVae, which has no Diffusers implementation; unset "
                f"{TRTLLM_USE_DIFFUSER_VAE_ENV}."
            )

    def __init__(self, pipeline_config: DiffusionPipelineConfig) -> None:
        # Before the model is built: nothing is allocated or read for a refused config.
        self._check_serving_config(pipeline_config)
        self._sim: Optional[Cosmos3RolloutSettings] = None
        super().__init__(pipeline_config)
        # The page pool's size; what it holds in frames depends on each request's frame
        # geometry. Until it is settled (by warmup from the memory left after the
        # measured peak, or by the first request when warmup is skipped) it is the size
        # of the pool warmup measures over.
        self._pool_tokens: Optional[int] = None
        self._pool_settled = False
        # Tokens per frame of the rollouts warmup measured, and how often the pool it
        # measures over was built.
        self._measured_tokens_per_frame: set[int] = set()
        self._measuring_pool_builds = 0
        # (canvas height, canvas width, frame height, frame width) in pixels of the
        # rollouts that have run. A request of another size is reported.
        self._warmed_frame_sizes: set[tuple[int, int, int, int]] = set()
        # Cache geometries of the rollouts warmup ran over the pool that serves: the
        # ones CUDA graphs may be captured over once a warmup has run.
        self._warmed_specs: set[RolloutSpec] = set()
        self._kv_cache: Optional[BlockCausalKVCacheManager] = None
        # Finished chunks are decoded as they complete; on a second GPU, when the
        # serving config names one, with its own VAE instance and stream.
        self._decode_stream: Optional[torch.cuda.Stream] = None
        # The checkpoint's denoising schedule on the device and the request schedule
        # it was built for.
        self._steps: Optional[FixedStochasticSchedule] = None
        settings = {**PIPELINE_CONFIG_DEFAULTS, **pipeline_config.extra_attrs}
        # The serving config's history window, applied to the checkpoint's when its
        # settings are read.
        self._window = (settings["kv_cache_inference_size"], settings["attention_sink_size"])
        self._kv_fraction = float(settings["kv_cache_free_gpu_memory_fraction"])
        decode_device = settings["vae_decode_device"]
        self._decode_device = None if decode_device is None else torch.device(decode_device)
        self._decode_vae: Optional[WinoVae] = None
        # The model is built, without its weights: its attention says whether it reads a
        # K/V cache, and the offloader which components the config offloads.
        self._check_attention_backend()
        self._check_decode_device()

    def _check_attention_backend(self) -> None:
        """Refuse an attention configuration that cannot attend over the K/V cache, naming
        the setting that rules it out."""
        attention = self._tf.gen_layers[0].cross_attention
        backend = attention.attn
        if backend.support_kv_cache():
            return
        name = attention.attn_backend
        inner = getattr(backend, "inner_backend", backend)
        if inner is not backend and inner.support_kv_cache():
            reason = (
                f"the {type(backend).__name__} layout of parallel attention does not; use "
                "Ulysses parallelism (parallel_config.ulysses_size)"
            )
        elif type(inner).support_kv_cache is AttentionBackend.support_kv_cache:
            reason = f"the {name} backend does not; set attention_config.backend to CUDNN or TRTLLM"
        else:
            config = self.pipeline_config.model_configs["transformer"].attention
            configured = [
                f"attention_config.{key}"
                for key in ("quant_attention_config", "sparse_attention_config")
                if getattr(config, key, None) is not None
            ]
            reason = f"the {name} backend does not with {' and '.join(configured)} set"
        raise ValueError(f"Cosmos3 Sim attends over a K/V cache, and {reason}.")

    @property
    def extra_param_specs(self) -> dict[str, ExtraParamSchema]:
        family = super().extra_param_specs
        specs = {key: family[key] for key in SIM_EXTRA_PARAMS}
        specs["action_mode"] = specs["action_mode"].model_copy(
            update={
                "type": f"Literal[{ACTION_MODE_FORWARD_DYNAMICS!r}]",
                "default": None,
                "description": (
                    "forward_dynamics: generate the video an action trajectory causes, from "
                    "a first frame. Unset: generate from the prompt alone. A forward-dynamics "
                    "result carries the trajectory with the video, which a video container "
                    "cannot hold, so it is served as a tensor payload."
                ),
            }
        )
        specs["action"] = specs["action"].model_copy(
            update={
                "description": (
                    "Action trajectory [T, D] for forward_dynamics: T rows of D values, "
                    "already in the checkpoint's normalized action space, D the width the "
                    "checkpoint's embodiment table declares for the request's embodiment. "
                    "Each latent frame after the first takes the checkpoint's "
                    "action_tokens_per_frame rows; rows after the last whole group are "
                    "not used."
                ),
            }
        )
        specs["raw_action_dim"] = specs["raw_action_dim"].model_copy(
            update={
                "description": (
                    "Values per action row. Filled in from the checkpoint's embodiment "
                    "table when omitted; a value that disagrees with the table is refused."
                ),
            }
        )
        specs["action_chunk_size"] = specs["action_chunk_size"].model_copy(
            update={
                "description": (
                    "Action rows the request uses: a longer trajectory is cut to it, a "
                    "shorter one is padded by repeating its last row. Omitted: the "
                    "embodiment preset's size, not the trajectory's length, so set it to "
                    "the rows sent."
                ),
            }
        )
        specs["enable_audio"] = specs["enable_audio"].model_copy(
            update={
                "description": "Audio generation. A rollout generates none: only false is accepted.",
                "validator": _validate_audio_off,
            }
        )
        specs["output_type"] = specs["output_type"].model_copy(
            update={
                "type": "Literal['video']",
                "description": "Output modality. A rollout generates video only.",
            }
        )
        specs["domain_id"] = specs["domain_id"].model_copy(
            update={
                "type": "int | list[int]",
                "description": (
                    "Embodiment domain id for action generation: one id, or one id per "
                    "action row for a trajectory that switches embodiment."
                ),
                "validator": _validate_domain_ids,
            }
        )
        specs["domain_name"] = specs["domain_name"].model_copy(
            update={
                "type": "str | list[str]",
                "description": (
                    "Embodiment domain name for action generation: one of the checkpoint's "
                    "embodiments, or one name per action row for a trajectory that switches "
                    "embodiment."
                ),
                "validator": _validate_domain_names,
            }
        )
        return specs

    @property
    def ref_slot_specs(self) -> dict[str, RefSlotSpec]:
        """The first frame of a forward-dynamics request. A rollout takes no reference
        video."""
        return {"image_reference": super().ref_slot_specs["image_reference"]}

    def _load_vae(self, checkpoint_dir: str, device: torch.device) -> WinoVae:
        # Every process must encode a first frame to the same latent: the rollout turns a
        # difference in its low bits into another video. So cuDNN keeps its heuristics
        # instead of timing the encoder's convs.
        options = {"conv_autotuning": False}
        # Only the VAE that decodes chunks on the rollout's GPU takes the shallow depth:
        # a decode GPU's buffers are not the cache's memory, and a whole-clip decode
        # would pay the extra history copies twice per frame.
        if self._decode_device is None and not self._config_decodes_after_rollout():
            options["frame_buffer_chunks"] = ROLLOUT_GPU_FRAME_BUFFER_CHUNKS
        vae = load_wino_vae(checkpoint_dir, device, dtype=torch.bfloat16, options=options)
        # The folded weights stay on the device they were built on. A VAE that is an
        # offload stage is loaded on the CPU and moved for every decode, so it keeps the
        # plain conv and _scale_latents_for_decode undoes the statistics for it.
        if torch.device(device).type == "cuda":
            vae.fold_latent_affine(
                torch.tensor(vae.config.latents_mean), torch.tensor(vae.config.latents_std)
            )
            # The folded weights are written on the device's current stream; a decode
            # GPU decodes on a stream of its own, which must not read them early.
            torch.cuda.synchronize(device)
        return vae

    def _read_checkpoint_settings(self, checkpoint_dir: str) -> None:
        """The checkpoint's settings, and its rollout under the serving config's history
        window. Raises, before any weight is read, on a checkpoint that is not a Sim
        checkpoint and on a window its sinks do not fit."""
        super()._read_checkpoint_settings(checkpoint_dir)
        self.sim = self.resolver.config().require_rollout().with_window(*self._window)
        if self.rank != 0:
            return
        if self.sim.history_frames is None:
            logger.info("Cosmos3 Sim: full history, the K/V cache is sized from free memory.")
        else:
            logger.info(
                f"Cosmos3 Sim: each chunk attends to {self.sim.sink_frames} sink frames and "
                f"the {self.sim.history_frames} latent frames before it."
            )

    def torch_compile(self) -> None:
        super().torch_compile()
        if self.rank == 0:
            logger.info(
                "Cosmos3 Sim: torch.compile wraps the transformer blocks' bidirectional "
                "forward, which the rollout does not call; its chunk forward runs uncompiled."
            )

    def load_standard_components(
        self, checkpoint_dir: str, device: torch.device, skip_components: Optional[list] = None
    ) -> None:
        super().load_standard_components(checkpoint_dir, device, skip_components)
        if self._decode_device is not None and self.rank == 0 and self.vae is not None:
            if _gpu_index(self._decode_device) == _gpu_index(torch.device(device)):
                raise ValueError(
                    f"pipeline_config.vae_decode_device is {self._decode_device}, the GPU the "
                    "rollout runs on; name another GPU or leave the key out."
                )
            logger.info(f"Cosmos3 Sim: decoding on {self._decode_device}")
            self._decode_vae = self._load_vae(checkpoint_dir, self._decode_device)
            # The decode GPU's VAE decodes every chunk, and the constructor refused the
            # configurations that decode after the rollout: this GPU's VAE encodes first
            # frames and nothing else.
            self.vae.release_decoder()

    def _config_decodes_after_rollout(self) -> bool:
        """Whether the serving config leaves the decode until after the rollout:
        component offloading and parallel VAE decode take the whole clip."""
        return (
            bool(self.offloader.requested_components())
            or self.pipeline_config.parallel.parallel_vae_size > 1
        )

    def _check_decode_device(self) -> None:
        """A decode GPU takes the chunks as they finish. Component offloading and
        parallel VAE decode leave the decode until after the rollout, so the serving
        config may not ask for both. Every rank reads the same config and refuses, when
        the pipeline is constructed."""
        if self._decode_device is not None and self._config_decodes_after_rollout():
            raise ValueError(
                "pipeline_config.vae_decode_device needs the chunks decoded during the "
                "rollout, which component offloading and parallel VAE decode turn off."
            )

    # ------------------------------------------------------------------ the request

    @nvtx_range("Cosmos3SimPipeline.forward")
    @torch.inference_mode()
    def forward(
        self,
        prompt: Union[str, list[str]],
        negative_prompt: Optional[str] = None,
        image: Any = None,
        height: Optional[int] = None,
        width: Optional[int] = None,
        num_frames: Optional[int] = None,
        num_inference_steps: Optional[int] = None,
        guidance_scale: Optional[float] = None,
        seed: int = 42,
        max_sequence_length: Optional[int] = None,
        frame_rate: Optional[float] = None,
        use_duration_template: Optional[bool] = None,
        use_resolution_template: Optional[bool] = None,
        use_system_prompt: Optional[bool] = None,
        use_guardrails: bool = COSMOS3_EXTRA_SPECS["use_guardrails"].default,
        enable_audio: bool = COSMOS3_EXTRA_SPECS["enable_audio"].default,
        output_type: str = COSMOS3_EXTRA_SPECS["output_type"].default,
        video: bytes | None = None,
        condition_video_latent_indexes: Any = None,
        condition_video_keep: str | None = None,
        flow_shift: Optional[float] = None,
        action_mode: Optional[str] = None,
        domain_name: str | list[str] | None = None,
        domain_id: int | list[int] | None = None,
        raw_action_dim: Optional[int] = None,
        action_chunk_size: Optional[int] = None,
        action: Any = None,
        use_state: Optional[bool] = None,
        action_resolution: Optional[int] = None,
        action_fps: Optional[float] = None,
        transfer_config: Any = None,
        sigma_grid: Optional[SigmaGrid] = None,
    ) -> PipelineOutput:
        """Run one rollout: a prompt alone, or forward dynamics from ``image`` (the first
        frame) and ``action`` (the trajectory). Takes the family's ``forward`` arguments,
        so ``infer()`` and direct callers reach it alike; unset values resolve as the
        family's do. The video is generated chunk by chunk over the K/V cache and
        returned with the trajectory. The model has no negative prompt:
        ``negative_prompt`` only goes through the text guardrail. The V2V selectors
        (``condition_video_*``) have no effect: a rollout takes no reference video."""
        del condition_video_latent_indexes, condition_video_keep
        pipeline_start = time.time()
        timer = CudaPhaseTimer()
        timer.mark_pre_start()
        use_guardrails = use_guardrails and not pipeline_cosmos3.TRTLLM_DISABLE_COSMOS3_GUARDRAILS
        request, row_domain_ids = self._resolve_sim_request(
            image=image,
            height=height,
            width=width,
            num_frames=num_frames,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            max_sequence_length=max_sequence_length,
            frame_rate=frame_rate,
            use_system_prompt=use_system_prompt,
            use_duration_template=use_duration_template,
            use_resolution_template=use_resolution_template,
            enable_audio=enable_audio,
            output_type=output_type,
            video=video,
            flow_shift=flow_shift,
            action_mode=action_mode,
            domain_name=domain_name,
            domain_id=domain_id,
            raw_action_dim=raw_action_dim,
            action_chunk_size=action_chunk_size,
            use_state=use_state,
            action_resolution=action_resolution,
            action_fps=action_fps,
            transfer_config=transfer_config,
            sigma_grid=sigma_grid,
        )
        if isinstance(prompt, str):
            prompt = [prompt]
        if len(prompt) != 1:
            raise ValueError("Cosmos3 Sim runs one prompt per request.")
        # Every rank tokenizes the same prompt and refuses one the text cache cannot
        # hold alike, before the guardrail, the first-frame encode and the cache.
        cond_ids = self._prompt_ids(request, prompt)
        if self._is_text_blocked(prompt, negative_prompt, use_guardrails):
            return PipelineOutput()
        inputs = self._prepare_rollout(request, row_domain_ids, action, seed)
        video_frames = self._rollout(request, inputs, cond_ids=cond_ids, seed=seed, timer=timer)
        return self._rollout_output(
            request,
            inputs,
            video_frames,
            use_guardrails=use_guardrails,
            pipeline_start=pipeline_start,
            timer=timer,
        )

    def _resolve_sim_request(
        self,
        *,
        action_mode: Optional[str],
        domain_name: str | list[str] | None,
        domain_id: int | list[int] | None,
        raw_action_dim: Optional[int],
        **fields: Any,
    ) -> tuple[_ResolvedRequest, Optional[tuple[int, ...]]]:
        """``(request, row_domain_ids)``: the family's request resolution for a request
        the rollout runs, and the embodiment id of each action row when the request
        names one per row. ``fields`` are the remaining arguments of
        ``_resolve_request``. The checkpoint, not the generic embodiment table, says
        which domain id and action width an embodiment has on this model. Refused: the
        other action modes, transfer controls, a reference video, audio, image output, a
        first frame without a trajectory, and a rollout the K/V cache cannot hold."""
        mode = normalize_action_mode(action_mode)
        if mode not in (None, ACTION_MODE_FORWARD_DYNAMICS):
            raise ValueError(
                f"Cosmos3 Sim runs action_mode={ACTION_MODE_FORWARD_DYNAMICS!r} only, got "
                f"{action_mode!r}."
            )
        if fields.get("transfer_config") is not None or fields.get("video") is not None:
            raise ValueError("Cosmos3 Sim takes no transfer controls and no reference video.")
        if fields.get("enable_audio"):
            raise ValueError("Cosmos3 Sim does not generate audio.")
        output_type = fields.get("output_type")
        if output_type not in (None, "video"):
            raise ValueError(f"Cosmos3 Sim generates video only, got output_type={output_type!r}.")
        if mode is None and fields.get("image") is not None:
            raise ValueError(
                "Cosmos3 Sim takes a first frame together with an action trajectory: set "
                f"action_mode={ACTION_MODE_FORWARD_DYNAMICS!r}."
            )
        domain_name, domain_id, raw_action_dim, row_ids = self._resolve_embodiment(
            mode, domain_name, domain_id, raw_action_dim
        )
        resolved = self._resolve_request(
            action_mode=action_mode,
            domain_name=domain_name,
            domain_id=domain_id,
            raw_action_dim=raw_action_dim,
            **fields,
        )
        if (
            row_ids is not None
            and resolved.action_chunk_size is not None
            and len(row_ids) != resolved.action_chunk_size
        ):
            raise ValueError(
                f"Cosmos3 Sim got {len(row_ids)} domain ids for "
                f"{resolved.action_chunk_size} action rows."
            )
        if mode is not None and self._latent_frames(resolved.num_frames) < 2:
            rows = self.sim.action_tokens_per_frame
            raise ValueError(
                f"Cosmos3 Sim generates one latent frame per {rows} action rows; "
                f"action_chunk_size={resolved.action_chunk_size} generates none."
            )
        content = (resolved.action_content_height, resolved.action_content_width)
        height, width = (resolved.height, resolved.width) if None in content else content
        self.check_envelope(height, width, resolved.num_frames)
        return resolved, row_ids

    def _resolve_embodiment(
        self,
        mode: Optional[str],
        domain_name: str | list[str] | None,
        domain_id: int | list[int] | None,
        raw_action_dim: Optional[int],
    ) -> tuple[Optional[str], Optional[int], Optional[int], Optional[tuple[int, ...]]]:
        """A request's embodiment from the checkpoint's table: ``(domain_name,
        domain_id, raw_action_dim, row_ids)``. One name or id names the request's
        embodiment; a list in either names each action row's (``row_ids``), and the
        first row's is the request's. A request without an action stream still has one:
        its null action rows are projected with that embodiment's weights."""
        per_row = isinstance(domain_name, (list, tuple)) or isinstance(domain_id, (list, tuple))
        if per_row and domain_name is not None and domain_id is not None:
            raise ValueError(
                "Cosmos3 Sim takes the embodiment of each action row as domain_name or "
                "as domain_id, not both."
            )
        if mode is None and per_row:
            raise ValueError(
                "Cosmos3 Sim takes an embodiment per action row only with an action "
                f"trajectory: set action_mode={ACTION_MODE_FORWARD_DYNAMICS!r} and give the "
                "first frame, or name one embodiment."
            )
        domain_id, row_ids = split_row_domain_ids(domain_id)
        if isinstance(domain_name, (list, tuple)):
            row_ids = self.sim.row_domain_ids(domain_name)
            domain_name, domain_id = domain_name[0], row_ids[0]
        domain_name, domain_id, action_dim = self.sim.resolve_embodiment(
            domain_name, domain_id, raw_action_dim
        )
        ids = {domain_id} if row_ids is None else set(row_ids)
        if mode is not None:
            raw_action_dim = action_dim
            if row_ids is not None:
                # Rows of one request share the action width.
                for d in ids:
                    self.sim.resolve_embodiment(None, d, raw_action_dim)
        # Ids the checkpoint does not list pass through; each must still name one of the
        # model's embodiment projections, checked before any input is decoded.
        num_domains = getattr(self.transformer, "num_embodiment_domains", None)
        if num_domains is not None:
            bad = sorted(d for d in ids if d is not None and not 0 <= int(d) < num_domains)
            if bad:
                raise ValueError(f"Cosmos3 Sim domain_id must be in [0, {num_domains}), got {bad}.")
        return domain_name, domain_id, raw_action_dim, row_ids

    @nvtx_range("Cosmos3SimPipeline._prompt_ids", color="blue")
    def _prompt_ids(self, request: _ResolvedRequest, prompt: list[str]) -> torch.Tensor:
        """The prompt's ``L`` tokens ``[1, L]`` on the device, without padding, so the
        tensor's length is the prompt's length. A Sim checkpoint carries its guidance in
        the weights and the rollout runs one prompt per request: no negative prompt is
        tokenized and no mask is built. Raises for a prompt longer than the checkpoint's
        text cache."""
        prompt, _, system_prompt = self._request_prompts(request, prompt, None)
        token_ids = self._prompt_token_ids(
            prompt[0], request.max_sequence_length, request.use_system_prompt, system_prompt
        )
        if len(token_ids) > self.sim.text_cache_max_len:
            raise ValueError(
                f"prompt of {len(token_ids)} tokens exceeds the checkpoint's text cache of "
                f"{self.sim.text_cache_max_len} tokens"
            )
        return torch.tensor([token_ids], dtype=torch.long, device=self.device)

    def _request_inputs(
        self, request: _ResolvedRequest, action: Any, seed: int
    ) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[int]]:
        """``(first_frame, actions, raw_action_dim)`` of a forward-dynamics request, and
        ``(None, None, None)`` of a prompt alone. ``first_frame`` is latent frame 0
        ``[1, C, 1, H, W]``: the request's first frame on its canvas, encoded alone (the
        VAE encodes latent frame 0 from pixel frame 0 only) and cut to the picture's
        content. ``actions`` are the trajectory's rows ``[1, rows, action_dim]`` and
        ``raw_action_dim`` the values per row the request sent."""
        if not request.do_action:
            return None, None, None
        first_frame = self._first_frame_latent(request)
        actions, _, _, raw_action_dim = self._prepare_action_latents(
            mode=request.action_mode,
            action_chunk_size=request.action_chunk_size,
            raw_action_dim=request.raw_action_dim,
            generator=make_noise_generator(seed, self.device),
            action_input=action,
            use_state=request.use_state,
        )
        return first_frame, actions, raw_action_dim

    def _first_frame_latent(self, request: _ResolvedRequest) -> torch.Tensor:
        """Latent frame 0 ``[1, C, 1, H, W]`` of a forward-dynamics request: its first
        frame on its canvas, encoded alone and cut to the picture's content."""
        frame = self._preprocess_action_first_frame(
            request.image, None, request.height, request.width
        )
        first_frame = crop_action_latent(
            self._encode_video_tensor(frame.unsqueeze(2)),
            request.action_content_height,
            request.action_content_width,
            self.vae_scale_factor_spatial,
        )
        if first_frame.shape[2] != 1:
            raise ValueError(
                f"Cosmos3 Sim first-frame latent has {first_frame.shape[2]} frames, expected 1."
            )
        return first_frame

    def _prepare_rollout(
        self,
        request: _ResolvedRequest,
        row_domain_ids: Optional[tuple[int, ...]],
        action: Any,
        seed: int,
    ) -> _RolloutInputs:
        """What the rollout of ``request`` starts from: its inputs decoded, its action
        rows projected and, on a rank that decodes after the rollout, storage for the
        frames. ``row_domain_ids`` is the embodiment id of each action row, or ``None``
        for one embodiment. No noise is drawn: every chunk draws its own."""
        if not request.do_action and action is not None:
            raise ValueError(
                "Cosmos3 Sim got action rows without an action mode, so they would not be "
                f"used: set action_mode={ACTION_MODE_FORWARD_DYNAMICS!r} and give the first "
                "frame."
            )
        # The encode and the action rows allocate on this rank alone and can fail on it
        # alone (out of memory); the ranks agree on the outcome before the rollout's
        # first collective.
        inputs = None
        setup_error: Optional[Exception] = None
        try:
            first_frame, actions, raw_action_dim = self._request_inputs(request, action, seed)
            frames = self._latent_frames(request.num_frames)
            if first_frame is None:
                s = self.vae_scale_factor_spatial
                size = (request.height // s, request.width // s)
                shape = (self._tf.latent_channel_size, frames, *size)
            else:
                shape = (first_frame.shape[1], frames, *first_frame.shape[-2:])
            # A request without an action stream has an embodiment too: its null action
            # rows are projected with that embodiment's weights.
            domain_id = resolve_domain_id(
                domain_id=request.domain_id, domain_name=request.domain_name, require_explicit=True
            )
            inputs = _RolloutInputs(
                latent_shape=shape,
                first_frame=first_frame,
                action_hidden=self._sim_action_hidden(actions, domain_id, row_domain_ids, frames),
                actions=actions,
                raw_action_dim=raw_action_dim,
                latents=(
                    torch.empty((1, *shape), device=self.device, dtype=self.dtype)
                    if self._keeps_rollout_latents()
                    else None
                ),
            )
        except Exception as error:
            setup_error = error
        synchronize_media_prepare_status(setup_error)
        return inputs

    def check_envelope(self, height: int, width: int, num_frames: int) -> None:
        """Refuse, before any compute, a rollout the K/V cache cannot hold. ``height`` and
        ``width`` are the size of the frames the rollout generates: the picture's
        content, not the canvas that pads it. Refused: a configured window that does
        not fit the pool, or a full-history rollout longer than the pool affords.
        Nothing to check before the pool is sized."""
        if not self._pool_settled:
            return
        history = self._history_frames_for(self._tokens_per_frame(height, width))
        self._check_history_fits(self._latent_frames(num_frames), history)

    def _latent_frames(self, num_pixel_frames: int) -> int:
        return (num_pixel_frames - 1) // self.vae_scale_factor_temporal + 1

    def _pixel_frames(self, num_latent_frames: int) -> int:
        """Pixel frames the VAE decodes ``num_latent_frames`` latent frames to."""
        return (num_latent_frames - 1) * self.vae_scale_factor_temporal + 1

    def _check_history_fits(self, num_latent_frames: int, history_frames: int) -> None:
        """Full history (no window declared): the last chunk reads every frame before
        it, so the pool must hold that many. Longer rollouts are refused rather than
        run over a window nobody asked for."""
        if self.sim.history_frames is not None:
            return
        needed = self.sim.last_chunk_start(num_latent_frames)
        if needed <= history_frames:
            return
        requested = self._pixel_frames(num_latent_frames)
        raise ValueError(
            f"Cosmos3 Sim runs full history: the last chunk of {requested} pixel frames reads "
            f"{needed} latent frames, and the K/V cache holds {history_frames} at this frame "
            "size. Raise pipeline_config.kv_cache_free_gpu_memory_fraction or shorten the "
            "request."
        )

    # ------------------------------------------------------------------ warmup and sizing

    @property
    def default_warmup_resolutions(self) -> list[tuple[int, int]]:
        return [largest_tier_frame(self.sim.resolution)]

    @property
    def default_warmup_num_frames(self) -> list[int]:
        """Pixel lengths whose rollouts run, between them, every chunk forward and every
        decode step a rollout of any length runs: frame 0 and a full chunk followed by a
        one-frame last chunk, then frame 0 followed by a last chunk of each size between
        two frames and one frame short of a full chunk."""
        sim = self.sim
        latent = [1 + sim.chunk_frames + 1]
        latent += [1 + tail for tail in sim.chunk_lengths()[1:-1]]
        return [self._pixel_frames(n) for n in latent]

    def validate_resolution(self, height: int, width: int, num_frames: int) -> None:
        super().validate_resolution(height, width, num_frames)
        if self._latent_frames(num_frames) < 2:
            raise ValueError(
                "a Cosmos3 Sim rollout takes a first frame and generates at least one latent frame"
            )

    def resolve_warmup_plan(self) -> tuple[list[tuple[int, int, int]], int]:
        """``(shapes, steps)``: every first-frame size to warm, as
        ``compilation_config.resolutions`` lists them or ``default_warmup_resolutions``,
        with every length of ``default_warmup_num_frames`` and the lengths
        ``compilation_config.num_frames`` adds."""
        compilation = self.pipeline_config.compilation
        resolutions = compilation.resolutions or self.default_warmup_resolutions
        lengths = dict.fromkeys([*self.default_warmup_num_frames, *(compilation.num_frames or ())])
        shapes = []
        for (height, width), num_frames in itertools.product(resolutions, lengths):
            try:
                self.validate_resolution(height, width, num_frames)
            except ValueError as e:
                logger.warning(
                    f"Skipping invalid warmup shape ({height}x{width}, {num_frames} frames): {e}"
                )
                continue
            shapes.append((height, width, num_frames))
        return shapes, self.default_warmup_steps

    def request_warmup_cache_key(self, req: Any) -> tuple:
        """Unresolved: a rollout's frame size follows from the request's first frame,
        which ``forward`` resolves. ``_rollout`` reports a size warmup did not run."""
        return (None,)

    def warmup(self) -> None:
        """Warm the frame sizes of ``resolve_warmup_plan``; they are then the ones served
        with CUDA graphs. A frame size warmup did not run is served without graphs, on
        every request, and the K/V cache keeps nothing for it between requests, so
        neither graphs nor cache state grow with the frame sizes clients send. When
        warmup is skipped, or has no shape to run, every frame size captures its graphs
        on its first request and keeps them."""
        super().warmup()
        if self._warmed_up_shapes:
            for runner in self._cuda_graph_runners.values():
                runner.allow_capture = False

    def _run_warmup(self, height: int, width: int, num_frames: int, steps: int) -> None:
        """Two requests as they are served, each with a prompt that fills the text
        cache. The first is forward dynamics: a first frame of ``height`` x ``width``
        and ``num_frames - 1`` all-zero action rows of the checkpoint's default
        embodiment. The second gives no first frame and no actions and asks for the
        same size and length: every chunk of it carries null action rows, whose
        forwards are CUDA graphs of their own. The request path resolves the canvas,
        the length and the schedule."""
        sim = self.sim
        embodiment = sim.default_embodiment
        row_width = (
            sim.embodiments[embodiment].action_dim
            or resolve_raw_action_dim(domain_name=embodiment)
            or int(self._tf.action_dim)
        )
        rows = num_frames - 1
        common = dict(
            prompt=" ".join(["warmup"] * sim.text_cache_max_len),
            max_sequence_length=sim.text_cache_max_len,
            use_guardrails=False,
        )
        requests = (
            dict(
                image=PIL.Image.new("RGB", (width, height)),
                action_mode=ACTION_MODE_FORWARD_DYNAMICS,
                domain_name=embodiment,
                action=torch.zeros(rows, row_width),
                action_chunk_size=rows,
            ),
            dict(height=height, width=width, num_frames=num_frames),
        )
        for request in requests:
            error = None
            try:
                with torch.no_grad():
                    self.forward(**common, **request)
            except Exception as raised:
                error = raised
            # A failure that only the decoding rank holds until its rollout ends (a chunk
            # decode) must stop every rank here, before the next request or the barriers
            # that follow the warmup requests.
            synchronize_media_prepare_status(error)

    def _run_warmup_pass(self, shapes: list[tuple[int, int, int]], steps: int) -> None:
        """One pass over the warmup shapes on the pool that serves. Until that pool
        exists the shapes first run twice over a pool just large enough for them: once
        to compile kernels and capture graphs, once measured, so the measured peak is
        that of requests with nothing left to compile. The serving pool then takes its
        share of what that peak leaves."""
        # With CUDA graphs on, a pass with capture off is the autotuner's: its forwards
        # run eagerly on tactics that are not final, and the pass after it measures.
        # Without graphs there is one pass, which measures.
        if not self._pool_settled and all(
            runner.allow_capture for runner in self._cuda_graph_runners.values()
        ):
            self._size_pool(shapes, steps)
        super()._run_warmup_pass(shapes, steps)

    def _size_pool(self, shapes: list[tuple[int, int, int]], steps: int) -> None:
        fraction = self._kv_fraction
        stats, free, total, measuring_pool = self._measure_warmup_peak(shapes, steps)
        # What torch took from the driver at its peak, plus what is on the device and is
        # neither torch's nor the measuring pool: every byte counted once.
        torch_peak = stats["reserved_bytes.all.peak"]
        outside_torch = max(
            0, (total - free) - stats["reserved_bytes.all.current"] - measuring_pool
        )
        peak = torch_peak + outside_torch
        # Other processes can hold more now than they did at torch's peak, which puts
        # the sum above the device's memory: nothing is left for the pool then.
        available = max(0, int((total - peak) * fraction))
        self._settle_pool_tokens(self._pool_tokens_for_bytes(available))
        gib = 1 << 30
        pool_gib = self._pool_bytes_for_tokens(self._pool_tokens) / gib
        for tokens_per_frame in sorted(self._measured_tokens_per_frame):
            history = self._history_frames_for(tokens_per_frame)
            if self.sim.history_frames is None and history < self.sim.chunk_frames:
                raise RuntimeError(
                    f"Cosmos3 Sim cannot hold one chunk of history: warmup peak "
                    f"{peak / gib:.2f} GiB of {total / gib:.2f} GiB leaves "
                    f"{available / gib:.2f} GiB for the K/V cache at "
                    f"kv_cache_free_gpu_memory_fraction={fraction}; {history} frames of "
                    f"{tokens_per_frame} tokens fit, {self.sim.chunk_frames} are needed."
                )
            logger.info(
                f"Cosmos3 Sim K/V cache: {self._pool_tokens // KV_TOKENS_PER_PAGE} pages of "
                f"{KV_TOKENS_PER_PAGE} tokens ({pool_gib:.2f} GiB): {history} latent frames of "
                f"history at {tokens_per_frame} tokens per frame. Warmup peak "
                f"{peak / gib:.2f} GiB of {total / gib:.2f} GiB (torch reserved "
                f"{torch_peak / gib:.2f}, allocated "
                f"{stats['allocated_bytes.all.peak'] / gib:.2f}, other "
                f"{outside_torch / gib:.2f}), fraction {fraction}."
            )

    def _measure_warmup_peak(
        self, shapes: list[tuple[int, int, int]], steps: int
    ) -> tuple[dict[str, int], int, int, int]:
        """Run the warmup requests until every shape replays, then once more measured:
        ``(torch memory stats, free bytes, total bytes, measuring pool bytes)`` of this
        GPU. The measuring pool is released afterwards."""
        device = self.device
        try:
            builds = self._measuring_pool_builds
            super()._run_warmup_pass(shapes, steps)
            if self._measuring_pool_builds - builds > 1:
                # A later shape outgrew the pool and dropped the graphs captured before
                # it: capture them again, so the measured pass replays every shape.
                super()._run_warmup_pass(shapes, steps)
            torch.cuda.synchronize(device)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            super()._run_warmup_pass(shapes, steps)
            if self.world_size > 1:
                dist.barrier()  # every rank's warm requests are done, decode included
            torch.cuda.synchronize(device)
            stats = torch.cuda.memory_stats(device)
            free, total = torch.cuda.mem_get_info(device)
            measuring_pool = self._kv_cache.pool_bytes if self._kv_cache is not None else 0
            if self.world_size > 1:
                dist.barrier()  # every rank has read its GPU before any rank frees memory
        except BaseException:
            self._pool_tokens = None
            raise
        finally:
            self._shutdown_kv_cache()
            torch.cuda.empty_cache()
        return stats, free, total, measuring_pool

    def _settle_pool_tokens(self, pool_tokens: int) -> None:
        """Every rank serves from the smallest pool any rank measured, so all ranks
        accept and refuse the same requests. The reduction runs on the CPU group: it
        allocates nothing on the GPU."""
        if self.world_size > 1:
            smallest = torch.tensor([pool_tokens], dtype=torch.int64)
            dist.all_reduce(smallest, op=dist.ReduceOp.MIN)
            pool_tokens = int(smallest.item())
        self._pool_tokens = pool_tokens
        self._pool_settled = True

    def _measuring_history(self, num_latent_frames: int) -> int:
        """History the measuring pool holds for a warmup rollout: the configured
        window, or with full history the whole rollout, and never below two chunks.
        The pool's own bytes are left out of the measured peak."""
        window = self.sim.history_frames
        return max(2 * self.sim.chunk_frames, num_latent_frames - 1 if window is None else window)

    def _fit_measuring_pool(self, tokens_per_frame: int, num_latent_frames: int) -> None:
        """Make the pool warmup measures over hold this rollout. A pool that is too
        small is rebuilt, which drops the graphs captured over it; the measured pass
        comes after every shape has run once, so it rebuilds nothing."""
        needed = self.pool_tokens_for_history(
            self._measuring_history(num_latent_frames), tokens_per_frame
        )
        self._measured_tokens_per_frame.add(tokens_per_frame)
        if self._pool_tokens is None or needed > self._pool_tokens:
            self._shutdown_kv_cache()
            self._pool_tokens = needed
            self._measuring_pool_builds += 1

    def _kv_geometry(self) -> dict:
        tf = self._tf
        return dict(
            num_layers=len(tf.gen_layers),
            num_kv_heads=tf.cache_kv_heads,
            head_dim=tf.gen_layers[0].cross_attention.head_dim,
            dtype=self.dtype,
        )

    def _pool_bytes_for_tokens(self, pool_tokens: int) -> int:
        return BlockCausalKVCacheManager.bytes_for_pool_tokens(pool_tokens, **self._kv_geometry())

    def _pool_tokens_for_bytes(self, budget_bytes: int) -> int:
        """Pool tokens (whole pages) whose K/V fit ``budget_bytes``. The pool allocator
        maps whole physical chunks of at most 32 MiB, so the mapped size may exceed the
        budget by less than one chunk; a budget that is a fraction below 1 of the free
        memory leaves far more than that."""
        g = self._kv_geometry()
        # K and V of one token in every layer.
        bytes_per_token = (
            g["num_layers"] * 2 * g["num_kv_heads"] * g["head_dim"] * g["dtype"].itemsize
        )
        return budget_bytes // (KV_TOKENS_PER_PAGE * bytes_per_token) * KV_TOKENS_PER_PAGE

    def pool_tokens_for_history(self, history_frames: int, tokens_per_frame: int) -> int:
        """Pool tokens a rollout with this much history needs at this frame geometry."""
        return BlockCausalKVCacheManager.pool_tokens_for(
            self._rollout_spec(history_frames, tokens_per_frame),
            tokens_per_page=KV_TOKENS_PER_PAGE,
        )

    def _history_frames_for(self, tokens_per_frame: int) -> int:
        """Frames of history a rollout at this frame geometry gets from the pool: the
        configured window, which must fit, or for full history the most that fit."""
        window = self.sim.history_frames
        if window is not None:
            needed = self.pool_tokens_for_history(window, tokens_per_frame)
            if needed > self._pool_tokens:
                raise ValueError(
                    f"Cosmos3 Sim's window of {window} latent frames needs {needed} pool tokens "
                    f"at {tokens_per_frame} tokens per frame; the K/V cache holds "
                    f"{self._pool_tokens}. Raise "
                    "pipeline_config.kv_cache_free_gpu_memory_fraction or use a smaller frame."
                )
            return window
        window_tokens = BlockCausalKVCacheManager.window_tokens_for(
            self._pool_tokens,
            self._rollout_spec(1, tokens_per_frame),
            tokens_per_page=KV_TOKENS_PER_PAGE,
        )
        return window_tokens // tokens_per_frame

    def _rollout_spec(self, history_frames: int, tokens_per_frame: int) -> RolloutSpec:
        """The rollout's cache geometry: the window, one chunk staged per forward, and the
        causal blocks a forward cuts it into. The clean pass is one causal block per
        frame, up to ``chunk_frames`` of them. A denoising step is one causal block of
        its whole chunk, ``k`` frames for a chunk of ``k <= chunk_frames`` frames (frame 0
        is a chunk of one and the last one may be shorter), so every size above one
        frame is declared once."""
        sim = self.sim
        frames = sim.chunk_frames
        causal_blocks = {k * tokens_per_frame: 1 for k in sim.chunk_lengths()[1:]}
        causal_blocks[tokens_per_frame] = frames
        return RolloutSpec(
            window_tokens=max(history_frames, 1) * tokens_per_frame,
            max_staged_tokens=frames * tokens_per_frame,
            causal_blocks=causal_blocks,
            max_pin_tokens=sim.text_cache_max_len + sim.sink_frames * tokens_per_frame,
        )

    def _tokens_per_frame(self, height: int, width: int) -> int:
        """Tokens of one latent frame of ``height`` x ``width`` pixels."""
        s = self.vae_scale_factor_spatial
        return self._latent_tokens_per_frame(max(height // s, 1), max(width // s, 1))

    def _latent_tokens_per_frame(self, latent_height: int, latent_width: int) -> int:
        """Tokens of one latent frame: its action rows, then its patches."""
        Hp, Wp, _, _ = self._tf._pad_to_patch_size(latent_height, latent_width)
        return self.sim.action_tokens_per_frame + Hp * Wp

    def _shutdown_kv_cache(self) -> None:
        if self._kv_cache is not None:
            # Graphs captured over this cache read its pages and tables by address.
            for runner in self._cuda_graph_runners.values():
                runner.clear()
            self._kv_cache.shutdown()
            self._kv_cache = None

    def cleanup(self) -> None:
        super().cleanup()
        self._shutdown_kv_cache()
        self._steps = None

    # ------------------------------------------------------------------ CUDA graphs

    def _setup_cuda_graphs(self) -> None:
        """Run the chunk forward under CUDA graphs. The bidirectional forward is not
        wrapped: the rollout never calls it. Keys: the tensor shapes, the packing,
        the pass, whether the chunk's action rows are null and the forward plan's
        ``graph_key`` (cache, rollout spec, token count, causal block size). Commits
        rewrite the cache's device tensors in place, so one graph replays for every
        chunk of the same shape."""
        if not self.pipeline_config.cuda_graph.enable:
            return
        if self.offloader.stages():
            raise NotImplementedError(
                "CUDA graphs are not supported with visual generation offloading yet. "
                "Disable either cuda_graph_config.enable or cpu_offload_config.enable."
            )
        runner = CUDAGraphRunner(CUDAGraphRunnerConfig(use_cuda_graph=True))
        runner.register_extra_key_fn("clean_pass", lambda *a, **k: bool(k.get("clean_pass")))
        runner.register_extra_key_fn("null_actions", lambda *a, **k: bool(k.get("null_actions")))
        runner.register_extra_key_fn("packing", lambda *a, **k: k.get("packing"))
        runner.register_extra_key_fn("kv", lambda *a, kv=None, **k: kv.graph_key if kv else None)
        tf = self._tf
        tf._forward_causal_core = runner.wrap(tf._forward_causal_core)
        self._cuda_graph_runners["transformer.forward_causal"] = runner
        logger.info("CUDA graph runner: wrapping transformer.forward_causal")

    # ------------------------------------------------------------------ the rollout

    def _kv_cache_manager(self) -> BlockCausalKVCacheManager:
        """The one resident page pool, built once and kept across requests of every
        frame geometry: ``close()``/``open()`` keep its device tensors, so graphs
        captured over it stay valid, and a request's spec takes the pages it needs."""
        if self._kv_cache is not None:
            return self._kv_cache
        if not self._pool_settled and not self._is_warmup:
            # Warmup was skipped, so nothing measured the peak: size the pool from what
            # is free right now, as the LLM executor does without estimation. Reading
            # it can fail on one rank alone; the ranks agree on that before the MIN.
            fraction = self._kv_fraction
            free = budget = None
            sizing_error: Optional[Exception] = None
            try:
                free, _ = torch.cuda.mem_get_info(self.device)
                budget = self._pool_tokens_for_bytes(int(free * fraction))
            except Exception as error:
                sizing_error = error
            synchronize_media_prepare_status(sizing_error)
            self._settle_pool_tokens(budget)
            logger.warning(
                f"Cosmos3 Sim K/V cache sized without warmup: {self._pool_tokens} pool tokens "
                f"from {free / (1 << 30):.2f} GiB free at fraction {fraction}."
            )
        tf = self._tf
        attention = tf.gen_layers[0].cross_attention.attn
        if not attention.support_kv_cache_page_size(KV_TOKENS_PER_PAGE, self.dtype):
            raise RuntimeError(
                f"the {tf.gen_layers[0].cross_attention.attn_backend} attention backend has no "
                f"kernel for {KV_TOKENS_PER_PAGE}-token K/V pages with head_dim "
                f"{attention.head_dim} in {self.dtype} on this GPU; use the CUDNN backend."
            )
        self._kv_cache = BlockCausalKVCacheManager(
            tokens_per_page=KV_TOKENS_PER_PAGE,
            pool_tokens=self._pool_tokens,
            **self._kv_geometry(),
        )
        return self._kv_cache

    def _chunk_generator(self, seed: int, first_frame: int) -> torch.Generator:
        """The random stream of one chunk, seeded by the request seed plus the chunk's
        first latent frame, as the vLLM-Omni Sim pipeline seeds its chunks: a chunk's
        noise does not depend on the chunks before it. Requests whose seeds differ by a
        chunk's length draw each other's noise one chunk apart."""
        # Seeds are unsigned 64-bit: the request's may be the top of that range.
        return make_noise_generator((int(seed) + first_frame) % 2**64, self.device)

    def _step_schedule(self, request: _ResolvedRequest) -> FixedStochasticSchedule:
        """The checkpoint's fixed denoising schedule on the device, built once: every
        request samples it, whatever its mode."""
        if request.schedule.grid != "fixed":
            raise RuntimeError(
                f"Cosmos3 Sim samples the checkpoint's fixed schedule, not the "
                f"{request.schedule.grid!r} grid."
            )
        if self._steps is None:
            self._steps = self.sampling.fixed_stochastic_schedule(
                self.scheduler, self.device, request.schedule
            )
        return self._steps

    def _rollout_begin(
        self,
        request: _ResolvedRequest,
        inputs: _RolloutInputs,
        *,
        cond_ids: torch.Tensor,
        seed: int,
    ) -> _SimRollout:
        """Open the rollout: the prompt's K/V once, then the cache is ready for chunks.
        ``cond_ids`` ``[1, L]`` is the prompt without padding."""
        sim, tf = self.sim, self._tf
        C, num_latent_frames, H, W = inputs.latent_shape
        tokens_per_frame = self._latent_tokens_per_frame(H, W)
        text_len = cond_ids.shape[1]
        if self._is_warmup and not self._pool_settled:
            self._fit_measuring_pool(tokens_per_frame, num_latent_frames)
        # Building the pool, opening the cache and writing the prompt's K/V run on this
        # rank alone (the prompt tower has no collective) and can fail on it alone (out
        # of memory); the ranks agree on the outcome before the first chunk's collectives.
        kv_cache = spec = None
        setup_error: Optional[Exception] = None
        offload = self.offloader.context_if_requested
        try:
            kv_cache = self._kv_cache_manager()
            history_frames = self._history_frames_for(tokens_per_frame)
            self._check_history_fits(num_latent_frames, history_frames)
            steps = self._step_schedule(request)
            spec = self._rollout_spec(history_frames, tokens_per_frame)
            if self._is_warmup and self._pool_settled:
                self._warmed_specs.add(spec)
            kv_cache.open(spec, pin_tokens=text_len + sim.sink_frames * tokens_per_frame)
            # The text tower runs over the whole text cache for every prompt: one
            # shape, so nothing about it is set up inside a request.
            tf.write_prompt_kv(
                kv_cache, cond_ids, text_len, sim.text_cache_max_len, offload_context=offload
            )
            kv_cache.commit(text_len)
        except Exception as error:
            setup_error = error
        try:
            synchronize_media_prepare_status(setup_error)
        except Exception:
            if kv_cache is not None and spec is not None:
                self._close_rollout(kv_cache, spec)
            raise
        return _SimRollout(
            request=request,
            first_frame=inputs.first_frame,
            seed=int(seed),
            kv_cache=kv_cache,
            text_len=text_len,
            latent_shape=(C, H, W),
            steps=steps,
            offload=offload,
            null_actions=inputs.actions is None,
            spec=spec,
        )

    def _close_rollout(self, kv_cache: BlockCausalKVCacheManager, spec: RolloutSpec) -> None:
        """Close the rollout opened with ``spec``, if ``open`` got that far. Once a
        warmup has run, graphs exist only over the specs it ran, and what the cache
        keeps for any other spec is freed here."""
        kv_cache.close()
        if self._warmed_up_shapes and spec not in self._warmed_specs:
            kv_cache.drop_spec_metadata(spec)

    def _rollout_chunk(
        self,
        ro: "_SimRollout",
        f0: int,
        f1: int,
        action_hidden: torch.Tensor,
        *,
        commit: bool,
    ) -> torch.Tensor:
        """Denoise latent frames ``[f0, f1)`` against the committed history and, with
        ``commit``, run the clean pass that writes their K/V. ``action_hidden`` are the
        chunk's action tokens. The first frame, when the request gives it, keeps its
        latent and is not denoised. Returns the chunk's clean latents
        ``[1, C, f1 - f0, H, W]``."""
        tf, kv_cache, request, steps = self._tf, ro.kv_cache, ro.request, ro.steps
        k = f1 - f0
        chunk = dict(
            kv_cache=kv_cache,
            first_frame=f0,
            text_len=ro.text_len,
            action_hidden=action_hidden,
            # Frame 0, a chunk of its own, has no action before it.
            null_actions=f0 == 0 or ro.null_actions,
            fps=request.frame_rate,
            action_fps=request.action_fps,
            offload_context=ro.offload,
        )
        if f0 == 0 and ro.first_frame is not None:
            # Frame 0 is a chunk of its own.
            x = ro.first_frame
        else:
            C, H, W = ro.latent_shape
            generator = self._chunk_generator(ro.seed, f0)
            x = randn_tensor(
                (1, C, k, H, W), generator=generator, device=self.device, dtype=self.dtype
            )
            # Every chunk runs the whole schedule from its own noise.
            step_iter = (
                self._profile_denoise_steps(steps.timesteps)
                if self._profiler.enabled and not self._is_warmup
                else enumerate(steps.timesteps)
            )
            for i, timestep in step_iter:
                out = tf.forward_causal(x, timestep, **chunk)
                x = steps.step(i, out.video, x, generator)
        if commit:
            tf.forward_causal(x, None, clean_pass=True, **chunk)
            kv_cache.commit()
        return x

    def _rollout(
        self,
        request: _ResolvedRequest,
        inputs: _RolloutInputs,
        *,
        cond_ids: torch.Tensor,
        seed: int,
        timer: CudaPhaseTimer,
    ) -> Optional[torch.Tensor]:
        """The chunked causal rollout of one request: the prompt's K/V once, then per
        chunk the fixed denoising schedule over the committed history (skipped for a
        chunk of frames the request gives), the clean pass over the finished frames,
        and the commit of that pass's K/V. The last chunk gets no clean pass: nothing
        reads its K/V. ``cond_ids`` is the prompt without padding. Returns the video
        ``[1, T, H, W, 3]`` uint8 on the host when this rank decoded the chunks as they
        finished, else ``None``: a rank that decodes after the rollout has the frames
        in ``inputs.latents``, and the chunks go nowhere else."""
        sim = self.sim
        _, num_latent_frames, H, W = inputs.latent_shape
        s = self.vae_scale_factor_spatial
        frame_size = (request.height, request.width, H * s, W * s)
        self._report_unwarmed(frame_size)
        A = sim.action_tokens_per_frame
        self._tf.reset_cache()
        timer.mark_denoise_start()
        ro = self._rollout_begin(request, inputs, cond_ids=cond_ids, seed=seed)
        output = None
        try:
            output = _ChunkOutput(self, inputs.latents, num_latent_frames)
            for f0, f1 in sim.chunk_ranges(num_latent_frames):
                x = self._rollout_chunk(
                    ro,
                    f0,
                    f1,
                    inputs.action_hidden[:, f0 * A : f1 * A],
                    commit=f1 < num_latent_frames,
                )
                output.put(f0, f1, x)
            video = output.finish()
            self._warmed_frame_sizes.add(frame_size)
        finally:
            try:
                if output is not None:
                    output.close()
            finally:
                self._close_rollout(ro.kv_cache, ro.spec)
        return video

    def _rollout_output(
        self,
        request: _ResolvedRequest,
        inputs: _RolloutInputs,
        video: Optional[torch.Tensor],
        *,
        use_guardrails: bool,
        pipeline_start: float,
        timer: CudaPhaseTimer,
    ) -> PipelineOutput:
        """Decode the latents of a rollout whose chunks were not decoded as they finished
        (``video`` is ``None``), run the video guardrail and package the result: the
        video and, for forward dynamics, the trajectory as the request sent it."""
        timer.mark_post_start()
        if video is None:
            decode_start = time.time()
            video = self.decode_latents(inputs.latents, self._decode_latents)
            if self.rank == 0:
                logger.info(f"Video decoded in {time.time() - decode_start:.2f}s")
        elif self.rank == 0:
            logger.info("Video decoded while it was generated")
        if self.rank == 0:
            logger.info(f"Total pipeline time: {time.time() - pipeline_start:.2f}s")
            if use_guardrails and self.safety_checker is not None:
                with self.offloader.context_if_requested(COSMOS3_VIDEO_GUARDRAIL_OFFLOAD_COMPONENT):
                    video = check_video_safety(video, self.safety_checker)
        timer.mark_end()
        actions = inputs.actions
        return timer.fill(
            PipelineOutput(
                video=video,
                frame_rate=request.frame_rate,
                action=(
                    None
                    if actions is None
                    else actions[:, :, : inputs.raw_action_dim].float().cpu()
                ),
            )
        )

    def _report_unwarmed(self, frame_size: tuple[int, int, int, int]) -> None:
        """Warn about the first request of a frame size no rollout has run, once any
        has: ``(canvas height, canvas width, frame height, frame width)`` in pixels."""
        if (
            self._is_warmup
            or not self._warmed_frame_sizes
            or frame_size in self._warmed_frame_sizes
            or self.rank != 0
        ):
            return
        if self._warmed_up_shapes:
            cost = (
                "Requests of this size run without CUDA graphs, and this one compiles their kernels"
            )
        else:
            cost = "This request runs their first-use work (graph capture, kernel compilation)"
        logger.warning(
            f"Cosmos3 Sim: {frame_size[3]}x{frame_size[2]} frames on a "
            f"{frame_size[1]}x{frame_size[0]} canvas were not warmed up. {cost}; list the "
            "first-frame size under compilation_config.resolutions."
        )

    # ------------------------------------------------------------------ chunk VAE decode

    def _decode_failure(self, error: Exception) -> Exception:
        """A chunk decode of this rank failed. Alone, the rank raises ``error`` at once.
        With other ranks it returns ``error`` for the caller to raise after the
        rollout: they are inside the rollout's collectives, which complete only if
        this rank keeps running them."""
        if self.world_size == 1:
            raise error
        logger.error(
            f"Cosmos3 Sim: chunk decode failed; the request fails after its rollout: {error}"
        )
        return error

    def _start_chunk_decode(self, num_latent_frames: int) -> Optional["_ChunkDecoder"]:
        """Decode finished chunks during the rollout when this rank decodes alone and
        the VAE is the native streaming decoder; otherwise the usual decode after the
        rollout applies."""
        if not self._streams_decode():
            return None
        if self._decode_device is not None and self._decode_stream is None:
            self._decode_stream = torch.cuda.Stream(device=self._decode_device)
        vae = self._decode_vae or self.vae
        if not getattr(vae, "latent_affine_folded", False):
            raise RuntimeError(
                "Cosmos3 Sim decodes chunks with the latent statistics folded into the VAE; "
                "this VAE is not folded."
            )
        return _ChunkDecoder(vae, self._decode_stream, self._pixel_frames(num_latent_frames))

    def _streams_decode(self) -> bool:
        """Whether this rank decodes finished chunks itself with the streaming VAE: it is
        the one rank that decodes, and its VAE is not an offload stage."""
        return (
            self.decodes_latents()
            and not self._parallel_vae_enabled
            and hasattr(self.vae, "decode_stream_step")
            and not self.offloader.stages()
        )

    def _keeps_rollout_latents(self) -> bool:
        """Whether this rank decodes the video after the rollout, which then fills the
        request's latents."""
        return self.decodes_latents() and not self._streams_decode()

    def _scale_latents_for_decode(self, latents: torch.Tensor) -> torch.Tensor:
        """Latents as ``self.vae.decode`` takes them: unchanged when the VAE applies the
        checkpoint's latent statistics itself, else with the statistics undone."""
        if getattr(self.vae, "latent_affine_folded", False):
            return latents
        return super()._scale_latents_for_decode(latents)

    # ------------------------------------------------------------------ sessions
    #
    # A session is forward dynamics run one chunk at a time: it opens from a first
    # frame, which is its initial result, and every advance takes the action rows of
    # one chunk and returns that chunk's frames. The embodiment of the rows is a live
    # input, one name for all rows or one per row: it holds until the client sends
    # another.

    @property
    def supports_sessions(self) -> bool:
        return True

    def _session_action_rows(self) -> int:
        """Action rows one advance takes: those of one chunk of frames."""
        return self.sim.chunk_frames * self.sim.action_tokens_per_frame

    def _session_request(self, req: "DiffusionRequest") -> tuple[_ResolvedRequest, bool]:
        """``(request, use_guardrails)`` of a session: resolved as the forward-dynamics
        generation request of one advance, so a session and ``infer`` read a request
        alike. Raises ``ValueError`` for a request a session cannot serve."""
        params = req.params
        extra = params.extra_params or {}
        specified = params.model_fields_set

        def as_given(name: str) -> Any:
            return getattr(params, name) if name in specified else None

        if extra.get("action") is not None:
            raise ValueError(
                "A Cosmos3 Sim session takes its action rows through the 'actions' input of "
                "each advance, not through extra_params['action']."
            )
        refs_image, refs_video = params.image_reference, params.video_reference
        if not refs_image:
            raise ValueError(
                "A Cosmos3 Sim session starts from a first frame: give image_reference."
            )
        request, row_domain_ids = self._resolve_sim_request(
            image=refs_image[0].content,
            height=as_given("height"),
            width=as_given("width"),
            num_frames=None,
            num_inference_steps=as_given("num_inference_steps"),
            guidance_scale=as_given("guidance_scale"),
            max_sequence_length=params.max_sequence_length,
            frame_rate=as_given("frame_rate"),
            use_system_prompt=extra.get("use_system_prompt"),
            use_duration_template=extra.get("use_duration_template"),
            use_resolution_template=extra.get("use_resolution_template"),
            enable_audio=extra.get("enable_audio", False),
            output_type=extra.get("output_type", "video"),
            video=refs_video[0].content if refs_video else None,
            flow_shift=extra.get("flow_shift"),
            action_mode=extra.get("action_mode") or ACTION_MODE_FORWARD_DYNAMICS,
            domain_name=extra.get("domain_name"),
            domain_id=extra.get("domain_id"),
            raw_action_dim=extra.get("raw_action_dim"),
            action_chunk_size=self._session_action_rows(),
            use_state=extra.get("use_state"),
            action_resolution=extra.get("action_resolution"),
            action_fps=extra.get("action_fps"),
            transfer_config=resolve_transfer_config(extra, params, req.prompt),
            sigma_grid=extra.get("sigma_grid"),
        )
        if row_domain_ids is not None:
            raise ValueError(
                "A Cosmos3 Sim session opens with one embodiment; the 'domain_name' input "
                "changes it between advances."
            )
        if request.raw_action_dim is None:
            raise ValueError(
                "A Cosmos3 Sim session needs the width of an action row: name an embodiment "
                "the checkpoint declares, or give raw_action_dim."
            )
        use_guardrails = bool(extra.get("use_guardrails", True))
        return request, use_guardrails and not pipeline_cosmos3.TRTLLM_DISABLE_COSMOS3_GUARDRAILS

    def _session_frame_size(self, request: _ResolvedRequest) -> tuple[int, int]:
        """``(height, width)`` in pixels of the frames a session of ``request`` delivers:
        the picture's content, as the VAE decodes its latent."""
        s = self.vae_scale_factor_spatial
        return (
            max(request.action_content_height // s, 1) * s,
            max(request.action_content_width // s, 1) * s,
        )

    def _session_length(self, request: _ResolvedRequest) -> Optional[int]:
        """Advances a session of ``request`` may run. With a window: no limit. With full
        history every chunk reads all the frames before it, so as many as the K/V cache
        holds frames for at this frame size."""
        if self.sim.history_frames is not None:
            return None
        if not self._pool_settled:
            self._kv_cache_manager()  # sizes the pool when no warmup did
        height, width = self._session_frame_size(request)
        history = self._history_frames_for(self._tokens_per_frame(height, width))
        # Advance i generates frames [1 + i * c, 1 + (i + 1) * c) and reads the
        # 1 + i * c frames before them.
        return max((history - 1) // self.sim.chunk_frames + 1, 0) if history >= 1 else 0

    def session_capabilities(self, req: "DiffusionRequest") -> SessionCapabilities:
        if self.world_size > 1:
            raise ValueError(
                f"Cosmos3 Sim sessions run on one GPU; this engine runs {self.world_size} ranks."
            )
        if self._decode_device is not None or not self._streams_decode():
            raise ValueError(
                "A Cosmos3 Sim session decodes each chunk as it finishes, on the rollout's "
                "GPU: pipeline_config.vae_decode_device, component offloading and parallel "
                "VAE decode are not supported in a session."
            )
        request, _ = self._session_request(req)
        height, width = self._session_frame_size(request)
        rows, row_width = self._session_action_rows(), int(request.raw_action_dim)
        frames = self.sim.chunk_frames * self.vae_scale_factor_temporal
        return SessionCapabilities(
            inputs=(
                SessionInputSpec(
                    name="actions",
                    type="tensor",
                    dtype=torch.float32,
                    shape=(rows, row_width),
                    description=(
                        f"The {rows} action rows that lead into the next {frames} frames, "
                        f"{row_width} values per row."
                    ),
                ),
                SessionInputSpec(
                    name="domain_name",
                    type="list",
                    policy="live",
                    default=[request.domain_name],
                    description=(
                        f"The embodiment of the action rows: one name for all {rows} rows, or "
                        f"one per row. The checkpoint declares {sorted(self.sim.embodiments)}."
                    ),
                ),
            ),
            streams=(
                SessionStreamSpec(
                    name="video",
                    kind="video",
                    dtype=torch.uint8,
                    max_shape=(1, frames, height, width, 3),
                    rate=float(request.frame_rate),
                ),
            ),
            initial_result=True,
            length=self._session_length(request),
            lockstep=True,
        )

    def open_session(
        self, req: "DiffusionRequest", initial_slot: Optional["DeliverySlot"]
    ) -> tuple[_SimSession, AdvanceResult]:
        """Open the rollout, run frame 0 (the first frame, a chunk of its own) and
        decode it into ``initial_slot`` as the session's initial result."""
        request, use_guardrails = self._session_request(req)
        prompt = [req.prompt] if isinstance(req.prompt, str) else list(req.prompt)
        if len(prompt) != 1:
            raise ValueError("Cosmos3 Sim runs one prompt per request.")
        cond_ids = self._prompt_ids(request, prompt)
        if self._is_text_blocked(prompt, req.params.negative_prompt, use_guardrails):
            raise ValueError("Cosmos3 Sim session: the prompt was blocked by the guardrails.")
        sim = self.sim
        first_frame = self._first_frame_latent(request)
        domain_id = resolve_domain_id(
            domain_id=request.domain_id, domain_name=request.domain_name, require_explicit=True
        )
        # Frame 0 has no action before it: its rows are the null action.
        frame0_hidden = self._sim_action_hidden(None, domain_id, None, 1)
        inputs = _RolloutInputs(
            latent_shape=(first_frame.shape[1], 1 + sim.chunk_frames, *first_frame.shape[-2:]),
            first_frame=first_frame,
            action_hidden=frame0_hidden,
            actions=None,
            raw_action_dim=request.raw_action_dim,
            latents=None,
        )
        s = self.vae_scale_factor_spatial
        _, _, H, W = inputs.latent_shape
        self._report_unwarmed((request.height, request.width, H * s, W * s))
        self._tf.reset_cache()
        # The action rows arrive with each advance: only frame 0's are null.
        ro = replace(
            self._rollout_begin(request, inputs, cond_ids=cond_ids, seed=req.params.seed),
            null_actions=False,
        )
        session = _SimSession(
            rollout=ro,
            decoder=None,
            domain_id=domain_id,
            action_width=int(request.raw_action_dim),
            use_guardrails=use_guardrails,
            next_frame=1,
            remaining=self._session_length(request),
        )
        try:
            x = self._rollout_chunk(ro, 0, 1, frame0_hidden, commit=True)
            if initial_slot is not None:
                session.decoder = self._start_chunk_decode(1 + sim.chunk_frames)
            return session, self._session_result(session, x, initial_slot)
        except Exception:
            self.close_session(session)
            raise

    def validate_input(self, state: _SimSession, name: str, value: Any) -> None:
        if name == "actions":
            # The input's declaration already fixed the dtype and the shape.
            if not bool(torch.isfinite(value).all()):
                raise ValueError("Cosmos3 Sim session: action rows must be finite.")
        elif name == "domain_name":
            self._session_domain_runs(state, value)

    def _session_domain_runs(
        self, state: _SimSession, domain_names: Optional[Sequence[Optional[str]]]
    ) -> list[tuple[int, int]]:
        """The embodiment of an advance's action rows as ``(row_count, domain_id)`` runs
        in row order. ``domain_names`` is one name for all rows or one per row, from the
        checkpoint's table; ``None``, as a name or in place of the list, is the
        embodiment the session opened with. Raises ``ValueError`` for another number
        of names, a name the checkpoint does not declare, and an embodiment whose
        action rows are not as wide as the session's."""
        rows = self._session_action_rows()
        names = [None] if domain_names is None else list(domain_names)
        if len(names) == 1:
            names = names * rows
        if len(names) != rows:
            raise ValueError(
                f"Cosmos3 Sim session: domain_name takes one name or one per action row "
                f"({rows}), got {len(names)}."
            )
        ids = []
        for name in names:
            if name is None:
                ids.append(state.domain_id)
                continue
            if not isinstance(name, str):
                raise ValueError(f"Cosmos3 Sim session: domain_name must be a name, got {name!r}.")
            (domain_id,) = self.sim.row_domain_ids([name])
            self.sim.resolve_embodiment(None, domain_id, state.action_width)
            ids.append(domain_id)
        return domain_runs(ids)

    def advance(
        self, state: _SimSession, inputs: dict[str, Any], slot: Optional["DeliverySlot"]
    ) -> AdvanceResult:
        """Generate the next chunk of frames from its action rows and decode it into
        ``slot``."""
        f0 = state.next_frame
        f1 = f0 + self.sim.chunk_frames
        last = state.remaining is not None and state.remaining <= 1
        runs = self._session_domain_runs(state, inputs.get("domain_name"))
        hidden = self._session_action_hidden(inputs["actions"], runs)
        # Nothing reads the K/V of a session's last chunk.
        x = self._rollout_chunk(state.rollout, f0, f1, hidden, commit=not last)
        state.next_frame = f1
        if state.remaining is not None:
            state.remaining -= 1
        result = self._session_result(state, x, slot)
        result.done = last
        return result

    def close_session(self, state: _SimSession) -> None:
        decoder, state.decoder = state.decoder, None
        ro, state.rollout = state.rollout, None
        try:
            if decoder is not None:
                decoder.close()
        finally:
            if ro is not None:
                self._close_rollout(ro.kv_cache, ro.spec)

    def _session_action_hidden(
        self, rows: torch.Tensor, runs: Sequence[tuple[int, int]]
    ) -> torch.Tensor:
        """Action tokens ``[1, n, hidden_size]`` of ``n`` action rows ``[n, width]`` in
        host memory: zero-padded to the model's row width, each row projected with the
        weights of its embodiment (``runs``, as ``domain_runs`` returns them)."""
        tf = self._tf
        count, width = rows.shape
        padded = torch.zeros(1, count, tf.action_dim, device=self.device, dtype=self.dtype)
        padded[0, :, :width].copy_(rows)
        return tf.embed_action_rows(padded, runs)

    def _session_result(
        self, state: _SimSession, latents: torch.Tensor, slot: Optional["DeliverySlot"]
    ) -> AdvanceResult:
        """Decode one chunk's latents into ``slot`` and report the view written, with an
        event recorded behind this rank's work on the current stream. A rank given no
        slot decodes nothing."""
        written = {}
        if slot is not None:
            check = None
            if state.use_guardrails and self.safety_checker is not None:
                check = self.safety_checker.check_video_safety
            with self.offloader.context_if_requested(COSMOS3_VIDEO_GUARDRAIL_OFFLOAD_COMPONENT):
                written["video"] = state.decoder.write(latents, slot["video"], check)
        event = None
        if self.device.type == "cuda":
            event = torch.cuda.Event()
            event.record(torch.cuda.current_stream())
        return AdvanceResult(written=written, event=event)

    def _sim_action_hidden(
        self,
        given: Optional[torch.Tensor],
        domain_id: int,
        row_domain_ids: Optional[tuple[int, ...]],
        num_latent_frames: int,
    ) -> torch.Tensor:
        """``[1, T * A, hidden_size]`` action tokens, frame-major: frame ``f`` gets the
        ``A`` action rows of ``given`` (``[1, rows, action_dim]``) that lead into it,
        each projected with the weights of its own embodiment (``row_domain_ids``, else
        ``domain_id`` for all). Frame 0 has nothing before it and gets null (zero) rows
        in the first real row's embodiment; without an action stream (``given`` is
        ``None``) every frame gets null rows in the request's embodiment."""
        tf = self._tf
        A = self.sim.action_tokens_per_frame
        total = num_latent_frames * A
        rows = torch.zeros(1, total, tf.action_dim, device=self.device, dtype=self.dtype)
        runs = [(total, domain_id)]
        if given is not None:
            needed = (num_latent_frames - 1) * A
            if given.shape[1] < needed:
                raise ValueError(
                    f"{given.shape[1]} action rows for {num_latent_frames} latent frames; "
                    f"frames 1.. need {needed} ({A} per latent frame)"
                )
            rows[:, A : A + needed] = given[:, :needed]
            if row_domain_ids is not None and needed:
                runs = domain_runs(row_domain_ids[:needed], lead_rows=A)
        return tf.embed_action_rows(rows, runs)


__all__ = [
    "PIPELINE_CONFIG_DEFAULTS",
    "SIM_EXTRA_PARAMS",
    "Cosmos3SimPipeline",
    "domain_runs",
    "largest_tier_frame",
    "split_row_domain_ids",
]

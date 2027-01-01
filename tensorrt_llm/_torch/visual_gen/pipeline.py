# SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import contextlib
import dataclasses
import itertools
import math
import os
import time
from dataclasses import dataclass
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    Iterable,
    Iterator,
    List,
    Literal,
    Optional,
    Set,
    Tuple,
    Type,
)

import torch
import torch.distributed as dist
import torch.nn as nn
from pydantic import ConfigDict, Field, model_validator

from tensorrt_llm._torch.autotuner import autotune
from tensorrt_llm._torch.modules.linear import Linear
from tensorrt_llm._torch.nccl_window_graph import release_nccl_window_graph_owner
from tensorrt_llm._torch.nccl_window_tensor_scope import (
    discard_nccl_window_tensor_outputs,
    install_module_nccl_window_tensor_scopes,
    nccl_window_tensor_scope,
)
from tensorrt_llm._torch.visual_gen.pipeline_registry import PipelineComponent
from tensorrt_llm._utils import nvtx_range
from tensorrt_llm.functional import AllReduceStrategy
from tensorrt_llm.inputs.media_io import MediaModality
from tensorrt_llm.llmapi.utils import StrictBaseModel
from tensorrt_llm.logger import logger
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.visual_gen.params import MediaRole, declared_type_mismatch, is_declared_type

from .cache import CacheDiTAccelerator, SeaCacheAccelerator, TeaCacheAccelerator
from .checkpoints import WeightLoader
from .config import clear_attention_metadata_state
from .cuda_graph_runner import (
    BlockCUDAGraphRunner,
    CUDAGraphRunner,
    CUDAGraphRunnerConfig,
    SharedGraphPool,
    cuda_graph_warmup_scope,
    wrap_blocks_with_cuda_graphs,
)
from .mapping import _VisualGenAutotuneDist
from .modules.vae.parallel_vae_interface import ParallelVAEFactory, ParallelVAEResolutionError
from .offloading import OffloadPipelineStage, PipelineOffloader, transformer_component_offload_name
from .profiler import VisualGenProfiler
from .quantization.transformer_quant_dispatcher import (
    TransformerQuantDispatcher,
    TransformerQuantSchedule,
    fixed_quant_config,
)


@dataclass
class _TransformerQuantInputs:
    models: dict[int, Any]


class ExtraParamSchema(StrictBaseModel):
    """Schema for a model-specific extra parameter.

    Returned by ``VisualGen.extra_param_specs`` so callers can
    discover which ``extra_params`` keys are valid for the loaded pipeline.
    """

    type: str = Field(description="Python type name (e.g. 'float', 'int', 'bool').")
    default: Any = Field(default=None, description="Default value used when omitted.")
    description: str = Field(default="", description="Human-readable description.")
    range: Optional[tuple] = Field(
        default=None, description="Optional (min, max) range for numeric params."
    )
    validator: Optional[Callable[[Any], Any]] = Field(
        default=None,
        description="Optional value validator; raises ValueError on invalid "
        "values. Must be a module-level function (specs are pickled to the "
        "coordinator in the READY handshake).",
    )
    requires_tensor_output: bool = Field(
        default=False,
        description="Setting this parameter makes the request produce a result "
        "the media encoders cannot represent (a non-image/video modality), so "
        "the response must be a tensor payload. Serve resolves 'auto' to a "
        "tensor format and rejects an explicit encoder format. Declared here "
        "rather than hard-coded in the routes so the serving layer needs no "
        "per-model knowledge.",
    )

    tensor_output_values: Optional[tuple[str, ...]] = Field(
        default=None,
        description="Specific string values of this parameter that require a tensor "
        "payload instead of encoded media. Other values keep normal format routing.",
    )


class RoleSpec(StrictBaseModel):
    """One accepted role for a reference modality, with its count bounds."""

    role: MediaRole = Field(description="Role of the reference input.")
    min: int = Field(default=1, description="Minimum count for this role.")
    max: Optional[int] = Field(
        default=1, description="Maximum count for this role (None = unbounded)."
    )


class RefSlotSpec(StrictBaseModel):
    """Reference slot a pipeline accepts for one modality.

    A request item's ``role`` is required only when ``roles`` has more than one
    entry (same modality carries multiple roles, e.g. first + last frame);
    otherwise the single declared role is inferred. Exposed via
    ``VisualGen.ref_slot_specs`` and enforced by ``validate_visual_gen_params``.
    Pickled to the coordinator in the READY handshake, so keep it plain data.
    """

    modality: MediaModality = Field(description="Reference modality.")
    roles: List[RoleSpec] = Field(description="Accepted roles + counts for this modality.")


# ------------------------------------------------------------------ session declarations
# What a pipeline declares for one session: the inputs it takes while running, the
# streams it writes and how the session ends. Pickled to the client in its
# ``public()`` form, so the callables never leave the worker.


class SessionInputSpec(StrictBaseModel):
    """One named input the pipeline accepts during a session.

    A ``queued`` input supplies one value per advance and the worker waits for it;
    a ``live`` input is a state value the worker reads at each advance and never
    waits for. ``type`` is ``"tensor"`` or one of the type names
    ``ExtraParamSchema.type`` takes. A tensor input declares its ``dtype`` and
    ``shape``, and its value is a host tensor of exactly that dtype and shape. A
    value of another type is refused when it is submitted, and ``None`` is not
    checked. ``validator`` runs on rank 0 before admission and raises
    ``ValueError`` for a bad value. ``default`` is the value a live input holds
    until its first submit; a live input must declare one, and a declared
    default, ``None`` included, passes the type check and the validator like a
    submitted value.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, arbitrary_types_allowed=True)

    name: str
    type: str
    dtype: Optional[torch.dtype] = None
    shape: Optional[Tuple[int, ...]] = None
    policy: Literal["queued", "live"] = "queued"
    validator: Optional[Callable[[Any], None]] = None
    default: Any = None

    def mismatch(self, value: Any) -> Optional[str]:
        """Why ``value`` is not of the declared type, or ``None`` when it is.
        ``None`` is never a mismatch: it stands for a value left unset."""
        if self.type != "tensor":
            return declared_type_mismatch(self.type, value)
        if value is None:
            return None
        if not isinstance(value, torch.Tensor):
            return f"expected a tensor, got {type(value).__name__}"
        if value.dtype != self.dtype:
            return f"expected dtype {self.dtype}, got {value.dtype}"
        if tuple(value.shape) != self.shape:
            return f"expected shape {self.shape}, got {tuple(value.shape)}"
        if value.device.type != "cpu":
            return f"expected a host tensor, got one on {value.device}"
        return None

    @model_validator(mode="after")
    def _check_default(self) -> "SessionInputSpec":
        if self.type == "tensor":
            if self.dtype is None or self.shape is None:
                raise ValueError(f"tensor input {self.name!r} needs a dtype and a shape")
            if any(d <= 0 for d in self.shape):
                raise ValueError(f"tensor input {self.name!r}: shape must be positive")
        elif self.dtype is not None or self.shape is not None:
            raise ValueError(f"input {self.name!r}: only a tensor input has a dtype and a shape")
        elif not is_declared_type(self.type):
            raise ValueError(f"input {self.name!r}: unknown type {self.type!r}")
        declared = "default" in self.model_fields_set
        if self.policy == "live" and not declared:
            raise ValueError(
                f"live input {self.name!r} needs a default: the first advance reads it "
                "before any submit"
            )
        if not declared:
            return self
        mismatch = self.mismatch(self.default)
        if mismatch is not None:
            raise ValueError(f"input {self.name!r}: the default is refused: {mismatch}")
        if self.validator is not None:
            try:
                self.validator(self.default)
            except (ValueError, TypeError) as e:
                raise ValueError(f"input {self.name!r}: the default is refused: {e}") from e
        return self


class SessionStreamSpec(StrictBaseModel):
    """One named output stream the pipeline produces.

    ``max_shape`` is the largest tensor one result may carry for this stream; the
    slot pool sizes its buffers from it. ``axis`` is the dimension counted by a
    result's ``position`` (frames, samples or predictions). ``placement`` is where
    the slot buffer lives: shared page-locked host memory or device memory.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, arbitrary_types_allowed=True)

    name: str
    kind: str
    dtype: torch.dtype
    max_shape: Tuple[int, ...]
    axis: int = 1
    rate: Optional[float] = None
    placement: Literal["host", "device"] = "host"

    @model_validator(mode="after")
    def _check_geometry(self) -> "SessionStreamSpec":
        if not self.max_shape or any(d <= 0 for d in self.max_shape):
            raise ValueError(f"stream {self.name!r}: max_shape must be non-empty and positive")
        if not 0 <= self.axis < len(self.max_shape):
            raise ValueError(f"stream {self.name!r}: axis {self.axis} outside max_shape")
        return self

    @property
    def max_bytes(self) -> int:
        return math.prod(self.max_shape) * self.dtype.itemsize

    def mismatch(self, shape: Tuple[int, ...], dtype: torch.dtype) -> Optional[str]:
        """Why a result of ``shape`` and ``dtype`` is not one this stream declares,
        or ``None`` when it is: the declared dtype, the rank of ``max_shape`` and
        no axis longer than ``max_shape`` allows."""
        if dtype != self.dtype:
            return f"expected dtype {self.dtype}, got {dtype}"
        if len(shape) != len(self.max_shape):
            return f"expected {len(self.max_shape)} dimensions, got shape {tuple(shape)}"
        if any(size > limit for size, limit in zip(shape, self.max_shape)):
            return f"shape {tuple(shape)} exceeds the declared maximum {self.max_shape}"
        return None


class SessionCapabilities(StrictBaseModel):
    """What a pipeline declares for one session request.

    ``length`` is the number of advances of a finite session (0: it ends at open),
    ``None`` when the session is open-ended. ``lockstep`` marks an interactive session: one media
    result per advance, which enables ``advance()`` on the client. One advance
    consumes one value of every queued input, submitted together; at most
    ``queue_depth`` such sets wait at a time.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    inputs: Tuple[SessionInputSpec, ...] = ()
    streams: Tuple[SessionStreamSpec, ...]
    initial_result: bool = False
    length: Optional[int] = Field(default=None, ge=0)
    lockstep: bool = False
    queue_depth: int = Field(default=8, ge=1)

    @model_validator(mode="after")
    def _check_declarations(self) -> "SessionCapabilities":
        names = [s.name for s in self.inputs]
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate input names: {names}")
        stream_names = [s.name for s in self.streams]
        if len(set(stream_names)) != len(stream_names):
            raise ValueError(f"duplicate stream names: {stream_names}")
        if not self.streams:
            raise ValueError("a session must declare at least one stream")
        if self.lockstep and not self.queue_inputs:
            raise ValueError("a lockstep session has at least one queued input")
        return self

    @property
    def queue_inputs(self) -> Tuple[SessionInputSpec, ...]:
        return tuple(s for s in self.inputs if s.policy == "queued")

    @property
    def live_inputs(self) -> Tuple[SessionInputSpec, ...]:
        return tuple(s for s in self.inputs if s.policy == "live")

    @property
    def max_result_bytes(self) -> int:
        return sum(s.max_bytes for s in self.streams)

    def input(self, name: str) -> SessionInputSpec:
        for spec in self.inputs:
            if spec.name == name:
                return spec
        raise ValueError(f"unknown input {name!r}; declared: {[s.name for s in self.inputs]}")

    def stream(self, name: str) -> SessionStreamSpec:
        for spec in self.streams:
            if spec.name == name:
                return spec
        raise ValueError(f"unknown stream {name!r}; declared: {[s.name for s in self.streams]}")

    def public(self) -> "SessionCapabilities":
        """This declaration without the input validators: the picklable form sent
        to the client."""
        return self.model_copy(
            update={"inputs": tuple(s.model_copy(update={"validator": None}) for s in self.inputs)}
        )


@dataclass
class AdvanceResult:
    """The return type of ``advance`` and ``open_session``.

    The pipeline ran one unit of work on the session's state and wrote its
    streams into the slot it was given; this reports what it wrote, when that
    work is complete, and whether the session is over.
    """

    # The views written, by stream name: each one obtained from the slot's
    # ``view`` and filled. Their shapes and dtypes become the result's. Empty
    # when nothing was written (a rank with no slot, or a final empty advance).
    written: Dict[str, torch.Tensor] = dataclasses.field(default_factory=dict)

    # Recorded behind this rank's work for the call, its state updates and every
    # write into the slot. None only when all of it had completed on return.
    # Every rank returns one, slot or no slot.
    event: Optional[torch.cuda.Event] = None
    # The session ends after this result; the executor appends the terminal.
    done: bool = False


# ------------------------------------------------------------------ end session declarations


if TYPE_CHECKING:
    from .cache import CacheAccelerator
    from .config import DiffusionModelConfig, DiffusionPipelineConfig
    from .executor import DiffusionRequest
    from .parallel.token_sharded_ce_workspace import CeWorkspace
    from .sleep import SleepRestoreMode
    from .slot_pool import DeliverySlot
    from .ulysses_ce_context import HeadChunkedUlysses


def token_sharded_ce_workspaces(pipeline: "BasePipeline") -> tuple["CeWorkspace", ...]:
    """Visit each live TP workspace once in transformer order."""
    parallel = getattr(getattr(pipeline, "pipeline_config", None), "parallel", None)
    if not getattr(parallel, "token_sharded_tp", False):
        return ()
    return tuple(
        dict.fromkeys(
            workspace
            for _, model in pipeline.transformer_quant_models()
            for workspace in getattr(getattr(model, "sharder", None), "ce_workspaces", ())
        )
    )


def request_ce_use_count(pipeline: "BasePipeline") -> int:
    """Return the number of CE submissions used for request failure agreement."""
    return getattr(pipeline, "ulysses_ce_use_count", 0) + getattr(
        pipeline, "token_sharded_ce_use_count", 0
    )


class _PipelineUlyssesCEContext:
    """Own the CE exchanges used by one pipeline's attention layers."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self._exchanges: dict[dist.ProcessGroup, "HeadChunkedUlysses"] = {}

    def get_exchange(self, group: dist.ProcessGroup, plan: str) -> "HeadChunkedUlysses":
        exchange = self._exchanges.get(group)
        if exchange is None:
            from .ulysses_ce_context import HeadChunkedUlysses

            exchange = HeadChunkedUlysses(group, self.device, plan)
            self._exchanges[group] = exchange
        elif exchange.plan != plan:
            raise ValueError("One Ulysses group cannot use different CE head plans in one pipeline")
        return exchange

    @property
    def has_live_transport(self) -> bool:
        return any(exchange.transport is not None for exchange in self._exchanges.values())

    @property
    def needs_eager_warmup(self) -> bool:
        return self.has_live_transport

    @property
    def ce_use_count(self) -> int:
        """Count CE uses, including graph replays, since this pipeline was created."""
        return sum(exchange.ce_use_count for exchange in self._exchanges.values())

    def ce_use_counts(self) -> dict["HeadChunkedUlysses", int]:
        """Snapshot each exchange separately so graphs track only their own CE users."""
        return {exchange: exchange.ce_use_count for exchange in self._exchanges.values()}

    def prepare(self) -> None:
        for exchange in self._exchanges.values():
            exchange.prepare()

    def before_graph_replay(self) -> None:
        for exchange in self._exchanges.values():
            exchange.before_graph_replay()

    def close(self) -> None:
        for exchange in self._exchanges.values():
            exchange.close()
        self._exchanges.clear()


class BasePipeline(nn.Module):
    """
    Base class for diffusion pipelines.
    """

    supports_image_edit: bool = False
    # Opt in only after implementing per-request noise and batched media output.
    supports_dynamic_batching: bool = False
    # With Cache-DiT + CUDA graphs, capture each transformer block as its own graph. Block
    # graphs are captured only during warmup, so opt in only when the warmup shapes give the
    # block graph keys of the requests to serve (e.g. text padded to a fixed length). Blocks
    # whose inputs warmup did not produce (another batch size or text length, or a graph key
    # warmup did not reach, such as a later sparse-attention phase) run without graphs and
    # log a warning once per new input.
    supports_blockwise_cuda_graphs: bool = False
    # [completed, total] steps of each denoise loop of the current pipeline call.
    # DiffusionExecutor._run_request sets a new list for each call and logs it.
    # None (warmup, direct calls and the streaming executor): not recorded.
    denoise_progress: Optional[List[List[Optional[int]]]] = None

    @classmethod
    def resolve_variant(cls, config: "DiffusionPipelineConfig") -> Type["BasePipeline"]:
        """Return *cls* or a more specialized subclass based on *config*.

        Override in subclasses to select a variant pipeline at creation
        time (e.g. upgrading a base pipeline to a two-stage variant when
        extra checkpoint paths are provided).  The default returns *cls*
        unchanged.
        """
        return cls

    def __init__(self, pipeline_config: "DiffusionPipelineConfig"):
        super().__init__()
        parallel = getattr(pipeline_config, "parallel", None)
        self._ulysses_ce_context = (
            _PipelineUlyssesCEContext(torch.device(getattr(pipeline_config, "device", "cuda")))
            if getattr(parallel, "ulysses_head_plan", None) is not None
            else None
        )
        self.pipeline_config = pipeline_config
        if self._ulysses_ce_context is not None:
            self.pipeline_config = pipeline_config.model_copy(
                update={
                    "model_configs": {
                        name: self._with_ulysses_ce_context(config)
                        for name, config in pipeline_config.model_configs.items()
                    }
                }
            )
        self.config = pipeline_config.primary_pretrained_config
        self.mapping: Mapping = getattr(pipeline_config, "mapping", None) or Mapping()
        self._device = torch.device(getattr(pipeline_config, "device", "cuda"))
        self._cuda_graph_runners: Dict[str, CUDAGraphRunner] = {}
        self._cuda_graph_shared_pool: Optional[SharedGraphPool] = None
        self._nccl_window_tensor_scope_hooks: List[torch.utils.hooks.RemovableHandle] = []
        self._nccl_window_tensor_scope_device_anchor: Optional[torch.Tensor] = None
        self.offloader = PipelineOffloader(self)
        self._parallel_vae_enabled: bool = False
        self._warmed_up_shapes: Set[tuple] = set()
        self._runtime_lora_applications: List[Any] = []

        # Unified cache acceleration (TeaCache, Cache-DiT, SeaCache); see _setup_cache_acceleration
        self.cache_accelerator: Optional["CacheAccelerator"] = None

        # Components
        self.transformer: Optional[nn.Module] = None
        self.vae: Optional[nn.Module] = None
        self.text_encoder: Optional[nn.Module] = None
        self.tokenizer: Optional[Any] = None
        self.scheduler: Optional[Any] = None
        self._is_warmup: bool = False

        # Profiler window scoping (TLLM_PROFILE_VISUAL_GEN_START_STOP env var)
        self._profiler = VisualGenProfiler(rank=self.rank)

        # Initialize transformer
        self._init_transformer_quant_paths()

        self._install_nccl_window_tensor_scope_hooks()

        # CUDA graph runner - wrap transformer.forward
        # Order matters: TeaCache will wrap on top of it and still call the
        # graphed transformer.forward if should_compute == True.
        self._setup_transformer_quant_graphs()

    def _with_ulysses_ce_context(self, config: "DiffusionModelConfig") -> "DiffusionModelConfig":
        if self._ulysses_ce_context is None:
            return config
        state = dict(config.attention_metadata_state or {})
        state["_ulysses_ce_context"] = self._ulysses_ce_context
        return config.model_copy(update={"attention_metadata_state": state})

    def run_inference(self, req: Any) -> Any:
        """Run model-specific inference within shared request profiler boundaries."""
        return self._run_scoped(self.infer, req)

    @property
    def ulysses_ce_use_count(self) -> int:
        context = getattr(self, "_ulysses_ce_context", None)
        return context.ce_use_count if isinstance(context, _PipelineUlyssesCEContext) else 0

    @property
    def token_sharded_ce_use_count(self) -> int:
        """Count submissions across the shared TP workspaces and quant variants."""
        return sum(workspace.ce_use_count for workspace in token_sharded_ce_workspaces(self))

    def run_session_call(
        self, hook: Callable[..., Any], *args: Any, keep: Any = None, capture: bool
    ) -> Any:
        """Run a session hook (``open_session``, ``advance``, ``close_session``)
        within the boundaries ``run_inference`` gives ``infer``. NCCL window
        tensors the call produced are released when it returns, except those
        reachable from its return value or from ``keep``. With ``capture``
        false, no CUDA graph is captured during the call: inputs without a
        captured graph run without one."""
        return self._run_scoped(hook, *args, keep=keep, capture=capture)

    def _run_scoped(
        self, call: Callable[..., Any], *args: Any, keep: Any = None, capture: bool = True
    ) -> Any:
        profiler_scope = (
            contextlib.nullcontext() if self._is_warmup else self._profiler.request_scope()
        )
        held = []
        ce_uses_before = request_ce_use_count(self)
        if not capture:
            for runner in getattr(self, "_cuda_graph_runners", {}).values():
                held.append((runner, runner.allow_capture))
                runner.allow_capture = False
        try:
            with profiler_scope:
                anchor_fn = getattr(self, "_nccl_window_tensor_scope_anchor", None)
                anchor = anchor_fn() if anchor_fn is not None else None
                if anchor is None:
                    return call(*args)
                with nccl_window_tensor_scope(anchor) as scope:
                    result = scope.escape(call(*args))
                    if keep is not None:
                        scope.escape(keep)
                    return result
        except Exception as exc:
            if request_ce_use_count(self) != ce_uses_before:
                from .parallel.ce_transport import CeTransportUnrecoverableError

                if not isinstance(exc, CeTransportUnrecoverableError):
                    raise CeTransportUnrecoverableError(
                        "A pipeline call failed after copy-engine communication began; restart the process group."
                    ) from exc
            raise
        finally:
            # Restored first, so closing block capture below is not undone.
            for runner, allowed in held:
                runner.allow_capture = allowed
            if not self._is_warmup:
                # Without a warmup, block graphs are captured during the first call
                # only. Close on every rank, also when the call failed on this one.
                self._stop_block_graph_capture()

    def _profile_denoise_steps(self, timesteps: Iterable[Any]) -> Iterator[Tuple[int, Any]]:
        """Enumerate a denoise loop's steps within its profiling windows.

        ``BasePipeline.denoise()`` uses this, and so must any pipeline that
        writes its own denoise loop (Qwen-Image, LTX-2 stage 2) — otherwise
        that loop is silently absent from every trace. Substitute it for the
        loop's ``enumerate()``; it owns every window boundary the loop has::

            for i, t in self._profile_denoise_steps(timesteps):
                ...

        It also publishes each step as ``(step, num_steps)`` under
        ``denoise_step`` in every transformer component's attention metadata
        state, for the attention recipes that follow the step schedule, and
        clears it when the loop ends. It records the loop's progress in
        ``denoise_progress`` (see ``_count_denoise_steps``).
        """
        try:
            num_steps = len(timesteps) if hasattr(timesteps, "__len__") else None
            if num_steps is None and getattr(self, "_transformer_quant_schedules", {}):
                timesteps = tuple(timesteps)
                num_steps = len(timesteps)
            if not self._is_warmup and num_steps is not None:
                self._validate_quant_ignore_steps(num_steps)
            steps = enumerate(timesteps) if self._is_warmup else self._profiler.steps(timesteps)
            for i, t in self._count_denoise_steps(steps, num_steps):
                self._publish_denoise_step(None if num_steps is None else (i, num_steps))
                yield i, t
        finally:
            self._publish_denoise_step(None)

    def _count_denoise_steps(
        self, steps: Iterable[Tuple[int, Any]], num_steps: Optional[int]
    ) -> Iterator[Tuple[int, Any]]:
        """Pass a denoise loop's ``(step, timestep)`` pairs through and record its progress.

        When ``denoise_progress`` is a list, the loop adds one ``[completed, num_steps]``
        entry. A step counts as completed when the loop asks for the next step or ends
        normally, so a step that raises does not count. Recording never consumes ``steps``
        ahead of the loop: a ``num_steps`` of ``None`` (an iterable without a length) becomes
        the completed count when the loop runs out, and stays ``None`` if it stops early.
        A loop that does not use ``_profile_denoise_steps`` wraps its ``enumerate()`` in
        this method.
        """
        if self.denoise_progress is None:
            yield from steps
            return
        progress = [0, num_steps]
        self.denoise_progress.append(progress)
        for i, t in steps:
            yield i, t
            progress[0] = i + 1
        if progress[1] is None:
            progress[1] = progress[0]

    def _validate_quant_ignore_steps(self, num_steps: int) -> None:
        """Validate exclusions against the active stage's local step range."""
        offset = getattr(self, "_quant_ignore_step_offset", 0)
        for component, schedule in getattr(self, "_transformer_quant_schedules", {}).items():
            schedule = schedule.for_stage(offset)
            for field, ignored in (
                ("quant_config", schedule.linear),
                ("attention_config.quant_attention_config", schedule.attention),
            ):
                invalid = sorted(step for step in ignored if step >= num_steps)
                if invalid:
                    raise ValueError(
                        f"{field}.ignore_steps contains out-of-range indices {invalid} for "
                        f"{component}: the active step schedule has {num_steps} steps. "
                        f"Every index must be smaller than {num_steps}."
                    )

    def _publish_denoise_step(self, denoise_step: Optional[Tuple[int, int]]) -> None:
        """Select Linear instances and publish attention's decision before forward."""
        step = None if denoise_step is None else denoise_step[0]
        if step is not None:
            step += getattr(self, "_quant_ignore_step_offset", 0)
        dispatchers = getattr(self, "_transformer_quant_dispatchers", {})
        schedules = getattr(self, "_transformer_quant_schedules", {})
        forced = getattr(self, "_forced_quant_ignore_key", None)
        # Partially constructed pipelines may not have resolved their components yet.
        for name in getattr(self, "transformer_components", None) or ():
            schedule = schedules.get(name)
            ignore_attention = False
            if schedule is not None and schedule.attention:
                ignore_attention = step in schedule.attention if forced is None else forced[1]
            if name in dispatchers:
                dispatcher = dispatchers[name]
                forced_linear = None if forced is None else forced[0]
                setattr(self, name, dispatcher.select(step, force_ignore=forced_linear))
                models = dispatcher.variants.values()
            else:
                models = (getattr(self, name, None),)
            for model in models:
                state = getattr(
                    getattr(model, "model_config", None), "attention_metadata_state", None
                )
                if state is not None:
                    state["denoise_step"] = denoise_step
                    state["attention_quant_ignored"] = ignore_attention
                    bf16_state = state.get("bf16_attention_metadata_state")
                    if bf16_state is not None:
                        bf16_state["denoise_step"] = denoise_step

    def _fixed_pipeline_quant_config(self, linear_quant_ignored: bool) -> "DiffusionPipelineConfig":
        configs = {
            name: self._with_ulysses_ce_context(
                fixed_quant_config(
                    config,
                    linear_quant_ignored and name in self._transformer_quant_dispatchers,
                )
            )
            for name, config in self.pipeline_config.model_configs.items()
        }
        return self._pipeline_config_with_model_configs(configs)

    def _pipeline_config_with_model_configs(
        self, configs: dict[str, "DiffusionModelConfig"]
    ) -> "DiffusionPipelineConfig":
        primary = configs["transformer"]
        return self.pipeline_config.model_copy(
            update={
                "model_configs": configs,
                "quant_config": primary.quant_config,
                "quant_config_dict": primary.quant_config_dict,
                "dynamic_weight_quant": primary.dynamic_weight_quant,
                "force_dynamic_quantization": primary.force_dynamic_quantization,
                "attention": primary.attention,
            }
        )

    def _init_transformer_quant_paths(self) -> None:
        """Build a second native Transformer only for Linear step exclusions."""
        self._transformer_quant_dispatchers = nn.ModuleDict()
        configs = getattr(self.pipeline_config, "model_configs", {})
        schedules = {
            name: TransformerQuantSchedule.from_config(config) for name, config in configs.items()
        }
        self._transformer_quant_schedules = schedules
        self._quant_ignore_step_offset = 0
        self._forced_quant_ignore_key = None
        original = self.pipeline_config
        models = {}
        try:
            if any(schedule.linear or schedule.attention for schedule in schedules.values()):
                self.pipeline_config = self._fixed_pipeline_quant_config(False)
            self._init_transformer()
            self.pipeline_config = original
            models = {name: getattr(self, name) for name in self.transformer_components}
            schedules = {name: schedules[name] for name in models if name in schedules}
            self._transformer_quant_schedules = schedules
            if not any(schedule.linear for schedule in schedules.values()):
                return
            for name, schedule in schedules.items():
                if schedule.linear:
                    dispatcher = TransformerQuantDispatcher(schedule)
                    dispatcher.add(False, models[name])
                    self._transformer_quant_dispatchers[name] = dispatcher
            self.pipeline_config = self._fixed_pipeline_quant_config(True)
            self._init_transformer()
            for name, dispatcher in self._transformer_quant_dispatchers.items():
                dispatcher.add(True, getattr(self, name))
        finally:
            self.pipeline_config = original
            for name, model in models.items():
                setattr(self, name, model)
        self._publish_denoise_step(None)

    @contextlib.contextmanager
    def transformer_quant_context(self, linear_quant_ignored: bool) -> Iterator[None]:
        """Bind real Linear component models for a native lifecycle operation."""
        dispatchers = getattr(self, "_transformer_quant_dispatchers", {})
        original = self.pipeline_config
        previous = {name: getattr(self, name) for name in dispatchers}
        try:
            configs = dict(getattr(original, "model_configs", {}))
            for name, dispatcher in dispatchers.items():
                model = dispatcher.variants[dispatcher.variant_name(linear_quant_ignored)]
                setattr(self, name, model)
                configs[name] = model.model_config
            if dispatchers:
                self.pipeline_config = self._pipeline_config_with_model_configs(configs)
            yield
        finally:
            self.pipeline_config = original
            for name, model in previous.items():
                setattr(self, name, model)

    def transformer_quant_models(
        self, component: str | None = None
    ) -> Iterator[tuple[str, nn.Module]]:
        """Visit every native Linear instance, or the single native component."""
        dispatchers = getattr(self, "_transformer_quant_dispatchers", {})
        for name in self.transformer_components:
            if component is not None and component != name:
                continue
            if name not in dispatchers:
                yield name, getattr(self, name)
            else:
                for variant_name, model in dispatchers[name].models():
                    yield f"_transformer_quant_dispatchers.{name}.variants.{variant_name}", model

    def load_transformer_quant_weights(self, weights: dict) -> None:
        """Load each native Linear instance from the original checkpoint."""
        if not getattr(self, "_transformer_quant_dispatchers", {}):
            self.load_weights(weights)
            return
        for linear_quant_ignored in (False, True):
            with self.transformer_quant_context(linear_quant_ignored):
                self.load_weights(weights)
        for _, model in self.transformer_quant_models():
            if hasattr(model, "post_load_weights"):
                model.post_load_weights()

    def _setup_transformer_quant_graphs(self) -> None:
        self._setup_cuda_graphs()
        dispatchers = self._transformer_quant_dispatchers
        runners = self._cuda_graph_runners
        if not dispatchers or not runners:
            self._install_ulysses_ce_replay_hook(runners.values())
            return

        # Keep the existing runners for components whose Linear precision stays fixed.
        self._cuda_graph_runners = {
            name: runner for name, runner in runners.items() if name not in dispatchers
        }
        try:
            with self.transformer_quant_context(True):
                self._setup_cuda_graphs()
            for name in dispatchers:
                runners[f"{name}_quantized"] = runners.pop(name)
                runners[f"{name}_bf16"] = self._cuda_graph_runners[name]
        finally:
            self._cuda_graph_runners = runners
        self._install_ulysses_ce_replay_hook(runners.values())

    def _install_ulysses_ce_replay_hook(self, runners: Iterable[CUDAGraphRunner]) -> None:
        context = self._ulysses_ce_context
        if context is not None:
            for runner in runners:
                runner.set_ce_replay_hook(
                    context.before_graph_replay, use_counts=context.ce_use_counts
                )

    @contextlib.contextmanager
    def transformer_quant_stage(self, *, ignore_steps_offset: int) -> Iterator[None]:
        """Translate stage-local loop indices without changing the native models."""
        previous = getattr(self, "_quant_ignore_step_offset", 0)
        try:
            self._quant_ignore_step_offset = ignore_steps_offset
            yield
        finally:
            self._quant_ignore_step_offset = previous
            self._publish_denoise_step(None)

    def prepare_transformer_inputs(self, method: str, **kwargs: Any) -> Any:
        """Prepare model-dependent request inputs once for every active-stage path."""
        if "transformer" not in getattr(self, "_transformer_quant_dispatchers", {}):
            return getattr(self.transformer, method)(**kwargs)
        dispatcher = self._transformer_quant_dispatchers["transformer"]
        return _TransformerQuantInputs(
            {id(model): getattr(model, method)(**kwargs) for _, model in dispatcher.models()}
        )

    def resolve_transformer_inputs(self, value: Any) -> Any:
        return (
            value.models[id(self.transformer)]
            if isinstance(value, _TransformerQuantInputs)
            else value
        )

    def all_offload_pipeline_components(self) -> dict[str, nn.Module]:
        """Expose every fixed path under its original logical offload component."""
        if not getattr(self, "_transformer_quant_dispatchers", {}):
            return self.offload_pipeline_components()
        components: dict[str, list[nn.Module]] = {}
        for linear_quant_ignored in (False, True):
            with self.transformer_quant_context(linear_quant_ignored):
                for name, module in self.offload_pipeline_components().items():
                    group = components.setdefault(name, [])
                    if all(module is not other for other in group):
                        group.append(module)
        return {
            name: modules[0] if len(modules) == 1 else nn.ModuleList(modules)
            for name, modules in components.items()
        }

    def _get_or_create_cuda_graph_shared_pool(self) -> SharedGraphPool:
        """Return the pipeline-owned pool shared by non-concurrent graph runners."""
        shared_pool = getattr(self, "_cuda_graph_shared_pool", None)
        if shared_pool is None:
            shared_pool = SharedGraphPool()
            self._cuda_graph_shared_pool = shared_pool
        return shared_pool

    def _setup_cuda_graphs(self):
        """Wrap all transformer components with CUDA graph capture/replay.

        Composes with torch.compile: the runner wraps the (outer) transformer
        ``forward`` while torch.compile compiles the inner transformer blocks
        (see ``torch_compile``). Graph capture happens during warmup, by which
        point the runner's own ``WARMUP_STEPS`` eager iterations have already
        triggered torch.compile's lazy compilation, so the captured graph
        contains the optimized compiled kernels. (The ``LTX2Pipeline`` override
        relies on the same ordering.)

        With Cache-DiT, blocks are captured individually (_setup_blockwise_cuda_graphs).
        """
        if not self.pipeline_config.cuda_graph.enable:
            return

        if self.offloader.stages():
            raise NotImplementedError(
                "CUDA graphs are not supported with visual generation offloading yet. "
                "Disable either cuda_graph_config.enable or cpu_offload_config.enable."
            )

        if self._uses_blockwise_cuda_graphs():
            return  # Cache-DiT: blocks are captured one by one in _setup_cache_acceleration

        if len(self.transformer_components) > 1 or self._transformer_quant_dispatchers:
            logger.info(
                "CUDA graph runner: multiple transformer components, using shared graph pool"
            )
            shared_pool = self._get_or_create_cuda_graph_shared_pool()
        else:
            shared_pool = None

        compile_note = " (with torch.compile)" if self.pipeline_config.torch_compile.enable else ""
        for name in self.transformer_components:
            model = getattr(self, name, None)
            if model is None:
                continue
            if name in self._cuda_graph_runners:
                continue

            runner = CUDAGraphRunner(
                CUDAGraphRunnerConfig(use_cuda_graph=True),
                shared_pool,
            )
            model.register_cuda_graph_extra_key_fns(runner)
            logger.info(f"CUDA graph runner: wrapping {name}.forward{compile_note}")
            sharder = getattr(model, "sharder", None)
            from .parallel.token_sharded_tp import TokenShardedSequenceSharder

            if isinstance(sharder, TokenShardedSequenceSharder):
                replay_guard = sharder.graph_replay
                replay_use_counts = sharder.graph_ce_use_counts
            else:
                replay_guard = getattr(sharder, "graph_replay", None)
                replay_use_counts = getattr(sharder, "graph_ce_use_counts", None)
            model.forward = runner.wrap(
                model.forward,
                replay_guard=replay_guard,
                replay_use_counts=replay_use_counts,
                capture_guard=getattr(model, "cuda_graph_capture_guard", None)
                or getattr(sharder, "graph_capture", None),
            )
            self._cuda_graph_runners[name] = runner

    def _uses_blockwise_cuda_graphs(self) -> bool:
        """Cache-DiT picks the blocks inside ``forward``, so graphs must be per block."""
        cfg = getattr(self, "pipeline_config", None)  # None if built without __init__
        return (
            self.supports_blockwise_cuda_graphs
            and cfg is not None
            and bool(cfg.cuda_graph.enable)
            and cfg.cache_backend == "cache_dit"
        )

    def _stop_block_graph_capture(self) -> None:
        """Run block graph keys first seen from now on eagerly, once block graphs exist.

        Warmup decides the captured shapes, as batch sizes do for LLM CUDA graphs: a shape
        it did not cover runs without graphs instead of adding graphs and input buffers to
        every block for the rest of the process. Capture stays open while no block graph
        exists, e.g. after a first request that ran with graphs disabled (a FLUX.2 edit).
        Every rank captures the same block graphs, so every rank decides alike. Blocks that
        are still without a graph when capture closes (a first request that failed partway
        through capture) are logged.
        """
        runners = [
            runner
            for runner in getattr(self, "_cuda_graph_runners", {}).values()
            if isinstance(runner, BlockCUDAGraphRunner)
        ]
        if any(runner.graphs for runner in runners):
            uncaptured = [r.name for r in runners if r.allow_capture and not r.graphs]
            if uncaptured:
                more = ", ..." if len(uncaptured) > 1 else ""
                logger.warning(
                    f"Block CUDA graph capture closed with {len(uncaptured)} of {len(runners)} "
                    f"blocks uncaptured ({uncaptured[0]}{more}); they run without CUDA graphs."
                )
            for runner in runners:
                runner.allow_capture = False

    def _setup_blockwise_cuda_graphs(self) -> None:
        """Capture each block as its own graph (after torch.compile, before Cache-DiT)."""
        if self.offloader.stages():
            raise NotImplementedError(
                "CUDA graphs are not supported with visual generation offloading yet. "
                "Disable either cuda_graph_config.enable or cpu_offload_config.enable."
            )

        shared_pool = self._get_or_create_cuda_graph_shared_pool()
        compile_note = " (with torch.compile)" if self.pipeline_config.torch_compile.enable else ""
        for name in self.transformer_components:
            model = getattr(self, name, None)
            if model is None:
                continue
            block_attrs = self._find_transformer_blocks(model)
            runners = wrap_blocks_with_cuda_graphs(model, block_attrs, shared_pool, name=name)
            self._install_ulysses_ce_replay_hook(runners.values())
            logger.info(
                f"CUDA graph runner: Cache-DiT is enabled, capturing each of the "
                f"{len(runners)} blocks in {name}.{{{', '.join(block_attrs)}}} as its "
                f"own graph{compile_note}"
            )
            self._cuda_graph_runners.update(runners)

    @contextlib.contextmanager
    def disallow_cuda_graph_capture(self):
        """Run wrapped forwards eagerly instead of capturing new CUDA graphs."""
        prev = {name: r.allow_capture for name, r in self._cuda_graph_runners.items()}
        for r in self._cuda_graph_runners.values():
            r.allow_capture = False
        try:
            yield
        finally:
            for name, r in self._cuda_graph_runners.items():
                r.allow_capture = prev[name]

    @property
    def rank(self):
        return dist.get_rank() if dist.is_initialized() else 0

    @property
    def world_size(self):
        return dist.get_world_size() if dist.is_initialized() else 1

    @property
    def dtype(self):
        return self.pipeline_config.torch_dtype

    @property
    def device(self):
        return self._device

    @property
    def transformer_components(self) -> list[str]:
        """Return names of transformer components this pipeline needs."""
        return [PipelineComponent.TRANSFORMER.value] if self.transformer is not None else []

    def warmup_cache_key(self, height: int, width: int, num_frames: int) -> tuple:
        """Return the cache key for a given warmup shape.

        Image models (FLUX) override to return (height, width), ignoring
        num_frames, plus batch size and text length with per-block CUDA graphs.
        Video models use the default (height, width, num_frames).
        The executor uses this to check whether a request shape was warmed up.
        """
        return (height, width, num_frames)

    def request_warmup_cache_key(self, req: Any) -> tuple:
        """Return the warmup cache key for a prepared inference request."""
        return self.warmup_cache_key(
            req.params.height,
            req.params.width,
            num_frames=req.params.num_frames,
        )

    @property
    def default_warmup_resolutions(self) -> List[Tuple[int, int]]:
        """Model-specific default warmup resolutions (height, width).

        Subclasses should override. Combined with default_warmup_num_frames
        via Cartesian product to produce warmup shapes.
        """
        return []

    @property
    def default_warmup_num_frames(self) -> List[int]:
        """Model-specific default warmup frame counts.

        Subclasses should override. Combined with default_warmup_resolutions
        via Cartesian product to produce warmup shapes.
        """
        return []

    @property
    def default_warmup_steps(self) -> int:
        """Model-specific default denoising steps for warmup. Subclass override."""
        return 2

    @property
    def resolution_multiple_of(self) -> Tuple[int, int]:
        """(h_multiple, w_multiple) resolution constraint. Subclass override."""
        return (1, 1)

    def validate_resolution(self, height: int, width: int, num_frames: int) -> None:
        """Validate resolution against model constraints. Raises ValueError.

        Only checks resolution constraints (must be positive and divisible by
        model-specific multiples). Frame count is NOT validated here — following
        HuggingFace diffusers convention, invalid frame counts are silently
        rounded in forward() instead of rejected.
        """
        if height <= 0 or width <= 0 or num_frames <= 0:
            raise ValueError(
                f"Dimensions must be positive: height={height}, width={width}, "
                f"num_frames={num_frames} for {self.__class__.__name__}."
            )
        h_mul, w_mul = self.resolution_multiple_of
        if h_mul > 1 or w_mul > 1:
            if height % h_mul != 0 or width % w_mul != 0:
                raise ValueError(
                    f"Resolution ({height}x{width}) must be multiples of "
                    f"({h_mul}x{w_mul}) for {self.__class__.__name__}."
                )

    def validate_parallel_vae_resolution(
        self, height: int, width: int, *, latent: bool = False
    ) -> None:
        """Check the effective VAE spatial extent on every pipeline rank."""
        if not getattr(self, "_parallel_vae_enabled", False):
            return
        parallel = self.pipeline_config.parallel
        ParallelVAEFactory.validate_resolution(
            self.vae,
            height,
            width,
            parallel.parallel_vae_split_dim,
            parallel.parallel_vae_size,
            latent=latent,
        )

    def resolve_warmup_plan(self) -> Tuple[List[Tuple[int, int, int]], int]:
        """Resolve warmup shapes and steps from config or model defaults.

        Shapes are the Cartesian product of resolutions x num_frames.

        Priority:
            1. User-specified: model_config.compilation.resolutions / num_frames
            2. Model defaults: default_warmup_resolutions / default_warmup_num_frames
            3. Empty: skip warmup

        Steps: always from model subclass (default_warmup_steps).

        Returns:
            (shapes, steps) tuple where shapes = list of (h, w, f)
        """
        warmup_cfg = self.pipeline_config.compilation

        if warmup_cfg.resolutions is not None or warmup_cfg.num_frames is not None:
            resolutions = (
                warmup_cfg.resolutions
                if warmup_cfg.resolutions is not None
                else self.default_warmup_resolutions
            )
            num_frames_list = (
                warmup_cfg.num_frames
                if warmup_cfg.num_frames is not None
                else self.default_warmup_num_frames
            )
        else:
            resolutions = self.default_warmup_resolutions
            num_frames_list = self.default_warmup_num_frames

        all_shapes = [(h, w, f) for (h, w), f in itertools.product(resolutions, num_frames_list)]

        valid_shapes = []
        for h, w, f in all_shapes:
            try:
                self.validate_resolution(h, w, f)
                valid_shapes.append((h, w, f))
            except ValueError as e:
                logger.warning(f"Skipping invalid warmup shape ({h}x{w}, {f} frames): {e}")

        return valid_shapes, self.default_warmup_steps

    @property
    def vae_adapter_class(self) -> Type[ParallelVAEFactory] | None:
        """Return the VAE adapter class for the pipeline."""
        return None

    @property
    def extra_param_specs(self) -> Dict[str, ExtraParamSchema]:
        """Model-specific extra parameter specs.

        Subclasses override to declare which ``extra_params`` keys they
        accept and their metadata.  Maps parameter names to
        ``ExtraParamSchema`` instances.
        """
        return {}

    @property
    def ref_slot_specs(self) -> Dict[str, RefSlotSpec]:
        """Reference slots this pipeline accepts.

        Maps a ``VisualGenParams`` reference field name
        (``image_reference`` / ``video_reference`` / ``audio_reference``) to a
        :class:`RefSlotSpec` declaring the accepted roles and per-role counts.
        Empty by default (pipeline takes no reference inputs).
        """
        return {}

    @property
    def default_generation_params(self) -> dict:
        """Model-specific defaults for ``None`` fields in ``VisualGenParams``.

        Keys should match ``VisualGenParams`` field names.  The executor
        merges these into ``request.params`` before calling ``infer()``.
        """
        return {}

    def prepare_request(self, req: "DiffusionRequest") -> None:
        """Prepare model-specific inputs before warmup bookkeeping.

        Subclasses may mutate internal request state and resolve request
        parameters needed by :meth:`request_warmup_cache_key`. The default
        implementation is a no-op.
        """

    def classify_request_failure(self, exc: BaseException) -> Optional[str]:
        """Failure class for the response channel, or ``None`` if unknown.

        A parallel VAE resolution error is a request error on every pipeline.
        Subclasses may classify additional known failures as ``"client"`` or
        ``"capacity"``. Other failures stay unclassified: a ``ValueError``
        alone does not establish whether the request or an internal invariant
        caused it.
        """
        if isinstance(exc, ParallelVAEResolutionError):
            return "client"
        return None

    def infer(self, req: "DiffusionRequest"):
        raise NotImplementedError

    # ------------------------------------------------------------------ sessions
    #
    # A pipeline that can keep its model state alive between calls opts in by
    # overriding the five methods below and returning True from
    # ``supports_sessions``. The executor owns delivery slots, advance indices,
    # stream cursors, ordering and the terminal result; the pipeline owns its
    # caches, decoder history, random state and device events and never sees
    # queues, sockets or consumers. ``open_session``, ``advance`` and
    # ``close_session`` run under ``torch.inference_mode()`` and through
    # ``run_session_call``, so within the boundaries ``infer`` runs in. CUDA
    # graphs are captured during ``open_session`` only: an input that
    # ``advance`` or ``close_session`` is the first to see runs without a graph. A session
    # state that holds NCCL window tensors from one call to the next is a tuple,
    # list, dict or dataclass that reaches them; other objects hide them from the
    # release at the end of each call.

    @property
    def supports_sessions(self) -> bool:
        return False

    def session_capabilities(self, req: "DiffusionRequest") -> SessionCapabilities:
        """Inputs, streams, geometry, length and profile for a session opened with
        ``req``. These determine admission, the slot pool and what the client may
        call. Raises ``ValueError`` when the request cannot be served as a session."""
        raise NotImplementedError(f"{type(self).__name__} does not support sessions")

    def open_session(
        self, req: "DiffusionRequest", initial_slot: Optional["DeliverySlot"]
    ) -> Tuple[object, AdvanceResult]:
        """All expensive and allocating work for a session: prompt encode,
        conditioning, cache open, graph warmup, whole-clip denoise if that is the
        model. Returns the session state, an object of the pipeline's choosing that
        the executor only holds and hands back, and the initial outcome.
        ``initial_slot`` is the executor's reserved slot when the capabilities
        declare an initial result, else ``None``; the outcome's ``written`` holds
        the views put into it and its ``event`` covers this rank's work, state and
        slot alike, so a rank given no slot still returns one. Slot writes follow
        the rule ``advance`` states. If opening fails, release partial allocations
        and raise: the open is refused with that error and the model instance goes
        on serving. The rule for raising with several ranks is the one ``advance``
        states.
        """
        raise NotImplementedError(f"{type(self).__name__} does not support sessions")

    # A submitted value has no type narrower than Any at this boundary: it is
    # whatever this pipeline's own validator accepts (a tensor, an array, a list of
    # rows), and only the pipeline knows which. The executor carries it as object.
    def validate_input(self, state: object, name: str, value: Any) -> None:
        """Schema check on rank 0 before a value is enqueued or broadcast. Raises
        ``ValueError`` for a bad value. Must not change state. The default accepts
        anything the input's ``validator`` accepted."""
        del state, name, value

    def advance(
        self, state: object, inputs: Dict[str, Any], slot: Optional["DeliverySlot"]
    ) -> AdvanceResult:
        """One unit of work. ``inputs`` holds one value per queued input and the
        current value of every live input, each of its input's declared type and
        in host memory. Write each produced stream into
        ``slot[name].view(shape, dtype)`` and return those views in ``written``.
        Return a CUDA event recorded behind this rank's state updates and its
        last write (``None`` when all of it has completed on return) and ``done``;
        ``slot`` is ``None`` on every rank but 0, which still returns the event for
        its state work. Queue the
        slot writes on the CUDA stream that is current when this is called: that
        stream is the one made to wait for the client's reads of the slot's
        previous result. Advances never overlap; a non-final advance must write
        at least one stream.

        Raising ends the session with that error and the model instance goes on
        serving. With several ranks, raise on every rank alike or outside any
        collective with the other ranks: a rank that raises alone while the others
        wait for it inside a collective ends the model instance."""
        raise NotImplementedError(f"{type(self).__name__} does not support sessions")

    def close_session(self, state: object) -> None:
        """Release session state after work and transfers finish. Prompt-derived
        data may stay cached inside the pipeline so reopening with the same prompt
        skips the encode. A failure is logged and the model instance goes on
        serving; the rule for raising with several ranks is the one ``advance``
        states."""
        raise NotImplementedError(f"{type(self).__name__} does not support sessions")

    def _init_transformer(self) -> None:
        raise NotImplementedError

    def forward(self, *args, **kwargs):
        raise NotImplementedError

    def _sleep_loading_context(
        self,
        restore_mode: "SleepRestoreMode",
        *,
        device: torch.device,
        release_host_backup: bool = False,
    ) -> contextlib.AbstractContextManager[None]:
        """Capture persistent allocations for pipelines that explicitly support sleep.

        The loader calls this hook only when sleep is requested, before tensor
        materialization, and exits the context before inference warmup.
        """
        raise ValueError("Pipeline sleep is currently not supported for this model")

    def load_transformer_weights(self, checkpoint_dir: str) -> Dict[str, torch.Tensor]:
        """Load transformer weights from checkpoint.

        Default implementation reads from a ``transformer/`` sub-directory
        using :class:`WeightLoader`.  Override for custom checkpoint formats
        (e.g. LTX-2 single-safetensor with embedded prefix).
        """
        if self.transformer is None:
            raise ValueError("Pipeline has no transformer component")

        transformer_components = self.transformer_components
        logger.info(f"Transformer components: {transformer_components}")

        transformer_path = os.path.join(checkpoint_dir, PipelineComponent.TRANSFORMER)
        if not os.path.exists(transformer_path):
            raise FileNotFoundError(
                f"Transformer path does not exist: {transformer_path}. "
                f"Checkpoint directory must contain a 'transformer' subdirectory."
            )

        weight_loader = WeightLoader(components=transformer_components)
        return weight_loader.load_weights(checkpoint_dir, self.mapping)

    def load_standard_components(
        self,
        checkpoint_dir: str,
        device: torch.device,
        skip_components: Optional[list] = None,
        **kwargs,
    ) -> None:
        raise NotImplementedError

    def load_weights(self, weights: Dict[str, torch.Tensor]) -> None:
        if self.transformer is not None and hasattr(self.transformer, "load_weights"):
            self.transformer.load_weights(weights)

    def post_load_weights(self) -> None:
        for _, model in self.transformer_quant_models("transformer"):
            if model is not None and hasattr(model, "post_load_weights"):
                model.post_load_weights()
        # Model construction occurs under MetaInitMode. Initialize collectives and
        # side streams only after all weights have been materialized on the GPU.
        context = getattr(self, "_ulysses_ce_context", None)
        if context is not None:
            context.prepare()

    def prepare_token_sharded_copy_engines(self) -> None:
        """Check copy-engine eligibility after loading all transformer quantization variants."""
        parallel = getattr(getattr(self, "pipeline_config", None), "parallel", None)
        if not getattr(parallel, "token_sharded_tp", False):
            return
        from .parallel.token_sharded_tp import TokenShardedSequenceSharder

        TokenShardedSequenceSharder.prepare_copy_engines(
            [
                sharder
                for _, model in self.transformer_quant_models()
                if isinstance(
                    sharder := getattr(model, "sharder", None), TokenShardedSequenceSharder
                )
            ]
        )

    def prepare_fused_gemm_allreduce(self, device: torch.device) -> None:
        """Prepare native Linear bindings in the same model order on all ranks."""
        visited: set[int] = set()
        for _, model in self.transformer_quant_models():
            if model is None:
                continue
            for module in model.modules():
                if isinstance(module, Linear) and id(module) not in visited:
                    visited.add(id(module))
                    module.prepare_fused_gemm_allreduce(device)

    def default_offload_stages(self) -> tuple[OffloadPipelineStage, ...]:
        """Return model-specific offload stages requested by shorthand config.

        Each stage is a tuple of component names from ``offload_pipeline_components``.
        Components in the same stage are brought onto the GPU together.
        """
        return ()

    def extra_offload_component_names(self) -> set[str]:
        """Return component names that are valid in configured stages but may be absent.

        These are accepted during stage validation even when missing from
        ``offload_pipeline_components`` (e.g. rank-0-only components that other ranks
        drop later). Defaults to an empty set; models override as needed.
        """
        return set()

    def offload_pipeline_components(self) -> dict[str, nn.Module]:
        """Expose standard component subtrees for offloading.

        This default assumes the common diffusers-style layout: a ``text_encoder``,
        a ``vae``, and one or more transformers each exposing their decoder layers
        as ``.blocks``. Models that deviate from this naming/structure (e.g. Cosmos3,
        whose towers live inside a single ``transformer`` module) must override this
        to expose their own offloadable components.

        NOTE: this attribute-name based detection is convenient but brittle; if we
        extend offloading to more model families it may be worth replacing with an
        explicit per-model declaration instead of relying on these conventions.
        """
        components: dict[str, nn.Module] = {}
        text_encoder = getattr(self, PipelineComponent.TEXT_ENCODER.value, None)
        if text_encoder is not None:
            components[PipelineComponent.TEXT_ENCODER.value] = text_encoder

        vae = getattr(self, PipelineComponent.VAE.value, None)
        if vae is not None:
            components[PipelineComponent.VAE.value] = vae

        for component_name in self.transformer_components:
            transformer = getattr(self, component_name, None)
            blocks = getattr(transformer, "blocks", None) if transformer is not None else None
            if blocks is not None:
                public_name = transformer_component_offload_name(
                    component_name, PipelineComponent.TRANSFORMER.value
                )
                components[public_name] = blocks
        return components

    def initialize_offload_pipeline(self) -> None:
        """Create and initialize the offload pipeline after weights are loaded."""
        self.offloader.initialize()

    def _setup_runtime_lora(self) -> None:
        runtime_lora = getattr(self.pipeline_config, "runtime_lora", None)
        if runtime_lora is None or self._runtime_lora_applications:
            return

        from .runtime_lora import (
            _commit_runtime_lora_plan,
            _log_runtime_lora_application,
            _prepare_runtime_lora,
        )

        transformer_component_names = list(self.transformer_components)
        transformer_components = set(transformer_component_names)
        if not runtime_lora.target_components and len(transformer_component_names) > 1:
            raise ValueError(
                "runtime_lora_config.target_components must be set when a pipeline "
                f"has multiple transformer components: {transformer_component_names}. "
                "A single runtime_lora_config.path cannot be safely applied by default "
                "to every component."
            )
        component_names = runtime_lora.target_components or transformer_component_names
        if len(component_names) != len(set(component_names)):
            raise ValueError(
                f"runtime_lora_config.target_components contains duplicates: {component_names}"
            )
        total_applied = 0
        plans = []
        require_each_component_match = runtime_lora.strict and bool(runtime_lora.target_components)
        for component_name in component_names:
            if component_name not in transformer_components:
                if runtime_lora.strict:
                    raise ValueError(
                        "runtime_lora_config target component "
                        f"'{component_name}' is not in transformer_components "
                        f"{sorted(transformer_components)}"
                    )
                logger.warning(
                    f"Runtime LoRA skipping non-transformer component '{component_name}'"
                )
                continue
            component = getattr(self, component_name, None)
            if component is None:
                if runtime_lora.strict:
                    raise ValueError(
                        f"runtime_lora_config requested missing component '{component_name}'"
                    )
                logger.warning(f"Runtime LoRA skipping missing component '{component_name}'")
                continue
            if not isinstance(component, nn.Module):
                if runtime_lora.strict:
                    raise ValueError(
                        f"runtime_lora_config requested non-module component '{component_name}'"
                    )
                logger.warning(f"Runtime LoRA skipping non-module component '{component_name}'")
                continue

            component_prefixes = [f"{component_name}.", f"model.{component_name}."]
            plan = _prepare_runtime_lora(
                component,
                runtime_lora,
                default_strip_prefixes=component_prefixes,
                raise_on_no_matches=False,
            )
            application = plan.application
            if require_each_component_match and not application.applied_modules:
                raise ValueError(
                    f"No Runtime LoRA modules from {runtime_lora.path!r} matched "
                    f"selected component '{component_name}'."
                )
            plans.append((component_name, plan))
            total_applied += len(application.applied_modules)

        if total_applied == 0 and runtime_lora.strict:
            raise ValueError(
                f"No Runtime LoRA modules from {runtime_lora.path!r} matched "
                f"components {component_names}."
            )

        applications = []
        for component_name, plan in plans:
            application = _commit_runtime_lora_plan(plan)
            applications.append(application)
            _log_runtime_lora_application(application)
            if application.applied_modules:
                logger.info(
                    f"Runtime LoRA fused into {component_name}: {list(application.applied_modules)}"
                )

        self._runtime_lora_applications = applications

    def _apply_teacache_coefficients(self, coefficients: Optional[Dict] = None) -> None:
        """Resolve TeaCache polynomial coefficients into pipeline_config.cache (TeaCacheConfig).

        Precedence:

        1. User-specified TeaCacheConfig.coefficients — any non-None list skips built-in
           variant matching.

        2. Pipeline table — if step 1 does not apply and coefficients is a non-empty dict
           (model-specific tables from the pipeline subclass), match
           pretrained_config._name_or_path against keys and set coefficients (and optional
           default_thresh).

        3. If coefficients are still unresolved after step 2, _setup_cache_acceleration
           raises: TeaCache must not run without resolved coefficients.

        Args:
            coefficients: Optional mapping from variant key to coefficient list or nested
                dict (ret_steps / standard), from the pipeline subclass.
        """
        teacache_cfg = self.pipeline_config.teacache
        if teacache_cfg is None:
            return
        if teacache_cfg.is_explicit_user_override():
            logger.info(
                "TeaCache: Using user-configured coefficients "
                "(skipping built-in checkpoint variant matching)"
            )
            return

        teacache_explicit = teacache_cfg.model_dump(exclude_unset=True)

        if not coefficients:
            if teacache_cfg.coefficients is None:
                raise ValueError(
                    "TeaCache is enabled but no polynomial coefficients were resolved. "
                    "Set teacache.coefficients in VisualGenArgs, or use a pipeline and "
                    "checkpoint whose path matches a built-in coefficient table."
                )
            return

        checkpoint_path = (
            getattr(self.pipeline_config.primary_pretrained_config, "_name_or_path", "") or ""
        )

        for model_size, coeff_data in coefficients.items():
            # Match model size in path (case-insensitive, e.g., "1.3B", "14B", "dev")
            path_l = checkpoint_path.lower()
            key_l = model_size.lower()
            if key_l not in path_l:
                continue

            if isinstance(coeff_data, dict):
                # Select coefficient set based on warmup mode
                mode = "ret_steps" if teacache_cfg.use_ret_steps else "standard"
                if mode not in coeff_data:
                    logger.warning(
                        "TeaCache: matched variant %r but table has no %r entry "
                        "(available keys: %s). Trying other variants.",
                        model_size,
                        mode,
                        list(coeff_data.keys()),
                    )
                    continue
                teacache_cfg.coefficients = coeff_data[mode]
                logger.info(f"TeaCache: Using {model_size} coefficients ({mode} mode)")
                # Apply model-specific default threshold if user didn't explicitly set one
                default_thresh = coeff_data.get("default_thresh")
                if default_thresh is not None and "teacache_thresh" not in teacache_explicit:
                    teacache_cfg.teacache_thresh = default_thresh
                    logger.info(f"TeaCache: Using {model_size} default threshold {default_thresh}")
                break
            else:
                # Single coefficient list (no mode distinction)
                teacache_cfg.coefficients = coeff_data
                logger.info(f"TeaCache: Using {model_size} coefficients")
                break
        else:
            raise ValueError(
                f"TeaCache: No coefficients found for checkpoint '{checkpoint_path}'. "
                f"Available variants: {list(coefficients.keys())}. "
                f"Set teacache.coefficients explicitly in VisualGenArgs to use TeaCache anyway, "
                f"or use a checkpoint path that contains one of the variant keys."
            )

    def _setup_cache_acceleration(self) -> None:
        """Enable TeaCache, Cache-DiT or SeaCache from model_config.cache_backend."""

        if getattr(self, "cache_accelerator", None) is not None:
            self.cache_accelerator.unwrap()
            self.cache_accelerator = None

        cfg = self.pipeline_config

        if cfg.cache_backend == "cache_dit":
            blockwise = self._uses_blockwise_cuda_graphs()
            whole_forward = (
                cfg.cuda_graph.enable and not blockwise and bool(self._cuda_graph_runners)
            )
            cache = cfg.cache_dit
            assert cache is not None
            if blockwise and not self._cuda_graph_runners:
                self._setup_blockwise_cuda_graphs()
            acc = CacheDiTAccelerator(self, cache)
            acc.wrap()
            self.cache_accelerator = acc
            if whole_forward:
                logger.warning(
                    f"{type(self).__name__} has no per-block CUDA graphs: with Cache-DiT, its "
                    "whole-forward CUDA graph freezes the capture-time cache decision. "
                    "Graph capture can fail when max_warmup_steps <= 2. "
                    "Disable cuda_graph_config.enable to use Cache-DiT with this pipeline."
                )
            return

        if cfg.cache_backend == "seacache":
            acc = SeaCacheAccelerator(self, cfg.seacache)
            acc.wrap()
            self.cache_accelerator = acc
            return

        use_teacache = cfg.cache_backend == "teacache"
        if not use_teacache:
            return

        acc = TeaCacheAccelerator(self, cfg.teacache)
        acc.wrap()
        self.cache_accelerator = acc

    def setup_parallel_vae(self):
        """Enable parallel-VAE decode mode and wrap the VAE on participating ranks.

        ``self._parallel_vae_enabled`` is a *global* mode flag: it is computed
        from inputs that are identical on every rank (config + mapping +
        deterministic capability check), so every rank agrees on whether
        parallel-VAE decode ownership applies. The actual ``ParallelVAEFactory``
        wrap is a local side effect that only runs on ranks in ``vae_ranks``.
        """
        parallel_cfg = self.pipeline_config.parallel
        vgm = self.pipeline_config.visual_gen_mapping

        # Global preconditions — evaluate identically on every rank.
        self._parallel_vae_enabled = (
            parallel_cfg.parallel_vae_size > 1
            and dist.is_initialized()
            and dist.get_world_size() > 1
            and self.vae is not None
            and vgm is not None
            and ParallelVAEFactory.supports(type(self.vae))
        )
        if not self._parallel_vae_enabled:
            # Quick check to see if it wasn't enabled due to missing support.
            if (
                parallel_cfg.parallel_vae_size > 1
                and self.vae is not None
                and not ParallelVAEFactory.supports(type(self.vae))
            ):
                logger.warning(
                    f"Parallel VAE not supported for {self.__class__.__name__} "
                    f"(VAE type: {type(self.vae).__name__}). "
                    "Add an entry to ParallelVAEFactory._LAZY_REGISTRY to enable "
                    "parallel VAE for this VAE type."
                )
            return

        # Local side effect: only ranks in the VAE group wrap the VAE module.
        if self.rank not in vgm.vae_ranks or vgm.vae_group is None:
            return

        self.vae = ParallelVAEFactory.from_vae(
            self.vae,
            split_dim=parallel_cfg.parallel_vae_split_dim,
            pg=vgm.vae_group,
            adj_groups=vgm.vae_adj_groups,
        )
        logger.info(
            f"Parallel VAE enabled: {type(self.vae).__name__}, "
            f"split_dim={parallel_cfg.parallel_vae_split_dim}, "
            f"world_size={dist.get_world_size(vgm.vae_group)}"
        )

    def _torch_compile_options(self) -> dict[str, str | int | bool] | None:
        """Optional TorchInductor options passed to ``torch.compile``."""
        return None

    def torch_compile(self) -> None:
        """Apply torch.compile to pipeline components based on TorchCompileConfig.

        For transformer models, compiles each block in the ModuleList individually.
        This enables future block-wise offloading and keeps compilation efficient
        (all blocks share the same structure, so compile cost is paid once).

        For non-transformer components, compiles the entire module.
        """
        self._remove_nccl_window_tensor_scope_hooks()
        tc_config = self.pipeline_config.torch_compile

        # Using default as max-autotune mode takes more initialization time and
        # does not improve performance a lot.
        compile_mode = "default"
        compile_options = self._torch_compile_options()
        compile_kwargs: dict[str, Any] = {
            "dynamic": None,
            "fullgraph": tc_config.enable_fullgraph,
        }
        if compile_options:
            compile_kwargs["options"] = compile_options
            compile_desc = f"options={compile_options}"
        else:
            compile_kwargs["mode"] = compile_mode
            compile_desc = f"mode={compile_mode}"

        # Compiling transformer blocks provides max performance value.
        for name, model in self.transformer_quant_models():
            if model is None:
                logger.warning(f"torch.compile: component '{name}' not found, skipping")
                continue
            blocks_attr = self._find_transformer_blocks(model)
            if blocks_attr:
                for block_name in blocks_attr:
                    blocks = getattr(model, block_name)
                    logger.info(
                        f"torch.compile: {name}.{block_name} ({len(blocks)} blocks, {compile_desc})"
                    )
                    compiled_blocks = []
                    for block in blocks:
                        compiled_blocks.append(torch.compile(block, **compile_kwargs))
                    setattr(model, block_name, nn.ModuleList(compiled_blocks))
            else:
                logger.info(f"torch.compile: {name} (whole module, {compile_desc})")
                compiled = torch.compile(model, **compile_kwargs)
                self.set_submodule(name, compiled)
        self._publish_denoise_step(None)
        # Hooks stay outside the lazy-compiled blocks, so their opaque operations
        # execute on every invocation rather than only while Dynamo traces.
        self._install_nccl_window_tensor_scope_hooks()

    @staticmethod
    def _find_transformer_blocks(model: nn.Module) -> list:
        """Find ModuleList children that look like transformer blocks.

        Returns list of attribute names containing nn.ModuleList with >1 elements.
        """
        block_names = []
        for name, child in model.named_children():
            if isinstance(child, nn.ModuleList) and len(child) > 1:
                block_names.append(name)
        return block_names

    def _uses_nccl_window_tensors(self) -> bool:
        strategy = getattr(self.pipeline_config, "allreduce_strategy", None)
        mapping = getattr(self, "mapping", None)
        tp_size = getattr(mapping, "tp_size", 1)
        return (
            os.environ.get("TLLM_NCCL_SYMMETRIC_ZERO_COPY", "1") == "1"
            and isinstance(tp_size, int)
            and tp_size > 1
            and strategy
            in (
                AllReduceStrategy.NCCL,
                AllReduceStrategy.NCCL_SYMMETRIC,
                AllReduceStrategy.AUTO,
            )
        )

    def _nccl_window_tensor_scope_anchor(self) -> Optional[torch.Tensor]:
        if not self._uses_nccl_window_tensors():
            return None
        if self._nccl_window_tensor_scope_device_anchor is None:
            self._nccl_window_tensor_scope_device_anchor = torch.empty(0, device=self.device)
        return self._nccl_window_tensor_scope_device_anchor

    def _remove_nccl_window_tensor_scope_hooks(self) -> None:
        handles = getattr(self, "_nccl_window_tensor_scope_hooks", [])
        for handle in handles:
            handle.remove()
        handles.clear()

    def _install_nccl_window_tensor_scope_hooks(self) -> None:
        self._remove_nccl_window_tensor_scope_hooks()
        if not self._uses_nccl_window_tensors():
            return
        blocks = []
        for name, model in self.transformer_quant_models():
            if model is None:
                continue
            for block_name in self._find_transformer_blocks(model):
                blocks.extend(getattr(model, block_name))
        self._nccl_window_tensor_scope_hooks = install_module_nccl_window_tensor_scopes(blocks)

    def warmup(self) -> None:
        """Run warmup inference to trigger torch.compile and CUDA initialization.

        Resolves warmup shapes from user config or model defaults, then runs a
        short denoising loop with dummy inputs for each shape, triggering
        torch.compile, CUDA graph capture (if enabled), and autotuner tuning.

        With autotuning enabled, a single rank tunes and captures in one pass.
        On multiple ranks, tactics are tuned with capture off, merged across
        ranks at ``autotune()`` exit, then recaptured — so every rank bakes the
        same tactic into its graphs.

        Called automatically by PipelineLoader after model loading and torch.compile.
        OOM is not caught — if a warmup shape OOMs, the server fails fast at startup.
        """
        shapes, steps = self.resolve_warmup_plan()
        if not shapes:
            logger.info("Warmup disabled (no warmup shapes)")
            return

        context = getattr(self, "_ulysses_ce_context", None)
        needs_ce_eager_pass = (
            context is not None
            and context.needs_eager_warmup
            and self.pipeline_config.cuda_graph.enable
        )

        shape_list = ", ".join(f"{h}x{w}x{f}" for h, w, f in shapes)
        logger.info(
            f"Running warmup for {self.__class__.__name__}: "
            f"{len(shapes)} shape(s) [{shape_list}], {steps} steps..."
        )
        warmup_start = time.time()

        # Autotuner tuning knobs: cache path from env, plus (multi-rank only) a
        # world-group communicator that drives the post-tune cross-rank merge.
        enable_autotune = self.pipeline_config.torch_compile.enable_autotune
        cache_path = None
        post_tune_merge_dist = None
        if enable_autotune:
            cache_path = os.environ.get("TLLM_AUTOTUNER_CACHE_PATH")
            if dist.is_initialized() and dist.get_world_size() > 1:
                amap = self.pipeline_config.visual_gen_mapping.to_autotuner_mapping()
                post_tune_merge_dist = _VisualGenAutotuneDist(amap)

        self._is_warmup = True
        try:
            if post_tune_merge_dist is None and (
                needs_ce_eager_pass or self._needs_eager_warmup_pass()
            ):
                # Every shape eagerly before any capture (the multi-rank autotune branch
                # below already runs such a pass).
                with self.disallow_cuda_graph_capture():
                    self._run_warmup_pass(shapes, steps)
            if not enable_autotune:
                self._run_warmup_pass(shapes, steps)
            elif post_tune_merge_dist is None:
                # Single rank: nothing to merge; tune and capture in one pass.
                with autotune(cache_path=cache_path, skip_dynamic_tuning_buckets=True):
                    self._run_warmup_pass(shapes, steps)
            else:
                # Multi rank: tune with capture off, merge tactics across ranks
                # at autotune() exit, then recapture from the merged tactics
                # (only needed when CUDA graphs are enabled).
                with (
                    self.disallow_cuda_graph_capture(),
                    autotune(
                        cache_path=cache_path,
                        skip_dynamic_tuning_buckets=True,
                        post_tune_merge_dist=post_tune_merge_dist,
                    ),
                ):
                    self._run_warmup_pass(shapes, steps)
                if self.pipeline_config.cuda_graph.enable:
                    self._run_warmup_pass(shapes, steps)
        finally:
            self._is_warmup = False

        self._warmed_up_shapes = set(
            self.warmup_cache_key(h, w, num_frames=f) for h, w, f in shapes
        )
        self._stop_block_graph_capture()
        elapsed = time.time() - warmup_start
        logger.info(f"Warmup completed in {elapsed:.2f}s")

    def _needs_eager_warmup_pass(self) -> bool:
        """Whether every warm-up shape must run eagerly before any CUDA graph is captured.

        A token-sharded TP with the copy-engine gather or reduce-scatter sizes its grow-only
        symmetric pools from the forwards, and a pool that grows after a capture would leave
        that graph with stale buffers (``TokenShardedSequenceSharder.needs_eager_warmup``).
        """
        cuda_graph = getattr(getattr(self, "pipeline_config", None), "cuda_graph", None)
        if not getattr(cuda_graph, "enable", False):
            return False
        if not getattr(self, "transformer_components", ()):
            return False
        return any(
            getattr(getattr(model, "sharder", None), "needs_eager_warmup", False)
            for _, model in self.transformer_quant_models()
        )

    def _run_warmup_pass(self, shapes, steps) -> None:
        """Run one warmup pass over all shapes (denoise loop with dummy inputs)."""
        schedules = getattr(self, "_transformer_quant_schedules", {})
        keys = {(False, False)} | {
            key for schedule in schedules.values() for key in schedule.warmup_keys
        }
        try:
            with cuda_graph_warmup_scope():
                for key in sorted(keys):
                    self._forced_quant_ignore_key = key
                    self._run_fixed_warmup_pass(shapes, steps)
        finally:
            self._forced_quant_ignore_key = None
            self._publish_denoise_step(None)

    def _run_fixed_warmup_pass(self, shapes, steps) -> None:
        for height, width, num_frames in shapes:
            anchor = self._nccl_window_tensor_scope_anchor()
            if anchor is None:
                self._run_warmup(height, width, num_frames, steps)
            else:
                with discard_nccl_window_tensor_outputs(anchor):
                    self._run_warmup(height, width, num_frames, steps)
            torch.cuda.synchronize()

    def _run_warmup(self, height: int, width: int, num_frames: int, steps: int) -> None:
        """Run warmup for a single shape. Subclasses must override.

        Args:
            height: Video/image height in pixels
            width: Video/image width in pixels
            num_frames: Number of frames (1 for image models)
            steps: Number of denoising steps
        """
        logger.warning(
            f"{self.__class__.__name__} does not implement _run_warmup(); "
            "skipping warmup for this shape."
        )

    def decodes_latents(self) -> bool:
        """Whether this rank decodes in ``decode_latents``: a rank in ``vgm.vae_ranks``
        when parallel-VAE mode is on, rank 0 otherwise."""
        if not self._parallel_vae_enabled:
            return self.rank == 0
        vgm = self.pipeline_config.visual_gen_mapping
        return vgm is not None and self.rank in vgm.vae_ranks

    def decode_latents(
        self,
        latents: torch.Tensor,
        decode_fn: Callable[[torch.Tensor], Any],
        extra_latents: Optional[Dict[str, Tuple[torch.Tensor, Callable]]] = None,
    ):
        """Execute VAE decoding.

        Decode ownership is decided from the global ``_parallel_vae_enabled``
        flag set by ``setup_parallel_vae``:

        - parallel-VAE mode on: ranks in ``vgm.vae_ranks`` decode collectively.
        - parallel-VAE mode off: only rank 0 decodes.

        Non-decoding ranks return ``None`` placeholders.

        Args:
            latents: Primary latents to decode (e.g., video).
            decode_fn: Decoder function for primary latents.
            extra_latents: Optional dict of additional latents to decode.
                Format: ``{name: (latents_tensor, decode_fn)}``.
                Example: ``{"audio": (audio_latents, audio_decode_fn)}``.

        Returns:
            Single result if no ``extra_latents``, else a tuple of results.
            Non-decoding ranks return ``None`` (or a tuple of ``None``).
        """
        if self.decodes_latents():
            primary_result = decode_fn(latents)
            if extra_latents:
                extra_results = [efn(elat) for _, (elat, efn) in extra_latents.items()]
                return (primary_result,) + tuple(extra_results)
            return primary_result

        n_results = 1 + (len(extra_latents) if extra_latents else 0)
        return (None,) * n_results if n_results > 1 else None

    @staticmethod
    def _rescale_noise_cfg(noise_cfg, noise_pred_text, guidance_rescale=0.0):
        """Rescale noise to fix overexposure (https://huggingface.co/papers/2305.08891)."""
        std_text = noise_pred_text.std(dim=list(range(1, noise_pred_text.ndim)), keepdim=True)
        std_cfg = noise_cfg.std(dim=list(range(1, noise_cfg.ndim)), keepdim=True)
        noise_pred_rescaled = noise_cfg * (std_text / std_cfg)
        return guidance_rescale * noise_pred_rescaled + (1 - guidance_rescale) * noise_cfg

    @staticmethod
    def _resolve_step_guidance_scale(
        t: torch.Tensor,
        guidance_scale: float,
        guidance_interval: Optional[Tuple[float, float]] = None,
        guidance_scale_2: Optional[float] = None,
        boundary_timestep: Optional[float] = None,
    ) -> float:
        """Per-step CFG scale, including two-stage and guidance-interval gating."""
        current = guidance_scale
        two_stage = guidance_scale_2 is not None and boundary_timestep is not None
        if not two_stage and guidance_interval is None:
            # Nothing gates on t: skip .item(), a host sync on every denoise step.
            return current
        t_scalar = t.item() if t.dim() == 0 else t[0].item()
        if two_stage:
            if t_scalar < boundary_timestep:
                current = guidance_scale_2
        if guidance_interval is not None:
            interval_lo, interval_hi = guidance_interval
            if not (interval_lo <= t_scalar <= interval_hi):
                current = 1.0
        return current

    def _setup_cfg_config(
        self, guidance_scale, prompt_embeds, neg_prompt_embeds, extra_cfg_tensors=None
    ):
        """Setup CFG parallel configuration.

        Args:
            guidance_scale: CFG guidance scale
            prompt_embeds: Positive prompt embeddings
            neg_prompt_embeds: Negative prompt embeddings (None if already concatenated)
            extra_cfg_tensors: Optional dict of additional tensors to split for CFG parallel.
                              Format: {name: (positive_tensor, negative_tensor)}
                              Example: {"audio_embeds": (pos_audio, neg_audio),
                                       "attention_mask": (pos_mask, neg_mask)}

        Returns:
            Dict with CFG configuration including split tensors
        """
        vgm = self.pipeline_config.visual_gen_mapping
        cfg_size = vgm.cfg_size if vgm else 1
        ulysses_size = vgm.ulysses_size if vgm else 1
        attn2d_row_size = vgm.attn2d_row_size if vgm else 1
        attn2d_col_size = vgm.attn2d_col_size if vgm else 1
        seq_parallel_size = vgm.seq_size if vgm is not None else 1

        is_conditional = vgm.is_cfg_conditional if vgm else True
        is_split_embeds = neg_prompt_embeds is not None
        do_cfg_parallel = cfg_size >= 2 and guidance_scale > 1.0

        local_extras = {}

        if do_cfg_parallel:
            if self.rank == 0:
                if attn2d_row_size * attn2d_col_size > 1:
                    logger.info(
                        f"CFG Parallel: cfg_size={cfg_size}, "
                        f"attn2d_row_size={attn2d_row_size}, attn2d_col_size={attn2d_col_size}, "
                        f"ulysses_size={ulysses_size}"
                    )

            # Split main embeddings
            if is_split_embeds:
                pos_embeds, neg_embeds = prompt_embeds, neg_prompt_embeds
            else:
                neg_embeds, pos_embeds = prompt_embeds.chunk(2)

            local_embeds = pos_embeds if is_conditional else neg_embeds

            # Split extra tensors if provided
            if extra_cfg_tensors:
                for name, (pos_tensor, neg_tensor) in extra_cfg_tensors.items():
                    if pos_tensor is not None and neg_tensor is not None:
                        local_extras[name] = pos_tensor if is_conditional else neg_tensor
                    elif pos_tensor is not None:
                        local_extras[name] = pos_tensor
        else:
            local_embeds = None
            if is_split_embeds and guidance_scale > 1.0:
                prompt_embeds = torch.cat([neg_prompt_embeds, prompt_embeds])

            # For standard CFG, concatenate extra tensors
            if extra_cfg_tensors:
                for name, (pos_tensor, neg_tensor) in extra_cfg_tensors.items():
                    if pos_tensor is not None and neg_tensor is not None and guidance_scale > 1.0:
                        local_extras[name] = torch.cat([neg_tensor, pos_tensor], dim=0)
                    elif pos_tensor is not None:
                        local_extras[name] = pos_tensor

        return {
            "enabled": do_cfg_parallel,
            "seq_parallel_size": seq_parallel_size,
            "local_embeds": local_embeds,
            "prompt_embeds": prompt_embeds,
            "local_extras": local_extras,
        }

    def _denoise_step_cfg_parallel(
        self,
        latents,
        extra_stream_latents,
        step_index,
        timestep,
        local_embeds,
        forward_fn,
        guidance_scale,
        guidance_rescale,
        seq_parallel_size,
        local_extras,
    ):
        """Execute single denoising step with CFG parallel."""
        vgm = self.pipeline_config.visual_gen_mapping
        cfg_pg = vgm.cfg_group if vgm else None
        cfg_size = vgm.cfg_size if vgm else 1

        t_start = time.time()
        result = forward_fn(
            latents,
            extra_stream_latents,
            step_index,
            timestep,
            local_embeds,
            local_extras,
        )

        # Handle return format: (primary_noise, extra_noises_dict) or just primary_noise
        if isinstance(result, tuple) and len(result) == 2 and isinstance(result[1], dict):
            noise_pred_local, extra_noise_locals = result
        else:
            noise_pred_local = result
            extra_noise_locals = {}

        t_transformer = time.time() - t_start

        c_start = time.time()

        # All-gather primary noise over the CFG group.
        # Each entry in gather_list corresponds to one CFG rank
        # (index 0 = conditional, index 1 = unconditional).
        noise_pred_local = noise_pred_local.contiguous()
        gather_list = [torch.empty_like(noise_pred_local) for _ in range(cfg_size)]
        dist.all_gather(gather_list, noise_pred_local, group=cfg_pg)
        noise_cond = gather_list[0]
        noise_uncond = gather_list[1]
        noise_pred = noise_uncond + guidance_scale * (noise_cond - noise_uncond)

        # All-gather extra stream noises
        extra_noise_preds = {}
        for name, noise_local in extra_noise_locals.items():
            noise_local = noise_local.contiguous()
            gather_list_extra = [torch.empty_like(noise_local) for _ in range(cfg_size)]
            dist.all_gather(gather_list_extra, noise_local, group=cfg_pg)
            noise_cond_extra = gather_list_extra[0]
            noise_uncond_extra = gather_list_extra[1]
            extra_noise_preds[name] = noise_uncond_extra + guidance_scale * (
                noise_cond_extra - noise_uncond_extra
            )

            if guidance_rescale > 0.0:
                extra_noise_preds[name] = self._rescale_noise_cfg(
                    extra_noise_preds[name], noise_cond_extra, guidance_rescale
                )

        if guidance_rescale > 0.0:
            noise_pred = self._rescale_noise_cfg(noise_pred, noise_cond, guidance_rescale)

        t_cfg = time.time() - c_start
        return noise_pred, extra_noise_preds, t_transformer, t_cfg

    def _denoise_step_standard(
        self,
        latents,
        extra_stream_latents,
        step_index,
        timestep,
        prompt_embeds,
        forward_fn,
        guidance_scale,
        guidance_rescale,
        local_extras,
        do_cfg: bool = False,
    ):
        """Execute single denoising step without CFG parallel."""
        if do_cfg:
            latent_input = torch.cat([latents] * 2)
            # Duplicate extra stream latents for CFG
            extra_stream_input = {
                name: torch.cat([stream_latents] * 2)
                for name, stream_latents in extra_stream_latents.items()
            }
        else:
            latent_input = latents
            extra_stream_input = extra_stream_latents

        timestep_expanded = timestep.expand(latent_input.shape[0])

        t_start = time.time()
        result = forward_fn(
            latent_input,
            extra_stream_input,
            step_index,
            timestep_expanded,
            prompt_embeds,
            local_extras,
        )

        # Handle return format: (primary_noise, extra_noises_dict) or just primary_noise
        if isinstance(result, tuple) and len(result) == 2 and isinstance(result[1], dict):
            noise_pred, extra_noise_preds = result
        else:
            noise_pred = result
            extra_noise_preds = {}

        t_transformer = time.time() - t_start

        c_start = time.time()
        if do_cfg:
            noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
            noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_text - noise_pred_uncond)

            # Apply CFG to extra streams
            for name, noise_extra in extra_noise_preds.items():
                noise_uncond_extra, noise_text_extra = noise_extra.chunk(2)
                extra_noise_preds[name] = noise_uncond_extra + guidance_scale * (
                    noise_text_extra - noise_uncond_extra
                )

                if guidance_rescale > 0.0:
                    extra_noise_preds[name] = self._rescale_noise_cfg(
                        extra_noise_preds[name], noise_text_extra, guidance_rescale
                    )

            if guidance_rescale > 0.0:
                noise_pred = self._rescale_noise_cfg(noise_pred, noise_pred_text, guidance_rescale)

            t_cfg = time.time() - c_start
        else:
            t_cfg = 0.0

        return noise_pred, extra_noise_preds, t_transformer, t_cfg

    @nvtx_range("_scheduler_step", color="blue")
    def _scheduler_step(
        self,
        latents,
        extra_stream_latents,
        noise_pred,
        extra_noise_preds,
        timestep,
        scheduler,
        extra_stream_schedulers,
        scheduler_step_kwargs=None,
        extra_stream_timesteps=None,
    ):
        """Execute scheduler step for all streams."""
        step_kwargs = scheduler_step_kwargs or {}
        t_start = time.time()
        latents = scheduler.step(noise_pred, timestep, latents, return_dict=False, **step_kwargs)[0]

        # Step schedulers for extra streams
        for name, noise_extra in extra_noise_preds.items():
            if name in extra_stream_schedulers:
                extra_stream_latents[name] = extra_stream_schedulers[name].step(
                    noise_extra,
                    (extra_stream_timesteps or {}).get(name, timestep),
                    extra_stream_latents[name],
                    return_dict=False,
                    **step_kwargs,
                )[0]

        t_sched = time.time() - t_start
        return latents, extra_stream_latents, t_sched

    @nvtx_range("denoise_loop", color="blue")
    def denoise(
        self,
        latents: torch.Tensor,
        scheduler: Any,
        prompt_embeds: torch.Tensor,
        guidance_scale: float,
        forward_fn: Callable,
        timesteps: Optional[torch.Tensor] = None,
        neg_prompt_embeds: Optional[torch.Tensor] = None,
        guidance_rescale: float = 0.0,
        extra_cfg_tensors: Optional[Dict[str, Tuple[torch.Tensor, Optional[torch.Tensor]]]] = None,
        extra_streams: Optional[Dict[str, Tuple[torch.Tensor, Any]]] = None,
        guidance_scale_2: Optional[float] = None,
        boundary_timestep: Optional[float] = None,
        guidance_interval: Optional[Tuple[float, float]] = None,
        post_step_fn: Optional[Callable] = None,
        scheduler_step_kwargs: Optional[Dict[str, Any]] = None,
        extra_stream_timesteps: dict[str, torch.Tensor] | None = None,
    ):
        """Execute denoising loop with optional CFG parallel and step-caching support.

        Args:
            latents: Initial noise latents (primary stream, e.g., video)
            scheduler: Diffusion scheduler for primary stream
            prompt_embeds: Text embeddings (positive)
            guidance_scale: CFG strength (1.0 = no guidance)
            forward_fn: Transformer forward function
                       Signature: forward_fn(latents, extra_stream_latents, step_index,
                                            timestep, encoder_hidden_states,
                                            extra_tensors_dict)
                       step_index is the ordinal denoising-loop index, distinct
                       from the scheduler timestep value.
                       Returns: (primary_noise, extra_stream_noises_dict) or just primary_noise
            timesteps: Optional custom timesteps (defaults to scheduler.timesteps)
            neg_prompt_embeds: Optional negative text embeddings for CFG
            guidance_rescale: CFG rescale factor to prevent overexposure
            extra_cfg_tensors: Optional dict of additional tensors to split for CFG parallel
                              Format: {name: (positive_tensor, negative_tensor)}
                              Example: {"audio_embeds": (pos_audio, neg_audio)}
            extra_streams: Optional dict of additional streams to denoise in parallel
                          Format: {name: (stream_latents, stream_scheduler)}
                          Example: {"audio": (audio_latents, audio_scheduler)}
            guidance_scale_2: Optional guidance scale for two-stage denoising.
                             When provided with boundary_timestep, switches from guidance_scale
                             to guidance_scale_2 when timestep < boundary_timestep.
            boundary_timestep: Optional timestep boundary for two-stage denoising.
                              Switches guidance scale when crossing this threshold.
            guidance_interval: Optional ``(lo, hi)`` scheduler-timestep range in which CFG
                              is active. Outside the interval the effective scale is 1.0
                              (conditional prediction only); both branches still run.
            post_step_fn: Optional callable applied after each scheduler step.
                         It is invoked as ``post_step_fn(latents,
                         extra_stream_latents) -> (latents, extra_stream_latents)``,
                         where ``extra_stream_latents`` is the dict of parallel streams
                         from ``extra_streams`` (e.g. ``{"action": ...}``).
                         Use for constraints that must hold throughout denoising.
            scheduler_step_kwargs: Extra keyword arguments forwarded to every
                         scheduler's ``step()`` call.
            extra_stream_timesteps: Optional native timestep schedules keyed by extra
                         stream name. Each must match the primary schedule length.
                         Omitted streams use the primary timestep, as before.

        Returns:
            Single latents if no extra_streams
            Tuple (primary_latents, extra_streams_dict) if extra_streams provided
        """
        if timesteps is None:
            timesteps = scheduler.timesteps

        total_steps = len(timesteps)
        has_extra_streams = extra_streams is not None and len(extra_streams) > 0
        for name, stream_timesteps in (extra_stream_timesteps or {}).items():
            if name not in (extra_streams or {}):
                raise ValueError(f"Timestep schedule provided for unknown stream: {name}")
            if stream_timesteps.ndim != 1 or len(stream_timesteps) != total_steps:
                raise ValueError(f"Timestep schedule for {name} must have {total_steps} entries.")

        # Reset cache acceleration state for new generation (TeaCache / Cache-DiT / SeaCache)
        if getattr(self, "cache_accelerator", None) and self.cache_accelerator.is_enabled():
            self.cache_accelerator.refresh(total_steps)

        if self.rank == 0:
            if has_extra_streams:
                stream_names = ", ".join(["primary"] + list(extra_streams.keys()))
                logger.info(
                    f"Denoising [{stream_names}]: {total_steps} steps, guidance={guidance_scale}"
                )
            else:
                logger.info(f"Denoising: {total_steps} steps, guidance={guidance_scale}")

        cfg_config = self._setup_cfg_config(
            guidance_scale, prompt_embeds, neg_prompt_embeds, extra_cfg_tensors
        )
        do_cfg = guidance_scale > 1.0
        do_cfg_parallel = cfg_config["enabled"]
        prompt_embeds = cfg_config["prompt_embeds"]
        local_extras = cfg_config["local_extras"]

        # Extract extra stream latents and schedulers
        extra_stream_latents = {}
        extra_stream_schedulers = {}
        if extra_streams:
            for name, (stream_latents, stream_scheduler) in extra_streams.items():
                extra_stream_latents[name] = stream_latents
                extra_stream_schedulers[name] = stream_scheduler

        start_time = time.time()

        for i, t in self._profile_denoise_steps(timesteps):
            step_start = time.time()

            current_guidance_scale = self._resolve_step_guidance_scale(
                t,
                guidance_scale,
                guidance_interval,
                guidance_scale_2,
                boundary_timestep,
            )

            # Denoise
            with nvtx_range(f"denoise_step {i}"):
                if do_cfg_parallel:
                    timestep = t.expand(latents.shape[0])
                    (
                        noise_pred,
                        extra_noise_preds,
                        t_trans,
                        t_cfg,
                    ) = self._denoise_step_cfg_parallel(
                        latents,
                        extra_stream_latents,
                        i,
                        timestep,
                        cfg_config["local_embeds"],
                        forward_fn,
                        current_guidance_scale,
                        guidance_rescale,
                        cfg_config["seq_parallel_size"],
                        local_extras,
                    )
                else:
                    (
                        noise_pred,
                        extra_noise_preds,
                        t_trans,
                        t_cfg,
                    ) = self._denoise_step_standard(
                        latents,
                        extra_stream_latents,
                        i,
                        t,
                        prompt_embeds,
                        forward_fn,
                        current_guidance_scale,
                        guidance_rescale,
                        local_extras,
                        do_cfg=do_cfg,
                    )

            # Scheduler step for all streams
            latents, extra_stream_latents, t_sched = self._scheduler_step(
                latents,
                extra_stream_latents,
                noise_pred,
                extra_noise_preds,
                t,
                scheduler,
                extra_stream_schedulers,
                scheduler_step_kwargs=scheduler_step_kwargs,
                extra_stream_timesteps={
                    name: schedule[i] for name, schedule in (extra_stream_timesteps or {}).items()
                },
            )

            if post_step_fn is not None:
                latents, extra_stream_latents = post_step_fn(latents, extra_stream_latents)

            # Logging
            if self.rank == 0:
                step_time = time.time() - step_start
                avg_time = (time.time() - start_time) / (i + 1)
                eta = avg_time * (total_steps - i - 1)
                logger.info(
                    f"Step {i + 1}/{total_steps} | {step_time:.2f}s "
                    f"(trans={t_trans:.2f}s cfg={t_cfg:.3f}s sched={t_sched:.3f}s) | "
                    f"Avg={avg_time:.2f}s/step ETA={eta:.1f}s"
                )

        if self.rank == 0:
            total_time = time.time() - start_time
            logger.info("=" * 80)
            logger.info(f"Denoising done: {total_time:.2f}s ({total_time / total_steps:.2f}s/step)")

            # Single logging site for TeaCache, Cache-DiT and SeaCache.
            if getattr(self, "cache_accelerator", None) and self.cache_accelerator.is_enabled():
                stats = self.cache_accelerator.get_stats()
                if stats:
                    if self.pipeline_config.cache_backend == "cache_dit":
                        logger.info(f"Cache-DiT stats: {stats}")
                    elif self.pipeline_config.cache_backend == "teacache":
                        first_val = next(iter(stats.values()), None)
                        if isinstance(first_val, dict):
                            for key, s in stats.items():
                                if "hit_rate" in s:
                                    logger.info(
                                        f"TeaCache {key}: {s['hit_rate']:.1%} hit rate "
                                        f"({s['cached']}/{s['total']} steps)"
                                    )
                        elif "hit_rate" in stats:
                            logger.info(
                                f"TeaCache: {stats['hit_rate']:.1%} hit rate "
                                f"({stats['cached']}/{stats['total']} steps)"
                            )
                    elif self.pipeline_config.cache_backend == "seacache":
                        logger.info(
                            f"SeaCache: {stats['hit_rate']:.1%} hit rate "
                            f"({stats['cached']}/{stats['total']} steps, "
                            f"cached steps {stats['cached_step_indices']})"
                        )
                    else:
                        logger.info("Cache acceleration stats: %s", stats)

        return (latents, extra_stream_latents) if has_extra_streams else latents

    def _iter_attention_metadata_states(self) -> Iterator[Dict[str, Any]]:
        """Yield distinct component attention_metadata_state dicts owned by this pipeline."""
        seen: Set[int] = set()
        candidates: List[Any] = []
        pipeline_config = getattr(self, "pipeline_config", None)
        model_configs = getattr(pipeline_config, "model_configs", None)
        if isinstance(model_configs, dict):
            for cfg in model_configs.values():
                candidates.append(getattr(cfg, "attention_metadata_state", None))
        if hasattr(self, "transformer") or getattr(self, "_transformer_quant_dispatchers", None):
            for _, model in self.transformer_quant_models():
                candidates.append(
                    getattr(getattr(model, "model_config", None), "attention_metadata_state", None)
                )
        for state in candidates:
            if not isinstance(state, dict) or id(state) in seen:
                continue
            seen.add(id(state))
            yield state

    def _clear_attention_metadata_caches(self) -> None:
        """Clear TRTLLM and FlashInfer plan/metadata caches after graph teardown."""
        for state in self._iter_attention_metadata_states():
            clear_attention_metadata_state(state)

    def _release_async_ulysses_ops(self) -> None:
        """Release C++ AsyncUlyssesOp slot buffers owned by this pipeline's modules.

        Run on every rank after resetting CUDA graphs; synchronizes the pipeline
        device (and any side streams) before releasing each group name process-wide.
        """
        from .attention.backends.parallel import UlyssesAttention, release_async_ulysses_op

        if not getattr(self, "_modules", None):
            return

        boxed_groups: dict[int, torch.ScriptObject] = {}
        for module in self.modules():
            for attr in (
                "attn",
                "_attn",
                "_bf16_attn",
                "_masked_attn",
                "_attn_default",
                "_bf16_attn_default",
                "_attn_stage2",
                "_bf16_attn_stage2",
            ):
                backend = getattr(module, attr, None)
                if not isinstance(backend, UlyssesAttention):
                    continue
                pg_boxed = getattr(backend, "_pg_boxed", None)
                if pg_boxed is not None:
                    boxed_groups[id(pg_boxed)] = pg_boxed
        if not boxed_groups:
            return
        if torch.cuda.is_available():
            device = getattr(self, "_device", None)
            if device is not None and device.type == "cuda":
                torch.cuda.synchronize(device)
        for pg_boxed in boxed_groups.values():
            release_async_ulysses_op(pg_boxed)

    def cleanup(self):
        """Call before dist.destroy_process_group()."""
        self._profiler.close_window()

        self.offloader.cleanup()
        self._remove_nccl_window_tensor_scope_hooks()
        graph_pools = {
            runner._get_pool()
            for runner in self._cuda_graph_runners.values()
            if runner._get_pool() is not None
        }
        for name, runner in self._cuda_graph_runners.items():
            logger.info(f"Releasing CUDA graphs for {name}")
            runner.clear()
        for graph_pool in graph_pools:
            release_nccl_window_graph_owner(graph_pool)
        self._clear_attention_metadata_caches()
        # Release copy-engine state for each quant variant after clearing its graphs.
        for _, model in self.transformer_quant_models():
            sharder = getattr(model, "sharder", None)
            close = getattr(sharder, "close", None)
            if close is not None:
                close()
        # Captured graphs hold addresses inside the CE pool and async-Ulysses
        # slot buffers until their runners clear.
        context = getattr(self, "_ulysses_ce_context", None)
        if context is not None:
            context.close()
        self._release_async_ulysses_ops()

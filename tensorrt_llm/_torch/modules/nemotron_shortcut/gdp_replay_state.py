# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GDP replay decode state for the hybrid cache manager.

The replay op (``gdp_conv_replay_kernels.gdp_conv_replay``) verifies a linear draft from a
checkpoint and a short history instead of materializing a state per candidate. The conv-input ring,
the K / U / g history rings and a per-request tracker live in one of two places:

- Without block reuse they are further planes of the recurrent-state slot, and the checkpoint is
  the native state.
- With block reuse, or with a checkpoint dtype other than the native state's, the planes and a
  checkpoint of their own get one slot per living request in a region of their own.

The checkpoint is FP32 by default. ``TRTLLM_NEMOTRON_SHORTCUT_GDP_REPLAY_CHECKPOINT=fp16`` keeps it
in FP16 over an FP32 native state, and an FP16 native state
(``kv_cache_config.mamba_ssm_cache_dtype: float16``) is itself the FP16 checkpoint.
"""

from __future__ import annotations

import functools
import importlib
import os
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch

from tensorrt_llm._torch.pyexecutor import device_copy
from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager.common import (
    MambaAcceptanceBatch,
    MambaLayerCache,
    MambaStateLayout,
    _is_disagg_context_server,
)
from tensorrt_llm._utils import prefer_pinned
from tensorrt_llm.logger import logger
from tensorrt_llm.runtime.kv_cache_manager_v2 import DataRole

from . import gdp_replay_kernels

if TYPE_CHECKING:
    from tensorrt_llm.mapping import Mapping


class GdpReplayCopySite(device_copy.CopySiteEnum):
    """Per-step host-to-device copy sites for GDP replay state bookkeeping."""

    REPLAY_INDICES = ("gdp_replay.indices", device_copy.Direction.H2D)
    HAND_OFF_SLOTS = ("gdp_replay.hand_off_slots", device_copy.Direction.H2D)


@dataclass(frozen=True)
class GdpReplayGeometry:
    """Fixed geometry constants for the GDP replay kernel family."""

    DK: int = 128
    DV: int = 64
    NU: int = 3
    WIDTH: int = 4
    C_HEAD: int = 64 * 3 + 128 * 3 + 128


GDP_REPLAY_GEOMETRY = GdpReplayGeometry()

_OPTIONAL_REPLAY_BACKENDS = ("cutlass", "cutlass.cute")
_REQUIRED_REPLAY_SYMBOLS = (
    "gdp_conv_replay",
    "gdp_gated_rmsnorm",
    "hist_slots",
    "conv_state_rows",
    "ring_start_modulus",
    "workspace_bytes",
)


def is_missing_replay_backend(error: ModuleNotFoundError) -> bool:
    """Return True when ``error`` reports an absent optional CUTLASS CuTe DSL dependency."""
    return error.name in _OPTIONAL_REPLAY_BACKENDS


CONV_RING_ROLE = DataRole("gdp_conv_ring")
K_RING_ROLE = DataRole("gdp_k_ring")
U_RING_ROLE = DataRole("gdp_u_ring")
G_RING_ROLE = DataRole("gdp_g_ring")
CHECKPOINT_ROLE = DataRole("gdp_replay_checkpoint")
TRACKER_ROLE = DataRole("gdp_replay_trackers")
TRACKER_BYTES = 4 * torch.int32.itemsize
# - TRTLLM_NEMOTRON_SHORTCUT_GDP_REPLAY: exists to allow disabling the replay decode path for A/B
#   debugging against per-candidate decode; default "1" (enabled); set "0" to force per-candidate.
# - TRTLLM_NEMOTRON_SHORTCUT_GDP_REPLAY_CHECKPOINT: exists to select FP16 checkpoint storage over an
#   FP32 native state without changing prefix-cache state dtype; default "fp32"; set "fp16" to halve
#   replay checkpoint bandwidth with stochastic rounding.
REPLAY_ENV = "TRTLLM_NEMOTRON_SHORTCUT_GDP_REPLAY"
CHECKPOINT_ENV = "TRTLLM_NEMOTRON_SHORTCUT_GDP_REPLAY_CHECKPOINT"
_CHECKPOINT_DTYPES = {"fp32": torch.float32, "fp16": torch.float16}


@functools.cache
def get_gdp_replay_kernels():
    """Return ``(replay_module, GDP_REPLAY_GEOMETRY)``, preferring public FlashInfer APIs."""
    flashinfer_pkg = None
    try:
        flashinfer_pkg = importlib.import_module("flashinfer")
    except ModuleNotFoundError as error:
        if error.name != "flashinfer":
            raise
    if flashinfer_pkg is not None:
        if all(hasattr(flashinfer_pkg, sym) for sym in _REQUIRED_REPLAY_SYMBOLS):
            return flashinfer_pkg, GDP_REPLAY_GEOMETRY
        try:
            gdp_op = importlib.import_module("flashinfer.gdp_conv_replay_kernels")
        except ModuleNotFoundError as error:
            if error.name != "flashinfer.gdp_conv_replay_kernels":
                raise
        else:
            if all(hasattr(gdp_op, sym) for sym in _REQUIRED_REPLAY_SYMBOLS):
                return gdp_op, GDP_REPLAY_GEOMETRY
    from ._gdp_conv_replay import gdp_conv_replay_kernels as gdp_op

    return gdp_op, GDP_REPLAY_GEOMETRY


@dataclass(frozen=True)
class GdpReplaySpec:
    """Ring geometry of one rank for drafts of ``tokens`` positions (golden token included)."""

    tokens: int
    heads: int
    value_dim: int
    key_dim: int
    householder: int
    conv_channels: int
    ring_slots: int
    conv_rows: int
    base_modulus: int
    own_slots: bool = False
    checkpoint_dtype: torch.dtype = torch.float32
    flush_min: int = 9

    def planes(self) -> dict[DataRole, tuple[torch.dtype, list[int]]]:
        """Per-layer replay planes beside the native state and conv window."""
        h, r, m = self.heads, self.ring_slots, self.householder
        planes = {
            CONV_RING_ROLE: (torch.bfloat16, [self.conv_rows, self.conv_channels]),
            K_RING_ROLE: (torch.float16, [h, 2, r, m, self.key_dim]),
            U_RING_ROLE: (torch.float16, [h, 2, r, m, self.value_dim]),
            G_RING_ROLE: (torch.float32, [h, 2, r]),
        }
        if self.own_slots:
            planes[CHECKPOINT_ROLE] = (self.checkpoint_dtype, [h, self.value_dim, self.key_dim])
        return planes

    def plane_bytes(self) -> dict[DataRole, int]:
        sizes = {}
        for role, (dtype, shape) in self.planes().items():
            elements = 1
            for extent in shape:
                elements *= extent
            sizes[role] = elements * dtype.itemsize
        return sizes


def gdp_replay_spec(
    config,
    *,
    mapping: Mapping,
    spec_config,
    kv_cache_config,
    conv_dtype: torch.dtype,
    ssm_dtype: torch.dtype,
    conv_kernel: int,
    head_dim: int,
    state_size: int,
    is_draft: bool,
    is_disagg: bool = False,
    device: torch.device | int | None = None,
    announce: bool = True,
) -> GdpReplaySpec | None:
    """The replay geometry when this manager can serve GDP decode with the replay op, else None."""

    def off(reason):
        if announce:
            logger.info(f"Nemotron Shortcut GDP replay decode is off: {reason}")
        return None

    if spec_config is None or is_draft:
        return None
    if _is_disagg_context_server(is_disagg):
        return off("a context-only server runs no decode step")
    if os.environ.get(REPLAY_ENV, "1") == "0":
        return off(f"{REPLAY_ENV}=0")
    if os.environ.get("FORCE_DETERMINISTIC", "0") == "1":
        return off("its kernel choice depends on the batch, which FORCE_DETERMINISTIC=1 forbids")
    mode = getattr(spec_config, "spec_dec_mode", None)
    if mode is None or not mode.is_mtp_eagle_one_model():
        return off("it serves one-model MTP drafts only")
    draft_len = getattr(spec_config, "max_draft_len", 0) or 0
    linear = getattr(
        spec_config,
        "is_linear_tree",
        draft_len == (getattr(spec_config, "max_total_draft_tokens", 0) or 0),
    )
    if not linear or getattr(spec_config, "draft_len_schedule", None):
        return off("drafts must be linear with a fixed length")
    if (getattr(spec_config, "acceptance_rate_window_size", 0) or 0) > 0 and (
        getattr(spec_config, "acceptance_rate_threshold", 0) or 0
    ) > 0:
        return off("steps without drafts commit no acceptance")
    tokens = int(spec_config.tokens_per_gen_step)
    if not 2 <= tokens <= 8:
        return off(f"draft width {tokens} is outside 2..8")
    if getattr(kv_cache_config, "enable_kv_pool_rebalance", False):
        return off("its pool views are bound once, which pool rebalancing forbids")
    if mapping.pp_size != 1:
        return off("pipeline parallelism is not supported")
    if conv_dtype != torch.bfloat16 or ssm_dtype not in (torch.float32, torch.float16):
        return off("it needs a BF16 conv window and an FP32 or FP16 state")
    requested = os.environ.get(CHECKPOINT_ENV, "fp32").lower()
    if requested not in _CHECKPOINT_DTYPES:
        return off(f"{CHECKPOINT_ENV} must be one of {sorted(_CHECKPOINT_DTYPES)}")
    checkpoint_dtype = (
        torch.float16 if ssm_dtype == torch.float16 else _CHECKPOINT_DTYPES[requested]
    )
    if not torch.cuda.is_available():
        return off("the kernels need an sm_100, sm_103, or sm_107 GPU")
    dev = torch.cuda.current_device() if device is None else device
    if torch.cuda.get_device_capability(dev) not in ((10, 0), (10, 3), (10, 7)):
        return off("the kernels need an sm_100, sm_103, or sm_107 GPU")
    try:
        gdp_nc, geom = get_gdp_replay_kernels()
    except ModuleNotFoundError as error:
        if is_missing_replay_backend(error):
            return off(f"the replay kernels cannot be imported ({error})")
        raise
    from tensorrt_llm._torch.pyexecutor.config_utils import mamba_effective_tp_size

    tp = mamba_effective_tp_size(mapping)
    heads, rem = divmod(config.gdp_num_heads, tp)
    if (
        rem
        or heads % 2
        or config.gdp_num_groups != config.gdp_num_heads
        or conv_kernel != geom.WIDTH
        or head_dim != geom.DV
        or state_size != geom.DK
        or config.gdp_num_householder != geom.NU
    ):
        return off("the per-rank GDP geometry is not one the replay kernels support")
    ring = gdp_nc.hist_slots(tokens)
    conv_rows = gdp_nc.conv_state_rows(tokens)
    spec = GdpReplaySpec(
        tokens=tokens,
        heads=heads,
        value_dim=geom.DV,
        key_dim=geom.DK,
        householder=geom.NU,
        conv_channels=geom.C_HEAD * heads,
        ring_slots=ring,
        conv_rows=conv_rows,
        base_modulus=gdp_nc.ring_start_modulus(ring, conv_rows),
        own_slots=bool(kv_cache_config.enable_block_reuse) or checkpoint_dtype != ssm_dtype,
        checkpoint_dtype=checkpoint_dtype,
    )
    if announce:
        placement = "per-request replay slots" if spec.own_slots else "the state slots"
        precision = "FP16 checkpoint" if checkpoint_dtype == torch.float16 else "FP32 checkpoint"
        logger.info(
            f"Nemotron Shortcut GDP replay decode is on: {tokens} tokens per step, "
            f"{ring} banked ring slots, {conv_rows} conv rows, planes in {placement}, "
            f"{precision}"
        )
    return spec


@dataclass(frozen=True, kw_only=True)
class GdpReplayLayerCache(MambaLayerCache):
    """One layer's replay planes beside its native state (``temporal``) and window (``conv``)."""

    checkpoint: torch.Tensor
    conv_ring: torch.Tensor
    k_ring: torch.Tensor
    u_ring: torch.Tensor
    g_ring: torch.Tensor
    seed: torch.Tensor = field(metadata={"slot_shared": True})
    replay: GdpReplayState = field(metadata={"slot_shared": True})


class GdpReplayState:
    """Replay planes, trackers and the staged per-row metadata of one cache manager."""

    intermediate_indices = None
    intermediate_ssm = None
    intermediate_conv = None

    def __init__(self, spec: GdpReplaySpec, *, compile_rows: bool = True) -> None:
        self.spec = spec
        self.own_slots = spec.own_slots
        self.stochastic = spec.checkpoint_dtype == torch.float16
        self.checkpoint_elements = (
            spec.heads * spec.value_dim * spec.key_dim if spec.own_slots else 0
        )
        self.state_dtype = spec.checkpoint_dtype
        self.layers: list[dict[DataRole, torch.Tensor]] = []
        self.trackers: torch.Tensor | None = None
        self.slots = self.base = self.hist_len = self.ring_bank = self.valid_len = None
        self.seeds = self.workspace = None
        self.conv_table = None
        self.conv_taps = 0
        self.idle_slots = self.idle_words = None
        self.compiled_rows = not compile_rows

    def bind_planes(self, layers: list[dict[DataRole, torch.Tensor]], trackers: torch.Tensor):
        """Bind the replay planes of every local GDP layer and the tracker plane."""
        if trackers.shape[1:] != (4,) or trackers.dtype != torch.int32:
            raise ValueError("GDP replay trackers must be int32 [slots, 4]")
        self.layers = layers
        self.trackers = trackers

    def bind(
        self,
        context: MambaStateLayout,
        ssm_states: list[torch.Tensor],
        conv_states: list[torch.Tensor],
    ) -> None:
        if not ssm_states:
            return
        if self.trackers is None or len(self.layers) != len(ssm_states):
            raise RuntimeError("GDP replay planes must be bound before the replay state")
        slots = self.trackers.shape[0] if self.own_slots else ssm_states[0].shape[0]
        if self.trackers.shape[0] != slots or any(
            plane.shape[0] != slots for layer in self.layers for plane in layer.values()
        ):
            raise RuntimeError("GDP replay planes differ in slot capacity")
        if self.own_slots and not all(
            state[0].is_contiguous() and layer[CHECKPOINT_ROLE][0].is_contiguous()
            for state, layer in zip(ssm_states, self.layers)
        ):
            raise RuntimeError("GDP replay hand-offs copy dense per-slot states")
        self.state_dtype = ssm_states[0].dtype
        checkpoint_dtype = (
            self.layers[0][CHECKPOINT_ROLE].dtype if self.own_slots else self.state_dtype
        )
        if checkpoint_dtype != self.spec.checkpoint_dtype:
            raise RuntimeError("GDP replay checkpoint dtype differs from its geometry")
        device = ssm_states[0].device
        capacity = context.state_index_capacity
        self.slots = torch.full((capacity,), -1, dtype=torch.int32, device=device)
        self.base, self.hist_len, self.ring_bank, self.valid_len = (
            torch.zeros(capacity, dtype=torch.int32, device=device) for _ in range(4)
        )
        self.idle_slots = torch.full_like(self.slots, -1)
        self.idle_words = torch.zeros_like(self.slots)
        self.seeds = torch.zeros(len(self.layers), 2, dtype=torch.int64, device=device)
        gdp_nc, _ = get_gdp_replay_kernels()
        spec = self.spec
        self.workspace = torch.empty(
            gdp_nc.workspace_bytes(spec.tokens, capacity, spec.heads),
            dtype=torch.uint8,
            device=device,
        )
        self.conv_taps = conv_states[0].shape[-1]
        rows = []
        for window, state, planes in zip(conv_states, ssm_states, self.layers):
            ring = planes[CONV_RING_ROLE]
            checkpoint = planes.get(CHECKPOINT_ROLE, state)
            rows.append(
                [window.data_ptr(), ring.data_ptr(), window.stride(0), ring.stride(0)]
                + [state.data_ptr(), checkpoint.data_ptr(), state.stride(0), checkpoint.stride(0)]
            )
        self.conv_table = torch.tensor(rows, dtype=torch.int64, device=device)
        self.trackers.zero_()
        no_rows = torch.zeros(1, dtype=torch.int32, device=device)
        gdp_replay_kernels.stage(self, no_rows, no_rows.view(torch.uint8), 0, 0)
        gdp_replay_kernels.advance(self, 1, no_rows)
        gdp_replay_kernels.hand_off(self, no_rows - 1, no_rows - 1)
        gdp_replay_kernels.reset_slots(self, no_rows - 1)
        gdp_replay_kernels.reset_slots(self, (no_rows - 1).long())

    def reset_slots(self, slots: torch.Tensor, host_slots: list[int]) -> None:
        """Reset trackers for contexts that restart from their prefill checkpoint."""
        del host_slots
        if self.trackers is not None and slots.numel() and not self.own_slots:
            gdp_replay_kernels.reset_slots(self, slots)

    def hand_off(self, state_slots: list[int], replay_slots: list[int]) -> None:
        """Start requests from the native state and conv window in their state slots."""
        if self.trackers is not None and state_slots:
            host_slots = torch.tensor(
                [state_slots, replay_slots], dtype=torch.int32, pin_memory=prefer_pinned()
            )
            dev_slots = torch.empty_like(host_slots, device=self.trackers.device)
            device_copy.copy(GdpReplayCopySite.HAND_OFF_SLOTS, dev_slots, host_slots)
            if device_copy.CHECK_MODE:
                device_copy.expect_landed(GdpReplayCopySite.HAND_OFF_SLOTS, dev_slots)
            sources, targets = dev_slots
            gdp_replay_kernels.hand_off(self, sources, targets)

    def stage(self, slots: torch.Tensor, dummy: torch.Tensor, first: int, live_rows: int) -> None:
        if self.trackers is not None:
            if device_copy.CHECK_MODE and self.own_slots:
                device_copy.expect_landed(GdpReplayCopySite.REPLAY_INDICES, slots)
            gdp_replay_kernels.stage(self, slots, dummy.view(torch.uint8), first, live_rows)
            if self.stochastic:
                self.seeds.random_()

    def update(self, batch: MambaAcceptanceBatch) -> None:
        if self.trackers is not None and batch.num_generations:
            gdp_replay_kernels.advance(self, batch.num_generations, batch.num_accepted_tokens)

    def make_layer_cache(
        self, layer_offset: int, conv: torch.Tensor, temporal: torch.Tensor
    ) -> MambaLayerCache:
        planes = self.layers[layer_offset]
        return GdpReplayLayerCache(
            conv=conv,
            temporal=temporal,
            checkpoint=planes.get(CHECKPOINT_ROLE, temporal),
            conv_ring=planes[CONV_RING_ROLE],
            k_ring=planes[K_RING_ROLE],
            u_ring=planes[U_RING_ROLE],
            g_ring=planes[G_RING_ROLE],
            seed=self.seeds[layer_offset, :1],
            replay=self,
        )

    def shutdown(self) -> None:
        self.layers = []
        self.trackers = None
        self.slots = self.base = self.hist_len = self.ring_bank = self.valid_len = None
        self.seeds = self.workspace = None
        self.conv_table = None
        self.idle_slots = self.idle_words = None

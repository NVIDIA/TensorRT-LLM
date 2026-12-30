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
from tensorrt_llm.quantization.mode import QuantAlgo
from tensorrt_llm.runtime.kv_cache_manager_v2 import DataRole

from . import gdp_replay_kernels

if TYPE_CHECKING:
    from tensorrt_llm.mapping import Mapping
    from tensorrt_llm.models.modeling_utils import QuantConfig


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
# - TRTLLM_NEMOTRON_SHORTCUT_GDP_REPLAY_SM90: exists because the sm_90 replay kernels (the Triton
#   package _gdp_replay_sm90) are admitted only for deployments with same-version accuracy evidence;
#   default "0" (sm_90 keeps the per-candidate decode); set "1", with TRTLLM_NEMOTRON_SHORTCUT_GDP_REPLAY
#   on, to verify drafts by replay on sm_90 (FP32 checkpoint only) in the deployments of
#   _SM90_REPLAY_ADMITTED.
SM90_REPLAY_ENV = "TRTLLM_NEMOTRON_SHORTCUT_GDP_REPLAY_SM90"
# The deployments SM90_REPLAY_ENV=1 takes effect in, those with model-level accuracy evidence for
# the sm_90 replay kernels: (layout, tokens per step) pairs per checkpoint quant algo. The quant algo
# is the one the family routing selects the target by (routing.route reads
# model_config.quant_config.quant_algo; QuantAlgo.MIXED_PRECISION is the NVFP4 checkpoint), and the
# layout is routing's (world size, attention DP, MoE TP, MoE EP). The evidence has no acceptance-rate
# gate, which can switch drafting off and run steps of 1 token, so a deployment with one is not
# admitted either. Anywhere else, or without a quant config, the switch has no effect: the
# per-candidate decode runs and load logs a warning.
_SM90_REPLAY_ADMITTED: dict[QuantAlgo, frozenset[tuple[tuple[int, bool, int, int], int]]] = {
    QuantAlgo.MIXED_PRECISION: frozenset(
        {
            ((4, False, 4, 1), 5),  # attention TP4, MoE TP4 x EP1, 4 draft tokens
            ((4, True, 1, 4), 6),  # attention DP4, MoE EP4, 5 draft tokens
        }
    ),
}
SM90_REPLAY_NOT_ADMITTED = "the sm_90 replay kernels are not admitted for this deployment"
_CHECKPOINT_DTYPES = {"fp32": torch.float32, "fp16": torch.float16}


@functools.cache
def get_gdp_replay_kernels(capability: tuple[int, int] | None = None):
    """Return ``(replay_module, GDP_REPLAY_GEOMETRY)`` for a GPU of ``capability``.

    (9, 0) selects the Triton package ``_gdp_replay_sm90``. Any other value, or None, returns the
    bundled replay kernels.
    """
    if capability is not None and tuple(capability) == (9, 0):
        from . import _gdp_replay_sm90 as gdp_op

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
    warm_single_token: bool = False

    @property
    def allowed_tokens(self) -> tuple[int, ...]:
        """Decode widths admitted per request by this replay state."""
        return (1, self.tokens) if self.warm_single_token and self.tokens != 1 else (self.tokens,)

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


GDP_REPLAY_CONV_KERNEL = 4
GDP_REPLAY_HEAD_DIM = 64
GDP_REPLAY_STATE_SIZE = 128
GDP_REPLAY_HOUSEHOLDER = 3


def gdp_replay_geometry_mismatch(
    *,
    num_heads: int,
    num_groups: int,
    tp_eff: int,
    conv_kernel: int,
    head_dim: int,
    state_size: int,
    householder: int,
) -> str | None:
    """Return a description of the first unmet GDP replay geometry requirement, or None."""
    heads, rem = divmod(num_heads, tp_eff)
    unmet: list[str] = []
    if rem or heads % 2:
        unmet.append(f"local heads={num_heads}/{tp_eff} must be an even integer")
    if num_groups != num_heads:
        unmet.append(f"gdp_num_groups={num_groups} must equal gdp_num_heads={num_heads}")
    if conv_kernel != GDP_REPLAY_CONV_KERNEL:
        unmet.append(f"gdp_conv_kernel={conv_kernel} (requires {GDP_REPLAY_CONV_KERNEL})")
    if head_dim != GDP_REPLAY_HEAD_DIM:
        unmet.append(f"gdp_head_dim={head_dim} (requires {GDP_REPLAY_HEAD_DIM})")
    if state_size != GDP_REPLAY_STATE_SIZE:
        unmet.append(f"gdp_key_head_dim={state_size} (requires {GDP_REPLAY_STATE_SIZE})")
    if householder != GDP_REPLAY_HOUSEHOLDER:
        unmet.append(f"gdp_num_householder={householder} (requires {GDP_REPLAY_HOUSEHOLDER})")
    return ", ".join(unmet) if unmet else None


def announce_gdp_replay_spec(spec: GdpReplaySpec | None, off_reason: str | None) -> None:
    """Log the final GDP replay selection decision once."""
    if spec is None:
        if off_reason is not None:
            logger.info(f"Nemotron Shortcut GDP replay decode is off: {off_reason}")
        return
    placement = "per-request replay slots" if spec.own_slots else "the state slots"
    precision = "FP16 checkpoint" if spec.checkpoint_dtype == torch.float16 else "FP32 checkpoint"
    logger.info(
        f"Nemotron Shortcut GDP replay decode is on: {spec.tokens} tokens per step, "
        f"{spec.ring_slots} banked ring slots, {spec.conv_rows} conv rows, planes in {placement}, "
        f"{precision}"
    )


def resolve_gdp_replay_spec(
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
    quant_config: QuantConfig | None = None,
) -> tuple[GdpReplaySpec | None, str | None]:
    """Return ``(spec, off_reason)`` for GDP replay.

    ``quant_config`` is the checkpoint's (``model_config.quant_config``); the sm_90 admission reads
    its ``quant_algo``, and None admits nothing. Nothing is logged, except one warning per reason
    when ``TRTLLM_NEMOTRON_SHORTCUT_GDP_REPLAY_SM90=1`` meets a deployment outside
    ``_SM90_REPLAY_ADMITTED`` or with an acceptance-rate gate.
    """
    if spec_config is None or is_draft:
        return None, None
    if _is_disagg_context_server(is_disagg):
        return None, "a context-only server runs no decode step"
    if os.environ.get(REPLAY_ENV, "1") == "0":
        return None, f"{REPLAY_ENV}=0"
    if os.environ.get("FORCE_DETERMINISTIC", "0") == "1":
        return None, "its kernel choice depends on the batch, which FORCE_DETERMINISTIC=1 forbids"
    mode = getattr(spec_config, "spec_dec_mode", None)
    if mode is None or not mode.is_mtp_eagle_one_model():
        return None, "it serves one-model MTP drafts only"
    draft_len = getattr(spec_config, "max_draft_len", 0) or 0
    linear = getattr(
        spec_config,
        "is_linear_tree",
        draft_len == (getattr(spec_config, "max_total_draft_tokens", 0) or 0),
    )
    if not linear or getattr(spec_config, "draft_len_schedule", None):
        return None, "drafts must be linear with a fixed length"
    warm_single_token = bool(
        (getattr(spec_config, "acceptance_rate_window_size", 0) or 0) > 0
        and getattr(spec_config, "acceptance_rate_threshold", None) is not None
    )
    tokens = int(spec_config.tokens_per_gen_step)
    if not 2 <= tokens <= 8:
        return None, f"draft width {tokens} is outside 2..8"
    if getattr(kv_cache_config, "enable_kv_pool_rebalance", False):
        return None, "its pool views are bound once, which pool rebalancing forbids"
    if mapping.pp_size != 1:
        return None, "pipeline parallelism is not supported"
    if conv_dtype != torch.bfloat16 or ssm_dtype not in (torch.float32, torch.float16):
        return None, "it needs a BF16 conv window and an FP32 or FP16 state"
    requested = os.environ.get(CHECKPOINT_ENV, "fp32").lower()
    if requested not in _CHECKPOINT_DTYPES:
        return None, f"{CHECKPOINT_ENV} must be one of {sorted(_CHECKPOINT_DTYPES)}"
    checkpoint_dtype = (
        torch.float16 if ssm_dtype == torch.float16 else _CHECKPOINT_DTYPES[requested]
    )
    if not torch.cuda.is_available():
        return None, "the kernels need an sm_100, sm_103, or sm_107 GPU"
    dev = torch.cuda.current_device() if device is None else device
    capability = torch.cuda.get_device_capability(dev)
    sm90 = capability == (9, 0) and os.environ.get(SM90_REPLAY_ENV, "0") == "1"
    if capability not in ((10, 0), (10, 3), (10, 7)) and not sm90:
        return None, "the kernels need an sm_100, sm_103, or sm_107 GPU"
    if sm90:
        layout = (
            mapping.world_size,
            mapping.enable_attention_dp,
            mapping.moe_tp_size,
            mapping.moe_ep_size,
        )
        quant_algo = getattr(quant_config, "quant_algo", None)
        gate = ", an acceptance-rate gate (steps of 1 token)" if warm_single_token else ""
        if gate or (layout, tokens) not in _SM90_REPLAY_ADMITTED.get(quant_algo, frozenset()):
            admitted = "; ".join(
                f"{algo}: " + ", ".join(f"{lay} with {t} tokens" for lay, t in sorted(pairs))
                for algo, pairs in _SM90_REPLAY_ADMITTED.items()
            )
            reason = (
                f"{SM90_REPLAY_NOT_ADMITTED} (quant_algo={quant_algo}, (world size, attention DP, "
                f"MoE TP, MoE EP)={layout}, {tokens} tokens per step{gate}; admitted, without an "
                f"acceptance-rate gate: {admitted})"
            )
            logger.warning_once(
                f"{SM90_REPLAY_ENV}=1 has no effect, the GDP decode verifies drafts per candidate: "
                f"{reason}",
                key=f"nemotron_shortcut_gdp_replay_sm90:{reason}",
            )
            return None, reason
    if sm90 and checkpoint_dtype != torch.float32:
        return None, "the sm_90 replay kernels fold an FP32 checkpoint only"
    try:
        gdp_nc, geom = get_gdp_replay_kernels((9, 0)) if sm90 else get_gdp_replay_kernels()
    except ModuleNotFoundError as error:
        if is_missing_replay_backend(error):
            return None, f"the replay kernels cannot be imported ({error})"
        raise
    from tensorrt_llm._torch.pyexecutor.config_utils import mamba_effective_tp_size

    tp = mamba_effective_tp_size(mapping)
    heads, rem = divmod(config.gdp_num_heads, tp)
    mismatch = gdp_replay_geometry_mismatch(
        num_heads=config.gdp_num_heads,
        num_groups=config.gdp_num_groups,
        tp_eff=tp,
        conv_kernel=conv_kernel,
        head_dim=head_dim,
        state_size=state_size,
        householder=config.gdp_num_householder,
    )
    if (
        mismatch is not None
        or rem
        or conv_kernel != geom.WIDTH
        or head_dim != geom.DV
        or state_size != geom.DK
        or config.gdp_num_householder != geom.NU
    ):
        return None, (
            f"the per-rank GDP geometry is not one the replay kernels support ({mismatch})"
            if mismatch
            else "the per-rank GDP geometry is not one the replay kernels support"
        )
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
        warm_single_token=warm_single_token,
    )
    return spec, None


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


_CUDA_ALLOC_QUANTUM = 512


def _align_cuda_alloc_bytes(nbytes: int) -> int:
    """Round an allocation size up to PyTorch's 512-byte CUDA caching allocator quantum."""
    if nbytes <= 0:
        return 0
    return ((nbytes + _CUDA_ALLOC_QUANTUM - 1) // _CUDA_ALLOC_QUANTUM) * _CUDA_ALLOC_QUANTUM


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
        self.slots = self.base = self.hist_len = self.ring_bank = None
        self.valid_len = None
        self.seeds = None
        self.conv_table = None
        self.conv_taps = 0
        self.idle_slots = self.idle_words = None
        self.compiled_rows = not compile_rows

    @staticmethod
    def metadata_bytes(spec: GdpReplaySpec, layers: int, state_index_capacity: int) -> int:
        """Return rounded device bytes for persistent replay metadata tensors."""
        if layers <= 0:
            return 0
        # Seven int32 per-row vectors in GdpReplayState.bind() plus one in GdpReplayRegion.bind().
        row_vectors = 7 + int(spec.own_slots)
        row_bytes = _align_cuda_alloc_bytes(state_index_capacity * torch.int32.itemsize)
        # Per-layer int64 tensors: seeds [layers, 2] and conv_table [layers, 8].
        seeds_bytes = _align_cuda_alloc_bytes(layers * 2 * torch.int64.itemsize)
        conv_table_bytes = _align_cuda_alloc_bytes(layers * 8 * torch.int64.itemsize)
        return row_vectors * row_bytes + seeds_bytes + conv_table_bytes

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
        self.idle_words = torch.ones_like(self.slots)
        self.seeds = torch.zeros(len(self.layers), 2, dtype=torch.int64, device=device)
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
        self.slots = self.base = self.hist_len = self.ring_bank = None
        self.valid_len = None
        self.seeds = None
        self.conv_table = None
        self.idle_slots = self.idle_words = None

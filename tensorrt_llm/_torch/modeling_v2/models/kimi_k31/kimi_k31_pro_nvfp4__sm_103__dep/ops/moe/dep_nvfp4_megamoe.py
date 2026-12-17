# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Kimi K3.1 NVFP4 A4W4 MegaMoE CuteDSL module and checkpoint weight loader for SM103 DEP."""

from __future__ import annotations

import os
import threading
import weakref
from collections.abc import Iterator
from contextlib import nullcontext
from multiprocessing.shared_memory import SharedMemory
from typing import TYPE_CHECKING, Callable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.catalog.norm.flashinfer_rmsnorm import flashinfer_rmsnorm
from tensorrt_llm._torch.modules.multi_stream_utils import do_multi_stream
from tensorrt_llm._torch.moe.expert_statistic import ExpertStatistic
from tensorrt_llm._torch.route_capture import get_active_route_capture
from tensorrt_llm.logger import logger
from tensorrt_llm.mapping import Mapping

from ....config import PP4_PREFILL_EP_SIZES
from ....ops.moe.fabric_host_weights import FabricHostWeights, LocalHostWeights
from ....ops.moe.routing_statistic import record_expert_statistic
from ...kernels.moe.dep_nvfp4_megamoe import (
    EP32_MOE_N128_ENV,
    Nvfp4MegaMoeWorkspace,
    build_nvfp4_megamoe_workspace,
    one_round_max_tokens,
    precompile_workspace,
    run_bucket,
    select_bucket,
)
from ...kernels.moe.dep_nvfp4_stage import (
    stage_dep24_part,
    stage_route_and_nvfp4,
    store_routed_slots,
)

if TYPE_CHECKING:
    from tensorrt_llm._torch.moe.fused_moe.moe_load_balancer import HostMoeTensorSharer

_SF_VEC = 16
_GATE_UP_INTERLEAVE = 16
_SLOT_LOCK = threading.Lock()

#: ``extra_attrs`` key for this step's real routed-MoE row count: an int32 CUDA tensor whose word 0
#: the staging kernel reads at run time (eager, capture, or graph replay); rows at or past it get
#: top-k id -1 and are neither dispatched nor computed. Absent means every row is real.
REAL_ROWS_KEY = "kimi_k31_moe_real_rows"
_REAL_ROWS_ALL = 2**31 - 1
_REAL_ROWS_PADDED_LOGGED = 0


def real_rows_buffer(attrs: dict) -> torch.Tensor:
    """Return the shared real-row word ``attrs[REAL_ROWS_KEY]``, creating it on first use."""
    real_rows = attrs.get(REAL_ROWS_KEY)
    if real_rows is None:
        real_rows = torch.full((4,), _REAL_ROWS_ALL, dtype=torch.int32, device="cuda")
        attrs[REAL_ROWS_KEY] = real_rows
    return real_rows


def publish_dspark_real_rows(attrs: dict, attn_metadata, spec_metadata) -> int:
    """Write this step's real row count before its forward (eager, capture, or replay) and return it.

    CUDA-graph padding requests of a DSpark step (both padding-dummy variants, ids in
    ``[CUDA_GRAPH_DUMMY_REQUEST_ID - 2 * (max_draft_len + 1) + 1, CUDA_GRAPH_DUMMY_REQUEST_ID]``)
    are appended at the tail of the generation requests, each with the step's uniform rows per
    generation request; rows before them are real. Ragged-verify steps and non-uniform generation
    layouts keep every row real. Under capture nothing is written; the captured staging kernel
    reads the device word at replay.
    """
    if torch.cuda.is_current_stream_capturing():
        return -1
    from tensorrt_llm._torch.pyexecutor.cuda_graph_runner import CUDA_GRAPH_DUMMY_REQUEST_ID

    real_rows = real_rows_buffer(attrs)
    num_tokens = int(attn_metadata.num_tokens)
    num_generations = int(attn_metadata.num_generations)
    num_ctx_tokens = int(attn_metadata.num_ctx_tokens)
    rows = num_tokens
    pad = 0
    if (
        spec_metadata is not None
        and num_generations > 0
        and not getattr(spec_metadata, "is_ragged_verify", False)
    ):
        dummy_id_floor = (
            CUDA_GRAPH_DUMMY_REQUEST_ID - 2 * (int(spec_metadata.max_draft_len) + 1) + 1
        )
        for request_id in reversed(spec_metadata.request_ids or ()):
            if request_id < dummy_id_floor:
                break
            pad += 1
        pad = min(pad, num_generations)
        gen_tokens = num_tokens - num_ctx_tokens
        if pad and gen_tokens >= 0 and gen_tokens % num_generations == 0:
            rows = num_tokens - pad * (gen_tokens // num_generations)
        else:
            pad = 0
    rows = max(0, rows)
    real_rows[0].fill_(rows)
    global _REAL_ROWS_PADDED_LOGGED
    if pad and _REAL_ROWS_PADDED_LOGGED < 16:
        _REAL_ROWS_PADDED_LOGGED += 1
        logger.info(
            f"Kimi K3.1 NVFP4 MegaMoE (DSpark real rows): step of {num_tokens} rows, {rows} real "
            f"({pad} CUDA-graph padding requests skipped)"
        )
    return rows


_EP_SUBGROUP_CACHE: dict[tuple[int, ...], object] = {}
_EP_SUBGROUP_WORLD_REF: Optional[weakref.ref] = None


def _megamoe_ep_group(mapping: Mapping):
    global _EP_SUBGROUP_WORLD_REF
    import torch.distributed as dist

    from tensorrt_llm._torch.distributed.initialization import ensure_cutedsl_torch_distributed
    from tensorrt_llm._torch.distributed.pg_utils import new_process_group

    # Bootstrap torch.distributed WORLD across all ranks (including PP stages).
    ensure_cutedsl_torch_distributed(mapping.world_size)
    if not dist.is_available() or not dist.is_initialized():
        raise RuntimeError("MegaMoE needs torch.distributed initialized for multi-rank execution")
    if dist.get_world_size() == mapping.moe_ep_size:
        try:
            return mapping.moe_ep_group_pg
        except (NotImplementedError, AttributeError):
            return dist.group.WORLD
    # PP > 1 (or other world > ep_size): create per-PP-stage EP subgroups in lockstep
    # across all ranks so torch.distributed.new_group never deadlocks. Track the live default
    # ProcessGroup via a weakref so worker restarts with a recreated WORLD at the same memory
    # address never reuse destroyed NCCL subgroups.
    if dist.get_world_size() != mapping.world_size:
        raise ValueError(
            f"MegaMoE torch.distributed world={dist.get_world_size()} != mapping.world_size={mapping.world_size}"
        )
    default_group = dist.distributed_c10d._get_default_group()
    if _EP_SUBGROUP_WORLD_REF is None or _EP_SUBGROUP_WORLD_REF() is not default_group:
        _EP_SUBGROUP_CACHE.clear()
        _EP_SUBGROUP_WORLD_REF = weakref.ref(default_group)
    my_key = tuple(mapping.moe_ep_group)
    if my_key in _EP_SUBGROUP_CACHE:
        return _EP_SUBGROUP_CACHE[my_key]
    # Create all EP groups in deterministic order across every rank in WORLD.
    for group_ranks in mapping.moe_ep_groups:
        key = tuple(group_ranks)
        if key not in _EP_SUBGROUP_CACHE:
            _EP_SUBGROUP_CACHE[key] = new_process_group(ranks=list(group_ranks), backend="nccl")
    return _EP_SUBGROUP_CACHE[my_key]


def _pad_up(x: int, a: int) -> int:
    return ((x + a - 1) // a) * a


def _unit_input_scale(name: str, scale: torch.Tensor) -> None:
    if scale.numel() != 1 or float(scale.reshape(())) != 1.0:
        raise ValueError(
            f"{name}: Kimi K3.1 NVFP4 routed experts require unit input_scale == 1.0, "
            f"got {scale.reshape(-1)[:4].tolist()}"
        )


def _interleave_gate_up_2d(gate: torch.Tensor, up: torch.Tensor, intermediate: int) -> torch.Tensor:
    if (
        intermediate % _GATE_UP_INTERLEAVE != 0
        or gate.shape != up.shape
        or gate.shape[0] != intermediate
    ):
        raise ValueError(
            f"gate {tuple(gate.shape)} / up {tuple(up.shape)} do not match "
            f"intermediate={intermediate} in groups of {_GATE_UP_INTERLEAVE}"
        )
    n_pairs = intermediate // _GATE_UP_INTERLEAVE
    g_v = gate.reshape(n_pairs, _GATE_UP_INTERLEAVE, gate.shape[-1])
    u_v = up.reshape(n_pairs, _GATE_UP_INTERLEAVE, up.shape[-1])
    return torch.stack([g_v, u_v], dim=1).reshape(2 * intermediate, gate.shape[-1])


def _blocked_sf_2d(sf: torch.Tensor, flat_size: int) -> torch.Tensor:
    rows, cols = sf.shape
    padded = F.pad(sf, (0, -cols % 4, 0, -rows % 128))
    blocked = padded.view((rows + 127) // 128, 4, 32, (cols + 3) // 4, 4)
    out = blocked.permute(0, 3, 2, 1, 4).reshape(-1)
    if out.numel() != flat_size:
        out = F.pad(out, (0, flat_size - out.numel()))
    return out.contiguous()


def _can_pack_wsf_e4(sf: torch.Tensor) -> torch.Tensor:
    # Blocking preserves each run of four consecutive K scales, including zero padding.
    even, odd = sf[..., ::2], sf[..., 1::2]
    return ((even & 0x87) == 0).all() & (even == odd).all()


def _pack_wsf_e4(sf: torch.Tensor) -> torch.Tensor:
    """Encode two pairs of identical E4M3 bytes as low and high exponent nibbles."""
    return (sf[..., ::4] >> 3) | (sf[..., 2::4] << 1)


class Dep24ExpertWeightPanels(OpWrapper):
    """Tile one NVFP4 expert in place using caller-owned scratch, before compiling its workspace."""

    ARCHS = frozenset({Arch.SM_103})
    CELLS = (
        Cell(why="fused gate/up", spec=dict(rows=6144, k_bytes=1792)),
        Cell(why="down", spec=dict(rows=3584, k_bytes=1536)),
    )

    def __call__(self, weight: torch.Tensor, scratch: torch.Tensor) -> None:
        rows, k_bytes = weight.shape
        tiles = weight.view(rows // 256, 256, k_bytes // 128, 128).transpose(1, 2)
        packed = scratch[: weight.numel()].view(tiles.shape)
        packed.copy_(tiles)
        weight.copy_(packed.view_as(weight))

    def reference(self, weight: torch.Tensor, scratch: torch.Tensor) -> None:
        rows, k_bytes = weight.shape
        tiles = [
            weight[row : row + 256, col : col + 128].reshape(-1)
            for row in range(0, rows, 256)
            for col in range(0, k_bytes, 128)
        ]
        weight.copy_(torch.cat(tiles).view_as(weight))

    def is_valid(self, weight, scratch):
        assert weight.ndim == 2 and weight.is_cuda and weight.is_contiguous()
        rows, k_bytes = weight.shape
        assert rows >= 1 and rows % 256 == 0 and k_bytes >= 1 and k_bytes % 128 == 0
        assert weight.dtype == scratch.dtype == torch.uint8 and weight.device == scratch.device
        assert scratch.ndim == 1 and scratch.is_contiguous() and scratch.numel() >= weight.numel()
        assert weight.untyped_storage().data_ptr() != scratch.untyped_storage().data_ptr()


dep24_expert_weight_panels = Dep24ExpertWeightPanels()


def _transfer_rows(local: range, peers: tuple[range, ...]) -> tuple[list[int], list[int]]:
    """MPI expert counts and displacements for the intersections with a local expert range."""
    counts, offsets = [], []
    for peer in peers:
        start = max(local.start, peer.start)
        count = max(0, min(local.stop, peer.stop) - start)
        counts.append(count)
        offsets.append(start - local.start if count else 0)
    return counts, offsets


def _shared_weight_planes(
    sharer: HostMoeTensorSharer, planes: dict[str, torch.Tensor]
) -> Iterator[tuple[str, torch.Tensor]]:
    """Map the balancer's name-major, 256-byte-aligned host rows for direct receipt."""
    count = sharer.expert_end - sharer.expert_start
    pitches = {name: sharer.align_size(param[0].nbytes) for name, param in planes.items()}
    size = max(1, count * sum(pitches.values()))
    shm_name = sharer.get_shared_memory_name()
    error = None
    try:
        try:
            shm = SharedMemory(name=shm_name, create=True, size=size)
        except FileExistsError:
            logger.warning(f"Replacing stale EPLB shared memory {shm_name}")
            stale = SharedMemory(name=shm_name)
            stale.close()
            stale.unlink()
            shm = SharedMemory(name=shm_name, create=True, size=size)
        sharer.own_shm = shm
        # tmpfs otherwise defers ENOSPC until a rank receives a fatal SIGBUS in MPI.
        os.posix_fallocate(shm._fd, 0, size)
    except OSError as exc:
        error = str(exc)
    for failure in sharer.shared_mpi_comm.allgather(error):
        if failure is not None:
            raise RuntimeError(f"Cannot reserve the node's EPLB shared memory: {failure}")
    sharer.names = sorted(planes)
    offset = 0
    for name in sharer.names:
        param = planes[name]
        shape = param.shape[1:]
        sharer.name_info[name] = (param.dtype, shape)
        if not count:
            yield name, torch.empty((0, *shape), dtype=param.dtype, device="cpu")
            continue
        pitch = pitches[name] // param.element_size()
        buf = torch.frombuffer(shm.buf, dtype=param.dtype, count=count * pitch, offset=offset)
        rows = buf.view(count, pitch)[:, : shape.numel()].view(count, *shape)
        for expert, row in enumerate(rows.unbind(), sharer.expert_start):
            sharer.host_weights[expert, name] = row
        yield name, rows
        offset += count * pitches[name]


def _weight_bytes(
    key: str, get_tensor: Callable[[str], torch.Tensor], device: torch.device
) -> torch.Tensor:
    weight = get_tensor(key)
    if weight.dtype in (torch.float8_e4m3fn, torch.int8, torch.int32):
        weight = weight.view(torch.uint8)
    elif weight.dtype != torch.uint8:
        raise ValueError(f"{key}: expected raw uint8/fp8/int8/int32 tensor, got {weight.dtype}")
    return weight.to(device=device, non_blocking=True)


def _pack_expert_scales(
    prefix: str,
    get_tensor: Callable[[str], torch.Tensor],
    device: torch.device,
    inter: int,
    hidden: int,
    *,
    wsf_e4: bool = False,
) -> dict[str, torch.Tensor | float]:
    for proj in ("w1", "w2", "w3"):
        _unit_input_scale(
            f"{prefix}.{proj}.input_scale", get_tensor(f"{prefix}.{proj}.input_scale")
        )

    gate_ws2 = float(get_tensor(f"{prefix}.w1.weight_scale_2").reshape(()))
    up_ws2 = float(get_tensor(f"{prefix}.w3.weight_scale_2").reshape(()))
    if gate_ws2 != up_ws2:
        raise ValueError(
            f"{prefix}: gate and up weight_scale_2 differ ({gate_ws2} vs {up_ws2}); "
            "FC1 requires a single shared global scale"
        )
    down_ws2 = float(get_tensor(f"{prefix}.w2.weight_scale_2").reshape(()))

    w1_sf = _weight_bytes(f"{prefix}.w1.weight_scale", get_tensor, device)
    w3_sf = _weight_bytes(f"{prefix}.w3.weight_scale", get_tensor, device)
    w2_sf = _weight_bytes(f"{prefix}.w2.weight_scale", get_tensor, device)
    fc1_sf_flat = _pad_up(2 * inter, 128) * _pad_up(hidden // _SF_VEC, 4)
    fc1_sf_slot = _blocked_sf_2d(_interleave_gate_up_2d(w1_sf, w3_sf, inter), fc1_sf_flat)
    fc2_sf_flat = _pad_up(hidden, 128) * _pad_up(inter // _SF_VEC, 4)
    fc2_sf_slot = _blocked_sf_2d(w2_sf, fc2_sf_flat)

    return {
        "mega_fc1_weight_sf": _pack_wsf_e4(fc1_sf_slot) if wsf_e4 else fc1_sf_slot,
        "mega_fc2_weight_sf": _pack_wsf_e4(fc2_sf_slot) if wsf_e4 else fc2_sf_slot,
        "fc1_alpha": gate_ws2,
        "fc2_alpha": down_ws2,
        "fc1_norm_const": 1.0,
    }


def load_mega_nvfp4_expert(
    experts: "K31DepNvfp4MegaMoeExperts",
    base: str,
    expert_idx: int,
    _local_expert_id: int,
    local_slot_id: int,
    get_tensor: Callable[[str], torch.Tensor],
) -> None:
    """Pack one NVFP4 checkpoint expert into its initial GPU slot."""
    if experts._padded_ep_size and (
        not 0 <= local_slot_id < experts.expert_size_per_partition
        or expert_idx != experts.initial_local_expert_ids[local_slot_id]
    ):
        raise ValueError(f"Checkpoint expert {expert_idx} does not own local slot {local_slot_id}")
    prefix = f"{base}.{expert_idx}"
    device = experts.mega_fc1_weight.device
    planes = _pack_expert_scales(
        prefix, get_tensor, device, experts.intermediate_size, experts.hidden_size
    )
    gate = _weight_bytes(f"{prefix}.w1.weight", get_tensor, device)
    up = _weight_bytes(f"{prefix}.w3.weight", get_tensor, device)
    planes["mega_fc1_weight"] = _interleave_gate_up_2d(gate, up, experts.intermediate_size)
    planes["mega_fc2_weight"] = _weight_bytes(f"{prefix}.w2.weight", get_tensor, device)
    for name, src in planes.items():
        expected = getattr(experts, name).shape[1:]
        if isinstance(src, torch.Tensor) and src.shape != expected:
            raise ValueError(
                f"{prefix} ({name}): shape {tuple(src.shape)} != expected {tuple(expected)}"
            )

    with _SLOT_LOCK:
        if local_slot_id in experts._mega_nvfp4_loaded_slots:
            raise ValueError(f"MegaMoE NVFP4 slot {local_slot_id} loaded twice")
        experts._mega_nvfp4_loaded_slots.add(local_slot_id)

    for name, src in planes.items():
        getattr(experts, name).data[local_slot_id] = src


class _ContextWeightWait:
    """Order a native ownership wait after the decoder-layer input on a separate stream."""

    def __init__(self, stream: torch.cuda.Stream) -> None:
        self.stream = stream
        self.input_ready = torch.cuda.Event()
        self.recorded = False

    def record_input(self) -> None:
        self.recorded = not torch.cuda.is_current_stream_capturing()
        if self.recorded:
            self.input_ready.record()


def _start_context_weight_wait(
    balancer: object,
    decode: object | None,
    device: torch.device,
    wait: Optional[_ContextWeightWait],
) -> Optional[torch.Tensor]:
    main = torch.cuda.current_stream(device)
    stream = None
    if wait is not None and wait.recorded:
        wait.recorded = False
        stream = wait.stream
        stream.wait_event(wait.input_ready)
    multi = do_multi_stream()
    with torch.cuda.stream(stream) if stream is not None else nullcontext():
        enabled = None
        if decode is None:
            balancer.start_wait_gpu_stage()
        else:
            enabled = decode.start()
        # The host must retire the native wait before another kernel launch can block H2D.
        # Ownership depends on the prior forward, independently of this layer's attention.
        waiter = balancer.aux_stream if multi else (stream if stream is not None else main)
        waiter.synchronize()
    if stream is not None and not multi and decode is None:
        balancer.statistic_flag_tensor.record_stream(main)
    return enabled


class Dep24StagePart(OpWrapper):
    """Write the NVFP4 activation or the top-16 routing result as its producer completes."""

    ARCHS = frozenset({Arch.SM_103})
    CELLS = tuple(
        Cell(
            why="independent routing and activation", spec=dict(rows=rows, experts=896, hidden=3584)
        )
        for rows in (*range(126, 193, 6), 204, 210, 216)
    )
    note = "The two calls read independent producer outputs and write disjoint bucket buffers."

    def __call__(
        self,
        operand: torch.Tensor,
        bias: torch.Tensor,
        scale: float,
        bucket,
        live: torch.Tensor | None,
        ep: int,
        *,
        route: bool,
    ) -> None:
        stage_dep24_part(operand, bias, scale, bucket, live, ep, route=route)

    def reference(
        self,
        operand: torch.Tensor,
        bias: torch.Tensor,
        scale: float,
        bucket,
        live: torch.Tensor | None,
        ep: int,
        *,
        route: bool,
    ) -> None:
        rows = operand.shape[0]
        if route:
            x = operand.new_zeros((rows, 3584), dtype=torch.bfloat16)
            logits = operand
            destination = bucket._replace(
                activation=torch.empty_like(bucket.activation),
                activation_sf=torch.empty_like(bucket.activation_sf),
            )
        else:
            x = operand
            logits = operand.new_zeros((rows, 896), dtype=torch.float32)
            destination = bucket._replace(
                topk_idx=torch.empty_like(bucket.topk_idx),
                topk_weights=torch.empty_like(bucket.topk_weights),
            )
        stage_route_and_nvfp4(
            logits, bias, scale, x, destination, real_rows=live, padded_ep_size=ep
        )

    def is_valid(self, operand, bias, scale, bucket, live, ep, *, route):
        rows = operand.shape[0]
        assert 1 <= rows <= bucket.max_tokens and operand.is_cuda and operand.is_contiguous()
        assert operand.shape == (rows, 896 if route else 3584)
        assert operand.dtype == (torch.float32 if route else torch.bfloat16)
        assert (
            bias.device == operand.device
            and bias.dtype == torch.float32
            and bias.numel() == 896
            and bias.is_contiguous()
        )
        assert (
            bucket.topk_idx.shape == (bucket.max_tokens, 16)
            and bucket.topk_idx.device == operand.device
            and bucket.topk_idx.is_contiguous()
        )
        assert (
            bucket.topk_weights.shape == (bucket.max_tokens, 16)
            and bucket.topk_weights.device == operand.device
            and bucket.topk_weights.is_contiguous()
        )
        assert (
            bucket.activation.shape == (bucket.max_tokens, 3584 // 2)
            and bucket.activation.device == operand.device
            and bucket.activation.is_contiguous()
        )
        assert (
            bucket.activation_sf.shape == (bucket.max_tokens, 3584 // 16)
            and bucket.activation_sf.device == operand.device
            and bucket.activation_sf.is_contiguous()
        )
        assert live is None or (
            live.dtype == torch.int32
            and live.device == operand.device
            and live.numel() >= 1
            and live.is_contiguous()
        )


dep24_stage_part = Dep24StagePart()


class K31DepNvfp4MegaMoeExperts(nn.Module):
    """Drop-in routed experts module using Blackwell MegaMoE CuteDSL (NVFP4 A4W4, BF16 combine)."""

    def __init__(
        self,
        model_config: ModelConfig,
        mapping: Mapping,
        *,
        num_experts: int,
        top_k: int,
        hidden_size: int,
        intermediate_size: int,
        gate_cap: float,
        linear_cap: float,
        layer_idx: int,
        e_score_correction_bias: Callable[[], torch.Tensor],
        routed_scaling_factor: float,
        overlap_shared_expert: bool = False,
        split_wide_step: bool = False,
    ) -> None:
        super().__init__()
        self.mapping = mapping
        self.num_experts = num_experts
        self.top_k = top_k
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.caps = (float(gate_cap), float(linear_cap))
        self.layer_idx = layer_idx
        self._bias = e_score_correction_bias
        self.routed_scaling_factor = float(routed_scaling_factor)
        self.quant_kind = "nvfp4"
        self._model_attrs = model_config.extra_attrs
        self._context_consume_norm = False
        self._max_num_tokens = int(model_config.max_num_tokens)
        self._overlap_shared_expert = overlap_shared_expert
        self._split_wide_step = split_wide_step
        self.wide_shared_verify = False
        self.shared_overlap_min_rows = 0

        self.ep_size = mapping.moe_ep_size
        self.ep_rank = mapping.moe_ep_rank
        self.tp_size = 1
        self.tp_rank = 0
        self.layer_load_balancer = None
        self._sync_eplb_wait = False
        self._context_weight_wait = None
        self._decode_eplb = None
        self._padded_ep_size = 0
        config = getattr(model_config, "moe_load_balancer", None)
        self._online_eplb = getattr(config, "layer_updates_per_iter", 0) > 0
        if config is None:
            per_rank, remainder = divmod(num_experts, self.ep_size)
            if remainder:
                if num_experts != 896 or not (
                    self.ep_size in PP4_PREFILL_EP_SIZES
                    or self.ep_size in (20, 24)
                    or (self.ep_size == 40 and mapping.pp_size == 1 and mapping.enable_attention_dp)
                    or (self.ep_size == 5 and mapping.pp_size == 4)
                ):
                    raise ValueError(
                        f"Unsupported NVFP4 expert partition: {num_experts} experts over EP{self.ep_size}"
                    )
                self._padded_ep_size = self.ep_size
            self.slots_per_rank = per_rank + bool(remainder)
            self.slot_start = self.ep_rank * self.slots_per_rank
            first = self.ep_rank * per_rank + min(self.ep_rank, remainder)
            count = per_rank + (self.ep_rank < remainder)
            self.initial_local_expert_ids = list(range(first, first + count))
        else:
            from tensorrt_llm._torch.modeling_v2.catalog.moe.eplb import EplbLayer, EplbSlots

            if (
                config.mode != "standard"
                or not self._online_eplb
                or config.initial_global_assignments is not None
            ):
                raise ValueError(
                    "Kimi NVFP4 MegaMoE requires online updates and default initial slots for EPLB"
                )
            if (
                self.ep_size <= 1
                or self.ep_size != mapping.tp_size * mapping.cp_size
                or not mapping.enable_attention_dp
            ):
                raise ValueError(
                    "Kimi NVFP4 online EPLB requires attention DP and pure expert parallelism"
                )
            if config.num_slots is None or config.num_slots < num_experts:
                raise ValueError(f"online EPLB num_slots must cover all {num_experts} experts")
            slots = EplbSlots.from_config(
                config, layer_idx, num_experts, self.ep_size, self.ep_rank
            )
            pre_split_local_size = None
            if mapping.has_pp():
                from tensorrt_llm._torch.moe.fused_moe.moe_load_balancer import (
                    get_moe_load_balancer,
                )

                balancer = get_moe_load_balancer()
                if balancer is not None:
                    if not getattr(balancer, "_k31_pp_shm_split", False):
                        # On nodes hosting ranks from multiple PP stages (e.g. PP4xDEP9 across 9 trays),
                        # split the node-local shared_mpi_comm by pp_rank and namespace shm keys so
                        # HostMoeTensorSharer never collides or mixes layer IDs across PP stages.
                        balancer._k31_pre_split_local_size = int(
                            balancer.shared_mpi_comm.Get_size()
                        )
                        balancer.shared_mpi_comm = balancer.shared_mpi_comm.Split(
                            color=int(mapping.pp_rank), key=int(mapping.rank)
                        )
                        balancer.shared_memory_base_name = (
                            f"{balancer.shared_memory_base_name}_pp{int(mapping.pp_rank)}"
                        )
                        balancer._k31_pp_shm_split = True
                    pre_split_local_size = getattr(balancer, "_k31_pre_split_local_size", None)
            self.layer_load_balancer = EplbLayer.register(slots, top_k).balancer_layer
            sharer = self.layer_load_balancer.host_tensor_sharer
            if sharer is not None and sharer.local_size < self.ep_size:
                # GPU copy engines can read peer Grace DRAM mappings across the NVLink domain.
                from tensorrt_llm._torch.moe.fused_moe.moe_load_balancer import (
                    MoeLoadBalancer,
                    get_moe_load_balancer,
                )

                manager = get_moe_load_balancer()
                assert isinstance(manager, MoeLoadBalancer)
                manager.set_use_gpu_memcpy(True)
                self.layer_load_balancer.host_tensor_sharer = FabricHostWeights(sharer)
            elif (
                sharer is not None
                and mapping.has_pp()
                and pre_split_local_size is not None
                and sharer.local_size < pre_split_local_size
            ):
                # Co-located stages share one tmpfs quota. Their local EP ranks can map the
                # packed primary slots from disk and use the balancer's CPU copy workers.
                self.layer_load_balancer.host_tensor_sharer = LocalHostWeights(sharer)
            self.slots_per_rank = slots.local_slots
            self.slot_start = slots.slot_offset
            self.initial_local_expert_ids = list(slots.slot_experts)
            if self.layer_load_balancer.updates_enabled:
                self.layer_load_balancer.add_register_weight_fn(self._register_weight_slots, ())
            else:
                self.statistic_allreduce = None
                self._logical_ids = None

        # The streaming loader checks one slot per checkpoint entry, including online replicas.
        # The symmetric dispatch workspace also reserves the trailing hole on each short rank.
        self.expert_size_per_partition = len(self.initial_local_expert_ids)
        self._mega_nvfp4_loaded_slots: set[int] = set()
        self._context_pipeline = None
        self.comm = None
        self._tiled_decode_weights = False
        self._tiled_decode_slots: set[tuple[int, int]] = set()
        self._workspace: Optional[Nvfp4MegaMoeWorkspace] = None
        self._weight_cache: dict = {}
        self._wsf_e4: bool | None = None

        e_loc = self.slots_per_rank
        fc1_sf_flat = _pad_up(2 * intermediate_size, 128) * _pad_up(hidden_size // _SF_VEC, 4)
        fc2_sf_flat = _pad_up(hidden_size, 128) * _pad_up(intermediate_size // _SF_VEC, 4)
        self.mega_fc1_weight = nn.Parameter(
            torch.empty((e_loc, 2 * intermediate_size, hidden_size // 2), dtype=torch.uint8),
            requires_grad=False,
        )
        self.mega_fc1_weight_sf = nn.Parameter(
            torch.empty((e_loc, fc1_sf_flat), dtype=torch.uint8),
            requires_grad=False,
        )
        self.mega_fc2_weight = nn.Parameter(
            torch.empty((e_loc, hidden_size, intermediate_size // 2), dtype=torch.uint8),
            requires_grad=False,
        )
        self.mega_fc2_weight_sf = nn.Parameter(
            torch.empty((e_loc, fc2_sf_flat), dtype=torch.uint8),
            requires_grad=False,
        )
        self.fc1_alpha = nn.Parameter(
            torch.empty((e_loc,), dtype=torch.float32),
            requires_grad=False,
        )
        self.fc2_alpha = nn.Parameter(
            torch.empty((e_loc,), dtype=torch.float32),
            requires_grad=False,
        )
        self.fc1_norm_const = nn.Parameter(
            torch.ones((e_loc,), dtype=torch.float32),
            requires_grad=False,
        )

    def _finalize_weight_scales(self) -> None:
        """Choose one exact scale representation for all slots before exposing any pointers."""
        if self._wsf_e4 is not None:
            return
        fc1, fc2 = self.mega_fc1_weight_sf, self.mega_fc2_weight_sf
        padding = self.slots_per_rank - self.expert_size_per_partition
        live_fc1, live_fc2 = (fc1[:-padding], fc2[:-padding]) if padding else (fc1, fc2)
        if os.environ.get("TRTLLM_K31_NV_WSF_E4") != "0":
            eligible = _can_pack_wsf_e4(live_fc1) & _can_pack_wsf_e4(live_fc2)
        else:
            eligible = fc1.new_zeros((), dtype=torch.bool)
        if self.ep_size > 1:
            # Every expert is resident on at least one rank. A migration source must have the
            # same width as its destination even when the host and GPU partitions differ.
            import torch.distributed as dist

            group = _megamoe_ep_group(self.mapping)
            eligible = eligible.to(device="cuda", dtype=torch.int32)
            dist.all_reduce(eligible, op=dist.ReduceOp.MIN, group=group)
        wsf_e4 = bool(eligible)
        if wsf_e4:
            compact_fc1, compact_fc2 = _pack_wsf_e4(live_fc1), _pack_wsf_e4(live_fc2)
            if padding:
                compact_fc1 = F.pad(compact_fc1, (0, 0, 0, padding))
                compact_fc2 = F.pad(compact_fc2, (0, 0, 0, padding))
            self._weight_cache.clear()
            fc1.data, fc2.data = compact_fc1, compact_fc2
        self._wsf_e4 = wsf_e4

    def _should_sync_eplb_wait(self) -> bool:
        from ....ops.attention.dsa_prefill_share import disagg_role

        return (
            self.layer_load_balancer is not None
            and self.mapping.has_pp()
            and disagg_role() == "context"
            and self.layer_load_balancer.updates_enabled
            and isinstance(self.layer_load_balancer.host_tensor_sharer, FabricHostWeights)
        )

    def _register_weight_slots(self) -> None:
        # The engine invokes this after materialization and before the first graph or eager launch.
        self._finalize_weight_scales()
        from ....kernels.moe.eplb_counts import ExpertCountAllReduce
        from ....ops.attention.dsa_prefill_share import disagg_role
        from ....ops.moe.online_eplb import ENV_ASYNC_RELEASE, DecodeEplb, async_release_enabled
        from ...kernels.moe.dep_nvfp4_stage import store_routed_slots

        device = self.mega_fc1_weight.device
        self._sync_eplb_wait = self._should_sync_eplb_wait()
        if self._sync_eplb_wait:
            stream_key = "k31_pp_eplb_wait_stream"
            if stream_key not in self._model_attrs:
                self._model_attrs[stream_key] = torch.cuda.Stream(device=device)
            self._context_weight_wait = _ContextWeightWait(self._model_attrs[stream_key])
        key = "k31_nvfp4_eplb_workspace"
        if key not in self._model_attrs:
            prefill = self.ep_size in (2, 9) and disagg_role() == "context"
            reducer = ExpertCountAllReduce.try_create(
                _megamoe_ep_group(self.mapping), self.num_experts, device, prefill=prefill
            )
            capture = None
            if reducer is None:
                from tensorrt_llm._torch.distributed import AllReduce
                from tensorrt_llm.functional import AllReduceStrategy

                reducer = AllReduce(mapping=self.mapping, strategy=AllReduceStrategy.NCCL)
            elif not prefill:
                capture = (torch.cuda.Stream(device=device), torch.cuda.graph_pool_handle())
            ids = torch.full(
                (self._max_num_tokens, self.top_k), -1, dtype=torch.int32, device=device
            )
            self._model_attrs[key] = reducer, ids, capture
        self.statistic_allreduce, self._logical_ids, capture = self._model_attrs[key]
        self.layer_load_balancer.local_statistic_tensor = torch.empty(
            self.num_experts, dtype=torch.int32, device=device
        )
        if capture is not None:
            chain = None
            if async_release_enabled():
                chain = self._model_attrs.setdefault("k31_nvfp4_eplb_chain", [None])
                logger.info_once(
                    "Kimi K3.1 NVFP4 EPLB decode: CPU signal joined by the next layer "
                    f"({ENV_ASYNC_RELEASE})",
                    key="k31_nv_eplb_async_release",
                )
            self._decode_eplb = DecodeEplb(
                self.layer_load_balancer,
                self._logical_ids,
                self.ep_size * self.expert_size_per_partition,
                *capture,
                chain=chain,
                order=self.layer_idx,
                store_routed_slots=store_routed_slots,
            )
        for name, parameter in self.named_parameters(recurse=False):
            weight = parameter.detach()
            if not isinstance(self.layer_load_balancer.host_tensor_sharer, FabricHostWeights):
                self.layer_load_balancer.make_tensor_host_accessible(weight)
                parameter.data = weight
            for slot in range(self.expert_size_per_partition):
                self.layer_load_balancer.register_weight_slot(slot, name, weight[slot])
        self._weight_cache.clear()

    def share_expert_weights(self, host_buffer: torch.Tensor | None = None) -> None:
        """Publish finalized primary slots before any placement change or graph capture."""
        from mpi4py import MPI

        from tensorrt_llm._utils import mpi_comm

        self._finalize_weight_scales()
        if not self.layer_load_balancer.updates_enabled:
            return
        sharer = self.layer_load_balancer.host_tensor_sharer
        primary = range(
            self.ep_rank * self.num_experts // self.ep_size,
            (self.ep_rank + 1) * self.num_experts // self.ep_size,
        )
        planes = {name: param.detach() for name, param in self.named_parameters(recurse=False)}
        if isinstance(sharer, LocalHostWeights):
            sharer.publish(primary, planes)
            return
        if isinstance(sharer, FabricHostWeights):
            comm = mpi_comm()
            if comm.Get_size() != self.ep_size:
                from tensorrt_llm._torch.distributed.mnnvl_memory import ProcessGroupComm

                comm = ProcessGroupComm(_megamoe_ep_group(self.mapping))
            sharer.publish(comm, primary, planes)
            return

        comm = sharer.shared_mpi_comm
        host = range(sharer.expert_start, sharer.expert_end)
        sources, destinations = zip(*comm.allgather((primary, host)), strict=True)
        send = _transfer_rows(primary, destinations)
        recv = _transfer_rows(host, sources)
        if host_buffer is None:
            host_buffer = torch.empty(0, dtype=torch.uint8, device="cpu")
        for name, rows in _shared_weight_planes(sharer, planes):
            src = planes[name][: len(primary)]
            if src.device.type != "cpu":
                if host_buffer.numel() < src.nbytes:
                    host_buffer.set_(host_buffer.new_empty((src.nbytes,)))
                staged = host_buffer[: src.nbytes].view(src.dtype).view(src.shape)
                staged.copy_(src)
                src = staged
            dst = (
                rows
                if rows.is_contiguous()
                else torch.empty_like(rows, memory_format=torch.contiguous_format)
            )
            # Offsets in bytes can exceed MPI's signed int even for a single tray.
            row_type = MPI.BYTE.Create_contiguous(planes[name][0].nbytes)
            row_type.Commit()
            try:
                comm.Alltoallv([src.numpy(), send, row_type], [dst.numpy(), recv, row_type])
            finally:
                row_type.Free()
            if dst is not rows:
                rows.copy_(dst)

    def cache_derived_state(self) -> None:
        self._finalize_weight_scales()
        from ....ops.attention.dsa_prefill_share import disagg_role

        packed_scale_workspace = (
            self._wsf_e4 is True
            and (self.hidden_size, self.intermediate_size, self.top_k) == (3584, 3072, 16)
            and self.layer_load_balancer is None
            and (
                (
                    self._overlap_shared_expert
                    and self.mapping.pp_size == 4
                    and (self.ep_size, self.slots_per_rank, self._max_num_tokens) == (4, 224, 8192)
                )
                or (
                    self.mapping.pp_size == 1
                    and (
                        (
                            (self.ep_size, self.slots_per_rank) == (28, 32)
                            and self._max_num_tokens in (60, 72, 80, 84, 96)
                        )
                        or (
                            (self.ep_size, self.slots_per_rank) in ((32, 28), (40, 23))
                            and self._max_num_tokens in (60, 72, 78, 84, 96)
                            and os.environ.get(EP32_MOE_N128_ENV) == "1"
                        )
                    )
                    and self._max_num_tokens <= one_round_max_tokens()
                    and disagg_role() == "generation"
                )
            )
        )
        key = (
            "k31_nvfp4_megamoe_ws_shared" if self._overlap_shared_expert else "k31_nvfp4_megamoe_ws"
        )
        if packed_scale_workspace:
            # The MMA tile determines the routed workspace layout.
            key += "_packed_scales"
        if key not in self._model_attrs:
            pg = _megamoe_ep_group(self.mapping) if self.ep_size > 1 else None
            self._model_attrs[key] = build_nvfp4_megamoe_workspace(
                pg,
                self.ep_rank,
                self.ep_size,
                self.slots_per_rank,
                self.hidden_size,
                self.intermediate_size,
                self.top_k,
                8192 if self._split_wide_step else self._max_num_tokens,
                self.mega_fc1_weight.device,
                situ=self.caps,
                zero_eplb=self.layer_load_balancer is None,
                pp_size=self.mapping.pp_size,
                overlap_shared_expert=self._overlap_shared_expert,
                online_eplb=self._online_eplb,
                allow_weight_panels=True,
                packed_scale_workspace=packed_scale_workspace,
                wide_shared_verify=self.wide_shared_verify,
            )
        ws = self._model_attrs[key]
        if (
            self._wsf_e4
            and ws.buckets[-1].wsf_e4_tactic.weight_panels
            and not self._tiled_decode_weights
        ):
            tiled_slots = getattr(self, "_tiled_decode_slots", None)
            if tiled_slots is None:
                tiled_slots = set()
                self._tiled_decode_slots = tiled_slots
            weights = (self.mega_fc1_weight, self.mega_fc2_weight)
            scratch = weights[0].new_empty(max(plane[0].numel() for plane in weights))
            for plane_idx, plane in enumerate(weights):
                for expert_idx, expert in enumerate(plane.unbind()):
                    slot_key = (plane_idx, expert_idx)
                    if slot_key in tiled_slots:
                        continue
                    dep24_expert_weight_panels(expert, scratch)
                    tiled_slots.add(slot_key)
            self._tiled_decode_weights = True
        if ws.buckets[-1].tactic.shared_expert_clusters:
            self.shared_overlap_min_rows = (
                8128
                if self.ep_size == 8 or self.layer_load_balancer is None
                else ws.chunk_tokens + 1
            )
        precompile_workspace(
            ws,
            self.mega_fc1_weight,
            self.mega_fc1_weight_sf,
            self.mega_fc2_weight,
            self.mega_fc2_weight_sf,
            self.fc1_alpha,
            self.fc2_alpha,
            self.fc1_norm_const,
        )
        if self._wsf_e4 and ws.wide_shared_bucket is not None:
            from ..common.jit_prewarm import prewarm_dep24_wide_shared_verify

            prewarm_dep24_wide_shared_verify(ws, self)
        self._workspace = ws
        self._context_consume_norm = (
            self._overlap_shared_expert
            and self._max_num_tokens == 8192
            and self.ep_size in (6, 7, 8, 10)
            and self._padded_ep_size == (self.ep_size if 896 % self.ep_size else 0)
            and self.layer_load_balancer is None
            and self._wsf_e4
            and ws.buckets[-1].wsf_e4_tactic.prefill_k96
            and ws.wide_step_tokens == ws.buckets[-1].max_tokens == 8192
            and self.shared_overlap_min_rows == 8128
        )

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ) -> None:
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )
        replaced = {
            idx
            for idx, name in enumerate(("mega_fc1_weight", "mega_fc2_weight"))
            if prefix + name in state_dict
        }
        if replaced:
            self._tiled_decode_weights = False
            # A partial refit leaves the other plane in panel order.
            self._tiled_decode_slots = {
                key for key in getattr(self, "_tiled_decode_slots", ()) if key[0] not in replaced
            }
            self._workspace = None
            self._context_consume_norm = False
            weight_cache = getattr(self, "_weight_cache", None)
            if weight_cache is not None:
                weight_cache.clear()

    def run_normalized_context(
        self,
        x: torch.Tensor,
        router_logits: torch.Tensor,
        max_rows: int,
        norm: nn.Module,
        expert_ready_event: torch.cuda.Event,
    ) -> torch.Tensor:
        # The native reduction writes every row to the symmetric bucket. Consume its live
        # prefix on the producer stream before the next layer can reuse that storage.
        result = self._run_chunk(
            x.contiguous(),
            router_logits.contiguous(),
            max_rows,
            expert_ready_event=expert_ready_event,
        )
        return flashinfer_rmsnorm(result, norm.weight, norm.variance_epsilon)

    def _run_chunk(
        self,
        x: torch.Tensor,
        router_logits: torch.Tensor,
        chunk_max_rows: int,
        real_rows: Optional[torch.Tensor] = None,
        *,
        output: Optional[torch.Tensor] = None,
        first: bool = True,
        last: bool = True,
        prepared_bucket=None,
        expert_ready_event: Optional[torch.cuda.Event] = None,
    ) -> torch.Tensor:
        if self._workspace is None:
            self.cache_derived_state()
        ws = self._workspace
        bucket = select_bucket(ws, chunk_max_rows)
        rows = x.shape[0]
        balancer = self.layer_load_balancer
        decode = self._decode_eplb if first and last and chunk_max_rows <= 512 else None
        stage_bucket = bucket
        if (
            expert_ready_event is not None
            and prepared_bucket is bucket
            and ws.wide_shared_bucket is not None
            and bucket.max_tokens == ws.wide_shared_bucket.max_tokens
            and self._wsf_e4
        ):
            expert_ready_event.record()
            expert_ready_event = None
            bucket = (
                ws.wide_full_shared_bucket
                if chunk_max_rows == 216 and ws.wide_full_shared_bucket is not None
                else ws.wide_shared_bucket
            )
        if balancer is not None:
            if first and self._sync_eplb_wait and not torch.cuda.is_current_stream_capturing():
                enabled = _start_context_weight_wait(
                    balancer, decode, x.device, self._context_weight_wait
                )
            elif decode is not None:
                enabled = decode.start()
            elif first:
                balancer.start_wait_gpu_stage()
            if self._logical_ids is None:
                key = "k31_nvfp4_eplb_logical_ids"
                if key not in self._model_attrs:
                    self._model_attrs[key] = torch.full(
                        (self._max_num_tokens, self.top_k),
                        -1,
                        dtype=torch.int32,
                        device=x.device,
                    )
                self._logical_ids = self._model_attrs[key]
            stage_bucket = bucket._replace(topk_idx=self._logical_ids[: bucket.max_tokens])
        if prepared_bucket is not None:
            assert stage_bucket is prepared_bucket and balancer is None
        else:
            stage_route_and_nvfp4(
                router_logits,
                self._bias(),
                self.routed_scaling_factor,
                x,
                stage_bucket,
                real_rows=real_rows,
                use_pdl=True,
                padded_ep_size=self._padded_ep_size,
            )
        ids = stage_bucket.topk_idx[:rows]
        if rows > 0:
            capture = get_active_route_capture()
            record_live = (
                balancer is None
                and self.ep_size in (20, 24, 28, 40)
                and ExpertStatistic.should_record()
            )
            if self._padded_ep_size and (capture is not None or record_live):
                # Diagnostics use checkpoint IDs. Subtract one hole for each preceding short rank.
                owner = ids // self.slots_per_rank
                ids = ids - (owner - self.num_experts % self.ep_size).clamp_min(0)
            if capture is not None:
                capture.capture(self.layer_idx, ids.to(torch.int32), 0)
            if record_live:
                ids = ids[ids[:, 0] >= 0]
            record_expert_statistic(self.layer_idx, self.num_experts, ids)
        if decode is not None:
            decode.route(ids, bucket.topk_idx, enabled, self.statistic_allreduce)
        elif balancer is not None:
            if first:
                balancer.done_wait_gpu_stage()
            if balancer.updates_enabled:
                balancer.update_statistic_with_local_ids(ids, first, last, self.statistic_allreduce)
            slots = balancer.route(ids, offset_by_ep_rank=True)
            store_routed_slots(
                slots, bucket.topk_idx, self.ep_size * self.expert_size_per_partition
            )
            if balancer.updates_enabled:
                # Both the histogram and the persistent expert kernel can wait for peers
                # on device. Launch them in the same order on every rank.
                balancer.wait_for_statistic_allreduce()
        if expert_ready_event is not None:
            expert_ready_event.record()
        result = run_bucket(
            ws,
            bucket,
            self.mega_fc1_weight,
            self.mega_fc1_weight_sf,
            self.mega_fc2_weight,
            self.mega_fc2_weight_sf,
            self.fc1_alpha,
            self.fc2_alpha,
            self.fc1_norm_const,
            self._weight_cache,
            rows,
            output=output,
        )
        if decode is not None:
            decode.release()
        elif balancer is not None and last:
            balancer.start_set_cpu_stage()
            balancer.done_set_cpu_stage()
        return result

    def router_scratch(self) -> torch.Tensor | None:
        """Per-launch storage shared across buckets, available before the expert GEMM."""
        return self._workspace.buckets[-1].tmp_buffer if self._workspace is not None else None

    def can_overlap_wide_verify(self, rows: int, counts: Optional[list[int]]) -> bool:
        ws = self._workspace
        return (
            ws is not None
            and ws.wide_shared_bucket is not None
            and self._wsf_e4
            and (rows in (204, 210) or (rows == 216 and ws.wide_full_shared_bucket is not None))
            and rows <= ws.wide_shared_bucket.max_tokens
            and (ws.wide_shared_bucket.max_tokens != 210 or rows == 210)
            and counts is not None
            and len(counts) == ws.ep_size
            and all(n == rows for n in counts)
        )

    def decode_staging(self, rows, counts):
        ws = self._workspace
        maximum = max(counts) if counts is not None else rows
        if (
            ws is None
            or self.layer_load_balancer is not None
            or self.hidden_size != 3584
            or self.num_experts != 896
            or self.top_k != 16
            or maximum > min(512, ws.chunk_tokens)
        ):
            return None
        bucket = select_bucket(ws, maximum)
        if (
            bucket.max_tokens < rows
            or bucket.activation.shape != (bucket.max_tokens, 3584 // 2)
            or bucket.activation_sf.shape != (bucket.max_tokens, 3584 // 16)
            or bucket.topk_idx.shape != (bucket.max_tokens, 16)
            or bucket.topk_weights.shape != (bucket.max_tokens, 16)
        ):
            return None
        return bucket, self._model_attrs.get(REAL_ROWS_KEY)

    def stage_projection(self, data, plan, *, route):
        bucket, live = plan
        dep24_stage_part(
            data,
            self._bias(),
            self.routed_scaling_factor,
            bucket,
            live,
            self._padded_ep_size,
            route=route,
        )

    def forward(
        self,
        x: torch.Tensor,
        router_logits: torch.Tensor,
        all_rank_num_tokens: Optional[list[int]] = None,
        *,
        expert_ready_event: Optional[torch.cuda.Event] = None,
        prepared_bucket=None,
    ) -> torch.Tensor:
        if self._padded_ep_size == 40:
            if all_rank_num_tokens is not None and len(all_rank_num_tokens) != 40:
                raise ValueError("DEP40 expert token counts must describe all 40 ranks")
            if x.shape[0] > self._max_num_tokens or (
                all_rank_num_tokens is not None and max(all_rank_num_tokens) > self._max_num_tokens
            ):
                raise ValueError("DEP40 token rows exceed the frozen verification workspace")
        if self._workspace is None:
            self.cache_derived_state()
        ws = self._workspace
        x = x.contiguous()
        router_logits = router_logits.contiguous()
        rows = x.shape[0]
        max_rows = max(all_rank_num_tokens) if all_rank_num_tokens is not None else rows
        if self._padded_ep_size == 40 and all_rank_num_tokens is None:
            # Each rank must enter the same collective rung when global counts are absent.
            max_rows = self._max_num_tokens
        if max_rows <= ws.chunk_tokens:
            real_rows = self._model_attrs.get(REAL_ROWS_KEY) if max_rows <= 512 else None
            return self._run_chunk(
                x,
                router_logits,
                max_rows,
                real_rows=real_rows,
                prepared_bucket=prepared_bucket,
                **(
                    {"expert_ready_event": expert_ready_event}
                    if expert_ready_event is not None
                    else {}
                ),
            )

        out = torch.empty_like(x)
        if ws.wide_steps:
            # TRTLLM_K31_NV_CTX_MOE_RING: every step over chunk_tokens rows, in widest-bucket chunks.
            chunk = ws.buckets[-1].max_tokens
        else:
            # Use the wide ring bucket whenever the step fits in a single wide launch
            # (e.g., 4097..8192 rows on EP9, avoiding a 2-chunk 4096+4096 fallback when
            # all DP ranks schedule 8130..8191 tokens) or matches an exact wide-step multiple.
            use_wide = (
                ws.wide_step_tokens > ws.chunk_tokens
                and max_rows >= self.shared_overlap_min_rows
                and (
                    self._split_wide_step
                    or max_rows == ws.wide_step_tokens
                    or max_rows <= ws.buckets[-1].max_tokens
                )
            )
            chunk = ws.buckets[-1].max_tokens if use_wide else ws.chunk_tokens
        for start in range(0, max_rows, chunk):
            end = min(start + chunk, max_rows)
            my_start = min(start, rows)
            my_end = min(end, rows)
            chunk_max = end - start
            dst = out[my_start:my_end]
            # The separate BF16 reduction writes every bucket row, including padding.
            direct = dst.shape[0] == chunk
            y = self._run_chunk(
                x[my_start:my_end],
                router_logits[my_start:my_end],
                chunk_max,
                output=dst if direct else None,
                first=start == 0,
                last=end == max_rows,
                **(
                    {"expert_ready_event": expert_ready_event}
                    if expert_ready_event is not None and start == 0
                    else {}
                ),
            )
            if my_end > my_start and not direct:
                dst.copy_(y)
        return out

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Expert weights of adaptive EPLB in MNNVL memory, and the copies between ranks.

After loading, every balanced layer's slot planes (backend parameters whose leading axis is the
local slot) move into one MNNVL block per layer that every EP rank maps. An install copies experts
from peers as one batch on the copy engines, overlapping the forward's kernels.
"""

from __future__ import annotations

import functools
import math
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from types import ModuleType
from typing import TYPE_CHECKING, Protocol

import torch

from tensorrt_llm._torch.distributed.mnnvl_memory import EpMnnvlMemory, MnnvlMemory
from tensorrt_llm.logger import logger
from tensorrt_llm.math_utils import pad_up

from ..impl_base import MoEImplBase

if TYPE_CHECKING:
    from tensorrt_llm.mapping import Mapping as ParallelMapping

    from .balancer import AdaptiveMoeLayerLoadBalancer

MIN_PLANE_ALIGNMENT = 512
"""int: Least byte alignment of a plane's start: the block size of the MNNVL allocator."""


@dataclass(frozen=True)
class SlotPlane:
    """A backend parameter whose leading axis is the local slot; it starts on ``alignment`` bytes."""

    name: str
    shape: tuple[int, ...]
    stride: tuple[int, ...]
    dtype: torch.dtype
    alignment: int

    @property
    def slots(self) -> int:
        return self.shape[0]

    @property
    def slot_bytes(self) -> int:
        """Bytes from one slot's row to the next."""
        return self.stride[0] * self.dtype.itemsize


class LayerBlockLayout:
    """Byte ``offsets`` of one layer's slot planes in its block, each aligned, and the block size."""

    def __init__(
        self,
        planes: Sequence[SlotPlane],
        slots: int,
        *,
        min_alignment: int = MIN_PLANE_ALIGNMENT,
    ) -> None:
        self.planes = tuple(planes)
        self.slots = int(slots)
        self.offsets: dict[str, int] = {}
        cursor = 0
        for plane in self.planes:
            alignment = math.lcm(plane.alignment, min_alignment)
            cursor = pad_up(cursor, alignment)
            self.offsets[plane.name] = cursor
            cursor += self.slots * plane.slot_bytes
        self.nbytes = pad_up(cursor, min_alignment)

    @property
    def expert_bytes(self) -> int:
        """Bytes of one slot over all planes: what one expert copy moves."""
        return sum(plane.slot_bytes for plane in self.planes)

    def signature(self) -> tuple[int, int, tuple[tuple[str, int, int], ...]]:
        """A description of the layout that compares equal on ranks with the same blocks."""
        planes = tuple((p.name, p.slot_bytes, self.offsets[p.name]) for p in self.planes)
        return self.slots, self.nbytes, planes


@functools.cache
def _batch_attributes() -> tuple[ModuleType, list[object]]:
    """The CUDA runtime bindings and batched-copy attributes; needs the CUDA 13 bindings
    (``cuda-python>=13``, as ``requirements.txt`` pins), whose ``cudaMemcpyBatchAsync`` has no
    ``failIdx`` and returns the error alone, as :func:`_copy_batch` unpacks it."""
    try:
        from cuda.bindings import runtime as cudart

        cudart.cudaMemcpyBatchAsync
    except (ImportError, AttributeError) as exc:
        raise RuntimeError(
            "adaptive EPLB copies experts with cudaMemcpyBatchAsync, which needs the CUDA 13 "
            f"bindings (cuda-python>=13): {exc}"
        ) from exc
    attributes = cudart.cudaMemcpyAttributes()
    attributes.srcAccessOrder = cudart.cudaMemcpySrcAccessOrder.cudaMemcpySrcAccessOrderStream
    attributes.flags = cudart.cudaMemcpyFlags.cudaMemcpyFlagPreferOverlapWithCompute
    return cudart, [attributes]


def _copy_batch(
    dst: list[int], src: list[int], sizes: list[int], stream: torch.cuda.Stream
) -> None:
    """One ``cudaMemcpyBatchAsync`` on ``stream``, after its earlier work, on the copy engines."""
    cudart, attributes = _batch_attributes()
    (error,) = cudart.cudaMemcpyBatchAsync(
        dst, src, sizes, len(dst), attributes, [0], 1, stream.cuda_stream
    )
    if error != cudart.cudaError_t.cudaSuccess:
        raise RuntimeError(f"cudaMemcpyBatchAsync of {len(dst)} copies failed: {error}")


def dedicated_copy_stream(device: torch.device) -> torch.cuda.Stream:
    """Process-lifetime private copy stream per device, isolated from compute-stream pools."""
    from tensorrt_llm._torch.modules.multi_stream_utils import private_stream

    index = device.index if device.index is not None else torch.cuda.current_device()
    return private_stream(index, "adaptive_eplb_copy")


class PeerSlotTransport:
    """Copies experts from a peer rank's layer block into this rank's slots.

    The blocks are ``memory`` of the MoE EP group of ``mapping``; ``copy_batch`` issues the byte
    copies of one batch on a stream.
    """

    def __init__(
        self,
        mapping: ParallelMapping,
        *,
        memory: type[MnnvlMemory] = EpMnnvlMemory,
        copy_batch: Callable[[list[int], list[int], list[int], torch.cuda.Stream], None] = (
            _copy_batch
        ),
    ) -> None:
        self._comm = memory.get_comm(mapping)
        self.ep_rank = self._comm.Get_rank()
        self.ep_size = self._comm.Get_size()
        self._mapping = mapping
        self._memory = memory
        self._copy_batch = copy_batch
        self._blocks: list[MnnvlMemory] = []
        self._layouts: dict[int, LayerBlockLayout] = {}
        self._plane_rows: dict[int, dict[str, torch.Tensor]] = {}
        self._addresses: dict[int, tuple[tuple[tuple[int, ...], int], ...]] = {}
        self._pending_reservation: Callable[[], None] | None = None

    def add_layer(self, layer: int, layout: LayerBlockLayout) -> MnnvlMemory:
        """Allocate one layer's block on every rank and map them all; collective over EP.

        Raises ``ValueError`` when a rank lays the block out differently.
        """
        self.agree_layout(layer, layout)
        return self.map_layer(layer, layout)

    def agree_layout(
        self, layer: int, layout: LayerBlockLayout, failure: str | None = None
    ) -> None:
        """Exchange the layout of ``layer``'s block with every rank; collective over EP.

        ``failure`` is this rank's failure since its previous collective over EP (migrating the
        layer before), which the exchange carries: every rank raises ``RuntimeError`` when any rank
        has one, and ``ValueError`` when a rank lays the block out differently.
        """
        signature = layout.signature()
        try:
            views = self._comm.allgather((signature, failure))
            failed = [f"rank {r}: {error}" for r, (_, error) in enumerate(views) if error]
            if failed:
                raise RuntimeError(f"adaptive EPLB weight migration failed: {'; '.join(failed)}")
            differ = [r for r, (theirs, _) in enumerate(views) if theirs != signature]
            if differ:
                raise ValueError(
                    f"layer {layer}: ranks {differ} lay out the block differently from rank "
                    f"{self.ep_rank}, which has {signature}"
                )
        except BaseException:
            self.rollback_reservation()
            raise

    def map_layer(self, layer: int, layout: LayerBlockLayout) -> MnnvlMemory:
        """Allocate ``layer``'s block (:meth:`agree_layout` first) on every rank and map them all.

        Collective over EP until the ranks' handles are exchanged; a failure after that, in mapping
        the peers' handles, raises on this rank alone, for the caller to vote.
        """
        try:
            block = self._memory(self._mapping, layout.nbytes)
        except BaseException:
            self.rollback_reservation()
            raise
        self._pending_reservation = None
        self._blocks.append(block)
        rows_by_rank = block.as_torch_strided_tensor(torch.uint8)
        table = {}
        addresses = []
        for plane in layout.planes:
            start = layout.offsets[plane.name]
            rows = rows_by_rank[:, start : start + layout.slots * plane.slot_bytes]
            table[plane.name] = rows.unflatten(1, (layout.slots, plane.slot_bytes))
            addresses.append((tuple(row.data_ptr() for row in rows), plane.slot_bytes))
        self._plane_rows[layer] = table
        self._addresses[layer] = tuple(addresses)
        self._layouts[layer] = layout
        return block

    def rollback_reservation(self) -> None:
        """Free an address reservation made by :meth:`reserve_layer` before a block claimed it."""
        pending = getattr(self, "_pending_reservation", None)
        self._pending_reservation = None
        if pending is not None:
            pending()

    def reserve_layer(self, layout: LayerBlockLayout) -> None:
        """Reserve the address range ``layout``'s block maps into as ``open_mnnvl_memory`` would
        (which then reserves none), before the layout exchange that votes its failure."""
        self.rollback_reservation()
        memory = self._memory
        if not hasattr(memory, "new_mnnvl_memory_address"):  # a memory without address ranges
            return
        memory.initialize()
        size = pad_up(layout.nbytes, memory.get_allocation_granularity(torch.cuda.current_device()))
        if memory._address_window_fits(size, self.ep_size):
            return
        attrs = (
            "current_start_address",
            "current_rank_stride",
            "current_mem_offset",
            "current_address_comm_size",
        )
        prev = (
            tuple(getattr(memory, k) for k in attrs)
            if all(hasattr(memory, k) for k in attrs)
            else None
        )
        memory.new_mnnvl_memory_address(self._mapping, size)
        if prev is None:
            return
        reserved = int(memory.current_start_address)
        span = int(self.ep_size * memory.current_rank_stride)

        def rollback() -> None:
            refs = getattr(memory, "address_refcnt", {})
            if not reserved or refs.get(reserved):
                return
            from tensorrt_llm._torch.distributed import mnnvl_memory as mnnvl

            # The previous window's last owner may have exited during setup.
            if (
                memory.current_start_address == reserved
                and prev[0] != reserved
                and refs.get(prev[0])
            ):
                for k, v in zip(attrs, prev):
                    setattr(memory, k, v)
            try:
                mnnvl._free_address_window(memory, reserved, span)
            except Exception as error:  # noqa: BLE001 - cleanup must not mask start-up error
                logger.warning(f"cuMemAddressFree failed rolling back MNNVL reservation: {error}")

        self._pending_reservation = rollback

    def allgather(self, value: object) -> list[object]:
        """Every rank's ``value``, by rank; collective over the EP group."""
        return self._comm.allgather(value)

    def expert_bytes(self, layer: int) -> int:
        """Bytes one expert copy of ``layer`` moves."""
        return self._layouts[layer].expert_bytes

    def local_planes(self, layer: int) -> dict[str, torch.Tensor]:
        """Plane name to this rank's rows, ``uint8 [slots, slot_bytes]``."""
        return {name: rows[self.ep_rank] for name, rows in self._plane_rows[layer].items()}

    def copy(
        self,
        experts: Iterable[tuple[int, int, int, int]],
        stream: torch.cuda.Stream,
        start: torch.cuda.Event,
        end: torch.cuda.Event,
    ) -> None:
        """Copy ``(layer, dst_local_slot, src_rank, src_local_slot)`` experts as one batch on
        ``stream`` between ``start`` and ``end``; neither side may be touched until ``end``."""
        dst = []
        src = []
        sizes = []
        for layer, dst_local_slot, src_rank, src_local_slot in experts:
            for bases, slot_bytes in self._addresses[layer]:
                dst.append(bases[self.ep_rank] + dst_local_slot * slot_bytes)
                src.append(bases[src_rank] + src_local_slot * slot_bytes)
                sizes.append(slot_bytes)
        start.record(stream)
        if dst:
            self._copy_batch(dst, src, sizes, stream)
        end.record(stream)


class AdaptiveEplbBackend(Protocol):
    """Protocol of a MoE backend whose capabilities include ``supports_adaptive_eplb``."""

    slot_id_dtype: torch.dtype
    adaptive_eplb_block: object

    def slot_weight_planes(self) -> list[tuple[str, int]]: ...
    def get_parameter(self, target: str) -> torch.nn.Parameter: ...
    def decode_calibration_identity(self, tokens: list[int]) -> dict: ...
    def route_staging(self, num_tokens: int, top_k: int, device: torch.device) -> object | None: ...
    def serve_home_slots(self) -> None: ...
    def check_weights_movable(self) -> None: ...
    def decode_time_model(self, expert_bytes: int, rates: tuple, *, tile_rows: int) -> dict: ...
    def max_sm_clock_mhz(self) -> int: ...
    def prepare_time_decode_steps(self, tokens: int, sm_clock_mhz: int) -> Callable: ...


class AdaptiveEplbModule(torch.nn.Module):
    """Base of a module that is a layer's :class:`AdaptiveEplbBackend` without being a
    ``MoEImplBase`` (Kimi K3.1's sm_107 dep16 target), and home of the shared MegaMoE decode
    calibration helpers."""

    def _decode_time_geometry(self) -> tuple[int, int]:
        raise NotImplementedError

    @staticmethod
    def decode_time_model_from_geometry(
        hidden_size: int, inner_size: int, expert_bytes: int, rates: tuple, *, tile_rows: int
    ) -> dict[str, float]:
        bandwidth, peak = rates
        row_us = 2.0 * int(hidden_size) * int(inner_size) / peak * 1e6
        return dict(
            per_active_slot_us=expert_bytes / bandwidth * 1e6,
            per_extra_tile_us=tile_rows * row_us,
            per_row_us=row_us,
            hot_slot_extra_tile_us=tile_rows / 2 * row_us,
            scale=1.0,
            tile_rows=int(tile_rows),
        )

    def decode_time_model(self, expert_bytes: int, rates: tuple, *, tile_rows: int) -> dict:
        return self.decode_time_model_from_geometry(
            *self._decode_time_geometry(), expert_bytes, rates, tile_rows=tile_rows
        )

    @staticmethod
    def max_sm_clock_mhz(device_uuid: Callable[[int], str] | None = None) -> int:
        import pynvml

        if device_uuid is None:
            from tensorrt_llm._torch.utils import get_device_uuid as device_uuid
        pynvml.nvmlInit()
        try:
            handle = pynvml.nvmlDeviceGetHandleByUUID(device_uuid(torch.cuda.current_device()))
            return pynvml.nvmlDeviceGetMaxClockInfo(handle, pynvml.NVML_CLOCK_SM)
        finally:
            pynvml.nvmlShutdown()

    @staticmethod
    def run_calibration_launch(
        stage_step: Callable,
        step: Callable,
        agree: Callable | None = None,
        *,
        on_error: Callable | None = None,
        before_enqueue: Callable | None = None,
    ) -> None:
        """Stage one calibration step and enqueue its kernel; when ``agree`` is given (pass-0
        probes), vote once via ``megamoe_before_enqueue`` so no rank enters the kernel alone."""
        try:
            try:
                enqueue = stage_step(step)
            except Exception as error:  # noqa: BLE001 - voted when agree is given
                if agree is not None:
                    agree(error)
                raise
            if agree is None:
                enqueue()
                return
            if before_enqueue is None:
                from tensorrt_llm._torch.moe.custom_ops.cute_dsl_megamoe_custom_op import (
                    megamoe_before_enqueue as before_enqueue,
                )
            voted = []
            vote = lambda err=None: None if voted else (voted.append(1), agree(err))  # noqa: E731
            try:
                with before_enqueue(vote):
                    enqueue()
            except Exception as error:  # noqa: BLE001 - a failure before the enqueue is voted
                vote(error)
                raise
            vote(None)
        except BaseException:
            if on_error is not None:
                on_error()
            raise

    @classmethod
    def make_decode_step_timer(
        cls,
        tokens: int,
        sm_clock_mhz: int,
        hidden_size: int,
        top_k: int,
        ep_rank: int,
        make_stage: Callable,
        *,
        before_enqueue: Callable | None = None,
        perf_counter: Callable[[], float] = time.perf_counter,
        torch_mod: object = torch,
    ) -> Callable:
        """Prepare seeded bf16 inputs and return ``time_steps(steps, *, warmup, iters, agree=None,
        probes=None)``: only ``probes`` vote via ``agree`` (plus one sync vote once they drain);
        ``host_us`` calibration and ``warmup + iters`` timed launches run with ``agree=None``."""
        device = torch_mod.device("cuda", torch_mod.cuda.current_device())
        tokens, top_k = int(tokens), int(top_k)
        gen = torch_mod.Generator(device=device)
        gen.manual_seed(int(ep_rank))
        x = torch_mod.randn(
            (tokens, int(hidden_size)), generator=gen, device=device, dtype=torch_mod.bfloat16
        )
        scales = torch_mod.full(
            (tokens, top_k), 1.0 / top_k, dtype=torch_mod.float32, device=device
        )
        stage_step, on_error = make_stage(tokens, x, scales)

        def launch(step: Callable, agree: Callable | None = None) -> None:
            cls.run_calibration_launch(
                stage_step, step, agree, on_error=on_error, before_enqueue=before_enqueue
            )

        @torch_mod.inference_mode()
        def time_steps(steps, *, warmup, iters, agree=None, probes=None):
            if probes is not None:
                for step in probes:
                    launch(step, agree)
                sync_error = None
                try:
                    torch_mod.cuda.synchronize()
                except Exception as error:  # noqa: BLE001 - voted before unvoted launches start
                    sync_error = error
                if agree is not None:
                    agree(sync_error)
                if sync_error is not None:
                    raise sync_error
            else:
                launch(steps[0], None)
                torch_mod.cuda.synchronize()
            start = perf_counter()
            for _ in range(warmup + iters):
                launch(steps[0], None)
            host_us = (perf_counter() - start) * 1e6 / (warmup + iters)
            torch_mod.cuda.synchronize()
            cycles = int(2 * host_us * (warmup + iters) * sm_clock_mhz)
            events = []
            for step in steps:
                begin = torch_mod.cuda.Event(enable_timing=True)
                end = torch_mod.cuda.Event(enable_timing=True)
                torch_mod.cuda._sleep(cycles)
                for _ in range(warmup):
                    launch(step, None)
                begin.record()
                for _ in range(iters):
                    launch(step, None)
                end.record()
                events.append((begin, end))
            torch_mod.cuda.synchronize()
            return [a.elapsed_time(b) * 1e3 / iters for a, b in events], host_us

        return time_steps

    def prepare_time_decode_steps(self, tokens: int, sm_clock_mhz: int) -> Callable:
        hidden, top_k, ep_rank, perf_counter, torch_mod = self._calibration_geometry()
        return self.make_decode_step_timer(
            tokens,
            sm_clock_mhz,
            hidden,
            top_k,
            ep_rank,
            self._calibration_stage,
            perf_counter=perf_counter,
            torch_mod=torch_mod,
        )


def _plan_layer(layer: int, backend: AdaptiveEplbBackend) -> LayerBlockLayout:
    backend.check_weights_movable()
    planes = []
    for name, alignment in backend.slot_weight_planes():
        param = backend.get_parameter(name)
        nbytes = param.numel() * param.element_size()
        if (
            not param.is_contiguous()
            or param.storage_offset() != 0
            or param.untyped_storage().nbytes() != nbytes
        ):
            raise ValueError(
                f"MoE layer {layer}, plane {name!r}: the parameter is not alone in one "
                "contiguous storage"
            )
        planes.append(
            SlotPlane(name, tuple(param.shape), tuple(param.stride()), param.dtype, alignment)
        )
    slots = {plane.slots for plane in planes}
    if len(slots) != 1:
        raise ValueError(f"MoE layer {layer}: the slot planes disagree on the slots: {slots}")
    return LayerBlockLayout(planes, slots.pop())


def migrate_backend_weights(
    backends: Mapping[int, AdaptiveEplbBackend],
    transport: PeerSlotTransport,
    device: torch.device,
    failure: str | None = None,
) -> int:
    """Move every layer's slot planes into a block of ``transport``; collective over EP. Unclaimed
    MNNVL address reservations roll back on failure; returns the bytes moved on this rank."""
    plans: dict[int, LayerBlockLayout] = {}
    if failure is None:
        try:
            plans = {layer: _plan_layer(layer, backends[layer]) for layer in sorted(backends)}
        except Exception as exc:  # noqa: BLE001 - the vote carries any error to every rank
            failure = f"{type(exc).__name__}: {exc}"
    errors = transport.allgather(failure)
    failed = [f"rank {rank}: {message}" for rank, message in enumerate(errors) if message]
    if failed:
        what = "adaptive EPLB weight migration failed checking the backend planes"
        raise RuntimeError(f"{what}: {'; '.join(failed)}")
    moved = 0
    try:
        if device.type == "cuda":
            torch.cuda.synchronize(device)  # the checkpoint load may still be writing the planes
    except Exception as exc:  # noqa: BLE001 - voted at the first layer's layout exchange
        failure = f"{type(exc).__name__}: {exc}"
    try:
        for layer, layout in plans.items():
            if failure is None:  # reserve address range before handle exchange
                try:
                    transport.reserve_layer(layout)
                except Exception as exc:  # noqa: BLE001 - voted at the layout exchange
                    failure = f"layer {layer}: {type(exc).__name__}: {exc}"
            transport.agree_layout(layer, layout, failure)
            try:
                moved += _migrate_layer(layer, backends[layer], layout, transport)
            except Exception as exc:  # noqa: BLE001 - voted at the next collective
                transport.rollback_reservation()
                failure = f"layer {layer}: {type(exc).__name__}: {exc}"
    finally:
        transport.rollback_reservation()
    try:
        if failure is None and device.type == "cuda":
            torch.cuda.synchronize(device)  # every copy into this rank's blocks is done
    except Exception as exc:  # noqa: BLE001 - voted below
        failure = f"{type(exc).__name__}: {exc}"
    errors = transport.allgather(failure)
    failed = [f"rank {rank}: {message}" for rank, message in enumerate(errors) if message]
    if failed:
        raise RuntimeError(f"adaptive EPLB weight migration failed: {'; '.join(failed)}")
    return moved


def _migrate_layer(
    layer: int, module: AdaptiveEplbBackend, layout: LayerBlockLayout, transport: PeerSlotTransport
) -> int:
    """Map ``layer``'s block (:meth:`PeerSlotTransport.map_layer`) and point its planes into it;
    the bytes moved."""
    block = transport.map_layer(layer, layout)
    rows = transport.local_planes(layer)
    # Assigning ``data`` keeps every Parameter object, so holders of the parameters (the quant
    # scales hold the per-expert scale planes) see the copy in the block as well. The backend
    # keeps the block its parameters now point into, so the block outlives the transport.
    for plane in layout.planes:
        param = module.get_parameter(plane.name)
        alias = rows[plane.name].view(-1).view(plane.dtype)
        alias = alias.as_strided(plane.shape, plane.stride).copy_(param.detach())
        param.data = alias
    module.adaptive_eplb_block = block
    torch.cuda.empty_cache()
    return layout.slots * layout.expert_bytes


def find_backends(
    model: torch.nn.Module, layers: Sequence[AdaptiveMoeLayerLoadBalancer]
) -> dict[int, AdaptiveEplbBackend]:
    """The backend module of every balanced layer: the ``MoEImplBase`` that holds the layer's handle
    and supports adaptive EPLB. Raises ``ValueError`` when a layer has none, or two."""
    wanted = {id(layer): layer for layer in layers}
    found: dict[int, AdaptiveEplbBackend] = {}
    for module in model.modules():
        layer = wanted.get(id(getattr(module, "layer_load_balancer", None)))
        if (
            layer is None
            or not isinstance(module, (MoEImplBase, AdaptiveEplbModule))
            or not module.capabilities.supports_adaptive_eplb
        ):
            continue
        if layer.layer_idx in found:
            raise ValueError(f"balanced layer {layer.layer_idx} has two backend modules")
        found[layer.layer_idx] = module
    missing = sorted(layer.layer_idx for layer in layers if layer.layer_idx not in found)
    if missing:
        raise ValueError(
            f"balanced layers {missing} have no MoE backend that supports adaptive EPLB"
        )
    return found


def peer_copy_gap(mapping: ParallelMapping) -> str | None:
    """Why this rank cannot copy experts from every EP rank over NVLink/MNNVL, or ``None``."""
    nodes = {rank // mapping.gpus_per_node for rank in mapping.moe_ep_group}
    if len(nodes) > 1 and not MnnvlMemory.supports_mnnvl():
        return f"the EP ranks span {len(nodes)} nodes outside one MNNVL domain"
    try:
        _batch_attributes()
    except RuntimeError as exc:
        return str(exc)
    return None


def prepare_layers(
    backends: Mapping[int, AdaptiveEplbBackend],
    layers: Sequence[AdaptiveMoeLayerLoadBalancer],
    device: torch.device,
) -> None:
    """Bind every layer handle's statistics and route tables to its backend on ``device``."""
    for layer in layers:
        backend = backends[layer.layer_idx]
        route_staging = getattr(backend, "route_staging", None)
        live_row_word = getattr(backend, "route_live_row_word", None)
        layer.prepare_device_state(backend.slot_id_dtype, device, route_staging, live_row_word)


def migrate_model_weights(
    backends: Mapping[int, AdaptiveEplbBackend],
    transport: PeerSlotTransport,
    device: torch.device,
) -> torch.cuda.Stream:
    """Move the slot planes of every balanced layer into MNNVL blocks of ``transport``.

    Every EP rank must call it; a failure on any rank, creating the copy stream included, raises on
    every rank (:func:`migrate_backend_weights`). Returns the copy stream
    (:func:`dedicated_copy_stream`).
    """
    free = _free_gib(device)
    start = time.perf_counter()
    stream, failure = None, None
    try:
        stream = dedicated_copy_stream(device)
    except Exception as exc:  # noqa: BLE001 - voted with the plans
        failure = f"the copy stream: {type(exc).__name__}: {exc}"
    moved = migrate_backend_weights(backends, transport, device, failure)
    logger.info(
        f"adaptive EPLB moved {moved / float(1 << 30):.2f} GiB of slot planes of {len(backends)} "
        f"MoE layers into MNNVL blocks in {time.perf_counter() - start:.2f} s; free device memory "
        f"{free} -> {_free_gib(device)} GiB"
    )
    return stream


def _free_gib(device: torch.device) -> str:
    """The free memory of ``device`` in GiB for a log line; ``?`` if the query fails, which then
    stops no rank alone."""
    try:
        return f"{torch.cuda.mem_get_info(device)[0] / float(1 << 30):.2f}"
    except Exception:  # noqa: BLE001 - a diagnostic only
        return "?"

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests of the adaptive EPLB transport: block layout, peer copies and migration."""

import contextlib
import ctypes
import gc
import threading
import weakref
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tensorrt_llm._torch.distributed.mnnvl_memory import EpMnnvlMemory, MnnvlMemory
from tensorrt_llm._torch.moe.fused_moe.adaptive_eplb import transport as tr
from tensorrt_llm._torch.moe.fused_moe.adaptive_eplb.transport import (
    LayerBlockLayout,
    PeerSlotTransport,
    SlotPlane,
    find_backends,
    migrate_backend_weights,
    peer_copy_gap,
)

pytestmark = pytest.mark.cpu_only

EP_SIZE, EP_RANK, SLOTS = 4, 1, 3


def _plane(name: str, slot_bytes: int, alignment: int = 1) -> SlotPlane:
    return SlotPlane(name, (SLOTS, slot_bytes), (slot_bytes, 1), torch.uint8, alignment)


PLANES = (_plane("w13", 24, 16), _plane("w13_sf", 6, 4), _plane("w2", 12, 16), _plane("alpha", 4))
STREAM = object()
CPU = torch.device("cpu")


class _Comm:
    """The EP group: allgather ``n`` answers ``answers[n](value)``, else ``[value] * EP_SIZE``."""

    Get_rank = staticmethod(lambda: EP_RANK)
    Get_size = staticmethod(lambda: EP_SIZE)

    def __init__(self, answers=None) -> None:
        self.answers = answers or {}
        self.calls = 0

    def allgather(self, value: object) -> list:
        self.calls += 1
        answer = self.answers.get(self.calls)
        return answer(value) if answer else [value] * EP_SIZE


def _memory(comm: _Comm) -> type:
    """An MNNVL memory class over ``comm`` whose blocks are rows of one CPU tensor."""

    class Memory:
        blocks: list[torch.Tensor] = []
        mapped = 0  # blocks not yet collected: a real block unmaps its memory when collected

        @classmethod
        def get_comm(cls, mapping: object) -> _Comm:
            return comm

        def __init__(self, mapping: object, nbytes: int) -> None:
            self.block = torch.zeros(EP_SIZE, nbytes, dtype=torch.uint8)
            Memory.blocks.append(self.block)
            Memory.mapped += 1

        def __del__(self) -> None:
            Memory.mapped -= 1

        def as_torch_strided_tensor(self, dtype: torch.dtype) -> torch.Tensor:
            return self.block.view(dtype)

    return Memory


def _copy_batch(dst, src, sizes, stream) -> None:
    """A copy batch on host memory: ``memmove`` of every entry."""
    for to, frm, count in zip(dst, src, sizes):
        ctypes.memmove(to, frm, count)


def _transport(comm=None) -> PeerSlotTransport:
    memory = _memory(comm or _Comm())
    return PeerSlotTransport(None, memory=memory, copy_batch=_copy_batch)


def _layout(planes=PLANES) -> LayerBlockLayout:
    return LayerBlockLayout(planes, SLOTS, min_alignment=8)


# ------------------------------------------------------------------------------------------------
# Block layout
# ------------------------------------------------------------------------------------------------


def test_layout_aligns_every_plane_and_keeps_them_apart():
    layout = _layout()
    assert layout.offsets == {"w13": 0, "w13_sf": 72, "w2": 96, "alpha": 136}
    assert layout.nbytes == 152
    assert layout.expert_bytes == 24 + 6 + 12 + 4
    spans = sorted(
        (layout.offsets[p.name], layout.offsets[p.name] + SLOTS * p.slot_bytes) for p in PLANES
    )
    assert all(end <= start for (_, end), (start, _) in zip(spans, spans[1:]))


# ------------------------------------------------------------------------------------------------
# Peer copies
# ------------------------------------------------------------------------------------------------


def test_a_copy_moves_every_plane_row_and_nothing_else():
    transport = _transport()
    for layer in range(2):  # the blocks add_layer returns are not kept: the transport keeps them
        transport.add_layer(layer, _layout())
    gc.collect()
    assert transport._memory.mapped == 2
    blocks = transport._memory.blocks
    for index, block in enumerate(blocks):
        block.copy_((torch.arange(block.numel()).view_as(block) * (index + 3)) % 251)
    before = [block.clone() for block in blocks]
    events = (SimpleNamespace(record=lambda stream: None),) * 2
    transport.copy([(1, 2, 3, 0), (0, 1, 0, 2)], STREAM, *events)
    expected = [block.clone() for block in before]
    for layer, dst_slot, src_rank, src_slot in ((1, 2, 3, 0), (0, 1, 0, 2)):
        for plane in PLANES:
            start, size = _layout().offsets[plane.name], plane.slot_bytes
            target = slice(start + dst_slot * size, start + (dst_slot + 1) * size)
            source = slice(start + src_slot * size, start + (src_slot + 1) * size)
            expected[layer][EP_RANK, target] = before[layer][src_rank, source]
    for got, want in zip(blocks, expected):
        assert torch.equal(got, want)
    transport.copy([], STREAM, *events)  # nothing to copy
    for got, want in zip(blocks, expected):
        assert torch.equal(got, want)


def test_a_rank_with_another_block_layout_is_named():
    short = _layout(PLANES[:2] + PLANES[3:]).signature()
    peer = (short, None)
    transport = _transport(_Comm(answers={1: lambda value: [value, value, peer, value]}))
    with pytest.raises(ValueError, match=r"ranks \[2\] lay out the block differently"):
        transport.add_layer(0, _layout())
    assert not transport._memory.blocks


def test_ep_mnnvl_memory_groups_ranks_by_ep_rank_with_its_own_state():
    assert issubclass(EpMnnvlMemory, MnnvlMemory)
    assert EpMnnvlMemory.allocated_map is not MnnvlMemory.allocated_map
    pg = object()
    fixed = dict(cp_rank=0, cp_size=1, moe_tp_size=2, moe_cluster_size=1, moe_cluster_rank=0)

    def mapping(pp_rank, moe_tp_rank, moe_ep_rank):
        ranks = dict(pp_rank=pp_rank, moe_tp_rank=moe_tp_rank, moe_ep_rank=moe_ep_rank)
        return SimpleNamespace(**fixed, **ranks, moe_ep_group_pg=pg)

    assert EpMnnvlMemory.comm_process_group(mapping(0, 0, 0)) is pg
    ranks = [(0, 0, 0), (0, 0, 3), (0, 1, 3), (1, 0, 3)]
    keys = {key: EpMnnvlMemory.comm_split_color_key(mapping(*key)) for key in ranks}
    assert keys[(0, 0, 0)][0] == keys[(0, 0, 3)][0]
    assert len({color for color, _ in keys.values()}) == 3
    assert [key for _, key in keys.values()] == [0, 3, 3, 3]


# ------------------------------------------------------------------------------------------------
# Weight migration
# ------------------------------------------------------------------------------------------------


class _Backend(torch.nn.Module):
    """A backend with three slot planes over numpy storage; its quant scales hold one of them.

    ``shared`` makes the ``sf`` plane a view into a larger storage, which cannot move whole.
    """

    capabilities = SimpleNamespace(supports_adaptive_eplb=True)
    slot_id_dtype = torch.int32

    def __init__(self, layer: int, handle: object, shared: bool = False) -> None:
        super().__init__()
        self.layer_idx = layer
        self.layer_load_balancer = handle
        self.arrays = {
            "w": np.arange(SLOTS * 2 * 8, dtype=np.uint8).reshape(SLOTS, 2, 8) + layer,
            "sf": np.arange(SLOTS * 5, dtype=np.uint8).reshape(SLOTS, 5) * (layer + 3),
            "alpha": np.linspace(1.0, 2.0, SLOTS, dtype=np.float32) + layer,
        }
        self.values = {name: torch.from_numpy(a.copy()) for name, a in self.arrays.items()}
        for name, array in self.arrays.items():
            tensor = torch.from_numpy(array)
            if shared and name == "sf":
                tensor = torch.zeros(SLOTS + 1, 5, dtype=torch.uint8)[1:]
            self.register_parameter(name, torch.nn.Parameter(tensor, requires_grad=False))
        self.quant_scales = (self.alpha,)
        self.views: dict = {}

    def slot_weight_planes(self) -> list[tuple[str, int]]:
        return [("w", 16), ("sf", 16), ("alpha", 16)]

    def check_weights_movable(self) -> None:
        if self.views:
            raise RuntimeError(f"MoE layer {self.layer_idx} has launched its kernel")

    def release_arrays(self) -> list:
        refs = [weakref.ref(array) for array in self.arrays.values()]
        self.arrays = {}
        return refs


def _backends(layers=(0, 1), shared=False):
    return {layer: _Backend(layer, object(), shared) for layer in layers}


def _pointers(backends) -> dict:
    return {
        (layer, name): param.data_ptr()
        for layer, module in backends.items()
        for name, param in module.named_parameters()
    }


def test_parameters_take_their_block_rows_and_keep_their_identity():
    backends = _backends()
    params = {
        (layer, name): param
        for layer, module in backends.items()
        for name, param in module.named_parameters()
    }
    transport = _transport()
    assert migrate_backend_weights(backends, transport, CPU) == 2 * SLOTS * (16 + 5 + 4)
    blocks = transport._memory.blocks
    assert len(blocks) == 2
    for layer, module in backends.items():
        offsets = {}
        cursor = 0
        for name, _ in module.slot_weight_planes():
            param = module.get_parameter(name)
            cursor = (cursor + 511) // 512 * 512
            offsets[name] = cursor
            cursor += param.numel() * param.element_size()
        for name, param in module.named_parameters():
            assert param is params[(layer, name)]
            assert param.data_ptr() == blocks[layer][EP_RANK].data_ptr() + offsets[name]
            assert torch.equal(param.data, module.values[name])
        assert module.quant_scales[0] is module.alpha
        assert module.quant_scales[0].data_ptr() == module.alpha.data_ptr()
        assert module.adaptive_eplb_block.block is blocks[layer]
    # The module keeps the block its parameters point into after the transport is gone.
    held = [weakref.ref(module.adaptive_eplb_block) for module in backends.values()]
    del transport
    gc.collect()
    assert all(ref() is not None for ref in held)
    # The original storage is released; the block once its module is gone too.
    refs = [ref for module in backends.values() for ref in module.release_arrays()]
    gc.collect()
    assert all(ref() is None for ref in refs)
    del backends, module
    gc.collect()
    assert all(ref() is None for ref in held)


@pytest.mark.parametrize(
    "answers,shared,ran,error",
    [
        # A plane that does not own its storage: every rank stops before any block.
        ({}, True, None, r"checking the backend planes: rank 0: .*'sf'"),
        # A peer that cannot check stops this rank too.
        ({1: lambda v: [v, "MoE layer 0: no planes", v, v]}, False, None, "rank 1: MoE layer 0"),
        # A module that ran a forward keeps views of its planes.
        ({}, False, 1, "MoE layer 1 has launched its kernel"),
    ],
)
def test_a_failure_on_any_rank_stops_every_rank_and_moves_nothing(answers, shared, ran, error):
    backends = _backends(shared=shared)
    if ran is not None:
        backends[ran].views["view"] = object()
    before = _pointers(backends)
    transport = _transport(_Comm(answers=answers))
    with pytest.raises(RuntimeError, match=error):
        migrate_backend_weights(backends, transport, CPU)
    assert not transport._memory.blocks and _pointers(backends) == before


def test_find_backends_takes_the_capable_backend_of_every_layer(monkeypatch):
    monkeypatch.setattr(tr, "MoEImplBase", torch.nn.Module)
    handles = [SimpleNamespace(layer_idx=index) for index in range(3)]
    model = torch.nn.Module()
    for index in (0, 1):
        wrapper = torch.nn.Module()
        wrapper.layer_load_balancer = handles[index]
        wrapper.capabilities = SimpleNamespace(supports_adaptive_eplb=False)
        wrapper.backend = _Backend(index, handles[index])
        model.add_module(f"moe{index}", wrapper)
    with pytest.raises(ValueError, match=r"balanced layers \[2\] have no MoE backend"):
        find_backends(model, handles)
    assert find_backends(model, handles[:2]) == {0: model.moe0.backend, 1: model.moe1.backend}
    model.add_module("twin", _Backend(1, handles[1]))
    with pytest.raises(ValueError, match="layer 1 has two backend modules"):
        find_backends(model, handles[:2])


def test_find_backends_takes_a_model_owned_module_that_is_not_a_moe_impl():
    """A module of ``AdaptiveEplbModule`` is the backend of its layer wherever the model holds it; a plain
    module with the same attributes is not."""
    handles = [SimpleNamespace(layer_idx=index) for index in range(2)]

    def owned(handle, cls):
        module = cls()
        module.layer_load_balancer = handle
        module.capabilities = SimpleNamespace(supports_adaptive_eplb=True)
        return module

    model = torch.nn.Module()
    backend = owned(handles[0], tr.AdaptiveEplbModule)
    model.add_module("own", backend)
    model.add_module("plain", owned(handles[1], torch.nn.Module))
    with pytest.raises(ValueError, match=r"balanced layers \[1\] have no MoE backend"):
        find_backends(model, handles)
    assert find_backends(model, handles[:1]) == {0: backend}


def test_the_copies_need_the_ep_ranks_in_one_nvlink_domain(monkeypatch):
    """EP ranks on one node always reach each other; across nodes only within an MNNVL domain."""
    asked = []
    monkeypatch.setattr(MnnvlMemory, "supports_mnnvl", lambda: asked.append(True) or False)
    monkeypatch.setattr(tr, "_batch_attributes", lambda: None)
    one_node = SimpleNamespace(gpus_per_node=4, moe_ep_group=[4, 5, 6, 7])
    two_nodes = SimpleNamespace(gpus_per_node=4, moe_ep_group=list(range(8)))
    assert peer_copy_gap(one_node) is None and not asked
    assert peer_copy_gap(two_nodes) == "the EP ranks span 2 nodes outside one MNNVL domain"
    monkeypatch.setattr(MnnvlMemory, "supports_mnnvl", lambda: True)
    assert peer_copy_gap(two_nodes) is None

    def no_batches():
        raise RuntimeError("adaptive EPLB copies experts with cudaMemcpyBatchAsync")

    monkeypatch.setattr(tr, "_batch_attributes", no_batches)
    assert "cudaMemcpyBatchAsync" in peer_copy_gap(one_node)


# ------------------------------------------------------------------------------------------------
# A failure on one rank during migration
# ------------------------------------------------------------------------------------------------


class _Pair:
    """Two EP ranks in threads: an all-gather meets the other rank's at a barrier, which times out
    (``BrokenBarrierError``) when one rank waits alone; ``fail(stage, n)`` raises on rank 1 at the
    ``n``-th time it reaches ``stage`` (rank ``self.rank_of_fault``)."""

    def __init__(self, fault=None, rank_of_fault=1) -> None:
        self.barrier = threading.Barrier(2, timeout=5)
        self.votes = [[], []]
        self.blocks = [0, 0]
        self.reached: list[dict] = [{}, {}]
        self.fault, self.rank_of_fault = fault, rank_of_fault
        self.local = threading.local()

    def check(self, stage: str) -> None:
        rank = self.local.rank
        seen = self.reached[rank]
        seen[stage] = seen.get(stage, 0) + 1
        if rank == self.rank_of_fault and self.fault == (stage, seen[stage]):
            raise RuntimeError(stage)

    def comm(self, rank: int):
        pair = self

        class Comm:
            Get_rank = staticmethod(lambda: rank)
            Get_size = staticmethod(lambda: 2)

            def allgather(self, value):
                mine = pair.votes[rank]
                mine.append(value)
                pair.barrier.wait()
                return [theirs[len(mine) - 1] for theirs in pair.votes]

        return Comm()

    def transport(self, rank: int) -> PeerSlotTransport:
        pair, comm = self, self.comm(rank)

        class Memory:
            @classmethod
            def get_comm(cls, mapping):
                return comm

            initialize = staticmethod(lambda: None)
            get_allocation_granularity = staticmethod(lambda device: 1)
            _address_window_fits = staticmethod(lambda size, ranks: False)
            new_mnnvl_memory_address = staticmethod(lambda mapping, size: pair.check("reserve"))

            def __init__(self, mapping, nbytes):
                pair.check("map")
                self.block = torch.zeros(2, nbytes, dtype=torch.uint8)
                pair.blocks[rank] += 1

            def as_torch_strided_tensor(self, dtype):
                return self.block.view(dtype)

        return PeerSlotTransport(None, memory=Memory, copy_batch=_copy_batch)

    def backends(self, layers: int) -> dict:
        backends = _backends(range(layers))
        for module in backends.values():
            plain = module.get_parameter

            def get_parameter(name, plain=plain):
                if name == "sf":
                    self.check("sf")  # once checking the planes, then once per layer's copy
                return plain(name)

            module.get_parameter = get_parameter
        return backends

    def run(self, migrate) -> list[str]:
        def one(rank):
            self.local.rank = rank
            try:
                migrate(rank)
            except Exception as error:  # noqa: BLE001 - the outcome under test
                return f"{type(error).__name__}: {error}"
            return "ok"

        with ThreadPoolExecutor(2) as pool:
            return list(pool.map(one, range(2)))


CUDA_LIKE = SimpleNamespace(type="cuda")  # fences with torch.cuda.synchronize, faked below


@pytest.mark.parametrize(
    "fault, where, votes, blocks",
    [
        # Layer 1 of 3 fails to map its block on rank 1: both ranks raise at layer 2's exchange.
        (("map", 2), "rank 1: layer 1: RuntimeError: map", 4, [2, 1]),
        # The second plane of layer 0 fails to copy on rank 1, after the first was rebound (its
        # first three reads were the check of the three layers' planes).
        (("sf", 4), "rank 1: layer 0: RuntimeError: sf", 3, [1, 1]),
        # The last layer fails: the vote at the end carries it.
        (("map", 3), "rank 1: layer 2: RuntimeError: map", 5, [3, 2]),
        # The copies of rank 1 fail at its fence after the last layer.
        (("fence", 2), "rank 1: RuntimeError: fence", 5, [3, 3]),
        # Layer 1's address range cannot be reserved on rank 1 (before its handle exchange): both
        # ranks raise at layer 1's own layout exchange; neither maps its block.
        (("reserve", 2), "rank 1: layer 1: RuntimeError: reserve", 3, [1, 1]),
        # The fence before the first layer (the checkpoint load still writing) fails.
        (("fence", 1), "rank 1: RuntimeError: fence", 2, [0, 0]),
        (None, None, 5, [3, 3]),
    ],
)
def test_a_migration_failure_on_one_rank_raises_on_every_rank_before_the_next_collective(
    monkeypatch, fault, where, votes, blocks
):
    """Every rank raises the same error at the first collective after a rank failed (no rank waits
    in a collective alone), and no rank allocates a block after it."""
    pair = _Pair(fault)
    monkeypatch.setattr(tr.torch.cuda, "synchronize", lambda device=None: pair.check("fence"))
    monkeypatch.setattr(tr.torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(tr.torch.cuda, "current_device", lambda: 0)
    backends = [pair.backends(3), pair.backends(3)]
    results = pair.run(
        lambda rank: migrate_backend_weights(backends[rank], pair.transport(rank), CUDA_LIKE)
    )
    if where is None:
        assert results == ["ok", "ok"]
    else:
        assert results[0] == results[1] and where in results[0], results
        assert results[0].startswith("RuntimeError: adaptive EPLB weight migration failed")
    assert [len(v) for v in pair.votes] == [votes, votes]
    assert pair.blocks == blocks


def test_every_engine_of_a_process_copies_on_one_stream_per_device(monkeypatch):
    """Regression: each adaptive engine created a native copy stream that nothing destroys, so a
    long-lived worker that builds engines kept one stream per engine (and per failed start-up). The
    copy stream is now made once per device and process (``private_stream``)."""
    from cuda.bindings import runtime as cudart

    from tensorrt_llm._torch.modules import multi_stream_utils

    created = []

    def create(flags):
        created.append(flags)
        return cudart.cudaError_t.cudaSuccess, 1000 + len(created)

    monkeypatch.setattr(cudart, "cudaStreamCreateWithFlags", create)
    monkeypatch.setattr(tr.torch.cuda, "device", lambda device: contextlib.nullcontext())
    monkeypatch.setattr(tr.torch.cuda, "ExternalStream", lambda handle, device: (handle, device))
    multi_stream_utils.private_stream.cache_clear()
    try:
        engines = [tr.dedicated_copy_stream(torch.device("cuda", 1)) for _ in range(3)]
        other = tr.dedicated_copy_stream(torch.device("cuda", 0))
    finally:
        multi_stream_utils.private_stream.cache_clear()
    assert engines == [(1001, 1)] * 3, "a stream per engine"
    assert other == (1002, 0) and len(created) == 2


def test_a_copy_stream_that_cannot_be_made_on_one_rank_stops_every_rank_before_any_block(
    monkeypatch,
):
    pair = _Pair(("stream", 1))
    monkeypatch.setattr(tr.torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(tr, "dedicated_copy_stream", lambda device: pair.check("stream") or "s")
    monkeypatch.setattr(tr.torch.cuda, "empty_cache", lambda: None)
    backends = [pair.backends(2), pair.backends(2)]
    results = pair.run(
        lambda rank: tr.migrate_model_weights(backends[rank], pair.transport(rank), CPU)
    )
    assert (
        results[0] == results[1] and "rank 1: the copy stream: RuntimeError: stream" in results[0]
    )
    assert [len(v) for v in pair.votes] == [1, 1] and pair.blocks == [0, 0]
    # Without a failure the stream comes back, made before any block.
    pair = _Pair()
    monkeypatch.setattr(tr, "dedicated_copy_stream", lambda device: "stream")
    backends = [pair.backends(2), pair.backends(2)]
    streams = []
    results = pair.run(
        lambda rank: streams.append(
            tr.migrate_model_weights(backends[rank], pair.transport(rank), CPU)
        )
    )
    assert results == ["ok", "ok"] and streams == ["stream", "stream"]

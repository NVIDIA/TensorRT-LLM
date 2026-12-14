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
"""The byte oracle of the unified native transfer path.

Every scenario stands up real in-memory pools on a sending and a receiving
side, pushes each rank's ``RankInfo`` through ``to_bytes``/``from_bytes`` (the
``KVLayout`` wire form included), registers the peers through
``PeerRegistrar`` -- protocol, topology and ``KVLayout`` gates all live -- and
moves bytes with ``UniversalSlotMapper.map_slots``/``map_positions`` exactly as
``_build_kv_write_meta`` does, restricted to the rank pairs
``get_peer_overlap`` elects. Afterwards every destination cell the sources
held is byte-for-byte the pattern its logical ``(layer, name, channel, pos)``
key carries, every byte of the destination was written at most once, and every
cell no source held is untouched.
"""

import hashlib
import importlib
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

pytestmark = pytest.mark.cpu_only


def _module(name, **attrs):
    module = ModuleType(name)
    for key, value in attrs.items():
        setattr(module, key, value)
    return module


def _ensure_runtime_deps() -> None:
    """Resolve the light runtime deps ``peer.py``/``rank_info.py``/``universal_mapper.py``
    need where the native bindings and torch are absent: the ``tensorrt_llm`` package as
    a path shim, ``_utils``, ``resource_manager`` and ``auxiliary`` as plain stand-ins.
    On a full build every one of these imports succeeds and nothing is stubbed."""
    try:
        importlib.import_module("tensorrt_llm")
    except Exception:
        repo = Path(__file__).resolve().parents[4]
        package = ModuleType("tensorrt_llm")
        package.__path__ = [str(repo / "tensorrt_llm")]
        sys.modules["tensorrt_llm"] = package
        runtime = ModuleType("tensorrt_llm.runtime")
        runtime.__path__ = [str(repo / "tensorrt_llm" / "runtime")]
        sys.modules.setdefault("tensorrt_llm.runtime", runtime)

    # ``from tensorrt_llm import logger`` must bind the Logger *instance*: on a
    # bare shim (ours or a sibling test's) the name resolves to the submodule
    # instead, so give the package the attribute explicitly.
    package = sys.modules["tensorrt_llm"]
    if getattr(package, "logger", None) is None or isinstance(package.logger, ModuleType):
        try:
            package.logger = importlib.import_module("tensorrt_llm.logger").logger
        except Exception:
            package.logger = _module(
                "tensorrt_llm.logger",
                warning=lambda *a, **k: None,
                warning_once=lambda *a, **k: None,
                info=lambda *a, **k: None,
                debug=lambda *a, **k: None,
                error=lambda *a, **k: None,
            )

    def _nvtx_range(*_args, **_kwargs):
        def deco(fn):
            return fn

        return deco

    for name, stub in (
        (
            "tensorrt_llm._utils",
            lambda: _module(
                "tensorrt_llm._utils",
                nvtx_range=_nvtx_range,
                get_size_in_bytes=lambda elements, _dtype: elements * 2,
            ),
        ),
        (
            "tensorrt_llm._torch.pyexecutor.resource_manager",
            lambda: _module(
                "tensorrt_llm._torch.pyexecutor.resource_manager",
                KVCacheManager=type("KVCacheManager", (), {}),
            ),
        ),
        (
            "tensorrt_llm._torch.disaggregation.native.auxiliary",
            lambda: _module(
                "tensorrt_llm._torch.disaggregation.native.auxiliary",
                AuxBufferMeta=type(
                    "AuxBufferMeta",
                    (),
                    {
                        "to_dict": lambda self: {},
                        "from_dict": classmethod(lambda cls, data: cls()),
                    },
                ),
                AuxTransferLayout=type("AuxTransferLayout", (), {}),
            ),
        ),
    ):
        try:
            importlib.import_module(name)
        except Exception:
            sys.modules[name] = stub()


_ensure_runtime_deps()

from tensorrt_llm._torch.disaggregation.base.region import (  # noqa: E402
    MemRegion,
    MemRegionGroup,
    SpecRegion,
)
from tensorrt_llm._torch.disaggregation.native.mixers.attention.spec import (  # noqa: E402
    AttentionInfo,
)
from tensorrt_llm._torch.disaggregation.native.peer import PeerRegistrar  # noqa: E402
from tensorrt_llm._torch.disaggregation.native.rank_info import RankInfo  # noqa: E402
from tensorrt_llm._torch.disaggregation.native.universal_mapper import (  # noqa: E402
    UniversalSlotMapper,
    match_unified_pools,
    validate_unified_peer,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_layout import (  # noqa: E402
    BufferLayout,
    ByteSpan,
    CopySeg,
    KVLayout,
    LayerGroupLayout,
    PoolLayout,
    expand_buffer,
    format_digest,
    intersect_pool_pair,
    validate_pool,
)

HEADS = 8
PAGE = 16
EB = 2  # bf16 elements
SENTINEL = 0xA5


# -- the byte oracle --------------------------------------------------------------


def _pat(key, nbytes):
    """A deterministic ``nbytes`` pattern of one logical cell's key."""
    digest = hashlib.sha256(repr(key).encode()).digest()
    return (digest * ((nbytes + len(digest) - 1) // len(digest)))[:nbytes]


def _alloc(layout):
    """One side's fake address space: a bytearray covering its pools' highest byte, and a
    per-byte write counter proving no destination byte moves twice."""
    end = max(
        (p.base_address + p.num_slots * p.slot_stride_bytes for p in layout.pools),
        default=0,
    )
    return bytearray([SENTINEL] * end), np.zeros(end, dtype=np.uint8)


def _ptr(pool, slot, offset):
    return pool.base_address + slot * pool.slot_stride_bytes + offset


def _fill(mem, layout):
    """Write every shared cell's pattern, keyed ``(layer, name, channel, global cell)`` --
    the global cell index being the token (or widened-cell) index the slot's cells stand
    for, identical on both ends of a transfer. Returns the key set written."""
    written = set()
    for pool in layout.pools:
        for buf in pool.buffers:
            if not buf.shared:
                continue
            page_cells = pool.page_tokens // buf.tokens_per_pos
            cells = expand_buffer(buf)
            assert cells is not None
            for slot in range(pool.num_slots):
                for unit, cell, off, eb in cells:
                    key = (buf.layer_id, buf.role, unit, slot * page_cells + cell)
                    written.add(key)
                    start = _ptr(pool, slot, off)
                    mem[start : start + eb] = _pat(key, eb)
    return written


def _copy(dst, dst_writes, src, src_ptr, dst_ptr, nbytes):
    dst[dst_ptr : dst_ptr + nbytes] = src[src_ptr : src_ptr + nbytes]
    dst_writes[dst_ptr : dst_ptr + nbytes] += 1


def _verify(dst, dst_writes, dst_layout, written_keys):
    """Every destination shared cell the sources held carries its key's pattern exactly
    once; every cell no source held is untouched; non-shared buffers never moved."""
    for pool in dst_layout.pools:
        for buf in pool.buffers:
            cells = expand_buffer(buf) or []
            page_cells = pool.page_tokens // buf.tokens_per_pos
            for slot in range(pool.num_slots):
                for unit, cell, off, eb in cells:
                    start = _ptr(pool, slot, off)
                    got = bytes(dst[start : start + eb])
                    writes = int(dst_writes[start : start + eb].sum())
                    key = (buf.layer_id, buf.role, unit, slot * page_cells + cell)
                    if not buf.shared:
                        assert got == bytes([SENTINEL] * eb) and writes == 0, (
                            f"local buffer {key} moved"
                        )
                    elif key in written_keys:
                        assert got == _pat(key, eb), (
                            f"cell {key} corrupted: {got.hex()} != {_pat(key, eb).hex()}"
                        )
                        assert writes == eb, f"cell {key} written {writes // eb} times"
                    else:
                        assert got == bytes([SENTINEL] * eb), f"uncovered cell {key} touched"
                        assert writes == 0


def _run_slot_transfer(src_ris, dst_ris, src_slot_filter=None):
    """The whole transfer: ``PeerRegistrar`` per (src, dst) pair ``get_peer_overlap``
    elects, ``map_slots`` per matched pool pair, real memcpys over the fake address
    spaces. Returns ``(src_memories, dst_memories, dst_writes, written_keys)``."""
    src_mems = [_alloc(ri.kv_layout)[0] for ri in src_ris]
    dst_pairs = [_alloc(ri.kv_layout) for ri in dst_ris]
    written_keys = set()
    for ri, mem in zip(src_ris, src_mems):
        written_keys |= _fill(mem, ri.kv_layout)
    for s_idx, src_ri in enumerate(src_ris):
        registrar = PeerRegistrar(src_ri)
        for d_idx, dst_ri in enumerate(dst_ris):
            overlap = registrar.get_peer_overlap(dst_ri, dst_ri.dp_rank)
            dst_flat = (
                dst_ri.pp_rank * dst_ri.tp_size * dst_ri.cp_size
                + dst_ri.tp_rank * dst_ri.cp_size
                + dst_ri.cp_rank
            )
            if dst_flat not in overlap.ranks:
                continue
            registrar.register(dst_ri.instance_name, dst_ri.instance_rank, dst_ri)
            dst, dst_writes = dst_pairs[d_idx]
            for src_pool, dst_pool, mapper in registrar.get_unified_pool_mappers(dst_ri):
                src_ptrs = np.array(
                    [src_pool.slot_ptr(s) for s in range(src_pool.num_slots)],
                    dtype=np.int64,
                )
                dst_ptrs = np.array(
                    [dst_pool.slot_ptr(s) for s in range(dst_pool.num_slots)],
                    dtype=np.int64,
                )
                if src_slot_filter is not None:
                    keep = src_slot_filter(src_ri, src_pool)
                    src_ptrs = src_ptrs[keep]
                    dst_ptrs = dst_ptrs[keep]
                # Unequal page sizes: pair only as many slots as the shared
                # token range covers so each period group has both ends.
                shared = min(
                    src_ptrs.size * src_pool.page_tokens,
                    dst_ptrs.size * dst_pool.page_tokens,
                )
                src_ptrs = src_ptrs[: shared // src_pool.page_tokens]
                dst_ptrs = dst_ptrs[: shared // dst_pool.page_tokens]
                for pair in mapper.map_slots(src_ptrs, dst_ptrs):
                    nbytes = pair.src.memory.bytes_per_region
                    for s_ptr, d_ptr in zip(pair.src.memory.ptrs, pair.dst.memory.ptrs):
                        _copy(dst, dst_writes, src_mems[s_idx], int(s_ptr), int(d_ptr), nbytes)
    dst_mems = [mem for mem, _ in dst_pairs]
    dst_writes = [w for _, w in dst_pairs]
    return src_mems, dst_mems, dst_writes, written_keys


def _assert_transfer(src_ris, dst_ris, src_slot_filter=None):
    src_mems, dst_mems, dst_writes, written = _run_slot_transfer(src_ris, dst_ris, src_slot_filter)
    for dst, writes, dst_ri in zip(dst_mems, dst_writes, dst_ris):
        _verify(dst, writes, dst_ri.kv_layout, written)


# -- layout builders ---------------------------------------------------------------

_ATTENTION_FIELDS = dict(
    tokens_per_block=PAGE,
    dims_per_head=8,
    element_bytes=EB,
    enable_attention_dp=False,
    is_mla=False,
)


def _attn(heads_per_rank, *, adp=False, tokens_per_block=PAGE, is_mla=False):
    return AttentionInfo(
        kv_heads_per_rank=heads_per_rank,
        tokens_per_block=tokens_per_block,
        dims_per_head=8,
        element_bytes=EB,
        enable_attention_dp=adp,
        is_mla=is_mla,
    )


def _ri(
    name,
    rank,
    tp,
    layout,
    *,
    heads=2,
    adp=False,
    cp=(1, 0),
    pp_rank=0,
    layer_counts=(1,),
    tokens_per_block=PAGE,
    is_mla=False,
):
    return RankInfo(
        instance_name=name,
        instance_rank=rank,
        tp_size=tp,
        tp_rank=rank,
        pp_size=len(layer_counts),
        pp_rank=pp_rank,
        layer_num_per_pp=list(layer_counts),
        sender_endpoints=[],
        self_endpoint="",
        transfer_engine_info=b"",
        dp_size=tp if adp else 1,
        dp_rank=rank if adp else 0,
        cp_size=cp[0],
        cp_rank=cp[1],
        attention=_attn(heads, adp=adp, tokens_per_block=tokens_per_block, is_mla=is_mla),
        kv_layout=layout,
    )


def _wire(ri):
    """The rank's ``RankInfo`` as its peer reads it off the wire."""
    return RankInfo.from_bytes(ri.to_bytes())


def _hnd_buffer(layer, name, head_begin, head_count, page_tokens, offset, eb=EB, dup=1):
    """Heads-outer spans, as ``by_head(order=HND)`` emits them."""
    return BufferLayout(
        layer_id=layer,
        role=name,
        dtype="bf16",
        spans=tuple(
            ByteSpan(head_begin + i, 0, offset + i * page_tokens * eb, eb, page_tokens, 0, 1, eb)
            for i in range(head_count)
        ),
        dup_factor=dup,
    )


def _nhd_buffer(layer, name, head_begin, head_count, page_tokens, offset, local, eb=EB, dup=1):
    """Token-outer spans, as ``by_head(order=NHD)`` emits them."""
    return BufferLayout(
        layer_id=layer,
        role=name,
        dtype="bf16",
        spans=tuple(
            ByteSpan(head_begin + i, 0, offset + i * eb, eb, page_tokens, 0, 1, local * eb)
            for i in range(head_count)
        ),
        dup_factor=dup,
    )


def _kv_layout(
    buffers,
    *,
    tp,
    rank,
    adp=False,
    cp=(1, 0),
    page_tokens=PAGE,
    slot_bytes=None,
    num_slots=4,
    layer_globals=(0,),
    extra_pools=(),
    base=0x0,
):
    """A one-pool ``KVLayout`` (plus ``extra_pools``) of these buffers."""
    slot = (
        slot_bytes
        if slot_bytes is not None
        else max(
            (off + elem for b in buffers for _, _, off, elem in (expand_buffer(b) or ())),
            default=0,
        )
    )
    pools = [
        PoolLayout(
            layer_group_id=0,
            pool_group_idx=0,
            pool_idx=0,
            pool_in_group=0,
            is_state=False,
            page_tokens=page_tokens,
            slot_bytes=slot,
            buffers=tuple(buffers),
            base_address=base,
            slot_stride_bytes=slot,
            num_slots=num_slots,
        )
    ]
    offset = base + num_slots * slot
    for index, pool in enumerate(extra_pools):
        pools.append(pool._replace(pool_idx=index + 1, base_address=offset))
        offset += pool.num_slots * pool.slot_stride_bytes
    return KVLayout(
        tokens_per_block=page_tokens,
        tp_size=tp,
        tp_rank=rank,
        dp_size=tp if adp else 1,
        dp_rank=rank if adp else 0,
        cp_size=cp[0],
        cp_rank=cp[1],
        attention_dp=adp,
        pools=tuple(pools),
        layer_groups=(
            LayerGroupLayout(
                layer_group_id=0,
                is_state=False,
                sliding_window_size=None,
                local_layer_ids=tuple(range(len(layer_globals))),
                global_layer_ids=tuple(layer_globals),
                pool_indices=tuple(range(len(pools))),
            ),
        ),
    )


def _gqa_side(
    tp, ranks, *, heads=HEADS, order=None, page_tokens=PAGE, layers=(0,), adp=False, num_slots=4
):
    """Per-rank KV layouts of a GQA cache: ``heads`` total KV heads split ``heads/tp`` a
    rank, key and value of each layer back to back in one pool."""
    per = max(1, heads // tp)
    dup = max(1, tp // heads) if heads < tp else 1
    layouts = []
    for rank in range(ranks):
        if heads >= tp:
            head_begin, head_count = rank * per, per
        else:
            head_begin, head_count = rank // dup, 1
        buffers = []
        for layer in layers:
            for name in ("key", "value"):
                off = len(buffers) * head_count * page_tokens * EB
                if order == "nhd":
                    buffers.append(
                        _nhd_buffer(
                            layer,
                            name,
                            head_begin,
                            head_count,
                            page_tokens,
                            off,
                            head_count,
                            dup=dup,
                        )
                    )
                else:
                    buffers.append(
                        _hnd_buffer(layer, name, head_begin, head_count, page_tokens, off, dup=dup)
                    )
        layouts.append(
            _kv_layout(
                buffers,
                tp=tp,
                rank=rank,
                adp=adp,
                page_tokens=page_tokens,
                layer_globals=layers,
                num_slots=num_slots,
            )
        )
    return layouts


# -- the scenarios ------------------------------------------------------------------


def test_rank_info_carries_the_kv_layout_on_the_wire():
    layout = _gqa_side(4, 1)[0]
    ri = _wire(_ri("ctx", 0, 4, layout))
    assert ri.kv_layout == layout
    assert ri.protocol_version == 7


def test_gqa_hnd_reshards_both_directions():
    """8 heads, HND: TP4 ranks holding 2 heads each write TP2 ranks holding 4, and the
    reverse -- every cell moves exactly once."""
    for src_tp, dst_tp in ((4, 2), (2, 4)):
        srcs = [
            _wire(_ri("ctx", r, src_tp, layout, heads=HEADS // src_tp))
            for r, layout in enumerate(_gqa_side(src_tp, src_tp))
        ]
        dsts = [
            _wire(_ri("gen", r, dst_tp, layout, heads=HEADS // dst_tp))
            for r, layout in enumerate(_gqa_side(dst_tp, dst_tp))
        ]
        _assert_transfer(srcs, dsts)


def test_hnd_to_nhd_heterogeneous():
    """HND senders, NHD receivers -- the same cells, a different order in the slot."""
    srcs = [_wire(_ri("ctx", r, 4, layout)) for r, layout in enumerate(_gqa_side(4, 4))]
    dsts = [
        _wire(_ri("gen", r, 2, layout, heads=4))
        for r, layout in enumerate(_gqa_side(2, 2, order="nhd"))
    ]
    _assert_transfer(srcs, dsts)


def test_mamba_sectioned_state_reshards():
    """Mamba2's conv state ``[x | B | C]`` resharded between two tensor widths: every
    element a unit, one cell a page (is_state), TP4 -> TP2 and TP2 -> TP4."""
    section_units = (16, 8, 8)  # bf16 elements of x, B, C per section, global

    def sectioned_layout(tp, rank):
        per = [u // tp for u in section_units]
        buffers = []
        offset = 0
        for index, (units, share) in enumerate(zip(section_units, per)):
            buffers.append(
                BufferLayout(
                    layer_id=0,
                    role=f"conv_state:sec{index}",
                    dtype="bf16",
                    spans=(ByteSpan(rank * share, 0, offset, EB, share, 1, 0, EB),),
                    tokens_per_pos=1,
                    dup_factor=1,
                )
            )
            offset += share * EB
        return _kv_layout(
            buffers,
            tp=tp,
            rank=rank,
            page_tokens=1,
            num_slots=4,
        )

    for src_tp, dst_tp in ((4, 2), (2, 4)):
        srcs = [
            _wire(_ri("ctx", r, src_tp, sectioned_layout(src_tp, r), heads=1))
            for r in range(src_tp)
        ]
        dsts = [
            _wire(_ri("gen", r, dst_tp, sectioned_layout(dst_tp, r), heads=1))
            for r in range(dst_tp)
        ]
        # state pools pair by is_state: mark them so the matcher sees state
        for ri in (*srcs, *dsts):
            pools = tuple(p._replace(is_state=True) for p in ri.kv_layout.pools)
            groups = tuple(g._replace(is_state=True) for g in ri.kv_layout.layer_groups)
            ri.kv_layout = ri.kv_layout._replace(pools=pools, layer_groups=groups)
        _assert_transfer(srcs, dsts)


def test_ring_positions_move_exactly_and_derived_buffers_stay_local():
    """FP4-MLA-style token rings: a 19-slot ring's last positions land in a 13-slot ring,
    and the ``derived()`` role beside it never moves a byte."""
    src_slots, dst_slots = 19, 13

    def ring_layout(tp, rank, slots, layers=(0,)):
        buffers = []
        for layer in layers:
            buffers.append(
                BufferLayout(
                    layer_id=layer,
                    role="mla_hp_tail",
                    dtype="bf16",
                    spans=(ByteSpan(0, 0, layer * 16 * slots, 16, slots, 0, 1, 16),),
                    tokens_per_pos=1,
                    ring_slots=slots,
                    dup_factor=tp,
                )
            )
        # a derived buffer beside the ring: this rank's own share, never moved
        buffers.append(
            BufferLayout(
                layer_id=0,
                role="mla_v",
                dtype="bf16",
                spans=(ByteSpan(0, 0, 32 * slots, 128, 1, 0, 0, 0),),
                shared=False,
                tokens_per_pos=1,
                opaque=True,
            )
        )
        slot = 32 * slots + 128
        return _kv_layout(
            buffers,
            tp=tp,
            rank=rank,
            page_tokens=64,
            slot_bytes=slot,
            num_slots=2,
            layer_globals=layers,
        )

    srcs = [_wire(_ri("ctx", 0, 1, ring_layout(1, 0, src_slots), heads=1, is_mla=True))]
    dsts = [_wire(_ri("gen", 0, 1, ring_layout(1, 0, dst_slots), heads=1, is_mla=True))]

    src_mem = _alloc(srcs[0].kv_layout)[0]
    dst, dst_writes = _alloc(dsts[0].kv_layout)
    # fill each ring slot cell of each block with the pattern of (block, layer, cell)
    for pool in srcs[0].kv_layout.pools:
        for buf in pool.buffers:
            if buf.ring_slots is None:
                continue
            for block in range(pool.num_slots):
                for unit, cell, off, eb in expand_buffer(buf):
                    start = _ptr(pool, block, off)
                    src_mem[start : start + eb] = _pat((block, buf.layer_id, buf.role, cell), eb)

    registrar = PeerRegistrar(srcs[0])
    registrar.register(dsts[0].instance_name, dsts[0].instance_rank, dsts[0])
    (src_pool, dst_pool, mapper) = registrar.get_unified_pool_mappers(dsts[0])[0]
    assert mapper.is_ring and mapper.retained_positions == dst_slots
    src_ptrs = np.array([src_pool.slot_ptr(s) for s in range(src_pool.num_slots)], dtype=np.int64)
    dst_ptrs = np.array([dst_pool.slot_ptr(s) for s in range(dst_pool.num_slots)], dtype=np.int64)
    # every block moves the tail positions [10, 16) -- a range that wraps the 13-slot
    # destination ring but not the 19-slot source ring
    ranges = [(10, 16)] * src_pool.num_slots
    for pair in mapper.map_positions(src_ptrs, dst_ptrs, ranges):
        nbytes = pair.src.memory.bytes_per_region
        for s_ptr, d_ptr in zip(pair.src.memory.ptrs, pair.dst.memory.ptrs):
            _copy(dst, dst_writes, src_mem, int(s_ptr), int(d_ptr), nbytes)

    plan = None
    result = intersect_pool_pair(srcs[0].kv_layout, dsts[0].kv_layout, src_pool, dst_pool)
    plan = result
    for block in range(dst_pool.num_slots):
        for position in range(*ranges[block]):
            src_cell = position % plan.src_slots
            dst_cell = position % plan.dst_slots
            for layer in (0,):
                key = (block, layer, "mla_hp_tail", src_cell)
                dst_off = plan.dst_layer_offsets[layer] + dst_cell * plan.slot_bytes
                want = _pat(key, plan.slot_bytes)
                got = bytes(
                    dst[
                        _ptr(dst_pool, block, dst_off) : _ptr(dst_pool, block, dst_off)
                        + plan.slot_bytes
                    ]
                )
                assert got == want, f"position {position} of block {block} corrupted"
    # the derived buffer's bytes are untouched on the destination
    derived_start = _ptr(dst_pool, 0, 32 * dst_slots)
    assert bytes(dst[derived_start : derived_start + 128]) == bytes([SENTINEL] * 128)


def test_replicated_roles_move_once_per_destination():
    """A replicated ``index_key`` every source rank holds whole: fan-in election sends it
    exactly once per destination -- TP4 -> TP2 and TP4 -> ADP4."""
    buf_size = PAGE * EB

    def side(tp, rank, adp=False):
        buf = BufferLayout(
            layer_id=0,
            role="index_key",
            dtype="bf16",
            spans=(ByteSpan(0, 0, 0, buf_size, PAGE, 0, 1, buf_size),),
            dup_factor=tp,
        )
        return _kv_layout((buf,), tp=tp, rank=rank, adp=adp)

    # TP4 -> TP2: election picks one sender per destination of the four identical copies
    srcs = [_wire(_ri("ctx", r, 4, side(4, r), heads=1)) for r in range(4)]
    dsts = [_wire(_ri("gen", r, 2, side(2, r), heads=1)) for r in range(2)]
    _assert_transfer(srcs, dsts)

    # TP4 -> ADP4 (each destination its own data-parallel group): one sender each
    adp_dsts = [_wire(_ri("gen", r, 4, side(4, r, adp=True), heads=1, adp=True)) for r in range(4)]
    _assert_transfer(srcs, adp_dsts)


def test_gqa_duplicate_heads_move_once():
    """2 KV heads over TP4: each head replicated over 2 source ranks; TP2 receivers get
    each head's bytes exactly once."""
    srcs = [
        _wire(_ri("ctx", r, 4, layout, heads=1))
        for r, layout in enumerate(_gqa_side(4, 4, heads=2))
    ]
    dsts = [
        _wire(_ri("gen", r, 2, layout, heads=1))
        for r, layout in enumerate(_gqa_side(2, 2, heads=2))
    ]
    _assert_transfer(srcs, dsts)


def test_unequal_page_token_counts_realign():
    """The same cells on 32-token pages and on 64-token pages, both directions."""
    for src_page, dst_page in ((32, 64), (64, 32)):
        srcs = [
            _wire(_ri("ctx", r, 2, layout, tokens_per_block=src_page))
            for r, layout in enumerate(_gqa_side(2, 2, page_tokens=src_page, num_slots=4))
        ]
        dsts = [
            _wire(_ri("gen", r, 1, layout, heads=HEADS, tokens_per_block=dst_page))
            for r, layout in enumerate(_gqa_side(1, 1, page_tokens=dst_page, num_slots=2))
        ]
        _assert_transfer(srcs, dsts)


def test_a_custom_blocked_layout_meets_dense_heads():
    """``blocks(4)``: four-token blocks, each block's heads round-robin -- a layout a
    custom ``mapping=`` fn states -- read by a dense HND receiver."""
    # src: four-token blocks of four heads each, head-minor within a block:
    # cell (h, t) at h*EB + (t % 4)*4*EB + (t // 4)*16*EB -- spans of (h, t%4).
    buffers = []
    for name in ("key", "value"):
        off = len(buffers) * 4 * PAGE * EB
        buffers.append(
            BufferLayout(
                layer_id=0,
                role=name,
                dtype="bf16",
                spans=tuple(
                    ByteSpan(h, j, off + (h + 4 * j) * EB, EB, PAGE // 4, 0, 4, 16 * EB)
                    for h in range(4)
                    for j in range(4)
                ),
            )
        )
    srcs = [_wire(_ri("ctx", 0, 1, _kv_layout(buffers, tp=1, rank=0), heads=4))]
    dsts = [_wire(_ri("gen", 0, 1, _gqa_side(1, 1, heads=4)[0], heads=4))]
    _assert_transfer(srcs, dsts)


def test_a_row_padded_layout_meets_dense_token_outer():
    """Rows padded to a 24-byte stride on the source, dense NHD on the receiver."""
    row = 24
    buffers = []
    for i, name in enumerate(("key", "value")):
        off = i * 4 * PAGE * row
        buffers.append(
            BufferLayout(
                layer_id=0,
                role=name,
                dtype="bf16",
                spans=tuple(ByteSpan(h, 0, off + h * EB, EB, PAGE, 0, 1, row) for h in range(4)),
            )
        )
    srcs = [_wire(_ri("ctx", 0, 1, _kv_layout(buffers, tp=1, rank=0), heads=4))]
    dsts = [_wire(_ri("gen", 0, 1, _gqa_side(1, 1, heads=4, order="nhd")[0], heads=4))]
    _assert_transfer(srcs, dsts)


def test_a_round_robin_layout_meets_contiguous_heads():
    """Cells of each head striped over the page every fourth byte-cell (``step=4``), the
    four TP4 source ranks holding two heads each, a contiguous TP2 receiver."""

    def side(tp, rank):
        per = HEADS // tp
        buffers = []
        for name in ("key", "value"):
            off = len(buffers) * per * PAGE * EB
            buffers.append(
                BufferLayout(
                    layer_id=0,
                    role=name,
                    dtype="bf16",
                    spans=tuple(
                        ByteSpan(rank * per + i, 0, off + i * EB, EB, PAGE // 4, 0, 1, 4 * EB)
                        for i in range(per)
                    ),
                )
            )
        return _kv_layout(buffers, tp=tp, rank=rank)

    srcs = [_wire(_ri("ctx", r, 4, side(4, r))) for r in range(4)]
    dsts = [_wire(_ri("gen", r, 2, layout)) for r, layout in enumerate(_gqa_side(2, 2))]
    _assert_transfer(srcs, dsts)


def test_interleaved_mixed_dtype_records_in_one_pool():
    """Latent 8B (fp8_e4m3) and rope 4B (bf16) cells interleaved inside one record, the
    two ``BufferLayout``s of one physical pool, TP4 -> TP2."""
    record = 12

    def side(tp, rank):
        per = HEADS // tp
        begin = rank * per
        buffers = []
        for name, eb, elem_off, dtype in (
            ("latent", 8, 0, "fp8_e4m3"),
            ("rope", 4, 8, "bf16"),
        ):
            buffers.append(
                BufferLayout(
                    layer_id=0,
                    role=name,
                    dtype=dtype,
                    spans=tuple(
                        ByteSpan(begin + i, 0, i * PAGE * record + elem_off, eb, PAGE, 0, 1, record)
                        for i in range(per)
                    ),
                )
            )
        return _kv_layout(buffers, tp=tp, rank=rank, slot_bytes=per * PAGE * record + 0)

    srcs = [_wire(_ri("ctx", r, 4, side(4, r), heads=2)) for r in range(4)]
    dsts = [_wire(_ri("gen", r, 2, side(2, r), heads=4)) for r in range(2)]
    _assert_transfer(srcs, dsts)


def test_a_nonlinear_xor_swizzle_meets_dense_heads():
    """``phys_slot = t ^ h``: the swizzle no linear stride states, moved cell for cell
    into a dense HND receiver."""
    buffers = []
    for i, name in enumerate(("key", "value")):
        off = i * 4 * PAGE * EB
        buffers.append(
            BufferLayout(
                layer_id=0,
                role=name,
                dtype="bf16",
                spans=tuple(
                    ByteSpan(h, t, off + ((t ^ h) * 4 + h) * EB, EB)
                    for h in range(4)
                    for t in range(PAGE)
                ),
            )
        )
    srcs = [_wire(_ri("ctx", 0, 1, _kv_layout(buffers, tp=1, rank=0), heads=4))]
    dsts = [_wire(_ri("gen", 0, 1, _gqa_side(1, 1, heads=4)[0], heads=4))]
    _assert_transfer(srcs, dsts)


def test_pp_partial_overlap_transfers_only_shared_layers():
    """PP split: a 2-rank context stage holding one layer each feeds a generation rank
    holding both -- only the overlapping layer's cells move."""
    src0 = _wire(_ri("ctx", 0, 1, _gqa_side(1, 1, layers=(0,))[0], layer_counts=(1,)))
    src1 = _wire(_ri("ctx", 0, 1, _gqa_side(1, 1, layers=(1,))[0], layer_counts=(1, 1), pp_rank=1))
    dst = _wire(_ri("gen", 0, 1, _gqa_side(1, 1, layers=(0, 1))[0], heads=8, layer_counts=(2,)))
    _assert_transfer([src0, src1], [dst])


def test_helix_cp_pairs_a_cp_side_with_a_cp1_side():
    """Helix: the two CP parts of a CP2 context instance register with a CP1 generation
    instance and each sends only its own slots; a CP2 generation instance is rejected."""
    srcs = [_wire(_ri("ctx", r, 1, _gqa_side(1, 1)[0], heads=8, cp=(2, r))) for r in range(2)]
    dst = _wire(_ri("gen", 0, 1, _gqa_side(1, 1)[0], heads=8))
    # each CP rank owns the blocks of its residue class and sends only those slots
    _assert_transfer(
        srcs,
        [dst],
        src_slot_filter=lambda ri, pool: np.arange(pool.num_slots)[ri.cp_rank :: ri.cp_size],
    )

    bad = _wire(_ri("gen", 0, 1, _gqa_side(1, 1)[0], heads=8, cp=(2, 0)))
    with pytest.raises(ValueError, match="cp_size must be 1"):
        PeerRegistrar(srcs[0]).register(bad.instance_name, bad.instance_rank, bad)


def test_a_dtype_mismatch_fails_closed():
    src = _wire(_ri("ctx", 0, 1, _gqa_side(1, 1)[0], heads=8))
    fp8_layout = _gqa_side(1, 1)[0]._replace(
        pools=tuple(
            p._replace(buffers=tuple(b._replace(dtype="fp8_e4m3") for b in p.buffers))
            for p in _gqa_side(1, 1)[0].pools
        ),
    )
    dst = _wire(_ri("gen", 0, 1, fp8_layout, heads=8))
    with pytest.raises(ValueError, match="dtype differs"):
        PeerRegistrar(src).register(dst.instance_name, dst.instance_rank, dst)


def test_validate_unified_peer_rejects_unaligned_state_sizes():
    """The state TP-invariant: ``per-rank bytes * mamba_tp`` must agree on both sides."""
    small = BufferLayout(
        layer_id=0,
        role="conv_state:sec0",
        dtype="bf16",
        spans=(ByteSpan(0, 0, 0, EB, 8, 1, 0, EB),),
        tokens_per_pos=1,
    )
    big = small._replace(spans=(ByteSpan(0, 0, 0, EB, 24, 1, 0, EB),))
    src = _kv_layout((small,), tp=2, rank=0, page_tokens=1)
    dst = _kv_layout((big,), tp=1, rank=0, page_tokens=1)
    src = src._replace(pools=tuple(p._replace(is_state=True) for p in src.pools))
    dst = dst._replace(pools=tuple(p._replace(is_state=True) for p in dst.pools))
    with pytest.raises(ValueError, match="state"):
        validate_unified_peer(src, dst)


def test_match_unified_pools_pairs_by_role_and_layer_overlap():
    src = _gqa_side(2, 2)[0]
    dst = _gqa_side(1, 1)[0]
    pairs = match_unified_pools(
        _kv_layout(src.pools[0].buffers, tp=2, rank=0),
        _kv_layout(dst.pools[0].buffers, tp=1, rank=0),
    )
    assert len(pairs) == 1
    src_pool, dst_pool, mapper = pairs[0]
    assert src_pool.pool_idx == 0 == dst_pool.pool_idx and not mapper.is_ring


def test_replicated_state_passes_peer_check_and_moves_once():
    """Qwen4Exp-style replicated state (``PLE_CONV_STATE``-like): an ``is_state``
    pool whose buffer every rank holds whole (``dup_factor == tp``). TP4 -> TP2
    passes ``validate_unified_peer`` -- the TP-invariant global size is the
    per-rank size itself, not per-rank x mamba_tp -- and the fan-in election
    still moves the bytes exactly once per destination."""
    buf_size = 64

    def side(tp, rank):
        buf = BufferLayout(
            layer_id=0,
            role="ple_conv_state",
            dtype="bf16",
            spans=(ByteSpan(0, 0, 0, buf_size, 1, 0, 0, 0),),
            tokens_per_pos=1,
            dup_factor=tp,
        )
        layout = _kv_layout((buf,), tp=tp, rank=rank, page_tokens=1, num_slots=4)
        pools = tuple(p._replace(is_state=True) for p in layout.pools)
        groups = tuple(g._replace(is_state=True) for g in layout.layer_groups)
        return layout._replace(pools=pools, layer_groups=groups)

    srcs = [_wire(_ri("ctx", r, 4, side(4, r), heads=1)) for r in range(4)]
    dsts = [_wire(_ri("gen", r, 2, side(2, r), heads=1)) for r in range(2)]
    # both sides aggregate to one whole copy: 64 bytes, not 4x vs 2x that
    validate_unified_peer(srcs[0].kv_layout, dsts[0].kv_layout)
    _assert_transfer(srcs, dsts)


def test_ring_non_owner_sender_ranks_skip_instead_of_raising():
    """FP4-MLA rings TP4 -> TP2: the election lets only the owner ranks plan the
    ring copy -- a non-owner sender's ``get_unified_pool_mappers`` comes back
    empty instead of raising "incompatible rings"; a genuine ring mismatch
    (dtype, or a pool mixing ring and non-ring buffers) still raises."""
    src_slots, dst_slots = 19, 13

    def ring_layout(tp, rank, slots, dtype="bf16", extra=None):
        buffers = [
            BufferLayout(
                layer_id=0,
                role="mla_hp_tail",
                dtype=dtype,
                spans=(ByteSpan(0, 0, 0, 16, slots, 0, 1, 16),),
                tokens_per_pos=1,
                ring_slots=slots,
                dup_factor=tp,
            )
        ]
        if extra is not None:
            buffers.append(extra)
        slot = 16 * slots + (8 if extra is not None else 0)
        return _kv_layout(
            tuple(buffers), tp=tp, rank=rank, page_tokens=64, slot_bytes=slot, num_slots=2
        )

    dst = _wire(_ri("gen", 0, 2, ring_layout(2, 0, dst_slots), heads=1, is_mla=True))
    srcs = [
        _wire(_ri("ctx", r, 4, ring_layout(4, r, src_slots), heads=1, is_mla=True))
        for r in range(4)
    ]

    mappers = {}
    for r, src in enumerate(srcs):
        registrar = PeerRegistrar(src)
        registrar.register(dst.instance_name, dst.instance_rank, dst)
        mappers[r] = registrar.get_unified_pool_mappers(dst)
    # non-owner ranks skip the pool pair without a ValueError
    assert mappers[1] == [] and mappers[3] == []
    # owner ranks hold the ring mapper
    assert all(len(mappers[r]) == 1 and mappers[r][0][2].is_ring for r in (0, 2))

    # owner rank 0 copies bit-exact: last positions of the 19-slot ring land in
    # the 13-slot ring
    src_pool, dst_pool, mapper = mappers[0][0]
    assert mapper.retained_positions == dst_slots
    src_mem = _alloc(srcs[0].kv_layout)[0]
    dst_mem, dst_writes = _alloc(dst.kv_layout)
    for block in range(src_pool.num_slots):
        for _unit, cell, off, eb in expand_buffer(src_pool.buffers[0]):
            start = _ptr(src_pool, block, off)
            src_mem[start : start + eb] = _pat((block, 0, "mla_hp_tail", cell), eb)
    src_ptrs = np.array([src_pool.slot_ptr(s) for s in range(src_pool.num_slots)], dtype=np.int64)
    dst_ptrs = np.array([dst_pool.slot_ptr(s) for s in range(dst_pool.num_slots)], dtype=np.int64)
    ranges = [(10, 16)] * src_pool.num_slots
    for pair in mapper.map_positions(src_ptrs, dst_ptrs, ranges):
        nbytes = pair.src.memory.bytes_per_region
        for s_ptr, d_ptr in zip(pair.src.memory.ptrs, pair.dst.memory.ptrs):
            _copy(dst_mem, dst_writes, src_mem, int(s_ptr), int(d_ptr), nbytes)
    plan = intersect_pool_pair(srcs[0].kv_layout, dst.kv_layout, src_pool, dst_pool)
    for block in range(dst_pool.num_slots):
        for position in range(*ranges[block]):
            src_cell = position % plan.src_slots
            dst_cell = position % plan.dst_slots
            dst_off = plan.dst_layer_offsets[0] + dst_cell * plan.slot_bytes
            want = _pat((block, 0, "mla_hp_tail", src_cell), plan.slot_bytes)
            got = bytes(
                dst_mem[
                    _ptr(dst_pool, block, dst_off) : _ptr(dst_pool, block, dst_off)
                    + plan.slot_bytes
                ]
            )
            assert got == want, f"position {position} of block {block} corrupted"

    # genuine incompatibilities still refuse loudly
    bad_dtype = _wire(
        _ri(
            "gen",
            0,
            2,
            ring_layout(2, 0, dst_slots, dtype="fp8"),
            heads=1,
            is_mla=True,
        )
    )
    with pytest.raises(ValueError, match="dtype"):
        intersect_pool_pair(
            srcs[0].kv_layout,
            bad_dtype.kv_layout,
            srcs[0].kv_layout.pools[0],
            bad_dtype.kv_layout.pools[0],
        )
    extra = BufferLayout(
        layer_id=0,
        role="extra",
        dtype="bf16",
        spans=(ByteSpan(0, 0, 16 * src_slots, 8, 1, 0, 0, 8),),
        tokens_per_pos=1,
    )
    mixed_src = _wire(
        _ri(
            "ctx",
            0,
            4,
            ring_layout(4, 0, src_slots, extra=extra),
            heads=1,
            is_mla=True,
        )
    )
    with pytest.raises(ValueError, match="mix ring and non-ring"):
        intersect_pool_pair(
            mixed_src.kv_layout,
            dst.kv_layout,
            mixed_src.kv_layout.pools[0],
            dst.kv_layout.pools[0],
        )


# -- intersect & format edge cases --------------------------------------------------------------


def test_nhd_to_nhd_coalesces_one_segment_a_page():
    """Token-outer (NHD) on both ends places a token's heads back to back: the
    whole page of cells coalesces into one segment, not one per head."""
    buffers = [_nhd_buffer(0, "key", 0, 4, PAGE, 0, 4)]
    src = _kv_layout(buffers, tp=1, rank=0)
    dst = _kv_layout(buffers, tp=1, rank=0)
    result = intersect_pool_pair(src, dst, src.pools[0], dst.pools[0])
    assert result == (1, 1, [CopySeg(0, 0, 0, 0, 4 * PAGE * EB)])


def test_opaque_buffers_move_between_different_slot_offsets():
    """An opaque buffer may lie at another offset of the peer's slot: the bytes
    move whole, start to start -- while a pool of different page tokens or a
    gapped opaque buffer fails closed."""
    opaque_src = BufferLayout(
        layer_id=0,
        role="plan",
        dtype="int8",
        spans=(ByteSpan(0, 0, 0, 64, 1, 0, 0, 0),),
        opaque=True,
        tokens_per_pos=PAGE,
    )
    opaque_dst = opaque_src._replace(spans=(ByteSpan(0, 0, 128, 64, 1, 0, 0, 0),))
    src = _kv_layout([opaque_src], tp=1, rank=0, slot_bytes=256)
    dst = _kv_layout([opaque_dst], tp=1, rank=0, slot_bytes=256)
    _assert_transfer([_ri("ctx", 0, 1, src)], [_ri("gen", 0, 1, dst)])

    # different page tokens cannot realign an opaque extent
    dst_wide = _kv_layout([opaque_dst], tp=1, rank=0, page_tokens=2 * PAGE, slot_bytes=256)
    with pytest.raises(ValueError, match="cannot realign"):
        intersect_pool_pair(src, dst_wide, src.pools[0], dst_wide.pools[0])

    # a gapped opaque buffer is no buffer at all
    gapped = opaque_src._replace(
        spans=(
            ByteSpan(0, 0, 0, 32, 1, 0, 0, 0),
            ByteSpan(0, 1, 96, 32, 1, 0, 0, 0),
        ),
        tokens_per_pos=1,
    )
    with pytest.raises(ValueError, match="contiguous"):
        validate_pool(_kv_layout([gapped], tp=1, rank=0).pools[0])


def test_shared_buffers_split_across_layouts_move_byte_exact():
    """Two ``BufferLayout``s of the same ``(layer_id, role)`` -- a role's heads
    split over two span sets -- all move; the later never silently replaces
    the earlier."""
    src = _kv_layout(
        [
            _hnd_buffer(0, "key", 0, 2, PAGE, 0),
            _hnd_buffer(0, "key", 2, 2, PAGE, 2 * PAGE * EB),
        ],
        tp=1,
        rank=0,
    )
    dst = _kv_layout(
        [
            _hnd_buffer(0, "key", 0, 2, PAGE, 64),
            _hnd_buffer(0, "key", 2, 2, PAGE, 128),
        ],
        tp=1,
        rank=0,
        slot_bytes=256,
    )
    _assert_transfer([_ri("ctx", 0, 1, src)], [_ri("gen", 0, 1, dst)])

    # the same key stating two kinds of metadata is malformed
    bad = _kv_layout(
        [
            _hnd_buffer(0, "key", 0, 2, PAGE, 0),
            _hnd_buffer(0, "key", 2, 2, PAGE, 2 * PAGE * EB)._replace(tokens_per_pos=8),
        ],
        tp=1,
        rank=0,
    )
    with pytest.raises(ValueError, match="different metadata"):
        validate_pool(bad.pools[0])
    bad_dtype = _kv_layout(
        [
            _hnd_buffer(0, "key", 0, 2, PAGE, 0),
            _hnd_buffer(0, "key", 2, 2, PAGE, 2 * PAGE * EB)._replace(dtype="fp8"),
        ],
        tp=1,
        rank=0,
    )
    with pytest.raises(ValueError, match="different metadata"):
        validate_pool(bad_dtype.pools[0])


def test_format_digest_states_every_transfer_shaping_field():
    """``page_tokens``, ``slot_bytes`` and a buffer's ``pack_format`` all figure
    in the digest -- two pools differing in any of them never collide."""
    buf = _hnd_buffer(0, "key", 0, 2, PAGE, 0)
    pool = _kv_layout([buf], tp=1, rank=0).pools[0]
    digest = format_digest(pool)
    assert digest != format_digest(pool._replace(page_tokens=2 * PAGE))
    assert digest != format_digest(pool._replace(slot_bytes=pool.slot_bytes + EB))
    packed = pool._replace(buffers=(buf._replace(pack_format="fp8_ds_mla"),))
    assert digest != format_digest(packed)


def test_map_refuses_a_plain_mem_region():
    """``map()`` needs ``MemRegionGroup`` slot arrays on both ends; a bare
    ``MemRegion`` has no ``ptrs`` -- refuse it with ``TypeError`` up front."""
    mapper = UniversalSlotMapper((1, 1, [CopySeg(0, 0, 0, 0, 8)]))
    region = SpecRegion(memory=MemRegion(ptr=0, bytes=8))
    group = SpecRegion(
        memory=MemRegionGroup(ptrs=np.array([0], dtype=np.int64), bytes_per_region=8)
    )
    with pytest.raises(TypeError, match="MemRegionGroup"):
        mapper.map(region, group)
    with pytest.raises(TypeError, match="MemRegionGroup"):
        mapper.map(group, region)
    with pytest.raises(TypeError, match="MemRegionGroup"):
        mapper.map(region, region)

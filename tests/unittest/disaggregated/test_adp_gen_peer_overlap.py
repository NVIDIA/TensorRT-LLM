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
"""Layout coverage of the KV transfer from a PP4 or TEP4 context into an attention-DP rank.

The model geometry is that of a 62-layer target with 16 KV heads of 64 (full attention on layers
``layer % 4 == 1``, sliding window on the others) and a 5-layer sliding-window drafter with 8 KV
heads of 128 whose KV the context instance shares with the generation instance (global layer ids
62-66). The KV cache is FP8; the draft KV is BF16, or FP8 as an FP8 draft-KV build stores it.

Context instances:
  * PP4: one TP1 rank per stage, target layers split 15/16/16/15, the draft layers on the last
    stage (published instance-wide, as ``TRTLLM_PP_DFLASH_CONTEXT=1`` does).
  * TEP4: four TP ranks holding every layer, each with a quarter of the target and draft heads.

Generation instances: attention DP over 8 or 16 ranks (TP1 per DP group), every rank holding all
67 layers with all heads, plus the TEP4 generation instance of today's served layouts as a control.

For every generation rank the test drives the real ``PeerRegistrar`` the way the transfer does it:
the receiver's overlap picks the context writer ranks, each writer computes its own overlap,
owns the view pairs ``should_send_pool`` gives it, pairs the positional block tables and maps the
blocks with ``get_kv_map``. The fragments are then decoded on both sides to (global layer, K/V
buffer, global KV head, block ordinal) units of one head of one block, and every unit of every
view the generation rank holds must be written exactly once, from the matching unit of a context
rank. The checks also cover the writers' per-block byte shares that size a fan-in bounce region.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pytest

from tensorrt_llm._torch.disaggregation.native.mixers.attention.spec import AttentionInfo
from tensorrt_llm._torch.disaggregation.native.peer import PeerRegistrar
from tensorrt_llm._torch.disaggregation.native.rank_info import RankInfo
from tensorrt_llm._torch.disaggregation.native.transfer import Receiver, Sender
from tensorrt_llm._torch.disaggregation.resource.kv_extractor import KVRegionExtractorV1
from tensorrt_llm._torch.disaggregation.resource.page import (
    BUFFER_ENTRY_DTYPE,
    AttentionLayerGroup,
    CacheKind,
    KVCachePageTable,
    LocalLayer,
    MapperKind,
    PhysicalPool,
    PhysicalPoolGroup,
    PoolView,
)

pytestmark = pytest.mark.cpu_only

TARGET_LAYERS = 62
DRAFT_IDS = tuple(range(TARGET_LAYERS, TARGET_LAYERS + 5))
ALL_LAYERS = tuple(range(TARGET_LAYERS)) + DRAFT_IDS
PP_PARTITION = (15, 16, 16, 15)
TARGET_HEADS, TARGET_HEAD_DIM = 16, 64
DRAFT_HEADS, DRAFT_HEAD_DIM = 8, 128
TOKENS_PER_BLOCK = 32
WINDOW = 2048
NUM_SLOTS = 64
# Positional block tables span this many prompt blocks.
PROMPT_BLOCKS = 12
KV_ROLES = frozenset({"key", "value"})
FULL_LG, SWA_LG = 0, 1
# Sliding-window blocks the context side has evicted and the generation side never holds; both
# sides hold the remaining ordinals of a sliding-window group.
CTX_SWA_HOLES, GEN_SWA_HOLES = 2, 3


def _is_full(layer: int) -> bool:
    return layer < TARGET_LAYERS and layer % 4 == 1


@dataclass
class _Unit:
    """One decoded byte range: one KV head of one buffer of one layer in one block."""

    global_layer: int
    buffer: int
    global_head: int
    ordinal: int


@dataclass
class _PoolDirectory:
    """Address decoding of one physical pool of one rank."""

    base: int
    slot_bytes: int
    lg_idx: int
    # Per buffer entry, sorted by offset: (offset, size, global layer, buffer index, heads,
    # first global head).
    entries: List[Tuple[int, int, int, int, int, int]]
    offsets: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        self.entries.sort()
        self.offsets = np.array([entry[0] for entry in self.entries], dtype=np.int64)


@dataclass
class _Rank:
    """One rank of a context or generation instance: its rank info, page table and block tables."""

    rank_info: RankInfo
    page_table: KVCachePageTable
    pools: List[_PoolDirectory]
    # Positional block table per layer group (physical block id per prompt block, -1 = not held).
    block_tables: List[np.ndarray]
    ordinal_of_block: List[Dict[int, int]]

    def decode(self, address: int) -> Tuple[_PoolDirectory, int, int]:
        """(pool, block id, slot offset) of an address."""
        for pool in self.pools:
            if pool.base <= address < pool.base + pool.slot_bytes * NUM_SLOTS:
                rel = address - pool.base
                return pool, rel // pool.slot_bytes, rel % pool.slot_bytes
        raise AssertionError(f"address {address:#x} is outside every pool of this rank")

    def units(self, address: int, size: int) -> List[Tuple[_Unit, int]]:
        """Decode a fragment into whole (head, buffer, layer, block) units with their byte size."""
        pool, block, offset = self.decode(address)
        ordinal = self.ordinal_of_block[pool.lg_idx].get(block)
        assert ordinal is not None, f"block {block} is not in this request's table"
        assert offset + size <= pool.slot_bytes, "fragment crosses a slot boundary"
        units = []
        end = offset + size
        while offset < end:
            index = int(np.searchsorted(pool.offsets, offset, side="right")) - 1
            entry_off, entry_size, layer, buffer, heads, first_head = pool.entries[index]
            head_bytes = entry_size // heads
            rel = offset - entry_off
            assert rel % head_bytes == 0, "fragment starts inside a KV head"
            assert offset + head_bytes <= end, "fragment ends inside a KV head"
            units.append(
                (_Unit(layer, buffer, first_head + rel // head_bytes, ordinal), head_bytes)
            )
            offset += head_bytes
        return units


def _view(pool_idx: int, layers: List[Tuple[int, int]], heads: int, head_bytes: int) -> PoolView:
    """A K/V view of ``(local id, global id)`` layers packed layer-major as [K | V] per layer."""
    buffer_bytes = heads * head_bytes
    entries = []
    for slot_position, (local_id, _) in enumerate(layers):
        start = slot_position * 2 * buffer_bytes
        entries.append((local_id, start, buffer_bytes))
        entries.append((local_id, start + buffer_bytes, buffer_bytes))
    return PoolView(
        pool_idx=pool_idx,
        buffer_entries=np.array(entries, dtype=BUFFER_ENTRY_DTYPE),
        pool_role=KV_ROLES,
        mapper_kind=MapperKind.INDEXED,
        bytes_per_layer=2 * buffer_bytes,
        num_kv_heads=heads,
    )


def _make_rank(
    *,
    name: str,
    uid: int,
    rank: int,
    tp_size: int,
    tp_rank: int,
    pp_size: int,
    pp_rank: int,
    layers: List[int],
    layer_num_per_pp: List[int],
    head_shards: int,
    head_shard: int,
    attention_dp: bool,
    draft_bytes: int,
    rng: np.random.Generator,
    swa_holes: int,
    draft_context_keep_tokens: int = 0,
    reuses_cached_blocks: bool = False,
) -> _Rank:
    """Build one rank with real ``KVCachePageTable`` / ``RankInfo`` objects.

    ``layers`` are the global layer ids this rank holds, in its local (internal) order; draft
    layers sit in the sliding-window layer group in a pool of their own. Pool base addresses are
    unique per (rank, pool) so that every fragment address decodes to exactly one place.
    """
    target_heads = TARGET_HEADS // head_shards
    draft_heads = DRAFT_HEADS // head_shards
    target_head_bytes = TOKENS_PER_BLOCK * TARGET_HEAD_DIM  # FP8: 1 byte per element
    draft_head_bytes = TOKENS_PER_BLOCK * DRAFT_HEAD_DIM * draft_bytes
    local = list(enumerate(layers))
    full = [(lid, gid) for lid, gid in local if _is_full(gid)]
    swa = [(lid, gid) for lid, gid in local if gid < TARGET_LAYERS and not _is_full(gid)]
    draft = [(lid, gid) for lid, gid in local if gid in DRAFT_IDS]

    groups = []  # (layer group index, views, [(layers, heads, head_bytes, first head)])
    groups.append((FULL_LG, [(full, target_heads, target_head_bytes)]))
    swa_views = [(swa, target_heads, target_head_bytes)]
    if draft:
        swa_views.append((draft, draft_heads, draft_head_bytes))
    groups.append((SWA_LG, swa_views))

    layer_groups, pool_groups, directories = [], [], []
    for lg_idx, views in groups:
        pool_views, pools = [], []
        group_layers = []
        for pool_idx, (view_layers, heads, head_bytes) in enumerate(views):
            view = _view(pool_idx, view_layers, heads, head_bytes)
            base = (uid << 40) | ((lg_idx * 4 + pool_idx + 1) << 34)
            slot_bytes = len(view_layers) * view.bytes_per_layer
            pools.append(
                PhysicalPool(base_address=base, slot_bytes=slot_bytes, num_slots=NUM_SLOTS)
            )
            pool_views.append(view)
            group_layers += view_layers
            first_head = head_shard * heads
            directories.append(
                _PoolDirectory(
                    base=base,
                    slot_bytes=slot_bytes,
                    lg_idx=lg_idx,
                    entries=[
                        (
                            int(entry["offset"]),
                            int(entry["size"]),
                            dict(view_layers)[int(entry["local_layer_id"])],
                            position % 2,
                            heads,
                            first_head,
                        )
                        for position, entry in enumerate(view.buffer_entries)
                    ],
                )
            )
        layer_groups.append(
            AttentionLayerGroup(
                pool_group_idx=len(pool_groups),
                kv_head_num_per_rank=target_heads,
                sliding_window_size=None if lg_idx == FULL_LG else WINDOW,
                local_layers=[LocalLayer(lid, gid) for lid, gid in sorted(group_layers)],
                pool_views=pool_views,
            )
        )
        pool_groups.append(PhysicalPoolGroup(pools=pools))
    page_table = KVCachePageTable(
        tokens_per_block=TOKENS_PER_BLOCK, layer_groups=layer_groups, pool_groups=pool_groups
    )

    block_tables, ordinal_of_block = [], []
    for lg_idx in (FULL_LG, SWA_LG):
        ids = rng.permutation(NUM_SLOTS)[:PROMPT_BLOCKS].astype(np.int64)
        if lg_idx == SWA_LG and swa_holes:
            # Sliding-window blocks this side no longer (or never) holds.
            ids[:swa_holes] = -1
        block_tables.append(ids)
        ordinal_of_block.append({int(b): i for i, b in enumerate(ids) if b >= 0})

    rank_info = RankInfo(
        instance_name=name,
        instance_rank=rank,
        tp_size=tp_size,
        tp_rank=tp_rank,
        pp_size=pp_size,
        pp_rank=pp_rank,
        dp_size=tp_size if attention_dp else 1,
        dp_rank=tp_rank if attention_dp else 0,
        layer_num_per_pp=list(layer_num_per_pp),
        sender_endpoints=[],
        self_endpoint="",
        transfer_engine_info=b"",
        attention=AttentionInfo(
            kv_heads_per_rank=target_heads,
            tokens_per_block=TOKENS_PER_BLOCK,
            dims_per_head=TARGET_HEAD_DIM,
            element_bytes=1,
            enable_attention_dp=attention_dp,
            is_mla=False,
        ),
        page_table=page_table,
        num_draft_layers=len(DRAFT_IDS),
        draft_context_keep_tokens=draft_context_keep_tokens,
        reuses_cached_blocks=reuses_cached_blocks,
    )
    return _Rank(rank_info, page_table, directories, block_tables, ordinal_of_block)


def _context_instance(layout: str, draft_bytes: int, seed: int) -> List[_Rank]:
    rng = np.random.default_rng(seed)
    ranks = []
    if layout == "pp4":
        per_stage = list(PP_PARTITION)
        per_stage[-1] += len(DRAFT_IDS)
        for stage in range(4):
            start = sum(PP_PARTITION[:stage])
            layers = list(range(start, start + PP_PARTITION[stage]))
            if stage == 3:
                layers += list(DRAFT_IDS)
            ranks.append(
                _make_rank(
                    name="ctx",
                    uid=0x100 + stage,
                    rank=stage,
                    tp_size=1,
                    tp_rank=0,
                    pp_size=4,
                    pp_rank=stage,
                    layers=layers,
                    layer_num_per_pp=per_stage,
                    head_shards=1,
                    head_shard=0,
                    attention_dp=False,
                    draft_bytes=draft_bytes,
                    rng=rng,
                    swa_holes=CTX_SWA_HOLES,
                    draft_context_keep_tokens=WINDOW + 8,
                )
            )
    elif layout == "tep4":
        for tp_rank in range(4):
            ranks.append(
                _make_rank(
                    name="ctx",
                    uid=0x100 + tp_rank,
                    rank=tp_rank,
                    tp_size=4,
                    tp_rank=tp_rank,
                    pp_size=1,
                    pp_rank=0,
                    layers=list(ALL_LAYERS),
                    layer_num_per_pp=[len(ALL_LAYERS)],
                    head_shards=4,
                    head_shard=tp_rank,
                    attention_dp=False,
                    draft_bytes=draft_bytes,
                    rng=rng,
                    swa_holes=CTX_SWA_HOLES,
                    draft_context_keep_tokens=WINDOW + 8,
                )
            )
    else:
        raise ValueError(layout)
    return ranks


def _generation_instance(
    layout: str, draft_bytes: int, seed: int, name: str = "gen", uid_base: int = 0x200
) -> List[_Rank]:
    rng = np.random.default_rng(seed + 1000)
    if layout.startswith("adp"):
        size, shards, attention_dp = int(layout[3:]), 1, True
    elif layout == "tep4":
        size, shards, attention_dp = 4, 4, False
    else:
        raise ValueError(layout)
    return [
        _make_rank(
            name=name,
            uid=uid_base + rank,
            rank=rank,
            tp_size=size,
            tp_rank=rank,
            pp_size=1,
            pp_rank=0,
            layers=list(ALL_LAYERS),
            layer_num_per_pp=[len(ALL_LAYERS)],
            head_shards=shards,
            head_shard=0 if attention_dp else rank,
            attention_dp=attention_dp,
            draft_bytes=draft_bytes,
            rng=rng,
            # The generation side keeps only the window's blocks of a sliding-window group.
            swa_holes=GEN_SWA_HOLES,
        )
        for rank in range(size)
    ]


def _registrar(rank: _Rank) -> PeerRegistrar:
    return PeerRegistrar(rank.rank_info, KVRegionExtractorV1(rank.page_table))


def _units_per_generation_rank(gen_layout: str) -> int:
    """Units one generation rank must receive.

    That is every layer, buffer and held head of every block both sides hold: all prompt blocks
    of the full-attention group and the shared tail of the sliding-window group.
    """
    head_shards = 4 if gen_layout == "tep4" else 1
    full_layers = sum(1 for layer in range(TARGET_LAYERS) if _is_full(layer))
    swa_layers = TARGET_LAYERS - full_layers
    swa_blocks = PROMPT_BLOCKS - max(CTX_SWA_HOLES, GEN_SWA_HOLES)
    target = (full_layers * PROMPT_BLOCKS + swa_layers * swa_blocks) * TARGET_HEADS
    draft = len(DRAFT_IDS) * swa_blocks * DRAFT_HEADS
    return 2 * (target + draft) // head_shards


@dataclass
class _Writes:
    """Everything the context writers send to one generation rank."""

    writer_ranks: List[int]
    # (writer rank, src address, dst address, size)
    fragments: List[Tuple[int, int, int, int]]
    # writer rank -> bytes per layer group of one block
    bytes_per_block: Dict[int, List[int]]
    aux_senders: List[int]
    receiver_overlap: object


def _transfer(
    ctx: List[_Rank],
    gen_rank: _Rank,
    drop_writer: Optional[int] = None,
    senders: Optional[Dict[int, PeerRegistrar]] = None,
) -> _Writes:
    """Run the receiver's and every writer's side of one request into ``gen_rank``.

    Each writer gets a fresh registrar unless ``senders`` gives the long-lived registrar of every
    context rank, with every generation rank already registered on it, as a serving context
    worker keeps them.
    """
    gen_ri = gen_rank.rank_info
    receiver = _registrar(gen_rank)
    ctx_ri = ctx[0].rank_info
    overlap = receiver.get_peer_overlap(ctx_ri, ctx_ri.dp_rank)
    writers = list(overlap.ranks)
    for writer in writers:
        receiver.register("ctx", writer, ctx[writer].rank_info)

    fragments, bytes_per_block, aux_senders = [], {}, []
    for writer in writers:
        if writer == drop_writer:
            continue
        src_rank = ctx[writer]
        if senders is None:
            sender = _registrar(src_rank)
            sender.register(gen_ri.instance_name, gen_ri.instance_rank, gen_ri)
        else:
            sender = senders[writer]
        targets = sender.get_peer_overlap(gen_ri, gen_ri.dp_rank)
        # The writer waits for the request info of every generation rank of the request's DP
        # group; under attention DP that is the receiving rank alone.
        if gen_ri.attention.enable_attention_dp:
            assert targets.ranks == [gen_ri.instance_rank], (writer, targets.ranks)
        else:
            assert gen_ri.instance_rank in targets.ranks, (writer, targets.ranks)
        if sender.should_send_aux(gen_ri):
            aux_senders.append(writer)
        shares = [0] * len(gen_rank.page_table.layer_groups)
        for (self_lg, self_pi), (peer_lg, peer_pi) in sender.get_pool_mapping(gen_ri).items():
            if not sender.should_send_pool(targets, gen_ri, self_lg, self_pi):
                continue
            src_ids, dst_ids = Sender._pair_ordinals(
                src_rank.block_tables[self_lg], gen_rank.block_tables[peer_lg]
            )
            if src_ids.size == 0:
                continue
            src = sender.self_extractor.extract(src_ids, self_lg, self_pi)
            dst = sender.peer_extractor(gen_ri.instance_name, gen_ri.instance_rank).extract(
                dst_ids, peer_lg, peer_pi
            )
            mapped = sender.get_kv_map(gen_ri, (self_lg, self_pi), (peer_lg, peer_pi)).map(src, dst)
            for pair in mapped if isinstance(mapped, list) else [mapped]:
                size = int(pair.src.memory.bytes_per_region)
                assert size == int(pair.dst.memory.bytes_per_region)
                for s, d in zip(pair.src.memory.ptrs.tolist(), pair.dst.memory.ptrs.tolist()):
                    fragments.append((writer, int(s), int(d), size))
                shares[peer_lg] += size * pair.src.memory.ptrs.size // src_ids.size
        bytes_per_block[writer] = shares
    return _Writes(writers, fragments, bytes_per_block, aux_senders, overlap)


def _expected_units(gen_rank: _Rank, ctx: List[_Rank]) -> Dict[Tuple[int, int, int, int], int]:
    """Every (layer, buffer, head, ordinal) unit both sides hold, with its byte size."""
    held_by_ctx = [set(), set()]
    for rank in ctx:
        for lg_idx in (FULL_LG, SWA_LG):
            held_by_ctx[lg_idx] |= set(rank.ordinal_of_block[lg_idx].values())
    expected = {}
    for pool in gen_rank.pools:
        ordinals = sorted(
            set(gen_rank.ordinal_of_block[pool.lg_idx].values()) & held_by_ctx[pool.lg_idx]
        )
        for _, size, layer, buffer, heads, first_head in pool.entries:
            for head in range(heads):
                for ordinal in ordinals:
                    expected[(layer, buffer, first_head + head, ordinal)] = size // heads
    return expected


def _check_coverage(ctx: List[_Rank], gen_rank: _Rank, writes: _Writes) -> int:
    """Every expected unit is written exactly once from the matching context unit."""
    written: Dict[Tuple[int, int, int, int], int] = {}
    for writer, src, dst, size in writes.fragments:
        src_units = ctx[writer].units(src, size)
        dst_units = gen_rank.units(dst, size)
        assert len(src_units) == len(dst_units), "source and destination split differently"
        for (src_unit, src_bytes), (dst_unit, dst_bytes) in zip(src_units, dst_units):
            assert src_bytes == dst_bytes
            assert src_unit == dst_unit, f"writer {writer} sends {src_unit} into {dst_unit}"
            key = (dst_unit.global_layer, dst_unit.buffer, dst_unit.global_head, dst_unit.ordinal)
            written[key] = written.get(key, 0) + 1
    duplicated = sorted(key for key, count in written.items() if count > 1)
    assert not duplicated, f"{len(duplicated)} units written more than once, e.g. {duplicated[:3]}"
    expected = _expected_units(gen_rank, ctx)
    missing = sorted(set(expected) - set(written))
    assert not missing, f"{len(missing)} units never written, e.g. {missing[:3]}"
    extra = sorted(set(written) - set(expected))
    assert not extra, f"{len(extra)} units written that the request does not hold, e.g. {extra[:3]}"
    return len(written)


GEN_LAYOUTS = ("adp8", "adp16")
CTX_LAYOUTS = ("pp4", "tep4")


@pytest.mark.parametrize("draft_bytes", [2, 1], ids=["bf16_draft_kv", "fp8_draft_kv"])
@pytest.mark.parametrize("gen_layout", GEN_LAYOUTS + ("tep4",))
@pytest.mark.parametrize("ctx_layout", CTX_LAYOUTS)
def test_every_unit_of_every_view_is_written_once(ctx_layout, gen_layout, draft_bytes):
    ctx = _context_instance(ctx_layout, draft_bytes, seed=7)
    gen = _generation_instance(gen_layout, draft_bytes, seed=7)
    views_seen = set()
    for gen_rank in gen:
        writes = _transfer(ctx, gen_rank)
        units = _check_coverage(ctx, gen_rank, writes)
        assert units == _units_per_generation_rank(gen_layout)
        # Exactly one writer carries the auxiliary buffers.
        assert len(writes.aux_senders) == 1, writes.aux_senders
        for writer in writes.writer_ranks:
            for (self_lg, self_pi), _ in (
                _registrar(ctx[writer]).get_pool_mapping(gen_rank.rank_info).items()
            ):
                views_seen.add((writer, self_lg, self_pi))
    # The full-attention, sliding-window target and draft views all took part.
    if ctx_layout == "pp4":
        assert (3, SWA_LG, 1) in views_seen, "the draft view of the last stage never matched"
        assert {stage for stage, lg, _ in views_seen if lg == FULL_LG} == {0, 1, 2, 3}
    else:
        assert {(rank, lg, pi) for rank, lg, pi in views_seen} >= {
            (rank, lg, pi) for rank in range(4) for lg, pi in ((0, 0), (1, 0), (1, 1))
        }


@pytest.mark.parametrize("gen_layout", GEN_LAYOUTS)
@pytest.mark.parametrize("ctx_layout", CTX_LAYOUTS)
def test_long_lived_context_registrars_serve_every_generation_rank(ctx_layout, gen_layout):
    """One registrar per context rank serves every rank of two generation instances.

    A context worker keeps one ``PeerRegistrar`` for all its peers, so the overlap, pool-mapping
    and mapper caches of one generation rank must never answer for another rank or instance.
    """
    ctx = _context_instance(ctx_layout, 2, seed=31)
    gens = [
        _generation_instance(gen_layout, 2, seed=31, name="gen-a", uid_base=0x200),
        _generation_instance(gen_layout, 2, seed=37, name="gen-b", uid_base=0x300),
    ]
    senders = {rank: _registrar(ctx[rank]) for rank in range(len(ctx))}
    for sender in senders.values():
        for gen in gens:
            for gen_rank in gen:
                ri = gen_rank.rank_info
                sender.register(ri.instance_name, ri.instance_rank, ri)
    # Requests arrive in an order unrelated to the rank order, and each rank takes two.
    order = [(g, r) for r in reversed(range(len(gens[0]))) for g in (1, 0)]
    order += [(g, r) for g, r in reversed(order)]
    for g, r in order:
        gen_rank = gens[g][r]
        writes = _transfer(ctx, gen_rank, senders=senders)
        assert _check_coverage(ctx, gen_rank, writes) == _units_per_generation_rank(gen_layout)
        assert len(writes.aux_senders) == 1, writes.aux_senders


@pytest.mark.parametrize("gen_layout", GEN_LAYOUTS)
def test_tep4_context_fans_in_four_head_shards(gen_layout):
    ctx = _context_instance("tep4", 2, seed=11)
    gen = _generation_instance(gen_layout, 2, seed=11)
    for gen_rank in gen:
        writes = _transfer(ctx, gen_rank)
        overlap = writes.receiver_overlap
        assert writes.writer_ranks == [0, 1, 2, 3]
        assert (overlap.overlap_tp_size, overlap.overlap_pp_size) == (4, 1)
        # Target views (16 heads) and draft views (8 heads) both split 4:1 with no duplication,
        # so no view pair carries its own factor and an equal fan-in bounce split is exact.
        assert (overlap.duplicate_head_factor, overlap.peer_duplicate_head_factor) == (1, 1)
        assert overlap.view_duplicate_head_factors == {}
        assert Receiver._fanin_bounce_safe(overlap, ctx[0].rank_info, gen_rank.page_table)
        shares = list(writes.bytes_per_block.values())
        assert all(share == shares[0] for share in shares), shares
        for writer in range(4):
            sender = _registrar(ctx[writer])
            sender.register("gen", gen_rank.rank_info.instance_rank, gen_rank.rank_info)
            sender_overlap = sender.get_peer_overlap(gen_rank.rank_info, gen_rank.rank_info.dp_rank)
            assert sender_overlap.view_duplicate_head_factors == {}
            assert (
                sender_overlap.duplicate_head_factor,
                sender_overlap.peer_duplicate_head_factor,
            ) == (1, 1)


@pytest.mark.parametrize("draft_bytes", [2, 1], ids=["bf16_draft_kv", "fp8_draft_kv"])
@pytest.mark.parametrize("gen_layout", GEN_LAYOUTS)
def test_pp4_context_fans_in_four_stages_with_exact_writer_shares(gen_layout, draft_bytes):
    ctx = _context_instance("pp4", draft_bytes, seed=13)
    gen = _generation_instance(gen_layout, draft_bytes, seed=13)
    for gen_rank in gen:
        writes = _transfer(ctx, gen_rank)
        overlap = writes.receiver_overlap
        assert writes.writer_ranks == [0, 1, 2, 3]
        assert (overlap.overlap_tp_size, overlap.overlap_pp_size) == (1, 4)
        assert overlap.view_duplicate_head_factors == {}
        # The stages hold 15/16/16/20 layers (the drafter's five on the last), so the equal split
        # is refused and the exact per-writer layout must match what each stage really sends.
        assert not Receiver._fanin_bounce_safe(overlap, ctx[0].rank_info, gen_rank.page_table)
        per_writer = Receiver._compute_pp_fanin_writer_block_bytes(
            overlap, ctx[0].rank_info, gen_rank.page_table
        )
        assert per_writer is not None
        sent = [writes.bytes_per_block[writer] for writer in writes.writer_ranks]
        # A block ordinal the writer did not send still has its reserved share; compare the
        # per-block share of the blocks that move.
        assert per_writer == sent, (per_writer, sent)


@pytest.mark.parametrize("ctx_layout", CTX_LAYOUTS)
def test_coverage_check_catches_a_missing_writer(ctx_layout):
    ctx = _context_instance(ctx_layout, 2, seed=17)
    gen_rank = _generation_instance("adp8", 2, seed=17)[5]
    writes = _transfer(ctx, gen_rank, drop_writer=2)
    with pytest.raises(AssertionError, match="never written"):
        _check_coverage(ctx, gen_rank, writes)


def test_coverage_check_catches_a_duplicated_write():
    ctx = _context_instance("tep4", 2, seed=19)
    gen_rank = _generation_instance("adp16", 2, seed=19)[9]
    writes = _transfer(ctx, gen_rank)
    writes.fragments.append(writes.fragments[len(writes.fragments) // 2])
    with pytest.raises(AssertionError, match="more than once"):
        _check_coverage(ctx, gen_rank, writes)


def test_coverage_check_catches_a_head_shard_written_to_the_wrong_place():
    ctx = _context_instance("tep4", 2, seed=29)
    gen_rank = _generation_instance("adp8", 2, seed=29)[2]
    writes = _transfer(ctx, gen_rank)
    first = next(i for i, f in enumerate(writes.fragments) if f[0] == 0)
    second = next(
        i
        for i, f in enumerate(writes.fragments)
        if f[0] == 1 and f[3] == writes.fragments[first][3]
    )
    a, b = writes.fragments[first], writes.fragments[second]
    writes.fragments[first] = (a[0], a[1], b[2], a[3])
    writes.fragments[second] = (b[0], b[1], a[2], b[3])
    with pytest.raises(AssertionError, match="sends"):
        _check_coverage(ctx, gen_rank, writes)


@pytest.mark.parametrize("ctx_layout", CTX_LAYOUTS)
def test_reusing_adp_generation_rank_refuses_a_windowed_draft_context(ctx_layout):
    """A reusing generation rank is refused against a windowed draft context.

    It would read draft rows the context never wrote, which is why every ADP generation recipe
    keeps block reuse off.
    """
    ctx = _context_instance(ctx_layout, 2, seed=23)
    rng = np.random.default_rng(23)
    gen_rank = _make_rank(
        name="gen",
        uid=0x2FF,
        rank=3,
        tp_size=8,
        tp_rank=3,
        pp_size=1,
        pp_rank=0,
        layers=list(ALL_LAYERS),
        layer_num_per_pp=[len(ALL_LAYERS)],
        head_shards=1,
        head_shard=0,
        attention_dp=True,
        draft_bytes=2,
        rng=rng,
        swa_holes=3,
        reuses_cached_blocks=True,
    )
    with pytest.raises(ValueError, match="enable_block_reuse=false"):
        _registrar(gen_rank).register("ctx", 0, ctx[0].rank_info)


def test_layer_groups_are_the_page_table_kinds():
    """Guard the fixture: both layer groups are paged and the views are head-sharded K/V."""
    for rank in _context_instance("pp4", 2, seed=1) + _generation_instance("adp8", 2, seed=1):
        for layer_group in rank.page_table.layer_groups:
            assert layer_group.kind == CacheKind.PAGED
            for view in layer_group.pool_views:
                assert view.mapper_kind == MapperKind.INDEXED and view.num_kv_heads

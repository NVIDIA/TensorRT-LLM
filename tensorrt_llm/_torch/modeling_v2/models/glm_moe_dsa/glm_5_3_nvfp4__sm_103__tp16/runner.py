# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Persistent TP16 decoder-layer kernel for one request and eight verify tokens.

The weights and multicast buffers belong to this target instance. Each launch clears the next
of three workspace copies, so every eligible forward replaces the same complete MoE-layer sequence.
"""

from __future__ import annotations

import math
import os
import struct
import weakref

import torch

from tensorrt_llm._torch.distributed.ops import (
    _get_mnnvl_workspace_comm,
    _make_mnnvl_mcast_buffer,
    _mnnvl_workspace_all_succeeded,
)
from tensorrt_llm._utils import prefer_pinned
from tensorrt_llm.bindings import DataType
from tensorrt_llm.logger import logger
from tensorrt_llm.mapping import Mapping

from . import native_ops

# Parameter block fields, in the order of glm52::Param.
_FIELDS = [
    "Magic",
    "KvBase",
    "StrideRows",
    "LayerRows",
    "MaxBlocks",
    "Rope",
    "WFa",
    "WQb",
    "WLg",
    "WO",
    "WR",
    "WGu",
    "WD",
    "GammaKv",
    "GammaPost",
    "GammaNext",
    "RouterBias",
    "W13",
    "S13",
    "W2",
    "S2",
    "Alpha1",
    "Alpha2",
    "Arena",
    "PartO",
    "PartStats",
    "Fc2out",
    "H1Mc",
    "H1Uc",
    "H2Mc",
    "H2Uc",
    "HopBytes",
    "Rank",
    "Counters",
    "State",
    "Err",
    "Roles",
    "RoleSmem",
    "RoleIssue",
    "MaxRoles",
    "TimeoutNs",
    "Stamps",
    "Flags",
    "Copy",
    "NumCopies",
    "Leader",
    "IdxWq",
    "IdxKnW",
    "IdxKnB",
    "IdxRope",
    "IdxPool",
    "IdxBlockStride",
    "IdxTmap",
    "IdxBlocks",
    "IdxCand",
    "TopkOut",
    "IdxDebug",
    "IdxDebugLd",
    "IdxDebug2",
    "TkUc",
    "TkMc",
    "QuantFc1",
    "QuantFc2",
]
_P = {name: i for i, name in enumerate(_FIELDS)}

# Stage codes (glm52::Stage).
_ST = dict(
    FusedA=1,
    Qb=2,
    KvAppend=3,
    Attn=4,
    Merge=5,
    Oproj=7,
    Clear=8,
    H1=9,
    RouterGemv=10,
    SharedGu=12,
    Moe=13,
    Owner=14,
    H2=15,
    OwnerShared=16,
    IdxK=17,
    IdxQ=18,
    IdxSel=19,
    OprojLg=20,
)
_CTAS = 152
_SG_FIRST = 32
_OS_FIRST = 64
_H1_FIRST = 112
_MAX_ROLES = 16
_SMEM_MAIN = 200704
_SMEM_FIXED = 16384 + 3072 + 3072  # reduction, residual and small areas after the unit regions
# The attention's working set sits at the top of shared memory (into the reduction area, unused by the attention), so
# the o_proj weights of the same CTA can land at [0, 128 KiB) while it runs.
_ATTN_OFF = 131072
_HOP_BYTES = 8 * 16 * 6144 * 2
_TK_BYTES = 8 * 2048 * 4  # the leader's top-k exchange per launch copy (glm52::kTkBytes)
_ARENA_BYTES = (
    2174720
    + 8 * 6144 * 2
    + 3 * 8 * 4 * 512 * 2
    + 8 * 6144 * 2
    + 8 * 4 * 4
    + 8 * 4 * 192 * 2
    + 8 * 4 * 256 * 2
)  # glm52::kArenaBytes, including the BF16 pre-absorption Q and expanded V.

_FLAGS = 35520
_FLAG_EARLY_X = 32768
_FLAG_NEXT_CHAINED = 32

_HOP_SLOT_CLEAR_UNITS = 2 * _HOP_BYTES // 16384
_HOP_CLEAR_UNITS = (2 * _HOP_BYTES + _TK_BYTES) // 16384
_CLEAR_UNITS = _HOP_CLEAR_UNITS + (_ARENA_BYTES + 16383) // 16384
# Shared-memory bytes of a unit's region (weights, or the working set of the dynamic stages).
_UNIT_BYTES = {
    _ST["FusedA"]: 96 * 2048,
    _ST["Qb"]: 3 * 32 * 2048,
    _ST["Attn"]: 128 * 592 + 8 * 592 + 8 * 144 + 2 * 64 * 4 + 8 * 16 * 4,
    _ST["Oproj"]: 2 * 32 * 2048,
    _ST["RouterGemv"]: 24 * 2048,
    _ST["SharedGu"]: 2 * 24 * 2048,
    _ST["Moe"]: 3 * 55296 + 32768 + 1024,
    _ST["IdxQ"]: 2 * 32 * 2048,
    _ST["IdxSel"]: 200704,  # glm52::kSelTotal (the row shard's logits past the K rounds' region)
}
# Stages whose shared memory is written by their own code (their region must be free when they start).
_DYNAMIC = {_ST["Attn"], _ST["Moe"], _ST["IdxSel"]}


def pack_bf16(w: torch.Tensor) -> torch.Tensor:
    """[M, K] BF16 -> [M/16, K/64, 2048] bytes: per (tile, chunk) pieces p = (row half, element half) of 32 threads x
    16 B; thread (g, c) holds row g's (pieces 0-1) and row g + 8's (2-3) elements [64 q + 16 c, +16)."""
    m, k = w.shape
    assert w.dtype == torch.bfloat16 and m % 16 == 0 and k % 64 == 0
    v = w.contiguous().view(m // 16, 2, 8, k // 64, 4, 2, 8)  # tile, rh, g, q, c, eh, e8
    v = v.permute(0, 3, 1, 5, 2, 4, 6)  # tile, q, rh, eh, g, c, e8
    return v.contiguous().view(torch.uint8).reshape(m // 16, k // 64, 2048)


def swizzle_64b(t: torch.Tensor) -> torch.Tensor:
    """[..., R, 64] bytes -> the SWIZZLE_64B layout of 8-row x 64 B atoms: 16-byte chunk c of row r goes to chunk
    c ^ ((r >> 1) & 3) of its row."""
    *lead, rows, width = t.shape
    assert width == 64
    v = t.reshape(-1, rows, 4, 16)
    r = torch.arange(rows, device=t.device).view(rows, 1)
    dst = torch.arange(4, device=t.device).view(1, 4) ^ ((r >> 1) & 3)
    out = torch.empty_like(v)
    out.scatter_(2, dst.view(1, rows, 4, 1).expand(v.shape[0], rows, 4, 16), v)
    return out.view(*lead, rows, 64)


def _u8(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.uint8)


def build_roles(leader: bool):
    """Assign producers and consumers to the 152 CTAs of the resident GB300 grid."""
    lists = [[] for _ in range(_CTAS)]

    def add(cta, stage, unit):
        lists[cta].append((_ST[stage], unit))

    # All fused-A tiles assigned to a CTA precede any dependent Qb/IdxQ/IdxK/KvAppend unit on that CTA.
    for u in range(174 if leader else 164):
        add(u % _CTAS, "FusedA", u)
    if leader:
        add(163 % _CTAS, "KvAppend", 0)
        add(162 % _CTAS, "IdxK", 0)
        for u in range(128):
            add(u, "IdxQ", u)
        for c in range(_CTAS):
            add(c, "IdxSel", c)
        # Qb follows index selection on its CTA and can overlap the last eight selector CTAs.
        for u in range(48):
            add(64 + u, "Qb", u)
    else:
        for u in range(48):
            add(64 + u, "Qb", u)
        add(163 % _CTAS, "KvAppend", 0)
    for u in range(128):
        add(u, "Attn", u)
    for u in range(32):
        add((128 + u) % _CTAS, "Merge", u)
    for u in range(192):
        add(u % _CTAS, "Oproj", u)
    for u in range(_HOP_SLOT_CLEAR_UNITS, _CLEAR_UNITS):
        add((u - _HOP_SLOT_CLEAR_UNITS) % _CTAS, "Clear", u)
    for u in range(32):
        add(_H1_FIRST + u, "H1", u)
    for u in range(64):
        add(u, "RouterGemv", u)
    for u in range(32):
        add(_SG_FIRST + u, "SharedGu", u)
    # These paired units retain their shared-expert output across the CTA's MoE stage.
    for j in range(48):
        add(_OS_FIRST + j, "OwnerShared", j)
    # MoE unit = 1 + the CTA's shared-expert unit (run inside the MoE stage with kFlagOsInMoe), or 0.
    for c in range(_CTAS):
        add(c, "Moe", c - _OS_FIRST + 1 if _OS_FIRST <= c < _OS_FIRST + 48 else 0)
    for j in range(48):
        add(_OS_FIRST + j, "Owner", j)
    for u in range(32):
        add(_H1_FIRST + u, "H2", u)

    roles = torch.zeros(_CTAS, _MAX_ROLES, dtype=torch.int32)
    smem = torch.zeros(_CTAS, _MAX_ROLES, dtype=torch.int32)
    issue = torch.full((_CTAS, _MAX_ROLES), -2, dtype=torch.int32)
    for c, units in enumerate(lists):
        assert len(units) <= _MAX_ROLES, (c, units)
        placed = []  # (offset, size, index)
        for i, (stage, unit) in enumerate(units):
            roles[c, i] = (stage << 16) | unit
            size = _UNIT_BYTES.get(stage, 0)
            if size == 0:
                continue
            if stage in _DYNAMIC:
                off = _ATTN_OFF if stage == _ST["Attn"] else 0
                blocking = max(
                    [j for (o, s, j) in placed if o < off + size and off < o + s], default=-1
                )
            else:
                cands = sorted({0, *[((o + s + 1023) // 1024) * 1024 for (o, s, j) in placed]})
                best = None
                for off_c in cands:
                    if off_c + size > _SMEM_MAIN:
                        continue
                    blk = max(
                        [j for (o, s, j) in placed if o < off_c + size and off_c < o + s],
                        default=-1,
                    )
                    if best is None or blk < best[0]:
                        best = (blk, off_c)
                assert best is not None, (c, stage)
                blocking, off = best
                issue[c, i] = blocking
            smem[c, i] = off
            placed.append((off, size, i))
    return roles, smem, issue


class _Shared:
    """Buffers reused by a complete sequence of decoder-layer launches."""

    def __init__(self, mapping: Mapping) -> None:
        (
            self.magic,
            num_params,
            arena_bytes,
            clear_units,
            smem_bytes,
            num_counters,
            cand_cap,
            self.max_keys,
            router_lg,
            _,
        ) = native_ops.glm_megakernel_info()
        assert num_params == len(_FIELDS), "megakernel parameter layout mismatch"
        assert arena_bytes == _ARENA_BYTES and clear_units == _CLEAR_UNITS
        assert smem_bytes == _SMEM_MAIN + _SMEM_FIXED
        assert router_lg == 0, "TP16 routes the normalized BF16 hidden state"
        self.copies = 3
        self.tables = {leader: build_roles(leader) for leader in (False, True)}
        device = torch.device("cuda", torch.cuda.current_device())

        def empty(num_bytes: int) -> torch.Tensor:
            return torch.full((num_bytes // 4,), -0.0, dtype=torch.float32, device=device)

        self.arena = empty(self.copies * _ARENA_BYTES)
        self.part_o = empty(8 * 16 * 4 * 512 * 4)
        self.part_stats = empty(8 * 16 * 4 * 2 * 4)
        self.fc2out = empty(64 * 8 * 6144 * 2)
        self.counters = torch.zeros(self.copies * num_counters, dtype=torch.int32, device=device)
        self.idx_cand = torch.zeros(
            self.copies * 8 * cand_cap * 2, dtype=torch.int32, device=device
        )
        self.state = torch.zeros(4, dtype=torch.int32, device=device)
        self.err = torch.zeros(16 + 5 * _CTAS, dtype=torch.int32, pin_memory=prefer_pinned())
        self.leader_topk: dict[int, torch.Tensor] = {}
        self.comm = _get_mnnvl_workspace_comm(mapping)
        error = None
        try:
            total = self.copies * (2 * _HOP_BYTES + _TK_BYTES)
            self.handle = _make_mnnvl_mcast_buffer(
                self.comm, total, mapping, use_fabric_handle=mapping.is_multi_node()
            )
            self.uc = self.handle.get_uc_buffer(mapping.tp_rank, (total // 4,), torch.float32, 0)
            self.mc = self.handle.get_mc_buffer((total // 4,), torch.float32, 0)
            self.uc.fill_(-0.0)
            torch.cuda.synchronize()
        except Exception as exc:
            # All ranks must reach the agreement even if one allocation failed.
            error = exc
        if not _mnnvl_workspace_all_succeeded(self.comm, error is None):
            raise RuntimeError(
                "GLM megakernel workspace construction failed on at least one rank"
            ) from error
        self.mutable = [
            self.arena,
            self.part_o,
            self.part_stats,
            self.fc2out,
            self.counters,
            self.state,
            self.idx_cand,
            self.uc,
            self.mc,
            self.err,
        ]


class _Layer:
    """Repacked weights and capture-stable native parameters for one MoE layer."""

    def __init__(
        self,
        layers: torch.nn.ModuleList,
        mapping: Mapping,
        layer_idx: int,
        shared: _Shared,
        copy: int,
        chained: bool,
        next_chained: bool,
    ) -> None:
        self.layer = layer = layers[layer_idx]
        self.layer_idx = layer_idx
        self.mapping = mapping
        self.shared = shared
        self.copy = copy
        self.flags = _FLAGS
        if next_chained and self.flags & _FLAG_EARLY_X:
            self.flags |= _FLAG_NEXT_CHAINED
        if not chained:
            self.flags &= ~_FLAG_EARLY_X
        self.pdl = os.environ.get("TRTLLM_ENABLE_PDL", "0") == "1"
        self.params_host = None
        self.params = None
        self.step_params = {}
        attn = layer.self_attn
        self.indexer = attn.mqa.indexer
        self.leader = self.indexer is not None
        self.leader_idx = max(
            (j for j in range(layer_idx) if layers[j].self_attn.mqa.indexer is not None),
            default=None,
        )
        device = attn.o_proj.weight.device
        moe = layer.mlp
        backend = getattr(moe.experts, "backend", moe.experts)
        w_fa = attn.kv_a_proj_with_mqa.weight
        assert tuple(w_fa.shape) == (2624, 6144)
        # Preserve the BF16 Q projection before K absorption. Twelve CTAs per
        # head share a record of query, rotary, absorption and RMSNorm weights.
        q_b = attn.q_b_proj.weight.view(4, 256, 2048)
        k_b = attn.k_b_proj_trans.view(4, 512, 192)
        self.w_qb = torch.zeros((4, 12, 75, 2048), dtype=torch.uint8, device=device)
        self.w_qb[:, :, :32] = pack_bf16(q_b[:, :192].reshape(-1, 2048)).view(4, 12, 32, 2048)
        self.w_qb[:, :4, 32:64] = pack_bf16(q_b[:, 192:].reshape(-1, 2048)).view(4, 4, 32, 2048)
        k_tiles = torch.nn.functional.pad(k_b, (0, 0, 0, 64))
        self.w_qb[:, :, 64:73] = pack_bf16(k_tiles.reshape(-1, 192)).view(4, 12, 9, 2048)
        self.w_qb[:, :, 73:75] = (
            attn.q_a_layernorm.weight.contiguous().view(torch.uint8).view(2, 2048)
        )
        # Each output unit owns 32 projection rows. The first 64 units also
        # publish the 1024 BF16 value channels consumed by that projection.
        w_vb = attn.v_b_proj
        w_o = attn.o_proj.weight
        assert tuple(w_vb.shape) == (4, 256, 512)
        assert tuple(w_o.shape) == (6144, 1024)
        self.w_o = torch.zeros((192, 64, 2048), dtype=torch.uint8, device=device)
        self.w_o[:, :32] = pack_bf16(w_o).view(192, 32, 2048)
        self.w_o[:64, 32:40] = pack_bf16(w_vb.reshape(1024, 512)).view(64, 8, 2048)
        if self.leader:
            idx = self.indexer
            w_fa = torch.cat(
                [w_fa, idx.wk.weight.to(torch.bfloat16), idx.weights_proj.weight.to(torch.bfloat16)]
            )
            assert tuple(w_fa.shape) == (2784, 6144)
            wq = (idx.wq_b.weight.double() * attn.q_a_layernorm.weight.double()).to(torch.bfloat16)
            assert tuple(wq.shape) == (4096, 2048)
            self.w_idx = pack_bf16(wq)
            self.idx_kn_w = idx.k_norm.weight.float().contiguous()
            self.idx_kn_b = idx.k_norm.bias.float().contiguous()
            assert abs(float(idx.k_norm.variance_epsilon) - 1e-6) < 1e-12
            assert not idx.rotary_emb.is_neox
            cs = idx.rotary_emb.rotary_cos_sin
            self.idx_rope = cs.float().contiguous().view(cs.shape[0], -1)
            assert self.idx_rope.shape[1] == 64
            assert idx.n_heads == 32 and idx.head_dim == 128 and idx.index_topk == 2048
            assert not idx.use_fp4
            self.topk_out = torch.full((8, 2048), -1, dtype=torch.int32, device=device)
            shared.leader_topk[layer_idx] = self.topk_out
        self.w_fa = pack_bf16(w_fa)
        self.gamma_kv = attn.kv_a_layernorm.weight.contiguous()
        self.rope = attn.mqa.rotary_cos_sin.contiguous().view(-1)
        self.w_r = pack_bf16(moe.gate.weight.to(torch.bfloat16))
        self.router_bias = moe.gate.e_score_correction_bias.to(torch.bfloat16).contiguous()
        gu = moe.shared_experts.gate_up_proj.weight
        dn = moe.shared_experts.down_proj.weight
        assert tuple(gu.shape) == (256, 6144) and tuple(dn.shape) == (6144, 128)
        self.w_gu = pack_bf16(gu)
        self.w_d = pack_bf16(dn)
        w13 = _u8(backend.w3_w1_weight).reshape(256, 2, 128, 48, 64).permute(0, 1, 3, 2, 4)
        w13 = swizzle_64b(w13.contiguous()).reshape(256, 2, 8, 6 * 8192)
        s13 = _u8(backend.w3_w1_weight_scale).reshape(256, 2, 8, 12 * 512)
        self.w13 = torch.cat([w13, s13], dim=3).contiguous()
        self.s13 = torch.zeros(1, dtype=torch.uint8, device=device)
        w2 = swizzle_64b(_u8(backend.w2_weight).reshape(256, 48, 128, 64)).reshape(256, 8, 6 * 8192)
        s2 = _u8(backend.w2_weight_scale).reshape(256, 8, 6 * 2 * 512)
        self.w2 = torch.cat([w2, s2], dim=2).contiguous()
        self.s2 = torch.zeros(1, dtype=torch.uint8, device=device)
        del w13, s13, w2, s2
        self.alpha1 = backend.fc31_alpha.float().contiguous()
        self.alpha2 = backend.fc2_alpha.float().contiguous()
        self.quant_fc1 = float(backend.fc31_input_scale.item())
        self.quant_fc2 = float(backend.fc2_input_scale.item())
        if not all(math.isfinite(s) and s > 0 for s in (self.quant_fc1, self.quant_fc2)):
            raise ValueError("invalid calibrated NVFP4 activation scale")
        if not torch.equal(
            backend.fc31_scale_c.flatten(), (self.alpha1 * self.quant_fc2).flatten()
        ):
            raise ValueError("TP16 kernel requires equal gate and up weight global scales")
        self.gamma_post = layer.post_attention_layernorm.weight.contiguous()
        self.gamma_next = layer.next_layer_layernorm.weight.contiguous()

    def bind(self, manager) -> None:
        """Rebuild raw cache addresses after profiling replaces the KV manager, outside capture."""
        shared = self.shared
        device = self.w_fa.device
        kv_pool = manager.get_unique_primary_pool()
        if self.leader:
            kbuf = manager.get_indexer_k_cache_buffers(self.layer_idx)
            assert kbuf.dtype == torch.uint8 and tuple(kbuf.shape[1:]) == (64, 1, 132)
            assert kbuf.stride()[1:] == (132, 132, 1) and kbuf.stride(0) % 128 == 0
            self.idx_block_stride = int(kbuf.stride(0))
            rows = ((kbuf.shape[0] - 1) * self.idx_block_stride + 8448) // 128
            self.idx_tmap = native_ops.glm_megakernel_indexer_tmap(kbuf, rows).to(device)
        local_layer = manager.layer_offsets[self.layer_idx]
        scale, layer_offset = manager.get_primary_pool_page_index_params(local_layer)
        if (
            manager.dtype != DataType.FP8
            or manager.tokens_per_block != 64
            or kv_pool.element_size() != 1
            or tuple(kv_pool.shape[1:]) != (int(scale), 1, 64 * 576)
            or not kv_pool.is_contiguous()
        ):
            raise ValueError(
                "SM103 TP16 requires coalesced, 576-byte FP8 MLA rows on 64-token KV pages"
            )
        self.stride_rows = int(scale) * 64
        self.layer_rows = int(layer_offset) * 64
        self.kv_base = kv_pool.data_ptr()
        if self.rope.numel() < manager.max_seq_len * 128 or (
            self.leader and self.idx_rope.shape[0] < manager.max_seq_len
        ):
            raise ValueError("The GLM-5.3 rotary tables are shorter than the KV manager context")

        roles, role_smem, role_issue = shared.tables[self.leader]
        tables = torch.cat([roles.reshape(-1), role_smem.reshape(-1), role_issue.reshape(-1)])
        wt_offset = len(_FIELDS) + tables.numel() // 2
        p = torch.zeros(
            wt_offset + _CTAS * _MAX_ROLES * 3, dtype=torch.int64, pin_memory=prefer_pinned()
        )
        p[len(_FIELDS) : wt_offset] = tables.view(torch.int64)

        def put(name: str, value: int | torch.Tensor) -> None:
            p[_P[name]] = value.data_ptr() if isinstance(value, torch.Tensor) else value

        for name, value in (
            ("Magic", shared.magic),
            ("KvBase", self.kv_base),
            ("StrideRows", self.stride_rows),
            ("LayerRows", self.layer_rows),
            ("QuantFc1", struct.unpack("<I", struct.pack("<f", self.quant_fc1))[0]),
            ("QuantFc2", struct.unpack("<I", struct.pack("<f", self.quant_fc2))[0]),
            ("Rope", self.rope),
            ("WFa", self.w_fa),
            ("WQb", self.w_qb),
            ("WO", self.w_o),
            ("WR", self.w_r),
            ("WGu", self.w_gu),
            ("WD", self.w_d),
            ("GammaKv", self.gamma_kv),
            ("GammaPost", self.gamma_post),
            ("GammaNext", self.gamma_next),
            ("RouterBias", self.router_bias),
            ("W13", self.w13),
            ("S13", self.s13),
            ("W2", self.w2),
            ("S2", self.s2),
            ("Alpha1", self.alpha1),
            ("Alpha2", self.alpha2),
            ("Arena", shared.arena),
            ("PartO", shared.part_o),
            ("PartStats", shared.part_stats),
            ("Fc2out", shared.fc2out),
            ("Counters", shared.counters),
            ("State", shared.state),
            ("Err", shared.err),
            ("IdxCand", shared.idx_cand),
            ("Leader", int(self.leader)),
            ("NumCopies", shared.copies),
            ("H1Uc", shared.uc.data_ptr()),
            ("H1Mc", shared.mc.data_ptr()),
            ("H2Uc", shared.uc.data_ptr() + shared.copies * _HOP_BYTES),
            ("H2Mc", shared.mc.data_ptr() + shared.copies * _HOP_BYTES),
            ("TkUc", shared.uc.data_ptr() + 2 * shared.copies * _HOP_BYTES),
            ("TkMc", shared.mc.data_ptr() + 2 * shared.copies * _HOP_BYTES),
            ("Copy", self.copy),
            ("HopBytes", _HOP_BYTES),
            ("Rank", self.mapping.tp_rank),
            ("MaxRoles", _MAX_ROLES),
            ("TimeoutNs", 20_000_000_000),
            ("Flags", self.flags),
        ):
            put(name, value)
        if self.leader:
            for name, value in (
                ("IdxWq", self.w_idx),
                ("IdxKnW", self.idx_kn_w),
                ("IdxKnB", self.idx_kn_b),
                ("IdxRope", self.idx_rope),
                ("IdxPool", kbuf),
                ("IdxTmap", self.idx_tmap),
                ("TopkOut", self.topk_out),
                ("IdxBlockStride", self.idx_block_stride),
            ):
                put(name, value)
        self.params = p.to(device)
        native_ops.glm_megakernel_weight_table(self.params, wt_offset)
        p[wt_offset:] = self.params[wt_offset:].cpu()
        self.params_host = p
        self.step_params = {}

    def forward(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor,
        metadata,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.leader:
            topk = self.topk_out
            indexer_blocks = metadata.indexer_k_cache_block_offsets[0]
        else:
            topk = self.shared.leader_topk.get(self.leader_idx)
            if topk is None:
                topk = metadata.shared_topk_indices[:8]
            indexer_blocks = None
        block_table = metadata.block_table[0]
        kv_lens = metadata.kv_lens_cuda_runtime[:1]
        max_blocks = metadata.block_table.shape[1]
        key = (None if indexer_blocks is None else indexer_blocks.data_ptr(), max_blocks)
        entry = self.step_params.get(key)
        if entry is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Warm up the GLM megakernel metadata before CUDA graph capture")
            if indexer_blocks is not None:
                self.params_host[_P["IdxBlocks"]] = indexer_blocks.data_ptr()
            self.params_host[_P["MaxBlocks"]] = max_blocks
            params = self.params_host.to(self.params.device)
            # Keep the metadata view alive for every cached raw pointer.
            entry = (params, indexer_blocks)
            self.step_params[key] = entry
        # The executor owns KV pools and may release and rebuild them between forwards.
        manager = metadata.kv_cache_manager
        kv_cache = [manager.get_unique_primary_pool()]
        if self.leader:
            kv_cache.append(manager.get_indexer_k_cache_buffers(self.layer_idx))
        return native_ops.glm_megakernel(
            entry[0],
            hidden_states,
            residual,
            topk,
            block_table,
            kv_lens,
            self.shared.mutable,
            kv_cache,
            self.pdl,
        )


class Glm5Megakernel:
    """Own the TP16/B1/MTP7 fused decoder state of one GLM-5.3 model."""

    def __init__(self, layers: torch.nn.ModuleList, mapping: Mapping) -> None:
        self.model_layers = layers
        self.mapping = mapping
        self.layers: dict[int, _Layer] = {}
        self.manager = None
        self.reported_launch = False

    @torch.no_grad()
    def prepare(self) -> None:
        """Repack loaded weights before the executor sizes its KV cache."""
        if self.layers:
            return
        props = torch.cuda.get_device_properties(torch.cuda.current_device())
        if (props.major, props.minor, props.multi_processor_count) != (10, 3, _CTAS):
            raise ValueError("The GLM-5.3 TP16 megakernel requires a full 152-SM GB300")
        if not prefer_pinned():
            raise ValueError("The GLM-5.3 TP16 megakernel requires pinned host memory")
        if len(self.model_layers) != 78:
            raise ValueError("The GLM-5.3 TP16 megakernel requires 3 dense and 75 MoE layers")
        shared = _Shared(self.mapping)
        self.layers = {
            i: _Layer(
                self.model_layers, self.mapping, i, shared, (i - 3) % shared.copies, i > 3, i < 77
            )
            for i in range(3, 78)
        }
        self.last_leader = max(i for i, impl in self.layers.items() if impl.leader)
        self.shared = shared

    def begin(self, hidden_states: torch.Tensor, metadata, spec_metadata) -> bool:
        """Select the complete 75-layer sequence for a one-request MTP7 target step."""
        if tuple(hidden_states.shape) != (8, 6144) or hidden_states.dtype != torch.bfloat16:
            return False
        if metadata.num_contexts != 0 or metadata.num_seqs != 1 or metadata.num_tokens != 8:
            return False
        if getattr(metadata, "in_mtp_draft_loop", False):
            return False
        if spec_metadata is not None and any(
            spec_metadata.is_layer_capture(i) for i in self.layers
        ):
            return False
        manager = metadata.kv_cache_manager
        if manager is None:
            return False
        if not self.layers:
            raise RuntimeError("GLM-5.3 fused weights must be prepared before decode")
        if manager.max_seq_len > self.shared.max_keys:
            raise ValueError(f"KV max_seq_len {manager.max_seq_len} exceeds {self.shared.max_keys}")
        if self.manager is None or self.manager() is not manager:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Bind the GLM-5.3 KV manager during CUDA graph warmup")
            for impl in self.layers.values():
                impl.bind(manager)
            self.manager = weakref.ref(manager)
        return True

    def forward(self, idx, position_ids, hidden_states, attn_metadata, residual, spec_metadata):
        """Launch a fused MoE layer and publish the final leader selection for MTP."""
        impl = self.layers.get(idx)
        if impl is None:
            return None
        outputs = impl.forward(hidden_states, residual, attn_metadata)
        if idx == self.last_leader:
            attn_metadata.shared_topk_indices[:8].copy_(impl.topk_out)
        if not self.reported_launch:
            logger.info(
                "[GLM-5.3 SM103 TP16] dispatched glm_megakernel rank=%d layer=%d",
                self.mapping.tp_rank,
                idx,
            )
            self.reported_launch = True
        return outputs

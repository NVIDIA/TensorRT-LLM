# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Real MiniMax-M3 attention runtime state at one rank's TP geometry, for the backend-step entries' GPU tests.

One hybrid NVFP4 KV cache manager (``MiniMaxM3KVCacheManagerV2``) laid out as the target's: a dense layer in the FP8
half, a sparse MSA layer in the NVFP4 half with its FP8 index-K cache, and (``draft=True``) the one-model Eagle3
drafter's shared layer, read through the manager's FP8 draft view as the runtime's draft swap reads it. Metadata is
the runtime's own type, filled by its own ``prepare()``; the backends are built the way the target builds them.

``AttnRuntime(tp)`` binds these builders to the per-rank geometry of the TP ``tp`` target (``GEOMETRY`` of
``_m3_draft_runtime``, which holds the drafter half and the geometry-free pieces): TP2 32 query heads over two KV
heads and two index heads of dim 128, TP4 16 over one and one, TP8 8 over one (M3's 4 KV heads, each duplicated on a
rank pair) and one. The mapping is a single rank holding exactly those heads, so nothing is sharded again. It replaces
the ModelCore copies ``_m3_attn_runtime_tp{2,4,8}`` of the MiniMax-M3 NVFP4 targets, identical but for the head counts.

History rows are written by the in-tree scatters (``fused_write_layer_caches`` for the FP8 layers,
``fused_write_layer_caches_nvfp4`` for the NVFP4 layer and its index-K), at the slots the manager assigned, which are
not in request order.
"""

from __future__ import annotations

from typing import Sequence

import torch

from tensorrt_llm._torch.attention.backends.sparse.minimax_m3 import (
    MiniMaxM3KVCacheManagerV2,
    MiniMaxM3MsaSparseAttention,
)
from tensorrt_llm._torch.attention.backends.sparse.minimax_m3.kernels.msa_scatter import (
    fused_write_layer_caches_nvfp4,
)
from tensorrt_llm._torch.attention.backends.sparse.minimax_m3.msa_backend import (
    MiniMaxM3MsaSparseAttentionMetadata,
)
from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttention, TrtllmAttentionMetadata
from tensorrt_llm._torch.attention.backends.utils import create_attention
from tensorrt_llm._torch.pyexecutor.runtime_hooks import MsaRuntimePolicy
from tensorrt_llm.llmapi.llm_args import MiniMaxM3SparseAttentionConfig
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.quantization.mode import QuantAlgo

__extra_import_path__ = ["."]
import _m3_draft_runtime as base  # noqa: E402 — needs the path declared above

HEAD_DIM = base.HEAD_DIM
PAGE = base.PAGE

#: E4M3-exact planted index levels, 1/8 apart in relative terms (0.25 .. 15): 48 distinct block scores.
LEVELS = tuple(2.0**e * (1 + m / 8) for e in range(-2, 4) for m in range(8))
#: The index value of a block's non-peak rows; its score (8) is below every level's (>= 16).
LOW = 0.125


def allocate(manager, request_ids: Sequence[int], qlens: Sequence[int], cached: Sequence[int]):
    manager.add_dummy_requests(list(request_ids), token_nums=[c + n for c, n in zip(cached, qlens)])


def write_nvfp4_rows(manager, metadata, layer, request_id, positions, k, v, idx_k, quant) -> None:
    """BF16 K / V rows quantized into the NVFP4 layer's cache, and index-K rows into its FP8 index cache."""
    data = manager.get_buffers(layer, "HND")
    scales = manager.get_block_scale_buffers(layer, "HND")
    slots = base.flat_slots(manager, layer, request_id, positions)
    assert fused_write_layer_caches_nvfp4(
        data[:, 0],
        data[:, 1],
        scales[:, 0],
        scales[:, 1],
        metadata.msa_idx_k_cache(layer),
        slots,
        k,
        v,
        idx_k,
        quant,
    )


def index_directions(gen: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """Two orthogonal ±1 index directions (the halves of the 128 dims), E4M3-exact."""
    signs = torch.randint(0, 2, (HEAD_DIM,), generator=gen, device="cuda").float() * 2 - 1
    u0 = torch.zeros(HEAD_DIM, device="cuda")
    u1 = torch.zeros(HEAD_DIM, device="cuda")
    u0[: HEAD_DIM // 2] = signs[: HEAD_DIM // 2]
    u1[HEAD_DIM // 2 :] = signs[HEAD_DIM // 2 :]
    return u0, u1


def planted_index_keys(length: int, u0, u1, gen: torch.Generator) -> torch.Tensor:
    """Index-K rows [length, 128] (bf16, E4M3-exact) whose per-block maximum score is unambiguous.

    Every block has one peak row at a random position, ``a_b u0 + c_b u1`` with ``a`` and ``c`` two independent
    permutations of ``LEVELS``; its other rows are ``LOW (u0 + u1)``. A query along ``u0`` then ranks the blocks by
    ``a``, one along ``u1`` by ``c``, every score 1/8 or more apart from the next."""
    blocks = (length + PAGE - 1) // PAGE
    assert blocks <= len(LEVELS)
    levels = torch.tensor(LEVELS, device="cuda")
    a = levels[torch.randperm(len(LEVELS), generator=gen, device="cuda")[:blocks]]
    c = levels[torch.randperm(len(LEVELS), generator=gen, device="cuda")[:blocks]]
    rows = (LOW * (u0 + u1)).expand(length, HEAD_DIM).clone()
    for b in range(blocks):
        span = min(PAGE, length - b * PAGE)
        peak = b * PAGE + int(torch.randint(0, span, (1,), generator=gen, device="cuda"))
        rows[peak] = a[b] * u0 + c[b] * u1
    return rows.to(torch.bfloat16)


def nvfp4_quant(*values: torch.Tensor) -> torch.Tensor:
    """The (Q, K, V) quantization scales ``fused_write_layer_caches_nvfp4`` takes: each role's amax at the top of the
    E2M1 x E4M3 range."""
    quant = torch.ones(3, dtype=torch.float32, device="cuda")
    for role, x in enumerate(values, start=1):
        quant[role] = (448.0 * 6.0) / x.abs().max().float()
    return quant


class AttnRuntime:
    """The runtime state builders at the TP ``tp`` target's per-rank geometry (``HEADS``, ``KV_HEADS``,
    ``INDEX_HEADS``); the geometry-free pieces are the module's."""

    HEAD_DIM = HEAD_DIM
    PAGE = PAGE
    TOPK = 16
    DENSE, SPARSE, DRAFT = 0, base.SPARSE, base.DRAFT
    MAX_BATCH = base.MAX_BATCH
    MAX_SEQ_LEN = base.MAX_SEQ_LEN
    MAX_NUM_TOKENS = base.MAX_NUM_TOKENS
    #: The Eagle3 drafter checkpoint's RoPE: NeoX over the whole head, theta 5e6.
    DRAFT_ROPE_THETA = base.DRAFT_ROPE_THETA
    LEVELS = LEVELS
    LOW = LOW

    mapping = staticmethod(base.mapping)
    allocate = staticmethod(allocate)
    flat_slots = staticmethod(base.flat_slots)
    write_fp8_rows = staticmethod(base.write_fp8_rows)
    write_nvfp4_rows = staticmethod(write_nvfp4_rows)
    index_directions = staticmethod(index_directions)
    planted_index_keys = staticmethod(planted_index_keys)
    nvfp4_quant = staticmethod(nvfp4_quant)

    def __init__(self, tp: int):
        self.tp = tp
        self.HEADS, self.KV_HEADS, self.INDEX_HEADS = base.GEOMETRY[tp]

    def sparse_attention_config(self) -> MiniMaxM3SparseAttentionConfig:
        return base.sparse_attention_config(self.tp)

    def make_manager(self, *, draft: bool) -> MiniMaxM3KVCacheManagerV2:
        return base.make_manager(self.tp, draft=draft)

    def make_msa_backend(self, layer: int) -> MiniMaxM3MsaSparseAttention:
        """One layer's MSA backend as the target's modeling builds it (NVFP4 KV quant config on every layer)."""
        quant = QuantConfig(kv_cache_quant_algo=QuantAlgo.NVFP4)
        backend = create_attention(
            "TRTLLM",
            layer,
            self.HEADS,
            HEAD_DIM,
            self.KV_HEADS,
            pos_embd_params=None,
            quant_config=quant,
            q_scaling=1.0,
            sparse_params=self.sparse_attention_config().to_sparse_params(layer_idx=layer),
        )
        backend.update_quant_config(quant)
        assert isinstance(backend, MiniMaxM3MsaSparseAttention), type(backend).__name__
        return backend

    def make_draft_backend(self) -> TrtllmAttention:
        """The drafter layer's attention as ``M3Eagle3Draft`` builds it."""
        return base.make_draft_backend(self.tp)

    def make_msa_metadata(self, manager) -> MiniMaxM3MsaSparseAttentionMetadata:
        metadata = MiniMaxM3MsaSparseAttentionMetadata(
            max_num_requests=base.MAX_BATCH,
            max_num_tokens=base.MAX_NUM_TOKENS,
            max_num_sequences=base.MAX_BATCH,
            kv_cache_manager=manager,
            mapping=base.mapping(),
            sparse_metadata_params=self.sparse_attention_config().to_sparse_metadata_params(),
        )
        # The target's MSA preparation choice that changes what prepare() stages (the identity tables of short steps).
        metadata.msa_policy = MsaRuntimePolicy(short_sequence_identity=True)
        return metadata

    @staticmethod
    def make_draft_metadata(manager) -> TrtllmAttentionMetadata:
        """Drafter metadata over the shared manager's FP8 draft view, the manager the runtime's draft swap installs."""
        return base.make_draft_metadata(manager, paged=False)

    @staticmethod
    def prepare(metadata, request_ids, qlens, cached, num_contexts: int) -> None:
        """Fill the metadata for one step, a context request's prompt being its whole prompt."""
        base.prepare(metadata, request_ids, qlens, cached, num_contexts, paged=False)

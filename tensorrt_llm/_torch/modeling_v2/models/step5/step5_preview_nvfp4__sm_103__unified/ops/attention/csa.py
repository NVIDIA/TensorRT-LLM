# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Step-5 paged CSA key updates and deterministic region selection."""

from __future__ import annotations

import torch
from torch import Tensor

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ...kernels.csa_kz_compress_fused import (
    triton_csa_decode_kz_store_and_compress,
    triton_csa_prefill_kz_store_and_compress,
    triton_csa_verify_kz_store_and_compress,
)
from ...kernels.step5_topk_expand_cute import (
    step5_csa_score_topk_expand_decode,
    step5_csa_score_topk_expand_prefill,
)
from .csa_index_scores import csa_index_scores
from .csa_region_compress import csa_region_compress


def _check_kz(k: Tensor, z: Tensor, kz_cache: Tensor, summary_cache: Tensor) -> None:
    # The scatter and compression kernels use the key width and a unit channel stride.
    assert k.shape == z.shape and k.shape[1] == 256
    assert kz_cache.shape[2:] == (2, 256) and summary_cache.shape[2] == 256
    for tensor in (k, z, kz_cache, summary_cache):
        assert tensor.dtype == torch.bfloat16 and tensor.stride(-1) == 1


def _summaries(kz: Tensor) -> Tensor:
    return csa_region_compress.reference(kz[:, :, 0], kz[:, :, 1]).summary


class CsaPrefillStore(OpWrapper):
    """Scatter BF16 K and Z [T,256] and compress completed regions of eight.

    The plan maps T writes and R x 8 reads to the [pages,tpb,2,256] K/Z cache.
    Each region writes one [256] vector to the independent summary pool."""

    ARCHS = frozenset({Arch.SM_103})
    CELLS = (
        Cell("A cached prefix completes a region before a page crossing.", dict(rows=4)),
        Cell("An incomplete region only updates K/Z.", dict(rows=1)),
    )

    def __call__(
        self,
        k: Tensor,
        z: Tensor,
        kz_cache: Tensor,
        summary_cache: Tensor,
        kz_slot: Tensor,
        kz_off: Tensor,
        comp_slot: Tensor | None,
        comp_off: Tensor | None,
        sum_slot: Tensor | None,
        sum_reg: Tensor | None,
    ) -> None:
        triton_csa_prefill_kz_store_and_compress(
            k, z, kz_cache, summary_cache, kz_slot, kz_off, comp_slot, comp_off, sum_slot, sum_reg
        )

    def reference(
        self,
        k: Tensor,
        z: Tensor,
        kz_cache: Tensor,
        summary_cache: Tensor,
        kz_slot: Tensor,
        kz_off: Tensor,
        comp_slot: Tensor | None,
        comp_off: Tensor | None,
        sum_slot: Tensor | None,
        sum_reg: Tensor | None,
    ) -> None:
        kz_cache[kz_slot, kz_off] = torch.stack((k, z), dim=1)
        if comp_slot is not None:
            assert comp_off is not None and sum_slot is not None and sum_reg is not None
            summary_cache[sum_slot, sum_reg] = _summaries(kz_cache[comp_slot, comp_off])

    def is_valid(
        self,
        k: Tensor,
        z: Tensor,
        kz_cache: Tensor,
        summary_cache: Tensor,
        kz_slot: Tensor,
        kz_off: Tensor,
        comp_slot: Tensor | None,
        comp_off: Tensor | None,
        sum_slot: Tensor | None,
        sum_reg: Tensor | None,
    ) -> None:
        _check_kz(k, z, kz_cache, summary_cache)
        assert kz_slot.shape == kz_off.shape == (k.shape[0],)
        assert kz_slot.is_contiguous() and kz_off.is_contiguous()
        if comp_slot is None:
            assert comp_off is None and sum_slot is None and sum_reg is None
        else:
            assert comp_off is not None and sum_slot is not None and sum_reg is not None
            assert comp_slot.shape == comp_off.shape == (sum_slot.numel(), 8)
            assert comp_slot.stride(1) == comp_off.stride(1) == 1
            assert (
                sum_slot.shape == sum_reg.shape
                and sum_slot.is_contiguous()
                and sum_reg.is_contiguous()
            )


csa_prefill_store = CsaPrefillStore()


class CsaDecodeStore(OpWrapper):
    """Append BF16 [T,256] K/Z in uniform groups of consecutive positions.

    A request completes at most one region per step. Its K/Z page can differ
    from its summary page even when both use the same logical token offset."""

    ARCHS = frozenset({Arch.SM_103})
    CELLS = (
        Cell(
            "Single-token decode completes one request and leaves one region open.", dict(gen_p=1)
        ),
        Cell("MTP verification spans two pages and uses old and new keys.", dict(gen_p=4)),
    )

    def __call__(
        self,
        k: Tensor,
        z: Tensor,
        kz_cache: Tensor,
        summary_cache: Tensor,
        block_table: Tensor,
        request_indices: Tensor,
        positions: Tensor,
        gen_p: int,
        tokens_per_block: int,
        region_size: int,
        kz_block_table: Tensor,
    ) -> None:
        if gen_p == 1:
            triton_csa_decode_kz_store_and_compress(
                k,
                z,
                kz_cache,
                summary_cache,
                block_table,
                request_indices,
                positions,
                tokens_per_block,
                region_size,
                only_completed=True,
                kz_block_table=kz_block_table,
            )
        else:
            triton_csa_verify_kz_store_and_compress(
                k,
                z,
                kz_cache,
                summary_cache,
                block_table,
                request_indices,
                positions,
                gen_p,
                tokens_per_block,
                region_size,
                kz_block_table=kz_block_table,
            )

    def reference(
        self,
        k: Tensor,
        z: Tensor,
        kz_cache: Tensor,
        summary_cache: Tensor,
        block_table: Tensor,
        request_indices: Tensor,
        positions: Tensor,
        gen_p: int,
        tokens_per_block: int,
        region_size: int,
        kz_block_table: Tensor,
    ) -> None:
        pages = (request_indices.long(), positions.long() // tokens_per_block)
        slots = kz_block_table[pages].long()
        offsets = positions.long() % tokens_per_block
        kz_cache[slots, offsets] = torch.stack((k, z), dim=1)
        done = positions % region_size == region_size - 1
        regions = offsets[done] // region_size
        src = regions[:, None] * region_size + torch.arange(region_size, device=k.device)
        summary_cache[block_table[pages][done].long(), regions] = _summaries(
            kz_cache[slots[done, None], src]
        )

    def is_valid(
        self,
        k: Tensor,
        z: Tensor,
        kz_cache: Tensor,
        summary_cache: Tensor,
        block_table: Tensor,
        request_indices: Tensor,
        positions: Tensor,
        gen_p: int,
        tokens_per_block: int,
        region_size: int,
        kz_block_table: Tensor,
    ) -> None:
        _check_kz(k, z, kz_cache, summary_cache)
        assert tokens_per_block == kz_cache.size(1) == summary_cache.size(1) * region_size
        assert block_table.stride(1) == kz_block_table.stride(1) == 1
        assert request_indices.shape == positions.shape == (k.shape[0],)
        assert request_indices.is_contiguous() and positions.is_contiguous()
        if gen_p > 1:
            req = request_indices.view(-1, gen_p)
            assert (req == req[:, :1]).all()
            assert (positions.view(-1, gen_p).diff(dim=1) == 1).all()


csa_decode_store = CsaDecodeStore()


class CsaSelect(OpWrapper):
    """Select the top 512 completed regions, preferring lower IDs on ties.

    BF16 index queries [T,H,256] and FP32 weights [T,H] score paged summaries.
    The int32 [G,T,K] output starts with eight causal tail slots. The rest are
    expanded token runs (K=4104) or unordered region IDs for prefill (K=520).
    Decode provides reusable score scratch, prefill tiles one request at a time."""

    ARCHS = frozenset({Arch.SM_103})
    CELLS = (
        Cell(
            "Expanded mixed-batch selection uses distinct head groups.",
            dict(prefill=True, compact=False, groups=2, rows=4, columns=520),
        ),
        Cell(
            "Compact prefill preserves the exact winning set.",
            dict(prefill=True, compact=True, groups=1, rows=65, columns=520),
        ),
        Cell(
            "Four queries per request share score loads in verification.",
            dict(prefill=False, compact=False, groups=1, rows=16, columns=131072),
        ),
    )

    def __call__(
        self,
        q: Tensor,
        weights: Tensor,
        summary_cache: Tensor,
        block_table: Tensor,
        request_indices: Tensor,
        positions: Tensor,
        num_groups: int,
        num_columns: int,
        *,
        out_sel: Tensor,
        deterministic: bool,
        scores_buf: Tensor | None = None,
        region_ids: bool = False,
        gen_p: int = 1,
    ) -> Tensor:
        if scores_buf is None:
            return step5_csa_score_topk_expand_prefill(
                q,
                weights,
                summary_cache,
                block_table,
                request_indices,
                positions,
                num_groups,
                num_columns,
                out_sel=out_sel,
                deterministic=deterministic,
                write_tail=True,
                use_tiling=True,
                region_ids=region_ids,
            )
        return step5_csa_score_topk_expand_decode(
            q,
            weights,
            summary_cache,
            block_table,
            request_indices,
            positions,
            num_groups,
            num_columns,
            scores_buf=scores_buf,
            out_sel=out_sel,
            deterministic=deterministic,
            write_tail=True,
            group_verify=gen_p == 4 and num_groups == 1,
        )

    def reference(
        self,
        q: Tensor,
        weights: Tensor,
        summary_cache: Tensor,
        block_table: Tensor,
        request_indices: Tensor,
        positions: Tensor,
        num_groups: int,
        num_columns: int,
        *,
        out_sel: Tensor,
        deterministic: bool,
        scores_buf: Tensor | None = None,
        region_ids: bool = False,
        gen_p: int = 1,
    ) -> Tensor:
        """Return the canonical ascending-ID form. Compact consumers ignore ID order."""
        rows = q.shape[0]
        pos = positions.long()
        lane = torch.arange(8, device=q.device)
        tail = pos[:, None] // 8 * 8 + lane
        result = torch.full_like(out_sel, -1)
        result[..., :8] = torch.where(tail <= pos[:, None], tail, -1)
        if rows == 0:
            return result
        # Decode scratch can span the model's full context even for short requests.
        num_columns = min(num_columns, int(pos.max()) // 8)
        if num_columns == 0:
            return result
        scores = csa_index_scores.reference(
            q,
            weights,
            summary_cache,
            block_table,
            request_indices,
            positions,
            num_groups,
            8,
            num_columns,
        ).view(num_groups, rows, num_columns)
        winners = scores.argsort(dim=-1, descending=True, stable=True)[..., :512]
        winners = winners.sort(dim=-1).values
        valid = winners < pos[None, :, None] // 8
        if region_ids:
            chosen = torch.where(valid, winners, -1)
        else:
            tokens = winners[..., None] * 8 + lane
            chosen = torch.where(valid[..., None], tokens, -1).flatten(2)
        result[..., 8 : 8 + chosen.shape[-1]] = chosen
        return result

    def is_valid(
        self,
        q: Tensor,
        weights: Tensor,
        summary_cache: Tensor,
        block_table: Tensor,
        request_indices: Tensor,
        positions: Tensor,
        num_groups: int,
        num_columns: int,
        *,
        out_sel: Tensor,
        deterministic: bool,
        scores_buf: Tensor | None = None,
        region_ids: bool = False,
        gen_p: int = 1,
    ) -> None:
        rows, heads, dim = q.shape
        assert weights.shape == (rows, heads) and heads % num_groups == 0
        assert dim == summary_cache.size(-1) == 256
        assert weights.dtype == torch.float32 and q.dtype == summary_cache.dtype == torch.bfloat16
        assert request_indices.shape == positions.shape == (rows,)
        assert request_indices.is_contiguous() and positions.is_contiguous()
        assert block_table.dtype == torch.int32 and block_table.stride(1) == 1
        if scores_buf is None:
            assert block_table.size(0) == 1
        else:
            assert not region_ids and scores_buf.shape == (num_groups * rows, num_columns)
            assert scores_buf.dtype == torch.float32 and scores_buf.stride(1) == 1
            if gen_p == 4 and num_groups == 1:
                req = request_indices.view(-1, gen_p)
                assert (req == req[:, :1]).all()
                assert (positions.view(-1, gen_p).diff(dim=1) == 1).all()


csa_select = CsaSelect()

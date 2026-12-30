# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fast causal top-k selection from caller-owned FP16 index scores."""

from __future__ import annotations

from functools import lru_cache

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ...archs import is_sm107


@lru_cache(maxsize=1)
def _prefill_topk():
    from tensorrt_llm._torch.kernels.blackwell.top_k import selfsampling_topk_run_prefill

    return selfsampling_topk_run_prefill


@lru_cache(maxsize=1)
def _sm107_topk_fastpath():
    try:
        from tensorrt_llm._torch.kernels.blackwell.top_k import (
            gvr_topk_decode_self_sampling_host as gvr_host,
        )
        from tensorrt_llm._torch.kernels.blackwell.top_k import (
            selfsampling_topk_run_varlen,
            selfsampling_topk_varlen_ready,
        )
    except ImportError:
        return None
    return gvr_host, selfsampling_topk_varlen_ready, selfsampling_topk_run_varlen


class IndexTopkRowsFp16(OpWrapper):
    """Select the top-k causal positions from FP16 index logits."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103, Arch.SM_107})
    CELLS = (
        Cell(
            why="long and short rows sharing a padded FP16 score buffer",
            spec=dict(width=520, topk=512, lengths=(519, 7), sorting=None),
        ),
        Cell(
            why="ascending sorted FP16 selection for direct sparse attention",
            spec=dict(width=2813, topk=2048, lengths=(2813, 5), sorting="ascending"),
        ),
        Cell(
            why="nonzero row_starts short and long windows unsorted",
            spec=dict(width=544, topk=512, lengths=(10, 540), row_starts=(8, 16), sorting=None),
        ),
        Cell(
            why="nonzero row_starts short and long windows ascending",
            spec=dict(
                width=544, topk=512, lengths=(10, 540), row_starts=(8, 16), sorting="ascending"
            ),
        ),
    )

    def __call__(
        self,
        logits: torch.Tensor,
        lengths: torch.Tensor,
        indices: torch.Tensor,
        *,
        row_starts: torch.Tensor | None = None,
        sorting: str | None = None,
    ) -> torch.Tensor:
        starts = torch.zeros_like(lengths) if row_starts is None else row_starts
        fastpath = (
            _sm107_topk_fastpath()
            if (
                sorting is None
                and is_sm107(logits.device)
                and lengths.is_contiguous()
                and indices.is_contiguous()
                and logits.stride(1) == 1
                and (logits.data_ptr() & 15) == 0
                and (indices.data_ptr() & 15) == 0
            )
            else None
        )
        if fastpath is not None:
            gvr_host, selfsampling_topk_varlen_ready, selfsampling_topk_run_varlen = fastpath
            n, width = logits.shape
            npad = logits.stride(0) if n > 1 else width
            if npad % 8 == 0:
                tier = (
                    0
                    if (128 <= n <= 1024 and width >= 196608)
                    else (1 if (n >= 128 and width >= 98304) else -1)
                )
                if tier >= 0:
                    k = indices.shape[1]
                    d = logits.get_device()
                    num_sms, sm_ver = gvr_host._unpack_device_profile(
                        gvr_host._device_profile_key(d)
                    )
                    wave = gvr_host._prefill_wave_sms(num_sms, sm_ver)
                    nb = gvr_host._prefill_bucket(min(max(width, 1), npad))
                    v16 = gvr_host._prefill_v16(tier, torch.float16, npad)
                    lc = gvr_host._PREFILL_CACHE.get(
                        gvr_host._prefill_cache_key(tier, k, nb, "f16", False, v16, wave)
                    )
                    ws = gvr_host._ws_hot.get(d)
                    if lc is not None and ws is not None:
                        lg = logits
                        if width != npad:
                            need = logits.storage_offset() + n * npad
                            lg = (
                                logits.as_strided((n, npad), (npad, 1), logits.storage_offset())
                                if logits.untyped_storage().size() // 2 >= need
                                else None
                            )
                        if lg is not None:
                            _, fn_t, (scap_t, cmp_t), tail_t = lc
                            fn_t(
                                lg,
                                lengths,
                                indices,
                                ws,
                                0,
                                npad,
                                k,
                                scap_t,
                                cmp_t,
                                1,
                                0,
                                0,
                                0,
                                0,
                                0,
                                starts,
                                *tail_t,
                            )
                            return indices
                if (
                    row_starts is None
                    and n <= 512
                    and selfsampling_topk_varlen_ready(
                        logits,
                        indices,
                        next_n=1,
                        compress_ratio=1,
                        max_seq_len=width,
                        deterministic=False,
                    )
                ):
                    selfsampling_topk_run_varlen(
                        logits,
                        lengths,
                        indices,
                        next_n=1,
                        compress_ratio=1,
                        max_seq_len=width,
                        deterministic=False,
                    )
                    return indices
        # FP16 prefill top-k supports only deterministic=False, sorting=None; sort ascending
        # in-place when requested while keeping -1 tail pads at the end of each row.
        _prefill_topk()(
            logits,
            starts,
            lengths,
            indices,
            deterministic=False,
            sorting=None,
        )
        if sorting == "ascending":
            sentinel = torch.iinfo(torch.int32).max
            sorted_idx = indices.masked_fill(indices < 0, sentinel).sort(dim=1).values
            indices.copy_(sorted_idx.masked_fill_(sorted_idx == sentinel, -1))
        return indices

    def reference(
        self,
        logits: torch.Tensor,
        lengths: torch.Tensor,
        indices: torch.Tensor,
        *,
        row_starts: torch.Tensor | None = None,
        sorting: str | None = None,
    ) -> torch.Tensor:
        result = torch.full_like(indices, -1)
        topk = indices.shape[1]
        for row, length in enumerate(lengths.tolist()):
            start = 0 if row_starts is None else int(row_starts[row].item())
            count = max(0, length - start)
            if count <= topk:
                selected = torch.arange(count, device=logits.device)
            else:
                selected = (
                    logits[row, start:length].float().argsort(descending=True, stable=True)[:topk]
                )
                if sorting == "ascending":
                    selected = selected.sort().values
            result[row, : selected.numel()] = selected.int()
        return result

    def is_valid(
        self,
        logits: torch.Tensor,
        lengths: torch.Tensor,
        indices: torch.Tensor,
        *,
        row_starts: torch.Tensor | None = None,
        sorting: str | None = None,
    ) -> None:
        assert logits.dtype == torch.float16 and logits.stride(1) == 1
        assert logits.stride(0) % 8 == 0, "FP16 top-k scores require 16-byte-aligned rows"
        assert lengths.dtype == torch.int32 and lengths.is_contiguous()
        assert indices.dtype == torch.int32 and indices.is_contiguous()
        assert indices.shape[0] == logits.shape[0] == lengths.numel()
        assert (
            indices.shape[1] >= 8
            and indices.shape[1] % 4 == 0
            and indices.shape[1] <= logits.shape[1]
        )
        if row_starts is not None:
            assert (
                row_starts.dtype == torch.int32
                and row_starts.is_contiguous()
                and row_starts.numel() == lengths.numel()
            )
        assert sorting in (None, "ascending")


index_topk_rows_fp16 = IndexTopkRowsFp16()

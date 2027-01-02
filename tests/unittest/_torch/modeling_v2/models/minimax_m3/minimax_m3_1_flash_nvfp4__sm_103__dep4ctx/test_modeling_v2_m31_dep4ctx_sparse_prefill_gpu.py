# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The NVFP4 sparse prefill of `msa_ctx/prefill.py` equals the packaged entry point bit for bit.

`run_nvfp4_sparse_prefill` is compared with the packaged `build_k2q_csr` and `sparse_atten_nvfp4_kv_func` on the same
queries (E4M3, and BF16, where the combine applies the V global scale), paged NVFP4 K and V and top-16 selection.
K and V are the two planes of one page buffer, as the KV cache hands them out. Every query of the first request selects
KV block 0, so that block spans several work items.
"""

import importlib.util

import pytest
import torch

if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3):
    pytest.skip("the dep4ctx sparse prefill runs on sm_103", allow_module_level=True)
if importlib.util.find_spec("fmha_sm100") is None:
    pytest.skip("the packaged MSA kernels (fmha_sm100) are not installed", allow_module_level=True)

__extra_import_path__ = [".."]
from _m31_dep_fmha import check_default_fmha  # noqa: E402

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_103__dep4ctx.msa_ctx import (  # noqa: E402, E501
    backend,
    prefill,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.msa.msa_prefill import (  # noqa: E402
    _msa_sparse_api,
)

HEADS_Q, HEADS_KV, DIM, PAGE, TOPK = 64, 4, 128, 128, 16
QO_LENS, KV_LENS = (1024, 300), (8192, 300)


def test_dep4ctx_default_fmha(monkeypatch: pytest.MonkeyPatch) -> None:
    check_default_fmha(
        monkeypatch, backend.Dep4ctxMsaSparseAttention, prefill=prefill.Dep4ctxMsaPrefillFmha
    )


class _Metadata:
    """The step fields run_nvfp4_sparse_prefill reads."""

    _msa_csr_workspace = None
    _msa_nvfp4_attn_validated = None


def _step(gen, q_dtype):
    batch = len(QO_LENS)
    pages_per_row = [-(-kv // PAGE) for kv in KV_LENS]
    total_pages = sum(pages_per_row) + 3
    # Pages of the requests in a shuffled pool (page 0 unused).
    order = torch.randperm(total_pages - 1, generator=gen, device="cuda")[: sum(pages_per_row)] + 1
    table = torch.zeros((batch, max(pages_per_row)), dtype=torch.int32, device="cuda")
    first = 0
    for row, count in enumerate(pages_per_row):
        table[row, :count] = order[first : first + count].to(torch.int32)
        first += count
    kv = torch.randint(
        0,
        256,
        (total_pages, 2, HEADS_KV, PAGE, DIM // 2),
        dtype=torch.uint8,
        device="cuda",
        generator=gen,
    )
    k, v = kv[:, 0], kv[:, 1]
    # E4M3 16-element scales between 0.5 and 2.
    scales = torch.randint(
        0x30,
        0x41,
        (total_pages, 2, HEADS_KV, PAGE, DIM // 16),
        dtype=torch.uint8,
        device="cuda",
        generator=gen,
    )
    tokens = sum(QO_LENS)
    q = (torch.randn((tokens, HEADS_Q, DIM), device="cuda", generator=gen) * 0.5).to(q_dtype)
    selection = torch.full((tokens, HEADS_KV, TOPK), -1, dtype=torch.int32, device="cuda")
    row = 0
    for qo, kv in zip(QO_LENS, KV_LENS):
        for i in range(qo):
            own = (kv - qo + i) // PAGE
            earlier = (
                torch.randperm(own, generator=gen, device="cuda")[: TOPK - 2] if own > 1 else None
            )
            picks = {0, own}
            if earlier is not None:
                picks.update(int(p) for p in earlier.tolist())
            picks = sorted(picks)[:TOPK]
            selection[row + i, :, : len(picks)] = torch.tensor(
                picks, dtype=torch.int32, device="cuda"
            )
        row += qo
    return q, k, v, scales, table, selection


def _scale(value):
    """A 16-byte-aligned one-element FP32 global scale."""
    buffer = torch.zeros(4, dtype=torch.float32, device="cuda")
    buffer[0] = value
    return buffer[:1]


@pytest.mark.parametrize("q_dtype", [torch.float8_e4m3fn, torch.bfloat16], ids=["e4m3", "bf16"])
def test_sparse_prefill_matches_the_packaged_entry_point(q_dtype):
    gen = torch.Generator(device="cuda").manual_seed(0)
    q, k, v, scales, table, selection = _step(gen, q_dtype)
    # Non-unit global scales, so a launcher that drops either one fails the comparison.
    k_global, v_global = _scale(0.625), _scale(0.75)
    cu_q = torch.tensor([0, QO_LENS[0], sum(QO_LENS)], dtype=torch.int32, device="cuda")
    cu_kv = torch.tensor([0, KV_LENS[0], sum(KV_LENS)], dtype=torch.int32, device="cuda")
    seq_lens = torch.tensor(KV_LENS, dtype=torch.int32, device="cuda")
    total_rows = sum(-(-kv // PAGE) for kv in KV_LENS)
    sm_scale = DIM**-0.5

    metadata = _Metadata()
    metadata._msa_live_batch = len(QO_LENS)
    metadata._msa_context_prefix_bounds = (max(QO_LENS), max(KV_LENS), sum(KV_LENS), total_rows)
    metadata.msa_cu_q_lens = cu_q
    metadata.msa_cu_kv_lens = cu_kv
    metadata.msa_block_table = table
    metadata.msa_seq_lens_cuda = seq_lens
    out = torch.empty((sum(QO_LENS), HEADS_Q, DIM), dtype=torch.bfloat16, device="cuda")
    prefill.run_nvfp4_sparse_prefill(
        q,
        k,
        v,
        scales,
        selection,
        metadata,
        sm_scale=sm_scale,
        k_global_scale=k_global,
        v_global_scale=v_global,
        num_rows=len(QO_LENS),
        out=out,
    )

    sparse = _msa_sparse_api()
    row_ptr, q_indices, schedule = sparse.build_k2q_csr(
        selection.permute(1, 0, 2).contiguous(),
        cu_q,
        cu_kv,
        PAGE,
        total_k=sum(KV_LENS),
        max_seqlen_k=max(KV_LENS),
        max_seqlen_q=max(QO_LENS),
        total_rows=total_rows,
        qhead_per_kv=HEADS_Q // HEADS_KV,
        return_schedule=True,
    )
    expected = sparse.sparse_atten_nvfp4_kv_func(
        q,
        k,
        v,
        scales[:, 0],
        scales[:, 1],
        k_global,
        v_global,
        row_ptr,
        q_indices,
        TOPK,
        cu_seqlens_q=cu_q,
        cu_seqlens_k=cu_kv,
        max_seqlen_q=max(QO_LENS),
        max_seqlen_k=max(KV_LENS),
        blk_kv=PAGE,
        causal=True,
        softmax_scale=sm_scale,
        partial_dtype=torch.bfloat16,
        return_softmax_lse=False,
        page_table=table,
        seqused_k=seq_lens,
        schedule=schedule,
    )
    torch.cuda.synchronize()
    assert int(metadata._msa_csr_workspace[3].target_q_per_cta) <= 512
    assert torch.isfinite(out.float()).all()
    assert torch.equal(out.view(torch.int16), expected.view(torch.int16))

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The sm_103 DEP ModelCore's Q8KV4 sparse decode attention on one sm_103 GPU, against PyTorch attention over the
same quantized cache.

The K / V pages are written by the in-tree NVFP4 cache writer (`fused_write_layer_caches_nvfp4`: E2M1 data, K block
scales token-major, V block scales in the 4x4 token-quad order) with unit global scales, and the decode runs on MSA
v1's `BatchDecodeWithPagedKVCacheWrapper` with the build options this ModelCore plans for its deployments
(`q8kv4_decode.decode_options`). The wrapper is called directly so the KV split count can be set. The reference reads
the cache bytes back, dequantizes them as the kernel does (E2M1 value times E4M3 block scale, rounded to E4M3), and
runs FP32 softmax attention of the FP8 queries over the selected pages through the page table, masked at the
sequence length.

* Two tiles, one CTA (`num_kv_splits=1`): one query over two selected pages whose second page is partial and holds
  the highest valid score, with a still higher score past the sequence length. A kernel that does not rescale the
  first tile's output when the second tile raises the running maximum, or that reads the masked tail, misses the
  reference.
* Split KV (`num_kv_splits` 2 and 4, with the 16- and 32-rank options: a reduction launch and the in-kernel merge):
  two requests, two KV heads with different selections of 16 pages through a shuffled page table, pages with
  distinct values and score offsets, a partial and a full last page. A kernel that reads the wrong physical page or
  weighs the splits wrongly misses the reference.

The kernels are JIT-built on first use; the cache of the first run serves later ones.
"""

import pytest
import torch

from tensorrt_llm._torch.attention.backends.sparse.minimax_m3.kernels.msa_scatter import (
    fused_write_layer_caches_nvfp4,
)
from tensorrt_llm._torch.modeling_v2._router_index import NoTarget

try:
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_103__dep import (
        deployment,
    )
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_103__dep.attention import (  # noqa: E501
        q8kv4_decode,
    )
except NoTarget as exc:
    pytest.skip(str(exc), allow_module_level=True)

PAGE = 128
HEAD_DIM = 128
TOPK = 16
GQA = 16
SM_SCALE = HEAD_DIM**-0.5
# FP8 probabilities in the PV product and the BF16 output.
ATOL = RTOL = 2e-2
_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _sm103() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (10, 3)


needs_sm103 = pytest.mark.skipif(not _sm103(), reason="needs an sm_103 GPU")


def _hadamard_row(index: int) -> torch.Tensor:
    """Row `index` of the 128 x 128 Sylvester Hadamard matrix: +-1 entries, rows mutually orthogonal."""
    h = torch.ones(1, 1)
    while h.shape[0] < HEAD_DIM:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return h[index].cuda()


def _write_cache(
    k: torch.Tensor, v: torch.Tensor, slots: torch.Tensor, num_pages: int, kv_heads: int
):
    """K / V [tokens, kv_heads * 128] BF16 written at `slots` into one [pages, 2 (K, V), kv_heads, 128, .] pool per
    role; returns the K data, V data, K scale and V scale views (uint8)."""
    data = torch.zeros(
        num_pages, 2, kv_heads, PAGE, HEAD_DIM // 2, dtype=torch.uint8, device="cuda"
    )
    scale = torch.zeros(
        num_pages, 2, kv_heads, PAGE, HEAD_DIM // 16, dtype=torch.uint8, device="cuda"
    )
    unit = torch.ones(3, dtype=torch.float32, device="cuda")
    assert fused_write_layer_caches_nvfp4(
        data[:, 0], data[:, 1], scale[:, 0], scale[:, 1], None, slots, k, v, None, unit
    )
    return data[:, 0], data[:, 1], scale[:, 0], scale[:, 1]


def _slots(block_table_row: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    return (block_table_row[positions // PAGE].long() * PAGE + positions % PAGE).to(torch.int32)


def _dequant(packed: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """[128, 64] E2M1 bytes (low nibble first) and [128, 8] token-major E4M3 scales -> [128, 128] FP32, each
    value times its block scale rounded to E4M3 as the kernel's dequantization does."""
    lut = torch.tensor(_E2M1, dtype=torch.float32, device=packed.device)
    lut = torch.cat([lut, -lut])
    raw = packed.long()
    values = torch.stack([lut[raw & 0xF], lut[raw >> 4]], -1).flatten(-2)
    block_scale = scales.contiguous().view(torch.float8_e4m3fn).float().repeat_interleave(16, -1)
    return (values * block_scale).to(torch.float8_e4m3fn).float()


def _page(cache, physical: int, head: int):
    """(K, V) FP32 [128, 128] of one physical page and KV head; V's scales read in the 4x4 token-quad order
    [token // 4, scale column, token % 4]."""
    k_data, v_data, k_scale, v_scale = cache
    v_scale_token_major = (
        v_scale[physical, head].reshape(32, 8, 4).permute(0, 2, 1).reshape(PAGE, 8)
    )
    return (
        _dequant(k_data[physical, head], k_scale[physical, head]),
        _dequant(v_data[physical, head], v_scale_token_major),
    )


def _selected(cache, topk, block_table, seq_lens, request: int, head: int):
    """The kernel's view of one (request, KV head): the K / V tokens of its selected logical pages (the first
    min(visible pages, 16) entries) and their mask at the sequence length."""
    seq = int(seq_lens[request])
    count = min((seq + PAGE - 1) // PAGE, TOPK)
    keys, values, valid = [], [], []
    for page in topk[request, head, :count].tolist():
        k_page, v_page = _page(cache, int(block_table[request, page]), head)
        keys.append(k_page)
        values.append(v_page)
        valid.append(page * PAGE + torch.arange(PAGE, device="cuda") < seq)
    return torch.cat(keys), torch.cat(values), torch.cat(valid)


def _reference(cache, q, topk, block_table, seq_lens, kv_heads: int) -> torch.Tensor:
    """FP32 attention of the FP8 queries [batch, heads, 128] over each KV head's selected pages."""
    out = torch.empty(q.shape, dtype=torch.float32, device="cuda")
    for request in range(q.shape[0]):
        for head in range(kv_heads):
            keys, values, valid = _selected(cache, topk, block_table, seq_lens, request, head)
            rows = q[request, head * GQA : (head + 1) * GQA].float()
            scores = (rows @ keys.T * SM_SCALE).masked_fill(~valid, float("-inf"))
            out[request, head * GQA : (head + 1) * GQA] = torch.softmax(scores, -1) @ values
    return out


def _run(
    world_size: int, q, cache, topk, block_table, seq_lens, kv_heads: int, splits: int
) -> torch.Tensor:
    from msa_v1_q8kv4.attention.decode.q8kv4 import BatchDecodeWithPagedKVCacheWrapper

    k_data, v_data, k_scale, v_scale = cache
    wrapper = BatchDecodeWithPagedKVCacheWrapper(options=q8kv4_decode.decode_options(world_size))
    wrapper.plan(
        topk,
        block_table,
        seq_lens,
        q_len_per_req=1,
        num_q_heads=kv_heads * GQA,
        num_kv_heads=kv_heads,
        num_kv_splits=splits,
        sm_scale=SM_SCALE,
    )
    out = torch.full(q.shape, float("nan"), dtype=torch.bfloat16, device="cuda")
    wrapper.run(
        q,
        (k_data, v_data),
        kv_cache_sf=(k_scale.view(torch.float8_e4m3fn), v_scale.view(torch.float8_e4m3fn)),
        out=out,
    )
    torch.cuda.synchronize()
    return out


@needs_sm103
def test_two_tiles_rescale_when_the_partial_page_holds_the_maximum():
    gen = torch.Generator(device="cuda").manual_seed(11)
    kv_heads, seq = 1, PAGE + 37
    # Inside and past the sequence length, both on the second page.
    top, decoy = PAGE + 20, PAGE + 90
    block_table = torch.tensor([[3, 1]], dtype=torch.int32, device="cuda")
    seq_lens = torch.tensor([seq], dtype=torch.int32, device="cuda")
    topk = torch.full((1, kv_heads, TOPK), -1, dtype=torch.int32, device="cuda")
    topk[0, 0, :2] = torch.tensor([0, 1], dtype=torch.int32)

    u, w = _hadamard_row(1), _hadamard_row(2)
    k = 0.5 * torch.randn(2 * PAGE, HEAD_DIM, device="cuda", generator=gen)
    v = 0.5 * torch.randn(2 * PAGE, HEAD_DIM, device="cuda", generator=gen)
    k[top], v[top] = 0.6 * u, w
    k[decoy], v[decoy] = 1.2 * u, -w
    q = (u + 0.25 * torch.randn(1, GQA, HEAD_DIM, device="cuda", generator=gen)).to(
        torch.float8_e4m3fn
    )
    positions = torch.arange(2 * PAGE, device="cuda")
    cache = _write_cache(
        k.to(torch.bfloat16), v.to(torch.bfloat16), _slots(block_table[0], positions), 4, kv_heads
    )

    out = _run(16, q, cache, topk, block_table, seq_lens, kv_heads, splits=1)
    ref = _reference(cache, q, topk, block_table, seq_lens, kv_heads)

    # The inputs reach the rescale: every head's highest valid score is on the second page, well above the first's.
    keys, values, valid = _selected(cache, topk, block_table, seq_lens, 0, 0)
    scores = (q[0].float() @ keys.T * SM_SCALE).masked_fill(~valid, float("-inf"))
    first, second = scores[:, :PAGE], scores[:, PAGE:]
    assert bool((second.max(-1).values > first.max(-1).values + 3.0).all())
    assert bool((second.argmax(-1) == top - PAGE).all())
    # Both tiles' partials combined without rescaling the first one to the final maximum: far from the reference.
    partials = [(s - s.max(-1, keepdim=True).values).exp() for s in (first, second)]
    unrescaled = (partials[0] @ values[:PAGE] + partials[1] @ values[PAGE:]) / (
        partials[0].sum(-1, keepdim=True) + partials[1].sum(-1, keepdim=True)
    )
    assert float((unrescaled - ref[0]).abs().max()) > 10 * ATOL

    torch.testing.assert_close(out.float(), ref, atol=ATOL, rtol=RTOL)


@needs_sm103
@pytest.mark.parametrize("splits", [2, 4])
@pytest.mark.parametrize("world_size", deployment.WORLD_SIZES)
def test_split_decode_matches_dense_attention(world_size, splits):
    gen = torch.Generator(device="cuda").manual_seed(23)
    kv_heads, max_pages = 2, 24
    # A partial and a full last page; both requests see more than 16 pages, so all 16 entries are read.
    lengths = [20 * PAGE + 45, 18 * PAGE]
    num_pages = len(lengths) * max_pages
    block_table = (
        torch.randperm(num_pages, device="cuda", generator=gen)
        .to(torch.int32)
        .view(len(lengths), max_pages)
    )
    seq_lens = torch.tensor(lengths, dtype=torch.int32, device="cuda")
    directions = [_hadamard_row(1 + head) for head in range(kv_heads)]

    keys, values, slots = [], [], []
    topk = torch.empty(len(lengths), kv_heads, TOPK, dtype=torch.int32, device="cuda")
    for request, seq in enumerate(lengths):
        visible = (seq + PAGE - 1) // PAGE
        positions = torch.arange(visible * PAGE, device="cuda")
        page_of = positions // PAGE
        k = 0.5 * torch.randn(positions.numel(), kv_heads, HEAD_DIM, device="cuda", generator=gen)
        v = 0.5 * torch.randn(positions.numel(), kv_heads, HEAD_DIM, device="cuda", generator=gen)
        for head, direction in enumerate(directions):
            # Per-page score offsets of up to about +-2.8 and distinct per-page value offsets in [-1, 1].
            offset = (torch.rand(visible, device="cuda", generator=gen) - 0.5) * 0.5
            bias = torch.linspace(-1.0, 1.0, visible, device="cuda")[
                torch.randperm(visible, device="cuda", generator=gen)
            ]
            k[:, head] += offset[page_of, None] * direction
            v[:, head] += bias[page_of, None]
            # Past the sequence length: scores above every valid one.
            k[seq:, head] = 1.5 * direction
            v[seq:, head] = 3.0
            chosen = (
                torch.randperm(visible - 1, device="cuda", generator=gen)[: TOPK - 1].sort().values
            )
            topk[request, head, : TOPK - 1] = chosen.to(torch.int32)
            topk[request, head, TOPK - 1] = visible - 1
        keys.append(k.reshape(-1, kv_heads * HEAD_DIM))
        values.append(v.reshape(-1, kv_heads * HEAD_DIM))
        slots.append(_slots(block_table[request], positions))
    cache = _write_cache(
        torch.cat(keys).to(torch.bfloat16),
        torch.cat(values).to(torch.bfloat16),
        torch.cat(slots),
        num_pages,
        kv_heads,
    )
    q = torch.cat(
        [
            direction
            + 0.25 * torch.randn(len(lengths), GQA, HEAD_DIM, device="cuda", generator=gen)
            for direction in directions
        ],
        dim=1,
    ).to(torch.float8_e4m3fn)

    out = _run(world_size, q, cache, topk, block_table, seq_lens, kv_heads, splits)
    ref = _reference(cache, q, topk, block_table, seq_lens, kv_heads)

    # The pages are distinct: the same selection read through the other request's page table is far off.
    swapped = _reference(cache, q, topk, block_table.flip(0), seq_lens, kv_heads)
    assert float((swapped - ref).abs().max()) > 5 * ATOL

    torch.testing.assert_close(out.float(), ref, atol=ATOL, rtol=RTOL)

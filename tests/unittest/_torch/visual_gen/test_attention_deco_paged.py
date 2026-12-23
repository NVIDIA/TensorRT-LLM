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
"""Block-causal DeCo. A block sees a different KV prefix for each batch element."""

import pytest
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from tensorrt_llm._torch.visual_gen.cute_dsl_kernels.blackwell import deco_attention


def _inputs(device, page_size=32, pages=13, seq_len=67, group=3):
    torch.manual_seed(387)
    q = torch.randn(2, seq_len, 2 * group, 128, device=device, dtype=torch.bfloat16)
    pool = torch.randn(2 * pages, 2, 2, page_size, 128, device=device, dtype=q.dtype)
    table = torch.randperm(2 * pages, device=device, dtype=torch.int32).view(2, pages)
    lengths = torch.tensor(
        [pages * page_size - 1, (pages // 2) * page_size + 1], device=device, dtype=torch.int32
    )
    return q, pool, table, lengths


def _workspace(q, pool, table, **kwargs):
    batch, seq_len, heads, _ = q.shape
    size = deco_attention.paged_workspace_size(
        batch, seq_len, heads, pool.shape[2], table.shape[1], pool.shape[3], q.device, **kwargs
    )
    return torch.empty(size, device=q.device, dtype=torch.uint8)


def _reference(q, pool, table, lengths):
    k, v = pool[table.long()].transpose(1, 3).unbind(2)
    k, v = k.flatten(2, 3), v.flatten(2, 3)
    mask = torch.arange(k.size(2), device=q.device) < lengths[:, None, None, None]
    # Keep the oracle independent of the fused BF16 GQA backend selected on each GPU.
    with sdpa_kernel(SDPBackend.MATH):
        out = F.scaled_dot_product_attention(
            q.transpose(1, 2).float(), k.float(), v.float(), attn_mask=mask, enable_gqa=True
        )
    assert torch.isfinite(out).all()
    return out.transpose(1, 2)


@pytest.mark.parametrize("qk,pv", [("nvfp4", "fp8"), ("mxfp8", "fp8"), ("nvfp4", "nvfp4")])
def test_deco_paged_grouped(require_deco_kernels, qk, pv):
    device = require_deco_kernels(pv)
    if qk not in deco_attention.qk_formats():
        pytest.skip(f"{qk} QK is unavailable on this GPU")
    # Enough keys for split-KV on both architectures. Last pages are partially visible.
    pages = 129
    q, pool, table, lengths = _inputs(device, pages=pages)
    kwargs = dict(pv=pv, qk=qk, rank=16, qk_smoothing=True)
    workspace = _workspace(q, pool, table, **kwargs)

    def run():
        ops = deco_attention.prepare_paged(q, pool, table, lengths, workspace, **kwargs)
        assert "hot" not in ops.buffers
        assert isinstance(ops.basis, torch.Tensor)
        assert ops.basis.shape[:2] == (2, 2)
        return deco_attention.attention(ops, torch.empty_like(q))

    ref = _reference(q, pool, table, lengths)
    # Unwritten slots in the pool can be NaNs. Neither statistics nor packing may read them.
    pool[table[0, -1], :, :, -1] = torch.nan
    pool[table[1, pages // 2], :, :, 1:] = torch.nan
    table[1, pages // 2 + 1 :] = -1
    out = run()
    similarity = F.cosine_similarity(
        out.transpose(1, 2).float().flatten(2), ref.transpose(1, 2).flatten(2), dim=-1
    )
    assert (similarity > 0.9).all(), similarity

    # Remap every physical page without changing any logical K/V row. Smoothing
    # samples the original K directly, even with externally computed Grams.
    pool = pool.flip(0)
    table = torch.where(table >= 0, pool.size(0) - 1 - table, table)
    assert torch.equal(out, run())

    # One extreme head cannot change the basis or tensor scales of its neighbors.
    pool[table[0].long(), :, 1] *= 64
    q[0, :, 3:] *= 32
    changed = run()
    assert torch.equal(out[1], changed[1])
    assert torch.equal(out[0, :, :3], changed[0, :, :3])
    assert not torch.equal(out[0, :, 3:], changed[0, :, 3:])


def test_deco_paged_smoothing_draw(require_deco_kernels):
    """The transform must match the one obtained from just the selected Q and K rows."""
    device = require_deco_kernels()
    q, pool, table, lengths = _inputs(device, pages=256, seq_len=641, group=1)
    lengths[1] = 513  # A sparse prefix requires more than one permutation tile.
    kwargs = dict(rank=0, pv="fp8", qk_smoothing=True)

    def draw(capacity, length):
        generator = torch.Generator(device=device).manual_seed(0)
        order = torch.randperm(capacity - 128, device=device, generator=generator)
        middle = order[order < length - 128][:384] + 64
        edge = torch.arange(64, device=device)
        return torch.cat((edge, middle, length - 64 + edge))

    # The same permutation is filtered separately for each live prefix.
    ops = deco_attention.prepare_paged(q, pool, table, lengths, **kwargs)
    selected_q = q.index_select(1, draw(641, 641))
    selected = []
    for pages, length in zip(table, lengths.tolist(), strict=True):
        rows = draw(table.size(1) * pool.size(3), length)
        tokens = pool[pages[rows // 32].long(), :, :, rows % 32]
        selected.append(tokens.reshape(16, 32, 2, 2, 128).permute(0, 2, 3, 1, 4))
    selected_table = torch.arange(32, device=device, dtype=torch.int32).view(2, 16)
    expected = deco_attention.prepare_paged(
        selected_q, torch.cat(selected), selected_table, torch.full_like(lengths, 512), **kwargs
    )
    assert torch.equal(ops.buffers["transform"], expected.buffers["transform"])


@pytest.mark.parametrize("group", [1, 3])
def test_deco_paged_replay(require_deco_kernels, group):
    device = require_deco_kernels()
    q, pool, table, lengths = _inputs(device, page_size=8, pages=3, seq_len=7, group=group)
    kwargs = dict(rank=0, pv="fp8", qk_smoothing=group > 1)
    workspace = _workspace(q, pool, table, **kwargs)
    out = torch.empty_like(q)

    def run(workspace=None):
        ops = deco_attention.prepare_paged(q, pool, table, lengths, workspace, **kwargs)
        assert ops.basis is None
        deco_attention.attention(ops, out)

    # Grouped queries may need padding to a whole tile. Both workspace modes
    # must preserve the original token and head order, including across replay.
    run(workspace)
    explicit = out.clone()
    run()
    assert torch.equal(out, explicit)
    ref = _reference(q, pool, table, lengths)
    assert (F.cosine_similarity(out.float(), ref, dim=-1) > 0.9).all()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    table.copy_(table.flip(1))
    lengths[0] = 0
    lengths[1] = 1
    graph.replay()
    torch.testing.assert_close(out[0], torch.zeros_like(out[0]), atol=0, rtol=0)
    expected = pool[table[1, 0], 1, :, 0].repeat_interleave(group, dim=0)
    torch.testing.assert_close(out[1], expected.expand_as(out[1]), atol=0.05, rtol=0.05)
    replayed = out.clone()
    run()
    assert torch.equal(out, replayed)


def test_deco_paged_grouped_offset(require_deco_kernels):
    """Aligned, contiguous GQA tensors can have a storage offset of one BF16 value."""
    device = require_deco_kernels()
    q, pool, table, lengths = _inputs(device, page_size=8, pages=3, seq_len=7)

    def shifted():
        # Import a slice starting one element before a 256-byte boundary.
        storage = q.new_empty(q.numel() + 128)
        return torch.from_dlpack(storage[127:])[1:].view_as(q)

    def run(query, out):
        ops = deco_attention.prepare_paged(query, pool, table, lengths, rank=0, pv="fp8")
        return deco_attention.attention(ops, out)

    query = shifted().copy_(q)
    assert query.storage_offset() == 1
    assert torch.equal(run(query, shifted()), run(q, torch.empty_like(q)))


def test_deco_paged_validation(require_deco_kernels):
    device = require_deco_kernels()
    q, pool, table, lengths = _inputs(device)
    with pytest.raises(ValueError, match="seq_lens_kv"):
        deco_attention.prepare_paged(q, pool, table, lengths.long())
    workspace = _workspace(q, pool, table)
    with pytest.raises(ValueError, match="workspace"):
        deco_attention.prepare_paged(q, pool, table, lengths, workspace[:-1])


def test_deco_paged_basis_reuse(require_deco_kernels):
    device = require_deco_kernels()
    q, pool, table, lengths = _inputs(device)
    kwargs = dict(rank=16, pv="fp8")
    workspace = _workspace(q, pool, table, **kwargs)

    def run(**extra):
        ops = deco_attention.prepare_paged(q, pool, table, lengths, workspace, **kwargs, **extra)
        return ops.basis, deco_attention.attention(ops, torch.empty_like(q))

    basis, ref = run()
    saved = basis.clone()
    caller, actual = run(basis=saved)
    assert caller is saved
    assert torch.equal(actual, ref)
    assert torch.equal(run(basis=basis)[1], ref)
    with pytest.raises(ValueError, match="basis"):
        run(basis=saved.repeat_interleave(3, dim=1))
    with pytest.raises(ValueError, match="basis"):
        run(basis=workspace[: saved.numel() * 4].view(torch.float32).view_as(saved))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _, replayed = run(basis=saved)
    q.normal_()
    pool.normal_()
    lengths.sub_(1)
    graph.replay()
    eager = run(basis=saved)[1]
    assert torch.equal(replayed, eager)
    assert not torch.equal(ref, eager)
    # Keep Q and KV fixed and change just the graph's external basis.
    saved.zero_()
    graph.replay()
    assert not torch.equal(eager, replayed)
    assert torch.equal(run(basis=saved)[1], replayed)
    with pytest.raises(ValueError, match="qk_smoothing"):
        deco_attention.prepare_paged(
            q, pool, table, lengths, **kwargs, basis=saved, qk_smoothing=True
        )
    with pytest.raises(ValueError, match="basis"):
        deco_attention.prepare_paged(q, pool, table, lengths, rank=0, pv="fp8", basis=saved)


@pytest.mark.parametrize("pv", ["fp8", "nvfp4"])
def test_deco_paged_separate_basis_replay(require_deco_kernels, pv):
    """Both bases must survive alternations between short, full and empty prefixes."""
    device = require_deco_kernels(pv)
    q, pool, table, lengths = _inputs(device, pages=129)
    kwargs = dict(rank=16, pv=pv, bases="separate")
    ws = _workspace(q, pool, table, **kwargs)
    source = deco_attention.prepare_paged(q, pool, table, lengths, ws, **kwargs)
    saved = tuple(t.clone() for t in source.basis)

    def run(workspace):
        ops = deco_attention.prepare_paged(
            q, pool, table, lengths, workspace, **kwargs, basis=saved
        )
        return deco_attention.attention(ops, torch.empty_like(q))

    expected = deco_attention.attention(source, torch.empty_like(q))
    assert torch.equal(run(ws), expected)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = run(ws)
    # With 129 pages of 32 keys, SM120 NVFP4 PV splits the keys at token 2048.
    for n in (0, 1, 127, 128, 129, 2048, 2049, 4095):
        lengths[0], lengths[1] = n, 4095 - n
        table.copy_(table.flip(1))
        ws.fill_(255)
        graph.replay()
        assert torch.isfinite(actual).all()
        assert torch.equal(actual, run(torch.zeros_like(ws)))

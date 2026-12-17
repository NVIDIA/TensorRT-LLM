# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from itertools import product

import pytest
import torch

from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.attention_adapters import (
    H3BlockSparseAttention,
    H3PrimsRoutedAttention,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.attention_adapters.prims_routed import (
    _vsa_routes_to_prims,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.ops.vsa import (
    build_h3_vsa_metadata,
    h3_vsa_attention,
)


@pytest.mark.cpu_only
def test_h3_vsa_geometry():
    metadata = build_h3_vsa_metadata((7, 5, (5, 5, 7)), 0.9, "cpu")
    valid = metadata.source >= 0
    assert metadata.sizes.sum() == 187
    assert metadata.prefix_tiles == 2
    torch.testing.assert_close(metadata.source[metadata.inverse], torch.arange(187))
    assert torch.unique(metadata.source[valid]).numel() == 187
    # Partial text/audio tiles must not be pooled together.
    assert metadata.sizes[:2].tolist() == [7, 5]


def _vsa_cases():
    cells = (
        (cell.spec["segments"], cell.spec["batch"], cell.spec["sparsity"])
        for cell in h3_vsa_attention.CELLS
    )
    layout_cases = product(((7, 5, (5, 5, 7)), (7, (4, 4, 12))), (1, 2), (0.0, 0.5, 0.9))
    return list(dict.fromkeys((*cells, *layout_cases)))


@pytest.mark.parametrize(("segments", "batch", "sparsity"), _vsa_cases())
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_h3_vsa_backends_masked_reference(sparsity, batch, segments):
    if torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("PrimTS block-sparse test requires Blackwell")
    torch.manual_seed(42)
    metadata = build_h3_vsa_metadata(segments, sparsity, "cuda")
    seq_len = metadata.inverse.numel()
    q, k, v = [
        torch.randn(batch, seq_len, 2, 128, device="cuda", dtype=torch.bfloat16) for _ in range(3)
    ]
    gate = torch.randn_like(q) * 0.1
    trtllm_adapter = H3PrimsRoutedAttention(
        layer_idx=0,
        num_heads=2,
        num_kv_heads=2,
        head_dim=128,
        attention_metadata_state={},
    )
    cute_adapter = H3BlockSparseAttention(num_heads=2, head_dim=128)
    reference = []

    def run_trtllm(qt, kt, vt, routes):
        seq = qt.shape[1]
        tensors = [x.view(batch, seq, 2, 128) for x in (qt, kt, vt)]
        actual = trtllm_adapter.forward(*tensors, batch_size=batch, seq_len=seq, routes=routes)
        prims_routes = _vsa_routes_to_prims(routes, batch=batch, heads=2)
        blocks = torch.zeros(batch, 2, seq // 64, seq // 64, dtype=torch.bool, device="cuda")
        for b in range(batch):
            for head in range(2):
                for row in range(seq // 64):
                    start, end = prims_routes["block_indptr"][b, head, row : row + 2].tolist()
                    blocks[b, head, row, prims_routes["block_indices"][start:end].long()] = True
        prefix = metadata.prefix_tiles
        assert blocks[:, :, :prefix].all()
        assert blocks[..., :prefix].all()
        mask = blocks.repeat_interleave(64, -2).repeat_interleave(64, -1)
        mask &= (metadata.source >= 0)[None, None, None, :]
        expected = torch.nn.functional.scaled_dot_product_attention(
            *[x.transpose(1, 2) for x in tensors],
            attn_mask=mask,
        ).transpose(1, 2)
        actual = actual.view_as(expected)
        valid = metadata.source >= 0
        torch.testing.assert_close(actual[:, valid], expected[:, valid], atol=0.02, rtol=0.02)
        pooled = [
            x.view(batch, -1, 64, 2, 128).sum(2, dtype=torch.float32)
            / metadata.sizes[None, :, None, None]
            for x in tensors
        ]
        qp, kp, vp = [x.transpose(1, 2) for x in pooled]
        coarse = (qp @ kp.transpose(-2, -1) / 128**0.5).softmax(-1) @ vp
        coarse = coarse.transpose(1, 2).to(q.dtype)[:, metadata.inverse // 64]
        reference.append(expected[:, metadata.inverse] + coarse * gate)
        return actual.flatten(2)

    def run_cute(qt, kt, vt, routes):
        seq = qt.shape[1]
        tensors = [x.view(batch, seq, 2, 128) for x in (qt, kt, vt)]
        return cute_adapter.forward(*tensors, batch_size=batch, seq_len=seq, routes=routes).flatten(
            2
        )

    output = h3_vsa_attention(q, k, v, gate, metadata, run_trtllm)
    torch.testing.assert_close(output, reference[0], atol=0.02, rtol=0.02)
    torch.testing.assert_close(
        output, h3_vsa_attention.reference(q, k, v, gate, metadata, None), atol=0.02, rtol=0.02
    )
    cute_output = h3_vsa_attention(q, k, v, gate, metadata, run_cute)
    torch.testing.assert_close(cute_output, reference[0], atol=0.02, rtol=0.02)

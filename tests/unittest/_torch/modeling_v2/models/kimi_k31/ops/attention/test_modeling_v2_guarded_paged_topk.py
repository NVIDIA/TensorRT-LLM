# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check ordered GVR pool rows and the producer-signaled exceptional-input contract on SM103."""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.dep_paged_topk import (
    dep_paged_topk,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.guarded_paged_topk import (
    guarded_paged_topk,
)

__extra_import_path__ = ["../../../..", "."]
from _k31_topk_inputs import on_sm103  # noqa: E402
from _validating import certifying  # noqa: E402,F401


@on_sm103
@pytest.mark.parametrize("cell", guarded_paged_topk.CELLS, ids=lambda cell: cell.why)
def test_guarded_paged_topk(cell, certifying, monkeypatch):  # noqa: F811
    certifying(guarded_paged_topk)
    monkeypatch.setenv("TRTLLM_K31_DEP_GVR_FUSED_REMAP", "1")
    config = cell.spec
    batch = config["batch"]
    rows = batch * config["next_n"]
    width = config["max_seq_len"]
    pitch = (width + 255) // 256 * 256
    storage = torch.full((rows, pitch), float("inf"), device="cuda")
    flags = storage.view(torch.int32)[:, -1]
    flags.zero_()
    # The six causal rows of one request straddle the page-count crossover.
    lens_data = [1, 2047, 4096, 2048 * 64 + 3, 167_031, config["context_lens"][1]]
    lengths = torch.tensor(
        [lens_data[i % len(lens_data)] for i in range(batch)], device="cuda", dtype=torch.int32
    )
    longest = max(lens_data)
    generator = torch.Generator(device="cuda").manual_seed(18217 + batch)
    bucket = torch.randperm(longest, device="cuda", generator=generator) % 2053
    # A minority of positive values and a positive-zero plateau place the cutoff at +0
    # on long rows. The ordinary finite path must choose the smallest tied columns.
    scores = torch.where(bucket % 3 == 0, 0.0, -(bucket + 1).float())
    scores = torch.where(bucket >= 2046, (bucket - 2045).float(), scores)
    storage[:, :longest].copy_(scores)
    page_count = (longest + 63) // 64
    table = (
        torch.arange(page_count * batch, device="cuda", dtype=torch.int32)
        .view(batch, page_count)
        .flip((1,))
    )
    table[:, 1::97] = -1

    indices = torch.empty((rows, 2048), dtype=torch.int32, device="cuda")
    scratch = torch.empty((rows, 10, 2048), dtype=torch.int32, device="cuda")
    expert = None
    if config.get("expert_scratch", False):
        expert_storage = torch.full((52 * 1024**2 + 256,), 0xAC, dtype=torch.uint8, device="cuda")
        expert = expert_storage[128:-128]
    args = dict(
        logits=storage[:, :width],
        kv_lens=lengths,
        indices=indices,
        next_n=6,
        max_seq_len=width,
        block_table=table,
        block_size=64,
        stride_factor=1536,
        layer_id=7,
        radix_aux_indices=scratch,
        wide_k5=config["wide_k5"],
        split_workspace=expert,
        staged_final_bin=config.get("staged_final_bin", False),
    )
    if config.get("staged_final_bin", False):
        from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.attention import (
            guarded_paged_topk as kernel,
        )

        kernel.prewarm_staged_final_bin()
        warmed = set(kernel.gvr._COMPILE_CACHE)
    guarded_paged_topk(**args)
    if config.get("staged_final_bin", False):
        assert set(kernel.gvr._COMPILE_CACHE) == warmed
    reference = torch.empty_like(indices)
    guarded_paged_topk.reference(**dict(args, indices=reference))
    torch.testing.assert_close(indices, reference, rtol=0, atol=0)
    # The producer can initialize its borrowed radix counters in its existing metadata launch.
    counters = scratch.reshape(-1)[:512] if expert is None else expert[:2048].view(torch.int32)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        counters.zero_()
        guarded_paged_topk(**args, counters_initialized=True)
    indices.fill_(-1987)
    graph.replay()
    torch.testing.assert_close(indices, reference, rtol=0, atol=0)

    if config.get("staged_final_bin", False):
        # The 97-group sample skips these 3,200 high scores in the last histogram bin.
        lengths[0] = 163_880
        n = 163_880 - 5
        columns = torch.arange(n, device="cuda")
        row = ((columns * 73) % 257).float() / 257
        hot = columns[13::47]
        hot = hot[(hot // 8) % 97 != 0][:3200]
        row[hot] = 2 + torch.arange(hot.numel(), device="cuda").float() / 4096
        storage[0, :n].copy_(row)
        logical = hot[-2048:]
        pages = table[0, logical // 64]
        expected = torch.where(pages >= 0, pages * 1536 + 7 * 64 + logical % 64, -1).int()
        indices.fill_(-1987)
        graph.replay()
        assert torch.equal(indices[0], expected)
        saved = indices.clone()
        guarded_paged_topk(**dict(args, staged_final_bin=False))
        assert torch.equal(indices, saved)

        # A short or padded row can occupy the same graph alongside the long row.
        lengths[0] = 0
        graph.replay()
        assert torch.all(indices[:6] == -1)
        guarded_paged_topk.reference(**dict(args, indices=reference))
        assert torch.equal(indices, reference)

    # Replay with a longer request and four exceptional rows. The original policies can differ
    # on NaN payloads; compare to the exact parent used for this deployment.
    lengths[0] = longest
    storage[0, 1:longest:3521] = float("nan")
    storage.view(torch.int32)[1, 0:longest:97] = -4_194_303  # Negative quiet NaN.
    storage[2, :longest:2] = -0.0
    storage[2, 1:longest:2] = 0.0
    storage[3, :longest:2] = float("inf")
    flags[:4].fill_(1)
    dep_paged_topk(
        args["logits"],
        lengths,
        reference,
        6,
        width,
        table,
        64,
        1536,
        7,
        wide_k5=config["wide_k5"],
        split_workspace=expert,
    )
    indices.fill_(-1987)
    graph.replay()
    torch.testing.assert_close(indices, reference, rtol=0, atol=0)
    if expert is not None:
        assert torch.all(expert_storage[:128] == 0xAC) and torch.all(expert_storage[-128:] == 0xAC)

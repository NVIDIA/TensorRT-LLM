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
"""Tests for SM90 and SM100 small-head native ETAP and split-KV in sparse FlashMLA."""

from typing import Optional

import pytest
import torch

from tensorrt_llm._utils import get_sm_version

try:
    from tensorrt_llm.flash_mla import flash_mla_sparse_fwd

    HAS_FLASH_MLA = True
except ImportError:
    flash_mla_sparse_fwd = None
    HAS_FLASH_MLA = False

pytestmark = pytest.mark.skipif(
    not HAS_FLASH_MLA or not torch.cuda.is_available(),
    reason="Requires FlashMLA CUDA build",
)


def _is_supported_etap_arch() -> bool:
    sm = get_sm_version()
    return sm == 90 or (100 <= sm < 110)


def _ref_sparse_mla_bf16(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float,
    d_v: int = 512,
    attn_sink: Optional[torch.Tensor] = None,
    topk_length: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    s_q, h_q, _ = q.shape
    s_kv = kv.shape[0]
    topk = indices.shape[2]
    out = torch.zeros((s_q, h_q, d_v), device=q.device, dtype=torch.float32)
    max_logits = torch.full((s_q, h_q), float("-inf"), device=q.device, dtype=torch.float32)
    lse = torch.full((s_q, h_q), float("inf"), device=q.device, dtype=torch.float32)
    if s_q == 0 or topk == 0:
        return out.to(torch.bfloat16), max_logits, lse
    qf = q.float()
    kvf = kv[:, 0, :].float()
    idx = indices[:, 0, :].long()
    valid = (idx >= 0) & (idx < s_kv)
    if topk_length is not None:
        pos = torch.arange(topk, device=q.device).unsqueeze(0)
        valid = valid & (pos < topk_length.unsqueeze(1))
    safe_idx = idx.clamp(0, max(s_kv - 1, 0))
    for i in range(s_q):
        v_i = valid[i]
        if not v_i.any():
            continue
        sel = kvf[safe_idx[i][v_i]]
        scores = torch.matmul(qf[i], sel.T) * sm_scale
        m = scores.amax(dim=-1)
        exps = torch.exp(scores - m.unsqueeze(-1))
        denom = exps.sum(dim=-1)
        max_logits[i] = m
        lse[i] = m + torch.log(denom)
        denom_with_sink = (
            denom + torch.exp(attn_sink.float() - m) if attn_sink is not None else denom
        )
        probs = exps / denom_with_sink.unsqueeze(-1)
        out[i] = torch.matmul(probs, sel[:, :d_v])
    return out.to(torch.bfloat16), max_logits, lse


@pytest.mark.parametrize("heads", [8, 16, 32])
@pytest.mark.parametrize("d_qk", [512, 576])
@pytest.mark.parametrize("topk", [64, 192, 640, 2048])
@torch.inference_mode()
def test_flash_mla_sparse_small_heads_etap(
    heads: int, d_qk: int, topk: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SM90/SM100 native 8/16/32-head ETAP matches FP32 reference and padded 64-head FlashMLA."""
    if not _is_supported_etap_arch():
        pytest.skip("SM90/SM100 ETAP small-head kernel test")
    monkeypatch.delenv("FLASH_MLA_ETAP_SPLITS", raising=False)
    torch.manual_seed(heads * 100 + d_qk + topk)
    s_q, s_kv = 165, 4096
    q = torch.randn((s_q, heads, d_qk), device="cuda", dtype=torch.bfloat16) * 0.2
    kv = torch.randn((s_kv, 1, d_qk), device="cuda", dtype=torch.bfloat16) * 0.2
    indices = torch.randint(0, s_kv, (s_q, 1, topk), device="cuda", dtype=torch.int32)
    indices[0].fill_(-1)
    indices[1, :, :64] = -1
    topk_len = torch.full((s_q,), topk, device="cuda", dtype=torch.int32)
    topk_len[:4] = torch.tensor([0, 1, 63, topk], device="cuda", dtype=torch.int32)
    topk_len[100:110] = 0
    sink = torch.randn((heads,), device="cuda", dtype=torch.float32) * 0.5
    sm_scale = d_qk**-0.5

    actual = flash_mla_sparse_fwd(
        q, kv, indices, sm_scale, d_v=512, attn_sink=sink, topk_length=topk_len
    )
    ref = _ref_sparse_mla_bf16(
        q, kv, indices, sm_scale, d_v=512, attn_sink=sink, topk_length=topk_len
    )
    torch.testing.assert_close(actual[0], ref[0], atol=2e-2, rtol=3e-2)
    torch.testing.assert_close(actual[1], ref[1], atol=2e-4, rtol=2e-4)
    torch.testing.assert_close(actual[2], ref[2], atol=2e-4, rtol=2e-4)

    k_pad = ((topk + 127) // 128) * 128
    idx_pad = torch.full((s_q, 1, k_pad), -1, device="cuda", dtype=torch.int32)
    idx_pad[..., :topk] = indices
    pos = torch.arange(topk, device="cuda").view(1, 1, topk)
    idx_pad[..., :topk] = torch.where(pos < topk_len.view(-1, 1, 1), idx_pad[..., :topk], -1)
    q_pad = torch.zeros((s_q, 64, d_qk), device="cuda", dtype=torch.bfloat16)
    q_pad[:, :heads] = q
    sink_pad = torch.full((64,), float("-inf"), device="cuda", dtype=torch.float32)
    sink_pad[:heads] = sink
    padded = flash_mla_sparse_fwd(q_pad, kv, idx_pad, sm_scale, d_v=512, attn_sink=sink_pad)
    torch.testing.assert_close(actual[0], padded[0][:, :heads], atol=2e-2, rtol=3e-2)
    torch.testing.assert_close(actual[1], padded[1][:, :heads], atol=2e-4, rtol=2e-4)
    torch.testing.assert_close(actual[2], padded[2][:, :heads], atol=2e-4, rtol=2e-4)


@pytest.mark.parametrize("heads", [8, 16, 32])
@pytest.mark.parametrize("d_qk", [512, 576])
@torch.inference_mode()
def test_flash_mla_sparse_etap_split_kv(
    heads: int, d_qk: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SM90/SM100 ETAP split-KV matches FP32 reference across explicit splits and CUDA graph auto-split."""
    if not _is_supported_etap_arch():
        pytest.skip("SM90/SM100 ETAP split-KV kernel test")
    if get_sm_version() == 90 and heads == 32:
        pytest.skip("SM90 ETAP split-KV targets 8 and 16 heads")
    torch.manual_seed(heads * 31 + d_qk)
    s_q, s_kv, topk = 4, 4096, 2048
    q = torch.randn((s_q, heads, d_qk), device="cuda", dtype=torch.bfloat16) * 0.2
    kv = torch.randn((s_kv, 1, d_qk), device="cuda", dtype=torch.bfloat16) * 0.2
    indices = torch.randint(0, s_kv, (s_q, 1, topk), device="cuda", dtype=torch.int32)
    indices[0, :, :128] = -1
    sink = torch.randn((heads,), device="cuda", dtype=torch.float32) * 0.5
    sm_scale = d_qk**-0.5
    ref = _ref_sparse_mla_bf16(q, kv, indices, sm_scale, d_v=512, attn_sink=sink)

    num_sms = torch.cuda.get_device_properties(q.device).multi_processor_count
    max_splits = min(32, num_sms // s_q, topk // 128)
    partial_state_elems = s_q * heads * (512 + 2)
    peaks: dict[int, int] = {}
    for splits in (1, 2, 4, 8, 16):
        monkeypatch.setenv("FLASH_MLA_ETAP_SPLITS", str(splits))
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        got = flash_mla_sparse_fwd(q, kv, indices, sm_scale, d_v=512, attn_sink=sink)
        torch.cuda.synchronize()
        peaks[splits] = torch.cuda.max_memory_allocated()
        torch.testing.assert_close(got[0], ref[0], atol=2e-2, rtol=3e-2)
        torch.testing.assert_close(got[1], ref[1], atol=2e-4, rtol=2e-4)
        torch.testing.assert_close(got[2], ref[2], atol=2e-4, rtol=2e-4)
        del got

    # The split path allocates a [s_q, splits, h_q, d_v + 2] FP32 partial state buffer; the
    # single-split path allocates none, so the peak must grow by at least that buffer.
    for splits in (2, 4, 8, 16):
        expected_splits = splits if splits <= max_splits else 1 << (max_splits.bit_length() - 1)
        split_bytes = partial_state_elems * expected_splits * 4
        assert peaks[splits] - peaks[1] >= split_bytes, (
            f"FLASH_MLA_ETAP_SPLITS={splits} did not allocate the split-KV partial state buffer"
        )

    for invalid in ("0", "33", "4x", ""):
        monkeypatch.setenv("FLASH_MLA_ETAP_SPLITS", invalid)
        with pytest.raises(ValueError, match="FLASH_MLA_ETAP_SPLITS"):
            flash_mla_sparse_fwd(q, kv, indices, sm_scale, d_v=512, attn_sink=sink)

    tl = torch.tensor([0, 1, 64, topk], device="cuda", dtype=torch.int32)
    monkeypatch.setenv("FLASH_MLA_ETAP_SPLITS", "8")
    got_tl = flash_mla_sparse_fwd(q, kv, indices, sm_scale, d_v=512, attn_sink=sink, topk_length=tl)
    ref_tl = _ref_sparse_mla_bf16(q, kv, indices, sm_scale, d_v=512, attn_sink=sink, topk_length=tl)
    torch.testing.assert_close(got_tl[0], ref_tl[0], atol=2e-2, rtol=3e-2)
    torch.testing.assert_close(got_tl[1], ref_tl[1], atol=2e-4, rtol=2e-4)
    torch.testing.assert_close(got_tl[2], ref_tl[2], atol=2e-4, rtol=2e-4)

    monkeypatch.delenv("FLASH_MLA_ETAP_SPLITS", raising=False)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        got_graph = flash_mla_sparse_fwd(q, kv, indices, sm_scale, d_v=512, attn_sink=sink)
    torch.cuda.synchronize()
    graph_peak = torch.cuda.max_memory_allocated()
    graph.replay()
    torch.testing.assert_close(got_graph[0], ref[0], atol=2e-2, rtol=3e-2)
    torch.testing.assert_close(got_graph[1], ref[1], atol=2e-4, rtol=2e-4)
    torch.testing.assert_close(got_graph[2], ref[2], atol=2e-4, rtol=2e-4)

    auto_split_names = {"NVIDIA H20", "NVIDIA H100 80GB HBM3", "NVIDIA H200"}
    sm_version = get_sm_version()
    auto_split = (100 <= sm_version < 110) or (
        sm_version == 90 and torch.cuda.get_device_name(q.device) in auto_split_names
    )
    if auto_split:
        auto_splits = 1 << (max_splits.bit_length() - 1)
        graph_split_bytes = partial_state_elems * auto_splits * 4
        assert graph_peak - peaks[1] >= graph_split_bytes, (
            "CUDA graph capture did not enable the ETAP split-KV partial state buffer"
        )


@pytest.mark.parametrize("heads", [64, 128])
@pytest.mark.parametrize("d_qk", [512, 576])
@torch.inference_mode()
def test_flash_mla_sparse_head64_128_regression(heads: int, d_qk: int) -> None:
    """Both Hopper SM90 and Blackwell SM100 preserve native 64/128-head sparse prefill."""
    if not _is_supported_etap_arch():
        pytest.skip("SM90/SM100 sparse FlashMLA regression test")
    torch.manual_seed(heads * 17 + d_qk)
    s_q, s_kv, topk = 8, 2048, 512
    q = torch.randn((s_q, heads, d_qk), device="cuda", dtype=torch.bfloat16) * 0.2
    kv = torch.randn((s_kv, 1, d_qk), device="cuda", dtype=torch.bfloat16) * 0.2
    indices = torch.randint(0, s_kv, (s_q, 1, topk), device="cuda", dtype=torch.int32)
    sink = torch.randn((heads,), device="cuda", dtype=torch.float32) * 0.5
    sm_scale = d_qk**-0.5
    got = flash_mla_sparse_fwd(q, kv, indices, sm_scale, d_v=512, attn_sink=sink)
    ref = _ref_sparse_mla_bf16(q, kv, indices, sm_scale, d_v=512, attn_sink=sink)
    torch.testing.assert_close(got[0], ref[0], atol=2e-2, rtol=3e-2)
    torch.testing.assert_close(got[1], ref[1], atol=2e-4, rtol=2e-4)
    torch.testing.assert_close(got[2], ref[2], atol=2e-4, rtol=2e-4)

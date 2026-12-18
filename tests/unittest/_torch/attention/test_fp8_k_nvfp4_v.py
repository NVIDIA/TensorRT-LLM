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
import pytest
import torch

from tensorrt_llm._torch.fp8_k_nvfp4_v import packed_kv_width, split_kv_pages


@pytest.mark.cpu_only
@pytest.mark.parametrize("dim, width", [(128, 200), (256, 400)])
@pytest.mark.parametrize("heads", [1, 2, 8])
def test_packed_pages(dim: int, width: int, heads: int) -> None:
    assert packed_kv_width(dim) == width
    # Adjacent physical slots can contain pages for other layers.
    raw = torch.zeros((6, 1, heads, 64, width), dtype=torch.uint8)
    cache = raw[::2].view(torch.float8_e4m3fn)
    k, v, sf = split_kv_pages(cache, dim)
    n = heads * 64 * dim
    for i, plane in enumerate((k, v, sf), 1):
        assert plane.stride(0) == 2 * heads * 64 * width
        plane[1].view(torch.uint8).fill_(i)
    page = raw[2].flatten()
    assert (page[:n] == 1).all()
    assert (page[n : n + n // 2] == 2).all()
    assert (page[n + n // 2 :] == 3).all()
    assert raw.count_nonzero() == heads * 64 * width


@pytest.mark.cpu_only
def test_reject_homogeneous_pages() -> None:
    with pytest.raises(ValueError, match="Invalid fp8_k_nvfp4_v cache"):
        split_kv_pages(torch.empty((3, 2, 1, 64, 128), dtype=torch.float8_e4m3fn), 128)


@pytest.mark.parametrize("dim, heads", [(128, 2), (256, 1)])
def test_paged_prefill_and_graph_decode(dim: int, heads: int) -> None:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in (
        (10, 0),
        (10, 3),
    ):
        pytest.skip("Requires SM100 or SM103")
    import flashinfer

    if not hasattr(flashinfer, "paged_fp8_k_nvfp4_v_fmha"):
        pytest.skip("FlashInfer does not provide mixed paged attention")
    from tensorrt_llm._torch.attention.kernels.blackwell.fp8_k_nvfp4_v import append_and_attend

    with torch.cuda.stream(torch.cuda.Stream()), torch.device("cuda"):
        torch.manual_seed(123)
        fp8 = torch.float8_e4m3fn
        cache = torch.zeros((3, 1, heads, 64, packed_kv_width(dim)), dtype=fp8)
        table = torch.tensor([[2, 0]], dtype=torch.int32)
        q = torch.randn(67, heads * 4, dim, dtype=torch.bfloat16)
        k = torch.randn(67, heads, dim, dtype=torch.bfloat16)
        # Exactly representable E2M1 values, varying E4M3 scales per token and group.
        sf = torch.randint(1, 9, (67, heads, dim // 16, 1)).float() / 16
        pattern = torch.tensor([1, -6, 0, 3, -2, 4, 0.5, -1.5]).repeat(2)
        v = (sf * pattern).reshape_as(k).bfloat16()
        out = torch.empty_like(q)
        rows = torch.zeros(67, dtype=torch.int32)
        pos = torch.arange(67, dtype=torch.int32)
        lens = torch.tensor([65], dtype=torch.int32)
        ptr = torch.tensor([0, 65], dtype=torch.int32)

        def run(start: int, end: int) -> None:
            append_and_attend(
                q[start:end],
                k[start:end],
                v[start:end],
                cache,
                table,
                rows[start:end],
                pos[start:end],
                lens,
                ptr,
                end - start,
                out[start:end],
                dim**-0.5,
            )

        run(0, 65)
        ptr[1] = 1
        lens.fill_(66)
        run(65, 66)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run(65, 66)
        q_ref = q.to(fp8).float()
        k_ref = k.to(fp8).float().repeat_interleave(4, dim=1)
        v_ref = v.float().repeat_interleave(4, dim=1)
        scores = torch.einsum("thd,shd->hts", q_ref, k_ref) * dim**-0.5
        scores.masked_fill_(torch.ones(67, 67, dtype=torch.bool).triu(1), -torch.inf)
        ref = torch.einsum("hts,shd->thd", scores.softmax(-1), v_ref)
        torch.testing.assert_close(out[:66].float(), ref[:66], atol=0.08, rtol=0.06)
        for x in (q, k, v, pos):
            x[65].copy_(x[66])
        lens.fill_(67)
        graph.replay()
        torch.testing.assert_close(out[65].float(), ref[66], atol=0.08, rtol=0.06)
        assert cache[1].view(torch.uint8).count_nonzero() == 0

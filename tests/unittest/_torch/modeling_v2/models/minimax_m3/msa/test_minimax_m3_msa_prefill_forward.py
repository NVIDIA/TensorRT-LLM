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
"""MiniMax-M3.1 sparse prefill attention (the patched MSA E4M3X forward, sm_107).

* The persistent forward writes the per-item forward's output bytes (both stay served: short calls keep the per-item
  launch), with and without the MXFP8 copy; the shape gate (perf4's: at least 512 query rows and a KV history of at
  least 6x the rows, 2x below 12288 rows) sends the other calls to the per-item launch.
* FP8 split partials (a caller's opt-in) stay within the E4M3 error of the BF16 partials, repeat bitwise and keep the
  MXFP8 copy bitwise ``mxfp8_quantize`` of their output.
* The split-free cold-chunk forward stays within the same bound of the split path on the calls it takes (perf4's
  selection: at most 2048 cached tokens and 4096 KV tokens per request).
* The torch LPT order past the single-CTA rank sort leaves the rows of the in-place sort a capture still takes.
"""

import math

import pytest
import torch

_HEAD_Q, _HEAD_KV, _D, _PAGE, _TOPK = 64, 4, 128, 128, 16
# E4M3 keeps 3 mantissa bits: about 2-3 % relative error per partial value, averaged down by the split merge.
_FP8P_REL_L2 = 0.03
# Split-free and split path both keep E4M3 P and an MXFP8-class output; they differ in the merge.
_SPLITFREE_REL_L2 = 0.04

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _modules():
    if torch.cuda.get_device_capability() != (10, 7):
        pytest.skip("SM107 only")
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.msa.kernels.msa_utils import (
        require_msa_module,
    )

    require_msa_module()
    prefill_bf16x = pytest.importorskip("fmha_sm100_prefill_bf16x")
    from fmha_sm100 import sparse

    return prefill_bf16x, sparse


def _topk_blocks(q_len, kv_len, gen, device):
    """[Hkv, q_len, TopK] batch-local causal block ids (own block, block 0, random others), -1 padded."""
    pos = torch.arange(kv_len - q_len, kv_len, device=device)
    nb = pos // _PAGE + 1
    maxnb = int(nb.max())
    j = torch.arange(maxnb, device=device)
    keys = torch.rand((_HEAD_KV, q_len, maxnb), generator=gen, device=device)
    keys = torch.where(j[None, None, :] >= nb[None, :, None], torch.full_like(keys, 2.0), keys)
    keys = torch.where(
        (j[None, None, :] == (nb - 1)[None, :, None]) | (j == 0)[None, None, :],
        torch.full_like(keys, -1.0),
        keys,
    )
    k = min(_TOPK, maxnb)
    idx = torch.topk(keys, k, dim=-1, largest=False).indices
    idx = torch.where(idx >= nb[None, :, None], torch.full_like(idx, 1 << 30), idx)
    idx = torch.sort(idx, dim=-1).values
    idx = torch.where(idx >= (1 << 30), torch.full_like(idx, -1), idx)
    if k < _TOPK:
        pad = torch.full((_HEAD_KV, q_len, _TOPK - k), -1, dtype=idx.dtype, device=device)
        idx = torch.cat([idx, pad], -1)
    return idx.to(torch.int32)


def _inputs(sparse, segments, seed):
    device = torch.device("cuda", torch.cuda.current_device())
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    q_lens, kv_lens = [s[0] for s in segments], [s[1] for s in segments]
    pages_per = [-(-kv // _PAGE) for kv in kv_lens]
    pages = sum(pages_per) + 8
    perm = torch.randperm(pages, generator=gen, device=device).to(torch.int32)
    table = torch.zeros((len(segments), max(pages_per)), dtype=torch.int32, device=device)
    start = 0
    for b, n in enumerate(pages_per):
        table[b, :n] = perm[start : start + n]
        start += n
    data_shape = (pages, _HEAD_KV, _PAGE, _D // 2)
    scale_shape = (pages, _HEAD_KV, _PAGE, _D // 16)

    def scales():
        return (
            torch.empty(scale_shape, device=device)
            .uniform_(0.25, 1.0, generator=gen)
            .to(torch.float8_e4m3fn)
            .view(torch.uint8)
        )

    cu_q = torch.tensor(
        [0, *torch.tensor(q_lens).cumsum(0).tolist()], dtype=torch.int32, device=device
    )
    cu_k = torch.tensor(
        [0, *torch.tensor(kv_lens).cumsum(0).tolist()], dtype=torch.int32, device=device
    )
    q2k = torch.cat([_topk_blocks(ql, kl, gen, device) for ql, kl in segments], dim=1).contiguous()
    k2q_row_ptr, _, schedule = sparse.build_k2q_csr(
        q2k,
        cu_q,
        cu_k,
        _PAGE,
        total_k=sum(kv_lens),
        max_seqlen_k=max(kv_lens),
        max_seqlen_q=max(q_lens),
        total_rows=sum(pages_per),
        qhead_per_kv=_HEAD_Q // _HEAD_KV,
        return_schedule=True,
    )
    inputs = dict(
        q=torch.randn((sum(q_lens), _HEAD_Q, _D), device=device, generator=gen).to(
            torch.float8_e4m3fn
        ),
        paged_kv_cache=(
            torch.randint(0, 256, data_shape, dtype=torch.uint8, device=device, generator=gen),
            torch.randint(0, 256, data_shape, dtype=torch.uint8, device=device, generator=gen),
        ),
        kv_cache_sf=(scales(), scales()),
        kv_indices=table,
        kv_indptr=None,
        cu_seqlens_q=cu_q,
        cu_seqlens_k=cu_k,
        k2q_row_ptr=k2q_row_ptr,
        schedule=schedule,
        sm_scale=1.0 / math.sqrt(_D),
        topk=_TOPK,
        seqused_k=torch.tensor(kv_lens, dtype=torch.int32, device=device),
        k_global_scale=torch.tensor([0.5], dtype=torch.float32, device=device),
        v_global_scale=torch.tensor([0.75], dtype=torch.float32, device=device),
        total_k=sum(kv_lens),
    )
    return inputs, q2k


def _run(prefill_bf16x, inputs, sink, **kwargs):
    total_q = int(inputs["q"].shape[0])
    device = inputs["q"].device
    outs = {"out": torch.empty((total_q, _HEAD_Q, _D), dtype=torch.bfloat16, device=device)}
    if sink:
        width = _HEAD_Q * _D
        outs["o_fp8"] = torch.empty((total_q, width), dtype=torch.uint8, device=device)
        outs["sf_out"] = torch.zeros(
            (-(-total_q // 128) * 128 * width // 32,), dtype=torch.uint8, device=device
        )
    prefill_bf16x.run_prefill(**inputs, **outs, **kwargs)
    return outs


def _rel_l2(got, ref):
    got, ref = got.float(), ref.float()
    return float((got - ref).norm() / ref.norm())


def _assert_mxfp8_copy(got, rows):
    q8, sf = torch.ops.trtllm.mxfp8_quantize(got["out"].view(rows, -1), True)
    assert torch.equal(got["o_fp8"].view(torch.uint8), q8.view(torch.uint8))
    assert torch.equal(got["sf_out"][: sf.numel()], sf.view(torch.uint8).reshape(-1))


def _fp8p_jit(rows, kv_rows):
    from fmha_sm100_prefill_bf16x import jit

    device = torch.device("cuda", torch.cuda.current_device())
    module = jit.load_fp8p_extension(device, rows=rows, kv_rows=kv_rows)
    # Prebuilt only: an SM107 wheel carries it (build_wheel.py requires it there).
    assert module is not None, "the prebuilt FP8-partials forward is not installed"
    return jit


@pytest.mark.parametrize(
    "segments,taken",
    [
        ([(8192, 8192)], False),
        ([(8192, 16384)], True),
        ([(5000, 5000), (3192, 7000)], False),
        ([(600, 600)], False),
        ([(500, 132096)], False),
        ([(16384, 98303)], False),
        ([(16384, 98304)], True),
    ],
    ids=["8k_1x", "8k_2x", "batch2_1.5x", "short_1x", "500_rows", "16k_below_6x", "16k_6x"],
)
def test_persistent_forward_shape_gate(segments, taken):
    """Calls the persistent forward does not take run the per-item launch: the loader hands them no module."""
    _modules()
    from fmha_sm100_prefill_bf16x import jit

    rows = sum(s[0] for s in segments)
    kv_rows = sum(s[1] for s in segments)
    assert jit._persist_shape(rows, kv_rows) is taken
    module = jit.load_persist_extension(torch.device("cuda"), rows=rows, kv_rows=kv_rows)
    assert (module is not None) is taken


@torch.inference_mode()
@pytest.mark.parametrize(
    "segments,sink",
    [
        ([(8192, 16384)], True),
        ([(16384, 147456)], True),
        ([(1024, 132096)], False),
        ([(5000, 12000), (3192, 7000)], True),
        ([(600, 1200)], False),
    ],
    ids=["8k_2x", "16k_on_128k", "1k_on_128k", "batch2", "short_padded_topk"],
)
def test_persistent_forward_is_bitwise_the_per_item_forward(segments, sink, monkeypatch):
    prefill_bf16x, sparse = _modules()
    from fmha_sm100_prefill_bf16x import interface, jit

    rows = sum(s[0] for s in segments)
    kv_rows = sum(s[1] for s in segments)
    assert jit._persist_shape(rows, kv_rows), (
        "every case here is a shape the persistent forward takes"
    )
    # Prebuilt only: an SM107 wheel carries it (build_wheel.py requires it there).
    assert (
        jit.load_persist_extension(torch.device("cuda"), rows=rows, kv_rows=kv_rows) is not None
    ), "the prebuilt persistent forward is not installed"
    inputs, _ = _inputs(sparse, segments, seed=rows % 9973)
    with monkeypatch.context() as per_item:
        per_item.setattr(interface, "load_persist_extension", lambda *args, **kwargs: None)
        ref = _run(prefill_bf16x, inputs, sink)
    for _ in range(3):
        got = _run(prefill_bf16x, inputs, sink)
        torch.cuda.synchronize()
        for name in ref:
            assert torch.equal(ref[name].view(torch.uint8), got[name].view(torch.uint8)), name
        # The claim counters are back at zero between launches.
        assert interface._stream_persist_counters(inputs["q"].device).tolist() == [0, 0]


@torch.inference_mode()
@pytest.mark.parametrize(
    "segments,sink",
    [
        ([(8192, 8192)], True),
        ([(16384, 147456)], True),
        ([(5000, 5000), (3192, 7000)], True),
        ([(8192, 139264), (8192, 147456)], False),
        ([(600, 600)], True),
    ],
    ids=["8k", "16k_on_128k", "batch2", "2x8k_on_128k", "short_padded_topk"],
)
def test_fp8_partials_close_to_bf16_partials(segments, sink):
    prefill_bf16x, sparse = _modules()
    rows = sum(s[0] for s in segments)
    _fp8p_jit(rows, sum(s[1] for s in segments))
    inputs, _ = _inputs(sparse, segments, seed=rows % 9973)
    ref = _run(prefill_bf16x, inputs, sink)
    got = _run(prefill_bf16x, inputs, sink, fp8_partials=True)
    again = _run(prefill_bf16x, inputs, sink, fp8_partials=True)
    torch.cuda.synchronize()
    assert torch.isfinite(got["out"].float()).all()
    # The FP8-partials forward ran: it does not write the BF16 partials' bytes.
    assert not torch.equal(got["out"].view(torch.uint8), ref["out"].view(torch.uint8))
    assert _rel_l2(got["out"], ref["out"]) < _FP8P_REL_L2
    assert torch.equal(got["out"].view(torch.uint8), again["out"].view(torch.uint8))
    if sink:
        _assert_mxfp8_copy(got, rows)


@pytest.mark.parametrize(
    "max_prefix,max_kv_len,selected",
    [
        (0, 4096, True),
        (0, 4097, False),
        (2048, 4096, True),
        (2049, 4096, False),
        (0, 0, False),
        (0, 1, True),
    ],
)
def test_splitfree_cold_selection(max_prefix, max_kv_len, selected):
    """Calls past the split-free bounds keep the split path."""
    _modules()
    from fmha_sm100_prefill_bf16x import interface

    assert interface.splitfree_cold_selected(max_prefix, max_kv_len) is selected


@torch.inference_mode()
@pytest.mark.parametrize(
    "segments",
    [[(4096, 4096)], [(2000, 2000), (1048, 3096)], [(600, 600)]],
    ids=["cold_4k", "batch2_short_prefix", "short"],
)
def test_splitfree_cold_close_to_split_path(segments):
    prefill_bf16x, sparse = _modules()
    from fmha_sm100_prefill_bf16x import interface

    rows = sum(s[0] for s in segments)
    kv_rows = sum(s[1] for s in segments)
    jit = _fp8p_jit(rows, kv_rows)
    module = jit._load_fp8p_extension(jit._device_arch(torch.device("cuda")), True)
    # Prebuilt only: an SM107 wheel carries it.
    assert module is not None and hasattr(module, "splitfree_run"), (
        "the split-free forward is not installed"
    )
    assert interface.splitfree_cold_selected(
        max(s[1] - s[0] for s in segments), max(s[1] for s in segments)
    )
    inputs, q2k = _inputs(sparse, segments, seed=rows % 9973)
    ref = _run(prefill_bf16x, inputs, True, fp8_partials=True)
    width = _HEAD_Q * _D
    runs = []
    for _ in range(2):
        got = dict(
            out=torch.full(
                tuple(inputs["q"].shape), float("nan"), dtype=torch.bfloat16, device="cuda"
            ),
            o_fp8=torch.empty((rows, width), dtype=torch.uint8, device="cuda"),
            sf_out=torch.zeros(
                (-(-rows // 128) * 128 * width // 32,), dtype=torch.uint8, device="cuda"
            ),
        )
        k_data, v_data = inputs["paged_kv_cache"]
        k_sf, v_sf = inputs["kv_cache_sf"]
        interface.run_splitfree_cold(
            module,
            inputs["q"],
            k_data,
            v_data,
            k_sf,
            v_sf,
            inputs["kv_indices"],
            inputs["cu_seqlens_q"],
            inputs["seqused_k"],
            q2k.permute(1, 0, 2).contiguous(),
            inputs["sm_scale"],
            inputs["k_global_scale"],
            inputs["v_global_scale"],
            blocks16=sum(-(-s[0] // 16) for s in segments),
            image_pages=sum(-(-s[1] // 128) for s in segments),
            **got,
        )
        runs.append(got)
    torch.cuda.synchronize()
    got, again = runs
    assert torch.isfinite(got["out"].float()).all()
    assert _rel_l2(got["out"], ref["out"]) < _SPLITFREE_REL_L2
    for key in got:
        assert torch.equal(got[key].view(torch.uint8), again[key].view(torch.uint8))
    _assert_mxfp8_copy(got, rows)


_LPT_ROWS = 24000  # past the 16384-row single-CTA rank sort and the Triton sort: the torch order


@pytest.mark.parametrize("work_count", [0, 1, _LPT_ROWS // 3, _LPT_ROWS])
@pytest.mark.parametrize("shape", [(256, 1, 3000, 260000), (512, 2, 40000, 1 << 19)])
def test_lpt_torch_order_matches_the_in_place_sort(work_count, shape, monkeypatch):
    prepare_k2q_csr = pytest.importorskip("fmha_sm100.cute.src.sm100.prepare_k2q_csr")
    from fmha_sm100.cute.src.sm100.prepare_scheduler import SparseAttentionSchedule

    monkeypatch.setattr(prepare_k2q_csr, "_lpt_ext", lambda: None)
    monkeypatch.setattr(prepare_k2q_csr, "triton", None)
    q_cap, heads, rows, q_bound = shape
    order = dict(q_cap=q_cap, q_bound=q_bound, total_rows=rows, head_kv=heads)
    gen = torch.Generator().manual_seed(1000 * work_count + q_cap)
    md = torch.empty((_LPT_ROWS, 6), dtype=torch.int32)
    md[:, 0] = torch.randint(0, heads, (_LPT_ROWS,), generator=gen, dtype=torch.int32)
    md[:, 1] = torch.randint(0, rows, (_LPT_ROWS,), generator=gen, dtype=torch.int32)
    md[:, 2] = torch.randint(0, q_bound, (_LPT_ROWS,), generator=gen, dtype=torch.int32)
    md[:, 3] = torch.randint(1, q_cap + 1, (_LPT_ROWS,), generator=gen, dtype=torch.int32)
    md[:, 4:] = torch.randint(-(2**31), 2**31 - 1, (_LPT_ROWS, 2), generator=gen, dtype=torch.int32)
    # Fields at the top of their ranges, and rows past work_count holding garbage in every column.
    md[0, :4] = torch.tensor([heads - 1, rows - 1, q_bound - 1, q_cap], dtype=torch.int32)
    tail = _LPT_ROWS - work_count
    md[work_count:, :4] = torch.randint(
        -(2**31), 2**31 - 1, (tail, 4), generator=gen, dtype=torch.int32
    )

    def schedule():
        return SparseAttentionSchedule(
            enabled=True,
            scheduler_metadata=md.cuda(),
            work_count=torch.tensor([work_count], dtype=torch.int32, device="cuda"),
        )

    ref = schedule()
    with monkeypatch.context() as capture:
        # A call under stream capture keeps the in-place sort.
        capture.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
        prepare_k2q_csr._lpt_reorder(ref, **order)
    got = schedule()
    before = got.scheduler_metadata
    prepare_k2q_csr._lpt_reorder(got, **order)
    torch.cuda.synchronize()
    assert got.scheduler_metadata.data_ptr() != before.data_ptr()
    assert got._lpt_spare is before
    assert torch.equal(got.scheduler_metadata, ref.scheduler_metadata)

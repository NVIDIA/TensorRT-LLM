# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``megamoe_stage_routes`` / ``megamoe_stage_inputs`` write a MegaMoE bucket's staging byte for
byte as torch copies, fills and ``fp4_quantize.into`` do: routes in rows ``[0, n)`` (only the live
rows of a live-row word), -1 and 0 after them."""

from types import SimpleNamespace

import pytest
import torch
from _torch.moe.megamoe_staging_test_utils import _garbage

from tensorrt_llm._torch.moe import live_rows
from tensorrt_llm._torch.moe.fused_moe.mega_moe.mega_moe_cute_dsl import MegaMoECuteDsl

ROWS, TOP_K = 16, 6

_NEEDS_CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
_DEVICES = [
    pytest.param("cpu", marks=pytest.mark.cpu_only),
    pytest.param("cuda", marks=_NEEDS_CUDA),
]


@pytest.mark.parametrize(
    "id_dtype,out_dtype",
    [(torch.int32, torch.int64), (torch.int32, torch.int32), (torch.int64, torch.int64)],
)
@pytest.mark.parametrize("rows", [0, 1, 7, ROWS])
@pytest.mark.parametrize(
    "hidden,device",
    [
        pytest.param(None, "cpu", marks=pytest.mark.cpu_only),
        pytest.param(None, "cuda", marks=_NEEDS_CUDA),
        pytest.param(7168, "cuda", marks=_NEEDS_CUDA),
        pytest.param(2080, "cuda", marks=_NEEDS_CUDA),
    ],
)
def test_stage_routes_matches_torch_copies_and_fills(device, id_dtype, out_dtype, rows, hidden):
    gen = torch.Generator().manual_seed(rows)
    info = torch.iinfo(torch.int32)
    ids = torch.randint(-1, 384, (rows, TOP_K), dtype=id_dtype, generator=gen)
    if rows:
        ids[0, :2] = torch.tensor([info.max, info.min])  # widening keeps the sign
    ids = ids.to(device)
    weights = torch.rand(rows, TOP_K, generator=gen).to(device)
    ids_out = _garbage((ROWS, TOP_K), out_dtype, gen, device)
    weights_out = _garbage((ROWS, TOP_K), torch.float32, gen, device)
    want_ids, want_weights = ids_out.clone(), weights_out.clone()
    want_ids[:rows].copy_(ids)
    want_weights[:rows].copy_(weights)
    want_ids[rows:].fill_(-1)
    want_weights[rows:].zero_()

    if hidden is None:
        torch.ops.trtllm.megamoe_stage_routes(ids, weights, ids_out, weights_out)
    else:
        x = (torch.randn(rows, hidden, generator=gen) * 3).to(torch.bfloat16).cuda()
        x[::3, 16:32] = 0
        scale = torch.tensor([448 * 6 / 7.5], device="cuda")
        fp4 = _garbage((x.shape[0], hidden // 2), torch.uint8, gen, device)
        sf = _garbage((x.shape[0], hidden // 16), torch.uint8, gen, device)
        want_fp4, want_sf = fp4.clone(), sf.clone()
        torch.ops.trtllm.fp4_quantize.into(x, scale, want_fp4, want_sf, False)
        torch.ops.trtllm.megamoe_stage_inputs(x, scale, fp4, sf, ids, weights, ids_out, weights_out)
        assert torch.equal(fp4, want_fp4) and torch.equal(sf, want_sf)

    assert torch.equal(ids_out.view(torch.uint8), want_ids.view(torch.uint8))
    assert torch.equal(weights_out.view(torch.uint8), want_weights.view(torch.uint8))


@pytest.mark.parametrize("device", _DEVICES)
def test_stage_routes_stages_only_the_live_rows_of_the_word(device):
    """The op keeps the host reference's live rows (``live_rows.live_row_count``)."""
    top = live_rows.MAX_REQUESTS
    words = [
        live_rows.NO_ROWS,
        live_rows.ALL_ROWS,
        live_rows.encode(0, 4),
        live_rows.encode(3, 4),  # 4 requests of 3 rows: 9 of 12 rows live
        live_rows.encode(4, 4),
        (4 << live_rows.REQUEST_BITS) | 5,  # more real requests than requests: every row
        live_rows.encode(1, 5),  # 5 requests do not divide 12 rows: every row
        live_rows.encode(1, 32768),  # the sign bit of the word set
        live_rows.encode(top - 1, top),
    ]
    gen = torch.Generator().manual_seed(0)
    for n in (0, 1, 12, ROWS):
        ids = torch.randint(0, 384, (n, TOP_K), dtype=torch.int32, generator=gen).to(device)
        weights = torch.rand(n, TOP_K, generator=gen).to(device)
        for value in words:
            word = torch.tensor([value], dtype=torch.int64).to(torch.int32).to(device)
            ids_out = _garbage((ROWS, TOP_K), torch.int64, gen, device)
            weights_out = _garbage((ROWS, TOP_K), torch.float32, gen, device)
            live = live_rows.live_row_count(value, n)
            want_ids = torch.full((ROWS, TOP_K), -1, dtype=torch.int64, device=device)
            want_weights = torch.zeros(ROWS, TOP_K, device=device)
            want_ids[:live].copy_(ids[:live])
            want_weights[:live].copy_(weights[:live])

            torch.ops.trtllm.megamoe_stage_routes(ids, weights, ids_out, weights_out, word)

            assert torch.equal(ids_out, want_ids), (n, hex(value))
            assert torch.equal(weights_out.view(torch.uint8), want_weights.view(torch.uint8))


@pytest.mark.parametrize("device", _DEVICES)
def test_stage_routes_in_two_parts_writes_what_one_launch_writes(device):
    """A replica plan stages weights and tails before its route wait, live ids after it: together
    the bytes of one launch."""
    gen = torch.Generator().manual_seed(1)
    n = 12
    ids = torch.randint(0, 384, (n, TOP_K), dtype=torch.int32, generator=gen).to(device)
    weights = torch.rand(n, TOP_K, generator=gen).to(device)
    for value in (live_rows.ALL_ROWS, live_rows.encode(3, 4)):
        word = torch.tensor([value], dtype=torch.int64).to(torch.int32).to(device)
        whole_ids = _garbage((ROWS, TOP_K), torch.int64, gen, device)
        whole_weights = _garbage((ROWS, TOP_K), torch.float32, gen, device)
        torch.ops.trtllm.megamoe_stage_routes(ids, weights, whole_ids, whole_weights, word)

        ids_out = _garbage((ROWS, TOP_K), torch.int64, gen, device)
        weights_out = _garbage((ROWS, TOP_K), torch.float32, gen, device)
        before_ids = ids_out.clone()
        torch.ops.trtllm.megamoe_stage_routes(
            ids, weights, ids_out, weights_out, word, live_ids=False
        )
        live = live_rows.live_row_count(value, n)
        assert torch.equal(ids_out[:live], before_ids[:live])  # the ids wait for the routes
        assert torch.equal(ids_out[live:], whole_ids[live:])
        assert torch.equal(weights_out.view(torch.uint8), whole_weights.view(torch.uint8))
        after_rest = weights_out.clone()
        torch.ops.trtllm.megamoe_stage_routes(ids, weights, ids_out, weights_out, word, rest=False)
        assert torch.equal(ids_out, whole_ids), hex(value)
        assert torch.equal(weights_out.view(torch.uint8), after_rest.view(torch.uint8))


@pytest.mark.cpu_only
def test_stage_routes_refuses_a_word_or_weights_it_would_misread():
    ids, weights = torch.zeros(2, TOP_K, dtype=torch.int64), torch.zeros(2, TOP_K)
    ids_out, weights_out = torch.empty(ROWS, TOP_K, dtype=torch.int64), torch.empty(ROWS, TOP_K)
    for word in (torch.zeros(1, dtype=torch.int64), torch.zeros(2, dtype=torch.int32)):
        with pytest.raises(RuntimeError, match="live_row_word"):
            torch.ops.trtllm.megamoe_stage_routes(ids, weights, ids_out, weights_out, word)
    for strided in (
        torch.empty(ROWS, TOP_K + 2)[:, :TOP_K],
        torch.empty(1, TOP_K).expand(ROWS, -1),
    ):
        with pytest.raises(RuntimeError, match="contiguous"):
            torch.ops.trtllm.megamoe_stage_routes(ids, weights, ids_out, strided)


def _stage_inputs_grid(launch) -> int:
    """The grid of the one megamoe_stage_inputs kernel ``launch`` runs, from the profiler's trace."""
    import json
    import tempfile

    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        launch()
        torch.cuda.synchronize()
    with tempfile.NamedTemporaryFile(suffix=".json") as trace:
        prof.export_chrome_trace(trace.name)
        events = json.load(open(trace.name))["traceEvents"]
    grids = [
        e["args"]["grid"][0]
        for e in events
        if e.get("cat") == "kernel" and "megaMoeStageInputsKernel" in e.get("name", "")
    ]
    assert len(grids) == 1, grids
    return grids[0]


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() < (10, 0),
    reason="needs a Blackwell CUDA device",
)
@pytest.mark.parametrize("bucket", [4096, 16384, 32768])
def test_stage_inputs_one_launch_against_two_large_buckets(bucket):
    """Past one grid wave megamoe_stage_inputs still writes the bytes of the two-launch form, and its
    quantization grid does not shrink as the bucket grows."""
    hidden, top_k = 7168, 8
    gen = torch.Generator(device="cuda").manual_seed(bucket)
    x = (torch.randn(bucket, hidden, device="cuda", generator=gen) * 3).to(torch.bfloat16)
    scale = torch.tensor([448 * 6 / 7.5], device="cuda")
    ids = torch.randint(0, 384, (bucket, top_k), dtype=torch.int32, device="cuda", generator=gen)
    weights = torch.rand(bucket, top_k, device="cuda", generator=gen)

    def buffers():
        return (
            torch.empty(bucket, hidden // 2, dtype=torch.uint8, device="cuda"),
            torch.empty(bucket, hidden // 16, dtype=torch.uint8, device="cuda"),
            torch.empty(bucket, top_k, dtype=torch.int64, device="cuda"),
            torch.empty(bucket, top_k, device="cuda"),
        )

    one, two = buffers(), buffers()

    def one_launch():
        torch.ops.trtllm.megamoe_stage_inputs(
            x, scale, one[0], one[1], ids, weights, one[2], one[3]
        )

    def two_launches():
        torch.ops.trtllm.fp4_quantize.into(x, scale, two[0], two[1], False)
        torch.ops.trtllm.megamoe_stage_routes(ids, weights, two[2], two[3])

    one_launch()
    two_launches()
    for a, b in zip(one, two):
        assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))

    # The route writer takes one 256-thread block per 256 route elements, at most 1024 blocks; every
    # bucket here has more quantization items (rows x 2) than blocks fit on the device at once.
    def writer_blocks(rows: int) -> int:
        return min(-(-rows * top_k // 256), 1024)

    small = 4096
    reference = buffers()
    quantize_blocks = _stage_inputs_grid(one_launch) - writer_blocks(bucket)
    reference_blocks = _stage_inputs_grid(
        lambda: torch.ops.trtllm.megamoe_stage_inputs(
            x[:small],
            scale,
            reference[0][:small],
            reference[1][:small],
            ids[:small],
            weights[:small],
            reference[2][:small],
            reference[3][:small],
        )
    ) - writer_blocks(small)
    assert (
        quantize_blocks
        == reference_blocks
        >= torch.cuda.get_device_properties(0).multi_processor_count
    )


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() < (10, 0),
    reason="needs a Blackwell CUDA device",
)
@pytest.mark.parametrize("rows", [16, 64])
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
def test_route_quant_into_the_bucket_stages_what_the_copy_path_stages(rows, index_dtype):
    """DeepSeek-V4's fused route+quant into the bucket, under a live-row word, leaves every byte as
    the launch into ordinary tensors followed by the copy path does, padding rows included."""
    from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE

    if not IS_CUTLASS_DSL_AVAILABLE:
        pytest.skip("needs the CuTe DSL")
    from tensorrt_llm._torch.moe.kernels.blackwell.dsv4_route_quant import dsv4_route_nvfp4_quant

    bucket, hidden, experts, scaling = 256, 7168, 384, 2.5
    gen = torch.Generator().manual_seed(rows)
    logits = (torch.randn(rows, experts, generator=gen) * 4).cuda()
    bias = (torch.randn(experts, generator=gen) * 0.5).cuda()
    x = (torch.randn(rows, hidden, generator=gen) * 3).to(torch.bfloat16).cuda()
    scale = torch.tensor([448.0 * 6.0 / 20.0], device="cuda")
    shapes = dict(
        topk_idx_local=(TOP_K, index_dtype),
        topk_weights=(TOP_K, torch.float32),
        activation=(hidden // 2, torch.uint8),
        activation_sf=(hidden // 16, torch.uint8),
    )
    moe = SimpleNamespace(_wait_rebalance_routes=lambda replica_plan=None: None)
    for value in (live_rows.ALL_ROWS, live_rows.encode(3, 4), live_rows.NO_ROWS):
        word = torch.tensor([value], dtype=torch.int64).to(torch.int32).cuda()
        fused = SimpleNamespace(
            **{k: _garbage((bucket, n), t, gen, "cuda") for k, (n, t) in shapes.items()}
        )
        copied = SimpleNamespace(**{k: v.clone() for k, v in vars(fused).items()})
        args = (logits, bias, x, scale, TOP_K, scaling, torch.float32)
        staged_ids, *_ = dsv4_route_nvfp4_quant(
            *args,
            staged=tuple(getattr(fused, name) for name in shapes),  # ids, weights, x, scales
            live_row_word=word,
        )
        ids, weights, x_fp4, x_sf, _ = dsv4_route_nvfp4_quant(*args)
        assert torch.equal(staged_ids, ids), hex(value)
        MegaMoECuteDsl._stage_inputs(
            moe,
            bufs=copied,
            x=x_fp4,
            x_sf=x_sf,
            topk_idx=ids,
            topk_weights=weights,
            num_tokens=rows,
            top_k=TOP_K,
            stage_activation=True,
            live_row_word=word,
        )
        for name, want in vars(copied).items():
            got = getattr(fused, name).view(torch.uint8)
            assert torch.equal(got, want.view(torch.uint8)), (name, hex(value))

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The target's Cake SM120 sparse-MLA decode (``native_ops.cake_sparse_mla_dsv41_mixed_decode``).

The op and its planner are adapted from FlashInfer's Cake DSv4.1 mixed-cache decode plus the run's
fp32-partials / PDL-trigger edits. The plan must be FlashInfer's for every token count; the output
and LSE must be bit-identical to FlashInfer's build of the same bodies (when the installed FlashInfer
carries the fp32-partials edits) and close to a PyTorch reference of the sink attention.
"""

import math

import pytest
import torch

from tensorrt_llm._torch._experimental.modeling_v2.models.deepseek_v4.v41_flash_1017__sm_120__tp4_moetp2ep2.attention import (  # noqa: E501
    cake_decode_plan as cdp,
)

_SWA_WIDTH = 128  # sliding_window
_MAIN_WIDTH = 512  # index_topk
_COUNTS = (1, 2, 3, 4, 8, 16, 32, 64)


def _flashinfer_cake():
    try:
        from flashinfer.mla._sparse_mla_sm120 import cake_dsv41_mixed
    except Exception:  # noqa: BLE001 - no FlashInfer, or one without the Cake DSv4.1 route
        return None
    return cake_dsv41_mixed


def test_plan_splits_matches_flashinfer():
    fi = _flashinfer_cake()
    if fi is None:
        pytest.skip("FlashInfer's Cake DSv4.1 mixed-cache route is not installed")
    geometry = fi.CakeDsv41MixedGeometry(
        heads_per_block=16,
        candidates_per_chunk=64,
        extra_candidates_per_chunk=64,
        max_chunks_per_block=16,
        head_counts=(8, 16, 32, 48, 64, 80, 96, 112, 128),
        two_tile_head_counts=(32, 48, 64, 80, 96, 112, 128),
        precisions=("bf16",),
        kernel_commit=None,
    )
    for num_sms in (188, 170, 84):
        for widths in ((_SWA_WIDTH, 0), (_SWA_WIDTH, _MAIN_WIDTH), (64, 1024), (384, 256)):
            for count in range(1, 513):
                expected = fi.cake_sparse_mla_sm120_dsv41_mixed_plan_splits(
                    num_tokens=count,
                    num_heads=16,
                    topk=widths[0],
                    extra_topk=widths[1],
                    num_sms=num_sms,
                    head_tiles=1,
                    geometry=geometry,
                )
                assert cdp.plan_splits(count, *widths, num_sms) == expected, (
                    num_sms,
                    widths,
                    count,
                )


_needs_sm120 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="the Cake decode bodies are built for SM120",
)


@_needs_sm120
def test_plan_matches_flashinfer_resolve_plan():
    fi = _flashinfer_cake()
    if fi is None:
        pytest.skip("FlashInfer's Cake DSv4.1 mixed-cache route is not installed")
    device = torch.device("cuda")
    num_sms = cdp.num_sms(device.index or 0)
    for main_width in (0, _MAIN_WIDTH):
        for count in range(1, 257):
            plan = cdp.plan(count, _SWA_WIDTH, main_width, num_sms)
            expected = fi._resolve_plan(
                num_tokens=count,
                num_heads=16,
                topk=_SWA_WIDTH,
                extra_topk=main_width,
                dual=main_width > 0,
                ragged=False,
                device=device,
                num_splits=None,
                max_splits=16,
                variant=plan.variant,
                page_size=1,
                extra_page_size=1 if main_width else 0,
            )
            assert (plan.variant, plan.num_splits, plan.chunks_per_block) == (
                expected.variant,
                expected.num_splits,
                expected.chunks_per_block,
            ), (main_width, count)
            assert not expected.hb_major


_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _pools(rows_swa, rows_main, g):
    swa = torch.empty((rows_swa, 528), dtype=torch.uint8, device="cuda")
    swa[:, :512] = (
        torch.randn((rows_swa, 512), generator=g, device="cuda")
        .to(torch.float8_e4m3fn)
        .view(torch.uint8)
    )
    swa[:, 512:] = torch.randint(
        124, 131, (rows_swa, 16), generator=g, device="cuda", dtype=torch.uint8
    )
    main = torch.empty((rows_main, 288), dtype=torch.uint8, device="cuda")
    main[:, :256] = torch.randint(
        0, 256, (rows_main, 256), generator=g, device="cuda", dtype=torch.uint8
    )
    scales = torch.empty((rows_main, 32), device="cuda").uniform_(0.125, 0.5, generator=g)
    main[:, 256:] = scales.to(torch.float8_e4m3fn).view(torch.uint8)
    return swa, main


def _dequant_swa(pool):
    data = pool[:, :512].view(torch.float8_e4m3fn).float()
    scale = torch.exp2(pool[:, 512:].float() - 127.0).repeat_interleave(32, dim=1)
    return data * scale


def _dequant_main(pool):
    table = torch.tensor(_E2M1, device=pool.device)
    packed = pool[:, :256].long()
    nibbles = torch.stack((packed & 0xF, packed >> 4), dim=-1).flatten(
        1
    )  # low nibble = even channel
    values = table[nibbles & 0x7] * torch.where((nibbles & 0x8) != 0, -1.0, 1.0)
    scale = pool[:, 256:].view(torch.float8_e4m3fn).float().repeat_interleave(16, dim=1)
    return values * scale


def _indices(count, width, rows, g):
    index = torch.randint(0, rows, (count, width), generator=g, device="cuda", dtype=torch.int32)
    masked = torch.rand((count, width), generator=g, device="cuda") < 0.2
    masked[:, 0] = False  # every row keeps a candidate
    return torch.where(masked, torch.full_like(index, -1), index)


def _reference(q, kv_rows, index, sink, scale):
    """Sink attention over the selected rows: out = softmax([qK^T * scale, sink])[:-1] V, V = K."""
    keys = kv_rows[index.clamp(min=0).long()]  # [T, W, 512]
    logits = torch.einsum("thd,twd->thw", q.float(), keys) * scale
    logits = logits.masked_fill((index < 0)[:, None, :], float("-inf"))
    sinks = sink[None, :, None].expand(q.shape[0], -1, 1)
    probs = torch.softmax(torch.cat((logits, sinks), dim=-1), dim=-1)[..., :-1]
    out = torch.einsum("thw,twd->thd", probs, keys)
    lse = torch.logsumexp(torch.cat((logits, sinks), dim=-1), dim=-1) / math.log(2.0)
    return out, lse


@_needs_sm120
@pytest.mark.parametrize("dual", [False, True], ids=["swa", "dual"])
@pytest.mark.parametrize("count", _COUNTS)
def test_cake_decode_matches_flashinfer_and_reference(count, dual):
    try:
        from tensorrt_llm._torch._experimental.modeling_v2.models.deepseek_v4.v41_flash_1017__sm_120__tp4_moetp2ep2.native import (  # noqa: E501
            native_ops,
        )
    except Exception as error:  # noqa: BLE001 - NoTarget: this build did not compile the target
        pytest.skip(f"the target's native library is not available: {error}")
    assert hasattr(native_ops, "cake_sparse_mla_dsv41_mixed_decode")
    g = torch.Generator(device="cuda").manual_seed(1000 * count + dual)
    swa_pool, main_pool = _pools(4096, 2048, g)
    q = torch.randn((count, 16, 512), generator=g, device="cuda").to(torch.bfloat16)
    sink = torch.randn(16, generator=g, device="cuda")
    scale = 1.0 / math.sqrt(512)
    swa_index = _indices(count, _SWA_WIDTH, swa_pool.shape[0], g)
    main_index = _indices(count, _MAIN_WIDTH, main_pool.shape[0], g) if dual else None
    main_width = _MAIN_WIDTH if dual else 0
    plan = cdp.plan(count, _SWA_WIDTH, main_width, cdp.num_sms(q.device.index))
    splits = cdp.num_chunks(_SWA_WIDTH, main_width)

    def run(launch):
        out = torch.empty_like(q)
        lse = torch.empty((count, 16), dtype=torch.float32, device="cuda")
        mid_out = torch.empty((count, 16, splits, 512), dtype=torch.float32, device="cuda")
        mid_lse = torch.empty((count, 16, splits), dtype=torch.float32, device="cuda")
        launch(out, lse, mid_out, mid_lse)
        torch.cuda.synchronize()
        return out, lse

    out, lse = run(
        lambda o, ls, mo, ml: cdp.launch(
            q,
            swa_pool,
            swa_index,
            main_pool if dual else None,
            main_index,
            sink,
            o,
            ls,
            mo,
            ml,
            plan,
            scale,
            merge_trigger_first=True,
            body_trigger_entry=count <= 4,
        )
    )

    # Bit-identical to FlashInfer's build of the same bodies (fp32 partials, same variant and plan).
    fi = _flashinfer_cake()

    def run_fi(o, ls, mo, ml):
        info = fi.cake_sparse_mla_sm120_dsv41_mixed_decode(
            q,
            swa_pool,
            swa_index,
            o,
            ls,
            scale,
            attn_sink=sink,
            extra_kv_cache=main_pool if dual else None,
            extra_indices=main_index,
            mid_out=mo,
            mid_lse=ml,
            variant=plan.variant,
        )
        assert (info["num_splits"], info["chunks_per_block"]) == (
            plan.num_splits,
            plan.chunks_per_block,
        )

    fi_checked = False
    if fi is not None:
        try:
            fi_out, fi_lse = run(run_fi)
            fi_checked = True
        except ValueError as error:  # stock v0.7.2: no fp32 split partials
            if "mid_out" not in str(error):
                raise
    if fi_checked:
        assert torch.equal(out, fi_out), (out.float() - fi_out.float()).abs().max().item()
        assert torch.equal(lse, fi_lse), (lse - fi_lse).abs().max().item()

    # Close to the sink attention over the dequantized rows (BF16 P, approximate exp2 / log2).
    rows = _dequant_swa(swa_pool)
    index = swa_index
    if dual:
        rows = torch.cat((rows, _dequant_main(main_pool)))
        index = torch.cat(
            (swa_index, torch.where(main_index >= 0, main_index + swa_pool.shape[0], -1)), dim=1
        )
    ref_out, ref_lse = _reference(q, rows, index, sink, scale)
    # The kernel rounds P to BF16 and uses ex2/lg2.approx, so compare by relative norm, not per element.
    rel = ((out.float() - ref_out).norm() / ref_out.norm()).item()
    assert rel < 1e-2, rel
    torch.testing.assert_close(lse, ref_lse, atol=2e-2, rtol=1e-3)


def test_scratch_cache_bounds_eager_shapes_and_keeps_captured(monkeypatch):
    """Eager decode shapes change every mixed step: the scratch cache keeps at most _MAX_EAGER_SHAPES of
    them (LRU), never evicts a shape a CUDA graph captured, returns the same buffers on a repeat, and is
    one cache for every layer's CakeDecode."""
    from types import SimpleNamespace

    from tensorrt_llm._torch.attention.backends.sparse.csa2 import cake_decode as cd

    fake = SimpleNamespace(plan=lambda *a: ("plan", a), num_sms=lambda index: 188, num_chunks=lambda s, m: 2)
    monkeypatch.setattr(cd, "_plan_module", lambda: fake)
    capturing = [False]
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing[0])
    monkeypatch.setattr(cd.CakeDecode, "_SHARED_BUFFERS", {})
    monkeypatch.setattr(cd.CakeDecode, "_SHARED_CAPTURED", set())
    dec, other_layer = cd.CakeDecode(), cd.CakeDecode()
    cpu = torch.device("cpu")
    graph_shape = (8, 16, _SWA_WIDTH, _MAIN_WIDTH)
    first = dec._scratch(*graph_shape, cpu)
    capturing[0] = True
    assert dec._scratch(*graph_shape, cpu) is first          # capture reuses the warmed buffers and pins them
    capturing[0] = False
    for width in range(1, 41):                               # 40 eager shapes (growing compressed width)
        dec._scratch(9, 16, _SWA_WIDTH, width, cpu)
    eager = [k for k in dec._buffers if k not in dec._captured]
    assert len(eager) == cd.CakeDecode._MAX_EAGER_SHAPES
    assert eager[-1] == (9, 16, _SWA_WIDTH, 40, cpu)         # most recent kept, oldest evicted
    assert dec._scratch(*graph_shape, cpu) is first          # the captured shape survived the eager churn
    again = dec._scratch(9, 16, _SWA_WIDTH, 40, cpu)
    assert again is dec._scratch(9, 16, _SWA_WIDTH, 40, cpu)
    assert other_layer._scratch(9, 16, _SWA_WIDTH, 40, cpu) is again      # every layer shares one set
    assert other_layer._scratch(*graph_shape, cpu) is first

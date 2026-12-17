# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU tests for the glm5_next fp8 tp4 MLA decode entries mla_prologue, kpool_select and
latent_values."""

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.glm5_next.glm_5_3_flash_fp8__sm_10x__tp4.ops.attention.kpool_select import (  # noqa: E501
    kpool_select,
)
from tensorrt_llm._torch.modeling_v2.models.glm5_next.glm_5_3_flash_fp8__sm_10x__tp4.ops.attention.kpool_update import (
    kpool_update,
)
from tensorrt_llm._torch.modeling_v2.models.glm5_next.glm_5_3_flash_fp8__sm_10x__tp4.ops.attention.latent_values import (  # noqa: E501
    latent_values,
)
from tensorrt_llm._torch.modeling_v2.models.glm5_next.glm_5_3_flash_fp8__sm_10x__tp4.ops.attention.mla_prologue import (  # noqa: E501
    mla_prologue,
)
from tensorrt_llm._utils import get_sm_version

__extra_import_path__ = ["../../../.."]
from _validating import certifying  # noqa: E402,F401

pytestmark = pytest.mark.skipif(
    get_sm_version() not in (100, 103),
    reason="the glm5_next fp8 tp4 entries are certified on sm_100 and sm_103",
)

_TPB, _SLOTS = 32, 512


def _prologue_args(spec: dict, seed: int) -> list:
    """``n`` requests of ``t`` consecutive rows each, at positions past the first two pages, with
    the int64 GLM block tables the target passes."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    n, t = spec["n"], spec["t"]

    def rnd(*shape, scale=1.0):
        return torch.randn(*shape, generator=g, device="cuda") * scale

    qkv = rnd(n * t, 2048).to(torch.bfloat16)
    idx = rnd(n * t, 288).to(torch.bfloat16)
    weights = [(rnd(d) * 0.2 + 1.0).to(torch.bfloat16) for d in (1536, 512, 128)]
    bias = rnd(128, scale=0.1).to(torch.bfloat16)
    positions = torch.randint(64, 600, (n, 1), generator=g, device="cuda") + torch.arange(
        t, device="cuda"
    )
    tables = torch.randperm(_SLOTS, generator=g, device="cuda")[: n * 20].view(n, 20)
    latent_pool = torch.zeros(_SLOTS, _TPB, 512, device="cuda", dtype=torch.float8_e4m3fn)
    index_pool = torch.zeros(_SLOTS, _TPB, 288, device="cuda", dtype=torch.bfloat16)
    scale = torch.tensor(0.7, device="cuda")
    return [
        qkv,
        idx,
        *weights,
        bias,
        1e-5,
        1e-6,
        positions,
        tables,
        latent_pool,
        index_pool,
        _TPB,
        scale,
    ]


@pytest.mark.parametrize("cell", mla_prologue.CELLS, ids=[c.why[:44] for c in mla_prologue.CELLS])
def test_prologue_matches_reference(cell, certifying):  # noqa: F811
    """The rows, the latent cache and the indexer cache equal the reference's (same FP32 math)."""
    certifying(mla_prologue)
    args = _prologue_args(cell.spec, zlib.crc32(cell.why.encode()) % 2**31)
    if cell.spec.get("refresh"):
        # Start each window at a different point in a pool spanning old and new keys.
        n, t = cell.spec["n"], cell.spec["t"]
        args[8] = 93 + torch.arange(n, device="cuda")[:, None] % 4 + torch.arange(t, device="cuda")
        gen = torch.Generator(device="cuda").manual_seed(157)
        args[11] = torch.randn(
            (_SLOTS, _TPB, 384), device="cuda", dtype=torch.bfloat16, generator=gen
        )
        ape = torch.randn((4, 128), device="cuda", dtype=torch.bfloat16, generator=gen)
        separate = list(args)
        separate[10], separate[11] = args[10].clone(), args[11].clone()
        qr = mla_prologue(*separate)
        kpool_update(separate[11], args[9], args[8], ape, _TPB, head_dim=128, kpool=4)
        args.append(ape)
    mla_prologue.is_valid(*args)
    ref_args = list(args)
    ref_args[10], ref_args[11] = args[10].clone(), args[11].clone()
    out = mla_prologue(*args)
    ref = mla_prologue.reference(*ref_args)
    if cell.spec.get("refresh"):
        assert torch.equal(qr, out)
        assert torch.equal(separate[10].view(torch.uint8), args[10].view(torch.uint8))
        assert torch.equal(separate[11], args[11])
    torch.testing.assert_close(
        out.float(), ref.float(), rtol=0.0, atol=2**-7 * ref.abs().max().item()
    )
    assert torch.equal(args[10].view(torch.uint8) != 0, ref_args[10].view(torch.uint8) != 0)
    diff = (args[10].float() - ref_args[10].float()).abs()
    assert diff.max().item() <= 0.125 * ref_args[10].float().abs().max().item()
    torch.testing.assert_close(args[11].float(), ref_args[11].float(), rtol=0.0, atol=2**-6)


@pytest.mark.parametrize("cell", latent_values.CELLS, ids=[c.why[:44] for c in latent_values.CELLS])
def test_latent_values_matches_reference(cell, certifying):  # noqa: F811
    """FP32 accumulation of BF16 products, one BF16 rounding; rows without a key are zero, NaN
    latents included."""
    certifying(latent_values)
    g = torch.Generator(device="cuda").manual_seed(zlib.crc32(cell.why.encode()) % 2**31)
    rows, heads, lat, v = (cell.spec[k] for k in ("r", "h", "l", "v"))
    latent = torch.randn(rows, heads, lat, generator=g, device="cuda").to(torch.bfloat16)
    w_v_t = (torch.randn(heads, lat, v, generator=g, device="cuda") * 0.05).to(torch.bfloat16)
    keep = torch.ones(rows, dtype=torch.bool, device="cuda")
    keep[-1] = False
    latent[-1] = float("nan")
    latent_values.is_valid(latent, w_v_t, keep)
    out = latent_values(latent, w_v_t, keep)
    ref = latent_values.reference(latent, w_v_t, keep)
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out.float(), ref.float(), rtol=2**-7, atol=1e-3)


@pytest.mark.parametrize("cell", kpool_select.CELLS, ids=[c.why[:44] for c in kpool_select.CELLS])
def test_kpool_select_matches_reference(cell, certifying):  # noqa: F811
    """Packed rows, lengths and the nonempty mask equal top-k + expand + compaction of the pools
    sorted by index; the last row sees no key."""
    certifying(kpool_select)
    spec = cell.spec
    g = torch.Generator(device="cuda").manual_seed(zlib.crc32(cell.why.encode()) % 2**31)
    rows, tpb, kpool = spec["rows"], 32, 4
    blocks = spec["pools"] * kpool // tpb
    tables = torch.randperm(2 * blocks, generator=g, device="cuda")[:blocks].repeat(rows, 1)
    kv_lens = spec["kv"] - torch.arange(rows, device="cuda").flip(0) % 4
    kv_lens[-1] = 0
    scores = torch.randn(rows, spec["pools"], generator=g, device="cuda")
    args = (scores, kv_lens, tables, tpb)
    kwargs = dict(select_k=512, kpool=kpool, base_row=3, rows_per_slot=384, out_width=2051)
    if spec.get("context"):
        # Two different tables, reused in non-monotone order. Padded columns
        # carry scores that would win if the kernel read beyond the visible prefix.
        tables = torch.randperm(2 * blocks, generator=g, device="cuda").view(2, blocks)
        request_ids = torch.arange(rows, device="cuda", dtype=torch.int32) % 2
        scores = torch.nn.functional.pad(scores.round(), (0, 16), value=float("inf"))[
            :, : spec["pools"]
        ]
        scores.masked_fill_(
            torch.arange(spec["pools"], device="cuda")[None, :] >= kv_lens[:, None] // kpool,
            float("inf"),
        )
        args = (scores, kv_lens, tables, tpb)
        kwargs["request_ids"] = request_ids
    kpool_select.is_valid(*args, **kwargs)
    out = kpool_select(*args, **kwargs)
    ref = kpool_select.reference(*args, **kwargs)
    for got, want in zip(out, ref):
        assert torch.equal(got, want)


def test_prefill_graph_uses_live_attention_rows():
    """Two different attention layouts replay one bucket without writing cache padding."""
    from types import SimpleNamespace

    from tensorrt_llm._torch.modeling_v2.catalog.graph.eager_on_graph import eager_on_graph
    from tensorrt_llm._torch.modeling_v2.models.glm5_next.glm_5_3_flash_fp8__sm_10x__tp4.modeling import (
        PrefillTarget,
    )
    from tensorrt_llm._torch.pyexecutor.breakable_cuda_graph import (
        BreakableCUDAGraph,
        BreakableCUDAGraphCapture,
    )

    def partial(x, step, metadata):
        assert metadata is step.metadata
        assert x.shape[0] == metadata.length
        metadata.cache[: metadata.length].copy_(x + metadata.offset)
        return metadata.cache[: metadata.length]

    def schedule(n, verify, offset):
        return SimpleNamespace(
            num_ctx_tokens=n - verify,
            num_generation_tokens=verify,
            metadata=SimpleNamespace(
                length=n, offset=offset, cache=torch.full((16, 4), -1.0, device="cuda")
            ),
        )

    attention = SimpleNamespace(partial=partial)
    core = SimpleNamespace(
        layers=[SimpleNamespace(is_kda=True, attention=attention)],
        comm=SimpleNamespace(tp_size=4),
        _graph_step=None,
    )
    target = PrefillTarget(core)
    with torch.cuda.stream(torch.cuda.Stream()):
        core._graph_step = schedule(16, 0, 0)
        x = torch.arange(64, dtype=torch.float32, device="cuda").view(16, 4)

        def forward():
            out = torch.empty_like(x)
            eager_on_graph(x + 1, out, 0, inner=target._live_attention)
            return out * 2

        forward()
        graph = BreakableCUDAGraph()
        with BreakableCUDAGraphCapture(
            graph, pool=torch.cuda.graph_pool_handle(), stream=torch.cuda.current_stream()
        ):
            result = forward()
        for n, verify, offset in ((7, 4, 2), (16, 0, 7), (1, 0, 3)):
            core._graph_step = schedule(n, verify, offset)
            x.add_(1)
            graph.replay()
            torch.testing.assert_close(result[:n], (x[:n] + 1 + offset) * 2, atol=0, rtol=0)
            assert not result[n:].count_nonzero()
            assert torch.all(core._graph_step.metadata.cache[n:] == -1)
        graph.reset()


def test_mixed_row_graph_replays_new_slots_and_lengths():
    """Replace the capture's one prompt by two continuations and two verify windows."""
    from types import SimpleNamespace

    from tensorrt_llm._torch.modeling_v2.models.glm5_next.glm_5_3_flash_fp8__sm_10x__tp4.schedule import (
        MixedRows,
        StepSchedule,
    )

    def step(offsets: list[int], lengths: list[int], width: int, block: int):
        tables = torch.arange(block, block + 8, device="cuda").view(4, 2)
        hybrid = SimpleNamespace(
            glm_block_tables=tables,
            query_start_loc=torch.tensor(offsets, device="cuda", dtype=torch.int32),
        )
        return StepSchedule(
            num_contexts=len(offsets) - 1,
            num_ctx_tokens=offsets[-1],
            num_generations=len(lengths) + 1 - len(offsets),
            gen_tokens_per_request=width,
            ctx_cu_seqlens=offsets,
            cached_lens=[],
            kv_lens=torch.tensor(lengths, device="cuda", dtype=torch.int32),
            block_tables=tables[: len(lengths)],
            metadata=SimpleNamespace(mamba_metadata=hybrid),
        )

    with torch.cuda.stream(torch.cuda.Stream()):
        first = step([0, 16], [16], 1, 0)
        plan = MixedRows(first, 16)
        plan.prepare(first, 16, 4)
        plan.partition(16, 0, 16)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            view = plan.partition(16, 0, 16)
        for width in (4, 5):
            batch = step([0, 2, 5], [32, 7, 34, 18], width, 10)
            plan.prepare(batch, 16, 4)
            graph.replay()
            positions = [30, 31, 4, 5, 6, *range(34 - width, 34), *range(18 - width, 18)]
            padding = [-1] * (16 - len(positions))
            expected = positions + padding
            ids = [0, 0, 1, 1, 1] + [2] * width + [3] * width + [0] * len(padding)
            assert view.visible.tolist() == [p + 1 for p in expected]
            assert view.rows.request_ids.tolist() == ids
            assert view.rows.final_positions.tolist() == [p if p % 4 == 3 else -1 for p in expected]
            assert view.local_tables[:, 0].tolist() == [10 + 2 * b for b in ids]


def test_bf16_prologue_writes_unscaled_latents() -> None:
    args = _prologue_args(dict(n=2, t=4), seed=19)
    args[3].fill_(1024)
    args[10] = args[10].to(torch.bfloat16)
    ref = list(args)
    ref[10], ref[11] = args[10].clone(), args[11].clone()
    mla_prologue.reference(*ref)
    mla_prologue.is_valid(*args)
    mla_prologue(*args)
    assert args[10].abs().max() > 448
    torch.testing.assert_close(args[10], ref[10], rtol=2**-7, atol=0)

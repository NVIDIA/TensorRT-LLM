# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Per-request split-KV plan of the CuTe DSL MLA decode: policy, kernel vs mirror, kernel output."""

import math
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE
from tensorrt_llm._utils import get_sm_version

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or not IS_CUTLASS_DSL_AVAILABLE
    or get_sm_version() not in (100, 103, 107),
    reason="CuTe DSL MLA decode runs on SM100/SM103/SM107 only (see CuteDslMlaFmha)",
)

# One SM107 wave: 212 SMs, one 2-CTA cluster per SM pair -> 106 clusters.
WAVE = 106


def _plan_mod():
    import tensorrt_llm._torch.attention.backends.fmha.cute_dsl_mla as mod

    return mod


@pytest.mark.parametrize(
    "kv_lens,rows,expected",
    [
        # helix16 bs8 MTP7 (8 rows per request): 64 clusters fill the wave at one task each.
        ([14208] * 8, 8, [1] * 8),
        # helix16 bs4: 32 rows -> three pieces per request (96 clusters, one wave).
        ([14208] * 4, 8, [3] * 4),
        # helix16 bs2: six pieces of 19 tiles.
        ([14208] * 2, 8, [6] * 2),
        # helix16 bs16: already over one wave, a second piece would cost a third wave.
        ([14208] * 16, 8, [1] * 16),
        # One long request alone (H128, single token): the whole grid.
        ([65536], 1, [64]),
        # 64K x 8 (64 rows): three pieces fill two waves better than one 512-tile pass.
        ([65536] * 8, 8, [3] * 8),
        # Short requests never get pieces below the minimum tile count.
        ([512] * 4, 8, [1] * 4),
        # DEP skew: the 256K request takes eight 256-tile pieces, the 32K ones stay whole.
        ([32768] * 15 + [262144], 8, [1] * 15 + [8]),
    ],
)
def test_plan_mla_split_kv_policy(kv_lens: list[int], rows: int, expected: list[int]) -> None:
    plan = _plan_mod().plan_mla_split_kv(kv_lens, rows_per_request=rows, wave_clusters=WAVE)
    assert plan == expected


@pytest.mark.parametrize("max_split", [32, 64])
def test_plan_kernel_matches_host_mirror(max_split: int) -> None:
    mod = _plan_mod()
    generator = torch.Generator().manual_seed(3)
    for rows in (1, 4, 8):
        for batch in (1, 3, 8, 16, 37, 128):
            kv = torch.randint(1, 300_000, (batch,), generator=generator)
            kv[0] = 262144  # a long one
            kv_lens = kv.tolist()
            expected = mod.plan_mla_split_kv(
                kv_lens, rows_per_request=rows, wave_clusters=WAVE, max_split=max_split
            )
            cache_seqs = torch.tensor(kv_lens, dtype=torch.int32, device="cuda")
            plan = torch.full((batch + 3,), -5, dtype=torch.int32, device="cuda")
            mod.launch_mla_split_kv_plan(
                cache_seqs,
                plan,
                num_requests=batch,
                rows_per_request=rows,
                wave_clusters=WAVE,
                max_split=max_split,
            )
            torch.cuda.synchronize()
            assert plan[:batch].tolist() == expected, (rows, batch, kv_lens[:4])
            assert (plan[batch:] == -5).all()


def test_split_kv_plan_is_launched_once_per_step(monkeypatch) -> None:
    mod = _plan_mod()
    from tensorrt_llm._torch.custom_ops.cute_dsl_custom_ops import CuteDSLNVMlaDecodeBlackwellRunner

    monkeypatch.setattr(
        CuteDSLNVMlaDecodeBlackwellRunner, "_get_max_active_blocks", classmethod(lambda cls: 212)
    )
    launches = []
    monkeypatch.setattr(
        mod, "launch_mla_split_kv_plan", lambda *args, **kwargs: launches.append(kwargs)
    )
    meta = SimpleNamespace(max_num_requests=16, _cute_dsl_mla_split_plan_key=None)
    cache_seqs = torch.full((8,), 14208, dtype=torch.int32, device="cuda")
    plan_step = mod.CuteDslMlaFmha._split_kv_plan
    fp8 = torch.float8_e4m3fn
    first = plan_step(meta, cache_seqs, 8, 8, 96, kernel_dtype=fp8)
    assert first.numel() == 8 and meta._cute_dsl_mla_split_plan.numel() == 16
    # 8 tokens x 96 heads pack into six 128-row query tiles per request.
    assert launches == [dict(num_requests=8, rows_per_request=6, wave_clusters=106, max_split=32)]
    # The other layers of the step reuse the plan.
    second = plan_step(meta, cache_seqs, 8, 8, 96, kernel_dtype=fp8)
    assert second.data_ptr() == first.data_ptr() and len(launches) == 1
    # A new step (metadata invalidation) plans again.
    meta._cute_dsl_mla_split_plan_key = None
    plan_step(meta, cache_seqs, 8, 8, 96, kernel_dtype=fp8)
    assert len(launches) == 2
    # A dtype change that changes the cap invalidates the cached plan.
    lone_request = cache_seqs[:1]
    plan_step(meta, lone_request, 1, 1, 128, kernel_dtype=fp8)
    plan_step(meta, lone_request, 1, 1, 128, kernel_dtype=torch.bfloat16)
    plan_step(meta, lone_request, 1, 1, 128, kernel_dtype=torch.float16)
    plan_step(meta, lone_request, 1, 2, 128, kernel_dtype=fp8)
    assert [(args["rows_per_request"], args["max_split"]) for args in launches[2:]] == [
        (1, 64),
        (1, 32),
        (2, 32),
    ]
    # Beyond the plan's request capacity: uniform split.
    assert plan_step(meta, cache_seqs, 2000, 8, 96, kernel_dtype=fp8) is None


@pytest.mark.parametrize("input_dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "max_batch_size, requested_split",
    [(1, 32), (4, 64)],
    ids=["legacy-workspace", "oversized-tactic"],
)
def test_half_mla_workspace_and_explicit_split_cap(
    monkeypatch, input_dtype: torch.dtype, max_batch_size: int, requested_split: int
) -> None:
    import cutlass

    from tensorrt_llm._torch.custom_ops.cute_dsl_custom_ops import CuteDSLNVMlaDecodeBlackwellRunner

    runner_cls = CuteDSLNVMlaDecodeBlackwellRunner
    monkeypatch.setattr(runner_cls, "_get_max_active_blocks", classmethod(lambda cls: 296))
    monkeypatch.setattr(runner_cls, "kernel_cache", {})
    device = torch.device("cuda")
    num_heads, latent_dim, rope_dim, page_size, num_pages = 128, 512, 64, 64, 128
    kernel_dtype = cutlass.Float16 if input_dtype == torch.float16 else cutlass.BFloat16
    runner = runner_cls(kernel_dtype, num_heads, 1, page_size, max_batch_size)
    query = torch.zeros(1, 1, num_heads, latent_dim + rope_dim, dtype=input_dtype, device=device)
    cache = torch.ones(
        num_pages, page_size, latent_dim + rope_dim, dtype=input_dtype, device=device
    )
    # One LSE value plus 32 split partials (LSE and latent vector) per reserved query row.
    legacy_bytes = max_batch_size * num_heads * 4 * (1 + 32 * (latent_dim + 1))
    workspace = torch.empty(legacy_bytes, dtype=torch.uint8, device=device)
    output = torch.empty(1, 1, num_heads, latent_dim, dtype=input_dtype, device=device)
    inputs = [
        query[..., :latent_dim].permute(2, 3, 1, 0),
        query[..., latent_dim:].permute(2, 3, 1, 0),
        cache[..., :latent_dim].permute(1, 2, 0),
        cache[..., latent_dim:].permute(1, 2, 0),
        torch.arange(num_pages, dtype=torch.int32, device=device).view(-1, 1),
        torch.tensor([num_pages * page_size], dtype=torch.int32, device=device),
        output.permute(2, 3, 1, 0),
        workspace,
        None,
    ]
    runner.build(inputs, tactic=((128, 128), (128, 256), 32, False))
    ((key, kernel),) = runner_cls.kernel_cache.items()
    launches = []

    def launch_checked(*runtime_args):
        # With softmax stats disabled, the split count follows the workspace at index 7.
        split = runtime_args[8]
        assert split == 32
        launches.append(split)
        return kernel(*runtime_args)

    runner_cls.kernel_cache[key] = launch_checked
    runner.forward(inputs, tactic=((128, 128), (128, 256), requested_split, False))
    torch.testing.assert_close(output, torch.ones_like(output), rtol=0, atol=0)
    assert launches == [32]

    backend_cls = _plan_mod().CuteDslMlaFmha
    backend = backend_cls.__new__(backend_cls)
    assert (
        backend._required_workspace_size(num_heads, 1, latent_dim, max_batch_size, input_dtype)
        == legacy_bytes
    )


@pytest.mark.parametrize("input_dtype", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize("empty_request", [False, True])
def test_runner_variable_split_matches_uniform_split(
    input_dtype: torch.dtype, empty_request: bool
) -> None:
    """Per-request splits under a 16-slot grid reproduce the uniform-split output and Helix stats.

    Covers requests planned onto one split (stored directly by the split
    kernel), onto several, onto more splits than KV tiles, and a request
    without local KV (the reduction's canonical empty result).
    """
    import cutlass

    from tensorrt_llm._torch.custom_ops.cute_dsl_custom_ops import CuteDSLNVMlaDecodeBlackwellRunner

    torch.manual_seed(5)
    device = torch.device("cuda")
    batch_size, seq_len_q, num_heads = 4, 2, 96
    latent_dim, rope_dim, page_size = 512, 64, 64
    kv_lens = [4096, 0 if empty_request else 300, 9000, 1500]
    blocks_per_sequence = math.ceil(max(kv_lens) / page_size)
    num_pages = batch_size * blocks_per_sequence
    softmax_scale = 1.0 / math.sqrt(latent_dim + rope_dim)
    q_storage = (
        torch.randn(batch_size, seq_len_q, num_heads, latent_dim + rope_dim, device=device) * 0.1
    ).to(input_dtype)
    cache_storage = (
        torch.randn(num_pages, page_size, latent_dim + rope_dim, device=device) * 0.1
    ).to(input_dtype)
    q_latent = q_storage[..., :latent_dim].permute(2, 3, 1, 0)
    q_rope = q_storage[..., latent_dim:].permute(2, 3, 1, 0)
    c_latent = cache_storage[..., :latent_dim].permute(1, 2, 0)
    c_rope = cache_storage[..., latent_dim:].permute(1, 2, 0)
    page_table = (
        torch.arange(num_pages, dtype=torch.int32, device=device)
        .view(batch_size, blocks_per_sequence)
        .transpose(0, 1)
    )
    cache_seqs = torch.tensor(kv_lens, dtype=torch.int32, device=device)
    kv_bounds = torch.tensor(
        [max(k - (seq_len_q - 1 - q), 0) for k in kv_lens for q in range(seq_len_q)],
        dtype=torch.int32,
        device=device,
    )
    cutlass_dtype = cutlass.Float8E4M3FN if input_dtype == torch.float8_e4m3fn else cutlass.BFloat16
    runner = CuteDSLNVMlaDecodeBlackwellRunner(
        in_dtype=cutlass_dtype,
        num_heads=num_heads,
        seq_len_q=seq_len_q,
        page_size=page_size,
        max_batch_size=batch_size,
        emit_softmax_stats=True,
    )
    workspace = torch.empty(
        runner.get_max_padded_workspace_size(
            num_heads, seq_len_q, latent_dim, batch_size, cutlass.Float32
        ),
        device=device,
        dtype=torch.uint8,
    )

    def run(block_split_kvs, split_kv):
        output_storage = torch.zeros(
            batch_size, seq_len_q, num_heads, latent_dim, device=device, dtype=torch.bfloat16
        )
        stats = torch.zeros(batch_size * seq_len_q, num_heads, 2, device=device)
        inputs = [
            q_latent,
            q_rope,
            c_latent,
            c_rope,
            page_table,
            cache_seqs,
            output_storage.permute(2, 3, 1, 0),
            workspace,
            stats,
            kv_bounds,
        ]
        kwargs = {"softmax_scale": softmax_scale, "output_scale": 1.0}
        if input_dtype == torch.float8_e4m3fn:
            inputs.extend(
                [torch.tensor([softmax_scale], device=device), torch.tensor([1.0], device=device)]
            )
            kwargs = {}
        if block_split_kvs is not None:
            inputs.append(torch.tensor(block_split_kvs, dtype=torch.int32, device=device))
        runner.forward(inputs, tactic=((128, 128), (128, 256), split_kv, False), **kwargs)
        torch.cuda.synchronize()
        return output_storage.float(), stats

    ref_out, ref_stats = run(None, 1)
    for plan, split_kv in (
        ([3, 1, 7, 2], 16),
        ([16, 16, 16, 16], 16),
        ([40, 1, 2, 1], 8),
        ([1, 1, 1, 1], 16),
    ):
        out, stats = run(plan, split_kv)
        tol = 2e-2 if input_dtype == torch.float8_e4m3fn else 1e-2
        torch.testing.assert_close(out, ref_out, rtol=tol, atol=tol)
        log_partition = stats[:, :, 0] + stats[:, :, 1].log()
        ref_log_partition = ref_stats[:, :, 0] + ref_stats[:, :, 1].log()
        finite = torch.isfinite(ref_log_partition)
        assert torch.equal(torch.isfinite(log_partition), finite)
        torch.testing.assert_close(
            log_partition[finite], ref_log_partition[finite], rtol=1e-4, atol=1e-4
        )


def _plan_runner_forward_factory(
    batch_size: int, seq_len_q: int, num_heads: int, *, uniform_attention: bool = False
):
    """Build a uniform-split runner with random inputs or a known output of 0.5."""
    import cutlass

    from tensorrt_llm._torch.custom_ops.cute_dsl_custom_ops import CuteDSLNVMlaDecodeBlackwellRunner

    torch.manual_seed(7)
    device = torch.device("cuda")
    latent_dim, rope_dim, page_size = 512, 64, 64
    blocks_per_sequence = 1024
    num_pages = batch_size * blocks_per_sequence
    softmax_scale = 1.0 / math.sqrt(latent_dim + rope_dim)
    q_shape = (batch_size, seq_len_q, num_heads, latent_dim + rope_dim)
    cache_shape = (num_pages, page_size, latent_dim + rope_dim)
    if uniform_attention:
        q_storage = torch.zeros(q_shape, device=device)
        cache_storage = torch.zeros(cache_shape, device=device)
        # Zero queries give uniform weights. Only the upper half of each
        # request's KV pages contributes to the mean of the latent values.
        cache_by_request = cache_storage.view(batch_size, blocks_per_sequence, page_size, -1)
        cache_by_request[:, blocks_per_sequence // 2 :, :, :latent_dim] = 1.0
    else:
        q_storage = torch.randn(q_shape, device=device) * 0.1
        cache_storage = torch.randn(cache_shape, device=device) * 0.1
    q_storage = q_storage.to(torch.float8_e4m3fn)
    cache_storage = cache_storage.to(torch.float8_e4m3fn)
    q_latent = q_storage[..., :latent_dim].permute(2, 3, 1, 0)
    q_rope = q_storage[..., latent_dim:].permute(2, 3, 1, 0)
    c_latent = cache_storage[..., :latent_dim].permute(1, 2, 0)
    c_rope = cache_storage[..., latent_dim:].permute(1, 2, 0)
    page_table = (
        torch.arange(num_pages, dtype=torch.int32, device=device)
        .view(batch_size, blocks_per_sequence)
        .transpose(0, 1)
    )
    cache_seqs = torch.full(
        (batch_size,), blocks_per_sequence * page_size, dtype=torch.int32, device=device
    )
    kv_bounds = cache_seqs.repeat_interleave(seq_len_q).contiguous()
    runner = CuteDSLNVMlaDecodeBlackwellRunner(
        in_dtype=cutlass.Float8E4M3FN,
        num_heads=num_heads,
        seq_len_q=seq_len_q,
        page_size=page_size,
        max_batch_size=batch_size,
        emit_softmax_stats=True,
    )
    workspace = torch.empty(
        runner.get_max_padded_workspace_size(
            num_heads, seq_len_q, latent_dim, batch_size, cutlass.Float32
        ),
        device=device,
        dtype=torch.uint8,
    )

    def run(split_kv):
        output_storage = torch.full(
            (batch_size, seq_len_q, num_heads, latent_dim),
            7.0,
            device=device,
            dtype=torch.bfloat16,
        )
        stats = torch.zeros(batch_size * seq_len_q, num_heads, 2, device=device)
        inputs = [
            q_latent,
            q_rope,
            c_latent,
            c_rope,
            page_table,
            cache_seqs,
            output_storage.permute(2, 3, 1, 0),
            workspace,
            stats,
            kv_bounds,
            torch.tensor([softmax_scale], device=device),
            torch.tensor([1.0], device=device),
        ]
        runner.forward(inputs, tactic=((128, 128), (128, 256), split_kv, False))
        torch.cuda.synchronize()
        return output_storage.float(), stats

    return run


def _assert_matches_unsplit(out, ref_out, stats, ref_stats):
    """Compare output and softmax statistics for nonempty KV requests."""
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out, ref_out, rtol=2e-2, atol=2e-2)
    log_partition = stats[:, :, 0] + stats[:, :, 1].log()
    ref_log_partition = ref_stats[:, :, 0] + ref_stats[:, :, 1].log()
    assert torch.isfinite(log_partition).all(), "Split log partitions must be finite"
    assert torch.isfinite(ref_log_partition).all(), "Unsplit log partitions must be finite"
    torch.testing.assert_close(log_partition, ref_log_partition, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize(
    "num_heads, seq_len_q, split_kv",
    [
        (32, 1, 8),
        (64, 1, 8),
    ],
    ids=["4-band-lt48-rows", "2-band-48..128-rows"],
)
def test_runner_uniform_split_covers_every_reducer_band(
    num_heads: int, seq_len_q: int, split_kv: int
) -> None:
    """The fp8 kernel's parallel reduction spans 4, 2 and 1 D-band tiles for
    packed query rows below 48, 48..128 and above 128. Each band must reduce
    a uniformly split long request to the same result as the unsplit one.

    The two cases here cover the 4-band (32 rows) and 2-band (64 rows)
    kernels; the 1-band kernel needs 129+ packed rows, which no single
    request can pack (num_heads <= 128), so it is covered by the multi-row
    case below. The output is sentinel-initialized so a reduction that skips
    any of its partials fails the comparison instead of passing on stale
    zeros.
    """
    run = _plan_runner_forward_factory(1, seq_len_q, num_heads)
    ref_out, ref_stats = run(1)
    out, stats = run(split_kv)
    _assert_matches_unsplit(out, ref_out, stats, ref_stats)


def test_runner_multi_row_split_reduces_over_one_band() -> None:
    """256 packed query rows (H=128, seq_len_q=2) run the single-D-band
    reduction kernel; its full 32-way uniform split must match the unsplit
    output over all 512 latent dims."""
    run = _plan_runner_forward_factory(1, 2, 128)
    ref_out, ref_stats = run(1)
    out, stats = run(32)
    _assert_matches_unsplit(out, ref_out, stats, ref_stats)


@pytest.mark.parametrize("uniform_attention", [False, True], ids=["random-kv", "upper-half-kv"])
def test_runner_64_slot_uniform_split_matches_unsplit(uniform_attention: bool) -> None:
    """Compare the full FP8 grid to unsplit, including a check for upper slots."""
    run = _plan_runner_forward_factory(1, 1, 128, uniform_attention=uniform_attention)
    ref_out, ref_stats = run(1)
    out, stats = run(64)
    if uniform_attention:
        # Slots 32–63 hold all the nonzero values of the uniform average.
        torch.testing.assert_close(out, torch.full_like(out, 0.5), rtol=0, atol=0)
    _assert_matches_unsplit(out, ref_out, stats, ref_stats)
